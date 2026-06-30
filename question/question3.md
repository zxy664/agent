# Question 3: Agent 任务思考过程的分层实现

## 问题：怎么实现 Agent 的任务思考过程

### 背景

当前 MyAgent 的 session JSON 文件中，`steps[].thinking` 始终为空数组 `[]`：

1. Anthropic 协议的 extended thinking 虽然被 `_parse_anthropic_response` 解析了，但 thinking blocks 随 `parsed.raw.content` 一起进入了 `state.messages`（LLM 上下文），恢复会话时会被 LLM 看到旧推理
2. OpenAI 协议路径（DeepSeek 等）的 `reasoning_content` 字段完全被忽略

### 核心需求

- **思考过程要写入 JSON 文件** → 方便 human trace/debug
- **Agent 不读旧思考** → 恢复会话时 LLM 只看稳定事实（文本 + 工具调用 + 工具结果），不看旧 reasoning
- **两层存储分离**：
  - `messages`：LLM 上下文，**不含** thinking blocks
  - `steps`：人类追踪用，**包含**完整的 thinking

---

## 方案：Agent 任务思考过程的四层递进

```
┌─────────────────────────────────────────────────────┐
│  Layer 4: 反思 (Self-Reflection)                     │
│  执行完成后验证结果，不满足则重试                       │
├─────────────────────────────────────────────────────┤
│  Layer 3: 计划 (Plan-and-Execute)                    │
│  复杂任务先分解为子任务，逐个执行                        │
├─────────────────────────────────────────────────────┤
│  Layer 2: 推理痕迹 (Reasoning Trace)                  │
│  解析并记录模型的推理过程（支持 DeepSeek-R1 等）          │
├─────────────────────────────────────────────────────┤
│  Layer 1: 思维链引导 (CoT Prompting)                  │
│  在 system prompt 中引导模型"先想再说"                  │
└─────────────────────────────────────────────────────┘
```

---

## Layer 2: 推理痕迹解析（已实现）

### 改动文件：`runtime.py`

#### 改动 1：解析 OpenAI 的 `reasoning_content`

```python
# _parse_openai_response — 修复前
def _parse_openai_response(response):
    ...
    if msg.content:
        parsed.text.append(msg.content)
    # ❌ reasoning_content 没有提取！

# _parse_openai_response — 修复后
def _parse_openai_response(response):
    ...
    # ✅ 提取 reasoning_content（DeepSeek-R1, Qwen-QwQ 等推理模型）
    reasoning = getattr(msg, "reasoning_content", None)
    if reasoning:
        parsed.thinking.append(reasoning)

    if msg.content:
        parsed.text.append(msg.content)
```

#### 改动 2：messages 中剥离 thinking blocks

```python
# run() — 修复前（Anthropic 路径）
assistant_blocks = [b for b in parsed.raw.content]  # ← 含 thinking！

# run() — 修复后
assistant_blocks = [
    b for b in parsed.raw.content
    if getattr(b, "type", "") not in ("thinking", "redacted_thinking")
]
```

#### 改动 3：拆分 `enable_thinking` 变量

```python
# __init__ — 修复前
self.enable_thinking = enable_thinking and self.protocol == "anthropic"

# __init__ — 修复后
self._api_enable_thinking = enable_thinking and self.protocol == "anthropic"  # API 传参用
self.enable_thinking = enable_thinking  # thinking 捕获始终开启（两种协议都支持）
```

### 数据流

```
LLM 返回
├── thinking/reasoning  ──→  AgentStep.thinking  ──→  session JSON (steps[].thinking)  ✅ 人类 trace
│                            verbose 模式终端打印                                      ✅ 实时可见
│
└── text + tool_use     ──→  state.messages       ──→  session JSON (messages[])       ✅ LLM 上下文（纯净）
```

---

## Layer 1 被判定为冗余（未实现）

### 分析

在 Layer 2 基础上，Layer 1（系统提示词中注入 CoT 指令）对两类模型均无效或有害：

| 模型类型 | 分析 |
|----------|------|
| **有原生推理的模型**（Anthropic thinking / DeepSeek-R1 / Qwen-QwQ） | Layer 2 已捕获其 thinking blocks；CoT 提示词不会让它想得更好 |
| **无原生推理的模型**（GPT-4o / 标准 DeepSeek-V3） | 没有单独 thinking 通道，CoT 思考混入 `text` → 进 `messages` → 污染 LLM 上下文，与 Layer 2 设计冲突 |

**结论**：跳过 Layer 1，撤销已写入的 SYSTEM_PROMPT 修改。

---

## Layer 3: Plan-and-Execute（已实现）

### 设计

让 agent 面对复杂任务时，先通过 `plan_task` 工具把任务分解为有序步骤，运行时再逐个步骤执行，每步有独立的 tool-calling 预算。

### 执行流程

```
用户输入: "对比北京和南昌天气并给出出行建议"
  ↓
Step 1: Agent 调用 plan_task({goal, steps: [获取北京天气, 获取南昌天气, 对比分析]})
  → 计划存储到 AgentState._plan
  ↓
Step 2: Runtime 检测到 plan → 注入「当前步骤: 获取北京天气」
  → Agent 调用 get_weather("Beijing")
  → LLM 返回 final_answer → state.advance_plan_step()
  → 还有下一步 → 重置 turn 计数, continue
  ↓
Step 3: Runtime 注入「当前步骤: 获取南昌天气」
  → Agent 调用 get_weather("Nanchang")
  → final_answer → advance → 还有下一步 → continue
  ↓
Step 4: Runtime 注入「当前步骤: 对比分析」
  → Agent 综合数据给出建议
  → final_answer → advance → plan 完成 → 归档到 _completed_plans → 正常 return
```

### 新增数据结构（`agent_step.py`）

```python
@dataclass
class PlanStep:
    id: str                    # "step-1"
    description: str           # "获取北京天气"
    status: str = "pending"    # pending | in_progress | completed | failed
    result_summary: str = ""   # 步骤完成后的摘要

@dataclass
class TaskPlan:
    goal: str                  # 用户原始请求
    steps: list[PlanStep]
    current_index: int = 0
    # 属性: is_complete, current_step, progress  ("2 / 5")
    # 方法: advance(), to_dict() / from_dict()
```

### AgentState 新增 plan 管理（`state.py`）

```python
class AgentState:
    def __init__(self, ...):
        ...
        self._plan: TaskPlan | None = None          # 当前活跃计划
        self._completed_plans: list[TaskPlan] = []   # 已完成计划（用于 trace）

    # 新增方法
    set_plan(plan)        # 激活计划 ← runtime 检测 plan_task 后调用
    advance_plan_step()   # 步进到下一步 ← LLM 返回 final_answer 后调用
    clear_plan()          # 丢弃计划
    # 属性: has_active_plan, current_plan_step
```

### 新增工具 `plan_task`（`tool_execute.py`）

```json
// 输入
{
  "goal": "对比北京和南昌天气并给出出行建议",
  "steps": [
    {"description": "获取北京天气"},
    {"description": "获取南昌天气"},
    {"description": "对比分析并给出建议"}
  ]
}

// 输出（JSON 字符串，runtime 解析后设置到 state）
{"plan_created": true, "plan": {"goal": "...", "steps": [...], "current_index": 0}}
```

### Runtime run loop 三层变更（`runtime.py`）

```
while not state.turns_exhausted:
    state.advance_turn()

    ① [注入] 如果 state.has_active_plan
       → 在 context_messages 末尾追加当前步骤描述（不进 state.messages）

    parsed = self.call_llm(context_messages)
    step = AgentStep(...)

    if parsed.is_final_answer:
        state.add_assistant_message(...)
        state.record_step(step)
        ③ [步进] 如果 state.has_active_plan
           → advance_plan_step()
           → 还有下一步? state._turn = 0; continue  ← 重置预算,回到循环
           → 没有下一步? 正常 return

    # 工具执行
    for tc in parsed.tool_calls:
        result_str = execute_tool(...)
        ② [检测] 如果 tc.name == "plan_task"
           → 解析 result_str JSON → state.set_plan(plan)
        ...
```

### 设计原则（与 Layer 2 一致）

```
plan_task 调用  ──→  step.tool_calls[]  ──→  session JSON (steps)  ✅ trace
plan 当前步骤    ──→  临时注入 context_messages  ──→  LLM 看见，不进 messages
plan 步进/完成  ──→  state._plan / _completed_plans  ──→  session JSON ✅ 持久化
```

### 端到端测试结果

```
[1] think 用户需要我对比北京和南昌的天气...
[1] tool plan_task({"goal": "对比北京和南昌天气...", "steps": [...]})
     -> plan: 3 steps

[2] tool get_weather({"city": "Beijing"})
[3] think 步骤1完成，获取到了北京天气数据...
[plan] step 1/3 done, next step →

[1] tool get_weather({"city": "Nanchang"})
[2] tool get_weather({"city": "Nanchang"})
[3] think 步骤2完成...
[plan] step 2/3 done, next step →

[1] think 对比分析中...
    ...
[plan] step 3/3 done, plan complete ✓
```

- ✅ `plan_task` 创建 3 步骤计划
- ✅ 每步自动注入步骤上下文
- ✅ 步骤完成后自动步进并重置 turn 计数
- ✅ 计划完成时归档到 `completed_plans`

---

## 当前状态

| 层级 | 内容 | 状态 |
|------|------|------|
| **Layer 1** | 思维链引导 (CoT Prompting) | ❌ 跳过（在 Layer 2 基础上冗余） |
| **Layer 2** | 推理痕迹解析 + thinking/messages 分离 | ✅ 已实现 |
| **Layer 3** | Plan-and-Execute | ✅ 已实现 |
| **Layer 4** | Self-Reflection 反思循环 | ❌ 未实现 |
