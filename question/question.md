## 问题与解决记录

### 问题 1：实现最小可用 Agent（项目起源）

**AI prompt：**
```
实现一个最小可用的agent，不能依赖现有agent框架（langgraph/openhands/openclaw）
完成主流程，Loop大致步骤
  Step one 接收用户输入
  Step two 判断是直接回复，还是调用工具
  Step three 调用工具
  Step four 根据工具结果判断是继续loop，还是返回结果给用户
```

**解决方法：**

1. 创建 [agent_loop.py](agent_loop.py) — 仅依赖 `anthropic` SDK，不依赖任何 agent 框架（LangChain / LangGraph / OpenHands / OpenClaw）

2. 核心循环 `Agent.run()` 四步映射：
   - **Step 1** — `run(user_input)` 接收用户输入字符串，放入 `messages` 列表
   - **Step 2** — `_call_llm()` 调用 LLM，将响应拆分为 `text` 和 `tool_use` 两类 content block。无 `tool_use` → 直接 return text 给用户（退出循环）
   - **Step 3** — 遍历 `tool_use` blocks，调用 `execute_tool()` 执行工具，收集 `tool_result`
   - **Step 4** — `tool_result` 以 `user` 角色追加回 `messages`，`for` 循环自然回到 Step 2。若 LLM 返回纯 text 则退出循环并返回结果

3. 核心循环伪代码：
   ```python
   messages = [{"role": "user", "content": user_input}]
   for turn in range(max_turns):
       response = llm.messages.create(messages=messages, tools=TOOLS)
       if no_tool_calls(response):
           return response.text          # Step 2 决策：退出
       messages += assistant(response.content)   # Step 3 记录 assistant
       results = [execute_tool(t) for t in response.tool_uses]
       messages += user(tool_results)            # Step 4 喂回结果，继续 loop
   ```

4. 内置 5 个工具：`calculator`、`get_current_time`、`read_file`、`write_file`、`list_directory`，通过 `TOOLS` 列表和 `execute_tool()` 函数即可扩展

5. 使用方式：`python agent_loop.py`（REPL）或 `python agent_loop.py "query"`（单次查询）

后续演进：在此基础上添加了 SessionManager（持久会话）、MemoryManager（跨会话记忆）、ContextManager（上下文压缩）、Provider（双协议支持）、RecallPipeline（记忆召回）、Trace（工具追踪）等模块，形成当前完整的 Agent 框架。

---

### 问题 2：工具风险等级控制

**AI prompt：**
```
为每个工具设置风险等级，高风险工具需要user审核使用，低风险则不需要
```

**解决方法：**
- 在 `tools.py` 的 `ToolDefinition` 中添加 `risk_level` 字段
- 在 `tool_execute.py` 中为每个工具注册时设置风险等级
- 在 `runtime.py` 中执行高风险工具前添加用户确认提示

---

### 问题 3：将 agent_loop.py 拆分为独立模块

**AI prompt：**
```
将 agent_loop.py 封装成 agent_loop.py、tools.py、tool_execute.py、
session.py、context_manager.py、runtime.py、state.py
```

**解决方法：**

将原来约 350 行的单文件 `agent_loop.py` 按职责拆分为 7 个独立模块：

| 文件 | 职责 | 关键内容 |
|------|------|----------|
| [agent_loop.py](agent_loop.py) | 顶层入口 | `Agent` 类（薄编排器）+ `__main__` |
| [tools.py](tools.py) | 工具定义 | `TOOLS` 列表、`_ALLOWED_EVAL_CHARS` |
| [tool_execute.py](tool_execute.py) | 工具执行 | `execute_tool()`、5 个处理函数、`_TOOL_EXECUTORS` 注册表 |
| [state.py](state.py) | 对话状态 | `AgentState` 类 — 消息列表、轮次计数、重置 |
| [context_manager.py](context_manager.py) | 上下文构建 | `SYSTEM_PROMPT`、`make_initial_messages()`、`make_tool_result_block()` |
| [runtime.py](runtime.py) | LLM + 循环 | `Runtime` 类 — `call_llm()`、`run()` 循环编排 |
| [session.py](session.py) | 用户界面 | `Session` 类（REPL）、`parse_args()`、`main()` |

**职责链**：

```
agent_loop.py (Agent)
  ├── runtime.py (Runtime: LLM 调用 + 核心循环)
  │     ├── context_manager.py (System prompt + 消息构建)
  │     ├── tools.py (工具定义)
  │     └── tool_execute.py (工具分发 + 实现)
  ├── state.py (AgentState: 对话状态)
  └── session.py (Session: REPL + CLI)
```

**关键设计决策**：
- 每次 `agent.run()` 调用创建全新 `AgentState`，确保每次查询从干净对话开始
- `Agent` 类刻意保持轻量，将循环委托给 `Runtime`、REPL 委托给 `Session`，各部分可独立测试
- 原始 CLI 接口（`python agent_loop.py`、`--model`、`--max-turns`、`--quiet`）完全保留

---

### 问题 4：工具注册机制 + LLM 输出解析

**AI prompt：**
```
工具相关：
  至少实现三个工具：calculator、search（可 mock）、read_docs/todo/weather（可自定义）
  需实现工具注册机制（每个工具包含名称、描述、参数 Schema），LLM 基于 Schema 自主决策调用
  需实现 LLM 输出的解析逻辑，提取思考过程、工具调用或最终答案
```

**解决方法：**

**4.1 工具注册机制（[tools.py](tools.py)）**

引入 `ToolDefinition` 数据类和 `ToolRegistry` 注册表类：

```python
@dataclass
class ToolDefinition:
    name: str                    # 唯一标识
    description: str             # 人类可读描述（供 LLM 阅读）
    input_schema: dict           # JSON Schema 参数定义
    executor: Callable | None    # 执行回调

class ToolRegistry:
    def register(tool_def, executor)  # 注册工具
    def get_anthropic_format()        # 生成 Anthropic API 格式
    def execute(name, input)          # 按名称执行工具
    def list_tools()                  # 列出已注册工具名
```

单例 `tool_registry` 在 `tool_execute.py` 的 `register_all_tools()` 中被填充，该函数幂等（多次导入只注册一次）。

**4.2 新增 mock 工具（[tool_execute.py](tool_execute.py)）**

在原有 5 个工具基础上新增 2 个 mock 工具：

- **search**（`_execute_search`）：模拟网页搜索，内置 Python/Anthropic/Claude/Agent 等关键词的预设结果，未知查询返回提示
- **get_weather**（`_execute_weather`）：模拟天气查询，内置 Beijing/Shanghai/Tokyo/NewYork/London/Sydney 6 个城市的预设天气数据

两个 mock 工具均在结果中标记 `[MOCK SEARCH]` / `[MOCK WEATHER]`，让用户明确知道结果是模拟的。

**4.3 LLM 输出解析（[runtime.py](runtime.py)）**

引入结构化响应解析：

```python
@dataclass
class ToolCall:
    id: str           # tool_use block 的唯一 ID
    name: str         # 工具名称
    input: dict       # 工具参数

@dataclass
class ParsedResponse:
    thinking: list[str]       # thinking/reasoning blocks（扩展思考）
    text: list[str]           # 纯文本 blocks
    tool_calls: list[ToolCall] # 解析后的工具调用
    is_final_answer: bool     # True = 无工具调用，可返回给用户
    raw: Any                  # 原始 API 响应
```

`parse_response()` 函数处理 4 种 content block 类型：
| block 类型 | 解析目标 | 说明 |
|-----------|---------|------|
| `text` | `ParsedResponse.text` | 模型的文本回复 |
| `tool_use` | `ParsedResponse.tool_calls` | 工具调用请求 |
| `thinking` | `ParsedResponse.thinking` | 扩展思考内容 |
| `redacted_thinking` | `ParsedResponse.thinking` | 被裁剪的思考（标记 `[redacted]`） |

`is_final_answer` 为 `True` 当且仅当 `tool_calls` 为空，此时 `Runtime.run()` 退出循环并返回文本。

**4.4 扩展思考支持（[runtime.py](runtime.py)）**

`Runtime` 新增 `enable_thinking` 参数（默认 `True`），启用时向 Anthropic API 传入 `thinking={"type": "enabled", "budget_tokens": 1024}`。思考内容在 verbose 模式下输出到 stderr（截断到 200 字符），但**不**存入消息历史（避免模型看到旧推理产生混淆）。

CLI 新增 `--no-thinking` 标志可禁用。

**4.5 对 context_manager.py 和 session.py 的联动更新**

- `SYSTEM_PROMPT` 更新，列出 search 和 get_weather 工具
- REPL 的 `/tools` 命令改用 `tool_registry` 动态列出工具及其参数 Schema
- REPL 启动时显示已注册工具数量和名称

**验证**：

```bash
# 工具注册
python -c "from tools import tool_registry; print(tool_registry.list_tools())"
# → ['calculator', 'get_current_time', 'read_file', 'write_file', 'list_directory', 'search', 'get_weather']

# Mock 工具执行
python -c "from tool_execute import execute_tool; print(execute_tool('search', {'query': 'python'}))"
python -c "from tool_execute import execute_tool; print(execute_tool('get_weather', {'city': 'Beijing'}))"

# CLI 完整检查
python agent_loop.py --help  # 包含 --no-thinking 选项
```

---

### 问题 5：实现保存每个 session 的会话记忆功能

**AI prompt：**
```
实现保存每个session的会话记忆功能，路径在当前文件夹下memory，保存格式为json，
其中需要包含每个窗口的id，以应对每次切换会话窗口时重新访问以前记忆
```

**解决方法：**

1. 创建 [memory_manager.py](memory_manager.py) — 核心记忆管理模块

   **数据模型**：三层结构
   - `MemoryEntry` — 单条记忆（id、content、category、importance、timestamp、turn）
   - `SessionMemory` — 某个会话窗口的完整记忆记录（包含 `session_id`、`session_name`、entries 列表）
   - `MemoryManager` — 对磁盘进行 CRUD 操作的单例

   **存储布局**：`./memory/<session_id>.json`，每个窗口一个 JSON 文件

   **JSON 格式**：
   ```json
   {
     "session_id": "abc123",
     "session_name": "窗口-1",
     "created_at": "2026-06-29T...",
     "updated_at": "2026-06-29T...",
     "entries": [
       {
         "id": "mem_a1b2c3d4",
         "content": "用户喜欢用摄氏度显示温度",
         "category": "preference",
         "importance": 4,
         "timestamp": "2026-06-29T...",
         "turn": 2
       }
     ]
   }
   ```

2. 集成到 [agent_loop.py](agent_loop.py) 的 `Agent` 类：
   - `Agent.__init__` — 初始化 `self._memory_manager`
   - `create_session()` — 创建 session 时同步创建空 memory 记录
   - `delete_session()` — 删除 session 时同步删除 memory 文件
   - `run()` — 恢复 session 时，如果是首条消息（state 无历史），自动将已有记忆注入用户消息上下文
   - 新增 5 个公开方法：`get_memory_summary()`、`add_memory()`、`remove_memory()`、`list_memories()`、`get_memory_manager()`

3. 集成到 [session.py](session.py) 的 REPL 界面：
   - REPL 启动 banner — 如果当前 session 有记忆，显示最近 5 条
   - `/switch <id>` — 切换窗口时显示目标 session 的记忆
   - `/info` — 新增 `Memories: N` 字段
   - `/memory list` — 列出当前 session 所有记忆
   - `/memory add <text>` — 手动添加一条记忆
   - `/memory rm <id>` — 按 ID 删除一条记忆
   - `/help` — 新增 `/memory` 命令说明

4. 采用与 `SessionManager` 一致的**原子写入**（先写 `.tmp` 再 `os.replace` 重命名），防止进程崩溃导致数据损坏。

**关键设计决策**：
- 每个窗口的记忆文件包含 `session_id` + `session_name`，切换窗口时能精确加载对应窗口的记忆
- `MemoryManager` 支持 `MYAGENT_MEMORY_DIR` 环境变量自定义存储路径
- 记忆注入上下文仅在 session 首条消息时触发（避免每轮都重复注入相同内容）

**验证**：
```bash
# 核心单元测试 — MemoryManager CRUD + 窗口隔离
python -c "from memory_manager import MemoryManager; mgr = MemoryManager(); ..."

# Agent 集成测试 — create/delete session 联动 memory 生命周期
python -c "from agent_loop import Agent; agent = Agent(); ..."

# REPL 工作流模拟 — 多窗口创建/切换/记忆 CRUD
python -c "from agent_loop import Agent; from session import Session; ..."
```

---

### 问题 6：会话历史丢失 — 每次对话都重新回答以前的问题

**问题描述：**

在 REPL 中进行多轮对话时，Agent 表现出"失忆"——每次提问都会重新回答之前的所有问题，而不是基于历史上下文自然对话。

**用户实际对话记录：**
```
You> 你好，你是谁
Agent> 你好！我是 AI 助手...

You> 刚刚我问了你什么问题
Agent> 这是我们对话的开始，你还没有问过其他问题哦   ← 错误！不记得第一个问题

You> 1+1=？
Agent> 你在刚才这条消息中一共问了三个问题：
  1. 我是谁？
  2. 刚刚问了什么问题？
  3. 1+1等于多少？                                 ← 错误！把三个问题当成同一条消息
```

**根因分析：**

Bug 位于 [runtime.py:432-433](runtime.py#L432-L433) 的 `Runtime.run()` 方法中：

```python
# Bug 代码
if parsed.is_final_answer:
    return "\n".join(parsed.text)  # 直接 return，assistant 回复未保存！
```

当 LLM 直接返回文本（无 tool call）时，代码**直接 `return`**，**没有把 assistant 的回复记录到 `state.messages` 中**。只有 tool-call 路径（第 436-442 行）才会调用 `state.add_assistant_message()`。

**状态腐败过程：**

| 轮次 | 操作后的 state.messages | 问题 |
|------|------------------------|------|
| 第 1 轮 "你好" | `[user: "你好"]` | ❌ 缺少 assistant 回复 |
| 第 2 轮 "刚刚..." | `[user: "你好", user: "刚刚..."]` | ❌ 两条连续 user 消息，无上下文 |
| 第 3 轮 "1+1=?" | `[user: "你好", user: "刚刚...", user: "1+1=?"]` | ❌ 三条连续 user 消息，LLM 混淆为同一轮 |

LLM 看到的是一条消息包含了所有三个问题，于是逐个回答，表现出"每次都重新回答以前问题"的行为。

**修复方法：**

在 `parsed.is_final_answer` 分支中，**先记录 assistant 的文本回复到 state，再 return**：

```python
# 修复后的代码
if parsed.is_final_answer:
    # 先将 assistant 文本回复记录到 state，确保后续轮次能看见完整上下文
    assistant_blocks: list[dict[str, Any]] = []
    for text in parsed.text:
        assistant_blocks.append({"type": "text", "text": text})
    state.add_assistant_message(assistant_blocks)
    return "\n".join(parsed.text)
```

**修复后的状态：**

| 轮次 | 操作后的 state.messages | 正确行为 |
|------|------------------------|----------|
| 第 1 轮 "你好" | `[user: "你好", assistant: "你好！我是..."]` | ✅ 完整 |
| 第 2 轮 "刚刚..." | `[user: "你好", assistant: "你好！我是...", user: "刚刚..."]` | ✅ LLM 能看到完整上下文 |
| 第 3 轮 "1+1=?" | `[...4 条消息...]` | ✅ 自然对话 |

**验证**：
```bash
python -c "
from agent_loop import Agent
agent = Agent(max_turns=5, verbose=False)
sid = agent.create_session('test')

# 第 1 轮
result = agent.run('你好，你是谁', session_id=sid)
state = agent._session_manager.load(sid)
print('第 1 轮后 state 消息数:', len(state.messages))  # 应为 2（user + assistant）

# 第 2 轮
result = agent.run('刚刚我问了你什么问题', session_id=sid)
state = agent._session_manager.load(sid)
print('第 2 轮后 state 消息数:', len(state.messages))  # 应为 4
print('Agent 回答:', result[:100])

agent.delete_session(sid)
"
```

**教训**：在 stateful agent loop 中，**所有 LLM 响应路径**（无论是 text 还是 tool_use）都必须将 assistant 消息存入 state，否则后续轮次会丢失上下文。这个 bug 在 `reset=False`（持久会话）模式下才会暴露——一次性查询（默认 `reset=True`）不受影响，因为每次都清空 state 重新开始。

---

### 问题 7：实现 context 的有效管理（上下文压缩与组装）

**AI prompt：**
```
实现context的有效管理
  最大轮次限制
  用户持续的对话，要能记住之前的状态。
  能支持追问（纯对话追问 / 带着工具的追问）
  哪些信息要塞入context更合适？（用户输入、工具执行结果、Agent 思考过程等，自行判断）
保存每个session的记忆，且之间相互独立
context过长要有基础的压缩，复杂的压缩不用在这里实现。
```

**解决方法：**

**7.1 ContextManager 类（[context_manager.py](context_manager.py)）**

重写原本仅有 `SYSTEM_PROMPT` 和两个工具函数的 `context_manager.py`，新增 `ContextManager` 类作为上下文组装和压缩的核心。

**上下文信息优先级**（从高到低）：

| 优先级 | 信息类型 | 处理方式 |
|--------|---------|---------|
| 1 | 用户输入 | **始终保留** — 用户意图是最重要的上下文 |
| 2 | Assistant 文本回复 | **始终保留** — Agent 的回答是对话连续性的关键 |
| 3 | Tool_use 块 | **始终保留** — 与 tool_result 配对所必需 |
| 4 | 工具执行结果 | **旧轮次截断** — 上限 2,000 字符；文件内容可能非常长 |
| 5 | Thinking 块 | **旧轮次丢弃** — 最近 3 轮保留，更早的丢弃；只是瞬时推理提示 |

**压缩策略**（确定性，不调 LLM）：

```
阶段 0: Token 估算 → {len(text) / 3.5} × 消息数 + 工具开销 → 未超限直接返回
阶段 1: 识别轮次边界 → user → assistant → tool_results 循环
阶段 2: 旧轮次软压缩 → 截断 tool_result + 丢弃旧 thinking
阶段 3: 硬窗口 → 仍超限则从最老轮次对开始整体删除
```

**关键约束**：始终以轮次对（assistant + 后随 user/tool_result）为单位删除，保证 tool_use/tool_result 配对完整，不会出现孤儿块。

**Token 估算**：基于字符的简单启发式 `len(text) / 3.5`（偏保守，略微高估，宁可早压不溢出）。每条消息额外 +4 tokens 角色开销，每个 tool_use/tool_result 块额外 +15~20 tokens。

**7.2 可配置参数**

| 参数 | 默认值 | CLI 暴露 | 说明 |
|---|---|---|---|
| `max_context_tokens` | 100,000 | `--max-context-tokens` | 触发压缩的软上限 |
| `recent_turns_full` | 3 | 仅代码 | 保持完整不压缩的最近轮次数 |
| `max_tool_result_chars` | 2,000 | 仅代码 | 旧轮次 tool_result 截断上限 |
| `keep_thinking_turns` | 3 | 仅代码 | 保留 thinking 的最近轮次数 |
| `max_single_block_chars` | 50,000 | 仅代码 | 单条消息安全上限 |

**7.3 涉及改动**

| 文件 | 改动 |
|------|------|
| [state.py](state.py) | `AgentState` 新增 `max_context_tokens` 字段及序列化（向后兼容旧 session 文件） |
| [context_manager.py](context_manager.py) | 全新 `ContextManager` 类（~280 行），保留原有 `SYSTEM_PROMPT` 等工具函数 |
| [runtime.py](runtime.py) | `Runtime.__init__` 接收 `ContextManager`；`run()` 中用 `assemble_context()` 替代裸 `state.messages` |
| [agent_loop.py](agent_loop.py) | 创建 `ContextManager` 传给 `Runtime`；持久化路径同步 `max_context_tokens` |
| [session.py](session.py) | 新增 `--max-context-tokens` CLI 参数 |

---

### 问题 8：Session 记忆失效 — REPL 中多轮对话不记得之前的状态

**问题描述：**

```
You> 你好，你是谁
Agent> 你好！我是 AI 助手...

You> 刚刚我问了你什么问题
Agent> 这是我们当前对话的第一条消息...  ← 错误！不记得第一个问题
```

**根因分析：**

两个 bug 叠加导致：

1. **REPL 无 session 时为 ephemeral 模式**：`Session` 的 `session_id` 为 `None`，每次调用 `agent.run(raw, session_id=None)` 都走 ephemeral 路径，创建全新的 `AgentState`，所以每轮之间没有历史。

2. **`Agent.run()` 的 ephemeral 路径每次创建新 state**：
   ```python
   # Bug 代码
   else:
       state = AgentState(max_turns=self.max_turns)
       return self._runtime.run(state, user_input)  # 全新的 state，无历史！
   ```

**修复方法：**

**8.1 `Agent.run()` 新增 `state` 参数（[agent_loop.py:75-81](agent_loop.py#L75-L81)）**

允许调用方传入内存态的 `AgentState`，绕过磁盘加载：

```python
def run(self, user_input, *, session_id=None, state=None):
    if state is not None:
        # 内存态 — REPL ephemeral 模式（现在作为 fallback）
        state.max_turns = self.max_turns
        state.begin_query()
        return self._runtime.run(state, user_input, reset=False)
    elif session_id is not None:
        # 持久化 session — 加载/运行/保存
        ...
```

**8.2 `Session` 类维护内存状态（[session.py:57-72](session.py#L57-L72)）**

```python
class Session:
    def __init__(self, agent, *, session_id=None):
        ...
        if session_id is None:
            # 创建内存态 AgentState，整个 REPL 生命周期内复用
            self._ephemeral_state = AgentState(max_turns=agent.max_turns)
```

**8.3 REPL 自动创建 session（[session.py:420-427](session.py#L420-L427)）**

当用户直接运行 `python session.py`（不带 `--new`/`--session`）进入 REPL 时，自动创建持久化 session：

```python
if session_id is None:
    auto_name = f"auto-{uuid.uuid4().hex[:8]}"
    session_id = agent.create_session(auto_name)
    print(f"Auto-created session [{session_id}] '{auto_name}'.")
    print(f"Resume later with: python session.py --session {session_id}")
```

**修复后的行为**：

```
# 直接启动 — 自动创建 session
> python session.py
Auto-created session [a1b2c3d4] 'auto-e5f6g7h8'.
Resume later with: python session.py --session a1b2c3d4

You [auto-e5f6g7h8]> 你好
Agent> 你好！我是 AI 助手...
You [auto-e5f6g7h8]> 刚才我问了什么   ← ✅ 记得！
Agent> 你刚才问我"你好"
```

**多窗口隔离**：

```bash
# 窗口 1 — 查天气、记待办
> python session.py --new "窗口-1"
# 窗口 2 — 写周报、记待办
> python session.py --new "窗口-2"
# 两个窗口的 session 文件完全独立，互不影响
# 随时可恢复：python session.py --session <id>
```

**存储布局**：
```
项目根目录/sessions/
├── index.json              # 会话索引
├── a1b2c3d4.json           # 窗口 1 的完整对话历史
└── x9y0z1w2.json           # 窗口 2 的完整对话历史
```

每个窗口对应独立 JSON 文件，加载/保存互不干扰。所有写入采用原子写入（先写 `.tmp` 再 `os.replace` 重命名）。

---

### 问题 9：Agent 达到 max_turns 后无法继续对话

**问题描述：**

当 Agent 在一次用户查询中消耗了全部 `max_turns`（默认 10 次工具调用迭代）后，后续任何 `agent.run()` 调用都会立即失败，因为 `state._turn` 跨用户输入累积，`turns_exhausted` 在下一轮开始时就为 `True`。

**根因分析：**

`AgentState._turn` 计数器在 `Runtime.run()` 中递增（每个工具调用循环 `state.advance_turn()`），但**从未在用户输入之间重置**。

```
第 1 个问题：5 次工具调用 → turn=5
第 2 个问题：从 turn=5 起步，再 5 次 → turn=10 → 耗尽！
第 3 个问题：turns_exhausted=True → 立即返回错误，LLM 从未被调用
```

**修复方法：**

**9.1 `AgentState.begin_query()` 方法（[state.py:81-89](state.py#L81-L89)）**

```python
def begin_query(self) -> None:
    """准备处理新的用户查询。
    
    重置 turn 计数器，使每个用户输入都获得全新的工具调用预算。
    不清空消息历史 — 对话上下文完整保留。
    """
    self._turn = 0
    self._steps.clear()
```

`begin_query()` 与 `reset()` 的区别：
- `reset()` — **全部清空**（消息 + 步骤 + turn），用于全新对话
- `begin_query()` — **仅重置 turn 和步骤**，保留消息历史，用于同一对话的新一轮用户输入

**9.2 `Agent.run()` 三条路径调用 `begin_query()`（[agent_loop.py](agent_loop.py)）**

```python
# 内存态路径
state.begin_query()

# 持久化 session 路径
state = self._session_manager.load(session_id)
state.begin_query()

# 一次性查询路径
state = AgentState(max_turns=self.max_turns)
state.begin_query()
```

**9.3 优化耗尽提示消息（[runtime.py:582-586](runtime.py#L582-L586)）**

```
旧：Agent stopped after 10 turns without a final answer.
    Try a simpler query or increase max_turns.

新：Agent reached the 10-turn limit without finishing.
    You can simply continue — just reply with your next message
    and I'll pick up where I left off.
```

**修复后的行为**：

```
max_turns = 3

You> 帮我研究A、B、C三个话题    ← 3 次工具调用，耗尽
  [1] tool search(A)
  [2] tool search(B)
  [3] tool search(C)
Agent> (达到3轮限制...你可以直接继续)

You> 把结果总结成表格          ← begin_query() 重置 turn=0
  [1] LLM 看到之前所有上下文
Agent> | 话题 | 结果 |        ← ✅ 正常继续，记得所有历史
```



