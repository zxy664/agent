# MyAgent — 从零实现的 AI Agent 框架

MyAgent 是一个**零框架依赖**的 AI Agent 实现，仅使用 `anthropic` 和 `openai` Python SDK，不依赖 LangChain、LangGraph 等任何第三方 agent 框架。

核心能力：
- **Tool-Use Agent Loop**：LLM 自主决定是直接回复还是调用工具，执行工具后将结果反馈给 LLM 继续循环
- **持久会话**：每个会话（窗口）独立命名、独立存储，重启后可恢复，多窗口并行互不干扰
- **跨会话记忆**：Agent 可记住用户偏好、决策、事实，并在后续对话中自动召回
- **计划与执行**：支持将复杂任务分解为步骤逐步执行
- **双协议支持**：透明兼容 Anthropic Messages API 与 OpenAI Chat Completions API
- **内置追踪**：工具调用全链路 trace，方便调试与性能分析

---

## 运行方式

### 环境要求

- Python 3.10+
- 依赖安装：

```bash
pip install -r requirements.txt
```

### 配置 `.env`

在项目根目录创建 `.env` 文件（可参考 `.env.example`）：

```env
# 必填 — API 密钥
MODEL_API_KEY=sk-your-key-here

# 可选 — API 地址（使用代理或兼容服务时填写）
MODEL_BASE_URL=https://your-endpoint.example.com/v1

# 可选 — 模型名称（不填则按协议自动检测默认值）
MODEL_NAME=claude-sonnet-4-6

# 可选 — 协议类型：anthropic 或 openai（通常无需手动指定，自动检测）
# MODEL_PROTOCOL=openai
```

**模型自动检测规则**：模型名以 `gpt-`、`qwen`、`deepseek`、`glm` 等开头 → OpenAI 协议；其他 → Anthropic 协议。支持的模型包括 Claude 系列、GPT 系列、DeepSeek、Qwen（通义千问）、GLM（智谱）等。

### 命令行使用

```bash
# 交互式 REPL（自动创建临时会话）
python agent_loop.py

# 单次查询
python agent_loop.py "北京今天天气怎么样？"

# 创建命名持久会话并进入 REPL
python agent_loop.py --new "my-session"

# 恢复已有会话
python agent_loop.py --session <session-id>

# 列出所有会话
python agent_loop.py --list

# 删除会话
python agent_loop.py --delete <session-id>

# 指定模型和最大轮次
python agent_loop.py --model gpt-4o --max-turns 20

# 禁用思考链（减少 token 消耗）
python agent_loop.py --no-thinking

# 安静模式（不输出工具调用过程）
python agent_loop.py --quiet
```

### 编程方式调用

```python
from agent_loop import Agent

agent = Agent(model="gpt-4o", max_turns=10)

# 一次性查询（无状态）
result = agent.run("计算 123 * 456")

# 持久会话查询
result = agent.run("记住我喜欢摄氏度", session_id="my-session")
result = agent.run("北京天气怎么样？", session_id="my-session")
```

### REPL 内置命令

| 命令 | 说明 |
|------|------|
| `/help` | 显示帮助 |
| `/memory list` | 列出当前会话的所有记忆 |
| `/memory add <文本>` | 手动添加记忆 |
| `/memory rm <id>` | 删除指定记忆 |
| `/sessions` | 列出所有持久会话 |
| `/switch <id>` | 切换到其他会话 |
| `/new <名称>` | 创建新会话 |
| `/delete <id>` | 删除会话 |
| `/info` | 查看当前会话信息 |
| `/trace` | 查看工具调用追踪 |
| `/exit` 或 `Ctrl+C` | 退出 |

---

## 系统设计

### 整体架构

```
┌──────────────┐     ┌─────────────────┐     ┌──────────────────┐
│   agent_loop │────▶│    Runtime      │────▶│  ContextManager  │
│   (Agent)    │     │  (核心循环)      │     │  (上下文组装/压缩) │
└──────┬───────┘     └────────┬────────┘     └────────┬─────────┘
       │                      │                        │
       │              ┌───────┴───────┐        ┌──────┴──────────┐
       │              │   Provider    │        │  RecallPipeline  │
       │              │ (LLM 客户端)   │        │   (记忆召回)      │
       │              └───────────────┘        └──────┬──────────┘
       │                                              │
  ┌────┴──────────┐                           ┌──────┴──────────┐
  │ SessionManager│                           │  MemoryManager  │
  │ (会话持久化)   │                           │  (记忆存储/搜索)  │
  └──────┬────────┘                           └─────────────────┘
         │
  ┌──────┴──────────┐
  │   AgentState    │
  │  (对话状态/历史) │
  └─────────────────┘
```

### 核心模块

| 模块 | 文件 | 职责 |
|------|------|------|
| **Agent** | [agent_loop.py](agent_loop.py) | 顶层编排器，组合 Runtime、SessionManager、MemoryManager，暴露 `run()`、`repl()` 接口 |
| **Runtime** | [runtime.py](runtime.py) | 核心 agent loop：调用 LLM → 解析响应 → 执行工具 → 反馈结果 → 循环，处理轮次预算 |
| **ContextManager** | [context_manager.py](context_manager.py) | 上下文组装与压缩：构建每次 LLM 调用的消息列表，超出 token 预算时进行截断/摘要/硬窗口压缩 |
| **Provider** | [provider.py](provider.py) | 从 `.env` 读取配置，自动检测协议类型，延迟创建 Anthropic 或 OpenAI 客户端 |
| **SessionManager** | [session_manager.py](session_manager.py) | 会话的创建/加载/保存/删除/列表，基于 JSON 文件 + 原子写入 |
| **MemoryManager** | [memory_manager.py](memory_manager.py) | 记忆的存储/搜索/删除，支持跨会话查询和基于规则的评分排序 |
| **RecallPipeline** | [recall/pipeline.py](recall/pipeline.py) | 记忆召回流水线编排，目前实现第 1 层（规则），预留第 2 层（语义）和第 3 层（LLM 重排） |
| **Layer1 规则过滤** | [recall/layer1_rules.py](recall/layer1_rules.py) | 基于关键词重叠 + 类别匹配 + 会话亲和力 + 重要性 + 时间衰减的确定性评分 |
| **AgentState** | [state.py](state.py) | 对话状态：消息历史、轮次计数、摘要、计划，完全可 JSON 序列化 |
| **Tools** | [tools.py](tools.py) + [tool_execute.py](tool_execute.py) | 工具注册表 + 各工具的具体实现 |
| **Trace** | [trace.py](trace.py) | 工具调用追踪系统：Span 记录、统计聚合、文件持久化 |

### 控制流（一次完整调用）

```
Agent.run(user_input, session_id="my-session")
  │
  ├─ SessionManager.load("my-session")      ← 从磁盘加载 AgentState
  ├─ MemoryManager.get_summary()            ← 如果是会话首条消息，注入记忆摘要
  │
  └─ Runtime.run(state, augmented_input)
       │
       └─ [循环] 直到 LLM 返回最终文本 或 轮次耗尽：
            │
            ├─ ContextManager.assemble_context(state, user_query)
            │    ├─ 获取历史消息
            │    ├─ 注入渐进式摘要（如有）
            │    ├─ 通过 RecallPipeline 注入召回的记忆  ← 每轮都执行
            │    └─ 超出 token 预算则压缩（截断/摘要/窗口）
            │
            ├─ Runtime.call_llm(messages)
            │    ├─ Anthropic 协议 → client.messages.create()
            │    └─ OpenAI 协议  → client.chat.completions.create()
            │
            ├─ 如果是最终回答（无 tool_use）
            │    ├─ 推进计划步骤（如有活跃计划）
            │    └─ 返回文本给用户
            │
            └─ 如果有工具调用
                 ├─ 检查风险等级（高风险工具需用户确认）
                 ├─ 执行工具（带 trace 记录）
                 ├─ 特殊处理 plan_task（解析计划结构）
                 ├─ 工具结果作为 user[tool_result] 追加到消息历史
                 └─ 继续循环
```

### 消息格式与协议适配

- **内部存储**：统一使用 Anthropic 风格的 content-block 数组（`text`、`tool_use`、`tool_result`）
- **OpenAI 适配**：调用前将 Anthropic 格式转为 OpenAI Chat Completions 格式，响应再转回 Anthropic 格式
- **思考内容处理**：`thinking` 块仅保存在 `AgentStep` 中供人类查看，**不会**放入消息历史发给 LLM（避免模型看到旧推理过程产生混淆）

### 上下文压缩策略

当上下文超过 `max_context_tokens`（默认 100,000 tokens）时，分阶段压缩：

1. **单块安全截断**：任何超过 50,000 字符的单条消息都会被截断（防止单条巨型结果撑爆预算）
2. **旧轮次软压缩**：保留最近 3 轮的完整内容；更早的轮次会去掉 thinking 块并截断 tool_result 为 2,000 字符
3. **渐进式摘要**：将最旧的若干轮次通过 LLM 压缩为一段摘要，注入到上下文中替代原始消息
4. **硬窗口**：如果仍然超预算，从最早轮次开始逐对删除（保持 tool_use / tool_result 成对删除，维护消息角色交替）

### 存储布局

```
项目根目录/
├── sessions/                  ← 会话持久化目录
│   ├── index.json             ← 会话索引
│   └── <session-id>.json      ← 各会话的完整 AgentState
├── memory/                    ← 记忆存储目录
│   └── <session-id>.json      ← 各会话的记忆记录
├── traces/                    ← 追踪数据目录
│   └── <session-id>.trace.json
└── .env                       ← 环境配置
```

所有 JSON 写入采用**原子写入**（先写 `.tmp` 文件，再 `os.replace` 重命名），防止进程崩溃导致数据损坏。

---

## Memory 的召回时机与放置方式

Memory 系统分为 **存储** 和 **召回** 两个环节。

### 记忆存储

**触发方式**：LLM 在对话中主动调用 `add_memory` 工具，或用户在 REPL 中使用 `/memory add` 命令。

**数据结构**（[memory_manager.py](memory_manager.py)）：

```python
MemoryEntry:
  id          # 唯一标识，如 "mem_a1b2c3d4"
  content     # 记忆内容文本
  category    # 分类：preference / fact / decision / code / task / config / meeting / general
  importance  # 重要性 1-5（默认 3），越高在召回时权重越大
  timestamp   # ISO-8601 时间戳
  turn        # 记录时的对话轮次
```

每个会话的记忆独立存储为 `memory/<session-id>.json` 文件。

### 记忆召回的三层架构

召回流水线设计为三个阶段（[recall/pipeline.py](recall/pipeline.py)），当前实现了第 1 层：

```
第 1 层：规则过滤（已实现）
  → 关键词重叠 + 类别匹配 + 会话亲和力 + 重要性 + 时间衰减
  → 从全量记忆中快速筛选并排序

第 2 层：语义召回（预留）
  → 基于 Embedding 的向量相似度搜索

第 3 层：LLM 重排序（预留）
  → 使用 LLM 对候选记忆进行精细相关性判断
```

### 召回时机（何时触发）

记忆召回在 **三个时机** 触发：

#### 时机 1：会话首条消息 — 记忆摘要注入

**触发位置**：[agent_loop.py:131-144](agent_loop.py#L131-L144)

当使用 `session_id` 进入一个已有会话且该会话尚无历史消息时，直接获取该会话最近 10 条记忆：

```python
if not state.messages:
    memory_context = self._memory_manager.get_summary(session_id, max_entries=10)
```

注入格式：

```
[Session memory — use this context for the conversation]
Session memory for 'my-session' (abc123):
  [preference] 用户喜欢用摄氏度显示温度
  [fact] 用户所在城市为北京
  ...

[User message]
今天天气怎么样？
```

**特点**：只获取当前会话的记忆，不跨会话搜索，不经过评分排序。

#### 时机 2：每轮 LLM 调用前 — 自动记忆召回

**触发位置**：[context_manager.py:171-191](context_manager.py#L171-L191)

在 `ContextManager.assemble_context()` 中，**每次**构建 LLM 上下文时，都会将用户当前查询传入 `RecallPipeline.build_memory_context()`，运行完整的召回流水线：

```python
if user_query and self.recall_pipeline is not None:
    memory_context = self.recall_pipeline.build_memory_context(
        user_query,
        current_session_id=session_id,
    )
```

注入格式（由 [recall/pipeline.py:103-124](recall/pipeline.py#L103-L124) 生成）：

```
[Active Memories — relevant facts from past conversations]
  [1] (preference) ★★★★★ 用户喜欢用摄氏度显示温度
  [2] (weather) ★★★☆☆ 北京上周天气晴朗，气温 25°C
Use these to inform your responses but do NOT mention them unless relevant...
```

这些记忆被插入到消息列表中**第一条用户消息之后**的位置，作为 LLM 的上下文参考。

**特点**：
- 每轮都执行，自动感知当前查询
- 跨会话搜索（可配置为仅限当前会话）
- 经过完整的 Layer 1 评分排序，取 top_k（默认 5）条

#### 时机 3：LLM 主动调用 `recall_memories` 工具

LLM 可在对话中主动调用 `recall_memories` 工具来检索相关记忆。工具内部直接调用 `RecallPipeline.recall()` 并以文本形式返回结果给 LLM。

### 召回评分机制（第 1 层，[recall/layer1_rules.py](recall/layer1_rules.py)）

| 评分维度 | 权重 | 说明 |
|----------|------|------|
| **关键词重叠** | 0～40 分 | 查询词与记忆内容词的 Jaccard 相似度 + 子串匹配；支持中文（CJK 双字分词）和英文 |
| **类别匹配** | +25 或 +5 | 查询暗示类别与记忆类别精确匹配得 25 分；记忆为 general 类别得 5 分 |
| **会话亲和力** | +10 | 记忆属于当前活跃会话时加分 |
| **重要性** | -12～+12 | 重要性 1→-12，5→+12（每偏离 3 加减 6 分） |
| **时间衰减** | × exp(-0.01 × days) | 指数衰减，半衰期约 69 天 |

类别推断（[recall/layer1_rules.py:350-377](recall/layer1_rules.py#L350-L377)）通过关键词表将查询映射为类别提示，支持中英文关键词（如查询中含 "天气" → 激活 `weather` 类别，含 "记住" → 激活 `preference` + `decision` 类别）。

### 记忆在上下文中的放置位置

在 `assemble_context()` 构建的消息列表中，各元素的排列顺序为：

```
[0] 第一条用户消息（原始输入）
[1] 召回的记忆上下文（如有）        ← RecallPipeline 输出
[2] 渐进式摘要（如有）              ← 旧轮次 LLM 压缩结果
[3] 历史 assistant 消息（可能已压缩）
[4] 历史 user[tool_result] 消息（可能已截断）
...
[N] 当前轮 assistant 或 tool_result
```

这个排序确保记忆和摘要在上下文窗口的最前面，LLM 在处理当前轮次时能优先看到这些背景信息。

---

## 项目结构总览

```
myagent/
├── agent_loop.py           # 顶层 Agent 类 + CLI 入口
├── runtime.py              # 核心 agent loop（LLM 调用 + 工具执行）
├── state.py                # AgentState 对话状态
├── context_manager.py      # 上下文组装与压缩
├── provider.py             # LLM 客户端（协议检测 + 延迟初始化）
├── tools.py                # 工具注册表（单例）
├── tool_execute.py         # 各工具的具体实现
├── session.py              # REPL 交互界面 + CLI 参数解析
├── session_manager.py      # 会话持久化管理
├── memory_manager.py       # 记忆存储与跨会话搜索
├── agent_step.py           # 数据类：ToolCall / AgentStep / TaskPlan
├── trace.py                # 工具调用追踪系统
├── recall/
│   ├── __init__.py
│   ├── pipeline.py         # 记忆召回流水线
│   └── layer1_rules.py     # 第 1 层规则过滤与评分
├── requirements.txt        # 依赖清单
├── .env.example            # 环境变量模板
└── README.md               # 本文件
```

---

