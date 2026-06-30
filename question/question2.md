# Question 2: Session 持久化优化 — Steps 记录 & 上下文摘要

## 问题一：Session JSON 中只有最新一次对话才有响应时间/token 信息

### 现象

查看 `sessions/<session_id>.json` 文件时，`steps` 数组中只有最新一次查询的步骤记录了 `started_at`、`duration_ms`、`input_tokens`、`output_tokens`，历史查询的步骤信息全部丢失。

### 原因

`state.py` 中 `AgentState.begin_query()` 方法每次新查询开始时会调用 `self._steps.clear()` 清空步骤历史，但 `messages` 不清空。这导致：

- `messages` 跨查询累积（对话上下文保留）
- `steps` 每次查询被清空（步骤元数据丢失）

```python
# state.py - 修复前
def begin_query(self) -> None:
    self._turn = 0
    self._steps.clear()  # ← 每次新查询都清空
```

### 修复

删除 `begin_query()` 中的 `self._steps.clear()`，让 steps 像 messages 一样跨查询累积：

```python
# state.py - 修复后
def begin_query(self) -> None:
    self._turn = 0
    # 不再清空 _steps — 步骤历史跨查询累积
```

`AgentState.reset()` 仍然会清空 steps，用于完全重置对话的场景。

### 影响

- Steps 不会发送给 LLM（`ContextManager.assemble_context()` 只读取 `state.messages`），不会增加 token 消耗
- 磁盘上的 JSON 文件会稍大一些，但完全可接受

---

## 问题二：对话累积导致上下文膨胀，旧对话可能对当前任务无帮助

### 现象

随着对话轮次增加，`state.messages` 不断增长，超出 LLM 上下文窗口限制。当前 `ContextManager` 的压缩策略是盲目的：

1. 截断旧的工具返回结果（`max_tool_result_chars`）
2. 丢弃旧的 thinking 块
3. 硬窗口：直接删除最旧的对话轮次

这些操作**不区分重要信息和无关信息**，可能导致关键上下文永久丢失。

### 方案：渐进式上下文摘要（Progressive Context Summarization）

核心思路：当上下文超出 token 预算时，不直接丢弃旧对话，而是用 LLM 将旧对话压缩成精炼摘要，累积在 `AgentState.summary` 中。摘要随 session 持久化，渐进式更新。

### 架构变更

#### 压缩流程（4 阶段）

```
上下文超出预算
  → Phase 1: 识别对话轮次边界（按 assistant/user 配对）
  → Phase 2: 软压缩（截断旧工具结果、丢弃旧 thinking）
  → Phase 3: 【新增】LLM 摘要最旧轮次 → 累积到 state.summary
  → Phase 4: 硬窗口（兜底，丢弃最旧轮次）
```

#### 修改的文件

**1. `state.py` — AgentState 新增 `summary` 字段**

```python
class AgentState:
    def __init__(self, ...):
        ...
        self._summary: str = ""  # 渐进式上下文摘要

    @property
    def summary(self) -> str:
        return self._summary

    @summary.setter
    def summary(self, value: str) -> None:
        self._summary = value

    def reset(self) -> None:
        ...
        self._summary = ""  # 完全重置时清空摘要

    # to_dict() / from_dict() 同步更新，summary 随 session 持久化
```

**2. `context_manager.py` — 核心摘要逻辑**

新增配置参数：

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `enable_summarization` | `True` | 是否启用 LLM 摘要 |
| `summarize_max_turns_per_batch` | `5` | 每次摘要最多处理几个旧轮次 |
| `min_summarize_turns` | `4` | 最少需要多少个旧轮次才触发摘要 |

新增方法：

- `set_summarize_callback(callback)` — 注入 LLM 调用能力
- `_build_summary_context(messages, summary)` — 将摘要作为特殊上下文消息前置注入到消息列表
- `_turns_to_text(turn_pairs)` — 将对话轮次转为可摘要的文本表示
- `_summarize_old_turns(state, old_turn_pairs)` — 调用 LLM 生成/更新渐进摘要
- `_is_summary_context_msg(msg)` — 识别摘要上下文消息，避免重复

摘要提示词设计：

- **首次摘要**：直接要求 LLM 提取关键信息（用户偏好、决策、重要事实、未完成任务）
- **增量摘要**：将已有摘要 + 新对话轮次一起发给 LLM，要求合并更新

**3. `runtime.py` — LLM 摘要调用**

新增 `summarize()` 方法，轻量级 LLM 调用：

```python
def summarize(self, prompt: str) -> str:
    """无工具、无 thinking、纯文本进/文本出的轻量调用"""
    # Anthropic: messages.create(model=..., max_tokens=1024, messages=[...])
    # OpenAI:   chat.completions.create(model=..., max_tokens=1024, messages=[...])
```

`__init__` 中自动将 `summarize` 注入 `ContextManager`：

```python
self.context_manager.set_summarize_callback(self.summarize)
```

### 效果对比

| 场景 | 之前 | 之后 |
|------|------|------|
| 旧对话超出预算 | 直接丢弃，信息永久丢失 | LLM 摘要保留关键信息 |
| 摘要持久化 | ❌ | ✅ 随 session 保存，跨进程重启有效 |
| 额外 token 消耗 | 0 | 仅摘要本身（~200-500 tokens） |
| 对主 LLM 调用影响 | 无 | 摘要作为上下文前置消息注入 |

### 渐进式更新示意

```
查询 1: 用户讨论 Python 编程
  → 上下文正常，无压缩

查询 2: 用户讨论天气查询
  → 上下文正常，无压缩

查询 3: 大量代码生成，上下文超出预算
  → Phase 3 触发: 摘要(查询1+查询2的前半部分)
  → state.summary = "用户偏好Python开发；询问过北京天气但工具不支持"

查询 4: 继续超出预算
  → Phase 3 触发: 将新轮次合并进已有摘要
  → state.summary = "用户偏好Python开发；询问过北京天气...（合并新内容）"
```
