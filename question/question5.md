# Question 5: Agent 工具调用 Trace 实现

## 问题

在自主 Agent 中如何实现工具调用 trace，记录每一次工具调用的完整生命周期（输入、输出、耗时、状态），支持调试、性能分析和审计回放。

## 方案设计

### 数据模型

```
TraceSpan (一次工具调用的完整记录)
├── span_id: str              # 唯一标识，如 "tool-get_weather-a1b2c3d4"
├── parent_span_id: str       # 父 span（AgentStep 的 span）
├── trace_id: str             # 整条链路 ID（session_id + turn）
├── tool_name: str            # 工具名称
├── tool_input: dict          # 输入参数
├── tool_output: str | None   # 输出结果（截断后）
├── status: "success" | "error" | "denied"
├── error_message: str | None # 错误详情
├── risk_level: "low" | "high"
├── started_at: datetime      # 开始时间（ISO 8601）
├── duration_ms: int          # 耗时（毫秒）
├── turn: int                 # 所在 turn
├── model: str                # 触发此调用的 LLM 模型
└── metadata: dict            # 扩展字段

TraceSession (一次会话的完整 trace)
├── session_id: str
├── session_name: str
├── spans: list[TraceSpan]
└── summary: TraceSummary
    ├── total_calls / success_count / error_count / denied_count
    ├── total_duration_ms / avg_duration_ms / min / max
    ├── tool_stats: dict      # 按工具名统计
    └── timeline: list        # 按时间排序的 span 摘要
```

### 架构

```
Agent.trace_store  ←──  Runtime._execute_tool_traced()
     ↓                           ↓
TraceStore              TraceSpan.create() → execute → span.complete()
  ├── MemoryTraceStore        ↓
  └── FileTraceStore    trace_store.record_span(span)
```

- **非侵入**：`ToolRegistry.execute()` 签名不变，trace 逻辑集中在 Runtime 层
- **失败安全**：trace 记录失败不抛异常，不影响 Agent 主流程
- **可插拔**：`TraceStore` 抽象接口支持 Memory / File / 未来 OTLP 导出

### 存储位置

```
d:\program\myagent\
├── sessions/           ← 会话状态 JSON
├── memory/             ← 记忆数据 JSON
├── traces/             ← 工具调用 trace JSON（新增）
│   └── <session_id>.trace.json
└── test/
    └── test_trace.py   ← 测试文件
```

## 实现改动

### 新建文件

**[trace.py](trace.py)** — 核心追踪模块 (~370 行)
- `TraceSpan` 数据类：span 创建、完成、序列化、one_line 显示
- `TraceSummary` 数据类：从 span 列表计算聚合统计
- `TraceStore` 抽象基类：定义存储接口
- `MemoryTraceStore`：内存存储（调试用，进程退出即丢失）
- `FileTraceStore`：JSON 文件持久化（默认，原子写入）
- `create_trace_store()` 工厂函数

### 修改文件

| 文件 | 改动 |
|------|------|
| [agent_step.py](agent_step.py) | `ToolCallResult` 新增 `span_id` 字段，关联 trace 记录 |
| [runtime.py](runtime.py) | 导入 trace 模块；`__init__` 接收 `trace_store`；新增 `_execute_tool_traced()` 方法；工具执行循环改用 traced 执行 |
| [agent_loop.py](agent_loop.py) | `Agent.__init__` 接收 `trace_store` 并传递给 Runtime（默认 `FileTraceStore`）；新增 4 个 trace 辅助方法 |
| [session.py](session.py) | 新增 `/trace` REPL 命令及 `_cmd_trace` 方法 |

### 不改动的文件

- [tools.py](tools.py) — `ToolRegistry.execute()` 保持原样，trace 逻辑在 Runtime 层集中处理

## REPL 命令

| 命令 | 功能 |
|------|------|
| `/trace` 或 `/trace summary` | 查看汇总统计（调用次数、成功/失败/拒绝、耗时分布） |
| `/trace list` | 列出所有 span 时间线 |
| `/trace list <tool_name>` | 按工具名过滤 |
| `/trace export` | 文本格式导出到终端 |
| `/trace export file` | JSON 格式导出到 `traces/` 目录 |
| `/trace clear` | 清除当前 session 的 trace 数据 |
