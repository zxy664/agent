# Question 4: 如何设计 memory 的召回机制

## 问题

如何为 AI Agent 设计 memory 的召回（recall）机制，使得当用户在不同会话中积累了大量记忆后，Agent 能够在每次对话时自动召回相关的历史记忆并注入到 LLM 上下文中。

## 现状分析

当前系统的 memory 模块（`memory_manager.py`）是**只写不读**的——记忆被存储到磁盘，但 agent 运行时从不主动召回。现有的 `get_summary(max_entries=10)` 只是简单取最近 N 条，完全没有相关性判断。

```
当前链路：  用户输入 → Runtime.run() → ContextManager.assemble_context() → LLM
                                                      ↑
                                              memory 完全不参与
```

需要构建的链路：

```
用户输入 → 召回触发 → 语义匹配 → 排序精排 → 注入context → LLM
```

## 方案设计

### 核心问题定义

Memory 召回本质上是一个**信息检索（IR）问题**：

> 给定当前用户查询 Q，从记忆库 M = {m₁, m₂, ..., mₙ} 中找出与 Q 相关的 Top-K 条记忆，按相关度降序排列。

挑战：
- **跨会话**：用户可能在 session-A 说"我喜欢用摄氏度"，在 session-B 问天气时应该召回这条偏好
- **冷启动**：没有外部向量数据库，纯本地运行
- **低延迟**：召回不能显著增加每次 LLM 调用的延迟
- **渐进式**：支持从简单规则到语义理解的多种策略，允许按需升级

### 三层召回架构

```
┌──────────────────────────────────────────────────────────────┐
│                      Recall Pipeline                         │
│                                                              │
│  用户输入 Q                                                   │
│     │                                                        │
│     ▼                                                        │
│  ┌──────────────┐                                            │
│  │  Layer 1     │  规则过滤层（确定性，零延迟）                    │
│  │  规则过滤     │  - 类别匹配                                  │
│  │              │  - 时间衰减                                  │
│  │              │  - 会话亲和                                  │
│  │              │  - 关键词匹配                                │
│  └──────┬───────┘                                            │
│         │ 候选集 C₁（宽进，可能 20-50 条）                       │
│         ▼                                                    │
│  ┌──────────────┐                                            │
│  │  Layer 2     │  语义召回层（向量相似度）                       │
│  │  语义召回     │  - embedding 向量化                          │
│  │              │  - 余弦相似度排序                             │
│  │              │  - Top-K 截断                               │
│  └──────┬───────┘                                            │
│         │ 候选集 C₂（精排，Top 5-10 条）                        │
│         ▼                                                    │
│  ┌──────────────┐                                            │
│  │  Layer 3     │  LLM 重排序（语义精排，可选）                   │
│  │  LLM 重排序   │  - 相关性二分类                              │
│  │  (可选)       │  - 过滤伪相关                                │
│  └──────┬───────┘                                            │
│         │ 候选集 C₃（最终 3-5 条）                              │
│         ▼                                                    │
│  注入 system prompt / context                                 │
└──────────────────────────────────────────────────────────────┘
```

#### Layer 1 — 规则过滤层

| 策略 | 权重 | 说明 |
|------|------|------|
| 类别匹配 | +30 | memory.category 与用户意图类别匹配 |
| 关键词命中 | +25 | query 中的关键词在 memory.content 中出现（Jaccard 或 BM25） |
| 时间衰减 | 乘数 | `score *= exp(-λ * Δt)`，越旧记忆权重越低，但不归零 |
| 会话亲和 | +10 | 同 session_id 的记忆加分 |
| 重要度标记 | +20 | 高重要度的 memory（如用户明确说"记住..."）加权 |

#### Layer 2 — 语义召回层

- 使用轻量 embedding 模型（如 `all-MiniLM-L6-v2`，约 80MB）或 API 调用
- 对每条记忆预计算 embedding → 缓存到文件
- 对 query 实时计算 embedding
- 计算 cosine_similarity 排序
- 增量索引：新记忆添加时计算并追加缓存

#### Layer 3 — LLM 重排序（可选）

- LLM 对 Layer 2 的 Top-K 候选做二分类（相关/不相关）
- 默认关闭，当 Layer 2 的 Top-1 相似度 < 阈值时自动开启
- 用户可显式启用 `--deep-recall`

### 上下文注入策略

- ≤ 3 条记忆 → system prompt 注入
- > 3 条记忆 → system prompt 放最重要的 3 条，其余折叠在 user context 中
- 每条记忆控制在 1-2 句话

### 实现路线图

| Phase | 内容 | 时间 |
|-------|------|------|
| Phase 1 | 规则召回：RecallPipeline 骨架 + Layer 1 + ContextManager 集成 | 1-2天 |
| Phase 2 | 语义召回：EmbeddingCache + Layer 2 + 增量索引 | 2-3天 |
| Phase 3 | LLM 重排序 + 优化：Layer 3 + 自适应触发 + 性能优化 | 1-2天 |

### 关键设计决策

| 决策点 | 选择 | 理由 |
|--------|------|------|
| 向量存储 | 本地 JSON 缓存 + numpy 内存计算 | 不引入新依赖，百条级记忆足够；千条级以上可切换 FAISS |
| Embedding 模型 | 默认 `all-MiniLM-L6-v2`，可选 API | 80MB 本地模型对桌面应用可接受；离线可用 |
| 召回触发时机 | 每次 `assemble_context()` 都触发 | 延迟可控（<50ms），确保上下文始终包含相关记忆 |
| 跨会话召回 | 默认开启 | 用户偏好应该跨窗口生效 |
| Layer 3 默认 | 关闭 | 增加 1 次 LLM 调用，只在高精度场景开启 |

## Phase 1 实现

### 修改的文件

| 文件 | 改动 |
|------|------|
| `memory_manager.py` | `MemoryEntry` 新增 `importance`(1-5)；`SessionMemory.add()` 接受 `importance`；`MemoryManager` 新增 `get_all_entries()` 跨会话查询和 `search()` 规则搜索 |
| `state.py` | `AgentState` 新增 `session_id` / `session_name` 字段，`to_dict()`/`from_dict()` 支持序列化 |
| `context_manager.py` | 构造函数接受 `recall_pipeline`；`assemble_context()` 新增 `user_query` 参数，自动注入召回记忆 |
| `runtime.py` | 构造函数接受 `recall_pipeline` / `memory_manager` / `recall_enabled`；`run()` 中传递 `user_query` 并调用 `set_memory_tool_context` |
| `session_manager.py` | `create()` 和 `load()` 自动设置 `session_id` / `session_name` |
| `tool_execute.py` | 新增 `add_memory` 和 `recall_memories` 两个工具的 executor 和注册；新增 `set_memory_tool_context()` 全局上下文注入 |

### 新增的文件

| 文件 | 说明 |
|------|------|
| `recall/__init__.py` | 模块入口，导出 `RecallPipeline`, `RecallConfig`, `RecallResult` |
| `recall/layer1_rules.py` | **Layer 1 规则过滤器**：关键词匹配(CJK bigram 感知)、类别匹配、会话亲和度、重要度加权、时间衰减 |
| `recall/pipeline.py` | **RecallPipeline 编排器**：协调各层召回，`recall()` 返回排序结果，`format_for_injection()` 生成上下文注入字符串 |

### 召回流程

```
用户输入 → infer_categories() 推断意图类别
         → Layer1RuleFilter.filter_and_score()
              ├─ keyword 匹配 (CJK bigram + Latin split)
              ├─ category 匹配 (+25 精确, +5 general)
              ├─ session 亲和 (+10)
              ├─ importance 加权 (±12)
              └─ time decay (exp(-λ·age_days))
         → Top-K 排序 + 截断
         → format_for_injection() 格式化
         → 注入到 context messages (第一条 user msg 之后)
```

### 新增的 LLM 工具

- **`add_memory`** — 让 LLM 主动记忆（content, category, importance）
- **`recall_memories`** — 让 LLM 显式搜索历史记忆（query, max_results）

### 关键实现细节

#### CJK 感知分词

中文没有空格分隔，传统 `split()` 无效。实现了字符 bigram 分词：

```python
@staticmethod
def _tokenize(text: str) -> set[str]:
    tokens: set[str] = set()
    # Latin: whitespace-split
    for w in text.split():
        w = w.strip(".,;:!?()[]{}\"'/\\-_*#@")
        if len(w) >= 2:
            tokens.add(w.lower())
    # CJK: character bigrams
    cjk_run: list[str] = []
    for ch in text:
        if '一' <= ch <= '鿿' or '぀' <= ch <= 'ヿ' or '가' <= ch <= '힯':
            cjk_run.append(ch)
        else:
            if len(cjk_run) >= 2:
                for i in range(len(cjk_run) - 1):
                    tokens.add(''.join(cjk_run[i:i + 2]))
            elif len(cjk_run) == 1:
                tokens.add(cjk_run[0])
            cjk_run.clear()
    # Flush trailing CJK run...
    return tokens
```

#### 类别推断映射

```python
CATEGORY_HINT_MAP: dict[str, list[str]] = {
    "偏好": ["preference"], "prefer": ["preference"],
    "记住": ["preference", "decision"],
    "决定": ["decision"], "decide": ["decision"],
    "事实": ["fact"], "数据": ["fact", "data"],
    "代码": ["code"], "code": ["code"],
    "天气": ["weather"], "weather": ["weather"],
    "任务": ["task"], "task": ["task"],
    # ...
}
```

#### 评分公式

```
score = (keyword_score + category_bonus + session_affinity + importance_bonus) * time_decay
```

其中：
- `keyword_score = min(effective_hits * 8, 40)` — 关键词命中，封顶40
- `category_bonus = 25` (精确匹配) 或 `5` (general兜底)
- `session_affinity = 10` (同session)
- `importance_bonus = (importance - 3) * 6` — 范围 -12 到 +12
- `time_decay = exp(-0.01 * age_days)` — 半衰期约69天

### 验证结果

```
=== Test A: Weather query (cross-session) ===
  Categories inferred: ['weather']
  Candidates: 2
  [1] score=14.0 [decision] 我们决定使用 Open-Meteo API 获取天气数据
  [2] score=8.0 [fact] 用户居住在北京

=== Test B: Python project query ===
  Categories inferred: ['code']
  Candidates: 2
  [1] score=18.0 [fact] 项目使用 pip 管理依赖
  [2] score=14.0 [fact] 用户正在开发一个 Python agent 框架

=== Test C: Preference query ===
  Categories inferred: ['data', 'fact', 'preference']
  Candidates: 6
  [1] score=63.0 [preference] 用户偏好使用 JSON 格式存储配置
  [2] score=49.0 [preference] 用户喜欢用摄氏度显示温度

=== Test D: No match query ===
  Candidates: 0
  Empty: True
```

### 配置项

```python
recall_enabled: bool = True           # 总开关
recall_top_k: int = 5                 # 最终注入记忆数
recall_semantic: bool = True          # Layer 2 开关 (Phase 2)
recall_llm_rerank: bool = False       # Layer 3 开关 (Phase 3)
recall_similarity_threshold: float = 0.3  # 最低相似度阈值
recall_time_decay_lambda: float = 0.01   # 时间衰减系数
recall_max_candidates_l1: int = 50    # Layer 1 候选集上限
recall_cross_session: bool = True     # 跨会话召回
```
