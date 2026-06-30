# Question 1: Agent 达到 max_turns 后的行为问题 & 实时天气工具实现

**日期**: 2026-06-30

---

## 问题 1：agent 达到 max_turns 后还能继续对话吗？

### 原始问题

用户发现当 agent 达到 `max_turns`（默认 10）后，发送下一条消息时 agent 仍然返回同样的 max_turns 错误，无法继续对话：

```
You [auto-d46c1545]> 你好
Agent> (Agent stopped after 10 turns without a final answer. Try a simpler query or increase max_turns.)
```

### 初步分析

从代码上看，`AgentState.begin_query()` 在每次 `Agent.run()` 调用时都会将 turn 计数器重置为 0：

- [agent_loop.py:101-103](agent_loop.py#L101-L103)：ephemeral 路径调用 `state.begin_query()`
- [agent_loop.py:115](agent_loop.py#L115)：session 路径调用 `state.begin_query()`
- [agent_loop.py:146](agent_loop.py#L146)：one-shot 路径调用 `state.begin_query()`

[state.py:81-89](state.py#L81-L89)：
```python
def begin_query(self) -> None:
    self._turn = 0
    self._steps.clear()
```

逻辑上每次新消息都应该有全新的 turn 预算。

### 根因分析

通过深入追踪找到了两个实际问题：

#### 根因 1（关键）：消息历史中缺少中断标记

[runtime.py:581-594](runtime.py#L581-L594) — 当 turn 预算耗尽时，错误消息只通过 `return` 返回给 REPL 显示，**没有写入 `state.messages`**。

这导致：
1. 对话历史停留在 `user[tool_result]`（未完成的工具调用链）
2. 用户发下一条消息时，出现**两个连续的 user 角色消息**：`user[tool_result]` + `user["新消息"]`
3. Anthropic API 要求 user/assistant **严格交替**，连续同角色消息会导致 API 报错或 LLM 行为异常（模型看到未完成的工具链，倾向于继续旧任务而非响应用户新消息）

**修复前**：`... user[tool_result], user["新消息"]` ❌ 角色不交替

**修复后**：`... user[tool_result], assistant[中断提示], user["新消息"]` ✓ 角色正确交替

#### 根因 2：上下文压缩时独立 user 消息被静默丢弃

[context_manager.py:188-205](context_manager.py#L188-L205) — `_assemble_compressed()` 中，不在 turn-pair 内的独立 user 消息被 `pass` 丢弃。

在长对话触发上下文压缩时（token 超过 `max_context_tokens`），用户的新消息会完全丢失，LLM 根本看不到用户说了什么。

### 修复内容

#### 修复 1：[runtime.py:581-600](runtime.py#L581-L600)

在返回错误前，将错误消息作为 `assistant` 消息写入 `state.messages`：

```python
# 将中断信息写入消息历史，确保：
# 1. LLM 看到清晰的任务边界——知道之前的任务已被中断
# 2. user/assistant 角色正确交替
state.add_assistant_message([{"type": "text", "text": error_msg}])
```

#### 修复 2：[context_manager.py:188-231](context_manager.py#L188-L231)

将不在 turn-pair 内的独立 user 消息收集到 `trailing_user_msgs` 列表，追加到压缩结果末尾：

```python
trailing_user_msgs: list[dict[str, Any]] = []
while i < len(messages):
    if messages[i]["role"] == "assistant":
        # ... 配对逻辑 ...
    else:
        # 保留独立 user 消息（如 max_turns 中断后的新查询）
        trailing_user_msgs.append(messages[i])
    i += 1
# ...
result.extend(trailing_user_msgs)  # 追加到结果末尾
```

---

## 问题 2：怎么实现访问网站获取实时天气的工具？

### 原始问题

项目中原有的 `get_weather` 工具使用的是 mock 数据（`_MOCK_WEATHER` 字典），只支持 6 个城市。用户希望实现真正从网站获取实时天气。

### 方案选择

| 方案 | 需要 API Key | 数据格式 | 特点 |
|------|-------------|----------|------|
| **Open-Meteo** ✓ 选用 | 不需要 | JSON | 免费，数据全面，全球覆盖 |
| wttr.in | 不需要 | 文本/JSON | 最简单，curl 即可 |
| OpenWeatherMap | 需要注册 | JSON | 行业标准，有限额 |

最终选择 **Open-Meteo**：免费、无需注册、数据专业、全球覆盖。

### 实现架构

两步流程：

```
用户输入 "Tokyo"
     │
     ▼
Step 1: Geocoding API（城市名 → 坐标）
  GET https://geocoding-api.open-meteo.com/v1/search?name=Tokyo&count=1
     │
     ▼  {"results": [{"latitude": 35.7, "longitude": 139.7, ...}]}
     │
Step 2: Weather API（坐标 → 天气）
  GET https://api.open-meteo.com/v1/forecast?latitude=35.7&longitude=139.7&current=...
     │
     ▼  {"current": {"temperature_2m": 27.2, "wind_speed_10m": 4.6, ...}}
     │
格式化输出
     │
     ▼
"Weather for Tokyo, Tokyo, Japan:
  Condition:   Partly cloudy
  Temperature: 27.2°C (feels like 30.9°C)
  Humidity:    69%
  Wind:        4.6 km/h NE"
```

### 涉及文件

**修改：**[tool_execute.py:156-259](tool_execute.py#L156-L259)

1. **`_WMO_WEATHER_CODES`** — WMO 天气码 → 人类可读描述（0=晴天, 61=小雨, 95=雷暴 等）
2. **`_wind_direction()`** — 将风向角度（0-360°）转为指南针缩写（N/NE/E/SE/S/SW/W/NW 等 16 个方向）
3. **`_execute_weather()`** — 核心逻辑：
   - 用 `urllib.request`（标准库）发 HTTP GET 请求
   - 先调 Geocoding API 将城市名转为经纬度
   - 再调 Weather API 获取实时数据（温度、体感温度、湿度、风速、风向、天气码）
   - 格式化后返回多行文本
4. **`register_all_tools()`** 中的 `get_weather` 描述更新为 `"Get real-time weather for a city via Open-Meteo (free API)"`

### 边界处理

- 网络错误 → `"Error: network request failed while geocoding..."`
- 城市未找到 → `"No location found for 'xxx'. Try a more specific city name."`
- API 返回无效数据 → `"Error: no current weather data available for..."`
- 空输入 → `"Error: city name is required."`

---

## 涉及文件汇总

| 文件 | 修改类型 | 说明 |
|------|---------|------|
| [runtime.py](runtime.py#L581-L600) | 修复 | max_turns 耗尽时将错误写入消息历史 |
| [context_manager.py](context_manager.py#L188-L231) | 修复 | 压缩时保留独立 user 消息 |
| [tool_execute.py](tool_execute.py#L156-L259) | 新增功能 | 真实天气工具（Open-Meteo API） |
