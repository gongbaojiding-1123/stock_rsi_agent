# stock_rsi_agent

**魔搭 AI 公开赛 2027 · 课题 4.2《基于 RSI 和开放世界的面向股票预测的股票专家 Agent 数字分身》**  
*Zero-dependency Python framework implementing an Open-World Stock Expert Digital Twin with Walk-Forward Recursive Self-Improvement (RSI).*

[![CI](https://github.com/gongbaojiding-1123/stock_rsi_agent/actions/workflows/ci.yml/badge.svg)](https://github.com/gongbaojiding-1123/stock_rsi_agent/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

---

## 核心架构 / Architecture

本项目为**零外部依赖纯 Python 实现**（无需本地 GPU，内置 260 根真实格式 A 股日线与 14 条带时间戳的开放世界事件，开箱可复现），并支持通过 `DASHSCOPE_API_KEY` / `OPENAI_API_KEY` 可选接入 Qwen / ModelScope / OpenAI 兼容大模型进行复盘点评。

1. **双通道输入（严格防未来函数）**：
   - **结构化量价通道（`indicators.py`）**：`SMA`、`EMA`、Wilder `RSI`、`MACD`、`ATR`、布林带与市场状态识别（`uptrend` / `downtrend` / `sideways` / `high_vol`）。
   - **开放世界事件通道（`open_world.py`）**：严格执行 `event.date <= bar.date` 过滤，对财报、政策、宏观与板块冲击做时间衰减加权情绪聚合。
2. **三角色股票专家数字分身（`experts.py`）**：
   - `TechnicalExpert`：综合趋势、动量与布林带位置打分。
   - `EventSentimentExpert`：输出近期开放世界事件的情绪分与置信度。
   - `RiskArbiterExpert`：融合专家投票、市场状态记忆修正与硬风控否决（高波动熔断 / 负面事件否决）。
3. **RSI 递归自我改进闭环（`rsi_loop.py` + `memory.py`）**：
   - 按时间严格切分 **Train / Validation（Walk-Forward）**。
   - 每轮对亏损交易自动归因（`EVENT_SHOCK` / `VOLATILITY_TRAP` / `FALSE_BREAKOUT` / `SIGNAL_LAG`），沉淀带遗忘衰减的 `StrategyMemory` 并生成候选策略变异。
   - **严格接受门槛**：仅当验证集 **`Sharpe` 提升且 `MaxDD` 未超容忍度** 时才接受更新，防止过拟合退化。

---

## 快速开始 / Quick Start

```bash
# 运行全部单元测试
python -m unittest discover -s tests -v

# 运行 3 轮 RSI Walk-Forward 自改进评估并导出报告
python -m stock_rsi_agent.cli --rounds 3 --out rsi_report.json
```

也可直接传入自己的日线 JSON（`[date, open, close, high, low, volume]` 格式）：

```bash
python -m stock_rsi_agent.cli --data path/to/bars.json --events path/to/events.json --rounds 4
```

### 可选接入大模型（Qwen / ModelScope / OpenAI 兼容端点）

```bash
export DASHSCOPE_API_KEY="sk-..."
export LLM_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions"
export LLM_MODEL="qwen-plus"
```

---

## 关联开源底座

- ModelScope 创空间在线演示：[modelscope.cn/studios/gongbaojiding12/stock_rsi_agent](https://modelscope.cn/studios/gongbaojiding12/stock_rsi_agent)
- 同作者纯 MoonBit 零依赖技术分析与流式指标库：[gongbaojiding-1123/moon_ta](https://github.com/gongbaojiding-1123/moon_ta)
- ModelScope 个人主页：[modelscope.cn/profile/gongbaojiding12](https://modelscope.cn/profile/gongbaojiding12)

---

## 许可证 / License

本项目采用 [Apache-2.0](LICENSE) 开源许可证。
