from __future__ import annotations

from pathlib import Path
from typing import Tuple

import gradio as gr

from stock_rsi_agent.backtest import evaluate_policy
from stock_rsi_agent.cli import load_bars_json
from stock_rsi_agent.open_world import OpenWorldFeed
from stock_rsi_agent.rsi_loop import RSIEngine

ROOT = Path(__file__).resolve().parent
DATA_BARS = ROOT / "data" / "sample_bars.json"
DATA_EVENTS = ROOT / "data" / "sample_events.json"


def run_rsi_demo(
    rounds: int, train_ratio: float, veto_threshold: float
) -> Tuple[str, str, str]:
    bars = load_bars_json(DATA_BARS)
    feed = OpenWorldFeed.from_json(DATA_EVENTS)
    engine = RSIEngine(bars, feed, train_ratio=float(train_ratio))
    engine.policy.event_veto_threshold = float(veto_threshold)
    reports = engine.run(rounds=int(rounds))

    lines = [
        f"**数据范围**：`{bars[0].date}` ~ `{bars[-1].date}`（共 {len(bars)} 根日线，切分点 `{bars[engine.split_idx].date}`，开放世界事件 {len(feed.events)} 条）",
        "",
        "| 轮次 | 状态 | 验证集收益 | Sharpe | 最大回撤 | 胜率 | 交易数 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    lesson_lines = ["### 归因与记忆库沉淀"]
    for rep in reports:
        vm = rep.val_metrics
        tag = "✅ ACCEPT" if rep.accepted else "⛔ REJECT"
        lines.append(
            f"| Round {rep.round_id} | {tag} | {vm.total_return * 100:+.2f}% | "
            f"{vm.sharpe_ratio:+.3f} | {vm.max_drawdown * 100:.2f}% | "
            f"{vm.hit_rate * 100:.1f}% | {vm.trades} |"
        )
        if rep.new_lessons:
            lesson_lines.append(f"**Round {rep.round_id}（{tag}）**")
            for item in rep.new_lessons:
                lesson_lines.append(f"- {item}")

    p = engine.policy
    lesson_lines.extend(
        [
            "",
            "### 最终收敛策略参数",
            f"- `tech_weight` = `{p.tech_weight}` / `event_weight` = `{p.event_weight}`",
            f"- `buy_threshold` = `{p.buy_threshold}` / `sell_threshold` = `{p.sell_threshold}`",
            f"- `event_veto_threshold` = `{p.event_veto_threshold}` / `stop_loss` = `{p.stop_loss}`",
        ]
    )

    _, _, decisions = evaluate_policy(
        bars, feed, engine.policy, engine.memory, start_idx=max(26, len(bars) - 6)
    )
    dec_lines = [
        "### 最近 5 个交易日 · 三专家投票明细",
        "| 日期 | 动作 | 融合分 | 市场状态 | 专家摘要 / 风控否决 |",
        "| :---: | :---: | :---: | :---: | :--- |",
    ]
    for d in decisions[-5:]:
        detail = d.veto_reason if d.veto_reason else "；".join(
            f"{v.expert[:5]}={v.score:+.2f}" for v in d.votes
        )
        dec_lines.append(
            f"| {d.date} | **{d.action}** | {d.score:+.3f} | `{d.regime}` | {detail} |"
        )

    return "\n".join(lines), "\n".join(lesson_lines), "\n".join(dec_lines)


with gr.Blocks(title="stock_rsi_agent — 股票专家 Agent 数字分身") as demo:
    gr.Markdown(
        """
# stock_rsi_agent — 股票专家 Agent 数字分身（RSI + 开放世界）
**魔搭 AI 公开赛 2027 · 课题 4.2 参赛在线演示** | [GitHub 开源仓库](https://github.com/gongbaojiding-1123/stock_rsi_agent) | [关联技术指标库 moon_ta](https://github.com/gongbaojiding-1123/moon_ta)

纯 Python 零依赖实现：**结构化量价 + 严格防未来函数开放世界事件流** 双通道输入，**技术 / 事件 / 风控** 三角色专家数字分身投票融合，并按 Walk-Forward 滚动验证执行 **RSI 递归自我改进**（仅在验证集夏普提升且回撤未超限时接受更新）。
"""
    )

    with gr.Row():
        rounds_in = gr.Slider(1, 5, value=3, step=1, label="RSI 迭代轮数")
        split_in = gr.Slider(0.55, 0.75, value=0.65, step=0.05, label="训练 / 验证切分比例")
        veto_in = gr.Slider(-0.70, -0.20, value=-0.45, step=0.05, label="负面事件否决阈值")
    run_btn = gr.Button("运行 Walk-Forward RSI 复盘", variant="primary")

    out_table = gr.Markdown()
    out_lessons = gr.Markdown()
    out_decisions = gr.Markdown()

    run_btn.click(run_rsi_demo, [rounds_in, split_in, veto_in], [out_table, out_lessons, out_decisions])
    demo.load(run_rsi_demo, [rounds_in, split_in, veto_in], [out_table, out_lessons, out_decisions])


if __name__ == "__main__":
    demo.launch()
