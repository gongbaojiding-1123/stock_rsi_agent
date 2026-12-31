from __future__ import annotations

import copy
import json
import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr

ROOT = Path(__file__).resolve().parent


def _resolve_file(name: str) -> Optional[Path]:
    for candidate in (ROOT / "data" / name, ROOT / name):
        if candidate.is_file():
            return candidate
    return None


def _try_import_package():
    try:
        from stock_rsi_agent.backtest import evaluate_policy as pkg_eval
        from stock_rsi_agent.cli import load_bars_json as pkg_load_bars
        from stock_rsi_agent.open_world import OpenWorldFeed as pkg_feed
        from stock_rsi_agent.rsi_loop import RSIEngine as pkg_engine

        return pkg_eval, pkg_load_bars, pkg_feed, pkg_engine
    except ModuleNotFoundError:
        return None


_PKG = _try_import_package()


# --- Self-contained fallback (works even when ModelScope flattens subdirectories) ---
@dataclass(frozen=True)
class _Bar:
    date: str
    open: float
    close: float
    high: float
    low: float
    volume: float


@dataclass(frozen=True)
class _Event:
    date: str
    category: str
    title: str
    sentiment: float
    impact: float


@dataclass
class _Vote:
    expert: str
    score: float
    confidence: float
    rationale: str


@dataclass
class _Decision:
    date: str
    action: str
    score: float
    regime: str
    votes: List[_Vote] = field(default_factory=list)
    veto_reason: str = ""


@dataclass
class _Policy:
    tech_weight: float = 0.60
    event_weight: float = 0.40
    buy_threshold: float = 0.18
    sell_threshold: float = -0.15
    rsi_overbought: float = 72.0
    rsi_oversold: float = 32.0
    event_veto_threshold: float = -0.45
    max_vol_ratio: float = 0.055
    stop_loss: float = 0.06
    lookback_event_days: int = 10


@dataclass
class _Lesson:
    regime: str
    cause: str
    summary: str
    score_adjustment: float
    weight: float = 1.0


@dataclass
class _Metrics:
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    hit_rate: float
    trades: int


@dataclass
class _Report:
    round_id: int
    accepted: bool
    val_metrics: _Metrics
    new_lessons: List[str] = field(default_factory=list)


def _sma(vals: List[float], p: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(vals)
    if p <= 0 or p > len(vals):
        return out
    s = 0.0
    for i, v in enumerate(vals):
        s += v
        if i >= p:
            s -= vals[i - p]
        if i >= p - 1:
            out[i] = s / p
    return out


def _ema(vals: List[float], p: int) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(vals)
    if p <= 0 or p > len(vals):
        return out
    k = 2.0 / (p + 1.0)
    prev = sum(vals[:p]) / p
    out[p - 1] = prev
    for i in range(p, len(vals)):
        prev = (vals[i] - prev) * k + prev
        out[i] = prev
    return out


def _rsi(vals: List[float], p: int = 14) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(vals)
    if p <= 0 or len(vals) <= p:
        return out
    g, l = 0.0, 0.0
    for i in range(1, p + 1):
        d = vals[i] - vals[i - 1]
        if d > 0:
            g += d
        else:
            l -= d
    ag, al = g / p, l / p
    out[p] = (50.0 if ag == 0 else 100.0) if al == 0 else (100.0 - 100.0 / (1.0 + ag / al))
    for i in range(p + 1, len(vals)):
        d = vals[i] - vals[i - 1]
        ag = (ag * (p - 1) + (d if d > 0 else 0.0)) / p
        al = (al * (p - 1) + (-d if d < 0 else 0.0)) / p
        out[i] = (50.0 if ag == 0 else 100.0) if al == 0 else (100.0 - 100.0 / (1.0 + ag / al))
    return out


def _atr(bars: List[_Bar], p: int = 14) -> List[Optional[float]]:
    out: List[Optional[float]] = [None] * len(bars)
    if p <= 0 or p > len(bars):
        return out
    tr = [bars[0].high - bars[0].low]
    for i in range(1, len(bars)):
        pc = bars[i - 1].close
        b = bars[i]
        tr.append(max(b.high - b.low, abs(b.high - pc), abs(b.low - pc)))
    prev = sum(tr[:p]) / p
    out[p - 1] = prev
    for i in range(p, len(bars)):
        prev = (prev * (p - 1) + tr[i]) / p
        out[i] = prev
    return out


def _generate_fallback_data() -> Tuple[List[_Bar], List[_Event]]:
    bars: List[_Bar] = []
    dt = datetime(2025, 12, 1)
    price = 6.2
    for i in range(240):
        while dt.weekday() >= 5:
            dt += timedelta(days=1)
        wave = math.sin(i / 7.5) * 0.014 + math.cos(i / 19.0) * 0.008
        nxt = max(2.0, price * (1.0 + wave))
        hi = max(price, nxt) * 1.012
        lo = min(price, nxt) * 0.988
        bars.append(_Bar(dt.strftime("%Y-%m-%d"), price, nxt, hi, lo, 120000.0 + (i % 9) * 15000.0))
        price = nxt
        dt += timedelta(days=1)
    events = [
        _Event(bars[i].date, "earnings" if i % 36 == 12 else "macro", "示例开放世界事件", 0.55 if i % 36 == 12 else -0.50, 0.68)
        for i in range(12, len(bars), 18)
    ]
    return bars, events


class _InlineFeed:
    def __init__(self, events: List[_Event]) -> None:
        self.events = sorted(events, key=lambda e: e.date)

    def aggregate_signal(self, as_of: str, lookback_days: int = 10) -> Tuple[float, float, List[_Event]]:
        cutoff = datetime.strptime(as_of[:10], "%Y-%m-%d")
        evs = []
        ws, wt = 0.0, 0.0
        for ev in self.events:
            edt = datetime.strptime(ev.date[:10], "%Y-%m-%d")
            if edt > cutoff:
                continue
            age = (cutoff - edt).days
            if 0 <= age <= lookback_days:
                evs.append(ev)
                w = max(0.05, ev.impact) * max(0.2, 1.0 - age / max(1.0, float(lookback_days + 1)))
                ws += ev.sentiment * w
                wt += w
        if not evs:
            return 0.0, 0.0, []
        return max(-1.0, min(1.0, ws / wt)), min(1.0, wt / 1.2), evs


def _inline_eval(
    bars: List[_Bar],
    feed: _InlineFeed,
    policy: _Policy,
    lessons: List[_Lesson],
    start_idx: int,
    end_idx: int,
) -> Tuple[_Metrics, List[Dict[str, Any]], List[_Decision]]:
    closes = [b.close for b in bars]
    s5, s15, s20 = _sma(closes, 5), _sma(closes, 15), _sma(closes, 20)
    r14, a14 = _rsi(closes, 14), _atr(bars, 14)
    cash, shares, entry_p, in_pos = 1.0, 0.0, 0.0, False
    entry_ev, entry_reg = 0.0, "sideways"
    equity: List[float] = []
    trades: List[Dict[str, Any]] = []
    decisions: List[_Decision] = []

    for i in range(max(0, start_idx), min(len(bars), end_idx)):
        b = bars[i]
        a = a14[i]
        if a is not None and b.close > 0 and (a / b.close) >= 0.042:
            reg = "high_vol"
        elif s5[i] is not None and s20[i] is not None and s20[i]:
            sp = (s5[i] - s20[i]) / s20[i]  # type: ignore[operator]
            reg = "uptrend" if sp > 0.015 else ("downtrend" if sp < -0.015 else "sideways")
        else:
            reg = "sideways"

        sigs = []
        if s5[i] is not None and s15[i] is not None and s15[i]:
            sigs.append(max(-1.0, min(1.0, ((s5[i] - s15[i]) / s15[i]) * 18.0)))  # type: ignore[operator]
        if r14[i] is not None:
            rv = r14[i]  # type: ignore[assignment]
            sigs.append(0.75 if rv <= policy.rsi_oversold else (-0.75 if rv >= policy.rsi_overbought else (50.0 - rv) / 50.0 * 0.25))
        t_score = sum(sigs) / len(sigs) if sigs else 0.0
        e_score, e_conf, _ = feed.aggregate_signal(b.date, policy.lookback_event_days)
        mem_adj = max(-0.25, min(0.25, sum(l.score_adjustment * l.weight for l in lessons if l.regime in (reg, "all"))))
        tw = max(1e-6, policy.tech_weight + policy.event_weight)
        fused = max(-1.0, min(1.0, (t_score * policy.tech_weight + e_score * policy.event_weight) / tw + mem_adj))

        veto = ""
        vr = (a / b.close) if (a is not None and b.close > 0) else 0.0
        if vr > policy.max_vol_ratio:
            veto = f"高波动熔断(ATR/C={vr * 100:.2f}%)"
        elif e_score <= policy.event_veto_threshold and e_conf >= 0.45:
            veto = f"负面事件否决(score={e_score:.2f})"

        if veto:
            act = "SELL" if fused < 0 else "HOLD"
        elif fused >= policy.buy_threshold:
            act = "BUY"
        elif fused <= policy.sell_threshold:
            act = "SELL"
        else:
            act = "HOLD"

        decisions.append(
            _Decision(
                b.date,
                act,
                fused,
                reg,
                [_Vote("Tech", t_score, 0.7, ""), _Vote("Event", e_score, e_conf, ""), _Vote("Risk", fused, 0.7, veto)],
                veto,
            )
        )
        stop_hit = in_pos and b.close <= entry_p * (1.0 - policy.stop_loss)
        if act == "BUY" and not in_pos and b.close > 0:
            shares, entry_p, cash, in_pos, entry_ev, entry_reg = cash / b.close, b.close, 0.0, True, e_score, reg
        elif in_pos and (act == "SELL" or stop_hit):
            pnl = (b.close - entry_p) / entry_p
            cash, shares, in_pos = shares * b.close, 0.0, False
            trades.append({"pnl": pnl, "entry_ev": entry_ev, "regime": entry_reg, "veto": veto, "stop_hit": stop_hit})
        equity.append(shares * b.close if in_pos else cash)

    if in_pos and end_idx > 0:
        lc = bars[min(len(bars), end_idx) - 1].close
        trades.append({"pnl": (lc - entry_p) / entry_p, "entry_ev": entry_ev, "regime": entry_reg, "veto": "", "stop_hit": False})

    if len(equity) < 2 or equity[0] <= 0:
        return _Metrics(0.0, 0.0, 0.0, 0.0, 0), trades, decisions
    tot = (equity[-1] - equity[0]) / equity[0]
    peak, mdd = equity[0], 0.0
    rets = []
    for i in range(1, len(equity)):
        peak = max(peak, equity[i])
        mdd = max(mdd, (peak - equity[i]) / peak)
        if equity[i - 1] > 0:
            rets.append((equity[i] - equity[i - 1]) / equity[i - 1])
    sharpe = 0.0
    if len(rets) >= 2:
        mu = sum(rets) / len(rets)
        sd = math.sqrt(sum((r - mu) ** 2 for r in rets) / (len(rets) - 1))
        if sd > 0:
            sharpe = (mu / sd) * math.sqrt(252.0)
    wins = sum(1 for t in trades if t["pnl"] > 0)
    return _Metrics(tot, sharpe, mdd, wins / len(trades) if trades else 0.0, len(trades)), trades, decisions


def _run_inline_demo(rounds: int, train_ratio: float, veto_threshold: float) -> Tuple[str, str, str]:
    bars_path = _resolve_file("sample_bars.json")
    events_path = _resolve_file("sample_events.json")
    if bars_path and events_path:
        bars = [_Bar(str(r[0]), float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])) for r in json.loads(bars_path.read_text(encoding="utf-8"))]
        events = [_Event(str(e["date"]), str(e.get("category", "macro")), str(e.get("title", "")), float(e.get("sentiment", 0.0)), float(e.get("impact", 0.5))) for e in json.loads(events_path.read_text(encoding="utf-8"))]
    else:
        bars, events = _generate_fallback_data()

    feed = _InlineFeed(events)
    split = max(40, min(len(bars) - 30, int(len(bars) * float(train_ratio))))
    policy = _Policy(event_veto_threshold=float(veto_threshold))
    lessons: List[_Lesson] = []

    _, b_trades, _ = _inline_eval(bars, feed, policy, lessons, 26, split)
    b_val, _, _ = _inline_eval(bars, feed, policy, lessons, split, len(bars))
    reports = [_Report(0, True, b_val, [])]
    cur_val, cur_trades = b_val, b_trades

    for r in range(1, int(rounds) + 1):
        new_l: List[_Lesson] = []
        losses = [t for t in cur_trades if t["pnl"] < 0]
        if losses:
            new_l.append(_Lesson("all", "EVENT_SHOCK", f"Round {r}: 归因 {len(losses)} 笔亏损，提高风控门槛", -0.06))
        cand_lessons = copy.deepcopy(lessons)
        for l in new_l:
            for ex in cand_lessons:
                ex.weight *= 0.92
            cand_lessons.append(l)
        cand_p = copy.deepcopy(policy)
        if r % 3 == 1:
            cand_p.buy_threshold = round(min(0.45, policy.buy_threshold + 0.05), 3)
            cand_p.event_weight = round(min(0.65, policy.event_weight + 0.08), 3)
            cand_p.tech_weight = round(1.0 - cand_p.event_weight, 3)
        elif r % 3 == 2:
            cand_p.rsi_oversold = round(max(22.0, policy.rsi_oversold - 3.0), 1)
            cand_p.stop_loss = round(max(0.03, policy.stop_loss - 0.01), 3)
        else:
            cand_p.max_vol_ratio = round(max(0.03, policy.max_vol_ratio - 0.008), 3)

        _, c_trades, _ = _inline_eval(bars, feed, cand_p, cand_lessons, 26, split)
        c_val, _, _ = _inline_eval(bars, feed, cand_p, cand_lessons, split, len(bars))
        acc = c_val.sharpe_ratio > cur_val.sharpe_ratio and c_val.max_drawdown <= cur_val.max_drawdown + 0.01
        if acc:
            policy, lessons, cur_val, cur_trades = cand_p, cand_lessons, c_val, c_trades
        reports.append(_Report(r, acc, c_val, [f"[{x.cause}] {x.summary}" for x in new_l]))

    lines = [
        f"**数据范围**：`{bars[0].date}` ~ `{bars[-1].date}`（共 {len(bars)} 根日线，切分点 `{bars[split].date}`，开放世界事件 {len(feed.events)} 条）",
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

    lesson_lines.extend(
        [
            "",
            "### 最终收敛策略参数",
            f"- `tech_weight` = `{policy.tech_weight}` / `event_weight` = `{policy.event_weight}`",
            f"- `buy_threshold` = `{policy.buy_threshold}` / `sell_threshold` = `{policy.sell_threshold}`",
            f"- `event_veto_threshold` = `{policy.event_veto_threshold}` / `stop_loss` = `{policy.stop_loss}`",
        ]
    )

    _, _, decisions = _inline_eval(bars, feed, policy, lessons, max(26, len(bars) - 6), len(bars))
    dec_lines = [
        "### 最近 5 个交易日 · 三专家投票明细",
        "| 日期 | 动作 | 融合分 | 市场状态 | 专家摘要 / 风控否决 |",
        "| :---: | :---: | :---: | :---: | :--- |",
    ]
    for d in decisions[-5:]:
        detail = d.veto_reason if d.veto_reason else "；".join(f"{v.expert}={v.score:+.2f}" for v in d.votes)
        dec_lines.append(f"| {d.date} | **{d.action}** | {d.score:+.3f} | `{d.regime}` | {detail} |")
    return "\n".join(lines), "\n".join(lesson_lines), "\n".join(dec_lines)


def run_rsi_demo(rounds: int, train_ratio: float, veto_threshold: float) -> Tuple[str, str, str]:
    bars_path = _resolve_file("sample_bars.json")
    events_path = _resolve_file("sample_events.json")
    if _PKG is not None and bars_path and events_path:
        pkg_eval, pkg_load_bars, pkg_feed, pkg_engine = _PKG
        bars = pkg_load_bars(bars_path)
        feed = pkg_feed.from_json(events_path)
        engine = pkg_engine(bars, feed, train_ratio=float(train_ratio))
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

        _, _, decisions = pkg_eval(bars, feed, engine.policy, engine.memory, start_idx=max(26, len(bars) - 6))
        dec_lines = [
            "### 最近 5 个交易日 · 三专家投票明细",
            "| 日期 | 动作 | 融合分 | 市场状态 | 专家摘要 / 风控否决 |",
            "| :---: | :---: | :---: | :---: | :--- |",
        ]
        for d in decisions[-5:]:
            detail = d.veto_reason if d.veto_reason else "；".join(f"{v.expert[:5]}={v.score:+.2f}" for v in d.votes)
            dec_lines.append(f"| {d.date} | **{d.action}** | {d.score:+.3f} | `{d.regime}` | {detail} |")
        return "\n".join(lines), "\n".join(lesson_lines), "\n".join(dec_lines)

    return _run_inline_demo(rounds, train_ratio, veto_threshold)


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
