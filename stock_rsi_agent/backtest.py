from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

from .experts import EventSentimentExpert, RiskArbiterExpert, TechnicalExpert
from .indicators import precompute_features
from .memory import StrategyMemory
from .open_world import OpenWorldFeed
from .types import AgentPolicy, BacktestMetrics, Bar, Decision


def evaluate_policy(
    bars: List[Bar],
    feed: OpenWorldFeed,
    policy: AgentPolicy,
    memory: StrategyMemory,
    start_idx: int = 26,
    end_idx: int | None = None,
) -> Tuple[BacktestMetrics, List[Dict[str, Any]], List[Decision]]:
    """Run strict chronological long-only backtest with zero look-ahead."""
    n = len(bars)
    stop_idx = n if end_idx is None else min(n, end_idx)
    features = precompute_features(bars)
    tech = TechnicalExpert()
    evt = EventSentimentExpert()
    arbiter = RiskArbiterExpert()

    cash = 1.0
    shares = 0.0
    entry_price = 0.0
    entry_date = ""
    entry_regime = "sideways"
    entry_event_score = 0.0
    in_pos = False
    equity: List[float] = []
    trade_traces: List[Dict[str, Any]] = []
    decisions: List[Decision] = []

    for i in range(max(0, start_idx), stop_idx):
        bar = bars[i]
        tv = tech.evaluate(bars, features, i, policy)
        ev = evt.evaluate(bar.date, feed, policy)
        dec = arbiter.decide(bars, features, i, tv, ev, policy, memory)
        decisions.append(dec)

        # Check stop-loss while in position
        stop_hit = in_pos and bar.close <= entry_price * (1.0 - policy.stop_loss)

        if dec.action == "BUY" and not in_pos and bar.close > 0:
            shares = cash / bar.close
            entry_price = bar.close
            entry_date = bar.date
            entry_regime = dec.regime
            entry_event_score = ev.score
            cash = 0.0
            in_pos = True
        elif in_pos and (dec.action == "SELL" or stop_hit):
            pnl = (bar.close - entry_price) / entry_price
            cash = shares * bar.close
            shares = 0.0
            in_pos = False
            trade_traces.append(
                {
                    "entry_date": entry_date,
                    "exit_date": bar.date,
                    "entry_price": entry_price,
                    "exit_price": bar.close,
                    "pnl": pnl,
                    "regime": entry_regime,
                    "entry_event_score": entry_event_score,
                    "exit_veto": dec.veto_reason,
                    "stop_hit": stop_hit,
                }
            )

        equity.append(shares * bar.close if in_pos else cash)

    if in_pos and stop_idx > 0:
        last_close = bars[stop_idx - 1].close
        pnl = (last_close - entry_price) / entry_price
        trade_traces.append(
            {
                "entry_date": entry_date,
                "exit_date": bars[stop_idx - 1].date,
                "entry_price": entry_price,
                "exit_price": last_close,
                "pnl": pnl,
                "regime": entry_regime,
                "entry_event_score": entry_event_score,
                "exit_veto": "MARK_TO_MARKET",
                "stop_hit": False,
            }
        )

    metrics = _compute_metrics(equity, trade_traces)
    return metrics, trade_traces, decisions


def _compute_metrics(
    equity: List[float], trades: List[Dict[str, Any]]
) -> BacktestMetrics:
    if len(equity) < 2 or equity[0] <= 0:
        return BacktestMetrics(0.0, 0.0, 0.0, 0.0, 0, 0.0)
    total_ret = (equity[-1] - equity[0]) / equity[0]
    peak = equity[0]
    max_dd = 0.0
    daily_rets: List[float] = []
    for i in range(1, len(equity)):
        if equity[i] > peak:
            peak = equity[i]
        if peak > 0:
            dd = (peak - equity[i]) / peak
            if dd > max_dd:
                max_dd = dd
        if equity[i - 1] > 0:
            daily_rets.append((equity[i] - equity[i - 1]) / equity[i - 1])

    sharpe = 0.0
    if len(daily_rets) >= 2:
        mean = sum(daily_rets) / len(daily_rets)
        var = sum((r - mean) ** 2 for r in daily_rets) / (len(daily_rets) - 1)
        sd = math.sqrt(var)
        if sd > 0:
            sharpe = (mean / sd) * math.sqrt(252.0)

    wins = sum(1 for t in trades if t["pnl"] > 0)
    hit_rate = wins / len(trades) if trades else 0.0
    avg_ret = sum(t["pnl"] for t in trades) / len(trades) if trades else 0.0
    return BacktestMetrics(total_ret, sharpe, max_dd, hit_rate, len(trades), avg_ret)
