from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

from .backtest import evaluate_policy
from .memory import StrategyMemory
from .open_world import OpenWorldFeed
from .types import AgentPolicy, Bar, MemoryLesson, RSIRoundReport


def _attribute_losses(
    trades: List[Dict[str, Any]], round_id: int
) -> List[MemoryLesson]:
    """Classify losing trades and emit structured regime lessons."""
    lessons: List[MemoryLesson] = []
    losses = [t for t in trades if t["pnl"] < 0]
    if not losses:
        return lessons

    shock_losses = [t for t in losses if t["entry_event_score"] < -0.2 or t["exit_veto"]]
    vol_losses = [t for t in losses if t["stop_hit"] or t["regime"] == "high_vol"]
    sideways_losses = [t for t in losses if t["regime"] == "sideways"]

    if shock_losses:
        lessons.append(
            MemoryLesson(
                regime="all",
                cause="EVENT_SHOCK",
                summary=f"Round {round_id}: 负面事件窗口期发生 {len(shock_losses)} 笔亏损，提高事件否决敏感度",
                score_adjustment=-0.06,
                created_round=round_id,
            )
        )
    if vol_losses:
        lessons.append(
            MemoryLesson(
                regime="high_vol",
                cause="VOLATILITY_TRAP",
                summary=f"Round {round_id}: 高波动触发 {len(vol_losses)} 笔回撤，收紧入场阈值",
                score_adjustment=-0.08,
                created_round=round_id,
            )
        )
    if sideways_losses:
        lessons.append(
            MemoryLesson(
                regime="sideways",
                cause="FALSE_BREAKOUT",
                summary=f"Round {round_id}: 震荡市出现 {len(sideways_losses)} 笔假突破亏损，降低追高倾向",
                score_adjustment=-0.05,
                created_round=round_id,
            )
        )
    if not lessons:
        lessons.append(
            MemoryLesson(
                regime="downtrend",
                cause="SIGNAL_LAG",
                summary=f"Round {round_id}: 趋势滞后导致 {len(losses)} 笔亏损，略微调高买入确认门槛",
                score_adjustment=-0.04,
                created_round=round_id,
            )
        )
    return lessons


def _mutate_policy(base: AgentPolicy, round_id: int) -> AgentPolicy:
    """Generate deterministic candidate policy mutations for RSI verification."""
    cand = copy.deepcopy(base)
    step = round_id % 3
    if step == 1:
        cand.buy_threshold = round(min(0.45, base.buy_threshold + 0.05), 3)
        cand.event_weight = round(min(0.65, base.event_weight + 0.08), 3)
        cand.tech_weight = round(1.0 - cand.event_weight, 3)
    elif step == 2:
        cand.rsi_oversold = round(max(22.0, base.rsi_oversold - 3.0), 1)
        cand.event_veto_threshold = round(min(-0.25, base.event_veto_threshold + 0.08), 3)
        cand.stop_loss = round(max(0.03, base.stop_loss - 0.01), 3)
    else:
        cand.sell_threshold = round(max(-0.35, base.sell_threshold + 0.04), 3)
        cand.max_vol_ratio = round(max(0.03, base.max_vol_ratio - 0.008), 3)
        cand.buy_threshold = round(min(0.45, base.buy_threshold + 0.03), 3)
    return cand


class RSIEngine:
    """Walk-Forward Recursive Self-Improvement engine with strict acceptance gate."""

    def __init__(
        self,
        bars: List[Bar],
        feed: OpenWorldFeed,
        train_ratio: float = 0.65,
        dd_tolerance: float = 0.01,
    ) -> None:
        self.bars = bars
        self.feed = feed
        self.split_idx = max(40, min(len(bars) - 30, int(len(bars) * train_ratio)))
        self.dd_tolerance = dd_tolerance
        self.policy = AgentPolicy()
        self.memory = StrategyMemory()
        self.reports: List[RSIRoundReport] = []

    def run(self, rounds: int = 3) -> List[RSIRoundReport]:
        # Round 0: Baseline evaluation
        base_train, base_trades, _ = evaluate_policy(
            self.bars, self.feed, self.policy, self.memory, start_idx=26, end_idx=self.split_idx
        )
        base_val, _, _ = evaluate_policy(
            self.bars, self.feed, self.policy, self.memory, start_idx=self.split_idx, end_idx=len(self.bars)
        )
        self.reports = [
            RSIRoundReport(
                round_id=0,
                accepted=True,
                reason="baseline_established",
                train_metrics=base_train,
                val_metrics=base_val,
                policy=copy.deepcopy(self.policy),
                new_lessons=[],
            )
        ]

        current_val = base_val
        current_train_trades = base_trades

        for r in range(1, rounds + 1):
            lessons = _attribute_losses(current_train_trades, r)
            cand_memory = copy.deepcopy(self.memory)
            for lesson in lessons:
                cand_memory.add_lesson(lesson)
            cand_policy = _mutate_policy(self.policy, r)

            cand_train, cand_trades, _ = evaluate_policy(
                self.bars, self.feed, cand_policy, cand_memory, start_idx=26, end_idx=self.split_idx
            )
            cand_val, _, _ = evaluate_policy(
                self.bars, self.feed, cand_policy, cand_memory, start_idx=self.split_idx, end_idx=len(self.bars)
            )

            sharpe_improved = cand_val.sharpe_ratio > current_val.sharpe_ratio
            dd_safe = cand_val.max_drawdown <= current_val.max_drawdown + self.dd_tolerance

            if sharpe_improved and dd_safe:
                self.policy = cand_policy
                self.memory = cand_memory
                current_val = cand_val
                current_train_trades = cand_trades
                accepted = True
                reason = (
                    f"ACCEPTED: val Sharpe {self.reports[-1].val_metrics.sharpe_ratio:.3f} -> "
                    f"{cand_val.sharpe_ratio:.3f}, MaxDD {cand_val.max_drawdown * 100:.2f}%"
                )
            else:
                accepted = False
                reason = (
                    f"REJECTED: val Sharpe {cand_val.sharpe_ratio:.3f} vs {current_val.sharpe_ratio:.3f}, "
                    f"MaxDD {cand_val.max_drawdown * 100:.2f}% vs {current_val.max_drawdown * 100:.2f}%"
                )

            self.reports.append(
                RSIRoundReport(
                    round_id=r,
                    accepted=accepted,
                    reason=reason,
                    train_metrics=cand_train,
                    val_metrics=cand_val,
                    policy=copy.deepcopy(self.policy),
                    new_lessons=[f"[{l.cause}] {l.summary}" for l in lessons],
                )
            )

        return self.reports

    def summary(self) -> Dict[str, Any]:
        return {
            "total_bars": len(self.bars),
            "split_date": self.bars[self.split_idx].date if self.split_idx < len(self.bars) else "",
            "final_policy": self.policy.to_dict(),
            "memory_lessons": len(self.memory.lessons),
            "rounds": [r.to_dict() for r in self.reports],
        }
