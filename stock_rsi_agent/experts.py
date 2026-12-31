from __future__ import annotations

import json
import os
import urllib.request
from typing import Dict, List, Optional

from .indicators import classify_regime
from .memory import StrategyMemory
from .open_world import OpenWorldFeed
from .types import AgentPolicy, Bar, Decision, ExpertVote


class TechnicalExpert:
    """Evaluates trend, momentum (Wilder RSI / MACD), and Bollinger position."""

    def evaluate(
        self,
        bars: List[Bar],
        features: Dict[str, List],
        idx: int,
        policy: AgentPolicy,
    ) -> ExpertVote:
        close = bars[idx].close
        s5 = features["sma5"][idx]
        s15 = features["sma15"][idx]
        r14 = features["rsi14"][idx]
        m = features["macd"][idx]
        bb = features["boll20"][idx]

        signals: List[float] = []
        notes: List[str] = []

        if s5 is not None and s15 is not None and s15 > 0:
            spread = (s5 - s15) / s15
            trend_sig = max(-1.0, min(1.0, spread * 18.0))
            signals.append(trend_sig)
            notes.append(f"MA5/15={spread * 100:.2f}%")

        if r14 is not None:
            if r14 <= policy.rsi_oversold:
                signals.append(0.75)
                notes.append(f"RSI超卖({r14:.1f})")
            elif r14 >= policy.rsi_overbought:
                signals.append(-0.75)
                notes.append(f"RSI超买({r14:.1f})")
            else:
                centered = (50.0 - r14) / 50.0 * 0.25
                signals.append(centered)
                notes.append(f"RSI={r14:.1f}")

        if m is not None:
            _, _, hist = m
            macd_sig = max(-1.0, min(1.0, hist / max(0.05, close * 0.015)))
            signals.append(macd_sig)
            notes.append(f"MACD_hist={hist:.3f}")

        if bb is not None:
            upper, _, lower = bb
            span = upper - lower
            if span > 0:
                pct_b = (close - lower) / span
                if pct_b < 0.15:
                    signals.append(0.5)
                elif pct_b > 0.90:
                    signals.append(-0.5)
                else:
                    signals.append(0.0)

        if not signals:
            return ExpertVote("TechnicalExpert", 0.0, 0.2, "预热期数据不足")

        score = max(-1.0, min(1.0, sum(signals) / len(signals)))
        conf = min(1.0, 0.35 + 0.15 * len(signals))
        return ExpertVote("TechnicalExpert", score, conf, ", ".join(notes))


class EventSentimentExpert:
    """Evaluates timestamped open-world events strictly up to bar.date."""

    def evaluate(
        self, bar_date: str, feed: OpenWorldFeed, policy: AgentPolicy
    ) -> ExpertVote:
        score, conf, events = feed.aggregate_signal(
            bar_date, lookback_days=policy.lookback_event_days
        )
        if not events:
            return ExpertVote("EventSentimentExpert", 0.0, 0.15, "近期无重大开放世界事件")
        latest = events[-1]
        rationale = f"{len(events)}条近期事件, 最新[{latest.category}]: {latest.title[:22]}"
        return ExpertVote("EventSentimentExpert", score, conf, rationale)


class RiskArbiterExpert:
    """Fuses expert votes with policy weights, memory lessons, and risk vetoes."""

    def decide(
        self,
        bars: List[Bar],
        features: Dict[str, List],
        idx: int,
        tech_vote: ExpertVote,
        event_vote: ExpertVote,
        policy: AgentPolicy,
        memory: StrategyMemory,
    ) -> Decision:
        bar = bars[idx]
        regime = classify_regime(bars, features, idx)
        mem_adj, lessons = memory.query(regime)

        total_w = max(1e-6, policy.tech_weight + policy.event_weight)
        fused = (
            tech_vote.score * policy.tech_weight
            + event_vote.score * policy.event_weight
        ) / total_w + mem_adj
        fused = max(-1.0, min(1.0, fused))
        conf = min(
            1.0,
            (tech_vote.confidence * policy.tech_weight + event_vote.confidence * policy.event_weight)
            / total_w,
        )

        # Hard risk veto checks
        veto_reason = ""
        a = features["atr14"][idx]
        vol_ratio = (a / bar.close) if (a is not None and bar.close > 0) else 0.0
        if vol_ratio > policy.max_vol_ratio:
            veto_reason = f"高波动熔断(ATR/C={vol_ratio * 100:.2f}%)"
        elif event_vote.score <= policy.event_veto_threshold and event_vote.confidence >= 0.45:
            veto_reason = f"负面事件否决(score={event_vote.score:.2f})"

        if veto_reason:
            action = "SELL" if fused < 0.0 else "HOLD"
        elif fused >= policy.buy_threshold:
            action = "BUY"
        elif fused <= policy.sell_threshold:
            action = "SELL"
        else:
            action = "HOLD"

        arbiter_vote = ExpertVote(
            "RiskArbiterExpert",
            fused,
            conf,
            veto_reason if veto_reason else f"regime={regime}, mem_adj={mem_adj:+.3f}",
        )
        return Decision(
            date=bar.date,
            action=action,
            score=fused,
            confidence=conf,
            regime=regime,
            votes=[tech_vote, event_vote, arbiter_vote],
            veto_reason=veto_reason,
            lessons_used=lessons,
        )


def optional_llm_critique(prompt: str) -> Optional[str]:
    """Optional Qwen/DashScope/OpenAI-compatible critique via stdlib urllib."""
    api_key = os.getenv("DASHSCOPE_API_KEY") or os.getenv("OPENAI_API_KEY")
    if not api_key:
        return None
    base_url = os.getenv(
        "LLM_BASE_URL",
        "https://dashscope.aliyuncs.com/compatible-mode/v1/chat/completions",
    )
    model = os.getenv("LLM_MODEL", "qwen-plus")
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.2,
            "max_tokens": 180,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        base_url,
        data=payload,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"].strip()
    except Exception:
        return None
