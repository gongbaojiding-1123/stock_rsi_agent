from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List


@dataclass(frozen=True)
class Bar:
    date: str
    open: float
    close: float
    high: float
    low: float
    volume: float


@dataclass(frozen=True)
class OpenWorldEvent:
    date: str
    category: str  # earnings | policy | macro | sector
    title: str
    sentiment: float  # [-1.0, 1.0]
    impact: float  # [0.0, 1.0]
    source: str = "open_world"


@dataclass
class ExpertVote:
    expert: str
    score: float  # [-1.0, 1.0] bullish positive, bearish negative
    confidence: float  # [0.0, 1.0]
    rationale: str


@dataclass
class Decision:
    date: str
    action: str  # BUY | SELL | HOLD
    score: float
    confidence: float
    regime: str
    votes: List[ExpertVote] = field(default_factory=list)
    veto_reason: str = ""
    lessons_used: List[str] = field(default_factory=list)


@dataclass
class AgentPolicy:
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

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class MemoryLesson:
    regime: str
    cause: str  # SIGNAL_LAG | EVENT_SHOCK | FALSE_BREAKOUT | VOLATILITY_TRAP
    summary: str
    score_adjustment: float
    weight: float = 1.0
    created_round: int = 0


@dataclass
class BacktestMetrics:
    total_return: float
    sharpe_ratio: float
    max_drawdown: float
    hit_rate: float
    trades: int
    avg_trade_return: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_return": round(self.total_return, 4),
            "sharpe_ratio": round(self.sharpe_ratio, 4),
            "max_drawdown": round(self.max_drawdown, 4),
            "hit_rate": round(self.hit_rate, 4),
            "trades": self.trades,
            "avg_trade_return": round(self.avg_trade_return, 4),
        }


@dataclass
class RSIRoundReport:
    round_id: int
    accepted: bool
    reason: str
    train_metrics: BacktestMetrics
    val_metrics: BacktestMetrics
    policy: AgentPolicy
    new_lessons: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "round_id": self.round_id,
            "accepted": self.accepted,
            "reason": self.reason,
            "train_metrics": self.train_metrics.to_dict(),
            "val_metrics": self.val_metrics.to_dict(),
            "policy": self.policy.to_dict(),
            "new_lessons": self.new_lessons,
        }
