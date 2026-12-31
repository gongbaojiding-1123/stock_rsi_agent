import unittest
from pathlib import Path

from stock_rsi_agent.cli import load_bars_json
from stock_rsi_agent.experts import RiskArbiterExpert, TechnicalExpert
from stock_rsi_agent.indicators import atr, bollinger, precompute_features, rsi, sma
from stock_rsi_agent.memory import StrategyMemory
from stock_rsi_agent.open_world import OpenWorldFeed
from stock_rsi_agent.rsi_loop import RSIEngine
from stock_rsi_agent.types import AgentPolicy, Bar, ExpertVote, MemoryLesson, OpenWorldEvent


class TestStockRSIAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.root = Path(__file__).resolve().parent.parent
        self.bars = load_bars_json(self.root / "data" / "sample_bars.json")
        self.feed = OpenWorldFeed.from_json(self.root / "data" / "sample_events.json")

    def test_indicators_basic(self) -> None:
        vals = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertEqual(sma(vals, 3), [None, None, 2.0, 3.0, 4.0])
        up_rsi = rsi(vals, 3)
        self.assertEqual(up_rsi[3], 100.0)
        bb = bollinger([10.0, 10.0, 10.0, 10.0], 3, 2.0)
        self.assertEqual(bb[2], (10.0, 10.0, 10.0))
        a = atr(self.bars[:20], 14)
        self.assertIsNone(a[12])
        self.assertIsNotNone(a[13])

    def test_open_world_no_lookahead(self) -> None:
        events = [
            OpenWorldEvent("2026-01-05", "earnings", "past good", 0.8, 0.9),
            OpenWorldEvent("2026-01-12", "macro", "future shock", -0.9, 1.0),
        ]
        feed = OpenWorldFeed(events)
        visible = feed.recent_events("2026-01-10", lookback_days=10)
        self.assertEqual(len(visible), 1)
        self.assertEqual(visible[0].title, "past good")
        score, conf, _ = feed.aggregate_signal("2026-01-10", lookback_days=10)
        self.assertGreater(score, 0.5)
        self.assertGreater(conf, 0.0)

    def test_risk_arbiter_negative_event_veto(self) -> None:
        features = precompute_features(self.bars)
        arbiter = RiskArbiterExpert()
        policy = AgentPolicy(event_veto_threshold=-0.45)
        memory = StrategyMemory()
        tv = ExpertVote("TechnicalExpert", 0.8, 0.9, "bullish")
        ev = ExpertVote("EventSentimentExpert", -0.7, 0.8, "major shock")
        dec = arbiter.decide(self.bars, features, 40, tv, ev, policy, memory)
        self.assertNotEqual(dec.action, "BUY")
        self.assertIn("负面事件否决", dec.veto_reason)

    def test_memory_decay_and_retrieval(self) -> None:
        mem = StrategyMemory(decay=0.5)
        mem.add_lesson(MemoryLesson("sideways", "FALSE_BREAKOUT", "avoid chase", -0.10, weight=1.0))
        mem.add_lesson(MemoryLesson("uptrend", "SIGNAL_LAG", "keep hold", 0.05, weight=1.0))
        adj, hints = mem.query("sideways")
        self.assertAlmostEqual(adj, -0.05, places=6)
        self.assertEqual(len(hints), 1)

    def test_rsi_engine_end_to_end(self) -> None:
        engine = RSIEngine(self.bars, self.feed)
        reports = engine.run(rounds=3)
        self.assertEqual(len(reports), 4)  # round 0 baseline + 3 RSI rounds
        self.assertTrue(reports[0].accepted)
        best_val_sharpe = reports[0].val_metrics.sharpe_ratio
        for rep in reports[1:]:
            if rep.accepted:
                self.assertGreater(rep.val_metrics.sharpe_ratio, best_val_sharpe)
                best_val_sharpe = rep.val_metrics.sharpe_ratio


if __name__ == "__main__":
    unittest.main()
