from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

from .open_world import OpenWorldFeed
from .rsi_loop import RSIEngine
from .types import Bar


def load_bars_json(path: Path) -> List[Bar]:
    raw = json.loads(path.read_text(encoding="utf-8"))
    bars: List[Bar] = []
    for row in raw:
        # Compatible with [date, open, close, high, low, volume] format.
        bars.append(
            Bar(
                date=str(row[0]),
                open=float(row[1]),
                close=float(row[2]),
                high=float(row[3]),
                low=float(row[4]),
                volume=float(row[5]),
            )
        )
    return bars


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(
        description="Stock Expert Agent Digital Twin with Open-World Signals & RSI"
    )
    parser.add_argument(
        "--data",
        default=str(root / "data" / "sample_bars.json"),
        help="Path to OHLCV bar JSON file",
    )
    parser.add_argument(
        "--events",
        default=str(root / "data" / "sample_events.json"),
        help="Path to open-world events JSON file",
    )
    parser.add_argument("--rounds", type=int, default=3, help="Number of RSI rounds")
    parser.add_argument("--out", default="", help="Optional JSON report output path")
    args = parser.parse_args()

    bars = load_bars_json(Path(args.data))
    feed = OpenWorldFeed.from_json(Path(args.events))
    engine = RSIEngine(bars, feed)
    reports = engine.run(rounds=args.rounds)

    print("=== stock_rsi_agent: Open-World + RSI Walk-Forward Report ===")
    print(f"Bars: {len(bars)} ({bars[0].date} ~ {bars[-1].date}) | Split: {bars[engine.split_idx].date}")
    print(f"Open-World Events: {len(feed.events)}")
    print("-" * 72)
    for rep in reports:
        vm = rep.val_metrics
        tag = "ACCEPT" if rep.accepted else "REJECT"
        print(
            f"Round {rep.round_id} [{tag}] | "
            f"Val Ret={vm.total_return * 100:+6.2f}% | "
            f"Sharpe={vm.sharpe_ratio:+6.3f} | "
            f"MaxDD={vm.max_drawdown * 100:5.2f}% | "
            f"Hit={vm.hit_rate * 100:5.1f}% | "
            f"Trades={vm.trades}"
        )
        for lesson in rep.new_lessons:
            print(f"    Lesson: {lesson}")
    print("-" * 72)
    print(f"Final Policy: tech_w={engine.policy.tech_weight}, event_w={engine.policy.event_weight}, "
          f"buy_th={engine.policy.buy_threshold}, veto_th={engine.policy.event_veto_threshold}")

    if args.out:
        out_path = Path(args.out)
        out_path.write_text(
            json.dumps(engine.summary(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"Saved report JSON to {out_path}")


if __name__ == "__main__":
    main()
