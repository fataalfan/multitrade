"""Comprehensive unit & integration tests for Chart Patterns and Candlestick Models skills."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from backtester import HistoricalBacktester
from config import Settings
from pattern_detectors import detect_candlestick_pattern_signal, detect_chart_pattern_signal
from skill_manager import SkillManager
from strategies import (
    evaluate_candlestick_patterns_category,
    evaluate_chart_patterns_category,
)
from web_app import create_app


def _bar(ts: int, o: float, h: float, l: float, c: float) -> dict[str, Any]:
    return {"time": ts, "open": o, "high": h, "low": l, "close": c, "tick_volume": 100}


def _downtrend_prefix(count: int = 10, start: float = 2665.0, step: float = 0.8) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    px = start
    for i in range(count):
        bars.append(_bar(1764800000 + i * 60, px, px + 0.25, px - step - 0.15, px - step))
        px -= step
    return bars


def _uptrend_prefix(count: int = 10, start: float = 2645.0, step: float = 0.8) -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    px = start
    for i in range(count):
        bars.append(_bar(1764800000 + i * 60, px, px + step + 0.15, px - 0.25, px + step))
        px += step
    return bars


def _settings(root: Path) -> Settings:
    s = Settings(
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "pat.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=Path(__file__).resolve().parent.parent / "web",
    )
    s.ensure_dirs()
    s.active_skill_path.write_text("# Active\n", encoding="utf-8")
    return s


class TestChartAndCandlestickSkills(unittest.TestCase):
    def test_skills_registered_backtestable_and_in_web_api(self) -> None:
        class _OfflineBridge:
            def __init__(self, _cfg: Any) -> None:
                pass

            def connect(self) -> None:
                raise RuntimeError("offline")

            def shutdown(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            mgr = SkillManager(settings)
            cats = {c["id"]: c for c in mgr.list_categories()}
            self.assertIn("chart_patterns", cats)
            self.assertIn("candlestick_patterns", cats)
            self.assertIn("chart_patterns", HistoricalBacktester.BACKTESTABLE_IDS)
            self.assertIn("candlestick_patterns", HistoricalBacktester.BACKTESTABLE_IDS)

            playbook = mgr.build_combined_conservative_playbook()
            self.assertIn("Chart Patterns", playbook)
            self.assertIn("Candlestick Models", playbook)

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))
            rec = client.get("/api/pnl/recap").json()["available_skills"]
            by_id = {x["id"]: x for x in rec}
            self.assertTrue(by_id["chart_patterns"]["backtestable"])
            self.assertTrue(by_id["candlestick_patterns"]["backtestable"])

    def test_candlestick_single_double_triple_detectors(self) -> None:
        # 1. Bullish Engulfing (after downtrend)
        pre_dn = _downtrend_prefix()
        t0 = int(pre_dn[-1]["time"]) + 60
        engulf_rates = pre_dn + [
            _bar(t0, 2657.0, 2657.1, 2656.3, 2656.4),       # small bear
            _bar(t0 + 60, 2656.38, 2657.6, 2656.3, 2657.5),  # strong bull engulfing
            _bar(t0 + 120, 2657.5, 2657.8, 2657.4, 2657.7),  # live bar
        ]
        m = detect_candlestick_pattern_signal(
            rates=engulf_rates,
            tf_label="M5",
            bid=2657.6,
            ask=2657.9,
            prev_bid=2657.5,
            prev_ask=2657.8,
            point=0.01,
            used_zone_ids=set(),
            params={"require_trend_context": True},
        )
        self.assertIsNotNone(m)
        assert m is not None
        self.assertEqual((m.side, m.pattern_name), ("BUY", "Bullish Engulfing"))

        # 2. Morning Star (3-candle bullish reversal)
        mstar_rates = pre_dn + [
            _bar(t0, 2657.2, 2657.3, 2655.6, 2655.7),        # large bear
            _bar(t0 + 60, 2655.65, 2655.8, 2655.4, 2655.72),  # small star
            _bar(t0 + 120, 2655.75, 2656.9, 2655.7, 2656.8),  # large bull > 50% of 1st
            _bar(t0 + 180, 2656.8, 2657.0, 2656.7, 2656.9),   # live bar
        ]
        m2 = detect_candlestick_pattern_signal(
            rates=mstar_rates,
            tf_label="M5",
            bid=2656.8,
            ask=2657.1,
            prev_bid=None,
            prev_ask=None,
            point=0.01,
            used_zone_ids=set(),
            params={"require_trend_context": True},
        )
        self.assertIsNotNone(m2)
        assert m2 is not None
        self.assertEqual(m2.side, "BUY")
        self.assertIn("Morning", m2.pattern_name)

        # 3. Shooting Star at Uptrend top (SELL) + Gravestone Doji
        pre_up = _uptrend_prefix()
        tu = int(pre_up[-1]["time"]) + 60
        star_rates = pre_up + [
            _bar(tu, 2653.20, 2655.00, 2653.15, 2653.55),      # clear body (0.35) + huge upper wick (1.45)
            _bar(tu + 60, 2653.55, 2653.60, 2653.10, 2653.20), # live bar
        ]
        m3 = detect_candlestick_pattern_signal(
            rates=star_rates,
            tf_label="M1",
            bid=2653.0,
            ask=2653.3,
            prev_bid=2653.2,
            prev_ask=2653.5,
            point=0.01,
            used_zone_ids=set(),
            params={"require_trend_context": True, "enable_double": False, "enable_triple_multi": False},
        )
        self.assertIsNotNone(m3)
        assert m3 is not None
        self.assertEqual((m3.side, m3.pattern_name), ("SELL", "Shooting Star"))

        grave_rates = pre_up + [
            _bar(tu, 2653.20, 2655.00, 2653.18, 2653.22),      # near-zero body -> Gravestone Doji
            _bar(tu + 60, 2653.22, 2653.25, 2652.90, 2653.00),
        ]
        mg = detect_candlestick_pattern_signal(
            rates=grave_rates,
            tf_label="M1",
            bid=2653.0,
            ask=2653.3,
            prev_bid=2653.2,
            prev_ask=2653.5,
            point=0.01,
            used_zone_ids=set(),
            params={"require_trend_context": True, "enable_double": False, "enable_triple_multi": False},
        )
        self.assertIsNotNone(mg)
        assert mg is not None
        self.assertEqual((mg.side, mg.pattern_name), ("SELL", "Gravestone Doji"))

        # 4. Three Black Crows (bearish multi-candle)
        crows_rates = pre_up + [
            _bar(tu, 2653.2, 2653.3, 2652.1, 2652.2),
            _bar(tu + 60, 2652.3, 2652.4, 2651.2, 2651.3),
            _bar(tu + 120, 2651.4, 2651.5, 2650.2, 2650.3),
            _bar(tu + 180, 2650.3, 2650.4, 2650.0, 2650.1),  # live bar
        ]
        m4 = detect_candlestick_pattern_signal(
            rates=crows_rates,
            tf_label="M5",
            bid=2650.1,
            ask=2650.4,
            prev_bid=2650.3,
            prev_ask=2650.6,
            point=0.01,
            used_zone_ids=set(),
            params={"enable_single": False, "enable_double": False, "enable_triple_multi": True},
        )
        self.assertIsNotNone(m4)
        assert m4 is not None
        self.assertEqual((m4.side, m4.pattern_name), ("SELL", "Three Black Crows"))

    def test_chart_patterns_reversal_continuation_and_evaluator(self) -> None:
        # Double Bottom (W Pattern) with clear swing lows & center neckline peak
        # Construct closed bars with two troughs near 2648.0 and a peak neckline at 2652.0
        closes = [
            2653.0, 2652.0, 2651.0, 2650.0, 2649.0, 2648.0, 2649.0, 2650.0,
            2651.2, 2652.0, 2651.0, 2649.8, 2648.8, 2648.05, 2649.2, 2650.5,
            2651.4, 2651.8, 2652.05, 2652.2, 2652.4, 2652.6, 2652.7, 2652.8,
            2652.9, 2653.0, 2653.1,
        ]
        # Pad earlier bars so swings align cleanly
        prefix = [2655.0, 2654.5, 2654.0]
        all_c = prefix + closes
        bars = [
            _bar(1764800000 + i * 300, px - 0.1, px + 0.25, px - 0.25, px)
            for i, px in enumerate(all_c)
        ]
        # Make exact swing highs/lows stand out on high/low wicks
        bars[8]["low"] = 2647.90   # L1 around index 8
        bars[12]["high"] = 2652.30  # Neckline peak between L1 and L2
        bars[16]["low"] = 2647.95   # L2 around index 16

        match = detect_chart_pattern_signal(
            rates=bars,
            tf_label="M5",
            bid=2652.9,
            ask=2653.2,
            point=0.01,
            used_zone_ids=set(),
            params={"level_tolerance_points": 35, "min_breakout_points": 8},
        )
        self.assertIsNotNone(match)
        assert match is not None
        self.assertEqual(match.side, "BUY")
        self.assertIn("Bottom", match.pattern_name)

        # Evaluate via strategy wrapper (verifies HTF filter works too)
        h1_bull = _uptrend_prefix(count=20)
        cat = {
            "id": "chart_patterns",
            "name": "Chart Patterns",
            "weight": 8,
            "params": {"require_htf_alignment": True, "level_tolerance_points": 35, "min_breakout_points": 8},
        }
        trig = evaluate_chart_patterns_category(
            cat=cat,
            h1_rates=h1_bull,
            m5_rates=bars,
            m1_rates=bars,
            bid=2652.9,
            ask=2653.2,
            point=0.01,
            used_zone_ids=set(),
        )
        self.assertIsNotNone(trig)
        assert trig is not None
        self.assertEqual(trig.category_id, "chart_patterns")
        self.assertEqual(trig.side, "BUY")

        # Candlestick strategy wrapper test
        pre_dn = _downtrend_prefix()
        t0 = int(pre_dn[-1]["time"]) + 60
        m1_engulf = pre_dn + [
            _bar(t0, 2657.0, 2657.1, 2656.3, 2656.4),
            _bar(t0 + 60, 2656.38, 2657.6, 2656.3, 2657.5),
            _bar(t0 + 120, 2657.5, 2657.8, 2657.4, 2657.7),
        ]
        cs_cat = {
            "id": "candlestick_patterns",
            "name": "Candlestick Models",
            "weight": 8,
            "params": {"scan_m5": False, "scan_m1": True},
        }
        cs_trig = evaluate_candlestick_patterns_category(
            cat=cs_cat,
            m5_rates=bars,
            m1_rates=m1_engulf,
            bid=2657.6,
            ask=2657.9,
            prev_bid=2657.5,
            prev_ask=2657.8,
            point=0.01,
            used_zone_ids=set(),
        )
        self.assertIsNotNone(cs_trig)
        assert cs_trig is not None
        self.assertEqual((cs_trig.category_id, cs_trig.side), ("candlestick_patterns", "BUY"))


if __name__ == "__main__":
    unittest.main()
