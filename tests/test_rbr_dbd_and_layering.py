"""Tests for Rally-Base-Rally / Drop-Base-Drop (RBR/DBD) and Smart Layering skills."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from agents.risk_agent import MoneyManagementAgent
from backtester import HistoricalBacktester
from config import Settings
from models import ExecutionResult
from mt5_bridge import SymbolSpec
from pattern_detectors import detect_rbr_dbd_signal
from scalping_engine import SMCScalpingEngine
from skill_manager import MANAGEMENT_CATEGORY_IDS, SkillManager
from smc import StructureResult
from storage import BotStorage
from strategies import evaluate_rbr_dbd_category
from trade_management import evaluate_layering_opportunity, resolve_layering_params

NOW = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)


def _bar(ts: int, o: float, h: float, l: float, c: float) -> dict[str, Any]:
    return {"time": ts, "open": o, "high": h, "low": l, "close": c, "tick_volume": 100}


def _spec() -> SymbolSpec:
    return SymbolSpec(
        name="XAUUSD",
        digits=2,
        point=0.01,
        trade_tick_size=0.01,
        trade_tick_value=1.0,
        volume_min=0.01,
        volume_max=50.0,
        volume_step=0.01,
        filling_mode=1,
        trade_stops_level=10,
    )


def _settings(root: Path, **overrides: Any) -> Settings:
    s = Settings(
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "rl.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=Path(__file__).resolve().parent.parent / "web",
        gemini_api_key="",
        dry_run=False,
        session_start_utc=0,
        session_end_utc=24,
        max_spread_points=50,
        min_sl_points=100,
        hard_tp_points=400,
        time_stop_no_progress_seconds=99999,
        time_stop_total_seconds=99999,
        **overrides,
    )
    s.ensure_dirs()
    s.active_skill_path.write_text("# Active\n", encoding="utf-8")
    return s


def _bull_h1_rates(n: int = 30, start: float = 2640.0) -> list[dict[str, Any]]:
    # Pattern with clear swing high, swing low pullback, and BOS close above prior swing high
    offsets = [
        0.0, 0.8, 1.6, 2.5, 3.2, 4.0, 3.1, 2.2, 1.5, 2.4,
        3.5, 4.6, 5.5, 6.2, 5.0, 4.0, 3.3, 4.5, 5.8, 7.0,
        8.0, 7.2, 6.5, 7.8, 9.0, 10.2, 11.0, 11.8, 12.5, 13.0,
    ]
    bars: list[dict[str, Any]] = []
    for i in range(max(n, len(offsets))):
        off = offsets[i] if i < len(offsets) else offsets[-1] + (i - len(offsets) + 1) * 0.5
        prev_off = offsets[i - 1] if i > 0 else off - 0.5
        o = start + prev_off
        c = start + off
        bars.append(_bar(1764800000 + i * 3600, o, max(o, c) + 0.4, min(o, c) - 0.4, c))
    return bars


def _rbr_rates() -> list[dict[str, Any]]:
    # Steady baseline candles so ATR ~ 0.60, followed by Leg-In (+2.0), Base (1 tight bar), Leg-Out (+2.2)
    bars: list[dict[str, Any]] = []
    t0 = 1764800000
    px = 2650.0
    for i in range(16):
        c = px + (0.2 if i % 2 == 0 else -0.15)
        bars.append(_bar(t0 + i * 300, px, max(px, c) + 0.25, min(px, c) - 0.25, c))
        px = c
    t_next = t0 + 16 * 300
    # Leg-In rally
    bars.append(_bar(t_next, 2650.10, 2652.30, 2650.05, 2652.20))
    # Tight 1-bar Base: [2651.95, 2652.35] (range 0.40)
    bars.append(_bar(t_next + 300, 2652.20, 2652.35, 2651.95, 2652.10))
    # Leg-Out rally clearing 2652.35
    bars.append(_bar(t_next + 600, 2652.10, 2654.40, 2652.05, 2654.30))
    # Live forming candle
    bars.append(_bar(t_next + 900, 2654.30, 2654.50, 2654.20, 2654.40))
    return bars


def _dbd_rates() -> list[dict[str, Any]]:
    bars: list[dict[str, Any]] = []
    t0 = 1764800000
    px = 2660.0
    for i in range(16):
        c = px + (0.15 if i % 2 == 0 else -0.20)
        bars.append(_bar(t0 + i * 300, px, max(px, c) + 0.25, min(px, c) - 0.25, c))
        px = c
    t_next = t0 + 16 * 300
    # Leg-In drop
    bars.append(_bar(t_next, 2659.80, 2659.85, 2657.60, 2657.70))
    # Tight 2-bar Base: [2657.55, 2657.95]
    bars.append(_bar(t_next + 300, 2657.70, 2657.95, 2657.60, 2657.80))
    bars.append(_bar(t_next + 600, 2657.80, 2657.90, 2657.55, 2657.70))
    # Leg-Out drop breaking below 2657.55
    bars.append(_bar(t_next + 900, 2657.70, 2657.75, 2655.30, 2655.40))
    # Live bar
    bars.append(_bar(t_next + 1200, 2655.40, 2655.50, 2655.20, 2655.30))
    return bars


class TestRbrDbdAndLayering(unittest.TestCase):
    def test_skills_registered_properly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = SkillManager(_settings(Path(tmp)))
            cats = {c["id"]: c for c in mgr.list_categories()}
            self.assertIn("rbr_dbd", cats)
            self.assertIn("layering", cats)
            self.assertIn("rbr_dbd", HistoricalBacktester.BACKTESTABLE_IDS)
            self.assertIn("layering", MANAGEMENT_CATEGORY_IDS)
            pb = mgr.build_combined_conservative_playbook()
            self.assertIn("Rally-Base-Rally", pb)
            self.assertNotIn("Smart Layering", pb)

    def test_rbr_and_dbd_aggressive_vs_conservative(self) -> None:
        rbr = _rbr_rates()
        # Aggressive triggers immediately on fresh Leg-Out breakout
        agg_m = detect_rbr_dbd_signal(
            rates=rbr,
            tf_label="M5",
            trading_mode="AGGRESSIVE",
            bid=2654.25,
            ask=2654.50,
            prev_bid=2654.15,
            prev_ask=2654.40,
            point=0.01,
            used_zone_ids=set(),
            params={},
        )
        self.assertIsNotNone(agg_m)
        assert agg_m is not None
        self.assertEqual(agg_m.side, "BUY")
        self.assertIn("Breakout", agg_m.pattern_name)

        # Conservative does NOT chase breakout far above the Base; requires retest inside Base [2651.95-2652.35]
        cons_chase = detect_rbr_dbd_signal(
            rates=rbr,
            tf_label="M5",
            trading_mode="CONSERVATIVE",
            bid=2654.25,
            ask=2654.50,
            prev_bid=2654.15,
            prev_ask=2654.40,
            point=0.01,
            used_zone_ids=set(),
            params={},
        )
        self.assertIsNone(cons_chase)

        cons_retest = detect_rbr_dbd_signal(
            rates=rbr,
            tf_label="M5",
            trading_mode="CONSERVATIVE",
            bid=2652.00,
            ask=2652.25,
            prev_bid=2651.95,
            prev_ask=2652.20,
            point=0.01,
            used_zone_ids=set(),
            params={},
        )
        self.assertIsNotNone(cons_retest)
        assert cons_retest is not None
        self.assertEqual((cons_retest.side, cons_retest.pattern_name), ("BUY", "Rally-Base-Rally (Retest)"))

        # Conservative strategy wrapper rejects if H1 is NOT bullish
        cat = {"id": "rbr_dbd", "name": "RBR/DBD", "weight": 9, "params": {"scan_m1": False}}
        self.assertIsNone(
            evaluate_rbr_dbd_category(
                cat=cat,
                h1_rates=[],
                m5_rates=rbr,
                m1_rates=rbr,
                trading_mode="CONSERVATIVE",
                bid=2652.00,
                ask=2652.25,
                prev_bid=2651.95,
                prev_ask=2652.20,
                point=0.01,
                used_zone_ids=set(),
            )
        )
        # Passes when H1 is BULLISH
        h1_bull = _bull_h1_rates()
        trig_cons = evaluate_rbr_dbd_category(
            cat=cat,
            h1_rates=h1_bull,
            m5_rates=rbr,
            m1_rates=rbr,
            trading_mode="CONSERVATIVE",
            bid=2652.00,
            ask=2652.25,
            prev_bid=2651.95,
            prev_ask=2652.20,
            point=0.01,
            used_zone_ids=set(),
        )
        self.assertIsNotNone(trig_cons)
        assert trig_cons is not None
        self.assertEqual(trig_cons.side, "BUY")

        # DBD detection (SELL) in Aggressive mode
        dbd = _dbd_rates()
        dbd_m = detect_rbr_dbd_signal(
            rates=dbd,
            tf_label="M5",
            trading_mode="AGGRESSIVE",
            bid=2655.35,
            ask=2655.60,
            prev_bid=2655.45,
            prev_ask=2655.70,
            point=0.01,
            used_zone_ids=set(),
            params={},
        )
        self.assertIsNotNone(dbd_m)
        assert dbd_m is not None
        self.assertEqual(dbd_m.side, "SELL")
        self.assertIn("Drop-Base-Drop", dbd_m.pattern_name)

    def test_layering_safety_and_mode_rhythm(self) -> None:
        entry = {
            "id": "layering",
            "enabled": True,
            "use_in_aggressive": True,
            "use_in_conservative": True,
            "params": {},
        }
        agg = resolve_layering_params(entry, "AGGRESSIVE")
        cons = resolve_layering_params(entry, "CONSERVATIVE")
        assert agg is not None and cons is not None
        self.assertEqual((int(agg["max_layers"]), float(agg["step_points"]), float(agg["lot_scale"])), (3, 75.0, 0.75))
        self.assertEqual((int(cons["max_layers"]), float(cons["step_points"]), float(cons["lot_scale"])), (2, 120.0, 0.50))

        # Prior position NOT at BE+ -> layering is strictly blocked (not martingale!)
        pos_unsafe = {"type": "BUY", "price_open": 2650.0, "sl": 2648.0, "volume": 0.20}
        plan_blocked = evaluate_layering_opportunity(
            open_positions=[pos_unsafe],
            bid=2651.0,
            ask=2651.3,
            prev_bid=2650.9,
            prev_ask=2651.2,
            point=0.01,
            digits=2,
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            be_checker=MoneyManagementAgent.is_position_at_breakeven,
            params=agg,
        )
        self.assertIsNone(plan_blocked)

        # BE+ locked & moved +90 pts -> Aggressive layers with 0.15 lot (0.75 * 0.20); Conservative waits for +120 pts
        pos_safe = {"type": "BUY", "price_open": 2650.0, "sl": 2650.05, "volume": 0.20}
        plan_agg = evaluate_layering_opportunity(
            open_positions=[pos_safe],
            bid=2650.90,
            ask=2651.20,
            prev_bid=2650.80,
            prev_ask=2651.10,
            point=0.01,
            digits=2,
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            be_checker=MoneyManagementAgent.is_position_at_breakeven,
            params=agg,
        )
        self.assertIsNotNone(plan_agg)
        assert plan_agg is not None
        self.assertEqual((plan_agg["side"], plan_agg["lot_size"], plan_agg["layer_num"]), ("BUY", 0.15, 2))

        plan_cons_early = evaluate_layering_opportunity(
            open_positions=[pos_safe],
            bid=2650.90,
            ask=2651.20,
            prev_bid=2650.80,
            prev_ask=2651.10,
            point=0.01,
            digits=2,
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            be_checker=MoneyManagementAgent.is_position_at_breakeven,
            params=cons,
        )
        self.assertIsNone(plan_cons_early)

    def test_engine_executes_layering_in_both_modes_and_stops_when_off(self) -> None:
        class _LayerFakeMT5:
            def __init__(self, initial_positions: list[dict[str, Any]]) -> None:
                self.tick = {"bid": 2651.50, "ask": 2651.80, "spread_points": 30, "time_msc": 1000}
                self.positions = [dict(p) for p in initial_positions]
                self.orders: list[dict[str, Any]] = []
                self.rates = _rbr_rates()

            def get_symbol_spec(self) -> SymbolSpec:
                return _spec()

            def get_rates(self, tf: str, bars: int = 160) -> list[dict[str, Any]]:
                return _bull_h1_rates() if tf == "H1" else self.rates

            def get_tick(self, spec: Any = None) -> dict[str, Any]:
                return dict(self.tick)

            def get_open_positions(self, magic_only: bool = True) -> list[dict[str, Any]]:
                return list(self.positions)

            def get_account_info(self) -> dict[str, Any]:
                return {"balance": 10000.0, "equity": 10050.0}

            def get_closed_trades(self, days: int = 1, magic_only: bool = True):
                return []

            def modify_position_sl_tp(self, ticket: int, stop_loss: float, take_profit: float) -> ExecutionResult:
                return ExecutionResult(
                    executed=True, dry_run=False, ticket=ticket, symbol="XAUUSD", action="MODIFY_SLTP",
                    stop_loss=stop_loss, take_profit=take_profit,
                )

            def send_market_order(self, action, lot_size, stop_loss, take_profit, comment=""):
                t = 91000 + len(self.orders) + 1
                self.orders.append({"action": action, "lot": lot_size, "comment": comment})
                self.positions.append(
                    {
                        "ticket": t, "symbol": "XAUUSD", "type": action, "volume": lot_size,
                        "price_open": self.tick["ask"], "sl": stop_loss, "tp": take_profit,
                        "profit": 0.0, "swap": 0.0, "time_utc": NOW.isoformat(),
                    }
                )
                return ExecutionResult(
                    executed=True, dry_run=False, ticket=t, symbol="XAUUSD", action=action,
                    lot_size=lot_size, price=self.tick["ask"], stop_loss=stop_loss, take_profit=take_profit,
                )

        # Conservative mode: requires H1/M5 BULLISH & +120 pts profit -> adds Layer #2 at 0.5x lot
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("CONSERVATIVE")
            base_pos = {
                "ticket": 80001, "symbol": "XAUUSD", "type": "BUY", "volume": 0.20,
                "price_open": 2650.00, "sl": 2650.05, "tp": 2658.00,
                "profit": 30.0, "swap": 0.0, "time_utc": (NOW - timedelta(seconds=90)).isoformat(),
            }
            mt5 = _LayerFakeMT5([base_pos])
            engine = SMCScalpingEngine(settings, mt5, storage, MoneyManagementAgent(settings))  # type: ignore[arg-type]
            engine._last_smc_refresh = NOW
            engine._h1_struct = StructureResult("BULLISH", "BOS", None, None)
            engine._m5_struct = StructureResult("BULLISH", "BOS", None, None)

            res = engine.step_once(now_utc=NOW)
            self.assertIsNotNone(res)
            assert res is not None
            self.assertEqual(res["category"], "layering")
            self.assertEqual(len(mt5.orders), 1)
            self.assertEqual(mt5.orders[0]["lot"], 0.10)  # 0.20 * 0.50

            # Disable layering -> no further layers even when price climbs more
            SkillManager(settings).update_category("layering", enabled=False)
            mt5.tick = {"bid": 2653.50, "ask": 2653.80, "spread_points": 30, "time_msc": 2000}
            res2 = engine.step_once(now_utc=NOW + timedelta(seconds=40))
            self.assertIsNone(res2)
            self.assertEqual(len(mt5.orders), 1)


if __name__ == "__main__":
    unittest.main()
