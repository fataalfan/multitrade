"""Tests for Aggressive Dual-Horizon Trading: Fast 240s Scalp + Long-Hold Floating Runner."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from agents.master_agent import MasterAgent, apply_master_update
from agents.risk_agent import MoneyManagementAgent
from config import Settings
from models import ClosedTradeRecord, ExecutionResult
from mt5_bridge import SymbolSpec
from scalping_engine import SMCScalpingEngine
from smc import StructureResult
from storage import BotStorage
from strategies import StrategyTrigger
from web_app import create_app


def _settings(root: Path) -> Settings:
    s = Settings(
        gemini_api_key="",
        dry_run=False,
        session_start_utc=0,
        session_end_utc=24,
        max_open_positions=3,
        allow_second_entry_only_if_be=True,
        risk_per_trade_pct=0.5,
        min_lot=0.01,
        max_lot=5.0,
        require_micro_rejection=False,
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "runner_test.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=Path(__file__).resolve().parent.parent / "web",
    )
    s.ensure_dirs()
    s.active_skill_path.write_text("# Active\n", encoding="utf-8")
    return s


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


def _bull_smc_rates() -> list[dict]:
    base_ts = 1764800000
    rows = []
    # Smooth bullish ascent creating swing lows, BOS & fresh OB+FVG around 2653.1-2653.8
    prices = [
        (2648.0, 2649.0), (2649.0, 2650.2), (2650.2, 2651.5), (2651.5, 2651.0),
        (2651.0, 2650.4), (2650.4, 2651.8), (2651.8, 2653.0), (2653.0, 2654.2),
        (2654.2, 2653.5), (2653.5, 2652.8), (2652.8, 2653.6), (2653.6, 2655.0),
    ]
    for i in range(48):
        o = 2640.0 + i * 0.16
        c = o + 0.20
        rows.append({"time": base_ts + i * 60, "open": o, "high": c + 0.3, "low": o - 0.3, "close": c})
    t0 = base_ts + 48 * 60
    for idx, (o, c) in enumerate(prices):
        hi = max(o, c) + 0.35
        lo = min(o, c) - 0.35
        rows.append({"time": t0 + idx * 60, "open": o, "high": hi, "low": lo, "close": c})
    return rows


class TestAggressiveRunner(unittest.TestCase):
    def test_horizon_resolution_and_coexistence_hold_and_trailing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("AGGRESSIVE")
            master = MasterAgent(settings, storage, gemini=None)

            # Default mapping: chart_patterns/snr -> RUNNER, smc/price_action -> FAST (even when CEO gate is OFF)
            self.assertEqual(master.resolve_skill_horizon("AGGRESSIVE", "chart_patterns"), "RUNNER")
            self.assertEqual(master.resolve_skill_horizon("AGGRESSIVE", "snr"), "RUNNER")
            self.assertEqual(master.resolve_skill_horizon("AGGRESSIVE", "smc"), "FAST")
            self.assertEqual(master.resolve_skill_horizon("AGGRESSIVE", "price_action"), "FAST")

            # Override smc to RUNNER
            updated = apply_master_update(
                master.get_settings(),
                {"modes": {"AGGRESSIVE": {"skill_overrides": {"smc": {"horizon": "RUNNER"}}}}},
            )
            storage.save_master_settings_raw(updated)
            self.assertEqual(master.resolve_skill_horizon("AGGRESSIVE", "smc"), "RUNNER")

            now = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)
            r_prof = master.runner_profile("snr")
            self.assertGreaterEqual(r_prof["time_stop_no_progress_seconds"], 900)
            self.assertGreaterEqual(r_prof["time_stop_total_seconds"], 14400)
            self.assertEqual(r_prof["trailing_distance_points"], 110)

            class _DualPosMT5:
                def __init__(self) -> None:
                    self.tick = {"bid": 2649.95, "ask": 2650.20, "spread_points": 25, "time_msc": 1000}
                    self.positions = [
                        {
                            "ticket": 101,
                            "symbol": "XAUUSD",
                            "type": "BUY",
                            "volume": 0.05,
                            "price_open": 2650.00,
                            "sl": 2648.00,
                            "tp": 2654.00,
                            "profit": -0.2,
                            "swap": 0.0,
                            "comment": "PRICE_ACTION_1",
                            "time_utc": now.isoformat(),
                        },
                        {
                            "ticket": 102,
                            "symbol": "XAUUSD",
                            "type": "BUY",
                            "volume": 0.05,
                            "price_open": 2650.00,
                            "sl": 2647.00,
                            "tp": 2660.00,
                            "profit": -0.2,
                            "swap": 0.0,
                            "comment": "RUNNER_SNR_2",
                            "time_utc": now.isoformat(),
                        },
                    ]
                    self.closes: list[int] = []
                    self.modifies: list[tuple[int, float, float]] = []

                def get_symbol_spec(self): return _spec()
                def get_rates(self, tf: str, bars: int = 160): return _bull_smc_rates()
                def get_tick(self, spec=None): return dict(self.tick)
                def get_open_positions(self, magic_only: bool = True): return list(self.positions)
                def get_account_info(self): return {"balance": 5000.0, "equity": 5000.0}
                def get_closed_trades(self, days: int = 1, magic_only: bool = True): return []

                def modify_position_sl_tp(self, ticket, stop_loss, take_profit):
                    self.modifies.append((ticket, stop_loss, take_profit))
                    for p in self.positions:
                        if p["ticket"] == ticket:
                            p["sl"] = stop_loss
                            p["tp"] = take_profit
                    return ExecutionResult(
                        executed=True, dry_run=False, ticket=ticket, symbol="XAUUSD",
                        action="MODIFY_SLTP", lot_size=0.05, stop_loss=stop_loss, take_profit=take_profit,
                    )

                def close_position(self, ticket):
                    self.closes.append(ticket)
                    self.positions = [p for p in self.positions if p["ticket"] != ticket]
                    return ExecutionResult(
                        executed=True, dry_run=False, ticket=ticket, symbol="XAUUSD",
                        action="CLOSE_BUY", lot_size=0.05, price=self.tick["bid"],
                    )

            fake_mt5 = _DualPosMT5()
            engine = SMCScalpingEngine(settings, fake_mt5, storage, MoneyManagementAgent(settings))  # type: ignore[arg-type]
            engine._save_ticket_profile(102, engine._build_runner_ticket_profile(r_prof))

            # At +120s stagnant: Fast Scalp #101 closes (>60s), Runner #102 keeps holding (<900s)!
            engine._manage_open_positions(
                open_positions=list(fake_mt5.positions),
                tick=fake_mt5.tick,
                spec=_spec(),
                now_utc=now + timedelta(seconds=120),
            )
            self.assertEqual(fake_mt5.closes, [101])
            self.assertEqual([p["ticket"] for p in fake_mt5.positions], [102])

            # At +160 pts profit: Runner triggers BE+ at entry + 15 pts = 2650.15 (not 55/5)
            fake_mt5.tick = {"bid": 2651.60, "ask": 2651.85, "spread_points": 25, "time_msc": 2000}
            engine._manage_open_positions(
                open_positions=list(fake_mt5.positions),
                tick=fake_mt5.tick,
                spec=_spec(),
                now_utc=now + timedelta(seconds=200),
            )
            self.assertEqual(fake_mt5.positions[0]["sl"], 2650.15)

            # At +300 pts profit (bid=2653.00): Runner trails SL by 110 pts -> 2651.90, and extends TP by 1.75*1.2 = 2.10 -> 2662.10!
            fake_mt5.tick = {"bid": 2653.00, "ask": 2653.25, "spread_points": 25, "time_msc": 3000}
            engine._manage_open_positions(
                open_positions=list(fake_mt5.positions),
                tick=fake_mt5.tick,
                spec=_spec(),
                now_utc=now + timedelta(seconds=260),
            )
            self.assertEqual(fake_mt5.positions[0]["sl"], 2651.90)
            self.assertGreater(fake_mt5.positions[0]["tp"], 2660.00)

    def test_dual_entry_opens_fast_scalp_and_runner_with_distinct_rr_and_web_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("AGGRESSIVE")
            master = MasterAgent(settings, storage, gemini=None)

            # Enable dual_entry so 1 signal spawns 1 Fast Scalp + 1 Runner (when HTF aligns)
            storage.save_master_settings_raw(
                apply_master_update(
                    master.get_settings(),
                    {"modes": {"AGGRESSIVE": {"runner_enabled": True, "runner_dual_entry": True}}},
                )
            )
            # Only enable momentum_ema for clean deterministic trigger
            from skill_manager import SkillManager
            mgr = SkillManager(settings)
            for c in mgr.list_categories():
                if c["id"] not in ("momentum_ema", "tp_trailing"):
                    mgr.update_category(c["id"], enabled=False)

            now = datetime(2026, 12, 7, 11, 0, 0, tzinfo=timezone.utc)
            rates = _bull_smc_rates()

            class _DualEntryMT5:
                def __init__(self) -> None:
                    self.tick = {"bid": 2654.80, "ask": 2655.05, "spread_points": 25, "time_msc": 1000}
                    self.orders: list[dict] = []
                    self.positions: list[dict] = []

                def get_symbol_spec(self): return _spec()
                def get_rates(self, tf: str, bars: int = 160): return rates
                def get_tick(self, spec=None): return dict(self.tick)
                def get_open_positions(self, magic_only: bool = True): return list(self.positions)
                def get_account_info(self): return {"balance": 5000.0, "equity": 5000.0}
                def get_closed_trades(self, days: int = 1, magic_only: bool = True): return []

                def send_market_order(self, action, lot_size, stop_loss, take_profit, comment=""):
                    t = 60000 + len(self.orders) + 1
                    self.orders.append({
                        "ticket": t, "action": action, "lot": lot_size,
                        "sl": stop_loss, "tp": take_profit, "comment": comment,
                    })
                    self.positions.append({
                        "ticket": t, "symbol": "XAUUSD", "type": action, "volume": lot_size,
                        "price_open": self.tick["ask"], "sl": stop_loss, "tp": take_profit,
                        "profit": 0.0, "swap": 0.0, "comment": comment, "time_utc": now.isoformat(),
                    })
                    return ExecutionResult(
                        executed=True, dry_run=False, ticket=t, symbol="XAUUSD",
                        action=action, lot_size=lot_size, price=self.tick["ask"],
                        stop_loss=stop_loss, take_profit=take_profit,
                    )

            fake_mt5 = _DualEntryMT5()
            engine = SMCScalpingEngine(settings, fake_mt5, storage, MoneyManagementAgent(settings))  # type: ignore[arg-type]
            engine._last_smc_refresh = now
            engine._h1_rates = rates
            engine._m5_rates = rates
            engine._m1_rates = rates
            engine._prev_bid = 2654.60
            engine._prev_ask = 2654.85
            engine._h1_struct = StructureResult("BULLISH", "BOS", None, None)
            engine._m5_struct = StructureResult("BULLISH", "BOS", None, None)
            fake_trig = StrategyTrigger(
                category_id="momentum_ema",
                category_name="Trend & Momentum EMA",
                side="BUY",
                zone_id="TEST_PA_RUNNER_1",
                sl_anchor_low=2653.00,
                sl_anchor_high=2655.20,
                reason="Test BUY pullback",
                weight=8,
            )
            engine._evaluate_categories = lambda **kw: fake_trig  # type: ignore[method-assign]

            res = engine.step_once(now_utc=now)
            self.assertIsNotNone(res)
            self.assertEqual(len(fake_mt5.orders), 2)
            scalp_ord, runner_ord = fake_mt5.orders[0], fake_mt5.orders[1]
            self.assertFalse(scalp_ord["comment"].startswith("RUNNER_"))
            self.assertTrue(runner_ord["comment"].startswith("RUNNER_"))
            # Runner must have wider SL distance & wider TP (>= 800 pts = $8.00)
            self.assertLess(runner_ord["sl"], scalp_ord["sl"])
            self.assertGreater(runner_ord["tp"], scalp_ord["tp"])
            self.assertGreaterEqual(runner_ord["tp"] - 2655.05, 8.0)

            profiles = storage.get_json_state("scalp_situational_profiles") or {}
            self.assertEqual(profiles[str(runner_ord["ticket"])]["horizon"], "RUNNER")

            # Verify Web API + UI controls
            class _OfflineBridge:
                def __init__(self, _c) -> None: pass
                def connect(self) -> None: raise RuntimeError("offline")
                def shutdown(self) -> None: pass

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))
            home = client.get("/")
            self.assertIn("runner_enabled", home.text)
            self.assertIn("Horison", home.text)

            put_res = client.put(
                "/api/master/settings",
                json={
                    "modes": {
                        "AGGRESSIVE": {
                            "runner_time_stop_total_seconds": 7200,
                            "skill_overrides": {"smc": {"horizon": "RUNNER"}},
                        }
                    }
                },
            )
            self.assertEqual(put_res.status_code, 200)
            got = client.get("/api/master/settings").json()["settings"]["modes"]["AGGRESSIVE"]
            self.assertEqual(got["runner_time_stop_total_seconds"], 7200)
            self.assertEqual(got["skill_overrides"]["smc"]["horizon"], "RUNNER")


if __name__ == "__main__":
    unittest.main()
