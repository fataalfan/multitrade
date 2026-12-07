"""Tests for Conservative long-hold / 100-pip target, Master per-skill overrides, and strict-rules toggle."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from agents.analyst_agent import MarketAnalystAgent
from agents.master_agent import MasterAgent, apply_master_update
from agents.risk_agent import MoneyManagementAgent
from config import Settings
from models import (
    CandleSummary,
    ExecutionResult,
    MarketSnapshot,
    NewsAssessment,
    TradeSignal,
)
from orchestrator import TradingOrchestrator
from scalping_engine import SMCScalpingEngine
from skill_manager import SkillManager
from storage import BotStorage
from web_app import create_app


def _make_settings(root: Path, *, gemini_api_key: str = "") -> Settings:
    web_dir = Path(__file__).resolve().parent.parent / "web"
    settings = Settings(
        gemini_api_key=gemini_api_key,
        dry_run=False,
        session_start_utc=0,
        session_end_utc=24,
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "test_master.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=web_dir,
    )
    settings.ensure_dirs()
    settings.active_skill_path.write_text("# Active Skill\n", encoding="utf-8")
    return settings


def _make_rates(n: int = 80, start_price: float = 2650.0, step: float = 0.25) -> list[dict]:
    base_ts = 1764800000
    rates = []
    for i in range(n):
        o = start_price + i * step
        c = o + step * 0.8
        h = max(o, c) + 0.5
        l = min(o, c) - 0.5
        rates.append({"time": base_ts + i * 60, "open": o, "high": h, "low": l, "close": c})
    return rates


def _make_snapshot(bid: float = 2660.0, ask: float = 2660.20, spread_points: int = 20) -> MarketSnapshot:
    summary = CandleSummary(
        timeframe="H1",
        last_close=bid,
        last_open=bid - 1.0,
        last_high=bid + 1.0,
        last_low=bid - 2.0,
        ema_fast=bid - 1.0,
        ema_slow=bid - 3.0,
        ema_trend=bid - 10.0,
        rsi_14=58.0,
        atr_14=4.5,
        swing_high=bid + 5.0,
        swing_low=bid - 6.0,
        trend_label="BULLISH",
    )
    return MarketSnapshot(
        symbol="XAUUSD",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        bid=bid,
        ask=ask,
        spread_points=spread_points,
        point=0.01,
        digits=2,
        h1=summary,
        m5=summary.model_copy(update={"timeframe": "M5", "ema_trend": None}),
        m1=summary.model_copy(update={"timeframe": "M1", "ema_trend": None}),
        recent_m1=_make_rates(20, start_price=bid - 4.0, step=0.2),
        recent_m5=_make_rates(20, start_price=bid - 8.0, step=0.4),
        recent_h1=_make_rates(20, start_price=bid - 15.0, step=0.7),
    )


class TestMasterHoldAndStrictCheck(unittest.TestCase):
    def test_strict_execution_rules_disabled_clears_playbook_prompt_and_engine(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root)
            storage = BotStorage(settings.db_path)
            risk_agent = MoneyManagementAgent(settings)
            mgr = SkillManager(settings)

            # Ensure baseline with enabled=True includes STRICT_ADDON
            mgr.update_category("strict_execution_rules", enabled=True, use_in_conservative=True, use_in_aggressive=True)
            analyst = MarketAnalystAgent(settings, gemini=None)  # type: ignore[arg-type]
            self.assertIn("STRICT EXECUTION RULES", analyst.build_system_instruction())

            # Disable strict_execution_rules
            mgr.update_category("strict_execution_rules", enabled=False)
            playbook = mgr.build_combined_conservative_playbook()
            self.assertNotIn("Strict Execution Rules", playbook)
            self.assertNotIn("STRICT EXECUTION RULES", analyst.build_system_instruction())

            class _MinMT5:
                def get_symbol_spec(self):
                    return None

            engine = SMCScalpingEngine(settings, _MinMT5(), storage, risk_agent)  # type: ignore[arg-type]
            active_cats = engine._active_entry_categories()
            self.assertNotIn("strict_execution_rules", active_cats)

    def test_conservative_hold_time_min_tp_and_skill_overrides(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root)
            storage = BotStorage(settings.db_path)
            risk_agent = MoneyManagementAgent(settings)
            master = MasterAgent(settings, storage, gemini=None)

            con_prof = master.execution_profile("CONSERVATIVE")
            self.assertEqual(con_prof["min_tp_points"], 1000)
            self.assertEqual(con_prof["be_trigger_points"], 150)
            self.assertEqual(con_prof["be_lock_points"], 10)
            self.assertEqual(con_prof["trailing_distance_points"], 120)
            self.assertEqual(con_prof["trailing_step_points"], 30)
            self.assertEqual(con_prof["time_stop_no_progress_seconds"], 900)
            self.assertEqual(con_prof["time_stop_total_seconds"], 3600)

            agg_off_prof = master.execution_profile("AGGRESSIVE")
            self.assertFalse(agg_off_prof["master_controlled"])
            self.assertEqual(agg_off_prof["min_tp_points"], settings.hard_tp_points)

            # Enable AGGRESSIVE under Master & apply per-skill overrides
            updated = apply_master_update(
                master.get_settings(),
                {
                    "modes": {
                        "CONSERVATIVE": {
                            "skill_overrides": {
                                "smc": {
                                    "min_tp_points": 1200,
                                    "time_stop_no_progress_seconds": 1200,
                                }
                            }
                        },
                        "AGGRESSIVE": {
                            "enabled": True,
                            "skill_overrides": {
                                "smc": {
                                    "enabled": False,
                                }
                            }
                        },
                    }
                },
            )
            storage.save_master_settings_raw(updated)
            agg_prof = master.execution_profile("AGGRESSIVE")
            self.assertTrue(agg_prof["master_controlled"])
            self.assertEqual(agg_prof["min_tp_points"], 100)
            self.assertEqual(agg_prof["be_trigger_points"], 55)
            self.assertEqual(agg_prof["time_stop_no_progress_seconds"], 60)
            self.assertEqual(agg_prof["time_stop_total_seconds"], 240)
            smc_con = master.execution_profile("CONSERVATIVE", "smc")
            self.assertEqual(smc_con["min_tp_points"], 1200)
            self.assertEqual(smc_con["time_stop_no_progress_seconds"], 1200)
            smc_agg = master.execution_profile("AGGRESSIVE", "smc")
            self.assertFalse(smc_agg["skill_enabled"])

            now = datetime.now(timezone.utc)
            rates = _make_rates(80, start_price=2640.0, step=0.2)

            class _HoldFakeMT5:
                def __init__(self) -> None:
                    self.tick = {"bid": 2653.45, "ask": 2653.65, "spread_points": 20, "time_msc": 1000}
                    self.positions = [
                        {
                            "ticket": 88001,
                            "symbol": "XAUUSD",
                            "type": "BUY",
                            "volume": 0.1,
                            "price_open": 2653.50,
                            "sl": 2650.50,
                            "tp": 2665.50,
                            "profit": -0.5,
                            "swap": 0.0,
                            "comment": "AI_CONSERVATIVE",
                            "time_utc": now.isoformat(),
                        }
                    ]
                    self.closes: list[int] = []
                    self.modifies: list[tuple[int, float, float]] = []

                def get_symbol_spec(self):
                    from mt5_bridge import SymbolSpec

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

                def get_rates(self, tf: str, bars: int = 160):
                    return rates

                def get_tick(self, spec=None):
                    return dict(self.tick)

                def get_open_positions(self, magic_only: bool = True):
                    return list(self.positions)

                def get_account_info(self):
                    return {"balance": 1000.0, "equity": 1000.0}

                def get_closed_trades(self, days: int = 1, magic_only: bool = True):
                    return []

                def modify_position_sl_tp(self, ticket, stop_loss, take_profit):
                    self.modifies.append((ticket, stop_loss, take_profit))
                    return ExecutionResult(
                        executed=True,
                        dry_run=False,
                        ticket=ticket,
                        symbol="XAUUSD",
                        action="MODIFY_SLTP",
                        lot_size=0.1,
                    )

                def close_position(self, ticket):
                    self.closes.append(ticket)
                    self.positions = [p for p in self.positions if p["ticket"] != ticket]
                    return ExecutionResult(
                        executed=True,
                        dry_run=False,
                        ticket=ticket,
                        symbol="XAUUSD",
                        action="CLOSE_BUY",
                        lot_size=0.1,
                    )

            fake_mt5 = _HoldFakeMT5()
            storage.set_trading_mode("CONSERVATIVE")
            storage.record_scalp_open(
                ticket=88001,
                zone_id="test_hold_zone",
                strategy_category="smc",
                side="BUY",
                volume=0.1,
                entry_price=2653.50,
                initial_sl=2650.50,
                tp=2665.50,
                opened_at_utc=now.isoformat(),
            )

            engine = SMCScalpingEngine(settings, fake_mt5, storage, risk_agent)  # type: ignore[arg-type]
            # Held 120s in CONSERVATIVE (< 900s/1200s): must keep holding
            engine.step_once(now_utc=now + timedelta(seconds=120))
            self.assertEqual(fake_mt5.closes, [])
            self.assertEqual(len(fake_mt5.positions), 1)

            # Switch to AGGRESSIVE: smc override disabled -> excluded from _active_entry_categories
            storage.set_trading_mode("AGGRESSIVE")
            self.assertNotIn("smc", engine._active_entry_categories())

            # Generic stagnant BUY at 120s in AGGRESSIVE (> 60s default) triggers time-stop
            fake_mt5.positions.append(
                {
                    "ticket": 88002,
                    "symbol": "XAUUSD",
                    "type": "BUY",
                    "volume": 0.1,
                    "price_open": 2653.50,
                    "sl": 2650.50,
                    "tp": 2655.00,
                    "profit": -0.5,
                    "swap": 0.0,
                    "comment": "Scalp_V2_PA",
                    "time_utc": now.isoformat(),
                }
            )
            engine.step_once(now_utc=now + timedelta(seconds=120))
            self.assertIn(88002, fake_mt5.closes)

    def test_orchestrator_enforces_conservative_min_tp_1000_points(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root, gemini_api_key="dummy-key")
            orch = TradingOrchestrator(settings)
            orch.storage.set_trading_mode("CONSERVATIVE")

            snap = _make_snapshot(bid=2660.00, ask=2660.20, spread_points=20)
            sent_orders: list[dict] = []

            class _OrchMT5:
                _connected = True

                def connect(self) -> None:
                    pass

                def ensure_connected(self) -> None:
                    pass

                def get_account_info(self) -> dict:
                    return {
                        "balance": 5000.0,
                        "equity": 5000.0,
                        "margin_free": 4900.0,
                        "margin": 0.0,
                        "profit": 0.0,
                    }

                def get_daily_realized_pnl(self, hours_offset: int = 0) -> float:
                    return 0.0

                def get_open_positions(self, magic_only: bool = True, **kwargs) -> list[dict]:
                    return []

                def get_closed_trades(self, days: int = 1, magic_only: bool = True, all_symbols: bool = False, **kwargs):
                    return []

                def get_market_snapshot(self) -> MarketSnapshot:
                    return snap

                def get_symbol_spec(self):
                    from mt5_bridge import SymbolSpec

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

                def send_market_order(self, action, lot_size, stop_loss, take_profit, comment=""):
                    sent_orders.append(
                        {
                            "action": action,
                            "lot": lot_size,
                            "sl": stop_loss,
                            "tp": take_profit,
                            "comment": comment,
                        }
                    )
                    return ExecutionResult(
                        executed=True,
                        dry_run=False,
                        ticket=99001,
                        symbol="XAUUSD",
                        action=action,
                        lot_size=lot_size,
                        price=snap.ask,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                    )

            orch.mt5 = _OrchMT5()  # type: ignore[assignment]
            orch.pnl_agent.mt5 = orch.mt5  # type: ignore[assignment]

            # Analyst returns tight TP (only +3.00 = 300 pts above ask=2660.20)
            tight_signal = TradeSignal(
                action="BUY",
                confidence=0.88,
                setup_name="SMC_OB_BUY",
                h1_bias="BULLISH",
                m5_structure="HIGHER_LOW",
                m1_trigger="BOS_RETEST",
                entry_price=2660.20,
                stop_loss=2657.20,
                take_profit=2663.20,
                reasoning="Bullish SMC OB retest setup.",
            )
            neutral_news = NewsAssessment(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                risk_level="LOW",
                macro_bias="BULLISH",
                block_new_trades=False,
                sources_summary="No high-impact news.",
            )

            with (
                patch.object(TradingOrchestrator, "_get_fresh_news", return_value=neutral_news),
                patch.object(MarketAnalystAgent, "run", return_value=tight_signal),
            ):
                cycle = orch.run_trading_cycle(bypass_prefilter=True)

            self.assertFalse(cycle["skipped"])
            self.assertIsNotNone(cycle["execution"])
            self.assertTrue(cycle["execution"]["executed"])  # type: ignore[index]
            self.assertEqual(len(sent_orders), 1)
            # min_tp_points=1000 * point(0.01) = 10.00 -> ask(2660.20) + 10.00 = 2670.20
            self.assertGreaterEqual(sent_orders[0]["tp"], 2670.20)
            open_rows = {int(r["ticket"]): r for r in orch.storage.get_open_scalp_trades()}
            self.assertIn(99001, open_rows)
            self.assertEqual(open_rows[99001]["strategy_category"], "smc")

    def test_web_master_api_and_ui_skill_toggle(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root)

            class _OfflineBridge:
                def __init__(self, _cfg) -> None:
                    pass

                def connect(self) -> None:
                    raise RuntimeError("MT5 offline in unit test")

                def shutdown(self) -> None:
                    pass

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))

            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            self.assertIn("master-skill-matrix", home.text)
            self.assertIn("toggleCategoryEnabled", home.text)

            get_resp = client.get("/api/master/settings")
            self.assertEqual(get_resp.status_code, 200)
            data = get_resp.json()
            self.assertIn("skills", data)
            self.assertGreater(len(data["skills"]), 0)
            self.assertEqual(data["settings"]["modes"]["CONSERVATIVE"]["min_tp_points"], 1000)

            put_resp = client.put(
                "/api/master/settings",
                json={
                    "modes": {
                        "CONSERVATIVE": {
                            "min_tp_points": 1150,
                            "skill_overrides": {
                                "smc": {
                                    "min_tp_points": 1400,
                                    "time_stop_no_progress_seconds": 1500,
                                }
                            },
                        },
                        "AGGRESSIVE": {
                            "skill_overrides": {
                                "smc": {
                                    "enabled": False,
                                }
                            }
                        },
                    }
                },
            )
            self.assertEqual(put_resp.status_code, 200)

            verify_resp = client.get("/api/master/settings").json()
            self.assertEqual(verify_resp["settings"]["modes"]["CONSERVATIVE"]["min_tp_points"], 1150)
            self.assertEqual(
                verify_resp["settings"]["modes"]["CONSERVATIVE"]["skill_overrides"]["smc"]["min_tp_points"],
                1400,
            )
            self.assertEqual(
                verify_resp["settings"]["modes"]["CONSERVATIVE"]["skill_overrides"]["smc"]["time_stop_no_progress_seconds"],
                1500,
            )
            self.assertFalse(
                verify_resp["settings"]["modes"]["AGGRESSIVE"]["skill_overrides"]["smc"]["enabled"]
            )


if __name__ == "__main__":
    unittest.main()
