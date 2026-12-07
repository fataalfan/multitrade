"""Tests for control panel daily trade log count, 2-way agent chat, and aggressive mode wait reasons."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from agents.agent_hub import chat_with_agent
from agents.master_agent import apply_master_update, merge_master_settings
from agents.risk_agent import MoneyManagementAgent
from config import Settings
import gemini_client
from gemini_client import GeminiStructuredClient
from models import ExecutionResult, RiskDecision, TradeSignal
from mt5_bridge import SymbolSpec
from scalping_engine import SMCScalpingEngine
from skill_manager import SkillManager
from smc import StructureResult
from storage import BotStorage
from web_app import create_app


def _settings(root: Path, **overrides: Any) -> Settings:
    overrides.setdefault("gemini_api_key", "")
    overrides.setdefault("account_tz_offset_hours", 7)
    overrides.setdefault("session_start_utc", 0)
    overrides.setdefault("session_end_utc", 24)
    s = Settings(
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "panel_chat.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=Path(__file__).resolve().parent.parent / "web",
        **overrides,
    )
    s.ensure_dirs()
    s.active_skill_path.write_text("# Active\n", encoding="utf-8")
    return s


class _OfflineBridge:
    def __init__(self, _cfg: Any) -> None:
        pass

    def connect(self) -> None:
        raise RuntimeError("MT5 offline")

    def shutdown(self) -> None:
        pass


class TestControlPanelDailyCountAndReasons(unittest.TestCase):
    def test_daily_trade_log_count_not_stuck_at_35_and_flattens_reasons(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)

            now_utc = datetime.now(timezone.utc)
            yesterday_iso = (now_utc - timedelta(days=2)).isoformat()
            today_iso = now_utc.isoformat()

            # Insert 10 old cycles and 45 today cycles (> 35)
            conn = storage._connect()
            try:
                with conn:
                    for i in range(10):
                        sig = TradeSignal(
                            action="WAIT",
                            confidence=0.0,
                            setup_name="Old_Setup",
                            h1_bias="NEUTRAL",
                            m5_structure="M5=NEUTRAL",
                            m1_trigger="None",
                            reasoning=f"Old wait {i}",
                        )
                        rsk = RiskDecision(approved=False, reason=f"Old risk {i}")
                        conn.execute(
                            """
                            INSERT INTO cycle_runs (
                                timestamp_utc, symbol, action, confidence, approved,
                                executed, dry_run, signal_json, risk_json, execution_json
                            ) VALUES (?, 'XAUUSD', 'WAIT', 0.0, 0, 0, 0, ?, ?, NULL)
                            """,
                            (yesterday_iso, sig.model_dump_json(), rsk.model_dump_json()),
                        )
                    for i in range(45):
                        act = "BUY" if i % 5 == 0 else "WAIT"
                        app = act == "BUY"
                        exe_flag = 1 if app else 0
                        sig = TradeSignal(
                            action=act,
                            confidence=0.85 if app else 0.0,
                            setup_name=f"Setup_{i}",
                            h1_bias="BULLISH",
                            m5_structure="M5=BULLISH",
                            m1_trigger="Trigger_Test",
                            reasoning=f"Alasan order #{i}",
                        )
                        rsk = RiskDecision(
                            approved=app,
                            lot_size=0.10 if app else 0.0,
                            reason=f"Risk detail #{i}",
                        )
                        exe = (
                            ExecutionResult(
                                executed=True,
                                dry_run=False,
                                action="BUY",
                                symbol="XAUUSD",
                                lot_size=0.10,
                                price=2650.0,
                                ticket=1000 + i,
                                comment="OK",
                            )
                            if app
                            else None
                        )
                        conn.execute(
                            """
                            INSERT INTO cycle_runs (
                                timestamp_utc, symbol, action, confidence, approved,
                                executed, dry_run, signal_json, risk_json, execution_json
                            ) VALUES (?, 'XAUUSD', ?, ?, ?, ?, 0, ?, ?, ?)
                            """,
                            (
                                today_iso,
                                act,
                                sig.confidence,
                                1 if app else 0,
                                exe_flag,
                                sig.model_dump_json(),
                                rsk.model_dump_json(),
                                exe.model_dump_json() if exe else None,
                            ),
                        )
            finally:
                conn.close()

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))
            ov = client.get("/api/overview").json()

            self.assertEqual(ov["daily_trade_log_stats"]["total_cycles"], 45)
            self.assertEqual(ov["daily_trade_log_stats"]["executed_count"], 9)
            self.assertEqual(ov["daily_trade_log_stats"]["wait_count"], 36)
            self.assertEqual(len(ov["cycles"]), 55)

            top = ov["cycles"][0]
            self.assertEqual(top["setup_name"], "Setup_44")
            self.assertEqual(top["reasoning"], "Alasan order #44")
            self.assertEqual(top["risk_reason"], "Risk detail #44")
            self.assertEqual(top["status_label"], "WAIT")

            html = client.get("/").text
            self.assertIn("daily_trade_log_stats", html)
            self.assertIn("tradelog-daily-summary", html)
            self.assertIn("c.signal || {}", html)


class TestTwoWayAgentChat(unittest.TestCase):
    def test_multi_turn_chat_and_model_fallback_and_diagnostic_offline_reply(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(
                Path(tmp),
                gemini_api_key="sk-sumopod-test",
                gemini_analyst_model="missing-model",
                gemini_fallback_model="gpt-4o-mini",
            )
            storage = BotStorage(settings.db_path)
            storage.save_smc_state(
                {
                    "h1_bias": "NEUTRAL",
                    "m5_bias": "NEUTRAL",
                    "aggressive_wait_category": "HIGH_SPREAD",
                    "aggressive_wait_reason": "Spread 62 pts > batas maks 45 pts.",
                }
            )

            captured_payloads: list[dict[str, Any]] = []

            class _Resp:
                def __init__(self, code: int, body: dict[str, Any]) -> None:
                    self.status_code = code
                    self.ok = 200 <= code < 300
                    self._body = body
                    self.text = str(body)

                def json(self) -> dict[str, Any]:
                    return self._body

            def _fake_post(url: str, headers=None, json=None, timeout=30):
                captured_payloads.append(json)
                if json["model"] == "missing-model":
                    return _Resp(404, {"error": "model_not_found"})
                return _Resp(
                    200,
                    {
                        "choices": [
                            {
                                "message": {
                                    "content": "Halo! Spread saat ini 62 pts melebihi batas 45 pts sehingga order ditahan."
                                }
                            }
                        ]
                    },
                )

            with patch.object(gemini_client.requests, "post", side_effect=_fake_post):
                cli = GeminiStructuredClient(
                    api_key="sk-sumopod-test",
                    fallback_model="gpt-4o-mini",
                )
                r1 = chat_with_agent(
                    agent_id="technical_analyst",
                    user_message="Halo, kenapa mode agresif belum ada order?",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                    scheduler_online=True,
                )
                self.assertTrue(r1["meta"]["used_llm"])
                self.assertEqual(captured_payloads[-1]["model"], "gpt-4o-mini")

                # Second turn must carry the first user + assistant messages in multi-turn format
                r2 = chat_with_agent(
                    agent_id="technical_analyst",
                    user_message="Kalau batas spread dinaikkan ke 65 apakah aman?",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                    scheduler_online=True,
                )
                self.assertTrue(r2["meta"]["used_llm"])
                msgs_sent = captured_payloads[-1]["messages"]
                roles = [m["role"] for m in msgs_sent]
                self.assertEqual(roles, ["system", "user", "assistant", "user"])
                self.assertIn("kenapa mode agresif belum ada order", msgs_sent[1]["content"])
                self.assertIn("Spread saat ini 62 pts", msgs_sent[2]["content"])
                self.assertIn("batas spread dinaikkan ke 65", msgs_sent[3]["content"])

            # Offline / no-API fallback must still answer why orders are WAIT directly
            r_off = chat_with_agent(
                agent_id="execution_risk",
                user_message="Kenapa semua order status wait dan tidak eksekusi?",
                settings=settings,
                storage=storage,
                mt5_live={"connected": False, "error": "offline"},
                gemini=None,
                scheduler_online=True,
            )
            self.assertFalse(r_off["meta"]["used_llm"])
            self.assertIn("llm_error", r_off["meta"])
            content = r_off["assistant_message"]["content"]
            self.assertIn("Spread 62 pts > batas maks 45 pts", content)


class TestAggressiveModeWaitAndOrderReasons(unittest.TestCase):
    def test_aggressive_engine_logs_clear_wait_and_veto_reasons(self) -> None:
        class _FakeMT5:
            def __init__(self) -> None:
                self.tick = {"bid": 2650.0, "ask": 2650.65, "spread_points": 65, "time_msc": 1000}
                self.orders: list[dict[str, Any]] = []

            def get_symbol_spec(self) -> SymbolSpec:
                return SymbolSpec(
                    name="XAUUSD",
                    digits=2,
                    point=0.01,
                    trade_tick_size=0.01,
                    trade_tick_value=1.0,
                    volume_min=0.01,
                    volume_max=10.0,
                    volume_step=0.01,
                    filling_mode=1,
                )

            def get_rates(self, tf: str, bars: int = 160) -> list[dict[str, Any]]:
                base = 1764800000
                return [
                    {
                        "time": base + i * 60,
                        "open": 2650.0,
                        "high": 2650.5,
                        "low": 2649.5,
                        "close": 2650.2,
                        "tick_volume": 100,
                    }
                    for i in range(bars)
                ]

            def get_tick(self, _spec: Any) -> dict[str, Any]:
                return dict(self.tick)

            def get_open_positions(self, magic_only: bool = True) -> list[dict[str, Any]]:
                return []

            def get_account_info(self) -> dict[str, Any]:
                return {"equity": 10000.0, "balance": 10000.0}

            def get_closed_trades(self, days: int = 1, magic_only: bool = True) -> list[Any]:
                return []

            def send_market_order(self, **kwargs: Any) -> ExecutionResult:
                self.orders.append(kwargs)
                return ExecutionResult(
                    executed=False,
                    dry_run=False,
                    action=kwargs["action"],
                    symbol="XAUUSD",
                    lot_size=kwargs["lot_size"],
                    price=2650.0,
                    comment="MT5 AutoTrading disabled by client",
                )

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp), max_spread_points=45)
            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("AGGRESSIVE")
            # Disable fast M1/M5 skills, leave only strict_execution_rules enabled
            mgr = SkillManager(settings)
            for cid in ("smc", "snr", "price_action", "momentum_ema", "chart_patterns", "candlestick_patterns", "rbr_dbd"):
                mgr.update_category(cid, enabled=False)

            fake = _FakeMT5()
            engine = SMCScalpingEngine(settings, fake, storage, MoneyManagementAgent(settings))  # type: ignore[arg-type]
            now = datetime(2026, 12, 7, 5, 0, tzinfo=timezone.utc)

            # 1. High spread -> returns None & logs WAIT reason cleanly
            res1 = engine.step_once(now_utc=now)
            self.assertIsNone(res1)
            cycles = storage.get_recent_cycles(limit=10)
            self.assertEqual(len(cycles), 1)
            self.assertEqual(cycles[0]["action"], "WAIT")
            self.assertIn("Spread 65 pts > batas maks 45 pts", cycles[0]["risk_reason"])

            # 2. Next tick 1s later with same wait category -> throttled (no spam)
            res2 = engine.step_once(now_utc=now + timedelta(seconds=1))
            self.assertIsNone(res2)
            self.assertEqual(len(storage.get_recent_cycles(limit=10)), 1)

            # 3. Spread normalizes, only strict_execution_rules active -> category changes to NO_SETUP -> logged clearly
            fake.tick = {"bid": 2650.0, "ask": 2650.25, "spread_points": 25, "time_msc": 2000}
            res3 = engine.step_once(now_utc=now + timedelta(seconds=2))
            self.assertIsNone(res3)
            cycles = storage.get_recent_cycles(limit=10)
            self.assertEqual(len(cycles), 2)
            self.assertIn("STRICT EXECUTION RULES", cycles[0]["reasoning"])

            # 4. If an order is attempted and MT5 rejects execution -> logged as EXEC_FAILED with MT5 comment
            from strategies import StrategyTrigger

            engine._evaluate_categories = lambda **kw: StrategyTrigger(  # type: ignore[method-assign]
                category_id="smc",
                category_name="Smart Money Concept (SMC)",
                side="BUY",
                zone_id="Z_TEST_1",
                sl_anchor_low=2648.0,
                sl_anchor_high=2650.0,
                reason="SMC OB+FVG POI test",
                weight=9,
            )
            res4 = engine.step_once(now_utc=now + timedelta(seconds=3))
            self.assertIsNotNone(res4)
            cycles = storage.get_recent_cycles(limit=10)
            self.assertEqual(cycles[0]["status_label"], "EXEC_FAILED")
            self.assertIn("MT5 AutoTrading disabled by client", cycles[0]["risk_reason"])
            self.assertIn("SMC OB+FVG POI test", cycles[0]["reasoning"])


if __name__ == "__main__":
    unittest.main()
