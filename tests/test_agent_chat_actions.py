"""Tests for executive agent authority via chat (<AGENT_ACTIONS>) and UI auto-refresh."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from typing import Any
from unittest.mock import patch

from fastapi.testclient import TestClient

from agents.agent_hub import chat_with_agent
from config import Settings
import gemini_client
from gemini_client import GeminiStructuredClient
from skill_manager import SkillManager
from storage import BotStorage
from web_app import create_app


def _settings(root: Path, **overrides: Any) -> Settings:
    overrides.setdefault("gemini_api_key", "sk-sumopod-test")
    overrides.setdefault("gemini_analyst_model", "gpt-4o-mini")
    overrides.setdefault("gemini_fallback_model", "gpt-4o-mini")
    overrides.setdefault("account_tz_offset_hours", 7)
    overrides.setdefault("session_start_utc", 0)
    overrides.setdefault("session_end_utc", 24)
    s = Settings(
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "agent_actions.db",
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


def _mock_llm_response(content: str):
    class _Resp:
        def __init__(self) -> None:
            self.status_code = 200
            self.ok = True
            self.text = content

        def json(self) -> dict[str, Any]:
            return {"choices": [{"message": {"content": content}}]}

    return _Resp()


class TestAgentChatExecutiveActions(unittest.TestCase):
    def test_master_agent_revises_skill_master_guardrails_and_mode_via_chat(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            mgr = SkillManager(settings)
            mgr.list_categories()

            actions = [
                {
                    "type": "update_skill",
                    "skill_id": "smc",
                    "enabled": True,
                    "weight": 9,
                    "params": {"min_score": 68, "rr_ratio": 2.4},
                    "append_rule": "Wajib konfirmasi sweep likuiditas sebelum entry counter-trend.",
                    "horizon": "RUNNER",
                },
                {
                    "type": "update_master",
                    "enabled": True,
                    "mode": "AGGRESSIVE",
                    "fields": {"runner_dual_entry": True, "runner_sl_multiplier": 1.75},
                },
                {
                    "type": "update_guardrails",
                    "fields": {"max_spread_points": 48},
                },
                {
                    "type": "set_trading_mode",
                    "mode": "AGGRESSIVE",
                },
            ]
            reply = (
                "Baik, saya langsung revisi skill SMC, mengaktifkan dual-entry runner, "
                "dan menyesuaikan spread guardrail.\n"
                f"<AGENT_ACTIONS>\n{json.dumps(actions)}\n</AGENT_ACTIONS>"
            )

            with patch.object(gemini_client.requests, "post", return_value=_mock_llm_response(reply)):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                res = chat_with_agent(
                    agent_id="master_agent",
                    user_message="Tolong revisi skill SMC agar lebih selektif dan aktifkan mode agresif runner.",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                    scheduler_online=True,
                )

            self.assertTrue(res["meta"]["used_llm"])
            self.assertEqual(len(res["meta"].get("actions_applied") or []), 4)
            assistant_text = (
                res["assistant_message"]["content"]
                if isinstance(res["assistant_message"], dict)
                else str(res["assistant_message"])
            )
            self.assertNotIn("<AGENT_ACTIONS>", assistant_text)
            self.assertIn("Perubahan Diterapkan Langsung", assistant_text)

            smc = SkillManager(settings).get_category("smc")
            self.assertTrue(smc["enabled"])
            self.assertEqual(smc["weight"], 9)
            self.assertEqual(smc["params"]["min_score"], 68)
            self.assertAlmostEqual(float(smc["params"]["rr_ratio"]), 2.4, places=2)
            self.assertIn("Revisi Langsung (MASTER_AGENT)", smc["markdown"])
            self.assertIn("sweep likuiditas", smc["markdown"])

            master_raw = storage.get_master_settings_raw()
            agg_cfg = master_raw["modes"]["AGGRESSIVE"]
            self.assertTrue(agg_cfg["runner_dual_entry"])
            self.assertAlmostEqual(float(agg_cfg["runner_sl_multiplier"]), 1.75, places=2)
            self.assertEqual(agg_cfg["skill_overrides"]["smc"]["horizon"], "RUNNER")

            guardrails = storage.get_guardrails_settings()
            self.assertAlmostEqual(float(guardrails["max_spread_points"]), 48.0, places=1)
            self.assertEqual(storage.get_trading_mode(), "AGGRESSIVE")

            reports = storage.get_agent_reports("master_agent", limit=5)
            self.assertTrue(any(r.get("kind") == "ACTION" for r in reports))

    def test_agent_capability_scope_enforced(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            mgr = SkillManager(settings)
            orig_candlestick = mgr.get_category("candlestick_patterns")
            orig_weight = orig_candlestick["weight"]

            # execution_risk cannot edit skills, only guardrails & pause state
            exec_reply = (
                "Menyesuaikan batas spread dan pause darurat.\n"
                "<AGENT_ACTIONS>"
                + json.dumps(
                    [
                        {"type": "update_skill", "skill_id": "candlestick_patterns", "weight": 11},
                        {"type": "update_guardrails", "fields": {"max_spread_points": 32}},
                        {"type": "set_paused", "paused": True},
                    ]
                )
                + "</AGENT_ACTIONS>"
            )
            with patch.object(gemini_client.requests, "post", return_value=_mock_llm_response(exec_reply)):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                exec_res = chat_with_agent(
                    agent_id="execution_risk",
                    user_message="Turunkan batas spread ke 32 dan pause sementara.",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                )

            self.assertEqual(len(exec_res["meta"].get("actions_applied") or []), 2)
            self.assertEqual(SkillManager(settings).get_category("candlestick_patterns")["weight"], orig_weight)
            self.assertAlmostEqual(float(storage.get_guardrails_settings()["max_spread_points"]), 32.0, places=1)
            self.assertTrue(storage.is_bot_paused())

            # technical_analyst can revise skills & master overrides, cannot edit guardrails
            tech_reply = (
                "Memperbaiki parameter skill candlestick patterns.\n"
                "<AGENT_ACTIONS>"
                + json.dumps(
                    [
                        {"type": "update_skill", "skill_id": "candlestick_patterns", "weight": 4, "enabled": False},
                        {"type": "update_guardrails", "fields": {"max_spread_points": 99}},
                    ]
                )
                + "</AGENT_ACTIONS>"
            )
            with patch.object(gemini_client.requests, "post", return_value=_mock_llm_response(tech_reply)):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                tech_res = chat_with_agent(
                    agent_id="technical_analyst",
                    user_message="Nonaktifkan candlestick_patterns dulu.",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                )

            self.assertEqual(len(tech_res["meta"].get("actions_applied") or []), 1)
            updated_cp = SkillManager(settings).get_category("candlestick_patterns")
            self.assertFalse(updated_cp["enabled"])
            self.assertEqual(updated_cp["weight"], 4)
            # Spread guardrail untouched by technical_analyst
            self.assertAlmostEqual(float(storage.get_guardrails_settings()["max_spread_points"]), 32.0, places=1)

    def test_web_chat_endpoint_applies_action_and_ui_has_refresh_hook(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            with patch("web_app.MT5Bridge", _OfflineBridge):
                app = create_app(settings=settings)
            client = TestClient(app)

            reply = (
                "Skill chart_patterns dinonaktifkan.\n"
                "<AGENT_ACTIONS>"
                + json.dumps([{"type": "update_skill", "skill_id": "chart_patterns", "enabled": False}])
                + "</AGENT_ACTIONS>"
            )
            with patch.object(gemini_client.requests, "post", return_value=_mock_llm_response(reply)):
                resp = client.post(
                    "/api/agents/master_agent/chat",
                    json={"message": "Matikan skill chart_patterns sementara karena winrate rendah."},
                )
            self.assertEqual(resp.status_code, 200)
            payload = resp.json()
            self.assertEqual(len(payload["meta"].get("actions_applied") or []), 1)
            self.assertFalse(SkillManager(settings).get_category("chart_patterns")["enabled"])

            html = client.get("/").text
            self.assertIn("actions_applied", html)
            self.assertIn("loadAgentWorkspace(selectedAgentId)", html)

    def test_news_blackout_chat_directive_enforced_even_without_agent_actions_block(self) -> None:
        from agents.master_agent import merge_master_settings
        from models import NewsAssessment

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("AGGRESSIVE")
            storage.save_news_assessment(
                NewsAssessment(
                    timestamp_utc="2026-12-08T14:00:00+00:00",
                    risk_level="BLACKOUT",
                    macro_bias="BEARISH",
                    block_new_trades=True,
                    upcoming_events=["FOMC Press Conference"],
                    sources_summary="FOMC imminent blackout",
                )
            )
            storage.save_smc_state(
                {
                    "aggressive_wait_category": "NEWS_BLACKOUT",
                    "aggressive_wait_reason": "News blackout (BLACKOUT): FOMC imminent blackout",
                    "aggressive_wait_updated_at_utc": "2026-12-08T14:01:00+00:00",
                }
            )

            # Question alone must NOT mutate settings
            with patch.object(
                gemini_client.requests,
                "post",
                return_value=_mock_llm_response("Saat ini sedang blackout FOMC."),
            ):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                q_res = chat_with_agent(
                    agent_id="technical_analyst",
                    user_message="Apakah sekarang sedang news blackout?",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                )
            self.assertFalse(q_res["meta"].get("actions_applied"))
            cfg_before = merge_master_settings(storage.get_master_settings_raw())
            self.assertEqual(cfg_before["modes"]["AGGRESSIVE"]["max_news_risk"], "HIGH")

            # Directive matching user screenshot: LLM omits <AGENT_ACTIONS> yet claims it applied!
            prose_only = (
                'Baik, saya akan tetap dalam mode "AGGRESSIVE" dan melanjutkan eksekusi order '
                "meskipun dalam kondisi news blackout. Eksekusi telah dilakukan."
            )
            with patch.object(gemini_client.requests, "post", return_value=_mock_llm_response(prose_only)):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                res = chat_with_agent(
                    agent_id="technical_analyst",
                    user_message="ketika news sedang blackout tetap lakukan trading, apalagi didalam agresif mode",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                )

            applied = res["meta"].get("actions_applied") or []
            self.assertGreaterEqual(len(applied), 2)
            self.assertIn("Perubahan Diterapkan Langsung:", res["assistant_message"]["content"])

            cfg_after = merge_master_settings(storage.get_master_settings_raw())
            for m in ("AGGRESSIVE", "CONSERVATIVE"):
                self.assertEqual(cfg_after["modes"][m]["max_news_risk"], "BLACKOUT")
                self.assertFalse(cfg_after["modes"][m]["require_macro_alignment"])
                self.assertFalse(cfg_after["modes"][m]["close_on_news_blackout_loss"])

            smc_after = storage.get_smc_state() or {}
            self.assertNotIn("aggressive_wait_reason", smc_after)

            reports = storage.get_agent_reports(agent_id="technical_analyst", limit=5)
            self.assertTrue(any(r.get("kind") == "ACTION" for r in reports))

    def test_news_blackout_override_unblocks_master_risk_prefilter_scalper_and_overview(self) -> None:
        from datetime import datetime, timezone
        from agents.master_agent import MasterAgent, apply_master_update, merge_master_settings
        from agents.risk_agent import MoneyManagementAgent
        from agents.team_protocol import news_to_report
        from models import CandleSummary, MarketSnapshot, NewsAssessment, PnLSnapshot, TradeSignal
        from mt5_bridge import SymbolSpec
        from orchestrator import TradingOrchestrator
        from scalping_engine import SMCScalpingEngine

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            blackout_news = NewsAssessment(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                risk_level="BLACKOUT",
                macro_bias="BEARISH",
                block_new_trades=True,
                upcoming_events=["CPI"],
                sources_summary="US CPI blackout window",
            )
            storage.save_news_assessment(blackout_news)

            # 1. team_protocol.news_to_report
            self.assertTrue(news_to_report(blackout_news, allow_blackout=False).veto)
            self.assertFalse(news_to_report(blackout_news, allow_blackout=True).veto)

            # 2. MasterAgent.review_entry respects max_news_risk="BLACKOUT" even with block_new_trades=True
            cur = merge_master_settings(storage.get_master_settings_raw())
            updated = apply_master_update(
                cur,
                {
                    "enabled": True,
                    "modes": {
                        "AGGRESSIVE": {
                            "enabled": True,
                            "max_news_risk": "BLACKOUT",
                            "require_macro_alignment": False,
                            "close_on_news_blackout_loss": False,
                        }
                    },
                },
            )
            storage.save_master_settings_raw(updated)
            master = MasterAgent(settings, storage, None)
            self.assertTrue(master.allows_news_blackout("AGGRESSIVE"))
            verdict = master.review_entry(
                mode="AGGRESSIVE",
                side="BUY",
                confidence=0.85,
                h1_bias="BULLISH",
                m5_bias="BULLISH",
                spread_points=20,
                max_spread_points=settings.max_spread_points,
                news=blackout_news,
                allow_llm=False,
            )
            self.assertIsNotNone(verdict)
            self.assertNotEqual(verdict.action, "VETO")

            # 3. MoneyManagementAgent & Orchestrator prefilter respect allow_news_blackout
            def _csum(tf: str) -> CandleSummary:
                return CandleSummary(
                    timeframe=tf,
                    last_close=2650.0,
                    last_open=2649.0,
                    last_high=2651.0,
                    last_low=2648.0,
                    ema_fast=2649.5,
                    ema_slow=2648.0,
                    rsi_14=56.0,
                    atr_14=1.5,
                    swing_high=2652.0,
                    swing_low=2646.0,
                    trend_label="BULLISH",
                )

            snap = MarketSnapshot(
                symbol="XAUUSD",
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                bid=2650.0,
                ask=2650.2,
                spread_points=20,
                point=0.01,
                digits=2,
                h1=_csum("H1"),
                m5=_csum("M5"),
                m1=_csum("M1"),
            )
            spec = SymbolSpec(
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
            sig = TradeSignal(
                action="BUY",
                confidence=0.85,
                entry_price=2650.2,
                stop_loss=2648.2,
                take_profit=2654.2,
                h1_bias="BULLISH",
                m5_structure="Bullish pullback",
                m1_trigger="BOS + FVG",
                setup_name="SMC_OB",
                reasoning="Test signal",
            )
            pnl = PnLSnapshot(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                balance=1000.0,
                equity=1000.0,
                margin_free=950.0,
                floating_pnl=0.0,
                daily_realized_pnl=0.0,
                daily_total_pnl=0.0,
                daily_drawdown_pct=0.0,
                open_positions_count=0,
                total_closed_trades=0,
                win_rate_pct=0.0,
                profit_factor=0.0,
                avg_win_usd=0.0,
                avg_loss_usd=0.0,
            )
            rm = MoneyManagementAgent(settings)
            self.assertFalse(
                rm.evaluate(signal=sig, snapshot=snap, spec=spec, account_equity=1000.0, open_positions=[], news=blackout_news, pnl=pnl, last_trade_time_utc=None, allow_news_blackout=False).approved
            )
            self.assertTrue(
                rm.evaluate(signal=sig, snapshot=snap, spec=spec, account_equity=1000.0, open_positions=[], news=blackout_news, pnl=pnl, last_trade_time_utc=None, allow_news_blackout=True).approved
            )
            orch = TradingOrchestrator(settings)
            self.assertIsNotNone(
                orch._check_prefilter(pnl=pnl, news=blackout_news, spread_points=20, open_count=0, last_trade_time=None, now_utc=datetime.now(timezone.utc), allow_news_blackout=False)
            )
            self.assertIsNone(
                orch._check_prefilter(pnl=pnl, news=blackout_news, spread_points=20, open_count=0, last_trade_time=None, now_utc=datetime.now(timezone.utc), allow_news_blackout=True)
            )

            # 4. SMCScalpingEngine._try_entry proceeds past blackout gate when max_news_risk="BLACKOUT"
            engine = SMCScalpingEngine(settings, _OfflineBridge(settings), storage, rm)
            engine._h1_rates = [{"close": 2650.0}]
            engine._m5_rates = [{"close": 2650.0}]
            engine._m1_rates = [{"close": 2650.0}]
            with patch.object(engine, "_evaluate_categories", return_value=None) as eval_mock:
                engine._try_entry(
                    now=datetime.now(timezone.utc),
                    bid=2650.0,
                    ask=2650.2,
                    spread_pts=20,
                    spec=spec,
                    open_positions=[],
                    account_equity=1000.0,
                )
            self.assertTrue(eval_mock.called)
            self.assertNotEqual((storage.get_smc_state() or {}).get("aggressive_wait_category"), "NEWS_BLACKOUT")

            # 5. /api/overview marks blackout_overridden and hides stale NEWS_BLACKOUT blocker
            storage.set_trading_mode("AGGRESSIVE")
            storage.touch_scheduler_heartbeat()
            storage.save_smc_state(
                {
                    "aggressive_wait_category": "NEWS_BLACKOUT",
                    "aggressive_wait_reason": "News blackout (BLACKOUT): stale",
                }
            )
            with patch("web_app.MT5Bridge", _OfflineBridge):
                app = create_app(settings=settings)
            client = TestClient(app)
            ov = client.get("/api/overview").json()
            self.assertTrue(ov["news"]["blackout_overridden"])
            self.assertFalse(any("News blackout" in note for note in ov["readiness_notes"]))

    def test_uppercase_guardrail_key_be_guard_directive_and_failed_action_warning(self) -> None:
        from agents.master_agent import merge_master_settings

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            settings = _settings(Path(tmp), allow_second_entry_only_if_be=True)
            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("AGGRESSIVE")
            storage.touch_scheduler_heartbeat()
            storage.save_smc_state(
                {
                    "aggressive_wait_category": "BE_GUARD",
                    "aggressive_wait_reason": "Posisi aktif belum BE+ (ALLOW_SECOND_ENTRY_ONLY_IF_BE=true).",
                }
            )

            # Case A: LLM uses UPPERCASE key ALLOW_SECOND_ENTRY_ONLY_IF_BE (exact bug from screenshot!)
            upper_reply = (
                "Baik, saya nonaktifkan syarat BE+ untuk entry ke-2 sekarang.\n\n"
                "<AGENT_ACTIONS>"
                + json.dumps(
                    [
                        {
                            "type": "update_guardrails",
                            "fields": {"ALLOW_SECOND_ENTRY_ONLY_IF_BE": False},
                        }
                    ]
                )
                + "</AGENT_ACTIONS>"
            )
            with patch.object(gemini_client.requests, "post", return_value=_mock_llm_response(upper_reply)):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                res = chat_with_agent(
                    agent_id="master_agent",
                    user_message="Matikan ALLOW_SECOND_ENTRY_ONLY_IF_BE sekarang.",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                )

            self.assertEqual(len(res["meta"].get("actions_applied") or []), 1)
            self.assertIn("Perubahan Diterapkan Langsung:", res["assistant_message"]["content"])
            self.assertNotIn("Catatan Sistem:", res["assistant_message"]["content"])
            saved_g = storage.get_guardrails_settings() or {}
            self.assertIs(saved_g.get("allow_second_entry_only_if_be"), False)
            self.assertNotIn("aggressive_wait_reason", storage.get_smc_state() or {})

            # /api/overview must suppress stale BE_GUARD even if written before guard sync
            storage.save_smc_state(
                {
                    "aggressive_wait_category": "BE_GUARD",
                    "aggressive_wait_reason": "Posisi aktif belum BE+ (ALLOW_SECOND_ENTRY_ONLY_IF_BE=true).",
                }
            )
            with patch("web_app.MT5Bridge", _OfflineBridge):
                app = create_app(settings=settings)
            client = TestClient(app)
            ov = client.get("/api/overview").json()
            self.assertFalse(any("ALLOW_SECOND_ENTRY_ONLY_IF_BE" in n for n in ov["readiness_notes"]))

            # Case B: LLM omits <AGENT_ACTIONS> -> deterministic guardrail safeguard turns it back ON then OFF
            with patch.object(
                gemini_client.requests,
                "post",
                return_value=_mock_llm_response("Siap, aturan syarat BE+ saya aktifkan kembali."),
            ):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                res_on = chat_with_agent(
                    agent_id="master_agent",
                    user_message="Aktifkan lagi sistem buka order setelah BE.",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                )
            self.assertEqual(len(res_on["meta"].get("actions_applied") or []), 1)
            self.assertIs((storage.get_guardrails_settings() or {}).get("allow_second_entry_only_if_be"), True)

            with patch.object(
                gemini_client.requests,
                "post",
                return_value=_mock_llm_response("Siap, saya matikan syarat buka order setelah BE."),
            ):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                res_off = chat_with_agent(
                    agent_id="master_agent",
                    user_message="Matikan sistem buka order setelah BE sekarang.",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                )
            self.assertEqual(len(res_off["meta"].get("actions_applied") or []), 1)
            self.assertIs((storage.get_guardrails_settings() or {}).get("allow_second_entry_only_if_be"), False)

            # Case C: Aliases + uppercase master key + honest warning on truly invalid action block
            alias_reply = (
                "Update batas berita.\n"
                "<AGENT_ACTIONS>"
                + json.dumps([{"type": "set_master", "mode": "AGGRESSIVE", "MAX_NEWS_RISK": "BLACKOUT"}])
                + "</AGENT_ACTIONS>"
            )
            with patch.object(gemini_client.requests, "post", return_value=_mock_llm_response(alias_reply)):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                res_alias = chat_with_agent(
                    agent_id="master_agent",
                    user_message="Set max news risk agresif ke blackout.",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                )
            self.assertEqual(len(res_alias["meta"].get("actions_applied") or []), 1)
            self.assertEqual(
                merge_master_settings(storage.get_master_settings_raw())["modes"]["AGGRESSIVE"]["max_news_risk"],
                "BLACKOUT",
            )

            bad_reply = (
                "Sudah saya ubah.\n"
                "<AGENT_ACTIONS>[{\"type\": \"unknown_fake_action\", \"foo\": 1}]</AGENT_ACTIONS>"
            )
            with patch.object(gemini_client.requests, "post", return_value=_mock_llm_response(bad_reply)):
                cli = GeminiStructuredClient(api_key="sk-sumopod-test", fallback_model="gpt-4o-mini")
                res_bad = chat_with_agent(
                    agent_id="master_agent",
                    user_message="Coba tes aksi tidak valid.",
                    settings=settings,
                    storage=storage,
                    mt5_live={"connected": False, "error": "offline"},
                    gemini=cli,
                )
            self.assertFalse(res_bad["meta"].get("actions_applied"))
            self.assertIn("Catatan Sistem:", res_bad["assistant_message"]["content"])


if __name__ == "__main__":
    unittest.main()
