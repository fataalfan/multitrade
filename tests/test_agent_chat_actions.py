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


if __name__ == "__main__":
    unittest.main()
