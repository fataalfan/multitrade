"""Tests for Web Drawdown / Risk / Guardrails customization and live hot-reload."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from config import Settings, sanitize_guardrails_payload
from orchestrator import TradingOrchestrator
from web_app import create_app


def _settings(root: Path, **overrides: Any) -> Settings:
    s = Settings(
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "gr.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=Path(__file__).resolve().parent.parent / "web",
        gemini_api_key="",
        max_daily_loss_pct=3.0,
        risk_per_trade_pct=0.5,
        max_spread_points=45,
        min_lot=0.01,
        max_lot=2.0,
        **overrides,
    )
    s.ensure_dirs()
    s.active_skill_path.write_text("# Active\n", encoding="utf-8")
    return s


class TestWebGuardrails(unittest.TestCase):
    def test_sanitize_clamps_and_orders_lots(self) -> None:
        cleaned = sanitize_guardrails_payload(
            {
                "max_daily_loss_pct": 999,
                "risk_per_trade_pct": 0.001,
                "min_lot": 1.5,
                "max_lot": 0.5,
                "max_open_positions": 99,
                "unknown_field": 123,
            }
        )
        self.assertEqual(cleaned["max_daily_loss_pct"], 50.0)
        self.assertEqual(cleaned["risk_per_trade_pct"], 0.05)
        self.assertEqual(cleaned["max_lot"], 1.5)
        self.assertEqual(cleaned["max_open_positions"], 10)
        self.assertNotIn("unknown_field", cleaned)

    def test_web_api_persistence_hot_reload_and_reset(self) -> None:
        class _OfflineBridge:
            def __init__(self, _cfg: Any) -> None:
                pass

            def connect(self) -> None:
                raise RuntimeError("offline")

            def shutdown(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            orch = TradingOrchestrator(settings)
            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))

            home = client.get("/").text
            self.assertIn("guardrails-modal", home)
            self.assertIn("openGuardrailsModal()", home)

            g0 = client.get("/api/guardrails").json()
            self.assertFalse(g0["has_overrides"])
            self.assertEqual(g0["guardrails"]["max_daily_loss_pct"], 3.0)

            upd = client.put(
                "/api/guardrails",
                json={
                    "max_daily_loss_pct": 5.5,
                    "risk_per_trade_pct": 0.8,
                    "max_spread_points": 60,
                    "be_trigger_points": 70,
                    "trailing_distance_points": 50,
                    "allow_second_entry_only_if_be": False,
                },
            )
            self.assertEqual(upd.status_code, 200, upd.text)
            g1 = upd.json()["guardrails"]
            self.assertEqual(g1["max_daily_loss_pct"], 5.5)
            self.assertEqual(g1["risk_per_trade_pct"], 0.8)
            self.assertEqual(g1["max_spread_points"], 60)
            self.assertFalse(g1["allow_second_entry_only_if_be"])

            # /api/overview immediately reflects updated guardrails
            ov_cfg = client.get("/api/overview").json()["config"]
            self.assertEqual(ov_cfg["max_daily_loss_pct"], 5.5)
            self.assertEqual(ov_cfg["risk_per_trade_pct"], 0.8)
            self.assertEqual(ov_cfg["max_spread_points"], 60)

            # Orchestrator & Risk Agent hot-sync without reconnecting MT5
            changed = orch.sync_active_account(reconnect=False)
            self.assertTrue(changed)
            self.assertEqual(orch.settings.max_daily_loss_pct, 5.5)
            self.assertEqual(orch.risk_agent.settings.max_daily_loss_pct, 5.5)
            self.assertEqual(orch.risk_agent.settings.risk_per_trade_pct, 0.8)

            # Reset restores defaults
            rst = client.delete("/api/guardrails")
            self.assertEqual(rst.status_code, 200)
            self.assertFalse(rst.json()["has_overrides"])
            self.assertEqual(rst.json()["guardrails"]["max_daily_loss_pct"], 3.0)
            self.assertTrue(orch.sync_active_account(reconnect=False))
            self.assertEqual(orch.settings.max_daily_loss_pct, 3.0)


if __name__ == "__main__":
    unittest.main()
