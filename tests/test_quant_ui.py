"""Smoke & structural tests for the institutional Quant Dark UI/UX architecture."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from config import Settings
from models import ExecutionResult
from web_app import create_app


class _OfflineBridge:
    def __init__(self, _cfg: Any) -> None:
        pass

    def connect(self) -> None:
        raise RuntimeError("MT5 offline")

    def shutdown(self) -> None:
        pass


class TestQuantDarkUIRedesign(unittest.TestCase):
    def test_quant_dark_palette_controls_and_zero_emojis(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "ui.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
                gemini_api_key="",
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active\n", encoding="utf-8")

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))
            res = client.get("/")
            self.assertEqual(res.status_code, 200)
            html = res.text

            # Quant Dark palette tuned to Multi Trade logo emerald (#12B07D) & tabular numerals
            self.assertIn("--bg: #090D16;", html)
            self.assertIn("--panel: #111623;", html)
            self.assertIn("--green: #12B07D;", html)
            self.assertIn("Multi Trade", html)
            self.assertIn("/assets/multi-trade-mark.png", html)
            self.assertIn("/assets/multi-trade-favicon.png", html)
            self.assertIn("font-variant-numeric: tabular-nums;", html)
            self.assertIn("grid-template-columns: 214px minmax(0, 1fr);", html)

            # Logo static assets served cleanly with zero path-traversal exposure
            for asset_name in ("multi-trade-mark.png", "multi-trade-favicon.png", "multi-trade-logo.png"):
                a_res = client.get(f"/assets/{asset_name}")
                self.assertEqual(a_res.status_code, 200)
                self.assertTrue(a_res.content.startswith(b"\x89PNG"))
            self.assertEqual(client.get("/assets/nonexistent.png").status_code, 404)

            # Login page also carries Multi Trade branding & emerald theme
            login_html = (Path(__file__).resolve().parent.parent / "web" / "login.html").read_text(encoding="utf-8")
            self.assertIn("Multi Trade", login_html)
            self.assertIn("#12B07D", login_html)
            self.assertIn("/assets/multi-trade-mark.png", login_html)

            # Custom checkbox toggle switch & rendered Skill Markdown preview + Edit Aturan
            self.assertIn("appearance: none;", html)
            self.assertIn("skill-md-preview", html)
            self.assertIn("toggleSkillEditMode()", html)
            self.assertIn("Edit Aturan", html)

            # Relocated Topbar controls: account dropdown, AI popover, Aksi AI, permanent Pause, Close All + dirty Save
            self.assertIn("topbar-accounts-dd-list", html)
            self.assertIn("dd-ai-menu", html)
            self.assertIn("dd-actions-menu", html)
            self.assertIn("btn-close-all", html)
            self.assertIn("closeAllPositions()", html)
            self.assertIn("markPosDirty(", html)

            # 4-col Skill Winrate top-6 toggle & 1-line Alert Strip detail
            self.assertIn("grid-template-columns: repeat(4, minmax(0, 1fr));", html)
            self.assertIn("btn-toggle-all-skills", html)
            self.assertIn("openBannerDetailModal()", html)

            # No leftover colorful UI emojis
            for emoji in ("⚡", "🛡️", "👑", "🧠", "🤖", "📊", "📰", "🧬", "💰", "🧾", "👥", "💬", "📋", "🎯", "📅", "💾", "🕯️", "📐", "🚀"):
                self.assertNotIn(emoji, html, f"Emoji {emoji} should have been removed")

            # Bulk SL/TP bar in Trade Aktif
            self.assertIn("bulk-sltp-bar", html)
            self.assertIn("bulkModifyPositions()", html)

    def test_bulk_modify_sl_tp_api(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "bulk.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
                gemini_api_key="",
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active\n", encoding="utf-8")

            calls: list[tuple[int, Any, Any]] = []

            class _FakeBridge:
                def __init__(self, _cfg: Any) -> None:
                    pass

                def connect(self) -> None:
                    pass

                def shutdown(self) -> None:
                    pass

                def get_open_positions(self, **_kw) -> list[dict[str, Any]]:
                    return [
                        {"ticket": 1001, "type": "BUY", "sl": 3700.0, "tp": 3720.0},
                        {"ticket": 1002, "type": "BUY", "sl": 3705.0, "tp": 3730.0},
                        {"ticket": 1003, "type": "SELL", "sl": 3740.0, "tp": 3710.0},
                    ]

                def modify_position_sl_tp(self, ticket: int, sl: Any, tp: Any) -> ExecutionResult:
                    calls.append((ticket, sl, tp))
                    return ExecutionResult(
                        executed=True,
                        dry_run=False,
                        ticket=ticket,
                        symbol="XAUUSDc",
                        action="MODIFY_SLTP",
                        lot_size=0.01,
                        stop_loss=sl,
                        take_profit=tp,
                        retcode=10009,
                    )

            client = TestClient(create_app(settings, bridge_factory=_FakeBridge))

            # Validation: neither SL nor TP provided -> 400
            bad = client.post("/api/positions/bulk-modify", json={"side": "ALL"})
            self.assertEqual(bad.status_code, 400)

            # Update BUY positions TP -> 3720.0 (ticket 1001 already at 3720 -> skipped, ticket 1002 updated!)
            res_buy = client.post(
                "/api/positions/bulk-modify",
                json={"side": "BUY", "take_profit": 3720.0},
            )
            self.assertEqual(res_buy.status_code, 200)
            body = res_buy.json()
            self.assertTrue(body["ok"])
            self.assertEqual(body["total_matched"], 2)
            self.assertEqual(body["updated"], 1)
            self.assertEqual(body["skipped"], 1)
            self.assertEqual(calls, [(1002, None, 3720.0)])

            # Update ALL positions SL & TP simultaneously
            calls.clear()
            res_all = client.post(
                "/api/positions/bulk-modify",
                json={"side": "ALL", "stop_loss": 3695.0, "take_profit": 3750.0},
            )
            self.assertEqual(res_all.status_code, 200)
            body_all = res_all.json()
            self.assertTrue(body_all["ok"])
            self.assertEqual(body_all["total_matched"], 3)
            self.assertEqual(body_all["updated"], 3)
            self.assertEqual(len(calls), 3)


if __name__ == "__main__":
    unittest.main()
