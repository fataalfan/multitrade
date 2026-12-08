"""Smoke & structural tests for the institutional Quant Dark UI/UX architecture."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from config import Settings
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


if __name__ == "__main__":
    unittest.main()
