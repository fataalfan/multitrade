"""Tests for the Management -> Jurnaling Trade console, auto-sync, and outcome classification."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from config import Settings
from journal import (
    classify_actual_outcome,
    classify_market_session,
    compute_rr_metrics,
    format_duration_id,
)
from storage import BotStorage
from web_app import create_app


class TestJournalHelpers(unittest.TestCase):
    def test_market_session_classification(self) -> None:
        self.assertEqual(classify_market_session("2026-12-16T03:30:00+00:00"), "Asia (Tokyo)")
        self.assertEqual(classify_market_session("2026-12-16T08:15:00+00:00"), "London")
        self.assertEqual(classify_market_session("2026-12-16T13:30:00+00:00"), "London–NY Overlap")
        self.assertEqual(classify_market_session("2026-12-16T18:00:00+00:00"), "New York")
        self.assertEqual(classify_market_session("2026-12-16T22:10:00+00:00"), "Sydney / Late NY")

    def test_actual_outcome_distinguishes_tp_sl_plus_be_sl_and_manual(self) -> None:
        # Take Profit hit
        self.assertEqual(
            classify_actual_outcome(
                status="CLOSED",
                side="BUY",
                entry_price=3720.0,
                close_price=3726.0,
                sl_price=3717.0,
                tp_price=3726.0,
                net_pnl=60.0,
                close_reason_code="TP",
            ),
            "TP",
        )
        # Trailing / BE+ Profit Lock (MT5 reports SL hit, but net PnL is positive -> SL+)
        self.assertEqual(
            classify_actual_outcome(
                status="CLOSED",
                side="BUY",
                entry_price=3720.0,
                close_price=3722.0,
                sl_price=3717.0,
                tp_price=3728.0,
                net_pnl=18.5,
                close_reason_code="SL",
                comment="[sl 3722.00]",
            ),
            "SL+",
        )
        # Break Even close
        self.assertEqual(
            classify_actual_outcome(
                status="CLOSED",
                side="SELL",
                entry_price=3720.0,
                close_price=3720.0,
                net_pnl=0.0,
                exit_reason="BE+_TRAIL",
            ),
            "BE",
        )
        # Regular Stop Loss
        self.assertEqual(
            classify_actual_outcome(
                status="CLOSED",
                side="BUY",
                entry_price=3720.0,
                close_price=3717.0,
                sl_price=3717.0,
                net_pnl=-30.0,
                close_reason_code="SL",
            ),
            "SL",
        )
        # Manual close
        self.assertEqual(
            classify_actual_outcome(
                status="CLOSED",
                side="BUY",
                entry_price=3720.0,
                close_price=3723.0,
                sl_price=3715.0,
                tp_price=3730.0,
                net_pnl=30.0,
                close_reason_code="MANUAL",
            ),
            "MANUAL",
        )

    def test_rr_and_duration_formatting(self) -> None:
        rr_p, rr_r = compute_rr_metrics(
            side="BUY",
            entry_price=3720.0,
            sl_price=3718.0,
            tp_price=3726.0,
            close_price=3724.0,
        )
        self.assertEqual(rr_p, 3.0)
        self.assertEqual(rr_r, 2.0)
        self.assertEqual(format_duration_id(45), "45d")
        self.assertEqual(format_duration_id(135), "2m 15d")
        self.assertEqual(format_duration_id(3900), "1j 5m")


class TestJournalAPIAndAutoSync(unittest.TestCase):
    def test_auto_sync_agent_and_manual_trades_preserves_manual_reason_edits(self) -> None:
        now = datetime.now(timezone.utc)
        open_agent = (now - timedelta(minutes=25)).isoformat()
        close_agent = (now - timedelta(minutes=10)).isoformat()
        open_manual = (now - timedelta(minutes=5)).isoformat()

        class _FakeJournalBridge:
            def __init__(self, _cfg: Any) -> None:
                pass

            def connect(self) -> None:
                return None

            def shutdown(self) -> None:
                return None

            def get_account_info(self) -> dict[str, Any]:
                return {"currency": "USD", "balance": 2000.0, "equity": 2025.0}

            def get_open_positions(self, magic_only: bool = False) -> list[dict[str, Any]]:
                return [
                    {
                        "ticket": 99002,
                        "symbol": "XAUUSDc",
                        "type": "SELL",
                        "volume": 0.05,
                        "price_open": 3730.00,
                        "price_current": 3727.50,
                        "sl": 3733.00,
                        "tp": 3722.00,
                        "profit": 12.50,
                        "swap": 0.0,
                        "magic": 0,
                        "is_bot": False,
                        "time_utc": open_manual,
                        "comment": "",
                    }
                ]

            def get_journal_history(self, days: int = 30, all_symbols: bool = False) -> list[dict[str, Any]]:
                return [
                    {
                        "ticket": 99001,
                        "symbol": "XAUUSDc",
                        "side": "BUY",
                        "volume": 0.10,
                        "entry_price": 3718.00,
                        "close_price": 3721.50,
                        "sl_price": 3715.00,
                        "tp_price": 3725.00,
                        "net_pnl": 35.00,
                        "opened_at_utc": open_agent,
                        "closed_at_utc": close_agent,
                        "duration_seconds": 900.0,
                        "magic": 20260301,
                        "is_bot": True,
                        "close_reason_code": "SL",
                        "comment": "SMC_ZONE1 | [sl 3721.50]",
                    }
                ]

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "journal.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
                gemini_api_key="",
            )
            cfg.ensure_dirs()
            cfg.active_skill_path.write_text("# Active\n", encoding="utf-8")

            storage = BotStorage(cfg.db_path)
            storage.save_smc_state({"h1_bias": "BULLISH", "m5_bias": "BULLISH"})
            storage.record_scalp_open(
                ticket=99001,
                zone_id="SMC_ZONE1",
                strategy_category="smc",
                side="BUY",
                volume=0.10,
                entry_price=3718.00,
                initial_sl=3715.00,
                tp=3725.00,
                opened_at_utc=open_agent,
            )
            storage.mark_scalp_be_locked(99001)
            storage.record_scalp_close(
                ticket=99001,
                close_price=3721.50,
                net_pnl=35.00,
                hold_seconds=900.0,
                exit_reason="BE+_TRAIL",
            )

            app = create_app(cfg, bridge_factory=_FakeJournalBridge)
            client = TestClient(app)

            # 1. Auto-sync via GET /api/journal populates BOTH Agent closed trade (SL+) and Manual open trade!
            res = client.get("/api/journal?days=30&sync=true")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["mt5_connected"])
            entries = {e["ticket"]: e for e in body["entries"]}
            self.assertIn(99001, entries)
            self.assertIn(99002, entries)

            agent_e = entries[99001]
            self.assertEqual(agent_e["source"], "AGENT")
            self.assertEqual(agent_e["status"], "CLOSED")
            self.assertEqual(agent_e["actual_outcome"], "SL+")
            self.assertEqual(agent_e["duration_label"], "15m")
            self.assertTrue(agent_e["entry_reason"])

            manual_e = entries[99002]
            self.assertEqual(manual_e["source"], "MANUAL")
            self.assertEqual(manual_e["status"], "OPEN")
            self.assertEqual(manual_e["actual_outcome"], "OPEN")
            self.assertEqual(manual_e["entry_reason"], "")
            self.assertEqual(manual_e["market_bias"], "H1 BULLISH / M5 BULLISH")
            self.assertEqual(body["summary"]["unreviewed_count"], 1)

            # 2. Trader edits manual entry reason & emotion tag -> preserved on subsequent MT5 re-sync!
            upd = client.put(
                f"/api/journal/{manual_e['journal_id']}",
                json={
                    "entry_reason": "Rejection kuat di resistance H1 3730 + bearish engulfing M5",
                    "exit_notes": "Siap pindahkan SL ke BE+ setelah +150 pts",
                    "emotion_tag": "Disiplin",
                    "rating": 5,
                    "setup_name": "Manual SNR Rejection",
                },
            )
            self.assertEqual(upd.status_code, 200)
            self.assertEqual(upd.json()["entry"]["rating"], 5)

            # Re-sync from MT5 must NOT wipe trader's manual entry_reason!
            res2 = client.get("/api/journal?days=30&sync=true")
            self.assertEqual(res2.status_code, 200)
            entries2 = {e["ticket"]: e for e in res2.json()["entries"]}
            self.assertEqual(
                entries2[99002]["entry_reason"],
                "Rejection kuat di resistance H1 3730 + bearish engulfing M5",
            )
            self.assertEqual(entries2[99002]["emotion_tag"], "Disiplin")
            self.assertEqual(res2.json()["summary"]["unreviewed_count"], 0)

            # 3. Create custom manual journal entry & export CSV & delete
            created = client.post(
                "/api/journal",
                json={
                    "symbol": "XAUUSD",
                    "side": "BUY",
                    "source": "MANUAL",
                    "status": "CLOSED",
                    "volume": 0.02,
                    "entry_price": 3710.0,
                    "close_price": 3716.0,
                    "sl_price": 3707.0,
                    "tp_price": 3716.0,
                    "actual_outcome": "TP",
                    "net_pnl": 12.0,
                    "market_bias": "H1 BULLISH",
                    "news_condition": "LOW · NEUTRAL",
                    "market_session": "London",
                    "setup_name": "Manual Sweep",
                    "entry_reason": "Liquidity sweep Asia low",
                },
            )
            self.assertEqual(created.status_code, 200)
            new_id = created.json()["entry"]["journal_id"]
            self.assertEqual(created.json()["entry"]["rr_planned"], 2.0)

            csv_res = client.get("/api/journal/export.csv")
            self.assertEqual(csv_res.status_code, 200)
            self.assertIn("Liquidity sweep Asia low", csv_res.text)
            self.assertIn("SL+", csv_res.text)

            del_res = client.delete(f"/api/journal/{new_id}")
            self.assertEqual(del_res.status_code, 200)

    def test_ui_has_management_segment_and_jurnaling_console(self) -> None:
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for needle in (
            '<div class="sec-title">Management</div>',
            'data-tab="journal"',
            "Jurnaling",
            'id="tab-journal"',
            'id="journal-modal"',
            'id="journal-table-body"',
            'value="SL+"',
            "loadJournals(",
            "saveJournalModal()",
            "exportJournalCsv()",
            "fmtTimeLocal(e.opened_at_utc)",
        ):
            self.assertIn(needle, html)
        self.assertNotIn("fmtTime(", html)


if __name__ == "__main__":
    unittest.main()
