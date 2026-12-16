"""Unit and API tests for the High-Impact News Statistics Control Panel (NFP, FOMC, CPI)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agents.news_agent import classify_news_category, normalize_ff_events_for_storage
from analytics import build_news_statistics, evaluate_news_surprise
from config import Settings
from models import ClosedTradeRecord
from storage import BotStorage
from web_app import create_app


class TestNewsStatisticsCore(unittest.TestCase):
    def test_classify_news_category(self) -> None:
        self.assertEqual(classify_news_category("Non-Farm Employment Change"), "NFP")
        self.assertEqual(classify_news_category("Unemployment Rate"), "NFP")
        self.assertEqual(classify_news_category("Average Hourly Earnings m/m"), "NFP")
        self.assertEqual(classify_news_category("FOMC Statement"), "FOMC")
        self.assertEqual(classify_news_category("Federal Funds Rate"), "FOMC")
        self.assertEqual(classify_news_category("Fed Chair Powell Speaks"), "FOMC")
        self.assertEqual(classify_news_category("Core CPI m/m"), "CPI")
        self.assertEqual(classify_news_category("Core PCE Price Index m/m"), "PCE")
        self.assertEqual(classify_news_category("PPI m/m"), "PPI")
        self.assertEqual(classify_news_category("Advance GDP q/q"), "GDP")
        self.assertEqual(classify_news_category("ISM Manufacturing PMI"), "ISM")
        self.assertEqual(classify_news_category("Core Retail Sales m/m"), "RETAIL")
        self.assertEqual(classify_news_category("Unemployment Claims"), "CLAIMS")
        self.assertEqual(classify_news_category("CB Consumer Confidence"), "OTHER_HIGH")

    def test_evaluate_news_surprise_and_inverse_unemployment(self) -> None:
        # NFP beat -> USD strong -> Bearish XAU
        nfp_beat = evaluate_news_surprise("185K", "190K", "227K", category="NFP", title="Non-Farm Employment Change")
        self.assertEqual(nfp_beat["status"], "BEAT")
        self.assertEqual(nfp_beat["tone"], "bearish")
        self.assertIn("+37K", nfp_beat["label"])

        # CPI miss -> USD weak -> Bullish XAU
        cpi_miss = evaluate_news_surprise("0.3%", "0.3%", "0.2%", category="CPI", title="Core CPI m/m")
        self.assertEqual(cpi_miss["status"], "MISS")
        self.assertEqual(cpi_miss["tone"], "bullish")
        self.assertIn("-0.1%", cpi_miss["label"])

        # Unemployment Rate beat (higher unemployment) -> USD weak -> Bullish XAU (inverse!)
        unemp_high = evaluate_news_surprise("4.1%", "4.1%", "4.3%", category="NFP", title="Unemployment Rate")
        self.assertEqual(unemp_high["status"], "BEAT")
        self.assertEqual(unemp_high["tone"], "bullish")

        # Inline & Pending
        inline = evaluate_news_surprise("5.25%", "5.00%", "5.00%", category="FOMC", title="Federal Funds Rate")
        self.assertEqual(inline["status"], "INLINE")
        self.assertEqual(inline["tone"], "neutral")

        pending = evaluate_news_surprise("190K", "200K", "", category="NFP", title="Non-Farm Employment Change")
        self.assertEqual(pending["status"], "PENDING")
        self.assertEqual(pending["tone"], "muted")

    def test_storage_upsert_preserves_manual_actual_and_notes(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            store = BotStorage(Path(tmp) / "news.db")
            feed_events = normalize_ff_events_for_storage(
                [
                    {
                        "title": "Non-Farm Employment Change",
                        "country": "USD",
                        "date": "2026-11-06T13:30:00-00:00",
                        "impact": "High",
                        "forecast": "195K",
                        "previous": "180K",
                    }
                ]
            )
            self.assertEqual(len(feed_events), 1)
            ev_id = feed_events[0]["event_id"]
            self.assertEqual(store.upsert_news_events(feed_events), 1)

            # User records manual ACTUAL and notes
            manual_update = dict(feed_events[0])
            manual_update.update({"actual": "225K", "notes": "Spike sell 150 pts", "source": "manual"})
            store.upsert_news_events([manual_update])

            # Subsequent feed refresh without actual must NOT wipe manual actual or notes
            store.upsert_news_events(feed_events)
            rows = store.list_news_events()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["actual"], "225K")
            self.assertEqual(rows[0]["notes"], "Spike sell 150 pts")
            self.assertEqual(rows[0]["source"], "manual")

            self.assertTrue(store.delete_news_event(ev_id))
            self.assertEqual(len(store.list_news_events()), 0)

    def test_build_news_statistics_deduplicates_simultaneous_releases(self) -> None:
        events = [
            {
                "event_id": "2026-11-06T13:30_NFP_a",
                "event_time_utc": "2026-11-06T13:30:00+00:00",
                "category": "NFP",
                "title": "Non-Farm Employment Change",
                "country": "USD",
                "impact": "High",
                "previous": "180K",
                "consensus": "195K",
                "actual": "225K",
                "notes": "Hot payrolls",
                "source": "manual",
            },
            {
                "event_id": "2026-11-06T13:30_NFP_b",
                "event_time_utc": "2026-11-06T13:30:00+00:00",
                "category": "NFP",
                "title": "Unemployment Rate",
                "country": "USD",
                "impact": "High",
                "previous": "4.1%",
                "consensus": "4.1%",
                "actual": "4.1%",
                "notes": "",
                "source": "feed",
            },
            {
                "event_id": "2026-10-15T12:30_CPI_c",
                "event_time_utc": "2026-10-15T12:30:00+00:00",
                "category": "CPI",
                "title": "CPI m/m",
                "country": "USD",
                "impact": "High",
                "previous": "0.3%",
                "consensus": "0.3%",
                "actual": "0.2%",
                "notes": "Soft CPI",
                "source": "manual",
            },
        ]
        trades = [
            ClosedTradeRecord(
                ticket=1001,
                order_id=1001,
                time_utc="2026-11-06T13:42:00+00:00",
                symbol="XAUUSD",
                side="SELL",
                volume=0.10,
                price=2720.0,
                profit=45.0,
                swap=0.0,
                commission=-1.0,
                net_pnl=44.0,
                comment="NFP_SELL",
            ),
            ClosedTradeRecord(
                ticket=1002,
                order_id=1002,
                time_utc="2026-10-15T12:40:00+00:00",
                symbol="XAUUSD",
                side="BUY",
                volume=0.10,
                price=2680.0,
                profit=-15.0,
                swap=0.0,
                commission=0.0,
                net_pnl=-15.0,
                comment="CPI_BUY",
            ),
        ]

        # 3-month range ending 2026-11 includes both Oct CPI and Nov NFP, deduped ticket 1001
        res3 = build_news_statistics(
            events=events,
            trades=trades,
            tz_offset_hours=7,
            month_str="2026-11",
            range_months=3,
            category_filter="ALL",
            window_minutes=60,
            now_utc=datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(res3["summary"]["total_trades"], 2)  # NOT 3!
        self.assertAlmostEqual(res3["summary"]["net_pnl"], 29.0, places=2)
        nfp_cat = next(c for c in res3["by_category"] if c["category"] == "NFP")
        self.assertEqual(nfp_cat["trades"], 1)
        self.assertAlmostEqual(nfp_cat["net_pnl"], 44.0, places=2)
        self.assertIn("2026-11-06", res3["calendar"]["days"])
        self.assertEqual(res3["calendar"]["days"]["2026-11-06"]["trades"], 1)

        # Shift to 1-month range for 2026-10 -> only CPI remains
        res_oct = build_news_statistics(
            events=events,
            trades=trades,
            tz_offset_hours=7,
            month_str="2026-10",
            range_months=1,
            category_filter="ALL",
            window_minutes=60,
            now_utc=datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc),
        )
        self.assertEqual(res_oct["summary"]["total_events"], 1)
        self.assertEqual(res_oct["summary"]["total_trades"], 1)
        self.assertAlmostEqual(res_oct["summary"]["net_pnl"], -15.0, places=2)


class TestNewsStatisticsAPI(unittest.TestCase):
    def test_news_statistics_endpoints_and_ui_panel(self) -> None:
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "news_api.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
                gemini_api_key="",
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active\n", encoding="utf-8")

            class _FakeBridge:
                def __init__(self, _cfg: Any) -> None:
                    pass

                def connect(self) -> None:
                    pass

                def shutdown(self) -> None:
                    pass

                def get_account_info(self) -> dict[str, Any]:
                    return {
                        "login": 777001,
                        "server": "DemoServer",
                        "balance": 1500.0,
                        "equity": 1500.0,
                        "currency": "USD",
                        "is_cent": False,
                        "account_type": "DEMO",
                    }

                def get_closed_trades(self, days: int = 30, magic_only: bool = False, all_symbols: bool = True) -> list[ClosedTradeRecord]:
                    return [
                        ClosedTradeRecord(
                            ticket=9001,
                            order_id=9001,
                            time_utc="2026-12-04T13:45:00+00:00",
                            symbol="XAUUSD",
                            side="BUY",
                            volume=0.05,
                            price=2750.0,
                            profit=32.5,
                            swap=0.0,
                            commission=-0.5,
                            net_pnl=32.0,
                            comment="NFP_RUN",
                        )
                    ]

            client = TestClient(create_app(settings, bridge_factory=_FakeBridge))

            # 1. Create a manual NFP event via POST (date/time in WIB UTC+7 -> 20:30 WIB == 13:30 UTC)
            post_res = client.post(
                "/api/news-statistics/events",
                json={
                    "title": "Non-Farm Employment Change",
                    "category": "AUTO",
                    "date_local": "2026-12-04",
                    "time_local": "20:30",
                    "previous": "210K",
                    "consensus": "200K",
                    "actual": "165K",
                    "notes": "NFP lemah, Gold terbang",
                },
            )
            self.assertEqual(post_res.status_code, 200)
            created_ev = post_res.json()["event"]
            self.assertEqual(created_ev["category"], "NFP")
            self.assertEqual(created_ev["event_time_utc"], "2026-12-04T13:30:00+00:00")

            # 2. Fetch GET /api/news-statistics for 2026-12
            get_res = client.get("/api/news-statistics?month=2026-12&months=1&category=NFP&window_min=60")
            self.assertEqual(get_res.status_code, 200)
            body = get_res.json()
            self.assertEqual(body["summary"]["total_events"], 1)
            self.assertEqual(body["summary"]["total_trades"], 1)
            self.assertAlmostEqual(body["summary"]["net_pnl"], 32.0, places=2)
            self.assertEqual(body["events"][0]["previous"], "210K")
            self.assertEqual(body["events"][0]["consensus"], "200K")
            self.assertEqual(body["events"][0]["actual"], "165K")
            self.assertEqual(body["events"][0]["surprise"]["status"], "MISS")
            self.assertEqual(body["events"][0]["surprise"]["tone"], "bullish")

            # 3. Delete event
            del_res = client.delete(f"/api/news-statistics/events/{created_ev['event_id']}")
            self.assertEqual(del_res.status_code, 200)

            # 4. Verify UI panel markup exists in /
            html = client.get("/").text
            self.assertIn("sub-stats-news", html)
            self.assertIn("Statistik News (NFP, FOMC, CPI)", html)
            self.assertIn("ns-calendar-grid", html)
            self.assertIn("news-event-modal", html)
            self.assertIn("shiftNewsMonth(", html)
            self.assertIn("syncNewsCalendarNow()", html)

    def test_news_assessment_coerces_dict_upcoming_events(self) -> None:
        from models import NewsAssessment

        na = NewsAssessment.model_validate(
            {
                "timestamp_utc": "2026-12-16T00:00:00+00:00",
                "risk_level": "HIGH",
                "macro_bias": "NEUTRAL",
                "block_new_trades": False,
                "upcoming_events": [
                    {"time_utc": "2026-12-16 13:30 UTC", "impact": "High", "title": "Core Retail Sales m/m"},
                    {"time_utc": "2026-12-16 13:30 UTC", "impact": "High", "title": "Retail Sales m/m"},
                ],
                "sources_summary": "Retail Sales upcoming",
            }
        )
        self.assertEqual(
            na.upcoming_events,
            [
                "2026-12-16 13:30 UTC [High] Core Retail Sales m/m",
                "2026-12-16 13:30 UTC [High] Retail Sales m/m",
            ],
        )

    def test_trade_signal_coerces_null_setup_and_llm_quirks(self) -> None:
        from models import TradeSignal

        sig = TradeSignal.model_validate(
            {
                "action": "wait",
                "confidence": 72,
                "setup_name": None,
                "entry_price": "null",
                "stop_loss": "",
                "take_profit": 0,
                "h1_bias": "RANGING",
                "m5_structure": None,
                "m1_trigger": None,
                "reasoning": None,
            }
        )
        self.assertEqual(sig.action, "WAIT")
        self.assertAlmostEqual(sig.confidence, 0.72, places=2)
        self.assertEqual(sig.setup_name, "NO_SETUP")
        self.assertIsNone(sig.entry_price)
        self.assertIsNone(sig.stop_loss)
        self.assertIsNone(sig.take_profit)
        self.assertEqual(sig.h1_bias, "NEUTRAL")
        self.assertEqual(sig.m5_structure, "")
        self.assertEqual(sig.m1_trigger, "")
        self.assertEqual(sig.reasoning, "")


if __name__ == "__main__":
    unittest.main()
