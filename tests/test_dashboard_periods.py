"""Tests for Daily/Weekly/Monthly dashboard periods and midnight PnL/WR/PF reset."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from config import Settings
from models import CandleSummary, ClosedTradeRecord, MarketSnapshot, PnLSnapshot
from mt5_bridge import SymbolSpec
from storage import BotStorage
from web_app import create_app


def _settings(root: Path) -> Settings:
    s = Settings(
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "dash_periods.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=Path(__file__).resolve().parent.parent / "web",
        account_tz_offset_hours=7,
        gemini_api_key="",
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


class TestDashboardPeriodsAndMidnightReset(unittest.TestCase):
    def test_overview_resets_daily_while_preserving_weekly_and_monthly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            now_utc = datetime.now(timezone.utc)
            tz = timezone(timedelta(hours=7))
            now_local = now_utc.astimezone(tz)
            yesterday_utc = (now_local - timedelta(days=1)).replace(
                hour=15, minute=0, second=0, microsecond=0
            ).astimezone(timezone.utc)
            yesterday_iso = yesterday_utc.isoformat()

            class _FakeBridge:
                def __init__(self, _cfg: Any) -> None:
                    pass

                def connect(self) -> None:
                    pass

                def shutdown(self) -> None:
                    pass

                def get_account_info(self) -> dict[str, Any]:
                    return {
                        "login": 990011,
                        "balance": 2500.0,
                        "equity": 2500.0,
                        "margin_free": 2500.0,
                        "currency": "USC",
                        "server": "HFMarkets-Cent",
                        "is_demo": False,
                        "algo_trading_enabled": True,
                    }

                def get_open_positions(self, **_kw) -> list[dict[str, Any]]:
                    return []

                def get_closed_trades(self, **_kw) -> list[ClosedTradeRecord]:
                    return [
                        ClosedTradeRecord(
                            ticket=101,
                            order_id=101,
                            symbol="XAUUSDc",
                            side="BUY",
                            volume=0.05,
                            price=3700.0,
                            profit=150.0,
                            swap=0.0,
                            commission=0.0,
                            net_pnl=150.0,
                            time_utc=yesterday_iso,
                            comment="Scalp_smc",
                        ),
                        ClosedTradeRecord(
                            ticket=102,
                            order_id=102,
                            symbol="XAUUSDc",
                            side="SELL",
                            volume=0.05,
                            price=3705.0,
                            profit=-50.0,
                            swap=0.0,
                            commission=0.0,
                            net_pnl=-50.0,
                            time_utc=yesterday_iso,
                            comment="Scalp_snr",
                        ),
                    ]

                def get_market_snapshot(self, bars: int = 30) -> MarketSnapshot:
                    def _c(tf: str) -> CandleSummary:
                        return CandleSummary(
                            timeframe=tf,
                            last_close=3700.0,
                            last_open=3699.0,
                            last_high=3702.0,
                            last_low=3698.0,
                            ema_fast=3700.0,
                            ema_slow=3698.0,
                            ema_trend=3690.0,
                            rsi_14=55.0,
                            atr_14=1.5,
                            swing_high=3705.0,
                            swing_low=3695.0,
                            trend_label="BULLISH",
                            recent_candles=[],
                        )

                    return MarketSnapshot(
                        symbol="XAUUSDc",
                        timestamp_utc=now_utc.isoformat(),
                        bid=3700.0,
                        ask=3700.3,
                        spread_points=30,
                        point=0.01,
                        digits=2,
                        h4=_c("H4"),
                        h1=_c("H1"),
                        m15=_c("M15"),
                        m5=_c("M5"),
                        m1=_c("M1"),
                    )

                def get_symbol_spec(self) -> SymbolSpec:
                    return SymbolSpec("XAUUSDc", 2, 0.01, 0.01, 1.0, 0.01, 50.0, 0.01, 1, 10)

            client = TestClient(create_app(settings, bridge_factory=_FakeBridge))
            ov = client.get("/api/overview").json()
            pnl = ov["pnl"]

            self.assertIsNotNone(pnl)
            # Daily must be cleanly reset to 0 on the new day
            self.assertEqual(pnl["daily_realized_pnl"], 0.0)
            self.assertEqual(pnl["daily_total_pnl"], 0.0)
            self.assertIn("periods", pnl)
            daily = pnl["periods"]["daily"]
            self.assertEqual(daily["total_trades"], 0)
            self.assertEqual(daily["win_rate_pct"], 0.0)
            self.assertEqual(daily["profit_factor"], 0.0)
            self.assertEqual(daily["net_pnl"], 0.0)
            self.assertEqual(daily["total_pnl"], 0.0)

            # Monthly keeps yesterday's trades when within same calendar month
            yesterday_local = yesterday_utc.astimezone(tz).date()
            if yesterday_local.year == now_local.date().year and yesterday_local.month == now_local.date().month:
                monthly = pnl["periods"]["monthly"]
                self.assertEqual(monthly["total_trades"], 2)
                self.assertEqual(monthly["win_rate_pct"], 50.0)
                self.assertEqual(monthly["profit_factor"], 3.0)
                self.assertAlmostEqual(monthly["net_pnl"], 100.0, places=2)

            html = client.get("/").text
            self.assertIn("setDashboardPeriod('daily', this)", html)
            self.assertIn("setDashboardPeriod('weekly', this)", html)
            self.assertIn("setDashboardPeriod('monthly', this)", html)
            self.assertIn('let selectedDashboardPeriod = "daily"', html)

    def test_stale_yesterday_snapshot_fallback_resets_when_mt5_offline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            now_utc = datetime.now(timezone.utc)
            yesterday_iso = (now_utc - timedelta(days=1)).isoformat()

            storage.save_pnl_snapshot(
                PnLSnapshot(
                    timestamp_utc=yesterday_iso,
                    account_login=12345,
                    currency="USC",
                    balance=2500.0,
                    equity=2750.0,
                    margin_free=2400.0,
                    floating_pnl=432.45,
                    daily_realized_pnl=-179.75,
                    daily_total_pnl=252.70,
                    daily_drawdown_pct=0.0,
                    open_positions_count=2,
                    total_closed_trades=233,
                    win_rate_pct=50.6,
                    profit_factor=4.21,
                    avg_win_usd=5.0,
                    avg_loss_usd=-2.0,
                    recent_trades=[],
                )
            )

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))
            ov = client.get("/api/overview").json()
            pnl = ov["pnl"]

            self.assertTrue(pnl.get("stale_day_reset"))
            self.assertEqual(pnl["daily_realized_pnl"], 0.0)
            self.assertEqual(pnl["daily_total_pnl"], 0.0)
            self.assertEqual(pnl["floating_pnl"], 0.0)
            self.assertEqual(pnl["periods"]["daily"]["total_trades"], 0)
            self.assertEqual(pnl["periods"]["daily"]["win_rate_pct"], 0.0)
            self.assertEqual(pnl["periods"]["daily"]["profit_factor"], 0.0)

    def test_skill_performance_splits_daily_weekly_monthly_and_total(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            now_utc = datetime(2026, 12, 8, 5, 0, tzinfo=timezone.utc)  # Tue 12:00 WIB
            today_iso = datetime(2026, 12, 8, 3, 0, tzinfo=timezone.utc).isoformat()  # Tue 10:00 WIB (today)
            mon_iso = datetime(2026, 12, 7, 10, 0, tzinfo=timezone.utc).isoformat()  # Mon 17:00 WIB (this week)
            prev_month_iso = datetime(2026, 11, 20, 10, 0, tzinfo=timezone.utc).isoformat()  # Last month

            for ticket, ts, pnl in [
                (1, today_iso, 20.0),
                (2, mon_iso, -10.0),
                (3, prev_month_iso, 40.0),
            ]:
                storage.record_scalp_open(
                    ticket=ticket,
                    zone_id=f"z_{ticket}",
                    strategy_category="smc",
                    side="BUY",
                    volume=0.01,
                    entry_price=3700.0,
                    initial_sl=3690.0,
                    tp=3715.0,
                    opened_at_utc=ts,
                )
                storage.record_scalp_close(
                    ticket=ticket,
                    close_price=3705.0,
                    net_pnl=pnl,
                    hold_seconds=120.0,
                    exit_reason="TP_HIT" if pnl > 0 else "SL_HIT",
                )
                conn = storage._connect()
                try:
                    with conn:
                        conn.execute(
                            "UPDATE scalp_trades SET closed_at_utc = ? WHERE ticket = ?",
                            (ts, ticket),
                        )
                finally:
                    conn.close()

            perf = storage.get_skill_performance(tz_offset_hours=7, now_utc=now_utc)["smc"]
            self.assertEqual(perf["daily_trades"], 1)
            self.assertEqual(perf["daily_win_rate_pct"], 100.0)
            self.assertEqual(perf["weekly_trades"], 2)
            self.assertEqual(perf["weekly_win_rate_pct"], 50.0)
            self.assertEqual(perf["monthly_trades"], 2)
            self.assertEqual(perf["monthly_win_rate_pct"], 50.0)
            self.assertEqual(perf["total_trades"], 3)
            self.assertAlmostEqual(perf["total_win_rate_pct"], 66.7, places=1)

    def test_intraday_topup_deposit_updates_drawdown_baseline(self) -> None:
        from agents.pnl_agent import PnLAuditorAgent

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            now_utc = datetime.now(timezone.utc)
            today_iso = now_utc.isoformat()

            state = {"balance": 500.0, "equity": 500.0, "closed": []}

            class _TopupBridge:
                def __init__(self, cfg: Settings) -> None:
                    self.settings = cfg

                def connect(self) -> None:
                    pass

                def shutdown(self) -> None:
                    pass

                def get_account_info(self) -> dict[str, Any]:
                    return {
                        "login": 186228889,
                        "balance": state["balance"],
                        "equity": state["equity"],
                        "margin_free": state["equity"],
                        "currency": "USC",
                        "server": "HFMarketsGlobal-Live12",
                        "is_demo": False,
                        "algo_trading_enabled": True,
                    }

                def get_open_positions(self, **_kw) -> list[dict[str, Any]]:
                    return []

                def get_closed_trades(self, **_kw) -> list[ClosedTradeRecord]:
                    return list(state["closed"])

                def get_market_snapshot(self, bars: int = 30) -> MarketSnapshot:
                    def _c(tf: str) -> CandleSummary:
                        return CandleSummary(
                            timeframe=tf,
                            last_close=3700.0,
                            last_open=3699.0,
                            last_high=3702.0,
                            last_low=3698.0,
                            ema_fast=3700.0,
                            ema_slow=3698.0,
                            ema_trend=3690.0,
                            rsi_14=55.0,
                            atr_14=1.5,
                            swing_high=3705.0,
                            swing_low=3695.0,
                            trend_label="BULLISH",
                            recent_candles=[],
                        )

                    return MarketSnapshot(
                        symbol="XAUUSDc",
                        timestamp_utc=today_iso,
                        bid=3700.0,
                        ask=3700.3,
                        spread_points=30,
                        point=0.01,
                        digits=2,
                        h4=_c("H4"),
                        h1=_c("H1"),
                        m15=_c("M15"),
                        m5=_c("M5"),
                        m1=_c("M1"),
                    )

                def get_symbol_spec(self) -> SymbolSpec:
                    return SymbolSpec("XAUUSDc", 2, 0.01, 0.01, 1.0, 0.01, 50.0, 0.01, 1, 10)

            bridge = _TopupBridge(settings)
            auditor = PnLAuditorAgent(bridge, storage)  # type: ignore[arg-type]

            # Step 1: Initial 500 cent deposit -> baseline recorded as 500
            snap1 = auditor.run()
            self.assertEqual(snap1.daily_drawdown_pct, 0.0)

            # Step 2: Trader tops up +4000 cent (total capital = 4500), then loses -250 cent
            state["balance"] = 4250.0
            state["equity"] = 4250.0
            state["closed"] = [
                ClosedTradeRecord(
                    ticket=701,
                    order_id=701,
                    symbol="XAUUSDc",
                    side="BUY",
                    volume=0.05,
                    price=3700.0,
                    profit=-250.0,
                    swap=0.0,
                    commission=0.0,
                    net_pnl=-250.0,
                    time_utc=today_iso,
                    comment="Scalp_smc",
                )
            ]

            # DD must be 250 / 4500 = 5.56% (NOT 250 / 500 = 50.0%)!
            snap2 = auditor.run()
            self.assertAlmostEqual(snap2.daily_drawdown_pct, 5.56, places=2)

            # Live web /api/overview must also compute 5.56% even if storage had an older inflated snapshot
            storage.save_pnl_snapshot(snap2.model_copy(update={"daily_drawdown_pct": 50.0}))
            client = TestClient(create_app(settings, bridge_factory=_TopupBridge))
            ov = client.get("/api/overview").json()
            self.assertAlmostEqual(ov["pnl"]["daily_drawdown_pct"], 5.56, places=2)
            # Stored latest snapshot also gets healed so Kill-Switch doesn't stay stuck at 50%
            healed = storage.get_latest_pnl()
            self.assertIsNotNone(healed)
            assert healed is not None
            self.assertAlmostEqual(healed.daily_drawdown_pct, 5.56, places=2)


if __name__ == "__main__":
    unittest.main()
