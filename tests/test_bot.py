"""Unit tests for indicators, MoneyManagementAgent, BotStorage, and MetaBrain promotion."""

from __future__ import annotations

import asyncio
import json
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from aggressive_fsm.analytical import AnalyticalLayer
from aggressive_fsm.bot import AggressiveScalpingFSM
from aggressive_fsm.config import FSMConfig
from aggressive_fsm.execution import PaperExecutionAdapter
from aggressive_fsm.models import BotState, TickEvent
from aggressive_fsm.ws_client import parse_tick_message

from agents.meta_brain_agent import MetaBrainAgent
from agents.news_agent import filter_usd_events, parse_rss_headlines
from agents.risk_agent import MoneyManagementAgent
from analytics import build_period_recaps_and_calendar, compute_trade_stats
from config import Settings
from gemini_client import GeminiStructuredClient
from indicators import compute_atr, compute_ema, compute_ema_series, compute_rsi, summarize_candles
from models import (
    CandleSummary,
    ClosedTradeRecord,
    ExecutionResult,
    MarketSnapshot,
    NewsAssessment,
    PnLSnapshot,
    SkillProposal,
    TradeSignal,
)
import mt5_bridge
from mt5_bridge import MT5Bridge, SymbolSpec, _RemoteRatesList, _RPyCMT5Client
from scalping_engine import SMCScalpingEngine
from skill_manager import SkillManager
from smc import detect_structure_bias, find_active_poi_zones, is_in_opposing_m5_zone
from storage import BotStorage
from strategies import (
    evaluate_momentum_ema_category,
    evaluate_price_action_category,
    evaluate_snr_category,
)
from web_app import create_app


def _make_rates(n: int = 60, start_price: float = 2650.0, step: float = 0.4) -> list[dict]:
    base_ts = 1764800000
    rates = []
    for i in range(n):
        o = start_price + i * step
        c = o + step * 0.8
        h = max(o, c) + 0.6
        l = min(o, c) - 0.5
        rates.append({"time": base_ts + i * 60, "open": o, "high": h, "low": l, "close": c})
    return rates


def _make_snapshot(bid: float = 2660.0, ask: float = 2660.25, spread_points: int = 25) -> MarketSnapshot:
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
    )


class TestIndicators(unittest.TestCase):
    def test_ema_rsi_atr_and_summary(self) -> None:
        rates = _make_rates(60)
        closes = [r["close"] for r in rates]
        highs = [r["high"] for r in rates]
        lows = [r["low"] for r in rates]

        ema = compute_ema(closes, 20)
        rsi = compute_rsi(closes, 14)
        atr = compute_atr(highs, lows, closes, 14)

        self.assertGreater(ema, 2650.0)
        self.assertGreater(rsi, 50.0)
        self.assertLessEqual(rsi, 100.0)
        self.assertGreater(atr, 0.0)

        summary = summarize_candles("H1", rates, digits=2)
        self.assertEqual(summary.trend_label, "BULLISH")
        self.assertEqual(len(summary.recent_candles), 8)


class TestMoneyManagementAgent(unittest.TestCase):
    def setUp(self) -> None:
        self.settings = Settings(
            risk_per_trade_pct=1.0,
            max_daily_loss_pct=2.5,
            max_open_positions=2,
            max_spread_points=45,
            min_rr_ratio=1.5,
            min_sl_price_distance=1.5,
            max_sl_price_distance=25.0,
            trade_cooldown_minutes=5,
            trade_cooldown_seconds=20,
            session_start_utc=7,
            session_end_utc=21,
        )
        self.risk = MoneyManagementAgent(self.settings)
        self.spec = SymbolSpec(
            name="XAUUSD",
            digits=2,
            point=0.01,
            trade_tick_size=0.01,
            trade_tick_value=1.0,  # $1 per 0.01 move for 1.00 lot => $100 per $1 move
            volume_min=0.01,
            volume_max=50.0,
            volume_step=0.01,
            filling_mode=1,
        )
        self.in_session = datetime(2026, 12, 4, 13, 0, tzinfo=timezone.utc)

    def test_approves_valid_buy_and_sizes_lot_deterministically(self) -> None:
        snap = _make_snapshot(bid=2660.0, ask=2660.25, spread_points=25)
        signal = TradeSignal(
            action="BUY",
            confidence=0.82,
            setup_name="H1_Bull_M5_Pullback",
            entry_price=2660.25,
            stop_loss=2655.25,  # $5.00 SL => $500 loss per 1.00 lot
            take_profit=2670.25,  # $10.00 TP => 2.0 RR
            h1_bias="BULLISH",
            m5_structure="Pullback to EMA20",
            m1_trigger="Bullish engulfing",
            reasoning="Aligned",
        )
        # Equity = $10,000, Risk 1% = $100 -> lot should be 100 / 500 = 0.20
        decision = self.risk.evaluate(
            signal=signal,
            snapshot=snap,
            spec=self.spec,
            account_equity=10000.0,
            open_positions=[],
            news=None,
            pnl=None,
            last_trade_time_utc=None,
            now_utc=self.in_session,
        )
        self.assertTrue(decision.approved)
        self.assertEqual(decision.lot_size, 0.20)
        self.assertEqual(decision.risk_amount_usd, 100.0)
        self.assertEqual(decision.rr_ratio, 2.0)

    def test_rejects_news_blackout_and_kill_switch(self) -> None:
        snap = _make_snapshot()
        signal = TradeSignal(
            action="BUY",
            confidence=0.9,
            setup_name="Test",
            entry_price=2660.25,
            stop_loss=2655.25,
            take_profit=2670.25,
            h1_bias="BULLISH",
            m5_structure="OK",
            m1_trigger="OK",
            reasoning="OK",
        )
        news = NewsAssessment(
            timestamp_utc=self.in_session.isoformat(),
            risk_level="BLACKOUT",
            macro_bias="NEUTRAL",
            block_new_trades=True,
            upcoming_events=["US NFP in 10 mins"],
            sources_summary="High impact NFP blackout",
        )
        blocked_news = self.risk.evaluate(
            signal=signal,
            snapshot=snap,
            spec=self.spec,
            account_equity=10000.0,
            open_positions=[],
            news=news,
            pnl=None,
            last_trade_time_utc=None,
            now_utc=self.in_session,
        )
        self.assertFalse(blocked_news.approved)
        self.assertIn("News Agent", blocked_news.reason)

        pnl = PnLSnapshot(
            timestamp_utc=self.in_session.isoformat(),
            balance=10000.0,
            equity=9700.0,
            margin_free=9700.0,
            floating_pnl=0.0,
            daily_realized_pnl=-300.0,
            daily_total_pnl=-300.0,
            daily_drawdown_pct=3.0,
            open_positions_count=0,
            total_closed_trades=3,
            win_rate_pct=33.3,
            profit_factor=0.5,
            avg_win_usd=50.0,
            avg_loss_usd=-175.0,
        )
        killed = self.risk.evaluate(
            signal=signal,
            snapshot=snap,
            spec=self.spec,
            account_equity=9700.0,
            open_positions=[],
            news=None,
            pnl=pnl,
            last_trade_time_utc=None,
            now_utc=self.in_session,
        )
        self.assertFalse(killed.approved)
        self.assertTrue(killed.kill_switch_triggered)

    def test_rejects_poor_rr_and_cooldown(self) -> None:
        snap = _make_snapshot()
        signal = TradeSignal(
            action="BUY",
            confidence=0.85,
            setup_name="BadRR",
            entry_price=2660.25,
            stop_loss=2655.25,
            take_profit=2663.25,  # 3 / 5 = 0.6 RR (< 1.5)
            h1_bias="BULLISH",
            m5_structure="OK",
            m1_trigger="OK",
            reasoning="OK",
        )
        bad_rr = self.risk.evaluate(
            signal=signal,
            snapshot=snap,
            spec=self.spec,
            account_equity=10000.0,
            open_positions=[],
            news=None,
            pnl=None,
            last_trade_time_utc=None,
            now_utc=self.in_session,
        )
        self.assertFalse(bad_rr.approved)
        self.assertIn("Risk:Reward", bad_rr.reason)

        cooldown_hit = self.risk.evaluate(
            signal=signal.model_copy(update={"take_profit": 2670.25}),
            snapshot=snap,
            spec=self.spec,
            account_equity=10000.0,
            open_positions=[],
            news=None,
            pnl=None,
            last_trade_time_utc=self.in_session - timedelta(seconds=10),
            now_utc=self.in_session,
        )
        self.assertFalse(cooldown_hit.approved)
        self.assertIn("Cooldown", cooldown_hit.reason)

    def test_market_hours_session_starting_0400_wib(self) -> None:
        # Default 21:00-21:00 UTC = 04:00 WIB Monday open through Friday market close
        # Monday 04:00 WIB == Sunday 21:00 UTC
        self.assertTrue(MoneyManagementAgent.is_within_session(datetime(2026, 12, 6, 21, 0, tzinfo=timezone.utc), 21, 21))
        # Monday 04:55 WIB == Sunday 21:55 UTC (like 04:55 WIB right now)
        self.assertTrue(MoneyManagementAgent.is_within_session(datetime(2026, 12, 6, 21, 55, tzinfo=timezone.utc), 21, 21))
        # Sunday 20:00 UTC == Monday 03:00 WIB (before 04:00 WIB open -> closed)
        self.assertFalse(MoneyManagementAgent.is_within_session(datetime(2026, 12, 6, 20, 0, tzinfo=timezone.utc), 21, 21))
        # Mid-week Asia morning 02:00 UTC == 09:00 WIB -> open
        self.assertTrue(MoneyManagementAgent.is_within_session(datetime(2026, 12, 8, 2, 0, tzinfo=timezone.utc), 21, 21))
        # Saturday 10:00 UTC -> weekend closed
        self.assertFalse(MoneyManagementAgent.is_within_session(datetime(2026, 12, 5, 10, 0, tzinfo=timezone.utc), 21, 21))
        # Friday 22:00 UTC == Saturday 05:00 WIB -> weekend closed
        self.assertFalse(MoneyManagementAgent.is_within_session(datetime(2026, 12, 4, 22, 0, tzinfo=timezone.utc), 21, 21))


class TestStorageAndSkillPromotion(unittest.TestCase):
    def test_proposal_save_and_promote_creates_backup(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "test.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Old Skill v1\n", encoding="utf-8")

            storage = BotStorage(settings.db_path)
            proposal = SkillProposal(
                diagnosis="Too many entries in low volume",
                hypothesis="Add ATR minimum filter",
                proposed_skill_markdown="# Improved Skill v2\n",
                suggested_parameter_notes=["Consider MAX_SPREAD_POINTS=35"],
                expected_impact="Higher win rate",
            )
            prop_path = settings.proposals_dir / "skill_test_1.md"
            prop_path.write_text("placeholder", encoding="utf-8")
            storage.save_skill_proposal("skill_test_1", prop_path, proposal)

            # Promote without invoking Gemini client
            brain = MetaBrainAgent(settings, gemini=None, storage=storage)  # type: ignore[arg-type]
            active_path = brain.promote_proposal("skill_test_1")

            self.assertEqual(active_path.read_text(encoding="utf-8"), "# Improved Skill v2\n")
            backups = list(settings.backups_dir.glob("*.md"))
            self.assertEqual(len(backups), 1)
            self.assertEqual(backups[0].read_text(encoding="utf-8"), "# Old Skill v1\n")
            row = storage.get_proposal("skill_test_1")
            self.assertIsNotNone(row)
            self.assertEqual(row["status"], "APPROVED")


class TestWebDashboard(unittest.TestCase):
    def _make_settings(self, root: Path, token: str = "") -> Settings:
        web_dir = Path(__file__).resolve().parent.parent / "web"
        settings = Settings(
            base_dir=root,
            data_dir=root / "data",
            db_path=root / "data" / "dash.db",
            skills_dir=root / "skills",
            active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
            proposals_dir=root / "skills" / "proposals",
            backups_dir=root / "skills" / "backups",
            web_dir=web_dir,
            web_dashboard_token=token,
        )
        settings.ensure_dirs()
        settings.active_skill_path.write_text("# Active Skill\n", encoding="utf-8")
        return settings

    def test_overview_pause_and_proposal_actions(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self._make_settings(root)
            storage = BotStorage(settings.db_path)

            storage.save_pnl_snapshot(
                PnLSnapshot(
                    timestamp_utc="2026-12-04T10:00:00+00:00",
                    balance=10000.0,
                    equity=10120.0,
                    margin_free=9900.0,
                    floating_pnl=120.0,
                    daily_realized_pnl=0.0,
                    daily_total_pnl=120.0,
                    daily_drawdown_pct=0.0,
                    open_positions_count=1,
                    total_closed_trades=2,
                    win_rate_pct=100.0,
                    profit_factor=99.99,
                    avg_win_usd=50.0,
                    avg_loss_usd=0.0,
                )
            )
            storage.save_skill_proposal(
                "skill_web_1",
                settings.proposals_dir / "skill_web_1.md",
                SkillProposal(
                    diagnosis="Test diag",
                    hypothesis="Test hyp",
                    proposed_skill_markdown="# Upgraded via Web\n",
                    expected_impact="Better precision",
                ),
            )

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
            self.assertIn("XAUUSD QUANT DESK", home.text)
            self.assertIn("btn-mode-aggressive", home.text)
            self.assertIn("btn-mode-conservative", home.text)

            ov = client.get("/api/overview")
            self.assertEqual(ov.status_code, 200)
            body = ov.json()
            self.assertEqual(body["pnl"]["equity"], 10120.0)
            self.assertFalse(body["config"]["paused"])
            self.assertEqual(len(body["proposals"]), 1)

            pause_res = client.post("/api/control/pause", json={"paused": True})
            self.assertEqual(pause_res.status_code, 200)
            self.assertTrue(pause_res.json()["paused"])
            self.assertTrue(storage.is_bot_paused())

            promo = client.post("/api/proposals/skill_web_1/promote")
            self.assertEqual(promo.status_code, 200)
            self.assertEqual(
                settings.active_skill_path.read_text(encoding="utf-8"),
                "# Upgraded via Web\n",
            )

    def test_token_auth_when_configured(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = self._make_settings(Path(tmp), token="secret-vps-token")
            class _OfflineBridge:
                def __init__(self, _cfg) -> None:
                    pass

                def connect(self) -> None:
                    raise RuntimeError("MT5 offline in unit test")

                def shutdown(self) -> None:
                    pass

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))

            unauth = client.get("/api/overview")
            self.assertEqual(unauth.status_code, 401)

            auth = client.get("/api/overview", headers={"X-Dashboard-Token": "secret-vps-token"})
            self.assertEqual(auth.status_code, 200)

    def test_username_password_login_and_session_auth(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            web_dir = Path(__file__).resolve().parent.parent / "web"
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "dash.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=web_dir,
                web_username="trader",
                web_password="SuperSecretPassword123!",
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active Skill\n", encoding="utf-8")

            class _OfflineBridge:
                def __init__(self, _cfg) -> None:
                    pass

                def connect(self) -> None:
                    raise RuntimeError("MT5 offline in unit test")

                def shutdown(self) -> None:
                    pass

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))

            # Unauthenticated GET / serves login form (not dashboard HTML)
            login_page = client.get("/")
            self.assertEqual(login_page.status_code, 200)
            self.assertIn('id="login-form"', login_page.text)
            self.assertNotIn("sidebar-guardrails", login_page.text)

            # Unauthenticated API and auth status
            self.assertEqual(client.get("/api/overview").status_code, 401)
            st_before = client.get("/api/auth/status").json()
            self.assertTrue(st_before["password_login_enabled"])
            self.assertFalse(st_before["authenticated"])

            # Wrong credentials -> 401
            bad_login = client.post(
                "/api/auth/login",
                json={"username": "trader", "password": "wrong"},
            )
            self.assertEqual(bad_login.status_code, 401)

            # Valid credentials -> sets HttpOnly session cookie
            ok_login = client.post(
                "/api/auth/login",
                json={"username": "trader", "password": "SuperSecretPassword123!"},
            )
            self.assertEqual(ok_login.status_code, 200)
            self.assertTrue(ok_login.json()["ok"])
            self.assertIn("mt5_session", client.cookies)

            # Authenticated GET / and /api/overview succeed
            dash_page = client.get("/")
            self.assertEqual(dash_page.status_code, 200)
            self.assertIn("sidebar-guardrails", dash_page.text)
            self.assertEqual(client.get("/api/overview").status_code, 200)
            st_after = client.get("/api/auth/status").json()
            self.assertTrue(st_after["authenticated"])
            self.assertEqual(st_after["username"], "trader")

            # Logout clears cookie and locks access again
            logout_res = client.post("/api/auth/logout")
            self.assertEqual(logout_res.status_code, 200)
            self.assertEqual(client.get("/api/overview").status_code, 401)
            self.assertIn('id="login-form"', client.get("/").text)

            # Rate limiting after 5 failed attempts
            for _ in range(5):
                r = client.post(
                    "/api/auth/login",
                    json={"username": "trader", "password": "wrong-again"},
                )
                self.assertEqual(r.status_code, 401)
            blocked = client.post(
                "/api/auth/login",
                json={"username": "trader", "password": "SuperSecretPassword123!"},
            )
            self.assertEqual(blocked.status_code, 429)

    def test_saved_mt5_accounts_and_hot_switch(self) -> None:
        from orchestrator import TradingOrchestrator

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            web_dir = Path(__file__).resolve().parent.parent / "web"
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "dash.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=web_dir,
                mt5_login=235403088,
                mt5_password="init-password",
                mt5_server="HFMarketsGlobal-Demo4",
                mt5_symbol="XAUUSD",
                demo_only=True,
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active Skill\n", encoding="utf-8")

            seen_logins: list[int | None] = []

            class _MultiAccBridge:
                def __init__(self, cfg: Settings) -> None:
                    self.cfg = cfg

                def connect(self) -> None:
                    seen_logins.append(self.cfg.mt5_login)
                    if self.cfg.mt5_login == 99999999:
                        raise PermissionError("DEMO_ONLY blocked non-demo test account")

                def shutdown(self) -> None:
                    pass

                def get_account_info(self) -> dict:
                    return {
                        "login": self.cfg.mt5_login,
                        "server": self.cfg.mt5_server,
                        "balance": 5000.0 if self.cfg.mt5_login == 235403088 else 12000.0,
                        "equity": 5000.0 if self.cfg.mt5_login == 235403088 else 12000.0,
                        "currency": "USD",
                        "is_demo": True,
                        "algo_trading_enabled": True,
                    }

                def get_open_positions(self, magic_only: bool = False) -> list:
                    return []

                def get_closed_trades(self, **kwargs) -> list:
                    return []

                def get_market_snapshot(self, bars: int = 30):
                    raise RuntimeError("Snapshot not needed in account switch test")

            client = TestClient(create_app(settings, bridge_factory=_MultiAccBridge))

            # Seeded default account from .env without leaking plaintext password
            listed = client.get("/api/accounts")
            self.assertEqual(listed.status_code, 200)
            accs = listed.json()["accounts"]
            self.assertEqual(len(accs), 1)
            self.assertEqual(accs[0]["login"], 235403088)
            self.assertTrue(accs[0]["is_active"])
            self.assertTrue(accs[0]["has_password"])
            self.assertNotIn("password", accs[0])

            # Orchestrator tracks epoch from DB
            orch = TradingOrchestrator(settings)
            self.assertEqual(orch.settings.mt5_login, 235403088)

            # Save second demo account and activate it immediately
            save2 = client.post(
                "/api/accounts",
                json={
                    "label": "Demo Scalping #2",
                    "login": 77889900,
                    "password": "second-password",
                    "server": "HFMarketsGlobal-Demo4",
                    "symbol": "XAUUSD",
                    "demo_only": True,
                    "activate": True,
                    "verify_connection": True,
                },
            )
            self.assertEqual(save2.status_code, 200, save2.text)
            acc2_id = save2.json()["account"]["account_id"]
            self.assertTrue(save2.json()["account"]["is_active"])
            self.assertEqual(save2.json()["account_info"]["login"], 77889900)
            self.assertIn(77889900, seen_logins)

            # Orchestrator detects epoch bump and updates settings automatically
            self.assertTrue(orch.sync_active_account(reconnect=False))
            self.assertEqual(orch.settings.mt5_login, 77889900)
            self.assertEqual(orch.mt5.settings.mt5_password, "second-password")
            self.assertFalse(orch.sync_active_account(reconnect=False))

            # Cannot delete currently active account
            del_active = client.delete(f"/api/accounts/{acc2_id}")
            self.assertEqual(del_active.status_code, 400)

            # Failing verification keeps previous active account intact
            bad_save = client.post(
                "/api/accounts",
                json={
                    "label": "Blocked Real",
                    "login": 99999999,
                    "password": "pw",
                    "server": "HFMarketsGlobal-Live",
                    "demo_only": True,
                    "activate": True,
                    "verify_connection": True,
                },
            )
            self.assertEqual(bad_save.status_code, 400)
            self.assertEqual(client.get("/api/accounts").json()["active_account_id"], acc2_id)

            # Switch back to default 235403088 and delete #2
            default_id = accs[0]["account_id"]
            act_back = client.post(f"/api/accounts/{default_id}/activate")
            self.assertEqual(act_back.status_code, 200)
            self.assertEqual(client.get("/api/accounts").json()["active_account_id"], default_id)
            self.assertEqual(client.delete(f"/api/accounts/{acc2_id}").status_code, 200)

    def test_auto_detect_real_cent_account_and_no_stale_idr_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            web_dir = Path(__file__).resolve().parent.parent / "web"
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "dash.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=web_dir,
                mt5_login=235403088,
                mt5_password="demo-password",
                mt5_server="HFMarketsGlobal-Demo4",
                mt5_symbol="XAUUSD",
                demo_only=True,
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active Skill\n", encoding="utf-8")

            # Seed an old PnL snapshot from the Demo IDR account
            storage = BotStorage(settings.db_path)
            storage.save_pnl_snapshot(
                PnLSnapshot(
                    timestamp_utc="2026-12-06T12:00:00+00:00",
                    account_login=235403088,
                    currency="IDR",
                    balance=393012195.88,
                    equity=393012195.88,
                    margin_free=393012195.88,
                    floating_pnl=0.0,
                    daily_realized_pnl=0.0,
                    daily_total_pnl=0.0,
                    daily_drawdown_pct=0.0,
                    open_positions_count=0,
                    total_closed_trades=58,
                    win_rate_pct=46.5,
                    profit_factor=0.03,
                    avg_win_usd=10000.0,
                    avg_loss_usd=-12000.0,
                )
            )

            force_offline = {"value": False}

            class _CentRealBridge:
                def __init__(self, cfg: Settings) -> None:
                    self.cfg = cfg

                def connect(self) -> None:
                    if force_offline["value"]:
                        raise RuntimeError("Simulated offline")
                    if self.cfg.mt5_login == 186228889 and self.cfg.demo_only:
                        raise PermissionError("DEMO_ONLY=true aktif untuk akun Real")

                def shutdown(self) -> None:
                    pass

                def get_account_info(self) -> dict:
                    if self.cfg.mt5_login == 186228889:
                        return {
                            "login": 186228889,
                            "server": "HFMarketsGlobal-Live12",
                            "currency": "USC",
                            "raw_currency": "USC",
                            "is_cent": True,
                            "leverage": 1000,
                            "balance": 15000.0,
                            "equity": 15250.0,
                            "margin": 0.0,
                            "margin_free": 15250.0,
                            "profit": 250.0,
                            "trade_mode": 2,
                            "is_demo": False,
                            "account_type": "REAL",
                            "symbol": "XAUUSDc",
                            "algo_trading_enabled": True,
                        }
                    return {
                        "login": 235403088,
                        "server": "HFMarketsGlobal-Demo4",
                        "currency": "IDR",
                        "raw_currency": "IDR",
                        "is_cent": False,
                        "leverage": 500,
                        "balance": 393012195.88,
                        "equity": 393012195.88,
                        "margin": 0.0,
                        "margin_free": 393012195.88,
                        "profit": 0.0,
                        "trade_mode": 0,
                        "is_demo": True,
                        "account_type": "DEMO",
                        "symbol": "XAUUSD",
                        "algo_trading_enabled": True,
                    }

                def get_open_positions(self, magic_only: bool = False) -> list:
                    return []

                def get_closed_trades(self, **kwargs) -> list:
                    return []

                def get_market_snapshot(self, bars: int = 30):
                    cs = CandleSummary(
                        timeframe="M1",
                        last_close=3795.1,
                        last_open=3794.5,
                        last_high=3795.5,
                        last_low=3793.6,
                        ema_fast=3794.0,
                        ema_slow=3792.0,
                        rsi_14=55.0,
                        atr_14=1.5,
                        swing_high=3796.0,
                        swing_low=3790.0,
                        trend_label="BULLISH",
                    )
                    return MarketSnapshot(
                        symbol="XAUUSDc" if self.cfg.mt5_login == 186228889 else "XAUUSD",
                        timestamp_utc="2026-12-06T13:00:00+00:00",
                        bid=3795.1,
                        ask=3795.5,
                        spread_points=40,
                        point=0.01,
                        digits=2,
                        h1=cs,
                        m5=cs,
                        m1=cs,
                    )

            client = TestClient(create_app(settings, bridge_factory=_CentRealBridge))

            # Save & activate Real Cent account with auto_detect_mode=True (even if demo_only started True)
            save_real = client.post(
                "/api/accounts",
                json={
                    "label": "Real Cent",
                    "login": 186228889,
                    "password": "real-password",
                    "server": "HFMarketsGlobal-Live12",
                    "symbol": "XAUUSD",
                    "demo_only": True,
                    "auto_detect_mode": True,
                    "activate": True,
                    "verify_connection": True,
                },
            )
            self.assertEqual(save_real.status_code, 200, save_real.text)
            acc_saved = save_real.json()["account"]
            self.assertFalse(acc_saved["demo_only"])
            self.assertEqual(acc_saved["account_type"], "REAL")
            self.assertEqual(acc_saved["currency"], "USC")
            self.assertTrue(acc_saved["is_cent"])
            self.assertEqual(acc_saved["symbol"], "XAUUSDc")

            # Overview reflects REAL + USC CENT + 15000.0 balance (never old IDR 393M!)
            ov = client.get("/api/overview").json()
            self.assertTrue(ov["mt5_live"]["connected"])
            self.assertEqual(ov["config"]["account_type"], "REAL")
            self.assertEqual(ov["config"]["currency"], "USC")
            self.assertTrue(ov["config"]["is_cent"])
            self.assertEqual(ov["config"]["symbol"], "XAUUSDc")
            self.assertAlmostEqual(ov["pnl"]["balance"], 15000.0)
            self.assertEqual(ov["pnl"]["total_closed_trades"], 0)

            # Even if MT5 temporarily drops offline, never leak old IDR account's 393M / 58 trades
            force_offline["value"] = True
            ov_off = client.get("/api/overview").json()
            self.assertFalse(ov_off["mt5_live"]["connected"])
            self.assertEqual(ov_off["config"]["account_type"], "REAL")
            self.assertEqual(ov_off["config"]["currency"], "USC")
            self.assertTrue(ov_off["config"]["is_cent"])
            self.assertIsNone(ov_off["pnl"])

    def test_warm_terminal_login_switch_and_db_self_heal(self) -> None:
        import sqlite3
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            # Simulate v1.3.1 DB before account_mode column where Real #186228889 got polluted by Demo IDR
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE mt5_accounts (
                    account_id TEXT PRIMARY KEY,
                    label TEXT NOT NULL,
                    login INTEGER NOT NULL,
                    password TEXT NOT NULL DEFAULT '',
                    server TEXT NOT NULL,
                    symbol TEXT NOT NULL DEFAULT 'XAUUSD',
                    demo_only INTEGER NOT NULL DEFAULT 1,
                    account_type TEXT NOT NULL DEFAULT 'DEMO',
                    currency TEXT NOT NULL DEFAULT 'IDR',
                    is_cent INTEGER NOT NULL DEFAULT 0,
                    is_active INTEGER NOT NULL DEFAULT 1,
                    created_at_utc TEXT NOT NULL,
                    updated_at_utc TEXT NOT NULL
                );
                INSERT INTO mt5_accounts VALUES (
                    'acc_186228889', 'real', 186228889, 'pw', 'HFMarketsGlobal-Live12',
                    '#GoldmanSachs', 1, 'DEMO', 'IDR', 0, 1, '2026-12-06T00:00:00Z', '2026-12-06T00:00:00Z'
                );
                """
            )
            conn.commit()
            conn.close()

            healed_storage = BotStorage(db_path)
            active = healed_storage.get_active_mt5_account()
            self.assertIsNotNone(active)
            self.assertFalse(active["demo_only"])
            self.assertEqual(active["account_mode"], "AUTO")
            self.assertEqual(active["symbol"], "XAUUSD")
            sanitized = healed_storage.list_mt5_accounts()[0]
            self.assertEqual(sanitized["account_type"], "REAL")
            self.assertEqual(sanitized["currency"], "")

            # Simulate warm MT5 terminal still attached to old Demo #235403088 during initialize()
            current_acc = {"login": 235403088, "server": "HFMarketsGlobal-Demo4", "currency": "IDR", "trade_mode": 0}
            login_calls: list[tuple[int, str]] = []

            def _fake_login(login_id: int, password: str = "", server: str = "", timeout: int = 15000) -> bool:
                login_calls.append((int(login_id), server))
                current_acc.update(
                    {"login": int(login_id), "server": server, "currency": "USC", "trade_mode": 2}
                )
                return True

            fake_cli = SimpleNamespace(
                ACCOUNT_TRADE_MODE_DEMO=0,
                initialize=lambda **kw: True,  # Leaves current_acc on 235403088 until .login() runs!
                login=_fake_login,
                shutdown=lambda: None,
                last_error=lambda: (1, "OK"),
                account_info=lambda: SimpleNamespace(
                    login=current_acc["login"],
                    server=current_acc["server"],
                    currency=current_acc["currency"],
                    leverage=1000,
                    balance=25000.0,
                    equity=25000.0,
                    margin=0.0,
                    margin_free=25000.0,
                    profit=0.0,
                    trade_mode=current_acc["trade_mode"],
                ),
                terminal_info=lambda: SimpleNamespace(trade_allowed=True, connected=True),
                symbol_info=lambda s: (
                    SimpleNamespace(name="#GoldmanSachs", visible=True, trade_mode=4)
                    if s == "#GoldmanSachs"
                    else (
                        SimpleNamespace(name="XAUUSD", visible=True, trade_mode=0)
                        if s == "XAUUSD"
                        else (
                            SimpleNamespace(name="XAUUSDc", visible=True, trade_mode=4)
                            if s == "XAUUSDc"
                            else None
                        )
                    )
                ),
                symbols_get=lambda: [
                    SimpleNamespace(name="#GoldmanSachs"),
                    SimpleNamespace(name="XAUUSD"),
                    SimpleNamespace(name="XAUUSDc"),
                ],
                symbol_select=lambda s, e: True,
            )

            from config import apply_account_profile
            cfg_real = apply_account_profile(Settings(mt5_rpyc_host="mt5"), active)
            self.assertFalse(cfg_real.demo_only)
            bridge = MT5Bridge(cfg_real)
            bridge._rpyc_client = fake_cli  # type: ignore[assignment]
            bridge.connect()
            self.assertEqual(login_calls, [(186228889, "HFMarketsGlobal-Live12")])
            self.assertEqual(bridge.symbol, "XAUUSDc")
            info = bridge.get_account_info()
            self.assertEqual(info["login"], 186228889)
            self.assertEqual(info["account_type"], "REAL")
            self.assertEqual(info["currency"], "USC")
            self.assertTrue(info["is_cent"])

    def test_skill_editor_and_position_controls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = self._make_settings(root)
            storage = BotStorage(settings.db_path)
            storage.touch_scheduler_heartbeat()

            closed_actions: list[tuple[str, int]] = []

            class _FakeBridge:
                def __init__(self, _cfg) -> None:
                    pass

                def connect(self) -> None:
                    pass

                def shutdown(self) -> None:
                    pass

                def get_account_info(self) -> dict:
                    return {"balance": 400000000.0, "equity": 400500000.0, "currency": "IDR"}

                def get_open_positions(self, magic_only: bool = False) -> list[dict]:
                    return [
                        {
                            "ticket": 99901,
                            "symbol": "XAUUSD",
                            "type": "BUY",
                            "volume": 0.1,
                            "price_open": 2660.0,
                            "price_current": 2665.0,
                            "sl": 2655.0,
                            "tp": 2675.0,
                            "profit": 500000.0,
                            "swap": 0.0,
                            "is_bot": True,
                        }
                    ]

                def get_closed_trades(self, days: int = 7, magic_only: bool = False, all_symbols: bool = False):
                    return [
                        ClosedTradeRecord(
                            ticket=88801,
                            order_id=88801,
                            symbol="XAUUSD",
                            side="BUY",
                            volume=0.1,
                            price=2662.0,
                            profit=200000.0,
                            swap=0.0,
                            commission=0.0,
                            net_pnl=200000.0,
                            time_utc="2026-12-04T04:00:00+00:00",
                        ),
                        ClosedTradeRecord(
                            ticket=88802,
                            order_id=88802,
                            symbol="XAUUSD",
                            side="SELL",
                            volume=0.1,
                            price=2660.0,
                            profit=-100000.0,
                            swap=0.0,
                            commission=0.0,
                            net_pnl=-100000.0,
                            time_utc="2026-12-04T06:00:00+00:00",
                        ),
                    ]

                def get_market_snapshot(self, bars: int = 30):
                    return _make_snapshot()

                def get_rates(self, timeframe: str, bars: int = 100):
                    return _make_rates(bars, start_price=2650.0, step=0.2)

                def get_rates_range(self, timeframe: str, date_from_utc: datetime, date_to_utc: datetime):
                    step_sec = {"H1": 3600, "M5": 300, "M1": 60}[timeframe]
                    start_ts = int(date_from_utc.timestamp())
                    end_ts = int(date_to_utc.timestamp())
                    count = max(60, min(300, (end_ts - start_ts) // step_sec))
                    t0 = end_ts - count * step_sec
                    rows = []
                    px = 2650.0
                    for idx in range(count):
                        delta = 0.35 if (idx % 6) < 4 else -0.45
                        o = px
                        c = round(o + delta, 2)
                        h = round(max(o, c) + 0.30, 2)
                        l = round(min(o, c) - 0.30, 2)
                        rows.append({
                            "time": t0 + idx * step_sec,
                            "open": o,
                            "high": h,
                            "low": l,
                            "close": c,
                            "tick_volume": 12 + (idx % 5) * 4,
                            "spread": 30,
                        })
                        px = c
                    return rows

                def get_tick(self, spec=None):
                    return {"bid": 2660.0, "ask": 2660.3, "spread_points": 30, "time_msc": 123456}

                def get_symbol_spec(self):
                    return SymbolSpec("XAUUSD", 2, 0.01, 0.01, 1.0, 0.01, 50.0, 0.01, 1, 10)

                def modify_position_sl_tp(self, ticket: int, sl, tp):
                    closed_actions.append(("modify", ticket))
                    return ExecutionResult(
                        executed=True,
                        dry_run=False,
                        ticket=ticket,
                        symbol="XAUUSD",
                        action="MODIFY_SLTP",
                        lot_size=0.1,
                        stop_loss=sl,
                        take_profit=tp,
                    )

                def close_position(self, ticket: int):
                    closed_actions.append(("close", ticket))
                    return ExecutionResult(
                        executed=True,
                        dry_run=False,
                        ticket=ticket,
                        symbol="XAUUSD",
                        action="CLOSE_SELL",
                        lot_size=0.1,
                        price=2665.0,
                    )

            client = TestClient(create_app(settings, bridge_factory=_FakeBridge))
            ov = client.get("/api/overview").json()
            self.assertTrue(ov["scheduler"]["online"])
            self.assertTrue(ov["mt5_live"]["connected"])
            self.assertEqual(ov["config"]["currency"], "IDR")
            self.assertEqual(ov["pnl"]["currency"], "IDR")
            self.assertEqual(ov["pnl"]["total_closed_trades"], 2)
            self.assertEqual(ov["pnl"]["win_rate_pct"], 50.0)
            self.assertEqual(ov["pnl"]["profit_factor"], 2.0)
            self.assertEqual(len(ov["mt5_live"]["open_positions"]), 1)
            self.assertEqual(len(ov["mt5_live"]["closed_trades"]), 2)

            recap_res = client.get("/api/pnl/recap?month=2026-12")
            self.assertEqual(recap_res.status_code, 200)
            rbody = recap_res.json()
            self.assertEqual(rbody["currency"], "IDR")
            self.assertEqual(rbody["calendar"]["month"], "2026-12")
            self.assertEqual(rbody["calendar"]["days"]["2026-12-04"]["net_pnl"], 100000.0)
            self.assertEqual(rbody["calendar"]["days"]["2026-12-04"]["total_trades"], 2)

            skill_res = client.put(
                "/api/skill/active",
                json={"content": "# Custom Skill v2\nUpdated rules for XAUUSD H1/M5/M1."},
            )
            self.assertEqual(skill_res.status_code, 200)
            self.assertIn("Custom Skill v2", settings.active_skill_path.read_text(encoding="utf-8"))
            self.assertEqual(len(list(settings.backups_dir.glob("*.md"))), 1)

            mod_res = client.post(
                "/api/positions/99901/modify",
                json={"stop_loss": 2658.0, "take_profit": 2680.0},
            )
            self.assertEqual(mod_res.status_code, 200)
            self.assertTrue(mod_res.json()["ok"])

            cls_res = client.post("/api/positions/99901/close")
            self.assertEqual(cls_res.status_code, 200)
            self.assertTrue(cls_res.json()["ok"])
            self.assertEqual(closed_actions, [("modify", 99901), ("close", 99901)])

            # Trading mode switch: CONSERVATIVE <-> AGGRESSIVE
            m1 = client.post("/api/control/mode", json={"mode": "CONSERVATIVE"})
            self.assertEqual(m1.status_code, 200)
            self.assertEqual(m1.json()["trading_mode"], "CONSERVATIVE")
            self.assertEqual(client.get("/api/overview").json()["config"]["trading_mode"], "CONSERVATIVE")

            m2 = client.post("/api/control/mode", json={"mode": "AGGRESSIVE"})
            self.assertEqual(m2.status_code, 200)
            self.assertEqual(m2.json()["trading_mode"], "AGGRESSIVE")

            bad = client.post("/api/control/mode", json={"mode": "INVALID"})
            self.assertEqual(bad.status_code, 400)

            # Category skill endpoints
            cats_res = client.get("/api/skills/categories")
            self.assertEqual(cats_res.status_code, 200)
            cat_ids = {c["id"] for c in cats_res.json()["categories"]}
            self.assertTrue({"smc", "snr", "price_action", "momentum_ema"}.issubset(cat_ids))

            upd = client.put(
                "/api/skills/categories/snr",
                json={"weight": 10, "use_in_aggressive": True, "markdown": "# SNR Updated\n"},
            )
            self.assertEqual(upd.status_code, 200)
            self.assertEqual(upd.json()["category"]["weight"], 10)

            created = client.post(
                "/api/skills/categories",
                json={"id": "ict_sweep", "name": "ICT Sweep", "description": "Liquidity sweep", "weight": 8},
            )
            self.assertEqual(created.status_code, 200)
            self.assertEqual(created.json()["category"]["id"], "ict_sweep")

            # Chart endpoint & canvas UI
            chart_res = client.get("/api/chart?tf=M1&bars=50")
            self.assertEqual(chart_res.status_code, 200)
            cbody = chart_res.json()
            self.assertTrue(cbody["connected"])
            self.assertEqual(len(cbody["candles"]), 50)
            self.assertEqual(len(cbody["ema_fast"]), 50)
            self.assertIn("snr", cbody)
            self.assertIn("obs", cbody)
            self.assertIn("fvgs", cbody)
            self.assertIn("price_action", cbody)
            self.assertEqual(client.get("/api/chart?tf=W1").status_code, 400)
            self.assertIn("market-canvas", client.get("/").text)

            # Backtest action endpoint: single skill, select-all, and unsupported prompt-only skill check
            bt_single = client.post(
                "/api/actions/backtest",
                json={"days": 2, "mode": "selected", "categories": ["price_action"], "spread_points": 30},
            )
            self.assertEqual(bt_single.status_code, 200, bt_single.text)
            self.assertEqual(bt_single.json()["backtest"]["mode"], "price_action")
            self.assertEqual(bt_single.json()["backtest"]["params"]["categories"], ["price_action"])

            bt_res = client.post(
                "/api/actions/backtest",
                json={"days": 2, "mode": "all", "categories": ["ALL"], "spread_points": 30},
            )
            self.assertEqual(bt_res.status_code, 200, bt_res.text)
            self.assertTrue(bt_res.json()["ok"])
            self.assertEqual(bt_res.json()["backtest"]["currency"], "IDR")
            self.assertEqual(bt_res.json()["backtest"]["mode"], "ALL")

            bt_bad = client.post(
                "/api/actions/backtest",
                json={"days": 2, "mode": "selected", "categories": ["ict_sweep"]},
            )
            self.assertEqual(bt_bad.status_code, 400)

            rec_skills = client.get("/api/pnl/recap?month=2026-12").json().get("available_skills", [])
            rec_skill_ids = {s["id"]: s["backtestable"] for s in rec_skills}
            self.assertTrue(rec_skill_ids.get("strict_execution_rules"))
            self.assertFalse(rec_skill_ids.get("ict_sweep"))


class TestFallbackAndNewsFeed(unittest.TestCase):
    def test_gemini_client_falls_back_on_429_or_503(self) -> None:
        calls: list[str] = []

        class _Resp:
            status = "completed"
            output_text = NewsAssessment(
                timestamp_utc="2026-12-04T04:00:00Z",
                risk_level="LOW",
                macro_bias="NEUTRAL",
                block_new_trades=False,
                upcoming_events=[],
                sources_summary="Fallback worked",
            ).model_dump_json()

        class _FakeInteractions:
            def create(self, **kwargs):
                calls.append(kwargs["model"])
                if kwargs["model"] == "gemini-4-hydrogen":
                    raise RuntimeError("429 Too Many Requests")
                return _Resp()

        class _FakeClient:
            interactions = _FakeInteractions()

        client = GeminiStructuredClient(
            api_key="dummy",
            fallback_model="gemini-3.5-flash-lite",
            client=_FakeClient(),
        )
        out = client.generate_structured(
            model="gemini-4-hydrogen",
            system_instruction="sys",
            prompt="test",
            schema_model=NewsAssessment,
        )
        self.assertEqual(calls, ["gemini-4-hydrogen", "gemini-3.5-flash-lite"])
        self.assertEqual(out.sources_summary, "Fallback worked")

    def test_sumopod_gateway_auto_detection_models_and_web_switcher(self) -> None:
        from types import SimpleNamespace
        from unittest.mock import patch
        import gemini_client
        from orchestrator import TradingOrchestrator

        # sk-* automatically routes to Sumopod OpenAI-compatible gateway; AIza* routes to Google
        prov_sumo, url_sumo = gemini_client.resolve_provider_and_base_url("sk-sumopod-123456")
        self.assertEqual(prov_sumo, "sumopod")
        self.assertEqual(url_sumo, "https://ai.sumopod.com/v1")

        prov_goog, url_goog = gemini_client.resolve_provider_and_base_url("AIzaSyFakeKey")
        self.assertEqual(prov_goog, "google")
        self.assertEqual(url_goog, "")

        posted_models: list[str] = []

        class _MockResp:
            def __init__(self, status_code: int, payload: dict):
                self.status_code = status_code
                self.ok = 200 <= status_code < 300
                self._payload = payload
                self.text = str(payload)

            def json(self) -> dict:
                return self._payload

        def _fake_get(url: str, headers=None, timeout=15):
            self.assertEqual(url, "https://ai.sumopod.com/v1/models")
            self.assertEqual(headers["Authorization"], "Bearer sk-sumopod-9999")
            return _MockResp(
                200,
                {
                    "data": [
                        {"id": "gpt-4o-mini"},
                        {"id": "gemini-2.5-flash"},
                        {"id": "deepseek-chat"},
                    ]
                },
            )

        def _fake_post(url: str, headers=None, json=None, timeout=30):
            self.assertEqual(url, "https://ai.sumopod.com/v1/chat/completions")
            posted_models.append(json["model"])
            if json["model"] == "overloaded-model":
                return _MockResp(429, {"error": "Too Many Requests"})
            user_prompt = json["messages"][-1]["content"]
            if "Reply with OK" in user_prompt:
                return _MockResp(200, {"choices": [{"message": {"content": "OK"}}]})
            payload = NewsAssessment(
                timestamp_utc="2026-12-07T00:00:00+00:00",
                risk_level="LOW",
                macro_bias="BULLISH",
                block_new_trades=False,
                upcoming_events=[],
                sources_summary="Sumopod gateway ok",
            ).model_dump_json()
            return _MockResp(
                200,
                {"choices": [{"message": {"content": f"```json\n{payload}\n```"}}]},
            )

        with patch.object(gemini_client.requests, "get", side_effect=_fake_get), patch.object(
            gemini_client.requests, "post", side_effect=_fake_post
        ):
            cli = GeminiStructuredClient(
                api_key="sk-sumopod-9999",
                fallback_model="gpt-4o-mini",
            )
            self.assertTrue(cli.is_openai_compat)
            out = cli.generate_structured(
                model="overloaded-model",
                system_instruction="sys",
                prompt="Evaluate Gold",
                schema_model=NewsAssessment,
            )
            self.assertEqual(posted_models, ["overloaded-model", "gpt-4o-mini"])
            self.assertEqual(out.sources_summary, "Sumopod gateway ok")

            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                web_dir = Path(__file__).resolve().parent.parent / "web"
                settings = Settings(
                    base_dir=root,
                    data_dir=root / "data",
                    db_path=root / "data" / "llm.db",
                    skills_dir=root / "skills",
                    active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                    proposals_dir=root / "skills" / "proposals",
                    backups_dir=root / "skills" / "backups",
                    web_dir=web_dir,
                )
                settings.ensure_dirs()
                settings.active_skill_path.write_text("# Active Skill\n", encoding="utf-8")

                class _OfflineBridge:
                    def __init__(self, _cfg) -> None:
                        pass

                    def connect(self) -> None:
                        raise RuntimeError("MT5 offline")

                    def shutdown(self) -> None:
                        pass

                orch = TradingOrchestrator(settings)
                client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))

                models_res = client.post(
                    "/api/llm/models",
                    json={"provider": "sumopod", "base_url": "", "api_key": "sk-sumopod-9999"},
                )
                self.assertEqual(models_res.status_code, 200, models_res.text)
                self.assertEqual(
                    models_res.json()["models"],
                    ["deepseek-chat", "gemini-2.5-flash", "gpt-4o-mini"],
                )

                save_res = client.put(
                    "/api/llm/settings",
                    json={
                        "provider": "sumopod",
                        "base_url": "https://ai.sumopod.com/v1",
                        "api_key": "sk-sumopod-9999",
                        "news_model": "gemini-2.5-flash",
                        "analyst_model": "deepseek-chat",
                        "brain_model": "gpt-4o-mini",
                        "fallback_model": "gpt-4o-mini",
                        "test_connection": True,
                    },
                )
                self.assertEqual(save_res.status_code, 200, save_res.text)
                self.assertEqual(save_res.json()["test_reply"], "OK")
                llm_sanitized = save_res.json()["llm"]
                self.assertEqual(llm_sanitized["resolved_provider"], "sumopod")
                self.assertEqual(llm_sanitized["news_model"], "gemini-2.5-flash")
                self.assertNotIn("sk-sumopod-9999", str(llm_sanitized))

                # Orchestrator hot-syncs new Sumopod key & models automatically
                orch._sync_llm_settings()
                self.assertEqual(orch.settings.gemini_news_model, "gemini-2.5-flash")
                self.assertEqual(orch.settings.gemini_analyst_model, "deepseek-chat")
                self.assertEqual(orch.settings.llm_provider, "sumopod")

    def test_sumopod_schema_echo_retry_and_wrapped_json(self) -> None:
        cli = GeminiStructuredClient("sk-sumopod-test", fallback_model="gpt-4o-mini")
        responses = [
            json.dumps(
                {
                    "description": "Structured output from the Market Analyst Agent.",
                    "properties": {"action": {"type": "string"}},
                    "type": "object",
                }
            ),
            json.dumps(
                {
                    "data": {
                        "action": "WAIT",
                        "confidence": 0.42,
                        "setup_name": "NO_SETUP",
                        "entry_price": None,
                        "stop_loss": None,
                        "take_profit": None,
                        "h1_bias": "BULLISH",
                        "m5_structure": "Consolidation",
                        "m1_trigger": "None",
                        "reasoning": "Belum ada setup valid",
                    }
                }
            ),
        ]
        captured_sys: list[str] = []

        def fake_openai_chat(**kwargs):
            captured_sys.append(kwargs["system_instruction"])
            return responses.pop(0)

        cli._openai_chat = fake_openai_chat  # type: ignore[method-assign]
        res = cli.generate_structured(
            model="gpt-4o-mini",
            system_instruction="Analyze XAUUSD.",
            prompt="Analyze now.",
            schema_model=TradeSignal,
        )
        self.assertEqual(res.action, "WAIT")
        self.assertEqual(res.h1_bias, "BULLISH")
        self.assertEqual(len(captured_sys), 2)
        self.assertIn("NEVER echo a JSON Schema", captured_sys[0])


    def test_filter_usd_events_and_parse_rss(self) -> None:
        now = datetime(2026, 12, 4, 12, 0, tzinfo=timezone.utc)
        events = [
            {
                "title": "Non-Farm Employment Change",
                "country": "USD",
                "date": "2026-12-04T13:30:00+00:00",
                "impact": "High",
                "forecast": "200K",
                "previous": "180K",
            },
            {
                "title": "EUR CPI",
                "country": "EUR",
                "date": "2026-12-04T13:00:00+00:00",
                "impact": "High",
            },
            {
                "title": "Minor USD Speech",
                "country": "USD",
                "date": "2026-12-04T14:00:00+00:00",
                "impact": "Low",
            },
        ]
        filtered = filter_usd_events(events, now_utc=now, window_hours=24)
        self.assertEqual(len(filtered), 1)
        self.assertEqual(filtered[0]["title"], "Non-Farm Employment Change")

        rss = "<rss><channel><item><title>Gold rises ahead of NFP</title><pubDate>Fri, 04 Dec 2026 04:00:00 GMT</pubDate></item></channel></rss>"
        parsed = parse_rss_headlines(rss, limit=5)
        self.assertEqual(len(parsed), 1)
        self.assertEqual(parsed[0]["title"], "Gold rises ahead of NFP")


class TestSMCScalpingAndEffectiveness(unittest.TestCase):
    @staticmethod
    def _bullish_smc_rates() -> list[dict]:
        """Construct closed candles with clear bullish BOS + unmitigated Bullish OB+FVG POI."""
        base_t = 1764800000
        # Start with swing low -> swing high -> higher low -> BOS upward -> clean OB + FVG pullback
        ohlc = [
            (2650.0, 2651.0, 2649.0, 2650.5),
            (2650.5, 2652.0, 2650.0, 2651.5),
            (2651.5, 2654.0, 2651.0, 2653.5),  # swing high ~2654
            (2653.5, 2653.6, 2651.2, 2651.5),
            (2651.5, 2652.0, 2650.2, 2650.8),  # swing low ~2650.2
            (2650.8, 2652.5, 2650.5, 2652.0),
            (2652.0, 2655.5, 2651.8, 2655.0),  # BOS above 2654
            (2655.0, 2655.4, 2653.0, 2653.4),
            (2653.4, 2654.0, 2652.4, 2652.8),  # swing low 2652.4
            (2652.8, 2653.2, 2652.5, 2652.6),  # i=9: Bearish OB [2652.5, 2653.2]
            (2652.6, 2656.5, 2652.6, 2656.0),  # i=10: Strong bullish displacement
            (2656.0, 2657.8, 2653.0, 2657.2),  # i=11: Bullish FVG [2653.2, 2653.0]? Wait: ensure c2.low > c0.high!
        ]
        # Adjust i=9..12 so c0=9 (high=2653.2), c1=10 (strong up), c2=11 (low=2653.1) -> adjust c2.low=2653.5?
        # Wait: OB is [2652.5, 2654.0] and FVG is [2653.1, 2653.8] so they overlap!
        ohlc = [
            (2650.0, 2651.0, 2649.0, 2650.5),
            (2650.5, 2652.0, 2650.0, 2651.5),
            (2651.5, 2654.0, 2651.0, 2653.5),  # SH=2654
            (2653.5, 2653.6, 2651.2, 2651.5),
            (2651.5, 2652.0, 2650.2, 2650.8),  # SL=2650.2
            (2650.8, 2652.5, 2650.5, 2652.0),
            (2652.0, 2655.5, 2651.8, 2655.0),  # BOS > 2654
            (2655.0, 2655.4, 2653.0, 2653.4),
            (2653.4, 2654.0, 2652.4, 2652.8),
            # i=9: Bearish OB candle [low=2652.5, high=2654.0] (c0 for FVG at i=11? No: c0=i-2 -> let's use i=9 OB [2652.5, 2654.0], i=10 FVG c0, i=11 impulse, i=12 FVG c2)
            (2653.8, 2654.0, 2652.5, 2652.7),  # i=9 Bearish OB [2652.5, 2654.0]
            (2652.7, 2653.1, 2652.6, 2653.0),  # i=10 c0 (high=2653.1) inside OB!
            (2653.0, 2656.5, 2652.9, 2656.2),  # i=11 c1 strong displacement above OB high 2654.0
            (2656.2, 2657.0, 2653.8, 2656.5),  # i=12 c2 low=2653.8 > c0.high=2653.1 => FVG [2653.1, 2653.8] inside OB [2652.5, 2654.0]!
            (2656.5, 2656.6, 2655.0, 2655.5),  # i=13 forming/last candle
        ]
        return [
            {"time": base_t + idx * 60, "open": o, "high": h, "low": l, "close": c}
            for idx, (o, h, l, c) in enumerate(ohlc)
        ]

    def test_smc_bos_poi_and_one_entry_per_zone(self) -> None:
        rates = self._bullish_smc_rates()
        struct = detect_structure_bias(rates, left=2, right=2)
        self.assertEqual(struct.bias, "BULLISH")
        self.assertIn(struct.last_event, ("BOS", "CHoCH"))

        pois = find_active_poi_zones(rates, "BULLISH", used_zone_ids=set())
        self.assertGreaterEqual(len(pois), 1)
        poi = pois[0]
        self.assertAlmostEqual(poi.low, 2653.1, places=2)
        self.assertAlmostEqual(poi.high, 2653.8, places=2)

        # Marking POI used removes it from active POIs (1 entry per zone rule)
        pois_after = find_active_poi_zones(rates, "BULLISH", used_zone_ids={poi.zone_id})
        self.assertNotIn(poi.zone_id, {p.zone_id for p in pois_after})

    def test_scalper_entry_be_trailing_timestop_and_effectiveness(self) -> None:
        rates = self._bullish_smc_rates()
        now = datetime(2026, 12, 4, 10, 0, 0, tzinfo=timezone.utc)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "scalp.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                dry_run=False,
                risk_per_trade_pct=0.5,
                max_lot=2.0,
                max_spread_points=45,
                trade_cooldown_seconds=20,
                session_start_utc=1,
                session_end_utc=21,
                require_micro_rejection=False,
                be_trigger_points=55,
                be_lock_points=5,
                trailing_distance_points=40,
                trailing_step_points=15,
                time_stop_no_progress_seconds=60,
            )
            settings.ensure_dirs()
            storage = BotStorage(settings.db_path)
            risk_agent = MoneyManagementAgent(settings)

            class _FakeMT5:
                def __init__(self) -> None:
                    self.tick = {"bid": 2653.20, "ask": 2653.50, "spread_points": 30, "time_msc": 1000}
                    self.positions: list[dict] = []
                    self.closed_deals: list[ClosedTradeRecord] = []
                    self.orders_sent: list[dict] = []
                    self.modifies: list[tuple[int, float, float]] = []
                    self.closes: list[int] = []

                def get_symbol_spec(self) -> SymbolSpec:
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

                def get_rates(self, tf: str, bars: int = 160) -> list[dict]:
                    return rates

                def get_tick(self, spec=None) -> dict:
                    return dict(self.tick)

                def get_open_positions(self, magic_only: bool = True) -> list[dict]:
                    return list(self.positions)

                def get_account_info(self) -> dict:
                    # Huge equity tests MAX_LOT=2.0 cap
                    return {"balance": 1000000.0, "equity": 1000000.0}

                def get_closed_trades(self, days: int = 1, magic_only: bool = True):
                    return list(self.closed_deals)

                def send_market_order(self, action, lot_size, stop_loss, take_profit, comment=""):
                    self.orders_sent.append({"action": action, "lot": lot_size, "sl": stop_loss, "tp": take_profit})
                    pos = {
                        "ticket": 55501,
                        "symbol": "XAUUSD",
                        "type": action,
                        "volume": lot_size,
                        "price_open": 2653.50,
                        "sl": stop_loss,
                        "tp": take_profit,
                        "profit": 0.0,
                        "swap": 0.0,
                        "time_utc": now.isoformat(),
                    }
                    self.positions.append(pos)
                    return ExecutionResult(
                        executed=True,
                        dry_run=False,
                        ticket=55501,
                        symbol="XAUUSD",
                        action=action,
                        lot_size=lot_size,
                        price=2653.50,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                    )

                def modify_position_sl_tp(self, ticket, stop_loss, take_profit):
                    self.modifies.append((ticket, stop_loss, take_profit))
                    for p in self.positions:
                        if p["ticket"] == ticket:
                            p["sl"] = stop_loss
                            p["tp"] = take_profit
                    return ExecutionResult(
                        executed=True,
                        dry_run=False,
                        ticket=ticket,
                        symbol="XAUUSD",
                        action="MODIFY_SLTP",
                        lot_size=2.0,
                        stop_loss=stop_loss,
                        take_profit=take_profit,
                    )

                def close_position(self, ticket):
                    self.closes.append(ticket)
                    self.positions = [p for p in self.positions if p["ticket"] != ticket]
                    return ExecutionResult(
                        executed=True,
                        dry_run=False,
                        ticket=ticket,
                        symbol="XAUUSD",
                        action="CLOSE_SELL",
                        lot_size=2.0,
                        price=self.tick["bid"],
                    )

            fake_mt5 = _FakeMT5()
            engine = SMCScalpingEngine(settings, fake_mt5, storage, risk_agent)  # type: ignore[arg-type]

            # 1. Entry on POI touch (2653.50 inside [2653.10, 2653.80]) with MAX_LOT=2.0 cap
            res = engine.step_once(now_utc=now)
            self.assertIsNotNone(res)
            self.assertEqual(len(fake_mt5.orders_sent), 1)
            self.assertEqual(fake_mt5.orders_sent[0]["lot"], 2.0)

            # 2. Auto-BE+ when profit reaches +60 pts (entry=2653.50, bid=2654.10)
            fake_mt5.tick = {"bid": 2654.10, "ask": 2654.40, "spread_points": 30, "time_msc": 2000}
            engine.step_once(now_utc=now + timedelta(seconds=5))
            self.assertGreaterEqual(len(fake_mt5.modifies), 1)
            self.assertEqual(fake_mt5.positions[0]["sl"], 2653.55)  # entry + 5 pts

            # 3. Stepped Trailing when price moves to bid=2654.50 -> SL = 2654.10
            fake_mt5.tick = {"bid": 2654.50, "ask": 2654.80, "spread_points": 30, "time_msc": 3000}
            engine.step_once(now_utc=now + timedelta(seconds=10))
            self.assertEqual(fake_mt5.positions[0]["sl"], 2654.10)

            # 4. Simulate closed deal & verify effectiveness metrics
            fake_mt5.positions.clear()
            fake_mt5.closed_deals.append(
                ClosedTradeRecord(
                    ticket=7771,
                    order_id=55501,
                    symbol="XAUUSD",
                    side="SELL",
                    volume=2.0,
                    price=2654.10,
                    profit=120.0,
                    swap=0.0,
                    commission=0.0,
                    net_pnl=120.0,
                    time_utc=(now + timedelta(seconds=15)).isoformat(),
                )
            )
            engine.step_once(now_utc=now + timedelta(seconds=16))
            eff = storage.get_effectiveness_metrics()
            self.assertEqual(eff["closed_count"], 1)
            self.assertEqual(eff["wins"], 1)
            self.assertEqual(eff["be_locked_count"], 1)
            self.assertEqual(eff["net_pnl_usd"], 120.0)
            self.assertEqual(eff["exit_breakdown"].get("BE+_TRAIL"), 1)

            # 5. Stagnant position > 60s without BE+ triggers TIME_STOP_STAGNANT
            fake_mt5.positions.append(
                {
                    "ticket": 55502,
                    "symbol": "XAUUSD",
                    "type": "BUY",
                    "volume": 1.0,
                    "price_open": 2653.50,
                    "sl": 2651.50,
                    "tp": 2657.50,
                    "profit": -5.0,
                    "swap": 0.0,
                    "time_utc": now.isoformat(),
                }
            )
            fake_mt5.tick = {"bid": 2653.45, "ask": 2653.75, "spread_points": 30, "time_msc": 4000}
            engine.step_once(now_utc=now + timedelta(seconds=65))
            self.assertIn(55502, fake_mt5.closes)
            self.assertEqual(len(fake_mt5.positions), 0)

            # 6. CONSERVATIVE mode blocks sub-second new entry while still managing existing positions
            storage.set_trading_mode("CONSERVATIVE")
            orders_before = len(fake_mt5.orders_sent)
            res_con = engine.step_once(now_utc=now + timedelta(seconds=90))
            self.assertIsNone(res_con)
            self.assertEqual(len(fake_mt5.orders_sent), orders_before)

    def test_category_skill_manager_and_snr_pa_ema_detectors(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "cat.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
            )
            mgr = SkillManager(settings)
            cats = {c["id"]: c for c in mgr.list_categories()}
            self.assertIn("smc", cats)
            self.assertIn("snr", cats)
            self.assertIn("price_action", cats)
            self.assertIn("momentum_ema", cats)

            playbook = mgr.build_combined_conservative_playbook()
            self.assertIn("Smart Money Concept", playbook)
            self.assertIn("Support & Resistance", playbook)

            # Price Action Pin Bar bullish test
            pa_rates = [
                {"time": 100, "open": 2650.0, "high": 2651.0, "low": 2649.5, "close": 2650.5},
                {"time": 160, "open": 2650.5, "high": 2651.0, "low": 2649.8, "close": 2650.0},
                {"time": 220, "open": 2650.0, "high": 2650.6, "low": 2647.0, "close": 2650.4},  # long lower wick
                {"time": 280, "open": 2650.4, "high": 2650.8, "low": 2650.2, "close": 2650.7},
            ]
            pa_trig = evaluate_price_action_category(
                cat=cats["price_action"],
                m1_rates=pa_rates,
                bid=2650.5,
                ask=2650.8,
                prev_bid=2650.4,
                prev_ask=2650.7,
                used_zone_ids=set(),
            )
            self.assertIsNotNone(pa_trig)
            self.assertEqual(pa_trig.side, "BUY")

            # SNR Support bounce test
            snr_rates = _make_rates(20, start_price=2650.0, step=0.2)
            # Inject clean swing low at index 10 around 2648.0
            snr_rates[10] = {"time": 9999, "open": 2649.0, "high": 2649.5, "low": 2648.0, "close": 2648.8}
            snr_rates[8]["low"] = 2649.2
            snr_rates[9]["low"] = 2648.9
            snr_rates[11]["low"] = 2648.7
            snr_rates[12]["low"] = 2649.3
            snr_trig = evaluate_snr_category(
                cat=cats["snr"],
                h1_rates=snr_rates,
                m5_rates=snr_rates,
                m1_rates=snr_rates,
                bid=2647.8,
                ask=2648.1,
                prev_bid=2647.7,
                prev_ask=2648.0,
                point=0.01,
                used_zone_ids=set(),
            )
            self.assertIsNotNone(snr_trig)
            self.assertEqual(snr_trig.side, "BUY")

            # Momentum EMA test
            ema_rates = _make_rates(40, start_price=2640.0, step=0.35)
            ema_last = ema_rates[-2]["close"]
            ema_trig = evaluate_momentum_ema_category(
                cat=cats["momentum_ema"],
                m1_rates=ema_rates,
                bid=ema_last - 0.8,
                ask=ema_last - 0.5,
                prev_bid=ema_last - 0.9,
                prev_ask=ema_last - 0.6,
                point=0.01,
                used_zone_ids=set(),
            )
            # Just verify function runs cleanly and returns None or valid StrategyTrigger
            self.assertTrue(ema_trig is None or ema_trig.category_id == "momentum_ema")


class TestAggressiveScalpingFSM(unittest.TestCase):
    def test_5_state_lifecycle_trailing_reversal_cooldown_and_spread_guard(self) -> None:
        cfg = FSMConfig(
            velocity_window_ms=600,
            velocity_threshold=0.50,
            min_tick_volume_window=2,
            volume_surge_multiplier=1.0,
            max_spread=0.40,
            trailing_distance=0.40,
            hard_sl_distance=2.00,
            reversal_ticks=3,
            cooldown_seconds=0.2,
            order_volume=0.05,
        )
        analytical = AnalyticalLayer(cfg)
        executor = PaperExecutionAdapter(cfg)
        states_seen: list[str] = []
        fsm = AggressiveScalpingFSM(
            cfg,
            analytical,
            executor,
            on_state_change=lambda snap: states_seen.append(snap["state"]),
        )

        async def _scenario() -> None:
            # 1. Wide spread blocked in SCANNING
            await fsm.handle_tick(TickEvent("XAUUSD", 3760.0, 3760.8, 3760.0, 2.0, "SELL", 1000))
            await fsm.handle_tick(TickEvent("XAUUSD", 3759.2, 3760.0, 3759.2, 2.0, "SELL", 1200))
            self.assertEqual(fsm.state, BotState.SCANNING)

            # 2. Rapid drop >= 0.50 within 600ms with safe spread -> ENTERING -> TRACKING
            await fsm.handle_tick(TickEvent("XAUUSD", 3760.0, 3760.30, 3760.0, 2.0, "SELL", 2000))
            await fsm.handle_tick(TickEvent("XAUUSD", 3759.40, 3759.70, 3759.40, 3.0, "SELL", 2300))
            self.assertEqual(fsm.state, BotState.TRACKING)
            self.assertIsNotNone(fsm.position)
            self.assertAlmostEqual(fsm.position.hard_sl_price, 3761.40, places=2)

            # 3. Price drops further -> lowest_price & trailing_stop_price ratchet down in RAM
            await fsm.handle_tick(TickEvent("XAUUSD", 3758.50, 3758.80, 3758.50, 2.0, "SELL", 2500))
            self.assertAlmostEqual(fsm.position.lowest_price, 3758.50, places=2)
            self.assertAlmostEqual(fsm.position.trailing_stop_price, 3758.90, places=2)

            # 4. Bounce hits trailing_stop_price (>= 3758.90) -> EXITING -> COOLDOWN
            await fsm.handle_tick(TickEvent("XAUUSD", 3758.95, 3759.25, 3758.95, 2.0, "BUY", 2700))
            self.assertEqual(fsm.state, BotState.COOLDOWN)
            self.assertIsNone(fsm.position)
            self.assertEqual(fsm.total_trades, 1)
            self.assertIn("TRAILING_STOP_HIT", fsm.last_report.exit_reason)

            # 5. Wait out cooldown -> returns to SCANNING, then test MICRO_REVERSAL exit
            await asyncio.sleep(0.25)
            self.assertEqual(fsm.state, BotState.SCANNING)

            await fsm.handle_tick(TickEvent("XAUUSD", 3760.0, 3760.30, 3760.0, 2.0, "SELL", 4000))
            await fsm.handle_tick(TickEvent("XAUUSD", 3759.30, 3759.60, 3759.30, 3.0, "SELL", 4200))
            self.assertEqual(fsm.state, BotState.TRACKING)

            # 3 consecutive buy upticks (still below trailing_stop 3759.70!) trigger MICRO_REVERSAL
            await fsm.handle_tick(TickEvent("XAUUSD", 3759.35, 3759.65, 3759.35, 1.0, "BUY", 4300))
            await fsm.handle_tick(TickEvent("XAUUSD", 3759.40, 3759.70, 3759.40, 1.0, "BUY", 4400))
            await fsm.handle_tick(TickEvent("XAUUSD", 3759.45, 3759.75, 3759.45, 1.0, "BUY", 4500))
            self.assertEqual(fsm.state, BotState.COOLDOWN)
            self.assertEqual(fsm.total_trades, 2)
            self.assertIn("MICRO_REVERSAL", fsm.last_report.exit_reason)

        asyncio.run(_scenario())
        for st in ("ENTERING", "TRACKING", "EXITING", "COOLDOWN", "SCANNING"):
            self.assertIn(st, states_seen)

    def test_ws_payload_normalization_and_endpoint(self) -> None:
        mt5_tick = parse_tick_message(
            '{"symbol":"XAUUSD","bid":3760.1,"ask":3760.4,"volume":2,"side":"SELL","timestamp_ms":12345}',
            "XAUUSD",
        )
        self.assertEqual(mt5_tick.side, "SELL")
        self.assertAlmostEqual(mt5_tick.spread, 0.30, places=2)

        bin_tick = parse_tick_message(
            '{"data":{"s":"BTCUSDT","b":"90000.0","a":"90001.5","q":"0.5","m":false,"E":99999}}',
            "BTCUSDT",
        )
        self.assertEqual(bin_tick.side, "BUY")
        self.assertEqual(bin_tick.symbol, "BTCUSDT")

    def test_period_recaps_and_calendar_wib(self) -> None:
        trades = [
            ClosedTradeRecord(
                ticket=1, order_id=1, symbol="XAUUSD", side="BUY", volume=0.1, price=3700.0,
                profit=300000.0, swap=0.0, commission=0.0, net_pnl=300000.0,
                time_utc="2026-12-04T18:00:00+00:00",  # 2026-12-05 01:00 WIB!
            ),
            ClosedTradeRecord(
                ticket=2, order_id=2, symbol="XAUUSD", side="SELL", volume=0.1, price=3705.0,
                profit=-100000.0, swap=0.0, commission=0.0, net_pnl=-100000.0,
                time_utc="2026-12-03T10:00:00+00:00",  # 2026-12-03 17:00 WIB
            ),
        ]
        now_utc = datetime(2026, 12, 4, 20, 0, 0, tzinfo=timezone.utc)  # 2026-12-05 03:00 WIB
        recap = build_period_recaps_and_calendar(
            trades, tz_offset_hours=7, month_str="2026-12", now_utc=now_utc
        )
        self.assertEqual(recap["today_date"], "2026-12-05")
        self.assertEqual(recap["daily"]["net_pnl"], 300000.0)
        self.assertEqual(recap["weekly"]["net_pnl"], 200000.0)
        self.assertEqual(recap["monthly"]["net_pnl"], 200000.0)
        self.assertEqual(recap["calendar"]["days"]["2026-12-05"]["wins"], 1)
        self.assertEqual(recap["calendar"]["days"]["2026-12-03"]["losses"], 1)

    def test_historical_backtester_and_recap_integration(self) -> None:
        from backtester import HistoricalBacktester
        from fastapi.testclient import TestClient
        from web_app import create_app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "bt.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
                web_dashboard_token="",
                account_tz_offset_hours=7,
                session_start_utc=0,
                session_end_utc=23,
                trade_cooldown_seconds=60,
            )
            settings.ensure_dirs()
            storage = BotStorage(settings.db_path)

            # Build deterministic historical H1/M5/M1 waves across 2026-12-02 .. 2026-12-03 UTC
            t_start = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp())
            t_end = int(datetime(2026, 12, 3, 23, 59, tzinfo=timezone.utc).timestamp())

            def _gen(step_sec: int) -> list[dict[str, float | int]]:
                out = []
                px = 3700.0
                for idx, ts in enumerate(range(t_start, t_end, step_sec)):
                    # Periodic oscillations producing swings, FVGs, EMAs & rapid drops
                    phase = idx % 14
                    move = 0.45 if phase < 8 else -0.75
                    o = px
                    c = round(o + move, 2)
                    h = round(max(o, c) + 0.55, 2)
                    l = round(min(o, c) - 0.55, 2)
                    out.append({
                        "time": ts,
                        "open": o,
                        "high": h,
                        "low": l,
                        "close": c,
                        "tick_volume": 40 if move < 0 else 10,
                        "spread": 30,
                    })
                    px = c
                return out

            idr_spec = SymbolSpec("XAUUSD", 2, 0.01, 0.01, 18400.0, 0.01, 100.0, 0.01, 2, 0)
            bundle = {
                "spec": idr_spec,
                "currency": "IDR",
                "initial_equity": 300_000_000.0,
                "h1_rates": _gen(3600),
                "m5_rates": _gen(300),
                "m1_rates": _gen(60),
            }
            bt = HistoricalBacktester(settings, storage)
            df = datetime(2026, 12, 2, 0, 0, tzinfo=timezone.utc)
            dt = datetime(2026, 12, 3, 23, 59, tzinfo=timezone.utc)

            res_mc = bt.run(
                date_from_utc=df,
                date_to_utc=dt,
                mode="multi_category",
                spread_points=30,
                rates_bundle=bundle,
            )
            self.assertEqual(res_mc["currency"], "IDR")
            self.assertGreater(res_mc["total_trades"], 0)

            res_fsm = bt.run(
                date_from_utc=df,
                date_to_utc=dt,
                mode="fsm",
                spread_points=30,
                rates_bundle=bundle,
            )
            self.assertEqual(res_fsm["mode"], "fsm")
            self.assertGreater(res_fsm["total_trades"], 0)

            res_pa = bt.run(
                date_from_utc=df,
                date_to_utc=dt,
                mode="selected",
                categories=["price_action"],
                spread_points=30,
                rates_bundle=bundle,
            )
            self.assertEqual(res_pa["mode"], "price_action")
            self.assertEqual(res_pa["params"]["categories"], ["price_action"])
            self.assertGreater(res_pa["total_trades"], 0)
            for s_item in res_pa["trades_sample"]:
                self.assertEqual(s_item["strategy_category"], "price_action")

            # Verify recap API with source filtering (backtest vs live) using offline fallback
            class _FailBridge:
                def __init__(self, _cfg):
                    pass
                def connect(self):
                    raise RuntimeError("Market closed")
                def shutdown(self):
                    pass

            client = TestClient(create_app(settings, bridge_factory=_FailBridge))
            rec_bt = client.get("/api/pnl/recap?month=2026-12&source=backtest").json()
            self.assertEqual(rec_bt["currency"], "IDR")
            self.assertEqual(rec_bt["source"], "backtest")
            self.assertGreater(rec_bt["backtest_trade_count"], 0)
            self.assertEqual(rec_bt["live_trade_count"], 0)
            self.assertGreater(rec_bt["calendar"]["summary"]["total_trades"], 0)

            rec_live = client.get("/api/pnl/recap?month=2026-12&source=live").json()
            self.assertEqual(rec_live["calendar"]["summary"]["total_trades"], 0)

            clr = client.delete("/api/backtest/clear").json()
            self.assertTrue(clr["ok"])
            self.assertGreater(clr["deleted_trades"], 0)
            self.assertEqual(len(storage.get_backtest_trades()), 0)

    def test_strict_execution_rules_category_and_evaluator(self) -> None:
        from skill_manager import SkillManager
        from strategies import evaluate_strict_execution_rules

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "strict.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
            )
            mgr = SkillManager(settings)
            cat = mgr.get_category("strict_execution_rules")
            self.assertEqual(cat["name"], "STRICT EXECUTION RULES")
            self.assertTrue(cat["enabled"])
            self.assertTrue(cat["use_in_conservative"])
            self.assertTrue(cat["use_in_aggressive"])

            # Step 1 H4: steady bullish HH/HL trend with clear multi-bar swings
            h4_rates = []
            px = 3680.0
            for idx in range(60):
                phase = idx % 10
                delta = 1.1 if phase < 6 else -0.95
                o = round(px, 2)
                c = round(o + delta, 2)
                h4_rates.append({
                    "time": 1_700_000_000 + idx * 14400,
                    "open": o,
                    "high": round(max(o, c) + 1.4, 2),
                    "low": round(min(o, c) - 1.4, 2),
                    "close": c,
                    "tick_volume": 100,
                })
                px = c

            # Step 2 H1: upward trend with a fresh Bullish Demand OB around idx=42 (low=3698.0..high=3700.0)
            h1_rates = []
            for idx in range(55):
                t = 1_700_500_000 + idx * 3600
                if idx < 40:
                    base = 3680.0 + idx * 0.45
                    h1_rates.append({"time": t, "open": base, "high": base + 0.8, "low": base - 0.6, "close": base + 0.4, "tick_volume": 50})
                elif idx == 40:
                    # Bearish Demand OB candle: [3698.0, 3700.0]
                    h1_rates.append({"time": t, "open": 3699.8, "high": 3700.0, "low": 3698.0, "close": 3698.4, "tick_volume": 60})
                elif idx == 41:
                    # Impulsive break above ob_hi (3700.0)
                    h1_rates.append({"time": t, "open": 3698.5, "high": 3705.5, "low": 3698.4, "close": 3705.0, "tick_volume": 120})
                elif idx < 53:
                    # Rally stays completely above 3700.5 (OB stays FRESH!)
                    base = 3705.0 + (idx - 41) * 1.1
                    h1_rates.append({"time": t, "open": base, "high": base + 1.2, "low": max(3701.0, base - 0.5), "close": base + 0.8, "tick_volume": 70})
                else:
                    # Price gently dips back toward 3699.5 (entering fresh H1 POI)
                    h1_rates.append({"time": t, "open": 3703.0, "high": 3703.5, "low": 3699.2, "close": 3699.5, "tick_volume": 80})

            # Step 3 M15: Sweep below prior minor swing low (3699.0) + Bullish Pin Bar with high volume + R:R >= 1:2
            m15_rates = []
            for idx in range(30):
                t = 1_700_680_000 + idx * 900
                if idx < 26:
                    # Ranges safely above 3699.2 so minor swing low ~3699.2
                    lo = 3699.2 if idx == 18 else 3700.2 + (idx % 3) * 0.4
                    m15_rates.append({"time": t, "open": lo + 0.8, "high": lo + 1.4, "low": lo, "close": lo + 0.5, "tick_volume": 20})
                elif idx == 26:
                    # Candle -4: minor low setup
                    m15_rates.append({"time": t, "open": 3700.5, "high": 3700.8, "low": 3699.4, "close": 3699.6, "tick_volume": 25})
                elif idx == 27:
                    # prev_closed (-3): bearish push
                    m15_rates.append({"time": t, "open": 3699.7, "high": 3700.0, "low": 3699.2, "close": 3699.3, "tick_volume": 28})
                elif idx == 28:
                    # last_closed (-2): Liquidity Sweep (low 3698.3 < 3699.2, close 3699.6 > 3699.2)
                    # AND Bullish Pin Bar (lower wick = 3699.35 - 3698.3 = 1.05 >= 2x body 0.25) w/ high vol (90 > avg 20)
                    m15_rates.append({"time": t, "open": 3699.35, "high": 3699.7, "low": 3698.3, "close": 3699.6, "tick_volume": 95})
                else:
                    # forming bar (-1) inside H1 OB [3698.0, 3700.0]
                    m15_rates.append({"time": t, "open": 3699.6, "high": 3699.9, "low": 3699.3, "close": 3699.7, "tick_volume": 15})

            trig = evaluate_strict_execution_rules(
                cat=cat,
                h4_rates=h4_rates,
                h1_rates=h1_rates,
                m15_rates=m15_rates,
                bid=3699.65,
                ask=3699.95,
                point=0.01,
                used_zone_ids=set(),
            )
            self.assertIsNotNone(trig)
            self.assertEqual(trig.category_id, "strict_execution_rules")
            self.assertEqual(trig.side, "BUY")
            self.assertIsNotNone(trig.sl_distance_override)
            self.assertIsNotNone(trig.tp_distance_override)
            self.assertGreaterEqual(trig.tp_distance_override / trig.sl_distance_override, 2.0)

            # Choppy H4 market (price cutting EMA200 back and forth) must return None (WAIT)
            choppy_h4 = []
            for idx in range(60):
                c = 3702.0 if idx % 2 == 0 else 3698.0
                o = 3699.0 if idx % 2 == 0 else 3701.0
                choppy_h4.append({"time": 1_700_000_000 + idx * 14400, "open": o, "high": max(o, c) + 0.5, "low": min(o, c) - 0.5, "close": c, "tick_volume": 50})
            blocked = evaluate_strict_execution_rules(
                cat=cat,
                h4_rates=choppy_h4,
                h1_rates=h1_rates,
                m15_rates=m15_rates,
                bid=3699.65,
                ask=3699.95,
                point=0.01,
                used_zone_ids=set(),
            )
            self.assertIsNone(blocked)

    def test_agent_hub_chat_self_learning_and_skill_winrate(self) -> None:
        from fastapi.testclient import TestClient
        from skill_manager import SkillManager
        from web_app import create_app

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "agents.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
                web_dashboard_token="",
                gemini_api_key="",
                account_tz_offset_hours=7,
            )
            settings.ensure_dirs()
            storage = BotStorage(settings.db_path)

            # Seed 3 SMC scalp trades today: 2 rapid SL_HIT (OB fakeout sweep) + 1 TP_HIT
            now_iso = datetime.now(timezone.utc).isoformat()
            for ticket, pnl, reason, hold in [
                (7001, -150000.0, "SL_HIT", 45.0),
                (7002, -140000.0, "SL_HIT", 60.0),
                (7003, 300000.0, "TP_HIT", 110.0),
            ]:
                storage.record_scalp_open(
                    ticket=ticket,
                    zone_id=f"OB_{ticket}",
                    strategy_category="smc",
                    side="BUY",
                    volume=0.1,
                    entry_price=3700.0,
                    initial_sl=3698.0,
                    tp=3704.0,
                    opened_at_utc=now_iso,
                )
                storage.record_scalp_close(
                    ticket=ticket,
                    close_price=3698.0 if pnl < 0 else 3704.0,
                    net_pnl=pnl,
                    hold_seconds=hold,
                    exit_reason=reason,
                )

            perf = storage.get_skill_performance(tz_offset_hours=7)
            self.assertEqual(perf["smc"]["total_trades"], 3)
            self.assertEqual(perf["smc"]["daily_trades"], 3)
            self.assertAlmostEqual(perf["smc"]["daily_win_rate_pct"], 33.3, places=1)
            self.assertAlmostEqual(perf["smc"]["total_win_rate_pct"], 33.3, places=1)

            class _OfflineBridge:
                def __init__(self, _cfg):
                    pass
                def connect(self):
                    raise RuntimeError("Offline test")
                def shutdown(self):
                    pass

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))

            # Verify redesigned 4-tab HTML renders cleanly
            html = client.get("/").text
            for tid in ("tab-dashboard", "tab-skill", "tab-tradelog", "tab-agent", "market-canvas"):
                self.assertIn(tid, html)

            # Roster lists all 5 core agents (including Master Agent CEO)
            agents_res = client.get("/api/agents")
            self.assertEqual(agents_res.status_code, 200)
            a_ids = {a["id"] for a in agents_res.json()["agents"]}
            self.assertEqual(
                a_ids,
                {"master_agent", "news_research", "technical_analyst", "execution_risk", "development"},
            )

            # Trigger autonomous self-learning -> detects OB_FAKEOUT_SWEEP and adapts smc.md + params
            learn_res = client.post("/api/actions/self-learn", json={"auto_apply": True})
            self.assertEqual(learn_res.status_code, 200, learn_res.text)
            lbody = learn_res.json()["learning"]
            self.assertGreaterEqual(lbody["lessons_created"], 1)
            self.assertGreaterEqual(lbody["skills_adapted"], 1)
            self.assertTrue(any(x["pattern_type"] == "OB_FAKEOUT_SWEEP" for x in lbody["lessons"]))

            smc_cat = SkillManager(settings).get_category("smc")
            self.assertIn("Auto-Learned Market Lessons", smc_cat["markdown"])
            self.assertTrue(smc_cat["params"]["require_ob_fvg_overlap"])

            # Interactive chat with Development Agent reporting an OB trap
            chat_res = client.post(
                "/api/agents/development/chat",
                json={"message": "Tadi harga masuk OB tapi ternyata tipuan dan menyapu stoploss, adaptasikan ke skill SMC"},
            )
            self.assertEqual(chat_res.status_code, 200, chat_res.text)
            self.assertTrue(chat_res.json()["ok"])
            self.assertIn("lesson_saved", chat_res.json()["meta"])

            hist = client.get("/api/agents/development/messages").json()["messages"]
            self.assertEqual(len(hist), 2)
            self.assertEqual(hist[0]["role"], "user")
            self.assertEqual(hist[1]["role"], "assistant")

            # Chat with Technical Analyst Agent & clear chat
            ta_chat = client.post("/api/agents/technical_analyst/chat", json={"message": "Bagaimana bias market?"})
            self.assertEqual(ta_chat.status_code, 200)
            self.assertEqual(client.delete("/api/agents/technical_analyst/messages").json()["deleted"], 2)


class RPyCMT5BridgeTests(unittest.TestCase):
    def test_rpyc_mt5_client_bridge_offline_mock(self):
        import sys
        from types import SimpleNamespace
        from unittest.mock import patch

        sent_orders: list[dict] = []

        fake_rates = _RemoteRatesList([
            {
                "time": 1764800000 + i * 300,
                "open": 2650.0 + i * 0.2,
                "high": 2650.5 + i * 0.2,
                "low": 2649.8 + i * 0.2,
                "close": 2650.3 + i * 0.2,
                "tick_volume": 120 + i,
                "spread": 18,
            }
            for i in range(10)
        ])

        fake_mt5 = SimpleNamespace(
            TIMEFRAME_H4=16388,
            TIMEFRAME_H1=16385,
            TIMEFRAME_M15=15,
            TIMEFRAME_M5=5,
            TIMEFRAME_M1=1,
            POSITION_TYPE_BUY=0,
            ACCOUNT_TRADE_MODE_DEMO=0,
            ORDER_TYPE_BUY=0,
            ORDER_TYPE_SELL=1,
            ORDER_FILLING_IOC=1,
            ORDER_FILLING_FOK=0,
            ORDER_FILLING_RETURN=2,
            TRADE_ACTION_DEAL=1,
            TRADE_ACTION_SLTP=6,
            ORDER_TIME_GTC=0,
            TRADE_RETCODE_DONE=10009,
            DEAL_ENTRY_OUT=1,
            initialize=lambda **kwargs: True,
            shutdown=lambda: None,
            last_error=lambda: (1, "Success"),
            account_info=lambda: SimpleNamespace(
                login=12345678,
                server="HFMarketsGlobal-Demo4",
                currency="USD",
                leverage=500,
                balance=10000.0,
                equity=10025.5,
                margin=150.0,
                margin_free=9875.5,
                profit=25.5,
                trade_mode=0,
            ),
            terminal_info=lambda: SimpleNamespace(trade_allowed=True, connected=True),
            symbol_info=lambda sym: SimpleNamespace(
                name="XAUUSD",
                visible=True,
                digits=2,
                point=0.01,
                trade_tick_size=0.01,
                trade_tick_value=1.0,
                volume_min=0.01,
                volume_max=100.0,
                volume_step=0.01,
                filling_mode=2,
                trade_stops_level=10,
            ),
            symbol_select=lambda sym, enable: True,
            symbols_get=lambda: [SimpleNamespace(name="XAUUSD"), SimpleNamespace(name="EURUSD")],
            symbol_info_tick=lambda sym: SimpleNamespace(
                time=1764803000,
                time_msc=1764803000123,
                bid=2652.10,
                ask=2652.35,
            ),
            copy_rates_from_pos=lambda sym, tf, pos, count: fake_rates[-count:],
            copy_rates_range=lambda sym, tf, df, dt: fake_rates,
            positions_get=lambda **kwargs: [
                SimpleNamespace(
                    ticket=777001,
                    symbol="XAUUSD",
                    type=0,
                    volume=0.02,
                    price_open=2650.0,
                    price_current=2652.1,
                    sl=2645.0,
                    tp=2660.0,
                    profit=4.2,
                    swap=0.0,
                    magic=20261204,
                    time=1764800100,
                    comment="test-pos",
                )
            ],
            history_deals_get=lambda df, dt: [],
            order_send=lambda req: sent_orders.append(req)
            or SimpleNamespace(
                retcode=10009,
                order=888002,
                price=req["price"],
                comment="Request executed",
            ),
        )
        # Preserve `.dtype.names` on slice returned by fake_rates[-count:]
        fake_mt5.copy_rates_from_pos = (
            lambda sym, tf, pos, count: _RemoteRatesList(fake_rates[-count:])
        )

        connect_calls = 0

        class FakeRPyCConn:
            def __init__(self) -> None:
                self._config: dict = {}
                self.namespace: dict = {}
                self.closed = False
                self.ping_count = 0

            def execute(self, code: str) -> None:
                exec(compile(code, "<rpyc-test>", "exec"), self.namespace)

            def ping(self) -> None:
                self.ping_count += 1
                if self.ping_count == 2:
                    raise ConnectionError("simulated transient socket drop")

            def close(self) -> None:
                self.closed = True

        def fake_connect(host: str, port: int):
            nonlocal connect_calls
            connect_calls += 1
            self.assertEqual(host, "mt5")
            self.assertEqual(port, 8001)
            return FakeRPyCConn()

        fake_rpyc = SimpleNamespace(classic=SimpleNamespace(connect=fake_connect))

        with patch.dict(sys.modules, {"MetaTrader5": fake_mt5}), patch.object(
            mt5_bridge, "rpyc", fake_rpyc
        ):
            settings = Settings(
                mt5_rpyc_host="mt5",
                mt5_rpyc_port=8001,
                mt5_magic=20261204,
                demo_only=True,
                dry_run=False,
                mt5_symbol="XAUUSD",
            )
            bridge = MT5Bridge(settings)
            self.assertIsInstance(bridge.client, _RPyCMT5Client)

            bridge.connect()
            self.assertTrue(bridge._connected)
            acct = bridge.get_account_info()
            self.assertEqual(acct["login"], 12345678)
            self.assertAlmostEqual(acct["equity"], 10025.5)

            spec = bridge.get_symbol_spec()
            self.assertEqual(spec.name, "XAUUSD")
            self.assertEqual(spec.digits, 2)

            candles = bridge.get_rates("M5", bars=10)
            self.assertEqual(len(candles), 10)
            self.assertAlmostEqual(candles[-1]["close"], fake_rates[-1]["close"])

            # Next call hits ping_count == 2 -> auto-reconnects seamlessly
            ranged = bridge.get_rates_range(
                "M5",
                datetime.fromtimestamp(1764800000, tz=timezone.utc),
                datetime.fromtimestamp(1764803000, tz=timezone.utc),
            )
            self.assertEqual(len(ranged), 10)
            self.assertGreaterEqual(connect_calls, 2)

            positions = bridge.get_open_positions(magic_only=True)
            self.assertEqual(len(positions), 1)
            self.assertEqual(positions[0]["ticket"], 777001)

            res = bridge.send_market_order(
                action="BUY",
                lot_size=0.02,
                stop_loss=2647.0,
                take_profit=2660.0,
                comment="rpyc-test",
            )
            self.assertTrue(res.executed)
            self.assertEqual(res.ticket, 888002)
            self.assertEqual(len(sent_orders), 1)
            self.assertEqual(sent_orders[0]["symbol"], "XAUUSD")


if __name__ == "__main__":
    unittest.main()
