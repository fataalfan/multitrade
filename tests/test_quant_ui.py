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

            # Fixed collapsible sidebar & ultra-compact MultiTrade company profile card
            self.assertIn("toggleSidebarCollapse()", html)
            self.assertIn("btn-sidebar-collapse", html)
            self.assertIn("sidebar-collapsed", html)
            self.assertIn("side-company-card", html)
            self.assertIn("AI-Driven Precision.", html)
            self.assertIn("Trader-Defined Control.", html)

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

    def test_realtime_ws_1s_pulse_cooldown_and_cache(self) -> None:
        from datetime import datetime, timedelta, timezone
        from mt5_bridge import SymbolSpec
        from storage import BotStorage

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "pulse.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
                trade_cooldown_seconds=25,
                session_start_utc=0,
                session_end_utc=24,
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active\n", encoding="utf-8")

            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("AGGRESSIVE")
            storage.touch_scheduler_heartbeat()
            # Record a scalp opened 10s ago and closed 5s ago -> ~20s cooldown remaining
            storage.record_scalp_open(
                ticket=9001,
                zone_id="z_test_1",
                strategy_category="smc",
                side="BUY",
                volume=0.05,
                entry_price=2650.0,
                initial_sl=2648.0,
                tp=2654.0,
            )
            conn = storage._connect()  # noqa: SLF001
            try:
                with conn:
                    closed_iso = (datetime.now(timezone.utc) - timedelta(seconds=5)).isoformat()
                    conn.execute(
                        "UPDATE scalp_trades SET status = 'CLOSED', closed_at_utc = ? WHERE ticket = 9001",
                        (closed_iso,),
                    )
            finally:
                conn.close()

            closed_calls = 0
            snapshot_calls = 0

            class _FastBridge:
                def __init__(self, _cfg: Any) -> None:
                    pass

                def connect(self) -> None:
                    pass

                def shutdown(self) -> None:
                    pass

                def get_account_info(self) -> dict[str, Any]:
                    return {
                        "login": 123456,
                        "server": "Demo",
                        "balance": 1000.0,
                        "equity": 1005.0,
                        "margin_free": 990.0,
                        "currency": "USD",
                        "account_type": "DEMO",
                        "is_demo": True,
                        "is_cent": False,
                        "algo_trading_enabled": True,
                        "symbol": "XAUUSD",
                    }

                def get_open_positions(self, **_kw) -> list[dict[str, Any]]:
                    return []

                def get_closed_trades(self, **_kw) -> list[Any]:
                    nonlocal closed_calls
                    closed_calls += 1
                    return []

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

                def get_tick(self, _spec: Any = None) -> dict[str, Any]:
                    return {"bid": 2651.25, "ask": 2651.45, "spread_points": 20, "time_msc": 1700000000100}

                def get_market_snapshot(self, **_kw) -> Any:
                    nonlocal snapshot_calls
                    snapshot_calls += 1
                    raise AssertionError("light /api/live-pulse should not call heavy get_market_snapshot")

            client = TestClient(create_app(settings, bridge_factory=_FastBridge))

            p1 = client.get("/api/live-pulse")
            self.assertEqual(p1.status_code, 200)
            b1 = p1.json()
            self.assertTrue(b1["cooldown"]["active"])
            self.assertEqual(b1["cooldown"]["total_seconds"], 25)
            self.assertGreater(b1["cooldown"]["remaining_seconds"], 0)
            self.assertLessEqual(b1["cooldown"]["remaining_seconds"], 22)
            self.assertTrue(any("Cooldown agresif aktif" in n for n in b1["readiness_notes"]))
            self.assertAlmostEqual(b1["mt5_live"]["market"]["bid"], 2651.25, places=2)
            self.assertEqual(closed_calls, 1)
            self.assertEqual(snapshot_calls, 0)

            # Second 1s pulse reuses cached closed_trades without extra RPyC deal-history scan
            p2 = client.get("/api/live-pulse")
            self.assertEqual(p2.status_code, 200)
            self.assertEqual(closed_calls, 1)
            self.assertEqual(snapshot_calls, 0)

            html = client.get("/").text
            for marker in (
                "connectTickStream",
                "/ws/ticks",
                "loadLivePulse",
                "/api/live-pulse",
                "_renderCooldownCountdown",
                "live-cooldown-pill",
                "tvCandleSeries.update",
                "setInterval(loadLivePulse, 1000)",
                "setInterval(_renderCooldownCountdown, 1000)",
                "mobile-bottom-nav",
                "toggleMobileDrawer",
                "grid-skill-split",
                "grid-agent-ws",
                "grid-agent-chat",
                "viewport-fit=cover",
                "<textarea id=\"agent-chat-input\"",
                "autoResizeAgentChatInput",
            ):
                self.assertIn(marker, html)
            self.assertNotIn('style="grid-template-columns: 0.95fr 1.45fr;', html)
            self.assertNotIn('style="grid-template-columns:1fr 1fr;gap:12px;', html)

    def test_statistics_panel_api_equity_curve_cashflow_buy_sell_and_skills(self) -> None:
        from datetime import datetime, timedelta, timezone
        from models import ClosedTradeRecord

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "stats.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active\n", encoding="utf-8")

            now = datetime.now(timezone.utc)
            sample_trades = [
                ClosedTradeRecord(
                    ticket=1, order_id=1, symbol="XAUUSD", side="BUY", volume=0.10, price=2650.0,
                    profit=120.0, swap=0.0, commission=0.0, net_pnl=120.0,
                    time_utc=(now - timedelta(hours=10)).isoformat(), comment="SMC_OB_1",
                ),
                ClosedTradeRecord(
                    ticket=2, order_id=2, symbol="XAUUSD", side="BUY", volume=0.10, price=2655.0,
                    profit=80.0, swap=0.0, commission=0.0, net_pnl=80.0,
                    time_utc=(now - timedelta(hours=7)).isoformat(), comment="SMC_FVG_2",
                ),
                ClosedTradeRecord(
                    ticket=3, order_id=3, symbol="XAUUSD", side="SELL", volume=0.05, price=2660.0,
                    profit=-50.0, swap=0.0, commission=0.0, net_pnl=-50.0,
                    time_utc=(now - timedelta(hours=4)).isoformat(), comment="SNR_ZONE_3",
                ),
                ClosedTradeRecord(
                    ticket=4, order_id=4, symbol="XAUUSD", side="SELL", volume=0.05, price=2652.0,
                    profit=40.0, swap=0.0, commission=0.0, net_pnl=40.0,
                    time_utc=(now - timedelta(hours=1)).isoformat(), comment="MOMENTUM_EMA_4",
                ),
            ]
            sample_ops = [
                {
                    "ticket": 901, "kind": "DEPOSIT", "deal_type": "BALANCE",
                    "amount": 1000.0, "abs_amount": 1000.0,
                    "time_utc": (now - timedelta(days=5)).isoformat(), "comment": "Initial deposit",
                },
                {
                    "ticket": 902, "kind": "WITHDRAWAL", "deal_type": "BALANCE",
                    "amount": -200.0, "abs_amount": 200.0,
                    "time_utc": (now - timedelta(days=1)).isoformat(), "comment": "Profit WD",
                },
            ]

            class _StatsBridge:
                def __init__(self, _cfg: Any) -> None:
                    pass

                def connect(self) -> None:
                    pass

                def shutdown(self) -> None:
                    pass

                def get_account_info(self) -> dict[str, Any]:
                    return {
                        "login": 777001, "server": "Demo", "balance": 1150.0, "equity": 1175.0,
                        "margin_free": 1100.0, "currency": "USD", "account_type": "DEMO",
                        "is_demo": True, "is_cent": False, "symbol": "XAUUSD",
                    }

                def get_open_positions(self, **_kw) -> list[dict[str, Any]]:
                    return [{"ticket": 55, "type": "BUY", "volume": 0.05, "profit": 25.0, "swap": 0.0}]

                def get_closed_trades(self, **_kw) -> list[ClosedTradeRecord]:
                    return list(sample_trades)

                def get_balance_operations(self, **_kw) -> list[dict[str, Any]]:
                    return list(sample_ops)

            client = TestClient(create_app(settings, bridge_factory=_StatsBridge))
            res = client.get("/api/statistics?range=30d")
            self.assertEqual(res.status_code, 200)
            body = res.json()

            self.assertTrue(body["connected"])
            self.assertEqual(body["summary"]["total_trades"], 4)
            self.assertAlmostEqual(body["summary"]["net_profit"], 190.0, places=2)
            self.assertAlmostEqual(body["summary"]["floating_pnl"], 25.0, places=2)
            self.assertAlmostEqual(body["summary"]["total_pnl_with_floating"], 215.0, places=2)
            self.assertAlmostEqual(body["summary"]["profit_factor"], 4.8, places=2)

            # Equity curve ends with LIVE point reflecting real-time equity
            curve = body["equity_curve"]
            self.assertGreaterEqual(len(curve), 3)
            self.assertEqual(curve[-1]["kind"], "LIVE")
            self.assertAlmostEqual(curve[-1]["equity"], 1175.0, places=2)

            # Deposit & WD bars
            cf = body["cashflow"]
            self.assertAlmostEqual(cf["total_deposit"], 1000.0, places=2)
            self.assertAlmostEqual(cf["total_withdrawal"], 200.0, places=2)
            self.assertAlmostEqual(cf["net_funding"], 800.0, places=2)
            self.assertAlmostEqual(cf["deposit_pct"], 83.3, places=1)
            self.assertAlmostEqual(cf["withdrawal_pct"], 16.7, places=1)

            # Win & Loss
            wl = body["win_loss"]
            self.assertEqual(wl["wins"], 3)
            self.assertEqual(wl["losses"], 1)
            self.assertAlmostEqual(wl["win_rate_pct"], 75.0, places=1)
            self.assertEqual(wl["max_win_streak"], 2)

            # Buy & Sell
            bs = body["buy_sell"]
            self.assertEqual(bs["buy"]["count"], 2)
            self.assertEqual(bs["sell"]["count"], 2)
            self.assertAlmostEqual(bs["buy"]["net_pnl"], 200.0, places=2)
            self.assertAlmostEqual(bs["sell"]["net_pnl"], -10.0, places=2)

            # Ranked skills (SMC most frequently used: 2 trades = 50%)
            skills = body["skills"]
            self.assertGreaterEqual(len(skills), 3)
            self.assertEqual(skills[0]["skill_id"], "smc")
            self.assertEqual(skills[0]["trades"], 2)
            self.assertAlmostEqual(skills[0]["usage_pct"], 50.0, places=1)

            # HTML contains Statistik tab & all real-time visual components
            html = client.get("/").text
            for marker in (
                'id="tab-stats"',
                'data-tab="stats"',
                "stats-equity-canvas",
                "st-bar-dep",
                "st-bar-wd",
                "st-bar-win",
                "st-bar-loss",
                "st-bar-buy",
                "st-bar-sell",
                "st-skill-bars",
                "loadStatistics",
                "_updateStatsLiveFromPulse",
                "drawEquityCurve",
            ):
                self.assertIn(marker, html)

    def test_restore_tab_after_let_declarations_and_mt5_timeout_resilience(self) -> None:
        import time
        from web_app import _read_mt5_live

        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        self.assertIn("AbortController", html)
        # restoreTab MUST execute after all module-level `let` declarations (prevents journalInFlight TDZ crash)
        pos_journal_let = html.find("let journalInFlight = false;")
        pos_restore_tab = html.find("(function restoreTab()")
        self.assertGreater(pos_journal_let, 0)
        self.assertGreater(pos_restore_tab, pos_journal_let)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "timeout.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
                gemini_api_key="",
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active\n", encoding="utf-8")

            class _HangingBridge:
                def __init__(self, _cfg: Any) -> None:
                    pass

                def connect(self) -> None:
                    time.sleep(2.5)

                def shutdown(self) -> None:
                    pass

            t0 = time.monotonic()
            res = _read_mt5_live(settings, _HangingBridge, timeout_sec=0.5)
            elapsed = time.monotonic() - t0
            self.assertFalse(res["connected"])
            self.assertIn("timeout", str(res["error"]).lower())
            self.assertLess(elapsed, 1.8)

    def test_single_flight_slot_prevents_zombie_pileup_on_stalled_mt5(self) -> None:
        import threading
        import time
        from web_app import _SingleFlightSlot, _read_mt5_live

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "sf.db",
                skills_dir=root / "skills",
                active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
                proposals_dir=root / "skills" / "proposals",
                backups_dir=root / "skills" / "backups",
                web_dir=Path(__file__).resolve().parent.parent / "web",
                gemini_api_key="",
            )
            settings.ensure_dirs()
            settings.active_skill_path.write_text("# Active\n", encoding="utf-8")

            calls = 0
            gate = threading.Event()

            class _SlowBridge:
                def __init__(self, _cfg: Any) -> None:
                    nonlocal calls
                    calls += 1

                def connect(self) -> None:
                    gate.wait(timeout=2.5)

                def shutdown(self) -> None:
                    pass

            slot = _SingleFlightSlot()
            r1 = _read_mt5_live(settings, _SlowBridge, light=True, flight_slot=slot, timeout_sec=0.5)
            self.assertFalse(r1["connected"])
            self.assertEqual(calls, 1)

            # Second caller while first flight already timed out MUST NOT spawn a 2nd MT5 bridge thread
            t1 = time.monotonic()
            r2 = _read_mt5_live(settings, _SlowBridge, light=True, flight_slot=slot, timeout_sec=5.0)
            elapsed2 = time.monotonic() - t1
            self.assertFalse(r2["connected"])
            self.assertIn("timeout", str(r2["error"]).lower())
            self.assertEqual(calls, 1)
            self.assertLess(elapsed2, 1.2)
            gate.set()


if __name__ == "__main__":
    unittest.main()
