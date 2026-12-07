"""End-to-end tests for the Multi-Agent Ecosystem: Cost Governor, AgentReport, GM Scoring, Situational Hold, and Web Pages."""

from __future__ import annotations

import dataclasses
import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from fastapi.testclient import TestClient

from agents.analyst_agent import MarketAnalystAgent
from agents.master_agent import MasterAgent, MasterLLMVerdict
from agents.news_agent import deterministic_news_from_feeds
from agents.risk_agent import MoneyManagementAgent
from agents.team_protocol import (
    AgentReport,
    build_technical_report,
    compute_situational_sl_tp_hold,
    evaluate_skill_board,
    news_to_report,
)
from config import Settings
from cost_governor import (
    LEVEL_NORMAL,
    LEVEL_SAVING,
    LEVEL_STOP,
    PRIORITY_DECISION,
    PRIORITY_ROUTINE,
    PRIORITY_USER,
    CostGovernor,
    install_usage_sink,
)
from gemini_client import GeminiStructuredClient, _report_usage, llm_agent
from models import (
    CandleSummary,
    ExecutionResult,
    MarketSnapshot,
    NewsAssessment,
    PnLSnapshot,
    TradeSignal,
)
from mt5_bridge import SymbolSpec
from orchestrator import TradingOrchestrator
from storage import BotStorage
from web_app import create_app


def _make_settings(root: Path, *, gemini_api_key: str = "") -> Settings:
    web_dir = Path(__file__).resolve().parent.parent / "web"
    settings = Settings(
        gemini_api_key=gemini_api_key,
        dry_run=False,
        session_start_utc=0,
        session_end_utc=24,
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "eco_test.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=web_dir,
    )
    settings.ensure_dirs()
    settings.active_skill_path.write_text("# Active Skill\n", encoding="utf-8")
    return settings


def _make_rates(n: int = 40, start: float = 2650.0, step: float = 0.2) -> list[dict]:
    t0 = 1764800000
    out = []
    for i in range(n):
        o = start + i * step
        c = o + step * 0.7
        out.append({"time": t0 + i * 60, "open": o, "high": max(o, c) + 0.4, "low": min(o, c) - 0.4, "close": c})
    return out


def _make_snapshot(
    bid: float = 2660.0,
    ask: float = 2660.20,
    spread_points: int = 20,
    h1_label: str = "BULLISH",
    m5_label: str = "BEARISH",
    m1_label: str = "NEUTRAL",
    atr_m5: float = 2.5,
) -> MarketSnapshot:
    base = CandleSummary(
        timeframe="H1",
        last_close=bid,
        last_open=bid - 0.5,
        last_high=bid + 1.0,
        last_low=bid - 1.0,
        ema_fast=bid - 0.5,
        ema_slow=bid - 2.0,
        ema_trend=bid - 5.0,
        rsi_14=55.0,
        atr_14=atr_m5,
        swing_high=bid + 4.0,
        swing_low=bid - 4.0,
        trend_label=h1_label,  # type: ignore[arg-type]
    )
    return MarketSnapshot(
        symbol="XAUUSD",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        bid=bid,
        ask=ask,
        spread_points=spread_points,
        point=0.01,
        digits=2,
        h1=base.model_copy(update={"recent_candles": _make_rates(20, start=bid - 10.0, step=0.5)}),
        m5=base.model_copy(update={"timeframe": "M5", "trend_label": m5_label, "ema_trend": None, "recent_candles": _make_rates(20, start=bid - 5.0, step=0.25)}),
        m1=base.model_copy(update={"timeframe": "M1", "trend_label": m1_label, "ema_trend": None, "recent_candles": _make_rates(20, start=bid - 3.0, step=0.15)}),
    )


def _spec() -> SymbolSpec:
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


class TestAgentEcosystem(unittest.TestCase):
    def test_cost_governor_tracks_tokens_and_enforces_profit_and_daily_cap(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root)
            storage = BotStorage(settings.db_path)
            install_usage_sink(storage)
            gov = CostGovernor(storage, tz_offset_hours=7)
            gov.save_settings({"daily_budget_usd": 1.0, "free_allowance_usd": 0.25, "max_cost_to_profit_pct": 20.0})

            # Save today's realized PnL = $1.00 -> 20% cap = $0.20 (< free_allowance $0.25)
            storage.save_pnl_snapshot(
                PnLSnapshot(
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    balance=1000.0,
                    equity=1001.0,
                    margin_free=950.0,
                    floating_pnl=0.0,
                    daily_realized_pnl=1.0,
                    daily_total_pnl=1.0,
                    daily_drawdown_pct=0.0,
                    open_positions_count=0,
                    total_closed_trades=1,
                    win_rate_pct=100.0,
                    profit_factor=2.0,
                    avg_win_usd=1.0,
                    avg_loss_usd=0.0,
                )
            )
            self.assertEqual(gov.status()["level"], LEVEL_NORMAL)
            self.assertTrue(gov.allow("technical_analyst", PRIORITY_ROUTINE)[0])

            # Record usage of $0.30 on gpt-4o -> exceeds free_allowance($0.25) and profit_cap($0.20) => HEMAT
            with llm_agent("technical_analyst", "scan"):
                _report_usage("gpt-4o", 40_000, 20_000, estimated=False)  # (40k*2.5 + 20k*10)/1M = $0.30

            st = gov.status()
            self.assertEqual(st["level"], LEVEL_SAVING)
            self.assertAlmostEqual(st["spent_usd"], 0.30, places=3)
            self.assertFalse(gov.allow("technical_analyst", PRIORITY_ROUTINE)[0])
            self.assertTrue(gov.allow("master_agent", PRIORITY_DECISION)[0])
            self.assertTrue(gov.allow("technical_analyst", PRIORITY_USER)[0])

            # Burn another $0.75 => total $1.05 >= daily_budget $1.00 => STOP
            with llm_agent("master_agent", "gm"):
                _report_usage("gpt-4o", 100_000, 50_000, estimated=False)
            self.assertEqual(gov.status()["level"], LEVEL_STOP)
            self.assertFalse(gov.allow("master_agent", PRIORITY_DECISION)[0])
            self.assertTrue(gov.allow("master_agent", PRIORITY_USER)[0])

    def test_divergent_tf_not_dead_end_risk_soft_flags_and_gm_committee(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root)
            storage = BotStorage(settings.db_path)
            risk_agent = MoneyManagementAgent(settings)
            master = MasterAgent(settings, storage, gemini=None)

            # Screenshot scenario: H1 BULLISH, M5 RANGING, M1 RANGING -> LLM said WAIT
            snap = _make_snapshot(h1_label="BULLISH", m5_label="RANGING", m1_label="RANGING", spread_points=32)
            # Make Risk tighter on spread (max=28 -> 32 is moderate 1.14x -> soft flag, not hard veto!)
            tight_settings = dataclasses.replace(settings, max_spread_points=28)
            risk_agent = MoneyManagementAgent(tight_settings)

            # Verify evaluate_skill_board runs without error across enabled skills, and test H1=BULLISH / M5=RANGING divergence
            snap = snap.model_copy(update={"m1": snap.m1.model_copy(update={"trend_label": "BULLISH"})})
            sb_live = evaluate_skill_board(tight_settings, snap, trading_mode="CONSERVATIVE")
            self.assertIn("votes", sb_live)
            sb = {"dominant_side": None, "net_consensus": 0.0, "triggered_strength": 0.0, "best_trigger": None, "triggers_count": 0, "votes": {}}
            llm_wait = TradeSignal(
                action="WAIT",
                confidence=0.4,
                setup_name="H1_Bullish_M5_Pullback",
                h1_bias="BULLISH",
                m5_structure="M5 pulling back / ranging",
                m1_trigger="M1 bullish bounce",
                reasoning="Timeframes not 100% aligned",
            )
            tech_rep, sig = build_technical_report(tight_settings, snap, sb, llm_signal=llm_wait)
            self.assertEqual(sig.action, "BUY")
            self.assertGreater(sig.confidence, 0.3)

            # Risk agent evaluates with soft flag on spread 32 > 28 (<= 1.5*28=42)
            news = NewsAssessment(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                risk_level="LOW",
                macro_bias="BULLISH",
                block_new_trades=False,
                sources_summary="USD data calm.",
            )
            pnl = PnLSnapshot(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                balance=5000.0,
                equity=5000.0,
                margin_free=4900.0,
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
            risk_rep, risk_dec = risk_agent.assess_proposal(
                signal=sig,
                snapshot=snap,
                spec=_spec(),
                account_equity=5000.0,
                open_positions=[],
                news=news,
                pnl=pnl,
                last_trade_time_utc=None,
            )
            self.assertTrue(risk_dec.approved)
            self.assertFalse(risk_rep.veto)
            self.assertTrue(any("Spread" in f for f in risk_rep.flags))

            # Clear strong setup -> GM executes deterministically (0 LLM calls) and logs minutes
            strong_tech = tech_rep.model_copy(update={"conviction": 0.90, "flag_penalties": 0.0, "rr_ratio": 2.5})
            clean_risk = risk_rep.model_copy(update={"flag_penalties": 0.0, "rr_ratio": 2.5})
            dec = master.convene_meeting(
                mode="CONSERVATIVE",
                side="BUY",
                tech_report=strong_tech,
                news_report=news_to_report(news),
                risk_report=clean_risk,
                skill_board={"net_consensus": 0.5},
            )
            self.assertEqual(dec.action, "EXECUTE")
            self.assertFalse(dec.used_llm)
            minutes = storage.get_agent_reports(agent_id="master_agent", limit=5)
            self.assertEqual(len(minutes), 1)
            self.assertEqual(minutes[0]["meeting_id"], dec.meeting_id)

            # Grey-zone setup calls GM LLM only when score is near threshold
            class _FakeGMLLM:
                def __init__(self) -> None:
                    self.calls = 0

                def generate_structured(self, **kwargs):
                    self.calls += 1
                    return MasterLLMVerdict(decision="REDUCE", lot_multiplier=0.5, rationale="Ragu M5, kecilkan lot")

            fake_llm = _FakeGMLLM()
            master_llm = MasterAgent(settings, storage, fake_llm)  # type: ignore[arg-type]
            grey_tech = AgentReport(agent_id="technical_analyst", stance="BUY", conviction=0.75, rr_ratio=1.35)
            grey_news = AgentReport(agent_id="news_research", stance="NEUTRAL", conviction=0.2)
            grey_risk = AgentReport(agent_id="execution_risk", stance="BUY", conviction=0.7, rr_ratio=1.35)
            grey_dec = master_llm.convene_meeting(
                mode="CONSERVATIVE",
                side="BUY",
                tech_report=grey_tech,
                news_report=grey_news,
                risk_report=grey_risk,
                skill_board={"net_consensus": 0.3},
            )
            self.assertEqual(fake_llm.calls, 1)
            self.assertTrue(grey_dec.used_llm)
            self.assertEqual(grey_dec.action, "REDUCE")
            self.assertEqual(grey_dec.lot_multiplier, 0.5)

    def test_situational_sl_tp_hold_and_event_skip_in_orchestrator(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root, gemini_api_key="dummy")
            orch = TradingOrchestrator(settings)
            master = MasterAgent(settings, orch.storage, None)
            exec_prof = master.execution_profile("CONSERVATIVE")

            snap = _make_snapshot(h1_label="BUY" if False else "BULLISH", m5_label="BULLISH", atr_m5=4.0)
            high_news = NewsAssessment(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                risk_level="HIGH",
                macro_bias="BULLISH",
                block_new_trades=False,
                sources_summary="FOMC minutes soon.",
            )
            sit_news = compute_situational_sl_tp_hold(
                side="BUY",
                entry_px=2660.20,
                base_sl=2656.20,
                base_tp=2671.00,
                point=0.01,
                digits=2,
                settings=settings,
                exec_prof=exec_prof,
                snapshot=snap,
                news=high_news,
                net_score=0.65,
                threshold=0.42,
            )
            self.assertLess(sit_news["time_stop_total_seconds"], exec_prof["time_stop_total_seconds"])
            self.assertLess(sit_news["be_trigger_points"], exec_prof["be_trigger_points"])
            self.assertGreaterEqual(sit_news["tp"] - 2660.20, exec_prof["min_tp_points"] * 0.01)

            low_news = high_news.model_copy(update={"risk_level": "LOW"})
            sit_calm = compute_situational_sl_tp_hold(
                side="BUY",
                entry_px=2660.20,
                base_sl=2656.20,
                base_tp=2671.00,
                point=0.01,
                digits=2,
                settings=settings,
                exec_prof=exec_prof,
                snapshot=snap,
                news=low_news,
                net_score=0.75,
                threshold=0.42,
            )
            self.assertGreater(sit_calm["time_stop_total_seconds"], exec_prof["time_stop_total_seconds"])

            # Verify event-based trigger cache skips idle second cycle when no trigger & context identical
            neutral_snap = _make_snapshot(h1_label="RANGING", m5_label="RANGING", m1_label="RANGING")

            class _IdleMT5:
                _connected = True

                def connect(self) -> None: pass
                def ensure_connected(self) -> None: pass
                def get_account_info(self) -> dict:
                    return {"balance": 5000.0, "equity": 5000.0, "margin_free": 4900.0, "margin": 0.0, "profit": 0.0}
                def get_open_positions(self, magic_only: bool = True, **kw): return []
                def get_closed_trades(self, **kw): return []
                def get_daily_realized_pnl(self, **kw): return 0.0
                def get_market_snapshot(self): return neutral_snap
                def get_symbol_spec(self): return _spec()

            orch.mt5 = _IdleMT5()  # type: ignore[assignment]
            orch.pnl_agent.mt5 = orch.mt5  # type: ignore[assignment]

            calls = {"count": 0}

            def _fake_analyze(*args, **kwargs):
                calls["count"] += 1
                return TradeSignal(
                    action="WAIT",
                    confidence=0.2,
                    setup_name="IDLE",
                    h1_bias="NEUTRAL",
                    m5_structure="NEUTRAL",
                    m1_trigger="NEUTRAL",
                    reasoning="Sideways.",
                )

            with (
                patch("agents.team_protocol.evaluate_skill_board", return_value={"triggers_count": 0, "votes": {}, "dominant_side": None, "net_consensus": 0.0}),
                patch("orchestrator.evaluate_skill_board", return_value={"triggers_count": 0, "votes": {}, "dominant_side": None, "net_consensus": 0.0}),
                patch.object(TradingOrchestrator, "_get_fresh_news", return_value=low_news),
                patch.object(MarketAnalystAgent, "run", side_effect=_fake_analyze),
            ):
                r1 = orch.run_trading_cycle(bypass_prefilter=False)
                r2 = orch.run_trading_cycle(bypass_prefilter=False)
            self.assertEqual(calls["count"], 1)
            self.assertFalse(r1["skipped"])
            self.assertTrue(r2["skipped"])

    def test_web_cost_api_agent_reports_and_pending_confirm(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _make_settings(root)

            class _ConfirmBridge:
                def __init__(self, _cfg) -> None: pass
                def connect(self) -> None: pass
                def shutdown(self) -> None: pass
                def send_market_order(self, action, lot_size, stop_loss, take_profit, comment=""):
                    return ExecutionResult(
                        executed=True, dry_run=False, ticket=77123, symbol="XAUUSD",
                        action=action, lot_size=lot_size, price=2660.5,
                        stop_loss=stop_loss, take_profit=take_profit,
                    )

            client = TestClient(create_app(settings, bridge_factory=_ConfirmBridge))
            home = client.get("/")
            self.assertEqual(home.status_code, 200)
            for marker in (
                "cost-modal",
                "agent-job-feed",
                "topbar-cost-btn",
                "tab-skill",
                "tab-agent",
                "lightweight-charts",
                "tv-chart-box",
                "lyr-cp",
                "lyr-cs",
                "lyr-rbr",
                "chart-skill-summary",
            ):
                self.assertIn(marker, home.text)

            # Test /api/chart skill overlays endpoint
            class _ChartBridge:
                def __init__(self, _cfg) -> None: pass
                def connect(self) -> None: pass
                def shutdown(self) -> None: pass
                def get_symbol_spec(self): return _spec()
                def get_tick(self, spec=None): return {"bid": 2665.0, "ask": 2665.2, "spread_points": 20}
                def get_rates(self, tf: str, bars: int = 90): return _make_rates(bars, start=2640.0, step=0.25)
                def get_open_positions(self, magic_only: bool = False): return []

            chart_client = TestClient(create_app(settings, bridge_factory=_ChartBridge))
            ch = chart_client.get("/api/chart?tf=M5&bars=60")
            self.assertEqual(ch.status_code, 200)
            ch_json = ch.json()
            self.assertTrue(ch_json["connected"])
            self.assertIn("candlestick_patterns", ch_json)
            self.assertIn("chart_patterns", ch_json)
            self.assertIn("rbr_dbd", ch_json)
            self.assertIn("ema_fast_period", ch_json)

            c_get = client.get("/api/cost")
            self.assertEqual(c_get.status_code, 200)
            self.assertEqual(c_get.json()["settings"]["daily_budget_usd"], 2.0)

            c_put = client.put("/api/cost", json={"daily_budget_usd": 3.5, "max_cost_to_profit_pct": 15.0})
            self.assertEqual(c_put.status_code, 200)
            self.assertEqual(client.get("/api/cost").json()["settings"]["daily_budget_usd"], 3.5)

            reps = client.get("/api/agents/master_agent/reports")
            self.assertEqual(reps.status_code, 200)
            self.assertIn("meetings", reps.json())
            self.assertIn("cost_overview", reps.json())

            # Test deterministic_news_from_feeds helper
            dn = deterministic_news_from_feeds(datetime.now(timezone.utc), [], [])
            self.assertEqual(dn.risk_level, "LOW")
            self.assertFalse(dn.block_new_trades)


if __name__ == "__main__":
    unittest.main()
