"""Tests for Anti-Pucuk Decision Gatekeeper, 3-Stage FSM, 4-Layer MAX-Pooling, and Anti-Stacking."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agents.master_agent import MasterAgent, apply_master_update, merge_master_settings
from agents.risk_agent import MoneyManagementAgent
from config import Settings
from decision_gatekeeper import (
    DecisionGatekeeper,
    ExecutionStage,
    GateAction,
    GatekeeperConfig,
    MarketState,
    SkillSignal,
    anti_pucuk_gatekeeper,
    check_anti_stacking_guard,
    evaluate_non_overlapping_decision,
)
from models import ExecutionResult, NewsAssessment
from mt5_bridge import SymbolSpec
from scalping_engine import SMCScalpingEngine
from smc import StructureResult
from storage import BotStorage
from strategies import StrategyTrigger
from web_app import create_app


def _make_settings(root: Path, **overrides: Any) -> Settings:
    defaults: dict[str, Any] = dict(
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "gk_test.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=Path(__file__).resolve().parent.parent / "web",
        gemini_api_key="",
        dry_run=False,
        session_start_utc=0,
        session_end_utc=24,
        max_open_positions=4,
        allow_second_entry_only_if_be=False,
    )
    defaults.update(overrides)
    s = Settings(**defaults)
    s.ensure_dirs()
    s.active_skill_path.write_text("# Active\n", encoding="utf-8")
    return s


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


def _trending_bull_rates(n: int = 40, base_px: float = 3770.0) -> list[dict[str, Any]]:
    """Generate clean bullish structure with swings (HH/HL + BOS) and normal ATR ~ 1.20."""
    t0 = 1765000000
    pattern = [0.0, 0.7, 1.4, 2.2, 1.5, 0.9, 1.8, 2.7, 3.6, 2.8, 2.1, 3.1, 4.2, 5.0]
    rows: list[dict[str, Any]] = []
    for i in range(n):
        cycle = i // len(pattern)
        idx = i % len(pattern)
        c = base_px + cycle * 4.5 + pattern[idx]
        prev_c = rows[-1]["close"] if rows else c - 0.4
        o = float(prev_c)
        rows.append(
            {
                "time": t0 + i * 60,
                "open": round(o, 2),
                "high": round(max(o, c) + 0.35, 2),
                "low": round(min(o, c) - 0.35, 2),
                "close": round(c, 2),
                "tick_volume": 120,
            }
        )
    return rows


class TestDecisionGatekeeperAnd4Layer(unittest.TestCase):
    def test_anti_pucuk_overextension_and_exhaustion_convert_to_armed_retrace(self) -> None:
        cfg = GatekeeperConfig()
        # 1. Overextended BUY: |3786.0 - 3782.0| / 2.0 = 2.0x ATR > 1.35x -> PLACE_LIMIT_RETRACE
        s_ext = MarketState(
            direction="BUY",
            price=3786.0,
            ema21=3782.0,
            atr14=2.0,
            last_candle_body=1.0,
            swing_high_htf=3792.0,
            swing_low_htf=3775.0,
            dist_to_opposing_poi=8.0,
            htf_regime="TRENDING",
            sweep_confirmed=True,
            retrace_zone_price=3783.20,
            skill_score=0.84,
            atr14_m5=2.5,
        )
        act, reason, target = anti_pucuk_gatekeeper(s_ext, cfg)
        self.assertEqual(act, GateAction.PLACE_LIMIT_RETRACE)
        self.assertEqual(target, 3783.20)
        self.assertIn("2.00x", reason)

        # 2. Candle Exhaustion: body 4.2 > 1.8 * 2.0 (even if extension <= 1.35) -> PLACE_LIMIT_RETRACE
        s_exh = MarketState(
            direction="BUY",
            price=3783.5,
            ema21=3782.0,
            atr14=2.0,
            last_candle_body=4.2,
            swing_high_htf=3792.0,
            swing_low_htf=3775.0,
            dist_to_opposing_poi=8.0,
            htf_regime="TRENDING",
            sweep_confirmed=True,
            retrace_zone_price=3782.40,
            skill_score=0.84,
            atr14_m5=2.5,
        )
        act2, reason2, target2 = anti_pucuk_gatekeeper(s_exh, cfg)
        self.assertEqual(act2, GateAction.PLACE_LIMIT_RETRACE)
        self.assertEqual(target2, 3782.40)
        self.assertIn("Exhaustion", reason2)

    def test_adaptive_premium_discount_ranging_vs_trending_and_opposing_room(self) -> None:
        cfg = GatekeeperConfig()
        # RANGING: BUY above Equilibrium (3780+3790)/2 = 3785.0 -> VETO_PREMIUM_BUY
        s_rng_top = MarketState(
            direction="BUY",
            price=3786.5,
            ema21=3786.0,
            atr14=1.5,
            last_candle_body=0.8,
            swing_high_htf=3790.0,
            swing_low_htf=3780.0,
            dist_to_opposing_poi=6.0,
            htf_regime="RANGING",
            sweep_confirmed=True,
            retrace_zone_price=3783.0,
            skill_score=0.85,
            atr14_m5=2.0,
        )
        act_rng, rsn_rng, _ = anti_pucuk_gatekeeper(s_rng_top, cfg)
        self.assertEqual(act_rng, GateAction.REJECT)
        self.assertIn("VETO_PREMIUM_BUY", rsn_rng)

        # RANGING in Discount (3782.0 < 3785.0) WITHOUT liquidity sweep -> VETO_RANGING_NO_SWEEP
        s_no_sweep = MarketState(
            direction="BUY",
            price=3782.0,
            ema21=3782.3,
            atr14=1.5,
            last_candle_body=0.6,
            swing_high_htf=3790.0,
            swing_low_htf=3780.0,
            dist_to_opposing_poi=6.0,
            htf_regime="RANGING",
            sweep_confirmed=False,
            retrace_zone_price=3781.5,
            skill_score=0.85,
            atr14_m5=2.0,
        )
        act_ns, rsn_ns, _ = anti_pucuk_gatekeeper(s_no_sweep, cfg)
        self.assertEqual(act_ns, GateAction.REJECT)
        self.assertIn("VETO_RANGING_NO_SWEEP", rsn_ns)

        # TRENDING: Shallow pullback at 60% of dealing range (3786.0 in [3780, 3790]) near EMA21 -> APPROVED!
        s_trend_pullback = MarketState(
            direction="BUY",
            price=3786.0,
            ema21=3785.4,
            atr14=1.5,
            last_candle_body=0.7,
            swing_high_htf=3790.0,
            swing_low_htf=3780.0,
            dist_to_opposing_poi=6.0,
            htf_regime="TRENDING",
            sweep_confirmed=False,
            retrace_zone_price=3785.0,
            skill_score=0.82,
            atr14_m5=2.0,
        )
        act_tr, _, px_tr = anti_pucuk_gatekeeper(s_trend_pullback, cfg)
        self.assertEqual(act_tr, GateAction.MARKET_EXEC)
        self.assertEqual(px_tr, 3786.0)

        # Opposing Room too tight: dist 1.8 < 1.5 * ATR_M5 (2.0 => 3.0) -> VETO_OPPOSING_POI
        s_tight_opp = MarketState(
            direction="BUY",
            price=3783.0,
            ema21=3782.8,
            atr14=1.5,
            last_candle_body=0.6,
            swing_high_htf=3790.0,
            swing_low_htf=3780.0,
            dist_to_opposing_poi=1.8,
            htf_regime="TRENDING",
            sweep_confirmed=True,
            retrace_zone_price=3782.0,
            skill_score=0.85,
            atr14_m5=2.0,
        )
        act_opp, rsn_opp, _ = anti_pucuk_gatekeeper(s_tight_opp, cfg)
        self.assertEqual(act_opp, GateAction.REJECT)
        self.assertIn("VETO_OPPOSING_POI", rsn_opp)

    def test_4layer_max_pooling_conflict_veto_and_master_cluster_capping(self) -> None:
        # 1. Three duplicate TRIGGER skills must MAX-pool (0.86), NOT sum to 2.50, and must NOT pass without ZONE/BIAS
        dup_triggers = [
            SkillSignal("htf_structure", "HTF", "BIAS", "BUY", 0.90),
            SkillSignal("price_action", "PA", "TRIGGER", "BUY", 0.82),
            SkillSignal("candlestick_patterns", "Candle", "TRIGGER", "BUY", 0.86),
            SkillSignal("chart_patterns", "Pattern", "TRIGGER", "BUY", 0.84),
        ]
        no_zone = evaluate_non_overlapping_decision(dup_triggers, enabled_clusters={"BIAS", "ZONE", "TRIGGER"})
        self.assertFalse(no_zone.approved)
        self.assertEqual(no_zone.code, "WAIT_ZONE_POI")

        # 2. Intra-cluster conflict in TRIGGER (BUY 0.84 vs SELL 0.80 -> diff 0.04 < 0.25) -> VETO_CLUSTER_CONFLICT
        conflicted = dup_triggers + [
            SkillSignal("smc", "SMC", "ZONE", "BUY", 0.90),
            SkillSignal("candlestick_patterns_bear", "BearEngulf", "TRIGGER", "SELL", 0.80),
        ]
        res_conf = evaluate_non_overlapping_decision(conflicted, conflict_margin=0.25)
        self.assertFalse(res_conf.approved)
        self.assertEqual(res_conf.code, "VETO_CLUSTER_CONFLICT")

        # 3. Clean 3-layer alignment -> MAX-pooled score = 0.35*0.90 + 0.35*0.91 + 0.30*0.86 = 0.892 >= 0.70
        trig_smc = StrategyTrigger("smc", "SMC", "BUY", "Z_SMC_1", 3780.0, 3781.0, "SMC OB+FVG", 9)
        trig_pa = StrategyTrigger("price_action", "PA", "BUY", "Z_PA_1", 3780.4, 3781.2, "Pin Bar", 7)
        aligned = [
            SkillSignal("htf_structure", "HTF", "BIAS", "BUY", 0.90),
            SkillSignal("smc", "SMC", "ZONE", "BUY", 0.91, trigger=trig_smc),
            SkillSignal("snr", "SNR", "ZONE", "BUY", 0.85),  # capped by SMC 0.91!
            SkillSignal("price_action", "PA", "TRIGGER", "BUY", 0.82, trigger=trig_pa),
            SkillSignal("candlestick_patterns", "Candle", "TRIGGER", "BUY", 0.86),
        ]
        res_ok = evaluate_non_overlapping_decision(aligned, min_score=0.70)
        self.assertTrue(res_ok.approved)
        self.assertEqual(res_ok.direction, "BUY")
        self.assertAlmostEqual(res_ok.score, 0.892, places=2)
        assert res_ok.representative_trigger is not None
        # Structural zone_id comes from Layer-2 SMC, not ephemeral M1 PA timestamp!
        self.assertEqual(res_ok.representative_trigger.zone_id, "Z_SMC_1")

        # 4. MasterAgent.review_entry uses MAX-pooling per cluster so 3 BUY trigger skills (7+8+8) cannot beat SMC SELL (9)
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            settings = _make_settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            storage.save_master_settings_raw(
                apply_master_update(merge_master_settings(None), {"modes": {"AGGRESSIVE": {"enabled": True}}})
            )
            master = MasterAgent(settings, storage, gemini=None)
            verdict = master.review_entry(
                mode="AGGRESSIVE",
                side="BUY",
                confidence=0.85,
                h1_bias="BULLISH",
                m5_bias="BULLISH",
                spread_points=20,
                max_spread_points=45,
                news=NewsAssessment(
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    risk_level="LOW",
                    macro_bias="BULLISH",
                    block_new_trades=False,
                    sources_summary="calm",
                ),
                skill_votes={
                    "price_action": {"side": "BUY", "weight": 7},
                    "candlestick_patterns": {"side": "BUY", "weight": 8},
                    "chart_patterns": {"side": "BUY", "weight": 8},
                    "smc": {"side": "SELL", "weight": 9},
                },
                allow_llm=False,
            )
            assert verdict is not None
            # TRIGGER max = 8 vs ZONE opposed = 9 (>= 8 * 0.75) -> VETO!
            self.assertEqual(verdict.action, "VETO")

    def test_zone_touch_memory_ttl_and_armed_retrace_falling_knife_guard(self) -> None:
        now = datetime(2026, 12, 15, 14, 0, 0, tzinfo=timezone.utc)
        h1_clean = _trending_bull_rates(40, base_px=3770.0)
        base_m1 = _trending_bull_rates(38, base_px=3770.0)
        # Append 2 healthy M1 pullback bars back toward EMA21 (~3779.0) while H1 remains clean bullish
        t_last = int(base_m1[-1]["time"])
        rates = base_m1 + [
            {"time": t_last + 60, "open": 3780.8, "high": 3781.0, "low": 3779.0, "close": 3779.3, "tick_volume": 110},
            {"time": t_last + 120, "open": 3779.3, "high": 3779.8, "low": 3778.9, "close": 3779.5, "tick_volume": 115},
        ]
        h1_st = StructureResult("BULLISH", "BOS", 3785.0, 3776.0)
        m5_st = StructureResult("BULLISH", "BOS", 3785.0, 3777.0)
        gk = DecisionGatekeeper(GatekeeperConfig(retrace_ttl_bars=5, max_extension_atr=1.35))

        last_px = 3779.35
        zone_trig = StrategyTrigger(
            category_id="smc",
            category_name="Smart Money Concept (SMC)",
            side="BUY",
            zone_id="Z_TOUCH_1",
            sl_anchor_low=last_px - 1.50,
            sl_anchor_high=last_px + 0.10,
            reason="SMC M5 OB+FVG POI",
            weight=9,
        )

        # Tick 1 (t=0s): Layer 2 SMC Zone touched, but NO Layer 3 Trigger yet -> WAIT_RETRACE_OR_SWEEP
        d1 = gk.evaluate(
            now_utc=now,
            raw_triggers=[zone_trig],
            enabled_category_ids=["smc", "price_action"],
            h4_rates=h1_clean,
            h1_rates=h1_clean,
            m15_rates=h1_clean,
            m5_rates=rates,
            m1_rates=rates,
            h1_struct=h1_st,
            m5_struct=m5_st,
            bid=last_px - 0.10,
            ask=last_px + 0.10,
            prev_bid=last_px - 0.15,
            prev_ask=last_px + 0.05,
            point=0.01,
            digits=2,
            open_positions=(),
            used_zone_ids=set(),
        )
        self.assertEqual(d1.action, GateAction.WAIT_STATE)
        self.assertEqual(d1.stage, ExecutionStage.WAIT_RETRACE_OR_SWEEP)

        # Tick 2 (t=+90s): Price bounced slightly above zone so SMC no longer fires directly,
        # while Layer 3 Price Action Pin Bar closes -> ZoneTouchMemory bridges Layer 2 + Layer 3 -> MARKET_EXEC!
        pa_trig = StrategyTrigger(
            category_id="price_action",
            category_name="Price Action",
            side="BUY",
            zone_id="PA_PIN_BUY_99",
            sl_anchor_low=last_px - 0.80,
            sl_anchor_high=last_px + 0.50,
            reason="PA Bullish Pin Bar M1",
            weight=8,
        )
        d2 = gk.evaluate(
            now_utc=now + timedelta(seconds=90),
            raw_triggers=[pa_trig],
            enabled_category_ids=["smc", "price_action"],
            h4_rates=h1_clean,
            h1_rates=h1_clean,
            m15_rates=h1_clean,
            m5_rates=rates,
            m1_rates=rates,
            h1_struct=h1_st,
            m5_struct=m5_st,
            bid=last_px + 0.15,
            ask=last_px + 0.35,
            prev_bid=last_px + 0.10,
            prev_ask=last_px + 0.30,
            point=0.01,
            digits=2,
            open_positions=(),
            used_zone_ids=set(),
        )
        self.assertEqual(d2.action, GateAction.MARKET_EXEC)
        assert d2.trigger is not None
        self.assertEqual(d2.trigger.zone_id, "Z_TOUCH_1")  # Uses remembered structural SMC zone!

        # Now test Overextended Spike -> Armed Retrace -> Falling Knife Hold -> Rejection Fill!
        gk2 = DecisionGatekeeper(GatekeeperConfig(retrace_ttl_bars=5, max_extension_atr=1.30))
        spike_ask = last_px + 5.0  # Far above EMA21 (> 3x ATR)
        zone_spike = StrategyTrigger(
            category_id="smc",
            category_name="SMC",
            side="BUY",
            zone_id="Z_ARM_1",
            sl_anchor_low=last_px - 1.20,
            sl_anchor_high=last_px + 0.40,
            reason="SMC FVG",
            weight=9,
        )
        d_arm = gk2.evaluate(
            now_utc=now,
            raw_triggers=[zone_spike, pa_trig],
            enabled_category_ids=["smc", "price_action"],
            h4_rates=rates,
            h1_rates=rates,
            m15_rates=rates,
            m5_rates=rates,
            m1_rates=rates,
            h1_struct=h1_st,
            m5_struct=m5_st,
            bid=spike_ask - 0.20,
            ask=spike_ask,
            prev_bid=spike_ask - 0.30,
            prev_ask=spike_ask - 0.10,
            point=0.01,
            digits=2,
            open_positions=(),
            used_zone_ids=set(),
        )
        self.assertEqual(d_arm.action, GateAction.PLACE_LIMIT_RETRACE)
        armed_target = d_arm.target_price
        assert armed_target is not None
        self.assertLess(armed_target, spike_ask)

        # Price crashes into armed_target via a huge bearish falling-knife candle -> holds execution!
        knife_rates = list(rates[:-1]) + [
            {
                "time": rates[-1]["time"],
                "open": armed_target + 3.8,
                "high": armed_target + 3.9,
                "low": armed_target - 0.1,
                "close": armed_target - 0.05,  # huge bearish body, tiny lower wick
            }
        ]
        d_knife = gk2.evaluate(
            now_utc=now + timedelta(seconds=60),
            raw_triggers=[],
            enabled_category_ids=["smc", "price_action"],
            h4_rates=rates,
            h1_rates=rates,
            m15_rates=rates,
            m5_rates=rates,
            m1_rates=knife_rates,
            h1_struct=h1_st,
            m5_struct=m5_st,
            bid=armed_target - 0.25,
            ask=armed_target - 0.05,
            prev_bid=armed_target - 0.10,
            prev_ask=armed_target + 0.10,
            point=0.01,
            digits=2,
            open_positions=(),
            used_zone_ids=set(),
        )
        self.assertEqual(d_knife.action, GateAction.WAIT_STATE)
        self.assertEqual(d_knife.code, "ARMED_WAIT_REJECTION")

        # Next bar prints green rejection uptick at armed_target -> fills precision entry!
        rej_rates = list(rates[:-1]) + [
            {
                "time": rates[-1]["time"] + 60,
                "open": armed_target - 0.15,
                "high": armed_target + 0.35,
                "low": armed_target - 0.45,
                "close": armed_target + 0.05,
            }
        ]
        d_fill = gk2.evaluate(
            now_utc=now + timedelta(seconds=120),
            raw_triggers=[],
            enabled_category_ids=["smc", "price_action"],
            h4_rates=rates,
            h1_rates=rates,
            m15_rates=rates,
            m5_rates=rates,
            m1_rates=rej_rates,
            h1_struct=h1_st,
            m5_struct=m5_st,
            bid=armed_target - 0.15,
            ask=armed_target + 0.05,
            prev_bid=armed_target - 0.25,
            prev_ask=armed_target - 0.05,
            point=0.01,
            digits=2,
            open_positions=(),
            used_zone_ids=set(),
        )
        self.assertEqual(d_fill.action, GateAction.MARKET_EXEC)
        self.assertEqual(d_fill.code, "APPROVED_ARMED_RETRACE")

    def test_global_anti_stacking_blocks_nearby_orders_and_web_guardrails_work(self) -> None:
        now = datetime(2026, 12, 15, 15, 0, 0, tzinfo=timezone.utc)
        open_pos = [
            {
                "ticket": 5001,
                "symbol": "XAUUSD",
                "type": "SELL",
                "volume": 0.05,
                "price_open": 3783.92,
                "sl": 3786.50,
                "tp": 3778.00,
                "profit": 0.5,
                "swap": 0.0,
                "time_utc": (now - timedelta(seconds=45)).isoformat(),
            }
        ]
        # Reproduce screenshot bug: 2nd SELL at 3783.81 ($0.11 away while ATR_M5 = $2.00) -> BLOCKED!
        ok_close, msg_close = check_anti_stacking_guard(
            side="SELL",
            ref_price=3783.81,
            open_positions=open_pos,
            atr_m5=2.0,
            point=0.01,
            now_utc=now,
        )
        self.assertFalse(ok_close)
        self.assertIn("VETO_ANTI_STACKING", msg_close)

        # Opposing BUY while SELL is open -> BLOCKED!
        ok_opp, msg_opp = check_anti_stacking_guard(
            side="BUY",
            ref_price=3780.00,
            open_positions=open_pos,
            atr_m5=2.0,
            point=0.01,
            now_utc=now,
        )
        self.assertFalse(ok_opp)
        self.assertIn("VETO_OPPOSING_POSITION", msg_opp)

        # Well-spaced pyramid layer (>= 1.0 * ATR_M5 = $2.00 away -> 3781.70) -> ALLOWED!
        ok_far, _ = check_anti_stacking_guard(
            side="SELL",
            ref_price=3781.70,
            open_positions=open_pos,
            atr_m5=2.0,
            point=0.01,
            now_utc=now,
        )
        self.assertTrue(ok_far)

        # Verify SMCScalpingEngine enforces anti-stacking + Web Guardrails API tunes parameters live
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            settings = _make_settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("AGGRESSIVE")
            rates = _trending_bull_rates(40, base_px=3778.0)

            class _StackMT5:
                def __init__(self) -> None:
                    self.tick = {"bid": 3783.81, "ask": 3784.06, "spread_points": 25, "time_msc": 1000}
                    self.positions = list(open_pos)
                    self.orders: list[dict[str, Any]] = []

                def get_symbol_spec(self): return _spec()
                def get_rates(self, tf: str, bars: int = 160): return rates
                def get_tick(self, spec=None): return dict(self.tick)
                def get_open_positions(self, magic_only: bool = True): return list(self.positions)
                def get_account_info(self): return {"balance": 5000.0, "equity": 5000.0}
                def get_closed_trades(self, days: int = 1, magic_only: bool = True): return []
                def modify_position_sl_tp(self, ticket, stop_loss, take_profit):
                    return ExecutionResult(executed=True, dry_run=False, ticket=ticket, symbol="XAUUSD", action="MODIFY_SLTP")
                def close_position(self, ticket):
                    return ExecutionResult(executed=True, dry_run=False, ticket=ticket, symbol="XAUUSD", action="CLOSE")
                def send_market_order(self, **kw):
                    self.orders.append(kw)
                    return ExecutionResult(executed=True, dry_run=False, ticket=5002, symbol="XAUUSD", action=kw["action"], price=3783.81)

            mt5 = _StackMT5()
            engine = SMCScalpingEngine(settings, mt5, storage, MoneyManagementAgent(settings))  # type: ignore[arg-type]
            engine._evaluate_categories = lambda **kw: StrategyTrigger(  # type: ignore[method-assign]
                category_id="snr",
                category_name="SNR",
                side="SELL",
                zone_id="SNR_STACK_TEST",
                sl_anchor_low=3783.50,
                sl_anchor_high=3785.50,
                reason="Test nearby SELL",
                weight=8,
            )
            res_blocked = engine.step_once(now_utc=now)
            self.assertIsNone(res_blocked)
            self.assertEqual(len(mt5.orders), 0)

            # Web API + UI Guardrails test
            class _OfflineBridge:
                def __init__(self, _c) -> None: pass
                def connect(self) -> None: raise RuntimeError("offline")
                def shutdown(self) -> None: pass

            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))
            put_g = client.put(
                "/api/guardrails",
                json={
                    "gatekeeper_max_extension_atr": 1.45,
                    "gatekeeper_min_layer_atr": 1.25,
                    "gatekeeper_min_confluence_score": 0.74,
                },
            )
            self.assertEqual(put_g.status_code, 200)
            g_saved = put_g.json()["guardrails"]
            self.assertAlmostEqual(g_saved["gatekeeper_max_extension_atr"], 1.45, places=2)
            self.assertAlmostEqual(g_saved["gatekeeper_min_layer_atr"], 1.25, places=2)
            self.assertAlmostEqual(g_saved["gatekeeper_min_confluence_score"], 0.74, places=2)

            html = client.get("/").text
            self.assertIn("gatekeeper_max_extension_atr", html)
            self.assertIn("gatekeeper_min_layer_atr", html)
            self.assertIn("Decision Gatekeeper Anti-Pucuk", html)


if __name__ == "__main__":
    unittest.main()
