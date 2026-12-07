"""Tests for upgraded Development & Self-Learning Agent (MT5 history, cached PnL, proactive & LLM fallback)."""

from __future__ import annotations

import json
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient

from agents.meta_brain_agent import AutoLessonBatch, AutoLessonItem, MetaBrainAgent, _infer_category_from_comment
from config import Settings
from models import ClosedTradeRecord, PnLSnapshot
from skill_manager import SkillManager
from storage import BotStorage
from web_app import create_app


def _settings(root: Path, **overrides: Any) -> Settings:
    s = Settings(
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "sl.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=Path(__file__).resolve().parent.parent / "web",
        gemini_api_key="",
        **overrides,
    )
    s.ensure_dirs()
    s.active_skill_path.write_text("# Active\n", encoding="utf-8")
    return s


def _deal(ticket: int, pnl: float, side: str = "SELL", comment: str = "") -> ClosedTradeRecord:
    return ClosedTradeRecord(
        ticket=ticket,
        order_id=ticket + 10,
        symbol="XAUUSD",
        side=side,
        volume=0.05,
        price=2650.0,
        profit=pnl,
        swap=0.0,
        commission=0.0,
        net_pnl=pnl,
        time_utc="2026-12-07T01:00:00+00:00",
        comment=comment,
    )


class TestSelfLearningUpgrade(unittest.TestCase):
    def test_comment_inference_maps_all_skills(self) -> None:
        valid = {
            "smc", "snr", "price_action", "momentum_ema", "strict_execution_rules",
            "chart_patterns", "candlestick_patterns", "rbr_dbd", "layering", "aggressive_velocity_fsm",
        }
        self.assertEqual(_infer_category_from_comment("RBR_DBD_12345", valid), "rbr_dbd")
        self.assertEqual(_infer_category_from_comment("CHART_PATTERNS_W", valid), "chart_patterns")
        self.assertEqual(_infer_category_from_comment("CANDLESTICK_M5_ENG", valid), "candlestick_patterns")
        self.assertEqual(_infer_category_from_comment("LAYER2_AGGR", valid), "layering")
        self.assertEqual(_infer_category_from_comment("[BACKTEST:snr] SL_HIT", valid), "snr")

    def test_web_self_learn_audits_live_mt5_deals_and_adapts_skills(self) -> None:
        deals = [
            _deal(101, -4.5, side="SELL", comment="RBR_DBD_1"),
            _deal(102, -3.2, side="SELL", comment="RBR_DBD_2"),
            _deal(103, -2.8, side="SELL", comment="RBR_DBD_3"),
            _deal(104, -1.9, side="SELL", comment="RBR_DBD_4"),
            _deal(105, 3.0, side="BUY", comment="RBR_DBD_5"),
        ]

        class _DealsBridge:
            def __init__(self, _cfg: Any) -> None:
                pass

            def connect(self) -> None:
                pass

            def get_closed_trades(self, days: int = 30, magic_only: bool = False, all_symbols: bool = True):
                return deals

            def shutdown(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            client = TestClient(create_app(settings, bridge_factory=_DealsBridge))

            # Even with empty scalp_trades DB, Self-Learning reads the 5 MT5 deals and adapts rbr_dbd & chart_patterns
            res = client.post("/api/actions/self-learn", json={"auto_apply": True})
            self.assertEqual(res.status_code, 200, res.text)
            body = res.json()["learning"]
            self.assertEqual(body["analyzed_trades"], 5)
            self.assertIn("mt5_history", body["source"])
            self.assertGreaterEqual(body["lessons_created"], 1)
            self.assertGreaterEqual(body["skills_adapted"], 1)

            rbr_cat = SkillManager(settings).get_category("rbr_dbd")
            self.assertTrue(rbr_cat["params"]["agg_require_htf_alignment"])
            self.assertTrue(rbr_cat["params"]["agg_require_retest"])
            self.assertIn("Auto-Learned Market Lessons", rbr_cat["markdown"])

    def test_cached_pnl_fallback_proactive_audit_and_llm_resilience(self) -> None:
        class _OfflineBridge:
            def __init__(self, _cfg: Any) -> None:
                pass

            def connect(self) -> None:
                raise RuntimeError("MT5 offline")

            def shutdown(self) -> None:
                pass

        # 1. Zero trades anywhere + offline MT5 -> runs PROACTIVE_AUDIT rather than failing/returning 0
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            storage.save_smc_state({"h1_bias": "BULLISH", "m5_bias": "BULLISH"})
            client = TestClient(create_app(settings, bridge_factory=_OfflineBridge))
            res = client.post("/api/actions/self-learn", json={"auto_apply": True}).json()["learning"]
            self.assertEqual(res["source"], "system_audit")
            self.assertEqual(res["lessons_created"], 1)
            self.assertEqual(res["lessons"][0]["pattern_type"], "PROACTIVE_AUDIT")

        # 2. Cached PnL recent_trades + broken LLM -> falls back cleanly without failing, preserves deterministic lessons
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            storage.save_pnl_snapshot(
                PnLSnapshot(
                    timestamp_utc=datetime.now(timezone.utc).isoformat(),
                    balance=1000.0,
                    equity=990.0,
                    margin_free=990.0,
                    floating_pnl=0.0,
                    daily_realized_pnl=-10.0,
                    daily_total_pnl=-10.0,
                    daily_drawdown_pct=1.0,
                    open_positions_count=0,
                    total_closed_trades=4,
                    win_rate_pct=25.0,
                    profit_factor=0.3,
                    avg_win_usd=2.0,
                    avg_loss_usd=-4.0,
                    recent_trades=[
                        _deal(201, -4.0, side="BUY", comment="CANDLESTICK_1"),
                        _deal(202, -4.0, side="BUY", comment="CANDLESTICK_2"),
                        _deal(203, -4.0, side="BUY", comment="CANDLESTICK_3"),
                        _deal(204, 2.0, side="BUY", comment="CANDLESTICK_4"),
                    ],
                )
            )

            class _BrokenLLM:
                def generate_structured(self, **kwargs):
                    raise RuntimeError("rate limit 429")

            brain = MetaBrainAgent(settings, _BrokenLLM(), storage)  # type: ignore[arg-type]
            out = brain.run_self_learning(auto_apply=True, use_llm=True)
            self.assertEqual(out["analyzed_trades"], 4)
            self.assertIn("mt5_history", out["source"])
            self.assertFalse(out["used_llm"])
            self.assertIsNotNone(out["llm_error"])
            self.assertGreaterEqual(out["lessons_created"], 1)

            cs_cat = SkillManager(settings).get_category("candlestick_patterns")
            self.assertTrue(cs_cat["params"]["require_trend_context"])


if __name__ == "__main__":
    unittest.main()
