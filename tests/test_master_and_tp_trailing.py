"""Tests for the TP Trailing skill and the Master Agent (CEO)."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi.testclient import TestClient

from agents.master_agent import (
    DEFAULT_MASTER_SETTINGS,
    MasterAgent,
    MasterLLMVerdict,
    apply_lot_multiplier,
    apply_master_update,
    merge_master_settings,
)
from agents.risk_agent import MoneyManagementAgent
from config import Settings
from models import ExecutionResult, NewsAssessment
from mt5_bridge import SymbolSpec
from scalping_engine import SMCScalpingEngine
from skill_manager import SkillManager
from smc import StructureResult
from storage import BotStorage
from trade_management import compute_tp_trail, resolve_tp_trailing_params
from web_app import create_app

NOW = datetime(2026, 12, 7, 10, 0, 0, tzinfo=timezone.utc)


def _settings(root: Path, **overrides: Any) -> Settings:
    settings = Settings(
        base_dir=root,
        data_dir=root / "data",
        db_path=root / "data" / "t.db",
        skills_dir=root / "skills",
        active_skill_path=root / "skills" / "xauusd_h1_m5_m1_active.md",
        proposals_dir=root / "skills" / "proposals",
        backups_dir=root / "skills" / "backups",
        web_dir=Path(__file__).resolve().parent.parent / "web",
        gemini_api_key="",
        dry_run=False,
        be_trigger_points=55,
        be_lock_points=5,
        trailing_distance_points=40,
        trailing_step_points=15,
        time_stop_no_progress_seconds=99999,
        time_stop_total_seconds=99999,
        **overrides,
    )
    settings.ensure_dirs()
    settings.active_skill_path.write_text("# Active\n", encoding="utf-8")
    return settings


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


def _news(risk: str = "LOW", bias: str = "NEUTRAL", block: bool = False, ts: Optional[str] = None) -> NewsAssessment:
    return NewsAssessment(
        timestamp_utc=ts or datetime.now(timezone.utc).isoformat(),
        risk_level=risk,  # type: ignore[arg-type]
        macro_bias=bias,  # type: ignore[arg-type]
        block_new_trades=block,
        upcoming_events=[],
        sources_summary="test",
    )


class _FakeMT5:
    def __init__(self) -> None:
        self.modifies: list[tuple[int, float, float]] = []
        self.closes: list[int] = []

    def modify_position_sl_tp(self, ticket: int, stop_loss: float, take_profit: float) -> ExecutionResult:
        self.modifies.append((ticket, stop_loss, take_profit))
        return ExecutionResult(
            executed=True,
            dry_run=False,
            ticket=ticket,
            symbol="XAUUSD",
            action="MODIFY_SLTP",
            stop_loss=stop_loss,
            take_profit=take_profit,
        )

    def close_position(self, ticket: int) -> ExecutionResult:
        self.closes.append(ticket)
        return ExecutionResult(
            executed=True, dry_run=False, ticket=ticket, symbol="XAUUSD", action="CLOSE_SELL", price=2649.0
        )


class TestTPTrailing(unittest.TestCase):
    def test_skill_registered_as_management_skill(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr = SkillManager(_settings(Path(tmp)))
            cats = {c["id"]: c for c in mgr.list_categories()}
            self.assertIn("tp_trailing", cats)
            self.assertTrue(cats["tp_trailing"]["enabled"])
            self.assertIn("agg_tp_lead_points", cats["tp_trailing"]["params"])
            self.assertIn("cons_tp_lead_points", cats["tp_trailing"]["params"])
            # Management skills must not leak into the LLM entry playbook
            self.assertNotIn("TP Trailing", mgr.build_combined_conservative_playbook())

    def test_resolve_params_follow_mode_and_toggles(self) -> None:
        entry = {
            "id": "tp_trailing",
            "enabled": True,
            "use_in_aggressive": True,
            "use_in_conservative": True,
            "params": {"agg_tp_follow_ratio": 1.0, "cons_tp_follow_ratio": 0.6, "cons_tp_lead_points": 90},
        }
        agg = resolve_tp_trailing_params(entry, "AGGRESSIVE")
        cons = resolve_tp_trailing_params(entry, "CONSERVATIVE")
        assert agg is not None and cons is not None
        self.assertEqual(agg["follow_ratio"], 1.0)
        self.assertEqual(cons["follow_ratio"], 0.6)
        self.assertEqual(cons["lead_points"], 90.0)
        self.assertEqual(agg["lead_points"], 150.0)  # default
        self.assertIsNone(resolve_tp_trailing_params({**entry, "enabled": False}, "AGGRESSIVE"))
        self.assertIsNone(resolve_tp_trailing_params({**entry, "use_in_conservative": False}, "CONSERVATIVE"))
        self.assertIsNone(resolve_tp_trailing_params(None, "AGGRESSIVE"))

    def test_compute_tp_trail_buy_and_sell(self) -> None:
        params = {"follow_ratio": 1.0, "lead_points": 100.0, "extend_step_points": 20.0, "max_distance_points": 500.0}
        common = dict(point=0.01, digits=2, min_stop_dist=0.10, params=params)

        # BUY: SL trailed +0.55 -> TP follows +0.55 (lockstep)
        tp = compute_tp_trail(side="BUY", bid=2651.0, ask=2651.3, cur_tp=2654.0, sl_gain_price=0.55, **common)
        self.assertEqual(tp, 2654.55)
        # SELL mirrors downward
        tp = compute_tp_trail(side="SELL", bid=2649.0, ask=2649.3, cur_tp=2646.0, sl_gain_price=0.55, **common)
        self.assertEqual(tp, 2645.45)
        # No SL move & TP far enough -> unchanged
        self.assertIsNone(
            compute_tp_trail(side="BUY", bid=2651.0, ask=2651.3, cur_tp=2654.0, sl_gain_price=0.0, **common)
        )
        # Lead guard: price 0.50 from TP (< lead 1.00) -> TP pushed to bid + lead
        tp = compute_tp_trail(side="BUY", bid=2653.5, ask=2653.8, cur_tp=2654.0, sl_gain_price=0.0, **common)
        self.assertEqual(tp, 2654.5)
        # Missing TP (0.0) is never invented
        self.assertIsNone(
            compute_tp_trail(side="BUY", bid=2651.0, ask=2651.3, cur_tp=0.0, sl_gain_price=0.5, **common)
        )
        # Cap relative to price, never retreating behind current TP
        tight = {**params, "max_distance_points": 100.0}
        tp = compute_tp_trail(
            side="BUY", bid=2651.0, ask=2651.3, cur_tp=2654.0, sl_gain_price=0.55,
            point=0.01, digits=2, min_stop_dist=0.10, params=tight,
        )
        self.assertIsNone(tp)

    def _run_engine_step(self, root: Path, mode: str, bid: float, cur_sl: float, cur_tp: float) -> _FakeMT5:
        settings = _settings(root)
        storage = BotStorage(settings.db_path)
        storage.set_trading_mode(mode)
        fake = _FakeMT5()
        engine = SMCScalpingEngine(settings, fake, storage, MoneyManagementAgent(settings))  # type: ignore[arg-type]
        pos = {
            "ticket": 9001,
            "type": "BUY",
            "price_open": 2650.00,
            "sl": cur_sl,
            "tp": cur_tp,
            "profit": 10.0,
            "swap": 0.0,
            "time_utc": (NOW - timedelta(seconds=100)).isoformat(),
        }
        engine._manage_open_positions(
            open_positions=[pos],
            tick={"bid": bid, "ask": bid + 0.30, "spread_points": 30},
            spec=_spec(),
            now_utc=NOW,
        )
        return fake

    def test_engine_trails_tp_together_with_sl_per_mode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake = self._run_engine_step(Path(tmp), "AGGRESSIVE", bid=2651.00, cur_sl=2650.05, cur_tp=2654.00)
            self.assertEqual(fake.modifies, [(9001, 2650.60, 2654.55)])

        with tempfile.TemporaryDirectory() as tmp:
            # Conservative rhythm: wider SL trailing (120 pts) + ratio 0.6 TP trail for longer holds
            fake = self._run_engine_step(Path(tmp), "CONSERVATIVE", bid=2653.50, cur_sl=2650.05, cur_tp=2654.00)
            self.assertEqual(len(fake.modifies), 1)
            ticket, new_sl, new_tp = fake.modifies[0]
            self.assertEqual((ticket, new_sl), (9001, 2652.30))
            self.assertEqual(new_tp, 2655.35)  # 2654.00 + (2.25 SL gain * 0.6)

    def test_engine_keeps_fixed_tp_when_skill_is_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            SkillManager(_settings(root)).update_category("tp_trailing", enabled=False)
            fake = self._run_engine_step(root, "AGGRESSIVE", bid=2651.00, cur_sl=2650.05, cur_tp=2654.00)
            self.assertEqual(fake.modifies, [(9001, 2650.60, 2654.00)])


class _LLM:
    def __init__(self, decision: str = "APPROVE", mult: float = 1.0, boom: bool = False) -> None:
        self.decision, self.mult, self.boom, self.calls = decision, mult, boom, 0

    def generate_structured(self, **kwargs: Any) -> MasterLLMVerdict:
        self.calls += 1
        if self.boom:
            raise RuntimeError("llm down")
        return MasterLLMVerdict(decision=self.decision, lot_multiplier=self.mult, rationale="uji")  # type: ignore[arg-type]


class TestMasterAgent(unittest.TestCase):
    def _agent(self, root: Path, llm: Any = None) -> tuple[MasterAgent, BotStorage]:
        settings = _settings(root)
        storage = BotStorage(settings.db_path)
        return MasterAgent(settings, storage, llm), storage

    @staticmethod
    def _entry(agent: MasterAgent, **kw: Any):
        base: dict[str, Any] = dict(
            mode="CONSERVATIVE", side="BUY", confidence=0.8, h1_bias="BULLISH", m5_bias="BULLISH",
            spread_points=20, max_spread_points=45, news=_news("LOW", "BULLISH"), setup="T",
        )
        base.update(kw)
        return agent.review_entry(**base)

    def test_defaults_and_switches(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent, storage = self._agent(Path(tmp))
            self.assertTrue(agent.is_active("CONSERVATIVE"))
            self.assertFalse(agent.is_active("AGGRESSIVE"))
            self.assertIsNone(self._entry(agent, mode="AGGRESSIVE"))

            storage.save_master_settings_raw(
                apply_master_update(merge_master_settings(None), {"enabled": False})
            )
            self.assertIsNone(self._entry(agent))  # global OFF

            storage.save_master_settings_raw(
                apply_master_update(
                    merge_master_settings(storage.get_master_settings_raw()),
                    {"enabled": True, "modes": {"AGGRESSIVE": {"enabled": True}}},
                )
            )
            self.assertTrue(agent.is_active("AGGRESSIVE"))

    def test_entry_verdicts_veto_reduce_approve(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent, _ = self._agent(Path(tmp))
            self.assertEqual(self._entry(agent).action, "APPROVE")
            self.assertEqual(self._entry(agent, news=_news("HIGH", "BULLISH")).action, "VETO")
            self.assertEqual(self._entry(agent, news=_news("LOW", "BEARISH")).action, "VETO")
            self.assertEqual(self._entry(agent, h1_bias="BEARISH").action, "VETO")
            self.assertEqual(self._entry(agent, confidence=0.4).action, "VETO")
            self.assertEqual(self._entry(agent, spread_points=40).action, "VETO")
            medium = self._entry(agent, news=_news("MEDIUM", "BULLISH"))
            self.assertEqual((medium.action, medium.lot_multiplier), ("REDUCE", 0.5))
            conflict = self._entry(
                agent,
                skill_votes={
                    "smc": {"side": "BUY", "weight": 9},
                    "snr": {"side": "SELL", "weight": 8},
                },
            )
            self.assertEqual(conflict.action, "VETO")
            agree = self._entry(
                agent,
                skill_votes={"smc": {"side": "BUY", "weight": 9}, "snr": {"side": None, "weight": 8}},
            )
            self.assertEqual(agree.action, "APPROVE")

    def test_loss_streak_veto(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent, _ = self._agent(Path(tmp))
            agent._recent_pnls = lambda mode, limit=8: [-1.0, -2.0, -0.5, 3.0]  # type: ignore[method-assign]
            verdict = self._entry(agent)
            self.assertEqual(verdict.action, "VETO")
            self.assertTrue(any("loss" in r.lower() for r in verdict.reasons))

    def test_llm_can_only_be_more_restrictive(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            llm_veto = _LLM("VETO")
            agent, _ = self._agent(Path(tmp), llm_veto)
            self.assertEqual(self._entry(agent).action, "VETO")
            self.assertEqual(llm_veto.calls, 1)

        with tempfile.TemporaryDirectory() as tmp:
            llm_reduce = _LLM("REDUCE", 0.4)
            agent, _ = self._agent(Path(tmp), llm_reduce)
            v = self._entry(agent)
            self.assertEqual((v.action, v.lot_multiplier, v.used_llm), ("REDUCE", 0.4, True))

        with tempfile.TemporaryDirectory() as tmp:
            llm_ok = _LLM("APPROVE")
            agent, _ = self._agent(Path(tmp), llm_ok)
            # Deterministic VETO is never overridden and the LLM is not even consulted
            self.assertEqual(self._entry(agent, news=_news("HIGH", "BULLISH")).action, "VETO")
            self.assertEqual(llm_ok.calls, 0)

        with tempfile.TemporaryDirectory() as tmp:
            agent, _ = self._agent(Path(tmp), _LLM(boom=True))
            v = self._entry(agent)
            self.assertEqual(v.action, "APPROVE")  # LLM failure falls back to deterministic rules
            self.assertFalse(v.used_llm)

    def test_update_clamps_and_ignores_unknown(self) -> None:
        cur = merge_master_settings(None)
        new = apply_master_update(
            cur,
            {
                "modes": {
                    "CONSERVATIVE": {"min_confidence": 5, "confirm_reviews": -3, "max_news_risk": "bogus", "evil": 1},
                    "UNKNOWN": {"enabled": True},
                }
            },
        )
        prof = new["modes"]["CONSERVATIVE"]
        self.assertEqual(prof["min_confidence"], 1.0)
        self.assertEqual(prof["confirm_reviews"], 1)
        self.assertEqual(prof["max_news_risk"], DEFAULT_MASTER_SETTINGS["modes"]["CONSERVATIVE"]["max_news_risk"])
        self.assertNotIn("evil", prof)
        self.assertNotIn("UNKNOWN", new["modes"])

    def test_position_review_debounced_close_and_tighten(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent, _ = self._agent(Path(tmp))
            pos = {"ticket": 1, "type": "BUY"}

            def review(i: int, profit: float):
                return agent.review_position(
                    mode="CONSERVATIVE", pos=pos, profit_pts=profit, hold_seconds=120.0, be_locked=False,
                    h1_bias="BEARISH", m5_bias="BEARISH", news=None, now=NOW + timedelta(seconds=5 * i),
                )

            self.assertEqual(review(0, -40).action, "HOLD")
            self.assertEqual(review(1, -40).action, "HOLD")
            closing = review(2, -40)
            self.assertEqual(closing.action, "CLOSE")
            self.assertIn("Thesis rusak", closing.reason)

        with tempfile.TemporaryDirectory() as tmp:
            agent, _ = self._agent(Path(tmp))
            pos = {"ticket": 2, "type": "SELL"}
            res = None
            for i in range(3):
                res = agent.review_position(
                    mode="CONSERVATIVE", pos=pos, profit_pts=30.0, hold_seconds=120.0, be_locked=False,
                    h1_bias="BULLISH", m5_bias="BULLISH", news=None, now=NOW + timedelta(seconds=5 * i),
                )
            assert res is not None
            self.assertEqual(res.action, "TIGHTEN")  # in profit -> lock instead of closing

    def test_position_review_news_shock_and_stale_news(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            agent, _ = self._agent(Path(tmp))
            hot = _news("BLACKOUT", "BEARISH", block=True)
            v = agent.review_position(
                mode="CONSERVATIVE", pos={"ticket": 3, "type": "BUY"}, profit_pts=-20.0, hold_seconds=60.0,
                be_locked=False, h1_bias="NEUTRAL", m5_bias="NEUTRAL", news=hot, now=NOW,
            )
            self.assertEqual(v.action, "CLOSE")
            v2 = agent.review_position(
                mode="CONSERVATIVE", pos={"ticket": 4, "type": "BUY"}, profit_pts=40.0, hold_seconds=60.0,
                be_locked=False, h1_bias="NEUTRAL", m5_bias="NEUTRAL", news=hot, now=NOW,
            )
            self.assertEqual(v2.action, "TIGHTEN")
            old = _news("BLACKOUT", "BEARISH", block=True, ts=(datetime.now(timezone.utc) - timedelta(hours=5)).isoformat())
            v3 = agent.review_position(
                mode="CONSERVATIVE", pos={"ticket": 5, "type": "BUY"}, profit_pts=-20.0, hold_seconds=60.0,
                be_locked=False, h1_bias="NEUTRAL", m5_bias="NEUTRAL", news=old, now=NOW,
            )
            self.assertEqual(v3.action, "HOLD")  # stale news is ignored

    def test_apply_lot_multiplier(self) -> None:
        self.assertEqual(apply_lot_multiplier(0.10, 0.5, 0.01, 0.01), 0.05)
        self.assertEqual(apply_lot_multiplier(0.02, 0.3, 0.01, 0.01), 0.01)  # never below volume_min
        self.assertEqual(apply_lot_multiplier(0.50, 1.0, 0.01, 0.01), 0.50)

    def test_engine_master_closes_position_when_thesis_breaks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            settings = _settings(root)
            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("CONSERVATIVE")
            fake = _FakeMT5()
            engine = SMCScalpingEngine(settings, fake, storage, MoneyManagementAgent(settings))  # type: ignore[arg-type]
            engine._h1_struct = StructureResult("BEARISH", "CHOCH", None, None)
            engine._m5_struct = StructureResult("BEARISH", "BOS", None, None)
            pos = {
                "ticket": 777, "type": "BUY", "price_open": 2650.0, "sl": 2647.0, "tp": 2656.0,
                "profit": -4.0, "swap": 0.0, "time_utc": (NOW - timedelta(seconds=200)).isoformat(),
            }
            for i in range(3):
                engine._manage_open_positions(
                    open_positions=[pos],
                    tick={"bid": 2649.60, "ask": 2649.90, "spread_points": 30},
                    spec=_spec(),
                    now_utc=NOW + timedelta(seconds=6 * i),
                )
            self.assertEqual(fake.closes, [777])
            decisions = storage.get_master_decisions()
            self.assertEqual(decisions[0]["kind"], "POSITION")
            self.assertEqual(decisions[0]["action"], "CLOSE")

    def test_engine_ignores_master_when_off(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            storage = BotStorage(settings.db_path)
            storage.set_trading_mode("CONSERVATIVE")
            storage.save_master_settings_raw(apply_master_update(merge_master_settings(None), {"enabled": False}))
            fake = _FakeMT5()
            engine = SMCScalpingEngine(settings, fake, storage, MoneyManagementAgent(settings))  # type: ignore[arg-type]
            engine._h1_struct = StructureResult("BEARISH", "CHOCH", None, None)
            engine._m5_struct = StructureResult("BEARISH", "BOS", None, None)
            pos = {
                "ticket": 778, "type": "BUY", "price_open": 2650.0, "sl": 2647.0, "tp": 2656.0,
                "profit": -4.0, "swap": 0.0, "time_utc": (NOW - timedelta(seconds=200)).isoformat(),
            }
            for i in range(5):
                engine._manage_open_positions(
                    open_positions=[pos],
                    tick={"bid": 2649.60, "ask": 2649.90, "spread_points": 30},
                    spec=_spec(),
                    now_utc=NOW + timedelta(seconds=6 * i),
                )
            self.assertEqual(fake.closes, [])


class TestMasterAgentWeb(unittest.TestCase):
    def test_master_api_and_roster_switches(self) -> None:
        class _Offline:
            def __init__(self, _cfg: Any) -> None:
                pass

            def connect(self) -> None:
                raise RuntimeError("offline")

            def shutdown(self) -> None:
                pass

        with tempfile.TemporaryDirectory() as tmp:
            settings = _settings(Path(tmp))
            client = TestClient(create_app(settings, bridge_factory=_Offline))

            res = client.get("/api/master/settings").json()
            self.assertTrue(res["settings"]["enabled"])
            self.assertTrue(res["settings"]["modes"]["CONSERVATIVE"]["enabled"])
            self.assertFalse(res["settings"]["modes"]["AGGRESSIVE"]["enabled"])

            agents = {a["id"]: a for a in client.get("/api/agents").json()["agents"]}
            self.assertIn("master_agent", agents)
            self.assertIn("master", agents["master_agent"])

            put = client.put(
                "/api/master/settings",
                json={"modes": {"AGGRESSIVE": {"enabled": True, "min_confidence": 0.7}}},
            )
            self.assertEqual(put.status_code, 200)
            self.assertTrue(put.json()["settings"]["modes"]["AGGRESSIVE"]["enabled"])
            self.assertEqual(put.json()["settings"]["modes"]["AGGRESSIVE"]["min_confidence"], 0.7)

            off = client.put("/api/master/settings", json={"enabled": False}).json()
            self.assertFalse(off["settings"]["enabled"])
            agents = {a["id"]: a for a in client.get("/api/agents").json()["agents"]}
            self.assertEqual(agents["master_agent"]["status"], "OFF")
            self.assertFalse(agents["master_agent"]["master"]["enabled"])

            chat = client.post("/api/agents/master_agent/chat", json={"message": "status?"})
            self.assertEqual(chat.status_code, 200)
            self.assertIn("Master Agent", chat.json()["assistant_message"]["content"])

            home = client.get("/")
            self.assertIn("master-modal", home.text)


if __name__ == "__main__":
    unittest.main()
