"""Tests for Live Chart Analyst & Gatekeeper Confluence Overlay."""

from __future__ import annotations

import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

from fastapi.testclient import TestClient

from config import Settings
from decision_gatekeeper import DecisionGatekeeper, GatekeeperConfig
from smc import StructureResult
from storage import BotStorage
from strategies import StrategyTrigger
from web_app import create_app


def _make_rates(n: int = 80, start: float = 3715.0, step: float = 0.12) -> list[dict]:
    t0 = int(datetime(2026, 12, 16, 12, 0, tzinfo=timezone.utc).timestamp())
    bars = []
    px = start
    for i in range(n):
        wave = 0.25 if (i % 5 < 3) else -0.18
        o = px
        c = px + step + wave
        h = max(o, c) + 0.35
        l = min(o, c) - 0.30
        bars.append(
            {
                "time": t0 + i * 60,
                "open": round(o, 2),
                "high": round(h, 2),
                "low": round(l, 2),
                "close": round(c, 2),
                "tick_volume": 120,
            }
        )
        px = c
    return bars


class _FakeChartBridge:
    def __init__(self, rates: list[dict]) -> None:
        self._rates = rates
        self._last = float(rates[-1]["close"])

    def connect(self) -> None:
        return None

    def shutdown(self) -> None:
        return None

    def get_symbol_spec(self):
        return SimpleNamespace(
            name="XAUUSDc",
            digits=2,
            point=0.01,
            trade_tick_size=0.01,
            trade_tick_value=0.01,
            volume_min=0.01,
            volume_max=10.0,
            volume_step=0.01,
            trade_stops_level=10,
        )

    def get_tick(self, spec=None):
        return {
            "bid": round(self._last, 2),
            "ask": round(self._last + 0.25, 2),
            "spread_points": 25,
            "time": self._rates[-1]["time"],
        }

    def get_rates(self, tf: str, bars: int = 90):
        return self._rates[-bars:] if len(self._rates) >= bars else list(self._rates)

    def get_open_positions(self, magic_only: bool = False):
        return []


class TestChartAnalystOverlay(unittest.TestCase):
    def test_gatekeeper_status_snapshot_includes_visual_levels(self) -> None:
        rates = _make_rates(80)
        last_px = float(rates[-1]["close"])
        gk = DecisionGatekeeper(GatekeeperConfig(retrace_ttl_bars=5, max_extension_atr=1.20))
        now = datetime.now(timezone.utc)
        h1_st = StructureResult("BULLISH", "BOS", last_px + 2.0, last_px - 4.0)
        m5_st = StructureResult("BULLISH", "BOS", last_px + 1.0, last_px - 2.0)

        spike_ask = last_px + 5.5
        trig_zone = StrategyTrigger(
            category_id="smc",
            category_name="SMC",
            side="BUY",
            zone_id="Z_VIS_1",
            sl_anchor_low=last_px - 1.5,
            sl_anchor_high=last_px + 0.3,
            reason="SMC Bullish OB",
            weight=9,
        )
        trig_pa = StrategyTrigger(
            category_id="price_action",
            category_name="Price Action",
            side="BUY",
            zone_id="PA_VIS_1",
            sl_anchor_low=last_px - 1.0,
            sl_anchor_high=last_px + 0.2,
            reason="Bullish Engulfing",
            weight=8,
        )
        gk.evaluate(
            now_utc=now,
            raw_triggers=[trig_zone, trig_pa],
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
        snap = gk.status_snapshot(now)
        self.assertIsNotNone(snap["equilibrium"])
        self.assertIsNotNone(snap["dealing_low"])
        self.assertIsNotNone(snap["dealing_high"])
        self.assertGreater(snap["dealing_high"], snap["dealing_low"])
        self.assertIsNotNone(snap["armed_retrace"])
        self.assertEqual(snap["armed_retrace"]["side"], "BUY")
        self.assertGreater(snap["armed_retrace"]["tolerance_price"], 0.0)
        self.assertIn("BIAS", snap["clusters"])
        self.assertIn("ZONE", snap["clusters"])
        self.assertIn("TRIGGER", snap["clusters"])

    def test_api_chart_returns_analyst_overlay_for_armed_and_pending_plans(self) -> None:
        rates = _make_rates(110)
        last_px = float(rates[-1]["close"])
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp)
            cfg = Settings(
                base_dir=root,
                data_dir=root / "data",
                db_path=root / "data" / "chart_test.db",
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
            now = datetime.now(timezone.utc)

            # Case 1: Armed Retrace active in smc_state
            storage.save_smc_state(
                {
                    "h1_bias": "BULLISH",
                    "m5_bias": "BULLISH",
                    "htf_aligned": True,
                    "active_pois": [
                        {"zone_id": "POI_1", "bias": "BULLISH", "low": round(last_px - 2.0, 2), "high": round(last_px - 0.8, 2)}
                    ],
                    "gatekeeper": {
                        "enabled": True,
                        "stage": "WAIT_RETRACE_OR_SWEEP",
                        "htf_regime": "TRENDING",
                        "last_score": 0.86,
                        "min_confluence_score": 0.75,
                        "dealing_low": round(last_px - 6.0, 2),
                        "dealing_high": round(last_px + 2.0, 2),
                        "equilibrium": round(last_px - 2.0, 2),
                        "ema21": round(last_px - 1.5, 2),
                        "atr14_m1": 0.80,
                        "max_extension_atr": 1.35,
                        "opposing_wall_price": round(last_px + 4.5, 2),
                        "dist_to_opposing_atr": 2.1,
                        "clusters": {
                            "BIAS": {"direction": "BUY", "confidence": 0.90, "skill_id": "htf_structure"},
                            "ZONE": {"direction": "BUY", "confidence": 0.86, "skill_id": "smc"},
                            "TRIGGER": {"direction": "BUY", "confidence": 0.82, "skill_id": "price_action"},
                        },
                        "armed_retrace": {
                            "side": "BUY",
                            "target_price": round(last_px - 1.2, 2),
                            "tolerance_price": 0.25,
                            "zone_low": round(last_px - 2.2, 2),
                            "zone_high": round(last_px - 0.9, 2),
                            "sl_anchor_low": round(last_px - 2.4, 2),
                            "sl_anchor_high": round(last_px - 0.9, 2),
                            "category_id": "smc",
                            "category_name": "SMC",
                            "expires_in_sec": 240,
                            "note": "OVEREXTENDED -> Armed Retrace",
                        },
                        "active_touched_zones": {
                            "BUY": {
                                "zone_id": "Z_TOUCH_99",
                                "category_id": "smc",
                                "category_name": "SMC",
                                "side": "BUY",
                                "zone_low": round(last_px - 2.2, 2),
                                "zone_high": round(last_px - 0.9, 2),
                                "retrace_price": round(last_px - 1.5, 2),
                                "expires_in_sec": 220,
                            }
                        },
                    },
                }
            )

            app = create_app(
                cfg,
                bridge_factory=lambda _c: _FakeChartBridge(rates),
            )
            client = TestClient(app)

            res = client.get("/api/chart?tf=M1&bars=70")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertTrue(body["connected"])
            self.assertIn("analyst_overlay", body)
            ao = body["analyst_overlay"]
            self.assertEqual(ao["stage"], "WAIT_RETRACE_OR_SWEEP")
            self.assertEqual(ao["htf_regime"], "TRENDING")
            self.assertIn("dealing_range", ao)
            self.assertAlmostEqual(ao["dealing_range"]["equilibrium"], round(last_px - 2.0, 2), places=1)
            self.assertIn(ao["dealing_range"]["zone"], {"DISCOUNT", "PREMIUM", "EQUILIBRIUM"})
            self.assertIn("extension", ao)
            self.assertGreater(ao["extension"]["ratio"], 0.0)
            self.assertIsNotNone(ao["armed_retrace"])
            self.assertEqual(len(ao["active_touched_zones"]), 1)
            self.assertIsNotNone(ao["opposing_wall"])
            self.assertIsNotNone(ao["planned_setup"])
            self.assertEqual(ao["planned_setup"]["source"], "ARMED_RETRACE")
            self.assertEqual(ao["planned_setup"]["side"], "BUY")
            self.assertLess(ao["planned_setup"]["stop_loss"], ao["planned_setup"]["entry_price"])
            self.assertGreater(ao["planned_setup"]["take_profit"], ao["planned_setup"]["entry_price"])
            self.assertIn("ARMED RETRACE BUY", ao["headline"])

            # Case 2: No Armed Retrace, fallback to Pending GM Order
            storage.save_smc_state({"h1_bias": "BEARISH", "m5_bias": "BEARISH", "gatekeeper": {}})
            storage.set_json_state(
                "pending_gm_order",
                {
                    "action": "SELL",
                    "setup_name": "GM_Bearish_OB",
                    "entry_price": round(last_px + 1.0, 2),
                    "stop_loss": round(last_px + 3.5, 2),
                    "take_profit": round(last_px - 4.0, 2),
                    "expires_at_utc": (now + timedelta(minutes=10)).isoformat(),
                    "reasoning": "Menunggu konfirmasi GM SELL di Supply M5",
                },
            )
            res2 = client.get("/api/chart?tf=M5&bars=70")
            self.assertEqual(res2.status_code, 200)
            ao2 = res2.json()["analyst_overlay"]
            self.assertIsNone(ao2["armed_retrace"])
            self.assertIsNotNone(ao2["planned_setup"])
            self.assertEqual(ao2["planned_setup"]["source"], "PENDING_GM")
            self.assertEqual(ao2["planned_setup"]["side"], "SELL")
            self.assertEqual(ao2["planned_setup"]["rr_ratio"], 2.0)

    def test_index_html_has_analyst_overlay_controls(self) -> None:
        html = (Path(__file__).resolve().parent.parent / "web" / "index.html").read_text(encoding="utf-8")
        for needle in (
            'id="lyr-analyst"',
            'id="lyr-eq"',
            'id="chart-analyst-strip"',
            'id="ca-stage-badge"',
            'id="ca-ext"',
            'id="ca-zone"',
            'id="ca-headline"',
            'id="ca-plan-line"',
            "_renderAnalystStrip",
        ):
            self.assertIn(needle, html)


if __name__ == "__main__":
    unittest.main()
