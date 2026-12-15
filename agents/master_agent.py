"""Master Agent ("CEO"): final gatekeeper & position supervisor above all other agents.

Responsibilities
1. Entry review  - merges macro/micro news, multi-timeframe bias, spread, loss streak and the votes of every
   enabled skill into one verdict: APPROVE / REDUCE (smaller lot) / VETO.
2. Position review - supervises open positions and may overrule the original trade decision when the market
   no longer matches the thesis (thesis break, news shock): HOLD / TIGHTEN (lock profit) / CLOSE.

Safety design
- 100% deterministic baseline; the optional LLM layer can only make a verdict MORE restrictive (never
  approve something the deterministic rules vetoed).
- Fully switchable from the web dashboard: a global ON/OFF plus an independent profile per trading mode
  (CONSERVATIVE / AGGRESSIVE). Default: ON for CONSERVATIVE, OFF for AGGRESSIVE.
"""

from __future__ import annotations

import copy
import json
import logging
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any, Literal, Optional

from pydantic import BaseModel, Field

from agents.team_protocol import AgentReport, GMDecision
from config import Settings
from decision_gatekeeper import SKILL_CLUSTER_MAP
from gemini_client import GeminiStructuredClient, llm_agent
from models import NewsAssessment
from storage import BotStorage

if TYPE_CHECKING:
    from cost_governor import CostGovernor

logger = logging.getLogger("xauusd_bot.master")

MASTER_AGENT_ID = "master_agent"
NEWS_RISK_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "BLACKOUT": 3}
NEWS_MAX_AGE_MINUTES = 90
REVIEW_INTERVAL_SECONDS = 4.0

DEFAULT_MASTER_SETTINGS: dict[str, Any] = {
    "enabled": True,
    "modes": {
        "CONSERVATIVE": {
            "enabled": True,
            "use_llm": True,
            "min_confidence": 0.65,
            "max_news_risk": "MEDIUM",
            "require_macro_alignment": True,
            "require_htf_alignment": True,
            "max_spread_ratio": 0.8,
            "loss_streak_limit": 3,
            "max_opposition_ratio": 0.5,
            "medium_risk_lot_multiplier": 0.5,
            "position_review": True,
            "exit_on_thesis_break": True,
            "close_on_news_blackout_loss": True,
            "lock_profit_on_news_risk": True,
            "confirm_reviews": 3,
            "min_hold_seconds": 20,
            "min_tp_points": 1000,
            "be_trigger_points": 150,
            "be_lock_points": 10,
            "trailing_distance_points": 120,
            "trailing_step_points": 30,
            "time_stop_no_progress_seconds": 900,
            "time_stop_total_seconds": 3600,
            "committee_enabled": True,
            "weight_technical": 0.45,
            "weight_skill_board": 0.30,
            "weight_news": 0.25,
            "execute_threshold": 0.42,
            "grey_zone_margin": 0.12,
            "min_rr_for_execute": 1.35,
            "require_manual_confirm_real": False,
            "runner_enabled": False,
            "runner_dual_entry": False,
            "runner_promote_layer": False,
            "runner_require_htf_alignment": True,
            "runner_sl_multiplier": 1.3,
            "runner_min_rr": 2.0,
            "runner_min_tp_points": 1000,
            "runner_be_trigger_points": 180,
            "runner_be_lock_points": 15,
            "runner_trailing_distance_points": 140,
            "runner_trailing_step_points": 30,
            "runner_time_stop_no_progress_seconds": 1200,
            "runner_time_stop_total_seconds": 14400,
            "runner_tp_follow_ratio": 1.0,
            "runner_tp_lead_points": 200,
            "runner_tp_extend_step_points": 30,
            "runner_tp_max_distance_points": 1800,
            "skill_overrides": {},
        },
        "AGGRESSIVE": {
            "enabled": False,
            "use_llm": False,
            "min_confidence": 0.5,
            "max_news_risk": "HIGH",
            "require_macro_alignment": False,
            "require_htf_alignment": False,
            "max_spread_ratio": 1.0,
            "loss_streak_limit": 5,
            "max_opposition_ratio": 1.0,
            "medium_risk_lot_multiplier": 0.75,
            "position_review": True,
            "exit_on_thesis_break": False,
            "close_on_news_blackout_loss": False,
            "lock_profit_on_news_risk": True,
            "confirm_reviews": 4,
            "min_hold_seconds": 15,
            "min_tp_points": 100,
            "be_trigger_points": 55,
            "be_lock_points": 5,
            "trailing_distance_points": 40,
            "trailing_step_points": 15,
            "time_stop_no_progress_seconds": 60,
            "time_stop_total_seconds": 240,
            "committee_enabled": False,
            "weight_technical": 0.40,
            "weight_skill_board": 0.40,
            "weight_news": 0.20,
            "execute_threshold": 0.34,
            "grey_zone_margin": 0.10,
            "min_rr_for_execute": 1.15,
            "require_manual_confirm_real": False,
            "runner_enabled": True,
            "runner_dual_entry": False,
            "runner_promote_layer": True,
            "runner_require_htf_alignment": True,
            "runner_sl_multiplier": 1.4,
            "runner_min_rr": 2.0,
            "runner_min_tp_points": 800,
            "runner_be_trigger_points": 140,
            "runner_be_lock_points": 15,
            "runner_trailing_distance_points": 110,
            "runner_trailing_step_points": 25,
            "runner_time_stop_no_progress_seconds": 900,
            "runner_time_stop_total_seconds": 14400,
            "runner_tp_follow_ratio": 1.2,
            "runner_tp_lead_points": 250,
            "runner_tp_extend_step_points": 30,
            "runner_tp_max_distance_points": 1800,
            "skill_overrides": {},
        },
    },
}

# name -> (kind, min, max) ; kind in {"bool", "float", "int", "choice"}
_FIELD_SPECS: dict[str, tuple[Any, ...]] = {
    "enabled": ("bool",),
    "use_llm": ("bool",),
    "min_confidence": ("float", 0.0, 1.0),
    "max_news_risk": ("choice", ("LOW", "MEDIUM", "HIGH", "BLACKOUT")),
    "require_macro_alignment": ("bool",),
    "require_htf_alignment": ("bool",),
    "max_spread_ratio": ("float", 0.2, 1.5),
    "loss_streak_limit": ("int", 0, 20),
    "max_opposition_ratio": ("float", 0.1, 3.0),
    "medium_risk_lot_multiplier": ("float", 0.1, 1.0),
    "position_review": ("bool",),
    "exit_on_thesis_break": ("bool",),
    "close_on_news_blackout_loss": ("bool",),
    "lock_profit_on_news_risk": ("bool",),
    "confirm_reviews": ("int", 1, 20),
    "min_hold_seconds": ("int", 0, 600),
    "min_tp_points": ("int", 50, 10000),
    "be_trigger_points": ("int", 10, 2000),
    "be_lock_points": ("int", 0, 500),
    "trailing_distance_points": ("int", 10, 2000),
    "trailing_step_points": ("int", 5, 500),
    "time_stop_no_progress_seconds": ("int", 15, 14400),
    "time_stop_total_seconds": ("int", 30, 86400),
    "committee_enabled": ("bool",),
    "weight_technical": ("float", 0.0, 1.0),
    "weight_skill_board": ("float", 0.0, 1.0),
    "weight_news": ("float", 0.0, 1.0),
    "execute_threshold": ("float", 0.1, 0.95),
    "grey_zone_margin": ("float", 0.02, 0.35),
    "min_rr_for_execute": ("float", 0.9, 5.0),
    "require_manual_confirm_real": ("bool",),
    "runner_enabled": ("bool",),
    "runner_dual_entry": ("bool",),
    "runner_promote_layer": ("bool",),
    "runner_require_htf_alignment": ("bool",),
    "runner_sl_multiplier": ("float", 1.0, 3.0),
    "runner_min_rr": ("float", 1.2, 6.0),
    "runner_min_tp_points": ("int", 200, 15000),
    "runner_be_trigger_points": ("int", 30, 3000),
    "runner_be_lock_points": ("int", 0, 500),
    "runner_trailing_distance_points": ("int", 30, 3000),
    "runner_trailing_step_points": ("int", 5, 500),
    "runner_time_stop_no_progress_seconds": ("int", 120, 28800),
    "runner_time_stop_total_seconds": ("int", 300, 86400),
    "runner_tp_follow_ratio": ("float", 0.0, 3.0),
    "runner_tp_lead_points": ("int", 20, 3000),
    "runner_tp_extend_step_points": ("int", 5, 500),
    "runner_tp_max_distance_points": ("int", 100, 10000),
}

_SKILL_OVERRIDE_SPECS: dict[str, tuple[Any, ...]] = {
    "enabled": ("bool",),
    "horizon": ("choice", ("AUTO", "FAST", "RUNNER")),
    "min_tp_points": ("int", 50, 10000),
    "be_trigger_points": ("int", 10, 2000),
    "be_lock_points": ("int", 0, 500),
    "trailing_distance_points": ("int", 10, 2000),
    "trailing_step_points": ("int", 5, 500),
    "time_stop_no_progress_seconds": ("int", 15, 14400),
    "time_stop_total_seconds": ("int", 30, 86400),
}


def _coerce_spec(spec: tuple[Any, ...], value: Any, fallback: Any) -> Any:
    kind = spec[0]
    try:
        if kind == "bool":
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes", "on"}
            return bool(value)
        if kind == "float":
            return max(float(spec[1]), min(float(spec[2]), float(value)))
        if kind == "int":
            return max(int(spec[1]), min(int(spec[2]), int(float(value))))
        if kind == "choice":
            norm = str(value).strip().upper()
            return norm if norm in spec[1] else fallback
    except (TypeError, ValueError):
        return fallback
    return fallback


def _coerce(name: str, value: Any, fallback: Any) -> Any:
    return _coerce_spec(_FIELD_SPECS[name], value, fallback)


def _sanitize_skill_overrides(raw: Any) -> dict[str, dict[str, Any]]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for raw_sid, fields in raw.items():
        sid = "".join(ch for ch in str(raw_sid).strip().lower() if ch.isalnum() or ch == "_")
        if not sid or not isinstance(fields, dict):
            continue
        cleaned: dict[str, Any] = {}
        for key, spec in _SKILL_OVERRIDE_SPECS.items():
            if key not in fields or fields[key] is None or fields[key] == "":
                continue
            val = _coerce_spec(spec, fields[key], None)
            if val is not None:
                cleaned[key] = val
        if cleaned:
            out[sid] = cleaned
    return out


def merge_master_settings(raw: Optional[dict[str, Any]]) -> dict[str, Any]:
    """Merge stored settings over defaults, clamping every value to its valid range."""
    merged = copy.deepcopy(DEFAULT_MASTER_SETTINGS)
    if not isinstance(raw, dict):
        return merged
    if "enabled" in raw:
        merged["enabled"] = bool(raw["enabled"])
    raw_modes = raw.get("modes")
    if isinstance(raw_modes, dict):
        for mode_key, defaults in merged["modes"].items():
            incoming = raw_modes.get(mode_key)
            if not isinstance(incoming, dict):
                continue
            for name in defaults:
                if name == "skill_overrides":
                    if "skill_overrides" in incoming:
                        defaults["skill_overrides"] = _sanitize_skill_overrides(incoming["skill_overrides"])
                elif name in incoming:
                    defaults[name] = _coerce(name, incoming[name], defaults[name])
    return merged


def apply_master_update(current: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    """Apply a partial update (unknown keys ignored) and return the new full settings."""
    new_raw = copy.deepcopy(current)
    if "enabled" in update and update["enabled"] is not None:
        new_raw["enabled"] = bool(update["enabled"])
    modes_update = update.get("modes")
    if isinstance(modes_update, dict):
        for mode_key, fields in modes_update.items():
            key = str(mode_key).upper()
            if key not in new_raw["modes"] or not isinstance(fields, dict):
                continue
            for name, value in fields.items():
                fname = str(name).strip().lower()
                if fname == "skill_overrides" and isinstance(value, dict):
                    cur_ov = dict(new_raw["modes"][key].get("skill_overrides") or {})
                    for raw_sid, sfields in value.items():
                        sid = str(raw_sid).strip().lower()
                        if sfields is None:
                            cur_ov.pop(sid, None)
                        elif isinstance(sfields, dict):
                            merged_s = dict(cur_ov.get(sid) or {})
                            for sk, sv in sfields.items():
                                sk_l = str(sk).strip().lower()
                                if sv is None or sv == "":
                                    merged_s.pop(sk_l, None)
                                elif sk_l in _SKILL_OVERRIDE_SPECS:
                                    merged_s[sk_l] = sv
                            if merged_s:
                                cur_ov[sid] = merged_s
                            else:
                                cur_ov.pop(sid, None)
                    new_raw["modes"][key]["skill_overrides"] = cur_ov
                elif fname in new_raw["modes"][key]:
                    new_raw["modes"][key][fname] = value
    return merge_master_settings(new_raw)


def clear_stale_wait_category(storage: BotStorage, categories: set[str]) -> bool:
    """Clear stale aggressive_wait_* state in smc_state when its category is in `categories`."""
    state = storage.get_smc_state()
    if not isinstance(state, dict):
        return False
    cat = str(state.get("aggressive_wait_category") or "").upper()
    if cat not in {c.upper() for c in categories}:
        return False
    state.pop("aggressive_wait_category", None)
    state.pop("aggressive_wait_reason", None)
    state.pop("aggressive_wait_updated_at_utc", None)
    storage.save_smc_state(state)
    return True


def clear_stale_news_blackout_wait(storage: BotStorage, mode: Optional[str] = None) -> bool:
    """Clear stale NEWS_BLACKOUT wait banner state when the active policy permits BLACKOUT trading."""
    cfg = merge_master_settings(storage.get_master_settings_raw())
    modes_cfg = cfg.get("modes") or {}
    target_mode = str(mode or "AGGRESSIVE").upper()
    if str((modes_cfg.get(target_mode) or {}).get("max_news_risk") or "").upper() != "BLACKOUT":
        return False
    state = storage.get_smc_state()
    if not isinstance(state, dict):
        return False
    if state.get("aggressive_wait_category") != "NEWS_BLACKOUT" and "News blackout" not in str(
        state.get("aggressive_wait_reason") or ""
    ):
        return False
    state.pop("aggressive_wait_category", None)
    state.pop("aggressive_wait_reason", None)
    state.pop("aggressive_wait_updated_at_utc", None)
    storage.save_smc_state(state)
    return True


class MasterVerdict(BaseModel):
    """Final decision for a proposed entry."""

    action: Literal["APPROVE", "REDUCE", "VETO"]
    lot_multiplier: float = 1.0
    reasons: list[str] = Field(default_factory=list)
    mode: str = "CONSERVATIVE"
    used_llm: bool = False
    summary: str = ""


class PositionVerdict(BaseModel):
    """Decision for an open position."""

    action: Literal["HOLD", "TIGHTEN", "CLOSE"] = "HOLD"
    reason: str = ""


class MasterLLMVerdict(BaseModel):
    """Structured CEO opinion returned by the LLM layer."""

    decision: Literal["APPROVE", "REDUCE", "VETO"]
    lot_multiplier: float = Field(default=1.0, ge=0.1, le=1.0)
    rationale: str = Field(description="Alasan singkat dalam bahasa Indonesia.")


MASTER_SYSTEM_PROMPT = (
    "Anda adalah Master Agent (CEO) dari tim agent trading XAUUSD. Anda menerima usulan entry dari tim "
    "(skill teknikal + analyst) beserta analisa berita makro/mikro, bias multi-timeframe, spread dan "
    "performa terbaru. Tugas Anda memutuskan APPROVE (setuju), REDUCE (setuju tapi lot dikecilkan) atau "
    "VETO (batalkan). Prioritaskan proteksi modal. Jawab HANYA JSON sesuai skema; rationale ringkas "
    "dalam bahasa Indonesia."
)


class MasterAgent:
    """CEO-level coordinator. Stateless for entries, light in-memory state for position debounce."""

    def __init__(
        self,
        settings: Settings,
        storage: BotStorage,
        gemini: Optional[GeminiStructuredClient] = None,
    ) -> None:
        self.settings = settings
        self.storage = storage
        self.gemini = gemini
        self._flip_counts: dict[int, int] = {}
        self._last_review: dict[int, datetime] = {}

    # ------------------------------------------------------------------ settings
    def get_settings(self) -> dict[str, Any]:
        return merge_master_settings(self.storage.get_master_settings_raw())

    def mode_profile(self, mode: str) -> Optional[dict[str, Any]]:
        """Return the active profile for `mode`, or None when the Master Agent is switched OFF for it."""
        cfg = self.get_settings()
        if not cfg.get("enabled"):
            return None
        prof = cfg["modes"].get(str(mode).upper())
        if not prof or not prof.get("enabled"):
            return None
        return prof

    def is_active(self, mode: str) -> bool:
        return self.mode_profile(mode) is not None

    def execution_profile(self, mode: str, skill_id: Optional[str] = None) -> dict[str, Any]:
        """Resolve hold-time, min-TP target, Auto-BE+ & Trailing SL profile for `(mode, skill_id)`."""
        base: dict[str, Any] = {
            "master_controlled": False,
            "skill_enabled": True,
            "min_tp_points": int(self.settings.hard_tp_points),
            "be_trigger_points": int(self.settings.be_trigger_points),
            "be_lock_points": int(self.settings.be_lock_points),
            "trailing_distance_points": int(self.settings.trailing_distance_points),
            "trailing_step_points": int(self.settings.trailing_step_points),
            "time_stop_no_progress_seconds": int(self.settings.time_stop_no_progress_seconds),
            "time_stop_total_seconds": int(self.settings.time_stop_total_seconds),
        }
        prof = self.mode_profile(mode)
        if prof is None:
            return base
        base["master_controlled"] = True
        for k in (
            "min_tp_points",
            "be_trigger_points",
            "be_lock_points",
            "trailing_distance_points",
            "trailing_step_points",
            "time_stop_no_progress_seconds",
            "time_stop_total_seconds",
        ):
            if k in prof and prof[k] is not None:
                base[k] = int(prof[k])

        if skill_id:
            sid = str(skill_id).strip().lower()
            ov = (prof.get("skill_overrides") or {}).get(sid)
            if isinstance(ov, dict):
                if "enabled" in ov:
                    base["skill_enabled"] = bool(ov["enabled"])
                for k in (
                    "min_tp_points",
                    "be_trigger_points",
                    "be_lock_points",
                    "trailing_distance_points",
                    "trailing_step_points",
                    "time_stop_no_progress_seconds",
                    "time_stop_total_seconds",
                ):
                    if k in ov and ov[k] is not None:
                        base[k] = int(ov[k])
        return base

    DEFAULT_RUNNER_SKILLS = {"chart_patterns", "snr", "strict_execution_rules"}

    def resolve_skill_horizon(self, mode: str, skill_id: Optional[str] = None) -> str:
        """Return 'FAST' or 'RUNNER' for a skill in `mode` (respecting skill_overrides['horizon'])."""
        mode_u = str(mode).upper()
        if mode_u != "AGGRESSIVE":
            return "RUNNER"
        cfg = self.get_settings()
        raw_prof = (cfg.get("modes") or {}).get("AGGRESSIVE") or {}
        if not raw_prof.get("runner_enabled", True):
            return "FAST"
        sid = str(skill_id or "").strip().lower()
        ov = (raw_prof.get("skill_overrides") or {}).get(sid)
        if isinstance(ov, dict) and ov.get("horizon") in ("FAST", "RUNNER"):
            return str(ov["horizon"])
        return "RUNNER" if sid in self.DEFAULT_RUNNER_SKILLS else "FAST"

    def runner_profile(self, skill_id: Optional[str] = None) -> dict[str, Any]:
        """Resolve Aggressive Runner (long-hold floating) SL/TP/Hold/Trailing settings."""
        cfg = self.get_settings()
        raw_prof = (cfg.get("modes") or {}).get("AGGRESSIVE") or copy.deepcopy(
            DEFAULT_MASTER_SETTINGS["modes"]["AGGRESSIVE"]
        )
        out: dict[str, Any] = {
            "enabled": bool(raw_prof.get("runner_enabled", True)),
            "dual_entry": bool(raw_prof.get("runner_dual_entry", False)),
            "promote_layer": bool(raw_prof.get("runner_promote_layer", True)),
            "require_htf_alignment": bool(raw_prof.get("runner_require_htf_alignment", True)),
            "sl_multiplier": float(raw_prof.get("runner_sl_multiplier", 1.4)),
            "min_rr": float(raw_prof.get("runner_min_rr", 2.0)),
            "min_tp_points": int(raw_prof.get("runner_min_tp_points", 800)),
            "be_trigger_points": int(raw_prof.get("runner_be_trigger_points", 140)),
            "be_lock_points": int(raw_prof.get("runner_be_lock_points", 15)),
            "trailing_distance_points": int(raw_prof.get("runner_trailing_distance_points", 110)),
            "trailing_step_points": int(raw_prof.get("runner_trailing_step_points", 25)),
            "time_stop_no_progress_seconds": int(raw_prof.get("runner_time_stop_no_progress_seconds", 900)),
            "time_stop_total_seconds": int(raw_prof.get("runner_time_stop_total_seconds", 14400)),
            "tp_follow_ratio": float(raw_prof.get("runner_tp_follow_ratio", 1.2)),
            "tp_lead_points": float(raw_prof.get("runner_tp_lead_points", 250)),
            "tp_extend_step_points": float(raw_prof.get("runner_tp_extend_step_points", 30)),
            "tp_max_distance_points": float(raw_prof.get("runner_tp_max_distance_points", 1800)),
        }
        if skill_id:
            sid = str(skill_id).strip().lower()
            ov = (raw_prof.get("skill_overrides") or {}).get(sid)
            if isinstance(ov, dict):
                for k in (
                    "min_tp_points",
                    "be_trigger_points",
                    "be_lock_points",
                    "trailing_distance_points",
                    "trailing_step_points",
                    "time_stop_no_progress_seconds",
                    "time_stop_total_seconds",
                ):
                    if k in ov and ov[k] is not None:
                        out[k] = int(ov[k])
        return out

    def allows_news_blackout(self, mode: str) -> bool:
        """Return True when the stored policy for `mode` permits trading during News BLACKOUT."""
        mode_u = str(mode).upper()
        prof = (self.get_settings().get("modes") or {}).get(mode_u)
        if not isinstance(prof, dict):
            return False
        return str(prof.get("max_news_risk") or "").upper() == "BLACKOUT"

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _opposes(bias: str, side: str) -> bool:
        b = str(bias).upper()
        return (side == "BUY" and b == "BEARISH") or (side == "SELL" and b == "BULLISH")

    def _recent_pnls(self, mode: str, limit: int = 8) -> list[float]:
        if str(mode).upper() == "AGGRESSIVE":
            return self.storage.get_recent_scalp_pnls(limit)
        snap = self.storage.get_latest_pnl()
        if snap is None or not snap.recent_trades:
            return self.storage.get_recent_scalp_pnls(limit)
        trades = sorted(snap.recent_trades, key=lambda t: t.time_utc, reverse=True)
        return [float(t.net_pnl) for t in trades[:limit]]

    @staticmethod
    def _loss_streak(pnls: list[float]) -> int:
        streak = 0
        for p in pnls:
            if p < 0:
                streak += 1
            else:
                break
        return streak

    @staticmethod
    def _news_age_minutes(news: NewsAssessment) -> Optional[float]:
        try:
            ts = datetime.fromisoformat(news.timestamp_utc.replace("Z", "+00:00"))
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=timezone.utc)
            return (datetime.now(timezone.utc) - ts).total_seconds() / 60.0
        except (ValueError, AttributeError):
            return None

    def _record(self, kind: str, mode: str, action: str, detail: str, extra: Optional[dict[str, Any]] = None) -> None:
        item: dict[str, Any] = {"kind": kind, "mode": mode, "action": action, "detail": detail}
        if extra:
            item.update(extra)
        try:
            self.storage.append_master_decision(item)
            self.storage.update_agent_status(
                MASTER_AGENT_ID,
                "ACTIVE",
                f"Mode {mode} · memutuskan {kind}",
                last_output=f"{action}: {detail}"[:180],
            )
        except Exception:  # persistence must never break trading
            logger.exception("[Master] gagal menyimpan keputusan")

    # ------------------------------------------------------------------ entry review
    def review_entry(
        self,
        *,
        mode: str,
        side: str,
        confidence: float,
        h1_bias: str,
        m5_bias: str,
        spread_points: int,
        max_spread_points: int,
        news: Optional[NewsAssessment],
        skill_votes: Optional[dict[str, dict[str, Any]]] = None,
        skill_id: Optional[str] = None,
        setup: str = "",
        allow_llm: bool = True,
    ) -> Optional[MasterVerdict]:
        """Return a verdict for a proposed entry, or None when the Master Agent is OFF for `mode`."""
        mode_u = str(mode).upper()
        prof = self.mode_profile(mode_u)
        if prof is None:
            return None

        side_u = str(side).upper()
        reasons: list[str] = []
        veto = False
        multiplier = 1.0

        if skill_id:
            sid = str(skill_id).strip().lower()
            ov = (prof.get("skill_overrides") or {}).get(sid)
            if isinstance(ov, dict) and ov.get("enabled") is False:
                veto = True
                reasons.append(f"Skill '{sid}' dinonaktifkan pada profil Master {mode_u}")

        if float(confidence) < float(prof["min_confidence"]):
            veto = True
            reasons.append(f"Confidence {float(confidence):.2f} < minimum {prof['min_confidence']:.2f}")

        if news is not None:
            rank = NEWS_RISK_RANK.get(str(news.risk_level).upper(), 0)
            allowed = NEWS_RISK_RANK.get(str(prof["max_news_risk"]).upper(), 1)
            blackout_allowed = allowed >= NEWS_RISK_RANK["BLACKOUT"]
            if not blackout_allowed and (news.block_new_trades or rank > allowed):
                veto = True
                reasons.append(f"Risiko berita {news.risk_level} melampaui batas {prof['max_news_risk']}")
            elif rank == NEWS_RISK_RANK["MEDIUM"] and allowed >= rank:
                multiplier = min(multiplier, float(prof["medium_risk_lot_multiplier"]))
                reasons.append(f"Risiko berita MEDIUM -> lot x{prof['medium_risk_lot_multiplier']}")
            if self._opposes(news.macro_bias, side_u):
                if prof["require_macro_alignment"]:
                    veto = True
                    reasons.append(f"Macro bias {news.macro_bias} berlawanan dengan {side_u}")
                else:
                    multiplier = min(multiplier, 0.75)
                    reasons.append(f"Macro bias {news.macro_bias} berlawanan -> lot x0.75")

        if prof["require_htf_alignment"]:
            if self._opposes(h1_bias, side_u) or self._opposes(m5_bias, side_u):
                veto = True
                reasons.append(f"Bias H1={h1_bias}/M5={m5_bias} tidak mendukung {side_u}")

        if max_spread_points > 0 and spread_points > float(prof["max_spread_ratio"]) * max_spread_points:
            veto = True
            reasons.append(
                f"Spread {spread_points} pts > {prof['max_spread_ratio']:.2f} x batas {max_spread_points} pts"
            )

        limit = int(prof["loss_streak_limit"])
        if limit > 0:
            streak = self._loss_streak(self._recent_pnls(mode_u))
            if streak >= limit:
                veto = True
                reasons.append(f"Rentetan loss {streak}x (batas {limit}) -> istirahat dulu")

        if skill_votes:
            # Cluster Max-Pooling (MAX per 4-Layer cluster instead of linear SUM) + Intra-Cluster Conflict Veto
            cluster_aligned: dict[str, float] = {}
            cluster_opposed: dict[str, float] = {}
            intra_conflicts: list[str] = []
            conflict_margin_w = float(getattr(self.settings, "gatekeeper_conflict_margin", 0.25)) * 10.0

            for sid_k, v in skill_votes.items():
                v_side = v.get("side")
                if not v_side:
                    continue
                cl = str(v.get("cluster") or SKILL_CLUSTER_MAP.get(str(sid_k), f"CUSTOM_{sid_k}"))
                w = float(v.get("weight", 0))
                if v_side == side_u:
                    cluster_aligned[cl] = max(cluster_aligned.get(cl, 0.0), w)
                else:
                    cluster_opposed[cl] = max(cluster_opposed.get(cl, 0.0), w)

            for cl in set(cluster_aligned) & set(cluster_opposed):
                if abs(cluster_aligned[cl] - cluster_opposed[cl]) < max(1.5, conflict_margin_w):
                    intra_conflicts.append(cl)

            aligned = sum(cluster_aligned.values())
            opposed = sum(cluster_opposed.values())
            if intra_conflicts:
                veto = True
                reasons.append(
                    f"Konflik internal klaster {', '.join(sorted(intra_conflicts))} "
                    f"(MAX searah {aligned:.0f} vs lawan {opposed:.0f})"
                )
            elif opposed > 0 and opposed >= aligned * float(prof["max_opposition_ratio"]):
                veto = True
                reasons.append(
                    f"Skill antar-klaster bertentangan (MAX searah {aligned:.0f} vs berlawanan {opposed:.0f})"
                )
            else:
                reasons.append(f"Konsensus klaster (MAX-pool): searah {aligned:.0f} vs berlawanan {opposed:.0f}")

        action: Literal["APPROVE", "REDUCE", "VETO"]
        if veto:
            action, multiplier = "VETO", 0.0
        elif multiplier < 0.999:
            action = "REDUCE"
        else:
            action = "APPROVE"

        used_llm = False
        if (
            not veto
            and allow_llm
            and prof["use_llm"]
            and self.gemini is not None
        ):
            try:
                llm = self._llm_opinion(
                    mode=mode_u,
                    side=side_u,
                    confidence=confidence,
                    h1_bias=h1_bias,
                    m5_bias=m5_bias,
                    spread_points=spread_points,
                    news=news,
                    skill_votes=skill_votes,
                    setup=setup,
                    findings=reasons,
                )
                used_llm = True
                reasons.append(f"CEO-LLM: {llm.decision} - {llm.rationale}")
                if llm.decision == "VETO":
                    action, multiplier = "VETO", 0.0
                elif llm.decision == "REDUCE":
                    multiplier = min(multiplier, float(llm.lot_multiplier))
                    action = "REDUCE"
            except Exception as exc:  # LLM is advisory only
                reasons.append(f"CEO-LLM tidak tersedia ({type(exc).__name__}); memakai aturan deterministik")

        verdict = MasterVerdict(
            action=action,
            lot_multiplier=round(multiplier, 2),
            reasons=reasons,
            mode=mode_u,
            used_llm=used_llm,
            summary=f"{action} {side_u} ({setup or 'setup'}): " + " | ".join(reasons[:4]),
        )
        self._record(
            "ENTRY",
            mode_u,
            action,
            verdict.summary,
            {"side": side_u, "lot_multiplier": verdict.lot_multiplier, "used_llm": used_llm},
        )
        return verdict

    def _llm_opinion(
        self,
        *,
        mode: str,
        side: str,
        confidence: float,
        h1_bias: str,
        m5_bias: str,
        spread_points: int,
        news: Optional[NewsAssessment],
        skill_votes: Optional[dict[str, dict[str, Any]]],
        setup: str,
        findings: list[str],
    ) -> MasterLLMVerdict:
        assert self.gemini is not None
        payload = {
            "mode": mode,
            "usulan": {"side": side, "confidence": confidence, "setup": setup},
            "bias": {"h1": h1_bias, "m5": m5_bias},
            "spread_points": spread_points,
            "news": news.model_dump() if news is not None else None,
            "skill_votes": skill_votes or {},
            "temuan_aturan_deterministik": findings,
            "performa_terbaru": self.storage.get_effectiveness_metrics(limit=10),
        }
        prompt = (
            "### USULAN ENTRY UNTUK DIPUTUSKAN ###\n"
            f"{json.dumps(payload, indent=2, default=str)}\n\n"
            "Putuskan APPROVE / REDUCE / VETO. Gunakan REDUCE bila ragu tetapi masih layak."
        )
        with llm_agent(MASTER_AGENT_ID, "gm_deliberation"):
            return self.gemini.generate_structured(
                model=self.settings.gemini_brain_model,
                system_instruction=MASTER_SYSTEM_PROMPT,
                prompt=prompt,
                schema_model=MasterLLMVerdict,
                temperature=0.1,
            )

    # ------------------------------------------------------------------ GM committee meeting
    def convene_meeting(
        self,
        *,
        mode: str,
        side: Optional[Literal["BUY", "SELL"]],
        tech_report: AgentReport,
        news_report: AgentReport,
        risk_report: AgentReport,
        skill_board: dict[str, Any],
        cost_governor: Optional["CostGovernor"] = None,
        skill_id: Optional[str] = None,
        account_is_real: bool = False,
        dry_run: bool = True,
    ) -> GMDecision:
        """Hold a team meeting: collect all reports, compute weighted score, consult LLM only in grey zone."""
        mode_u = str(mode).upper()
        prof = self.mode_profile(mode_u) or copy.deepcopy(DEFAULT_MASTER_SETTINGS["modes"][mode_u])
        meeting_id = datetime.now(timezone.utc).strftime("mtg_%Y%m%d_%H%M%S_%f")[:23]
        threshold = float(prof.get("execute_threshold", 0.42))
        margin = float(prof.get("grey_zone_margin", 0.12))
        min_rr = float(prof.get("min_rr_for_execute", 1.35))

        def _save_minutes(dec: GMDecision) -> GMDecision:
            for r in (news_report, tech_report, risk_report):
                try:
                    self.storage.save_agent_report(
                        agent_id=r.agent_id,
                        kind="REPORT",
                        stance=r.stance,
                        conviction=r.conviction,
                        veto=r.veto,
                        headline=r.headline,
                        payload={
                            "flags": r.flags,
                            "flag_penalties": r.flag_penalties,
                            "rr_ratio": r.rr_ratio,
                            "lot_size": r.lot_size,
                            "evidence": r.evidence,
                            "veto_reason": r.veto_reason,
                        },
                        cost_usd=r.cost_usd,
                        meeting_id=meeting_id,
                    )
                except Exception:
                    pass
            try:
                self.storage.save_agent_report(
                    agent_id=MASTER_AGENT_ID,
                    kind="DECISION",
                    stance=dec.side or "NEUTRAL",
                    conviction=max(0.0, min(1.0, dec.score)),
                    veto=(dec.action == "WAIT" and dec.vetoed_by is not None),
                    headline=dec.summary[:300],
                    payload=dec.model_dump(),
                    cost_usd=dec.cost_usd,
                    meeting_id=meeting_id,
                )
                self._record(
                    "MEETING",
                    mode_u,
                    dec.action,
                    dec.summary,
                    {
                        "meeting_id": meeting_id,
                        "side": dec.side,
                        "score": dec.score,
                        "threshold": dec.threshold,
                        "lot_multiplier": dec.lot_multiplier,
                        "used_llm": dec.used_llm,
                    },
                )
            except Exception:
                pass
            return dec

        if side not in ("BUY", "SELL"):
            dec = GMDecision(
                meeting_id=meeting_id,
                action="WAIT",
                score=0.0,
                threshold=threshold,
                reasons=["Tidak ada kandidat arah dari Technical Analyst maupun Skill Board."],
                summary="WAIT · Tidak ada kandidat arah market yang layak dirapatkan.",
            )
            return _save_minutes(dec)

        # 1. Hard vetoes (News BLACKOUT, Risk capital protection, Skill disabled, Loss streak)
        reasons: list[str] = []
        for r in (news_report, risk_report, tech_report):
            if r.veto:
                reason = r.veto_reason or (r.flags[0] if r.flags else f"Hard veto dari {r.agent_id}")
                dec = GMDecision(
                    meeting_id=meeting_id,
                    action="WAIT",
                    side=side,
                    score=-1.0,
                    threshold=threshold,
                    lot_multiplier=0.0,
                    vetoed_by=r.agent_id,
                    reasons=[f"{r.agent_id} VETO: {reason}"],
                    summary=f"VETO {side} oleh {r.agent_id}: {reason}",
                )
                return _save_minutes(dec)

        if skill_id:
            sid = str(skill_id).strip().lower()
            ov = (prof.get("skill_overrides") or {}).get(sid)
            if isinstance(ov, dict) and ov.get("enabled") is False:
                dec = GMDecision(
                    meeting_id=meeting_id,
                    action="WAIT",
                    side=side,
                    score=-1.0,
                    threshold=threshold,
                    lot_multiplier=0.0,
                    vetoed_by=MASTER_AGENT_ID,
                    reasons=[f"Skill '{sid}' dinonaktifkan di Master {mode_u}."],
                    summary=f"VETO {side}: skill '{sid}' OFF.",
                )
                return _save_minutes(dec)

        limit = int(prof.get("loss_streak_limit", 0))
        if limit > 0:
            streak = self._loss_streak(self._recent_pnls(mode_u))
            if streak >= limit:
                dec = GMDecision(
                    meeting_id=meeting_id,
                    action="WAIT",
                    side=side,
                    score=-1.0,
                    threshold=threshold,
                    lot_multiplier=0.0,
                    vetoed_by=MASTER_AGENT_ID,
                    reasons=[f"Rentetan loss {streak}x mencapai batas {limit} -> cooldown modal."],
                    summary=f"VETO {side}: rentetan loss {streak}x.",
                )
                return _save_minutes(dec)

        # 2. Weighted committee score
        w_tech = float(prof.get("weight_technical", 0.45))
        w_skill = float(prof.get("weight_skill_board", 0.30))
        w_news = float(prof.get("weight_news", 0.25))

        dir_tech = (
            1.0 if tech_report.stance == side else (-1.0 if tech_report.stance in ("BUY", "SELL") else 0.0)
        ) * float(tech_report.conviction)
        dir_news = (
            1.0 if news_report.stance == side else (-0.85 if news_report.stance in ("BUY", "SELL") else 0.0)
        ) * float(news_report.conviction)
        net_sb = float(skill_board.get("net_consensus", 0.0))
        dir_skill = net_sb if side == "BUY" else -net_sb

        rr = float(risk_report.rr_ratio or tech_report.rr_ratio or 0.0)
        rr_bonus = min(0.20, max(-0.15, (rr - min_rr) * 0.10)) if rr > 0 else -0.10
        penalty = float(tech_report.flag_penalties + news_report.flag_penalties + risk_report.flag_penalties)

        raw_score = (w_tech * dir_tech) + (w_skill * dir_skill) + (w_news * dir_news) + rr_bonus - penalty
        score = round(raw_score, 3)
        reasons.append(
            f"Skor GM={score:+.2f} (ambang {threshold:.2f}) [Tech={w_tech * dir_tech:+.2f}, "
            f"Skill={w_skill * dir_skill:+.2f}, News={w_news * dir_news:+.2f}, RR1:{rr:.2f}={rr_bonus:+.2f}, Flags=-{penalty:.2f}]"
        )
        for r in (tech_report, news_report, risk_report):
            reasons.extend(r.flags[:2])

        # 3. Clear PASS / WAIT (0 tokens) vs Grey-zone LLM deliberation
        action: Literal["EXECUTE", "REDUCE", "WAIT", "PENDING_CONFIRM"]
        lot_mult = 1.0
        used_llm = False
        gm_cost = 0.0

        if score >= threshold + margin:
            action = "EXECUTE"
            reasons.append("Skor di atas zona aman -> EXECUTE deterministik (hemat token).")
        elif score <= threshold - margin:
            action = "WAIT"
            lot_mult = 0.0
            reasons.append("Skor di bawah ambang minimum -> WAIT deterministik (hemat token).")
        else:
            # Grey zone: weigh intelligently with GM LLM if enabled and within CostGovernor budget
            gm_allowed = True
            gm_note = ""
            if cost_governor is not None:
                from cost_governor import PRIORITY_DECISION

                gm_allowed, gm_note = cost_governor.allow(MASTER_AGENT_ID, PRIORITY_DECISION)

            if prof.get("use_llm") and self.gemini is not None and gm_allowed:
                try:
                    llm_payload = {
                        "mode": mode_u,
                        "candidate_side": side,
                        "score": score,
                        "threshold": threshold,
                        "rr_ratio": rr,
                        "news_report": news_report.model_dump(),
                        "technical_report": tech_report.model_dump(),
                        "risk_report": risk_report.model_dump(),
                    }
                    with llm_agent(MASTER_AGENT_ID, "gm_grey_zone"):
                        verdict = self.gemini.generate_structured(
                            model=self.settings.gemini_brain_model,
                            system_instruction=(
                                MASTER_SYSTEM_PROMPT
                                + " Ini adalah zona abu-abu. Pertimbangkan Risk:Reward, dinamika market & flags: "
                                "APPROVE (eksekusi normal), REDUCE (eksekusi dengan lot lebih kecil), atau VETO (tunda/WAIT)."
                            ),
                            prompt=(
                                "### NOTULEN RAPAT TIM (ZONA ABU-ABU) ###\n"
                                f"{json.dumps(llm_payload, indent=2, default=str)}\n\n"
                                "Berikan keputusan GM terbaik."
                            ),
                            schema_model=MasterLLMVerdict,
                            temperature=0.15,
                        )
                    used_llm = True
                    reasons.append(f"GM-LLM (zona abu-abu): {verdict.decision} - {verdict.rationale}")
                    if verdict.decision == "VETO":
                        action, lot_mult = "WAIT", 0.0
                    elif verdict.decision == "REDUCE":
                        action, lot_mult = "REDUCE", round(float(verdict.lot_multiplier), 2)
                    else:
                        action, lot_mult = "EXECUTE", 1.0
                except Exception as exc:
                    reasons.append(f"GM-LLM gagal ({type(exc).__name__}); fallback ke skor GM.")
                    action, lot_mult = ("EXECUTE", 1.0) if score >= threshold else ("REDUCE", 0.6) if score >= threshold - 0.05 and rr >= min_rr + 0.4 else ("WAIT", 0.0)
            else:
                if cost_governor is not None and not gm_allowed:
                    reasons.append(f"CostGovernor hemat token: {gm_note}")
                if score >= threshold:
                    action, lot_mult = "EXECUTE", 0.85
                elif score >= threshold - 0.05 and rr >= min_rr + 0.4:
                    action, lot_mult = "REDUCE", 0.60
                    reasons.append(f"Zona abu-abu dengan RR atraktif (1:{rr:.2f}) -> REDUCE lot x0.60.")
                else:
                    action, lot_mult = "WAIT", 0.0

        if action in ("EXECUTE", "REDUCE") and prof.get("require_manual_confirm_real") and account_is_real and not dry_run:
            action = "PENDING_CONFIRM"
            reasons.append("Menunggu konfirmasi manual user di Web Dashboard (akun Real).")

        dec = GMDecision(
            meeting_id=meeting_id,
            action=action,
            side=side,
            score=score,
            threshold=threshold,
            lot_multiplier=lot_mult,
            used_llm=used_llm,
            reasons=reasons,
            summary=f"{action} {side} (skor {score:+.2f}/{threshold:.2f}, RR 1:{rr:.2f}): " + " | ".join(reasons[1:3]),
            cost_usd=gm_cost,
        )
        return _save_minutes(dec)

    # ------------------------------------------------------------------ position review
    def review_position(
        self,
        *,
        mode: str,
        pos: dict[str, Any],
        profit_pts: float,
        hold_seconds: float,
        be_locked: bool,
        h1_bias: str,
        m5_bias: str,
        news: Optional[NewsAssessment],
        now: Optional[datetime] = None,
    ) -> PositionVerdict:
        """Supervise an open position; may overrule the original decision when the market disagrees."""
        ticket = int(pos["ticket"])
        now = now or datetime.now(timezone.utc)

        last = self._last_review.get(ticket)
        if last is not None and (now - last).total_seconds() < REVIEW_INTERVAL_SECONDS:
            return PositionVerdict()
        self._last_review[ticket] = now

        mode_u = str(mode).upper()
        prof = self.mode_profile(mode_u)
        if prof is None or not prof["position_review"]:
            self._flip_counts.pop(ticket, None)
            return PositionVerdict()
        if hold_seconds < float(prof["min_hold_seconds"]):
            return PositionVerdict()

        side = str(pos.get("type", "")).upper()
        in_profit = profit_pts > 0.0

        # --- Thesis break: H1 and M5 both flipped against the position (debounced).
        broken = self._opposes(h1_bias, side) and self._opposes(m5_bias, side)
        if broken:
            self._flip_counts[ticket] = self._flip_counts.get(ticket, 0) + 1
        else:
            self._flip_counts.pop(ticket, None)
        if broken and self._flip_counts.get(ticket, 0) >= int(prof["confirm_reviews"]) and not be_locked:
            reason = (
                f"Thesis rusak: H1={h1_bias} & M5={m5_bias} berbalik melawan {side} "
                f"(profit {profit_pts:+.0f} pts)"
            )
            if in_profit:
                return PositionVerdict(action="TIGHTEN", reason=reason + " -> kunci profit di BE+")
            if prof["exit_on_thesis_break"]:
                return PositionVerdict(action="CLOSE", reason=reason + " -> keluar sebelum SL")

        # --- News shock (macro/micro) while a position is open.
        if news is not None:
            age = self._news_age_minutes(news)
            fresh = age is None or age <= NEWS_MAX_AGE_MINUTES
            rank = NEWS_RISK_RANK.get(str(news.risk_level).upper(), 0)
            if fresh and (rank >= NEWS_RISK_RANK["HIGH"] or news.block_new_trades):
                macro_against = self._opposes(news.macro_bias, side)
                if in_profit and prof["lock_profit_on_news_risk"] and not be_locked and (
                    macro_against or rank >= NEWS_RISK_RANK["BLACKOUT"]
                ):
                    return PositionVerdict(
                        action="TIGHTEN",
                        reason=f"Berita {news.risk_level} (macro {news.macro_bias}) -> amankan profit di BE+",
                    )
                if (
                    not in_profit
                    and macro_against
                    and rank >= NEWS_RISK_RANK["BLACKOUT"]
                    and prof["close_on_news_blackout_loss"]
                ):
                    return PositionVerdict(
                        action="CLOSE",
                        reason=f"BLACKOUT & macro {news.macro_bias} melawan {side} saat floating minus -> cut loss",
                    )
        return PositionVerdict()

    def log_position_action(self, mode: str, ticket: int, verdict: PositionVerdict, executed: bool) -> None:
        self._record(
            "POSITION",
            str(mode).upper(),
            verdict.action if executed else f"{verdict.action}_GAGAL",
            f"#{ticket}: {verdict.reason}",
            {"ticket": ticket},
        )
        self._flip_counts.pop(ticket, None)


def apply_lot_multiplier(lot: float, multiplier: float, volume_min: float, volume_step: float) -> float:
    """Scale `lot` by `multiplier`, floored to the broker volume step but never below volume_min."""
    if multiplier >= 0.999:
        return lot
    step = volume_step if volume_step > 0 else 0.01
    scaled = int((lot * multiplier) / step + 1e-9) * step
    scaled = max(volume_min, round(scaled, 8))
    return round(min(scaled, lot), 8)
