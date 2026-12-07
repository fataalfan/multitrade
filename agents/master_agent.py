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
from typing import Any, Literal, Optional

from pydantic import BaseModel, Field

from config import Settings
from gemini_client import GeminiStructuredClient
from models import NewsAssessment
from storage import BotStorage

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
}

_SKILL_OVERRIDE_SPECS: dict[str, tuple[Any, ...]] = {
    "enabled": ("bool",),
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
                if name == "skill_overrides" and isinstance(value, dict):
                    cur_ov = dict(new_raw["modes"][key].get("skill_overrides") or {})
                    for raw_sid, sfields in value.items():
                        sid = str(raw_sid).strip().lower()
                        if sfields is None:
                            cur_ov.pop(sid, None)
                        elif isinstance(sfields, dict):
                            merged_s = dict(cur_ov.get(sid) or {})
                            for sk, sv in sfields.items():
                                if sv is None or sv == "":
                                    merged_s.pop(sk, None)
                                elif sk in _SKILL_OVERRIDE_SPECS:
                                    merged_s[sk] = sv
                            if merged_s:
                                cur_ov[sid] = merged_s
                            else:
                                cur_ov.pop(sid, None)
                    new_raw["modes"][key]["skill_overrides"] = cur_ov
                elif name in new_raw["modes"][key]:
                    new_raw["modes"][key][name] = value
    return merge_master_settings(new_raw)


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
            if news.block_new_trades or rank > allowed:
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
            aligned = sum(float(v.get("weight", 0)) for v in skill_votes.values() if v.get("side") == side_u)
            opposed = sum(
                float(v.get("weight", 0))
                for v in skill_votes.values()
                if v.get("side") and v.get("side") != side_u
            )
            if opposed > 0 and opposed >= aligned * float(prof["max_opposition_ratio"]):
                veto = True
                reasons.append(
                    f"Skill saling bertentangan (searah bobot {aligned:.0f} vs berlawanan {opposed:.0f})"
                )
            else:
                reasons.append(f"Konsensus skill: searah {aligned:.0f} vs berlawanan {opposed:.0f}")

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
        return self.gemini.generate_structured(
            model=self.settings.gemini_brain_model,
            system_instruction=MASTER_SYSTEM_PROMPT,
            prompt=prompt,
            schema_model=MasterLLMVerdict,
            temperature=0.1,
        )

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
