"""Multi-Agent Team Protocol: AgentReport, Skill Board evaluator, and situational SL/TP/Hold."""

from __future__ import annotations

import logging
from typing import Any, Literal, Optional, Sequence

from pydantic import BaseModel, Field

from config import Settings
from decision_gatekeeper import (
    SKILL_CLUSTER_MAP,
    SkillSignal,
    _skill_weight_to_confidence,
    evaluate_non_overlapping_decision,
)
from models import MarketSnapshot, NewsAssessment, TradeSignal
from skill_manager import MANAGEMENT_CATEGORY_IDS, SkillManager
from strategies import (
    StrategyTrigger,
    evaluate_candlestick_patterns_category,
    evaluate_chart_patterns_category,
    evaluate_momentum_ema_category,
    evaluate_price_action_category,
    evaluate_rbr_dbd_category,
    evaluate_smc_category,
    evaluate_snr_category,
    evaluate_strict_execution_rules,
)

logger = logging.getLogger("xauusd_bot.team")

NON_ENTRY_SKILLS = MANAGEMENT_CATEGORY_IDS | {"aggressive_velocity_fsm"}


class AgentReport(BaseModel):
    """Standard report submitted by a specialist agent to the Master Agent (GM)."""

    agent_id: str
    stance: Literal["BUY", "SELL", "NEUTRAL"] = "NEUTRAL"
    conviction: float = Field(default=0.0, ge=0.0, le=1.0)
    veto: bool = False
    veto_reason: str = ""
    flags: list[str] = Field(default_factory=list)
    flag_penalties: float = Field(default=0.0, ge=0.0)
    proposed_side: Optional[Literal["BUY", "SELL"]] = None
    proposed_sl: Optional[float] = None
    proposed_tp: Optional[float] = None
    proposed_hold_profile: Literal["SHORT", "NORMAL", "EXTENDED"] = "NORMAL"
    setup_name: str = ""
    skill_id: str = ""
    rr_ratio: float = 0.0
    lot_size: float = 0.0
    risk_amount_usd: float = 0.0
    risk_percent: float = 0.0
    headline: str = ""
    evidence: dict[str, Any] = Field(default_factory=dict)
    cost_usd: float = 0.0


class GMDecision(BaseModel):
    """Master Agent (General Manager) committee verdict combining all specialist reports."""

    meeting_id: str
    action: Literal["EXECUTE", "REDUCE", "WAIT", "PENDING_CONFIRM"]
    side: Optional[Literal["BUY", "SELL"]] = None
    score: float = 0.0
    threshold: float = 0.45
    lot_multiplier: float = 1.0
    used_llm: bool = False
    vetoed_by: Optional[str] = None
    reasons: list[str] = Field(default_factory=list)
    summary: str = ""
    cost_usd: float = 0.0


def news_to_report(
    news: Optional[NewsAssessment],
    *,
    cost_usd: float = 0.0,
    allow_blackout: bool = False,
) -> AgentReport:
    """Convert NewsAssessment into an AgentReport for the GM committee."""
    if news is None:
        return AgentReport(
            agent_id="news_research",
            stance="NEUTRAL",
            conviction=0.0,
            headline="Belum ada data berita terbaru.",
            cost_usd=cost_usd,
        )

    stance: Literal["BUY", "SELL", "NEUTRAL"] = (
        "BUY"
        if news.macro_bias == "BULLISH"
        else ("SELL" if news.macro_bias == "BEARISH" else "NEUTRAL")
    )
    risk_lvl = str(news.risk_level).upper()
    conv_map = {"LOW": 0.40, "MEDIUM": 0.55, "HIGH": 0.72, "BLACKOUT": 0.85}
    conviction = conv_map.get(risk_lvl, 0.35) if stance != "NEUTRAL" else 0.15

    flags: list[str] = []
    penalty = 0.0
    hold_pref: Literal["SHORT", "NORMAL", "EXTENDED"] = "NORMAL"
    news_veto = False
    veto_reason = ""
    if news.block_new_trades:
        if allow_blackout:
            flags.append(f"BLACKOUT berita Tier-1 ({risk_lvl}) diizinkan kebijakan Master (-0.05)")
            penalty = 0.05
            hold_pref = "SHORT"
        else:
            news_veto = True
            veto_reason = f"News Blackout ({risk_lvl}): {news.sources_summary[:140]}"
            flags.append(f"BLACKOUT berita Tier-1 ({risk_lvl})")
    elif risk_lvl == "HIGH":
        flags.append("Risiko berita HIGH: hold dipersingkat & BE+ dipercepat (-0.15)")
        penalty = 0.15
        hold_pref = "SHORT"
    elif risk_lvl == "MEDIUM":
        flags.append("Risiko berita MEDIUM (-0.05)")
        penalty = 0.05

    return AgentReport(
        agent_id="news_research",
        stance=stance,
        conviction=conviction,
        veto=news_veto,
        veto_reason=veto_reason,
        flags=flags,
        flag_penalties=penalty,
        proposed_hold_profile=hold_pref,
        headline=f"Risk={risk_lvl} · Macro={news.macro_bias} · {news.sources_summary[:110]}",
        evidence={
            "risk_level": risk_lvl,
            "macro_bias": news.macro_bias,
            "block_new_trades": bool(news.block_new_trades),
            "upcoming_events": list(news.upcoming_events[:5]),
            "timestamp_utc": news.timestamp_utc,
        },
        cost_usd=cost_usd,
    )


def _eval_one_skill(
    cat: dict[str, Any],
    *,
    rates_by_tf: dict[str, Sequence[dict[str, Any]]],
    trading_mode: str,
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    point: float,
    used_ids: set[str],
) -> Optional[StrategyTrigger]:
    cid = str(cat.get("id") or "")
    h4 = rates_by_tf.get("H4") or ()
    h1 = rates_by_tf.get("H1") or ()
    m15 = rates_by_tf.get("M15") or ()
    m5 = rates_by_tf.get("M5") or ()
    m1 = rates_by_tf.get("M1") or ()
    if cid == "smc" and h1 and m5 and m1:
        return evaluate_smc_category(
            cat=cat, h1_rates=h1, m5_rates=m5, m1_rates=m1, m15_rates=m15,
            bid=bid, ask=ask, prev_bid=prev_bid, prev_ask=prev_ask,
            point=point, used_zone_ids=used_ids,
        )
    if cid == "snr" and h1 and m5 and m1:
        return evaluate_snr_category(
            cat=cat, h1_rates=h1, m5_rates=m5, m1_rates=m1, h4_rates=h4,
            bid=bid, ask=ask, prev_bid=prev_bid, prev_ask=prev_ask,
            point=point, used_zone_ids=used_ids,
        )
    if cid == "price_action" and m1:
        return evaluate_price_action_category(
            cat=cat, m1_rates=m1, bid=bid, ask=ask,
            prev_bid=prev_bid, prev_ask=prev_ask, used_zone_ids=used_ids,
        )
    if cid == "momentum_ema" and m1:
        return evaluate_momentum_ema_category(
            cat=cat, m1_rates=m1, bid=bid, ask=ask,
            prev_bid=prev_bid, prev_ask=prev_ask, point=point, used_zone_ids=used_ids,
        )
    if cid == "strict_execution_rules" and h4 and h1 and m15:
        return evaluate_strict_execution_rules(
            cat=cat, h4_rates=h4, h1_rates=h1, m15_rates=m15,
            bid=bid, ask=ask, point=point, used_zone_ids=used_ids,
        )
    if cid == "chart_patterns" and h1 and m5 and m1:
        return evaluate_chart_patterns_category(
            cat=cat, h1_rates=h1, m5_rates=m5, m1_rates=m1,
            bid=bid, ask=ask, point=point, used_zone_ids=used_ids,
        )
    if cid == "candlestick_patterns" and (m5 or m1):
        return evaluate_candlestick_patterns_category(
            cat=cat, m5_rates=m5, m1_rates=m1,
            bid=bid, ask=ask, prev_bid=prev_bid, prev_ask=prev_ask,
            point=point, used_zone_ids=used_ids,
        )
    if cid == "rbr_dbd" and (m5 or m1):
        return evaluate_rbr_dbd_category(
            cat=cat, h1_rates=h1, m5_rates=m5, m1_rates=m1,
            trading_mode=trading_mode, bid=bid, ask=ask,
            prev_bid=prev_bid, prev_ask=prev_ask, point=point, used_zone_ids=used_ids,
        )
    return None


def evaluate_skill_board(
    settings: Settings,
    snapshot: MarketSnapshot,
    *,
    rates_by_tf: Optional[dict[str, Sequence[dict[str, Any]]]] = None,
    trading_mode: str = "CONSERVATIVE",
    used_zone_ids: Optional[set[str]] = None,
    prev_bid: Optional[float] = None,
    prev_ask: Optional[float] = None,
) -> dict[str, Any]:
    """Run all active entry skills deterministically (0 tokens) for Technical Analyst & GM."""
    mode_u = str(trading_mode).upper()
    mgr = SkillManager(settings)
    cats = [
        c
        for c in mgr.list_categories()
        if c.get("enabled")
        and c.get("id") not in NON_ENTRY_SKILLS
        and (c.get("use_in_conservative") if mode_u == "CONSERVATIVE" else c.get("use_in_aggressive"))
    ]
    cats.sort(key=lambda c: int(c.get("weight", 5)), reverse=True)

    tf_rates: dict[str, Sequence[dict[str, Any]]] = {
        "H4": (rates_by_tf or {}).get("H4") or (snapshot.h4.recent_candles if snapshot.h4 else ()),
        "H1": (rates_by_tf or {}).get("H1") or snapshot.h1.recent_candles or (),
        "M15": (rates_by_tf or {}).get("M15") or (snapshot.m15.recent_candles if snapshot.m15 else ()),
        "M5": (rates_by_tf or {}).get("M5") or snapshot.m5.recent_candles or (),
        "M1": (rates_by_tf or {}).get("M1") or snapshot.m1.recent_candles or (),
    }
    used = used_zone_ids or set()

    votes: dict[str, dict[str, Any]] = {}
    triggers: list[StrategyTrigger] = []
    skill_signals: list[SkillSignal] = []

    # Structural Layer-1 Bias from H1/M5 snapshot trend labels
    h1_side = _structure_side(snapshot.h1.trend_label)
    m5_side = _structure_side(snapshot.m5.trend_label)
    htf_regime: Literal["TRENDING", "RANGING"] = (
        "TRENDING" if (h1_side is not None and m5_side in (h1_side, None)) else "RANGING"
    )
    if h1_side is not None:
        struct_conf = 0.90 if m5_side == h1_side else (0.78 if m5_side is None else 0.65)
        skill_signals.append(
            SkillSignal(
                skill_id="htf_structure",
                name="HTF Structure Bias",
                cluster="BIAS",
                direction=h1_side,
                confidence=struct_conf,
                reason=f"H1={snapshot.h1.trend_label}, M5={snapshot.m5.trend_label}",
            )
        )
    elif m5_side is not None:
        skill_signals.append(
            SkillSignal(
                skill_id="htf_structure",
                name="M5 Structure Bias",
                cluster="BIAS",
                direction=m5_side,
                confidence=0.74,
                reason=f"H1=NEUTRAL, M5={snapshot.m5.trend_label}",
            )
        )

    # Compute cluster-capped max possible weight (MAX per cluster, NOT linear SUM!)
    cluster_cap_map: dict[str, int] = {}
    for cat in cats:
        cl = SKILL_CLUSTER_MAP.get(str(cat.get("id") or ""), "TRIGGER")
        w = max(1, int(cat.get("weight", 5)))
        cluster_cap_map[cl] = max(cluster_cap_map.get(cl, 0), w)
    total_w = sum(cluster_cap_map.values()) or 1

    cluster_buy_max: dict[str, float] = {}
    cluster_sell_max: dict[str, float] = {}

    for cat in cats:
        cid = str(cat["id"])
        w = int(cat.get("weight", 5))
        cl = SKILL_CLUSTER_MAP.get(cid, "TRIGGER")
        trig: Optional[StrategyTrigger] = None
        try:
            trig = _eval_one_skill(
                cat,
                rates_by_tf=tf_rates,
                trading_mode=mode_u,
                bid=snapshot.bid,
                ask=snapshot.ask,
                prev_bid=prev_bid,
                prev_ask=prev_ask,
                point=snapshot.point or 0.01,
                used_ids=used,
            )
        except Exception as exc:
            logger.debug("Skill '%s' error skipped cleanly: %s", cid, exc)
        if trig is not None:
            triggers.append(trig)
            if trig.side == "BUY":
                cluster_buy_max[cl] = max(cluster_buy_max.get(cl, 0.0), float(w))
            else:
                cluster_sell_max[cl] = max(cluster_sell_max.get(cl, 0.0), float(w))
            q_bonus = 0.04 if ("OB+FVG" in trig.reason or "STRICT" in trig.reason) else 0.0
            skill_signals.append(
                SkillSignal(
                    skill_id=cid,
                    name=str(cat.get("name") or cid),
                    cluster=cl,
                    direction=trig.side,
                    confidence=_skill_weight_to_confidence(w, bonus=q_bonus),
                    reason=trig.reason,
                    trigger=trig,
                )
            )
            votes[cid] = {
                "side": trig.side,
                "weight": w,
                "cluster": cl,
                "reason": trig.reason,
                "zone_id": trig.zone_id,
            }
        else:
            votes[cid] = {"side": None, "weight": w, "cluster": cl}

    # Max-pooled cluster totals prevent 3 candle skills from triple-counting
    buy_w = sum(cluster_buy_max.values())
    sell_w = sum(cluster_sell_max.values())

    enabled_clusters: set[str] = {"BIAS"}
    for cat in cats:
        cl = SKILL_CLUSTER_MAP.get(str(cat["id"]))
        if cl in ("ZONE", "TRIGGER"):
            enabled_clusters.add(cl)

    conflict_margin = float(getattr(settings, "gatekeeper_conflict_margin", 0.25))
    min_conf_score = float(getattr(settings, "gatekeeper_min_confluence_score", 0.70))
    layered = evaluate_non_overlapping_decision(
        skill_signals,
        conflict_margin=conflict_margin,
        min_score=min_conf_score,
        htf_regime=htf_regime,
        enabled_clusters=enabled_clusters,
    )

    dominant_side: Optional[Literal["BUY", "SELL"]] = None
    best_trigger: Optional[StrategyTrigger] = None
    if layered.code.startswith("VETO"):
        # Hard conflict inside a cluster or lower layer fighting top-down Bias -> NO_TRADE
        dominant_side = None
        best_trigger = None
    elif layered.approved and layered.direction in ("BUY", "SELL"):
        dominant_side = layered.direction  # type: ignore[assignment]
        best_trigger = layered.representative_trigger
    elif buy_w > sell_w and buy_w > 0 and not (sell_w > 0 and abs(buy_w - sell_w) / float(total_w) < 0.15):
        # Partial layer signal (e.g. Zone touched awaiting trigger) only if it does not oppose Layer-1 Bias
        if h1_side in (None, "BUY"):
            dominant_side = "BUY"
            best_trigger = layered.representative_trigger or next((t for t in triggers if t.side == "BUY"), None)
    elif sell_w > buy_w and sell_w > 0 and not (buy_w > 0 and abs(buy_w - sell_w) / float(total_w) < 0.15):
        if h1_side in (None, "SELL"):
            dominant_side = "SELL"
            best_trigger = layered.representative_trigger or next((t for t in triggers if t.side == "SELL"), None)

    net_ratio = (buy_w - sell_w) / float(total_w)
    triggered_strength = (
        layered.score
        if layered.score > 0
        else min(1.0, max(buy_w, sell_w) / float(max(8, min(total_w, 20))))
    )

    return {
        "mode": mode_u,
        "active_skills": [str(c["id"]) for c in cats],
        "votes": votes,
        "buy_weight": buy_w,
        "sell_weight": sell_w,
        "total_weight": total_w,
        "dominant_side": dominant_side,
        "net_consensus": round(net_ratio, 3),
        "triggered_strength": round(triggered_strength, 3),
        "best_trigger": best_trigger,
        "triggers_count": len(triggers),
        "layered": {
            "approved": layered.approved,
            "direction": layered.direction,
            "score": layered.score,
            "threshold": layered.threshold,
            "code": layered.code,
            "reason": layered.reason,
            "stage": layered.stage.value,
            "clusters": layered.cluster_summary,
        },
    }


def _structure_side(label: str) -> Optional[Literal["BUY", "SELL"]]:
    u = str(label or "").upper()
    if u == "BULLISH":
        return "BUY"
    if u == "BEARISH":
        return "SELL"
    return None


def _compute_sl_tp_from_context(
    *,
    side: Literal["BUY", "SELL"],
    entry_px: float,
    point: float,
    digits: int,
    settings: Settings,
    exec_prof: dict[str, Any],
    snapshot: MarketSnapshot,
    trigger: Optional[StrategyTrigger],
) -> tuple[float, float]:
    min_sl = max(float(settings.min_sl_price_distance), float(settings.min_sl_points) * point)
    max_sl = float(settings.max_sl_price_distance)
    atr_sl = max(snapshot.m5.atr_14 * 1.4, snapshot.h1.atr_14 * 0.45, min_sl)
    min_tp_floor = int(exec_prof.get("min_tp_points", settings.hard_tp_points)) * point
    buffer_px = (snapshot.spread_points + settings.sl_buffer_points) * point

    if trigger is not None and trigger.sl_distance_override and trigger.tp_distance_override:
        sl_dist = min(max(trigger.sl_distance_override, min_sl), max_sl)
        tp_dist = max(trigger.tp_distance_override, sl_dist * settings.min_rr_ratio, min_tp_floor)
    elif trigger is not None:
        raw_sl = (
            entry_px - (trigger.sl_anchor_low - buffer_px)
            if side == "BUY"
            else (trigger.sl_anchor_high + buffer_px) - entry_px
        )
        sl_dist = min(max(raw_sl, min_sl), max_sl)
        tp_dist = max(sl_dist * max(settings.min_rr_ratio, 1.5), min_tp_floor)
    else:
        sl_dist = min(max(atr_sl, min_sl), max_sl)
        tp_dist = max(sl_dist * max(settings.min_rr_ratio, 1.5), min_tp_floor)

    if side == "BUY":
        return round(entry_px - sl_dist, digits), round(entry_px + tp_dist, digits)
    return round(entry_px + sl_dist, digits), round(entry_px - tp_dist, digits)


def build_technical_report(
    settings: Settings,
    snapshot: MarketSnapshot,
    skill_board: dict[str, Any],
    *,
    llm_signal: Optional[TradeSignal] = None,
    exec_prof: Optional[dict[str, Any]] = None,
    cost_usd: float = 0.0,
) -> tuple[AgentReport, TradeSignal]:
    """Merge Skill Board + MTF structure + optional Analyst LLM into (AgentReport, TradeSignal).

    Key design rule: Technical Analyst is NOT a hard gatekeeper when timeframes diverge;
    divergences become weighted soft flags so Master Agent (GM) can evaluate risk vs reward.
    """
    prof = exec_prof or {"min_tp_points": settings.hard_tp_points}
    point = snapshot.point or 0.01
    digits = snapshot.digits or 2

    h1_side = _structure_side(snapshot.h1.trend_label)
    m5_side = _structure_side(snapshot.m5.trend_label)
    m1_side = _structure_side(snapshot.m1.trend_label)
    sb_side: Optional[Literal["BUY", "SELL"]] = skill_board.get("dominant_side")
    best_trig: Optional[StrategyTrigger] = skill_board.get("best_trigger")

    flags: list[str] = []
    penalty = 0.0

    # Determine candidate side without hard-blocking on MTF conflict
    cand_side: Optional[Literal["BUY", "SELL"]] = None
    source_label = "SkillBoard"
    setup_name = best_trig.category_id.upper() + "_SKILL" if best_trig else "MTF_CONFLUENCE"
    skill_id = best_trig.category_id if best_trig else "smc"

    if llm_signal is not None and llm_signal.action in ("BUY", "SELL"):
        cand_side = llm_signal.action
        setup_name = llm_signal.setup_name or setup_name
        source_label = "LLM+SkillBoard"
    elif best_trig is not None and sb_side is not None:
        cand_side = sb_side
        source_label = f"SkillBoard:{best_trig.category_id}"
        if llm_signal is not None and llm_signal.action == "WAIT":
            flags.append(f"Analyst LLM konservatif WAIT; diteruskan ke GM oleh Skill {best_trig.category_id} (-0.08)")
            penalty += 0.08
    elif h1_side is not None and (m5_side == h1_side or m1_side == h1_side):
        cand_side = h1_side
        setup_name = f"H1_{snapshot.h1.trend_label}_PULLBACK"
        source_label = "MTF_Bias"
        if llm_signal is not None and llm_signal.action == "WAIT":
            flags.append("Analyst LLM memberi WAIT karena pull-back belum searah penuh; kandidat dikirim ke GM (-0.10)")
            penalty += 0.10

    if cand_side is None:
        sig = llm_signal or TradeSignal(
            action="WAIT",
            confidence=0.2,
            setup_name="NO_CLEAR_STRUCTURE",
            h1_bias=snapshot.h1.trend_label,
            m5_structure=f"M5 {snapshot.m5.trend_label}",
            m1_trigger=f"M1 {snapshot.m1.trend_label} (tidak ada skill trigger)",
            reasoning="Belum ada trigger skill aktif dan struktur H1/M5/M1 belum memberi bias dominan.",
        )
        rep = AgentReport(
            agent_id="technical_analyst",
            stance="NEUTRAL",
            conviction=0.15,
            flags=["Tidak ada trigger skill maupun bias HTF yang jelas"],
            setup_name=sig.setup_name,
            skill_id=skill_id,
            headline=f"NEUTRAL · H1={snapshot.h1.trend_label} M5={snapshot.m5.trend_label} M1={snapshot.m1.trend_label}",
            evidence={
                "skill_board_triggers": skill_board.get("triggers_count", 0),
                "votes": skill_board.get("votes", {}),
                "used_llm": llm_signal is not None,
            },
            cost_usd=cost_usd,
        )
        return rep, sig

    # Soft alignment check (never a hard block)
    if h1_side and h1_side != cand_side:
        flags.append(f"Melawan bias H1 ({snapshot.h1.trend_label}) (-0.16)")
        penalty += 0.16
    if m5_side and m5_side != cand_side:
        flags.append(f"M5 belum searah ({snapshot.m5.trend_label}) (-0.10)")
        penalty += 0.10
    elif m5_side is None:
        flags.append("M5 masih ranging/netral (-0.06)")
        penalty += 0.06
    if m1_side and m1_side != cand_side:
        flags.append(f"M1 belum konfirmasi ({snapshot.m1.trend_label}) (-0.06)")
        penalty += 0.06

    # Conviction calibration
    base_conv = 0.50
    if llm_signal is not None and llm_signal.action == cand_side:
        base_conv = max(0.45, float(llm_signal.confidence))
    elif best_trig is not None:
        base_conv = 0.62 + 0.25 * float(skill_board.get("triggered_strength", 0.0))
    else:
        base_conv = 0.54
    if sb_side == cand_side:
        base_conv = min(0.95, base_conv + 0.10)
    elif sb_side is not None and sb_side != cand_side:
        flags.append(f"Skill Board condong ke {sb_side} (-0.18)")
        penalty += 0.18
        base_conv = max(0.30, base_conv - 0.15)
    conviction = round(max(0.25, min(0.95, base_conv)), 2)

    entry_px = snapshot.ask if cand_side == "BUY" else snapshot.bid
    sl_px: Optional[float] = llm_signal.stop_loss if (llm_signal and llm_signal.action == cand_side) else None
    tp_px: Optional[float] = llm_signal.take_profit if (llm_signal and llm_signal.action == cand_side) else None

    if sl_px is None or tp_px is None or (
        cand_side == "BUY" and not (sl_px < entry_px < tp_px)
    ) or (
        cand_side == "SELL" and not (tp_px < entry_px < sl_px)
    ):
        sl_px, tp_px = _compute_sl_tp_from_context(
            side=cand_side,
            entry_px=entry_px,
            point=point,
            digits=digits,
            settings=settings,
            exec_prof=prof,
            snapshot=snapshot,
            trigger=best_trig,
        )

    sl_dist = abs(entry_px - sl_px)
    tp_dist = abs(tp_px - entry_px)
    rr = round((tp_dist / sl_dist) if sl_dist > 0 else 0.0, 2)

    reason_parts = [
        f"[{source_label}] H1={snapshot.h1.trend_label}, M5={snapshot.m5.trend_label}, M1={snapshot.m1.trend_label}"
    ]
    if best_trig:
        reason_parts.append(best_trig.reason)
    if llm_signal and llm_signal.reasoning:
        reason_parts.append(llm_signal.reasoning)

    out_signal = TradeSignal(
        action=cand_side,
        confidence=conviction,
        setup_name=setup_name,
        entry_price=round(entry_px, digits),
        stop_loss=sl_px,
        take_profit=tp_px,
        h1_bias=snapshot.h1.trend_label,
        m5_structure=(llm_signal.m5_structure if llm_signal else f"M5 {snapshot.m5.trend_label}"),
        m1_trigger=(best_trig.reason if best_trig else (llm_signal.m1_trigger if llm_signal else f"M1 {snapshot.m1.trend_label}")),
        reasoning=" | ".join(reason_parts)[:500],
    )

    rep = AgentReport(
        agent_id="technical_analyst",
        stance=cand_side,
        conviction=conviction,
        flags=flags,
        flag_penalties=round(penalty, 3),
        proposed_side=cand_side,
        proposed_sl=sl_px,
        proposed_tp=tp_px,
        proposed_hold_profile="EXTENDED" if (h1_side == cand_side and m5_side == cand_side) else "NORMAL",
        setup_name=setup_name,
        skill_id=skill_id,
        rr_ratio=rr,
        headline=f"{cand_side} ({conviction:.0%}) · {setup_name} · RR 1:{rr:.2f} · {source_label}",
        evidence={
            "source": source_label,
            "h1_bias": snapshot.h1.trend_label,
            "m5_bias": snapshot.m5.trend_label,
            "m1_bias": snapshot.m1.trend_label,
            "skill_board": {
                "dominant_side": sb_side,
                "net_consensus": skill_board.get("net_consensus"),
                "triggers_count": skill_board.get("triggers_count"),
                "votes": skill_board.get("votes"),
            },
            "used_llm": llm_signal is not None,
        },
        cost_usd=cost_usd,
    )
    return rep, out_signal


def compute_situational_sl_tp_hold(
    *,
    side: Literal["BUY", "SELL"],
    entry_px: float,
    base_sl: float,
    base_tp: float,
    point: float,
    digits: int,
    settings: Settings,
    exec_prof: dict[str, Any],
    snapshot: MarketSnapshot,
    news: Optional[NewsAssessment],
    net_score: float,
    threshold: float,
) -> dict[str, Any]:
    """Adapt SL, TP, BE+, Trailing SL and max Hold time to ATR, News risk, and GM conviction."""
    sl_dist = abs(entry_px - base_sl)
    tp_dist = abs(base_tp - entry_px)
    min_sl = max(float(settings.min_sl_price_distance), float(settings.min_sl_points) * point)
    max_sl = float(settings.max_sl_price_distance)
    min_tp_floor = int(exec_prof.get("min_tp_points", settings.hard_tp_points)) * point

    atr_m5 = float(snapshot.m5.atr_14 or 2.5)
    atr_ratio = atr_m5 / 2.5  # ~1.0 in normal London/NY XAUUSD M5 conditions
    hold_mult = 1.0
    be_mult = 1.0
    trail_mult = 1.0
    notes: list[str] = []

    if atr_ratio > 1.35:
        sl_dist = min(max_sl, max(min_sl, sl_dist * 1.15))
        tp_dist = max(tp_dist * 1.15, sl_dist * settings.min_rr_ratio)
        trail_mult *= 1.15
        notes.append(f"ATR tinggi ({atr_m5:.2f}) -> SL/TP diperlebar x1.15")
    elif atr_ratio < 0.70:
        sl_dist = max(min_sl, sl_dist * 0.90)
        notes.append(f"ATR rendah ({atr_m5:.2f}) -> SL dirapatkan x0.90")

    risk_lvl = str(news.risk_level).upper() if news else "LOW"
    if risk_lvl == "HIGH":
        hold_mult *= 0.65
        be_mult *= 0.75
        notes.append("Berita HIGH -> Hold dipersingkat x0.65, BE+ lebih cepat")
    elif news is not None and (
        (side == "BUY" and news.macro_bias == "BULLISH")
        or (side == "SELL" and news.macro_bias == "BEARISH")
    ) and net_score >= threshold + 0.15:
        hold_mult *= 1.35
        trail_mult *= 1.15
        notes.append("Konfluensi GM tinggi + searah makro -> Hold diperpanjang x1.35")
    elif (
        _structure_side(snapshot.h1.trend_label) == side
        and _structure_side(snapshot.m5.trend_label) == side
        and net_score >= threshold + 0.12
    ):
        hold_mult *= 1.25
        notes.append("Tren HTF searah + skor kuat -> Hold diperpanjang x1.25")

    tp_dist = max(tp_dist, min_tp_floor, sl_dist * settings.min_rr_ratio)
    if side == "BUY":
        final_sl = round(entry_px - sl_dist, digits)
        final_tp = round(entry_px + tp_dist, digits)
    else:
        final_sl = round(entry_px + sl_dist, digits)
        final_tp = round(entry_px - tp_dist, digits)

    return {
        "sl": final_sl,
        "tp": final_tp,
        "rr_ratio": round(tp_dist / sl_dist, 2) if sl_dist > 0 else 0.0,
        "be_trigger_points": max(15, int(round(int(exec_prof["be_trigger_points"]) * be_mult))),
        "be_lock_points": int(exec_prof["be_lock_points"]),
        "trailing_distance_points": max(15, int(round(int(exec_prof["trailing_distance_points"]) * trail_mult))),
        "trailing_step_points": int(exec_prof["trailing_step_points"]),
        "time_stop_no_progress_seconds": max(30, int(round(int(exec_prof["time_stop_no_progress_seconds"]) * hold_mult))),
        "time_stop_total_seconds": max(90, int(round(int(exec_prof["time_stop_total_seconds"]) * hold_mult))),
        "hold_multiplier": round(hold_mult, 2),
        "notes": notes,
    }
