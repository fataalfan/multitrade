"""Institutional Anti-Pucuk Decision Gatekeeper, 3-Stage Execution FSM, and 4-Layer Non-Overlapping Aggregator.

Implements the MultiTrade Technical Engineering Brief plus 4 XAUUSD Quant Refinements:
1. Adaptive Premium/Discount (Strict in RANGING + Sweep required; Active Impulse Dealing Range in TRENDING).
2. Stateful Zone Touch Memory (TTL window bridging Layer 2 POI touch and Layer 3 candle-close trigger).
3. Armed Retrace Execution (TTL virtual limit at 50% FVG/OB/EMA21) with Falling-Knife protection.
4. Global Spatial & Temporal Anti-Stacking Guard (>= 1.0x ATR_M5 across all skills & layering).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from enum import Enum
from typing import Any, Literal, Optional, Sequence

from indicators import compute_atr, compute_ema
from smc import (
    StructureResult,
    detect_fvgs,
    detect_order_blocks,
    detect_structure_bias,
    detect_swings,
)
from strategies import StrategyTrigger


Direction = Literal["BUY", "SELL", "NEUTRAL"]
ClusterName = Literal["BIAS", "ZONE", "TRIGGER", "FULL_PIPELINE", "ISOLATED"]


class GateAction(str, Enum):
    REJECT = "REJECT"
    WAIT_STATE = "WAIT_STATE"
    MARKET_EXEC = "MARKET_EXEC"
    PLACE_LIMIT_RETRACE = "PLACE_LIMIT_RETRACE"


class ExecutionStage(str, Enum):
    BIAS_READY = "BIAS_READY"
    WAIT_RETRACE_OR_SWEEP = "WAIT_RETRACE_OR_SWEEP"
    ARMED_EXECUTION = "ARMED_EXECUTION"


# Canonical 4-Layer mapping of MultiTrade's 12 skills (Layer 4 management skills are excluded from voting)
SKILL_CLUSTER_MAP: dict[str, ClusterName] = {
    # Layer 1: Regime & Directional Bias (cannot fire entry alone when Zone/Trigger layers are active)
    "htf_structure": "BIAS",
    "momentum_ema": "BIAS",
    # Layer 2: Point of Interest / Structural Value Area (SNR = H4/H1 major, SMC + RBR/DBD = M15/M5/M1 micro)
    "smc": "ZONE",
    "snr": "ZONE",
    "rbr_dbd": "ZONE",
    # Layer 3: Precision Entry Trigger inside touched Zone (consolidated max-pooled trigger cluster)
    "price_action": "TRIGGER",
    "candlestick_patterns": "TRIGGER",
    "chart_patterns": "TRIGGER",
    "micro_sweep_rejection": "TRIGGER",
    # Self-contained 4-step institutional pipeline (H4 EMA50/200 -> H1 Fresh OB/Fib -> M15 2-of-3 -> RR>=2)
    "strict_execution_rules": "FULL_PIPELINE",
    # Isolated anomaly / velocity tracks (never mixed into trend/SMC voting pool)
    "arbitrade": "ISOLATED",
    "aggressive_velocity_fsm": "ISOLATED",
}


@dataclass(frozen=True)
class GatekeeperConfig:
    """Tunable thresholds for the Anti-Pucuk Decision Gatekeeper & 4-Layer Aggregator."""

    enabled: bool = True
    max_extension_atr: float = 1.35
    exhaustion_body_atr: float = 1.80
    min_opposing_room_atr: float = 1.50
    min_layer_atr_m5: float = 1.00
    retrace_ttl_bars: int = 5
    conflict_margin: float = 0.25
    min_confluence_score: float = 0.70
    trending_value_ceiling_pct: float = 0.72
    trending_pullback_ext_cap: float = 0.95
    falling_knife_body_atr: float = 1.65
    min_inter_entry_seconds: int = 12


def gatekeeper_config_from_settings(settings: Any) -> GatekeeperConfig:
    """Build GatekeeperConfig from resolved application Settings (with safe fallback defaults)."""
    cooldown_sec = int(getattr(settings, "trade_cooldown_seconds", 20) or 20)
    return GatekeeperConfig(
        enabled=bool(getattr(settings, "gatekeeper_enabled", True)),
        max_extension_atr=float(getattr(settings, "gatekeeper_max_extension_atr", 1.35)),
        exhaustion_body_atr=float(getattr(settings, "gatekeeper_exhaustion_body_atr", 1.80)),
        min_opposing_room_atr=float(getattr(settings, "gatekeeper_min_opposing_atr", 1.50)),
        min_layer_atr_m5=float(getattr(settings, "gatekeeper_min_layer_atr", 1.00)),
        retrace_ttl_bars=int(getattr(settings, "gatekeeper_retrace_ttl_bars", 5)),
        conflict_margin=float(getattr(settings, "gatekeeper_conflict_margin", 0.25)),
        min_confluence_score=float(getattr(settings, "gatekeeper_min_confluence_score", 0.70)),
        min_inter_entry_seconds=max(5, min(60, max(10, cooldown_sec // 2))),
    )


@dataclass(frozen=True)
class SkillSignal:
    """Normalized non-overlapping signal produced by an individual skill inside its assigned layer."""

    skill_id: str
    name: str
    cluster: ClusterName
    direction: Direction
    confidence: float  # 0.0 .. 1.0
    reason: str = ""
    trigger: Optional[StrategyTrigger] = None


@dataclass(frozen=True)
class MarketState:
    """Snapshot of structural location, volatility extension, and confluence for anti-pucuk evaluation."""

    direction: Literal["BUY", "SELL"]
    price: float
    ema21: float
    atr14: float
    last_candle_body: float
    swing_high_htf: float
    swing_low_htf: float
    dist_to_opposing_poi: float
    htf_regime: Literal["TRENDING", "RANGING"]
    sweep_confirmed: bool
    retrace_zone_price: float
    skill_score: float
    atr14_m5: float = 0.0
    is_falling_knife: bool = False
    micro_rejection_confirmed: bool = True


@dataclass
class TouchedZoneMemory:
    """Remembers a valid Layer-2 POI touch across 3-5 M1 candles while awaiting Layer-3 trigger close."""

    zone_id: str
    category_id: str
    category_name: str
    side: Literal["BUY", "SELL"]
    zone_low: float
    zone_high: float
    retrace_price: float
    sl_anchor_low: float
    sl_anchor_high: float
    confidence: float
    reason: str
    weight: int
    touched_at: datetime
    expires_at: datetime
    sl_distance_override: Optional[float] = None
    tp_distance_override: Optional[float] = None


@dataclass
class ArmedRetraceOrder:
    """Virtual Limit / Armed Retrace setup created when a valid signal fires during an overextended spike."""

    setup_id: str
    zone_id: str
    category_id: str
    category_name: str
    side: Literal["BUY", "SELL"]
    target_price: float
    tolerance_price: float
    zone_low: float
    zone_high: float
    sl_anchor_low: float
    sl_anchor_high: float
    skill_score: float
    weight: int
    base_reason: str
    gate_note: str
    created_at: datetime
    expires_at: datetime
    ttl_bars: int


@dataclass
class LayeredDecisionResult:
    """Output of the 4-Layer Non-Overlapping Skill Aggregator."""

    direction: Direction
    score: float
    threshold: float
    approved: bool
    code: str
    reason: str
    stage: ExecutionStage
    representative_trigger: Optional[StrategyTrigger] = None
    cluster_summary: dict[str, dict[str, Any]] = field(default_factory=dict)
    active_zone_memory: Optional[TouchedZoneMemory] = None


@dataclass
class GatekeeperDecision:
    """Final verdict from the Decision Gatekeeper + 3-Stage Execution State Machine."""

    action: GateAction
    stage: ExecutionStage
    code: str
    reason: str
    trigger: Optional[StrategyTrigger] = None
    target_price: Optional[float] = None
    score: float = 0.0
    extension_ratio: float = 0.0
    equilibrium: float = 0.0
    htf_regime: str = "RANGING"
    dist_to_opposing_atr: float = 99.0
    diagnostics: dict[str, Any] = field(default_factory=dict)


def _skill_weight_to_confidence(weight: int, bonus: float = 0.0) -> float:
    """Map user skill weight (1..10) + setup quality bonus into [0.45, 1.00] confidence."""
    w = max(1, min(10, int(weight)))
    base = 0.52 + (w / 10.0) * 0.43  # weight 7 -> 0.821, weight 8 -> 0.864, weight 9 -> 0.907, weight 10 -> 0.95
    return round(min(1.0, max(0.0, base + bonus)), 3)


def resolve_cluster_max_pool(
    items: Sequence[SkillSignal],
    *,
    conflict_margin: float = 0.25,
) -> tuple[str, float, bool, Optional[SkillSignal]]:
    """Max-pooling per cluster (MAX instead of SUM) + Conflict Margin veto."""
    valid = [x for x in items if x.direction in ("BUY", "SELL") and x.confidence > 0]
    if not valid:
        return "NEUTRAL", 0.0, False, None

    buy_items = [x for x in valid if x.direction == "BUY"]
    sell_items = [x for x in valid if x.direction == "SELL"]
    best_buy = max(buy_items, key=lambda x: x.confidence) if buy_items else None
    best_sell = max(sell_items, key=lambda x: x.confidence) if sell_items else None
    buy_max = best_buy.confidence if best_buy else 0.0
    sell_max = best_sell.confidence if best_sell else 0.0

    if buy_max > 0 and sell_max > 0 and abs(buy_max - sell_max) < conflict_margin:
        return "CONFLICT", round(max(buy_max, sell_max), 3), True, None

    if buy_max >= sell_max and best_buy is not None:
        return "BUY", round(buy_max, 3), False, best_buy
    assert best_sell is not None
    return "SELL", round(sell_max, 3), False, best_sell


def evaluate_non_overlapping_decision(
    signals: Sequence[SkillSignal],
    *,
    conflict_margin: float = 0.25,
    min_score: float = 0.70,
    htf_regime: Literal["TRENDING", "RANGING"] = "TRENDING",
    enabled_clusters: Optional[set[str]] = None,
) -> LayeredDecisionResult:
    """Evaluate 4-Layer hierarchical decision using MAX cluster capping & top-down layer dominance."""
    # 0. Check Self-Contained Full-Pipeline (STRICT EXECUTION RULES) or Isolated Track first
    full_pipe = [s for s in signals if s.cluster == "FULL_PIPELINE" and s.direction in ("BUY", "SELL")]
    if full_pipe:
        fp_dir, fp_score, fp_conflict, fp_best = resolve_cluster_max_pool(
            full_pipe, conflict_margin=conflict_margin
        )
        if fp_conflict:
            return LayeredDecisionResult(
                direction="NEUTRAL",
                score=0.0,
                threshold=min_score,
                approved=False,
                code="VETO_CONFLICT",
                reason="VETO: Konflik arah pada FULL_PIPELINE",
                stage=ExecutionStage.BIAS_READY,
            )
        if fp_best is not None and fp_score >= min_score:
            return LayeredDecisionResult(
                direction=fp_best.direction,
                score=fp_score,
                threshold=min_score,
                approved=True,
                code="APPROVED_FULL_PIPELINE",
                reason=f"APPROVED: {fp_best.name} lolos 4-tahap penuh (skor {fp_score:.2f})",
                stage=ExecutionStage.ARMED_EXECUTION,
                representative_trigger=fp_best.trigger,
                cluster_summary={"FULL_PIPELINE": {"dir": fp_dir, "score": fp_score, "skill": fp_best.skill_id}},
            )

    clusters: dict[str, list[SkillSignal]] = {"BIAS": [], "ZONE": [], "TRIGGER": []}
    isolated: list[SkillSignal] = []
    for s in signals:
        if s.direction == "NEUTRAL":
            continue
        if s.cluster in clusters:
            clusters[s.cluster].append(s)
        elif s.cluster == "ISOLATED":
            isolated.append(s)

    bias_dir, bias_score, bias_conflict, bias_best = resolve_cluster_max_pool(
        clusters["BIAS"], conflict_margin=conflict_margin
    )
    zone_dir, zone_score, zone_conflict, zone_best = resolve_cluster_max_pool(
        clusters["ZONE"], conflict_margin=conflict_margin
    )
    trig_dir, trig_score, trig_conflict, trig_best = resolve_cluster_max_pool(
        clusters["TRIGGER"], conflict_margin=conflict_margin
    )

    summary = {
        "BIAS": {"dir": bias_dir, "score": bias_score, "skill": bias_best.skill_id if bias_best else None},
        "ZONE": {"dir": zone_dir, "score": zone_score, "skill": zone_best.skill_id if zone_best else None},
        "TRIGGER": {"dir": trig_dir, "score": trig_score, "skill": trig_best.skill_id if trig_best else None},
    }

    if bias_conflict or zone_conflict or trig_conflict:
        conflict_layers = [
            k
            for k, flag in (("BIAS", bias_conflict), ("ZONE", zone_conflict), ("TRIGGER", trig_conflict))
            if flag
        ]
        return LayeredDecisionResult(
            direction="NEUTRAL",
            score=0.0,
            threshold=min_score,
            approved=False,
            code="VETO_CLUSTER_CONFLICT",
            reason=f"VETO: Konflik sinyal BUY vs SELL dalam klaster {', '.join(conflict_layers)}",
            stage=ExecutionStage.BIAS_READY,
            cluster_summary=summary,
        )

    # Determine which clusters are actually enabled in user configuration
    active_cl = enabled_clusters if enabled_clusters is not None else {"BIAS", "ZONE", "TRIGGER"}
    need_zone = "ZONE" in active_cl
    need_trig = "TRIGGER" in active_cl

    eff_threshold = round(min(0.92, min_score + (0.04 if htf_regime == "RANGING" else 0.0)), 3)

    if bias_dir not in ("BUY", "SELL"):
        # Isolated strategy track can still operate independently if enabled and non-conflicting
        if isolated:
            iso_dir, iso_score, iso_conf, iso_best = resolve_cluster_max_pool(
                isolated, conflict_margin=conflict_margin
            )
            if not iso_conf and iso_best is not None and iso_score >= eff_threshold:
                return LayeredDecisionResult(
                    direction=iso_best.direction,
                    score=iso_score,
                    threshold=eff_threshold,
                    approved=True,
                    code="APPROVED_ISOLATED_TRACK",
                    reason=f"APPROVED (Isolated Track): {iso_best.name} ({iso_score:.2f})",
                    stage=ExecutionStage.ARMED_EXECUTION,
                    representative_trigger=iso_best.trigger,
                    cluster_summary=summary,
                )
        return LayeredDecisionResult(
            direction="NEUTRAL",
            score=0.0,
            threshold=eff_threshold,
            approved=False,
            code="WAIT_NO_BIAS",
            reason="Layer 1 (Regime & Bias) masih NEUTRAL — menunggu arah struktur H4/H1/M5",
            stage=ExecutionStage.BIAS_READY,
            cluster_summary=summary,
        )

    # Enforce Top-Down Dominance across enabled layers
    if need_zone and zone_dir != bias_dir:
        reason = (
            f"Layer 1 Bias={bias_dir} siap, menunggu harga masuk Zona POI Layer 2 (SMC/SNR)"
            if zone_dir == "NEUTRAL"
            else f"NOT_ALIGNED: Zona Layer 2 ({zone_dir}) melawan Bias Layer 1 ({bias_dir})"
        )
        return LayeredDecisionResult(
            direction="NEUTRAL",
            score=round(0.35 * bias_score, 3),
            threshold=eff_threshold,
            approved=False,
            code="WAIT_ZONE_POI" if zone_dir == "NEUTRAL" else "VETO_LAYER_MISALIGNED",
            reason=reason,
            stage=ExecutionStage.BIAS_READY,
            cluster_summary=summary,
        )

    if need_trig and trig_dir != bias_dir:
        reason = (
            f"Zona POI {bias_dir} aktif ({zone_best.skill_id if zone_best else 'POI'}), menunggu konfirmasi Layer 3 Trigger (Rejection/PA/Sweep)"
            if trig_dir == "NEUTRAL"
            else f"NOT_ALIGNED: Trigger Layer 3 ({trig_dir}) melawan Bias/Zona ({bias_dir})"
        )
        return LayeredDecisionResult(
            direction="NEUTRAL",
            score=round(0.35 * bias_score + (0.35 * zone_score if need_zone else 0.0), 3),
            threshold=eff_threshold,
            approved=False,
            code="WAIT_TRIGGER_CONFIRM" if trig_dir == "NEUTRAL" else "VETO_TRIGGER_AGAINST_BIAS",
            reason=reason,
            stage=ExecutionStage.WAIT_RETRACE_OR_SWEEP,
            cluster_summary=summary,
        )

    # Compute weighted max-pooled confluence score (re-normalized cleanly if user disabled a layer)
    w_bias = 0.35
    w_zone = 0.35 if need_zone else 0.0
    w_trig = 0.30 if need_trig else 0.0
    w_sum = w_bias + w_zone + w_trig
    raw_score = (w_bias * bias_score) + (w_zone * zone_score) + (w_trig * trig_score)
    final_score = round(raw_score / w_sum if w_sum > 0 else 0.0, 3)

    # Prefer Layer-2 structural zone trigger as the anchor for zone_id & SL (prevents 1-min candle SL noise & zone re-entry)
    rep_trig: Optional[StrategyTrigger] = None
    if zone_best is not None and zone_best.trigger is not None:
        zt = zone_best.trigger
        tt = trig_best.trigger if trig_best is not None else None
        merged_reason = zt.reason
        if tt is not None and tt.category_id != zt.category_id:
            merged_reason = f"[4-Layer L1:{bias_dir} + L2:{zt.category_id.upper()} + L3:{tt.category_id.upper()}] {zt.reason} | Trigger: {tt.reason}"
        rep_trig = StrategyTrigger(
            category_id=zt.category_id,
            category_name=zt.category_name,
            side=zt.side,
            zone_id=zt.zone_id,
            sl_anchor_low=min(zt.sl_anchor_low, tt.sl_anchor_low) if (tt and zt.side == "BUY") else zt.sl_anchor_low,
            sl_anchor_high=max(zt.sl_anchor_high, tt.sl_anchor_high) if (tt and zt.side == "SELL") else zt.sl_anchor_high,
            reason=merged_reason,
            weight=zt.weight,
            sl_distance_override=zt.sl_distance_override,
            tp_distance_override=zt.tp_distance_override,
        )
    elif trig_best is not None and trig_best.trigger is not None:
        rep_trig = trig_best.trigger
    else:
        bias_with_trig = [
            x.trigger
            for x in sorted(clusters["BIAS"], key=lambda s: s.confidence, reverse=True)
            if x.direction == bias_dir and x.trigger is not None
        ]
        if bias_with_trig:
            rep_trig = bias_with_trig[0]

    if final_score >= eff_threshold:
        return LayeredDecisionResult(
            direction=bias_dir,  # type: ignore[arg-type]
            score=final_score,
            threshold=eff_threshold,
            approved=True,
            code="APPROVED_4LAYER",
            reason=(
                f"APPROVED: Lapisan selaras ({bias_dir}) tanpa double-counting "
                f"[Bias={bias_score:.2f}, Zone={zone_score:.2f}, Trigger={trig_score:.2f} -> Skor={final_score:.2f}]"
            ),
            stage=ExecutionStage.ARMED_EXECUTION,
            representative_trigger=rep_trig,
            cluster_summary=summary,
        )

    return LayeredDecisionResult(
        direction="NEUTRAL",
        score=final_score,
        threshold=eff_threshold,
        approved=False,
        code="SCORE_LOW",
        reason=f"SCORE_LOW: Skor konfluensi 4-Layer {final_score:.2f} < ambang {eff_threshold:.2f}",
        stage=ExecutionStage.WAIT_RETRACE_OR_SWEEP,
        representative_trigger=rep_trig,
        cluster_summary=summary,
    )


def anti_pucuk_gatekeeper(
    s: MarketState,
    cfg: Optional[GatekeeperConfig] = None,
) -> tuple[GateAction, str, Optional[float]]:
    """Stateless Anti-Pucuk Decision Gatekeeper (PDF Section 1.3 + Quant Refinements #1 & #3)."""
    c = cfg or GatekeeperConfig()
    if not c.enabled:
        return GateAction.MARKET_EXEC, "GATEKEEPER_OFF: Bypass", s.price

    atr_ref = max(s.atr14, 1e-6)
    atr_m5_ref = max(s.atr14_m5 if s.atr14_m5 > 0 else s.atr14, 1e-6)
    span = max(s.swing_high_htf - s.swing_low_htf, 0.0)
    eq = (s.swing_high_htf + s.swing_low_htf) / 2.0
    extension_ratio = abs(s.price - s.ema21) / atr_ref
    is_exhaustion_candle = s.last_candle_body > (c.exhaustion_body_atr * atr_ref)

    # 1. Adaptive Premium / Discount Location Validation (Refinement #1)
    if span > atr_ref * 0.5:
        pos_in_range = (s.price - s.swing_low_htf) / span  # 0.0 = low, 0.5 = eq, 1.0 = high
        if s.htf_regime == "RANGING":
            if s.direction == "BUY" and s.price > eq:
                return (
                    GateAction.REJECT,
                    f"VETO_PREMIUM_BUY: BUY di zona Premium ({s.price:.2f} > Eq {eq:.2f}) saat HTF Ranging",
                    None,
                )
            if s.direction == "SELL" and s.price < eq:
                return (
                    GateAction.REJECT,
                    f"VETO_DISCOUNT_SELL: SELL di zona Discount ({s.price:.2f} < Eq {eq:.2f}) saat HTF Ranging",
                    None,
                )
        else:
            # TRENDING: allow shallow trend continuation pullback near EMA21, but reject extreme pucuk/dasar
            if s.direction == "BUY" and pos_in_range > c.trending_value_ceiling_pct and extension_ratio > c.trending_pullback_ext_cap:
                return (
                    GateAction.PLACE_LIMIT_RETRACE,
                    (
                        f"TREND_PUCUK_GUARD: Harga BUY di puncak range ({pos_in_range * 100:.0f}%) "
                        f"& ekstensi {extension_ratio:.2f}x ATR -> Tahan ke Zona Retrace {s.retrace_zone_price:.2f} (TTL {c.retrace_ttl_bars} bar)"
                    ),
                    s.retrace_zone_price,
                )
            if s.direction == "SELL" and pos_in_range < (1.0 - c.trending_value_ceiling_pct) and extension_ratio > c.trending_pullback_ext_cap:
                return (
                    GateAction.PLACE_LIMIT_RETRACE,
                    (
                        f"TREND_DASAR_GUARD: Harga SELL di dasar range ({pos_in_range * 100:.0f}%) "
                        f"& ekstensi {extension_ratio:.2f}x ATR -> Tahan ke Zona Retrace {s.retrace_zone_price:.2f} (TTL {c.retrace_ttl_bars} bar)"
                    ),
                    s.retrace_zone_price,
                )

    # 2. Opposing Room Validation (Resistance / Support / Opposing OB wall)
    if s.dist_to_opposing_poi < (c.min_opposing_room_atr * atr_m5_ref):
        ratio_opp = s.dist_to_opposing_poi / atr_m5_ref
        return (
            GateAction.REJECT,
            f"VETO_OPPOSING_POI: Ruang gerak ke POI lawan terlalu dekat ({ratio_opp:.2f}x < {c.min_opposing_room_atr:.2f}x ATR_M5)",
            None,
        )

    # 3. Strict Liquidity Sweep Requirement in RANGING HTF
    if s.htf_regime == "RANGING" and not s.sweep_confirmed:
        return (
            GateAction.REJECT,
            "VETO_RANGING_NO_SWEEP: HTF Ranging tanpa konfirmasi liquidity sweep / rejection ekstrem",
            None,
        )

    # 4. Overextension ATR & Impulsive Candle Exhaustion -> Convert to Armed Retrace (No-FOMO)
    if extension_ratio > c.max_extension_atr or is_exhaustion_candle:
        why = (
            f"Extension {extension_ratio:.2f}x > {c.max_extension_atr:.2f}x ATR"
            if extension_ratio > c.max_extension_atr
            else f"Candle Exhaustion {s.last_candle_body / atr_ref:.2f}x > {c.exhaustion_body_atr:.2f}x ATR"
        )
        return (
            GateAction.PLACE_LIMIT_RETRACE,
            f"OVEREXTENDED ({why}): Tahan Market Order -> Armed Retrace @ {s.retrace_zone_price:.2f} (TTL {c.retrace_ttl_bars} bar)",
            s.retrace_zone_price,
        )

    # 5. Falling-Knife Protection on Retrace Entry (Refinement #3)
    if s.is_falling_knife and not s.micro_rejection_confirmed:
        return (
            GateAction.WAIT_STATE,
            "FALLING_KNIFE_GUARD: Momentum candle lawan masih tajam, menunggu rejection wick/tick",
            s.retrace_zone_price,
        )

    # 6. Final Confluence Score Gate
    if s.skill_score >= c.min_confluence_score:
        return (
            GateAction.MARKET_EXEC,
            f"APPROVED: Value area valid (Ext {extension_ratio:.2f}x ATR, Skor {s.skill_score:.2f})",
            s.price,
        )

    return (
        GateAction.REJECT,
        f"SCORE_LOW: Konfluensi skill {s.skill_score:.2f} < {c.min_confluence_score:.2f}",
        None,
    )


def check_anti_stacking_guard(
    *,
    side: Literal["BUY", "SELL"],
    ref_price: float,
    open_positions: Sequence[dict[str, Any]],
    atr_m5: float,
    point: float,
    now_utc: datetime,
    cfg: Optional[GatekeeperConfig] = None,
    last_open_time: Optional[datetime] = None,
) -> tuple[bool, str]:
    """Global Spatial & Temporal Anti-Stacking Guard across ALL skills & Smart Layering (Refinement #4)."""
    c = cfg or GatekeeperConfig()
    if not c.enabled or not open_positions:
        return True, "OK"

    # 1. Block accidental cross-skill opposing positions (hedging conflict)
    for pos in open_positions:
        p_side = str(pos.get("type") or pos.get("side") or "").upper()
        if p_side in ("BUY", "SELL") and p_side != side:
            return (
                False,
                f"VETO_OPPOSING_POSITION: Posisi {p_side} masih aktif (#{pos.get('ticket', '-')}), blokir sinyal {side} berlawanan.",
            )

    # 2. Temporal Inter-Entry Guard (stops 250ms rapid-fire double entries across different skills)
    min_gap = max(3, int(c.min_inter_entry_seconds))
    if last_open_time is not None and (now_utc - last_open_time).total_seconds() < min_gap:
        rem = int(min_gap - (now_utc - last_open_time).total_seconds())
        return (
            False,
            f"VETO_INTER_ENTRY_GAP: Jeda antar-open masih aktif ({max(1, rem)}s tersisa dari minimal {min_gap}s).",
        )

    for pos in open_positions:
        raw_t = pos.get("time_utc")
        if raw_t:
            try:
                opened_dt = datetime.fromisoformat(str(raw_t).replace("Z", "+00:00"))
                if opened_dt.tzinfo is None:
                    opened_dt = opened_dt.replace(tzinfo=timezone.utc)
                elapsed = (now_utc - opened_dt).total_seconds()
                if 0 <= elapsed < min_gap:
                    return (
                        False,
                        f"VETO_INTER_ENTRY_GAP: Order baru saja dibuka {elapsed:.0f}s lalu (< {min_gap}s anti-burst).",
                    )
            except ValueError:
                pass

    # 3. Spatial Distance Guard: >= 1.0x ATR_M5 from nearest open position
    min_floor_px = max(35.0 * max(point, 0.0001), 0.35 if point >= 0.01 else 0.0)
    req_dist = max(c.min_layer_atr_m5 * atr_m5, min_floor_px) if atr_m5 > 0 else min_floor_px

    same_side_prices = [
        float(pos["price_open"])
        for pos in open_positions
        if pos.get("price_open") is not None and str(pos.get("type") or pos.get("side") or "").upper() == side
    ]
    if same_side_prices:
        nearest_dist = min(abs(ref_price - px) for px in same_side_prices)
        if nearest_dist < req_dist:
            atr_note = f"{c.min_layer_atr_m5:.2f}x ATR_M5 (${req_dist:.2f})" if atr_m5 > 0 else f"${req_dist:.2f}"
            return (
                False,
                (
                    f"VETO_ANTI_STACKING: Jarak ke posisi {side} aktif terdekat hanya ${nearest_dist:.2f} "
                    f"(< minimal {atr_note})."
                ),
            )

    return True, "OK"


def _compute_tf_atr_ema21(rates: Sequence[dict[str, Any]]) -> tuple[float, float]:
    """Return (atr14, ema21) on closed bars (with safe fallback for short synthetic series)."""
    if not rates:
        return 0.0, 0.0
    closed = list(rates[:-1]) if len(rates) > 4 else list(rates)
    closes = [float(r["close"]) for r in closed]
    highs = [float(r["high"]) for r in closed]
    lows = [float(r["low"]) for r in closed]
    ema21 = compute_ema(closes, min(21, max(3, len(closes))))
    if len(closed) >= 3:
        period = min(14, max(2, len(closed) - 1))
        atr14 = compute_atr(highs, lows, closes, period)
    else:
        atr14 = max(highs) - min(lows) if highs else 0.0
    if atr14 <= 0 and highs and lows:
        atr14 = sum(h - l for h, l in zip(highs, lows)) / max(1, len(highs))
    return float(atr14), float(ema21)


def _detect_recent_liquidity_sweep(
    rates: Sequence[dict[str, Any]],
    side: Literal["BUY", "SELL"],
) -> bool:
    """Return True if recent closed bars swept a prior micro swing low/high or printed a strong rejection pin."""
    if len(rates) < 7:
        return False
    closed = list(rates[:-1]) if len(rates) > 7 else list(rates)
    recent_bars = closed[-3:]
    prior_bars = closed[-18:-3]
    if len(prior_bars) < 3:
        return False

    prior_low = min(float(r["low"]) for r in prior_bars)
    prior_high = max(float(r["high"]) for r in prior_bars)

    for bar in recent_bars:
        o, h, l, c = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
        body = max(abs(c - o), 0.02)
        lower_wick = min(o, c) - l
        upper_wick = h - max(o, c)
        if side == "BUY":
            if l < prior_low and c > prior_low:
                return True
            if l <= prior_low + body * 0.5 and lower_wick >= body * 1.8 and c >= o:
                return True
        else:
            if h > prior_high and c < prior_high:
                return True
            if h >= prior_high - body * 0.5 and upper_wick >= body * 1.8 and c <= o:
                return True
    return False


def _compute_dist_to_opposing_poi(
    *,
    side: Literal["BUY", "SELL"],
    ref_price: float,
    h1_rates: Sequence[dict[str, Any]],
    m5_rates: Sequence[dict[str, Any]],
    atr_m5: float,
    htf_regime: Literal["TRENDING", "RANGING"] = "TRENDING",
    h1_bias: str = "NEUTRAL",
) -> float:
    """Measure price distance to genuine opposing HTF Supply/Demand walls (ignoring minor pullback pivots in aligned H1 trend)."""
    opposing_bias: Literal["BULLISH", "BEARISH"] = "BEARISH" if side == "BUY" else "BULLISH"
    h1_aligned_with_side = (side == "BUY" and h1_bias == "BULLISH") or (side == "SELL" and h1_bias == "BEARISH")
    min_noise_gap = max(0.25 * atr_m5, 0.20)
    max_sync_drift = 12.0 * max(atr_m5, 1.5)
    candidates: list[float] = []

    # 1. Opposing Order Blocks ahead of price:
    # When H1 structure is ALREADY aligned with `side` in TRENDING regime, minor 2-bar counter-pullback candles
    # on H1 are continuation pivots (external liquidity targets), NOT opposing institutional walls.
    if not (htf_regime == "TRENDING" and h1_aligned_with_side):
        tf_list: tuple[Sequence[dict[str, Any]], ...] = (
            (h1_rates, m5_rates) if htf_regime == "RANGING" else (h1_rates,)
        )
        for tf_rates in tf_list:
            if len(tf_rates) < 16:
                continue
            if abs(float(tf_rates[-1]["close"]) - ref_price) > max_sync_drift:
                continue
            obs = detect_order_blocks(tf_rates, bias_filter=opposing_bias, lookback=min(60, len(tf_rates)))
            for z in obs:
                if side == "BUY" and z.low > ref_price + min_noise_gap:
                    candidates.append(z.low - ref_price)
                elif side == "SELL" and z.high < ref_price - min_noise_gap:
                    candidates.append(ref_price - z.high)

    # 2. Unbroken H1 range ceiling/floor swings strictly ahead of price (enforced in RANGING regime)
    if htf_regime == "RANGING" and len(h1_rates) >= 20 and abs(float(h1_rates[-1]["close"]) - ref_price) <= max_sync_drift:
        closed_h1 = list(h1_rates[:-1])
        h1_swings = detect_swings(h1_rates[-80:], left=2, right=2)
        offset = max(0, len(closed_h1) - 79)
        for sw in h1_swings:
            abs_idx = offset + sw.index
            later_bars = closed_h1[abs_idx + 1 :]
            if side == "BUY" and sw.kind == "HIGH" and sw.price > ref_price + min_noise_gap:
                broken = any(float(b["close"]) > sw.price for b in later_bars)
                if not broken:
                    candidates.append(sw.price - ref_price)
            elif side == "SELL" and sw.kind == "LOW" and sw.price < ref_price - min_noise_gap:
                broken = any(float(b["close"]) < sw.price for b in later_bars)
                if not broken:
                    candidates.append(ref_price - sw.price)

    return round(min(candidates), 4) if candidates else 999.0


def _compute_retrace_target(
    *,
    side: Literal["BUY", "SELL"],
    ref_price: float,
    ema21_m1: float,
    atr14_m1: float,
    m1_rates: Sequence[dict[str, Any]],
    m5_rates: Sequence[dict[str, Any]],
    rep_trigger: Optional[StrategyTrigger],
    digits: int = 2,
) -> float:
    """Compute optimal non-pucuk retrace price (50% FVG/OB midpoint, 61.8% impulse retrace, or EMA21)."""
    bias: Literal["BULLISH", "BEARISH"] = "BULLISH" if side == "BUY" else "BEARISH"
    # 1. Nearest unmitigated M1 or M5 FVG / OB midpoint below (for BUY) or above (for SELL)
    for tf_rates in (m1_rates, m5_rates):
        if len(tf_rates) < 6:
            continue
        zones = detect_fvgs(tf_rates, bias_filter=bias, lookback=30) + detect_order_blocks(
            tf_rates, bias_filter=bias, lookback=30
        )
        valid_mids = []
        for z in zones:
            mid = (z.low + z.high) / 2.0
            if side == "BUY" and (ref_price - 3.5 * atr14_m1) <= mid < ref_price:
                valid_mids.append(mid)
            elif side == "SELL" and ref_price < mid <= (ref_price + 3.5 * atr14_m1):
                valid_mids.append(mid)
        if valid_mids:
            chosen = max(valid_mids) if side == "BUY" else min(valid_mids)
            return round(chosen, digits)

    # 2. Anchor from trigger zone if below/above current stretched price
    if rep_trigger is not None:
        anchor_mid = (rep_trigger.sl_anchor_low + rep_trigger.sl_anchor_high) / 2.0
        if side == "BUY" and (ref_price - 4.0 * atr14_m1) <= anchor_mid < ref_price:
            return round(anchor_mid, digits)
        if side == "SELL" and ref_price < anchor_mid <= (ref_price + 4.0 * atr14_m1):
            return round(anchor_mid, digits)

    # 3. Dynamic EMA21 pullback target
    if ema21_m1 > 0:
        if side == "BUY" and ema21_m1 < ref_price:
            return round(ema21_m1 + 0.25 * atr14_m1, digits)
        if side == "SELL" and ema21_m1 > ref_price:
            return round(ema21_m1 - 0.25 * atr14_m1, digits)

    fallback = ref_price - 0.8 * atr14_m1 if side == "BUY" else ref_price + 0.8 * atr14_m1
    return round(fallback, digits)


class DecisionGatekeeper:
    """Stateful 3-Stage Execution FSM + 4-Layer Non-Overlapping Aggregator + Anti-Pucuk Gatekeeper."""

    def __init__(self, cfg: Optional[GatekeeperConfig] = None) -> None:
        self.cfg = cfg or GatekeeperConfig()
        self._zone_memory: dict[str, TouchedZoneMemory] = {}  # keyed by "BUY" / "SELL"
        self._armed_retrace: Optional[ArmedRetraceOrder] = None
        self._last_open_time: Optional[datetime] = None
        self.last_stage: ExecutionStage = ExecutionStage.BIAS_READY
        self.last_decision: Optional[GatekeeperDecision] = None
        self._last_visual_context: dict[str, Any] = {}

    def has_active_zone_memory(self, now_utc: datetime, used_zone_ids: set[str]) -> bool:
        """Return True if at least one unexpired Layer-2 TouchedZoneMemory is currently active."""
        for side, zm in list(self._zone_memory.items()):
            if now_utc <= zm.expires_at and zm.zone_id not in used_zone_ids:
                return True
        return False

    def update_config(self, cfg: GatekeeperConfig) -> None:
        self.cfg = cfg

    def notify_order_executed(self, now_utc: datetime, zone_id: Optional[str] = None) -> None:
        self._last_open_time = now_utc
        if self._armed_retrace and (zone_id is None or self._armed_retrace.zone_id == zone_id):
            self._armed_retrace = None
        for k in list(self._zone_memory.keys()):
            if zone_id is None or self._zone_memory[k].zone_id == zone_id:
                self._zone_memory.pop(k, None)

    def get_armed_retrace(self, now_utc: Optional[datetime] = None) -> Optional[ArmedRetraceOrder]:
        if self._armed_retrace is None:
            return None
        if now_utc is not None and now_utc > self._armed_retrace.expires_at:
            self._armed_retrace = None
            return None
        return self._armed_retrace

    def status_snapshot(self, now_utc: Optional[datetime] = None) -> dict[str, Any]:
        now = now_utc or datetime.now(timezone.utc)
        armed = self.get_armed_retrace(now)
        active_zones = {
            side: {
                "zone_id": zm.zone_id,
                "category_id": zm.category_id,
                "category_name": zm.category_name,
                "side": zm.side,
                "zone_low": round(zm.zone_low, 2),
                "zone_high": round(zm.zone_high, 2),
                "retrace_price": round(zm.retrace_price, 2),
                "expires_in_sec": max(0, int((zm.expires_at - now).total_seconds())),
            }
            for side, zm in list(self._zone_memory.items())
            if now <= zm.expires_at
        }
        dec = self.last_decision
        vis = dict(self._last_visual_context)
        clusters = (
            dec.diagnostics.get("clusters")
            if (dec and isinstance(dec.diagnostics, dict) and dec.diagnostics.get("clusters"))
            else vis.get("clusters")
        )
        return {
            "enabled": self.cfg.enabled,
            "stage": self.last_stage.value,
            "armed_retrace": (
                {
                    "side": armed.side,
                    "target_price": armed.target_price,
                    "tolerance_price": armed.tolerance_price,
                    "zone_low": round(armed.zone_low, 2),
                    "zone_high": round(armed.zone_high, 2),
                    "sl_anchor_low": round(armed.sl_anchor_low, 2),
                    "sl_anchor_high": round(armed.sl_anchor_high, 2),
                    "category_id": armed.category_id,
                    "category_name": armed.category_name,
                    "skill_score": armed.skill_score,
                    "expires_in_sec": max(0, int((armed.expires_at - now).total_seconds())),
                    "note": armed.gate_note,
                }
                if armed
                else None
            ),
            "active_touched_zones": active_zones,
            "last_action": dec.action.value if dec else None,
            "last_code": dec.code if dec else None,
            "last_reason": dec.reason if dec else None,
            "last_score": dec.score if dec else 0.0,
            "last_extension_ratio": (
                dec.extension_ratio
                if (dec and dec.extension_ratio)
                else float(vis.get("extension_ratio") or 0.0)
            ),
            "htf_regime": dec.htf_regime if dec else str(vis.get("htf_regime") or "RANGING"),
            "dealing_low": vis.get("dealing_low"),
            "dealing_high": vis.get("dealing_high"),
            "equilibrium": (
                dec.equilibrium
                if (dec and dec.equilibrium is not None)
                else vis.get("equilibrium")
            ),
            "ema21": vis.get("ema21"),
            "atr14_m1": vis.get("atr14_m1"),
            "atr14_m5": vis.get("atr14_m5"),
            "max_extension_atr": self.cfg.max_extension_atr,
            "min_confluence_score": self.cfg.min_confluence_score,
            "opposing_wall_price": vis.get("opposing_wall_price"),
            "dist_to_opposing_atr": (
                dec.dist_to_opposing_atr
                if (dec and dec.dist_to_opposing_atr is not None)
                else vis.get("dist_to_opposing_atr")
            ),
            "clusters": clusters or {},
            "candidate_direction": (
                armed.side
                if armed
                else (dec.trigger.side if (dec and dec.trigger) else vis.get("candidate_direction"))
            ),
            "target_price": (
                armed.target_price
                if armed
                else (dec.target_price if dec else None)
            ),
        }

    def _derive_regime_and_bias_signal(
        self,
        *,
        h4_rates: Sequence[dict[str, Any]],
        h1_rates: Sequence[dict[str, Any]],
        m15_rates: Sequence[dict[str, Any]],
        m5_rates: Sequence[dict[str, Any]],
        h1_struct: StructureResult,
        m5_struct: StructureResult,
        atr_m5: float,
    ) -> tuple[Literal["TRENDING", "RANGING"], Optional[SkillSignal]]:
        """Build structural Layer-1 Regime & Bias from H4/H1/M15/M5 BOS/CHoCH and EMA slope."""
        h4_struct = detect_structure_bias(h4_rates, left=2, right=2) if len(h4_rates) >= 12 else StructureResult("NEUTRAL", "NONE", None, None)
        m15_struct = detect_structure_bias(m15_rates, left=2, right=2) if len(m15_rates) >= 12 else StructureResult("NEUTRAL", "NONE", None, None)

        h1_dir: Direction = "BUY" if h1_struct.bias == "BULLISH" else ("SELL" if h1_struct.bias == "BEARISH" else "NEUTRAL")
        m5_dir: Direction = "BUY" if m5_struct.bias == "BULLISH" else ("SELL" if m5_struct.bias == "BEARISH" else "NEUTRAL")
        h4_dir: Direction = "BUY" if h4_struct.bias == "BULLISH" else ("SELL" if h4_struct.bias == "BEARISH" else "NEUTRAL")
        m15_dir: Direction = "BUY" if m15_struct.bias == "BULLISH" else ("SELL" if m15_struct.bias == "BEARISH" else "NEUTRAL")

        m5_closes = [float(r["close"]) for r in (m5_rates[:-1] if len(m5_rates) > 5 else m5_rates)]
        ema_slope_ok = False
        if len(m5_closes) >= 10 and atr_m5 > 0:
            e9 = compute_ema(m5_closes, min(9, len(m5_closes)))
            e21 = compute_ema(m5_closes, min(21, len(m5_closes)))
            ema_slope_ok = abs(e9 - e21) >= 0.18 * atr_m5

        if h1_dir != "NEUTRAL" and m5_dir == h1_dir:
            bonus = 0.08 if (h4_dir == h1_dir or h1_struct.last_event == "BOS") else 0.0
            conf = round(min(0.98, 0.88 + bonus), 3)
            return (
                "TRENDING",
                SkillSignal(
                    skill_id="htf_structure",
                    name="HTF Structure Bias (H1+M5 Aligned)",
                    cluster="BIAS",
                    direction=h1_dir,
                    confidence=conf,
                    reason=f"TRENDING {h1_dir} (H1={h1_struct.bias}/{h1_struct.last_event}, M5={m5_struct.bias})",
                ),
            )

        if h1_dir != "NEUTRAL" and m5_dir == "NEUTRAL":
            regime: Literal["TRENDING", "RANGING"] = "TRENDING" if (h1_struct.last_event == "BOS" or ema_slope_ok) else "RANGING"
            return (
                regime,
                SkillSignal(
                    skill_id="htf_structure",
                    name="HTF Structure Bias (H1 Primary)",
                    cluster="BIAS",
                    direction=h1_dir,
                    confidence=0.80,
                    reason=f"{regime} {h1_dir} (H1={h1_struct.bias}, M5=NEUTRAL)",
                ),
            )

        if h1_dir == "NEUTRAL" and m5_dir != "NEUTRAL":
            aligned_m15 = m15_dir in (m5_dir, "NEUTRAL")
            conf = 0.78 if aligned_m15 else 0.68
            return (
                "TRENDING" if (m5_struct.last_event == "BOS" and ema_slope_ok) else "RANGING",
                SkillSignal(
                    skill_id="htf_structure",
                    name="Intraday Structure Bias (M5)",
                    cluster="BIAS",
                    direction=m5_dir,
                    confidence=conf,
                    reason=f"Intraday {m5_dir} (H1=NEUTRAL, M5={m5_struct.bias})",
                ),
            )

        if h1_dir != "NEUTRAL" and m5_dir != "NEUTRAL" and h1_dir != m5_dir:
            # Divergent H1 vs M5 -> RANGING / Pullback transition; favor H1 macro if H4 agrees, else RANGING wait
            if h4_dir == h1_dir:
                return (
                    "RANGING",
                    SkillSignal(
                        skill_id="htf_structure",
                        name="Macro Pullback Bias (H4+H1 vs M5)",
                        cluster="BIAS",
                        direction=h1_dir,
                        confidence=0.75,
                        reason=f"RANGING/PULLBACK {h1_dir} (H4+H1={h1_struct.bias}, M5 retracing)",
                    ),
                )
            return "RANGING", None

        return "RANGING", None

    def _compute_dealing_range(
        self,
        *,
        htf_regime: Literal["TRENDING", "RANGING"],
        direction: Literal["BUY", "SELL"],
        h1_rates: Sequence[dict[str, Any]],
        m15_rates: Sequence[dict[str, Any]],
        m5_rates: Sequence[dict[str, Any]],
        m1_rates: Sequence[dict[str, Any]] = (),
        ref_price: float,
    ) -> tuple[float, float]:
        """Compute Adaptive Dealing Range (Active Impulse Leg in TRENDING vs Full Swing Range in RANGING)."""
        def _in_sync(bars: Sequence[dict[str, Any]]) -> bool:
            if not bars:
                return False
            recent = bars[-36:] if len(bars) > 36 else bars
            hi = max(float(r["high"]) for r in recent)
            lo = min(float(r["low"]) for r in recent)
            pad = max((hi - lo) * 1.5, 8.0)
            return (lo - pad) <= ref_price <= (hi + pad)

        if htf_regime == "TRENDING":
            src = (
                m15_rates
                if (len(m15_rates) >= 20 and _in_sync(m15_rates))
                else (m5_rates if (len(m5_rates) >= 10 and _in_sync(m5_rates)) else m1_rates)
            )
            window = list(src[-36:]) if len(src) > 36 else list(src)
            swings = detect_swings(window, left=2, right=2)
            lows = [s.price for s in swings if s.kind == "LOW"]
            highs = [s.price for s in swings if s.kind == "HIGH"]
            recent_hi = max((float(r["high"]) for r in window), default=ref_price)
            recent_lo = min((float(r["low"]) for r in window), default=ref_price)
            if direction == "BUY" and lows:
                cand_lows = [p for p in lows[-3:] if p < recent_hi]
                leg_low = min(cand_lows) if cand_lows else min(lows)
                return float(leg_low), float(max(recent_hi, leg_low + 0.01))
            if direction == "SELL" and highs:
                cand_highs = [p for p in highs[-3:] if p > recent_lo]
                leg_high = max(cand_highs) if cand_highs else max(highs)
                return float(min(recent_lo, leg_high - 0.01)), float(leg_high)
            return float(recent_lo), float(max(recent_hi, recent_lo + 0.01))

        # RANGING: use broader M15/H1 range boundaries
        src = (
            m15_rates
            if (len(m15_rates) >= 24 and _in_sync(m15_rates))
            else (
                h1_rates
                if (len(h1_rates) >= 12 and _in_sync(h1_rates))
                else (m5_rates if _in_sync(m5_rates) else m1_rates)
            )
        )
        window = list(src[-48:]) if len(src) > 48 else list(src)
        if not window:
            return ref_price - 1.0, ref_price + 1.0
        hi = max(float(r["high"]) for r in window)
        lo = min(float(r["low"]) for r in window)
        return float(lo), float(max(hi, lo + 0.01))

    def _is_falling_knife_against(
        self,
        *,
        side: Literal["BUY", "SELL"],
        m1_rates: Sequence[dict[str, Any]],
        atr14_m1: float,
    ) -> tuple[bool, bool]:
        """Return (is_falling_knife, micro_rejection_confirmed) on M1."""
        if len(m1_rates) < 3 or atr14_m1 <= 0:
            return False, True
        forming = m1_rates[-1]
        last_closed = m1_rates[-2]
        for bar in (forming, last_closed):
            o, h, l, c = float(bar["open"]), float(bar["high"]), float(bar["low"]), float(bar["close"])
            body = abs(c - o)
            if side == "BUY" and c < o and body > self.cfg.falling_knife_body_atr * atr14_m1:
                lower_wick = min(o, c) - l
                if lower_wick < body * 0.45:
                    return True, False
            if side == "SELL" and c > o and body > self.cfg.falling_knife_body_atr * atr14_m1:
                upper_wick = h - max(o, c)
                if upper_wick < body * 0.45:
                    return True, False

        # Micro rejection check on last closed or forming bar
        fo, fh, fl, fc = float(forming["open"]), float(forming["high"]), float(forming["low"]), float(forming["close"])
        lo, lh, ll, lc = (
            float(last_closed["open"]),
            float(last_closed["high"]),
            float(last_closed["low"]),
            float(last_closed["close"]),
        )
        if side == "BUY":
            rej = (fc >= fo) or ((min(lo, lc) - ll) >= max(abs(lc - lo), 0.05) * 0.8)
        else:
            rej = (fc <= fo) or ((lh - max(lo, lc)) >= max(abs(lc - lo), 0.05) * 0.8)
        return False, rej

    def evaluate(
        self,
        *,
        now_utc: datetime,
        raw_triggers: Sequence[StrategyTrigger],
        enabled_category_ids: Sequence[str],
        h4_rates: Sequence[dict[str, Any]],
        h1_rates: Sequence[dict[str, Any]],
        m15_rates: Sequence[dict[str, Any]],
        m5_rates: Sequence[dict[str, Any]],
        m1_rates: Sequence[dict[str, Any]],
        h1_struct: StructureResult,
        m5_struct: StructureResult,
        bid: float,
        ask: float,
        prev_bid: Optional[float],
        prev_ask: Optional[float],
        point: float,
        digits: int,
        open_positions: Sequence[dict[str, Any]],
        used_zone_ids: set[str],
    ) -> GatekeeperDecision:
        """Run full 4-Layer Skill Pipeline + 3-Stage Execution State Machine + Anti-Pucuk Gatekeeper."""
        atr_m1, ema21_m1 = _compute_tf_atr_ema21(m1_rates)
        atr_m5, ema21_m5 = _compute_tf_atr_ema21(m5_rates)
        eff_atr = atr_m1 if atr_m1 > 0 else max(atr_m5 * 0.45, 0.5)
        eff_ema = ema21_m1 if ema21_m1 > 0 else (ema21_m5 if ema21_m5 > 0 else bid)

        last_closed = m1_rates[-2] if len(m1_rates) >= 2 else (m1_rates[-1] if m1_rates else None)
        last_body = abs(float(last_closed["close"]) - float(last_closed["open"])) if last_closed else 0.0

        htf_regime, struct_bias_sig = self._derive_regime_and_bias_signal(
            h4_rates=h4_rates,
            h1_rates=h1_rates,
            m15_rates=m15_rates,
            m5_rates=m5_rates,
            h1_struct=h1_struct,
            m5_struct=m5_struct,
            atr_m5=atr_m5,
        )

        # Always capture live chart-ready visual context (dealing range, Eq 50%, extension, bias)
        vis_dir: Literal["BUY", "SELL"] = (
            "BUY"
            if (struct_bias_sig and struct_bias_sig.direction == "BUY")
            else ("SELL" if (struct_bias_sig and struct_bias_sig.direction == "SELL") else "BUY")
        )
        vis_ref = ask if vis_dir == "BUY" else bid
        vis_lo, vis_hi = self._compute_dealing_range(
            htf_regime=htf_regime,
            direction=vis_dir,
            h1_rates=h1_rates,
            m15_rates=m15_rates,
            m5_rates=m5_rates,
            m1_rates=m1_rates,
            ref_price=vis_ref,
        )
        self._last_visual_context = {
            "htf_regime": htf_regime,
            "dealing_low": round(vis_lo, digits),
            "dealing_high": round(vis_hi, digits),
            "equilibrium": round((vis_lo + vis_hi) / 2.0, digits),
            "ema21": round(eff_ema, digits),
            "atr14_m1": round(eff_atr, max(digits, 3)),
            "atr14_m5": round(atr_m5, max(digits, 3)),
            "extension_ratio": round(abs(vis_ref - eff_ema) / max(eff_atr, 1e-6), 2),
            "candidate_direction": struct_bias_sig.direction if struct_bias_sig else None,
            "opposing_wall_price": None,
            "dist_to_opposing_atr": None,
        }

        # ── Step 0: Check Active Stage-3 Armed Retrace Order (Virtual Limit TTL) ──
        if self._armed_retrace is not None:
            armed = self._armed_retrace
            if now_utc > armed.expires_at or armed.zone_id in used_zone_ids:
                self._armed_retrace = None
            else:
                ref_px = ask if armed.side == "BUY" else bid
                # Cancel immediately if structural SL anchor was invalidated before fill
                invalidated = (
                    (armed.side == "BUY" and bid < armed.sl_anchor_low)
                    or (armed.side == "SELL" and ask > armed.sl_anchor_high)
                )
                if invalidated:
                    self._armed_retrace = None
                else:
                    reached = (
                        ref_px <= armed.target_price + armed.tolerance_price
                        if armed.side == "BUY"
                        else ref_px >= armed.target_price - armed.tolerance_price
                    )
                    if reached:
                        knife, rej_ok = self._is_falling_knife_against(
                            side=armed.side, m1_rates=m1_rates, atr14_m1=eff_atr
                        )
                        tick_turn = (
                            (prev_ask is None or ask >= prev_ask)
                            if armed.side == "BUY"
                            else (prev_bid is None or bid <= prev_bid)
                        )
                        stack_ok, stack_reason = check_anti_stacking_guard(
                            side=armed.side,
                            ref_price=ref_px,
                            open_positions=open_positions,
                            atr_m5=atr_m5,
                            point=point,
                            now_utc=now_utc,
                            cfg=self.cfg,
                            last_open_time=self._last_open_time,
                        )
                        if not stack_ok:
                            self._armed_retrace = None
                            dec = GatekeeperDecision(
                                action=GateAction.REJECT,
                                stage=ExecutionStage.BIAS_READY,
                                code="VETO_ANTI_STACKING",
                                reason=stack_reason,
                                htf_regime=htf_regime,
                            )
                            self.last_decision = dec
                            return dec
                        if knife or not (rej_ok and tick_turn):
                            self.last_stage = ExecutionStage.ARMED_EXECUTION
                            dec = GatekeeperDecision(
                                action=GateAction.WAIT_STATE,
                                stage=ExecutionStage.ARMED_EXECUTION,
                                code="ARMED_WAIT_REJECTION",
                                reason=(
                                    f"ARMED_EXECUTION: Harga menyentuh target retrace {armed.target_price:.2f}, "
                                    "menunggu konfirmasi rejection wick/tick (anti-falling-knife)."
                                ),
                                target_price=armed.target_price,
                                score=armed.skill_score,
                                htf_regime=htf_regime,
                            )
                            self.last_decision = dec
                            return dec

                        # Precision Retrace Fill Confirmed!
                        fired = StrategyTrigger(
                            category_id=armed.category_id,
                            category_name=armed.category_name,
                            side=armed.side,
                            zone_id=armed.zone_id,
                            sl_anchor_low=armed.sl_anchor_low,
                            sl_anchor_high=armed.sl_anchor_high,
                            reason=f"[ARMED RETRACE FILLED @ {ref_px:.2f}] {armed.base_reason}",
                            weight=armed.weight,
                        )
                        self._armed_retrace = None
                        self.last_stage = ExecutionStage.ARMED_EXECUTION
                        ext_now = abs(ref_px - eff_ema) / max(eff_atr, 1e-6)
                        dec = GatekeeperDecision(
                            action=GateAction.MARKET_EXEC,
                            stage=ExecutionStage.ARMED_EXECUTION,
                            code="APPROVED_ARMED_RETRACE",
                            reason=f"APPROVED (Armed Retrace): Pullback terjemput di {ref_px:.2f} dengan konfirmasi rejection",
                            trigger=fired,
                            target_price=ref_px,
                            score=armed.skill_score,
                            extension_ratio=round(ext_now, 2),
                            htf_regime=htf_regime,
                        )
                        self.last_decision = dec
                        return dec

        # ── Step 1: Build 4-Layer SkillSignals + Refresh Stateful Zone Touch Memory ──
        ttl_delta = timedelta(seconds=max(60, int(self.cfg.retrace_ttl_bars) * 60))
        signals: list[SkillSignal] = []
        if struct_bias_sig is not None:
            signals.append(struct_bias_sig)

        fresh_zone_sides: set[str] = set()
        for trig in raw_triggers:
            cluster = SKILL_CLUSTER_MAP.get(trig.category_id, "TRIGGER")
            quality_bonus = 0.04 if ("OB+FVG" in trig.reason or "STRICT" in trig.reason) else 0.0
            conf = _skill_weight_to_confidence(trig.weight, bonus=quality_bonus)
            signals.append(
                SkillSignal(
                    skill_id=trig.category_id,
                    name=trig.category_name,
                    cluster=cluster,
                    direction=trig.side,
                    confidence=conf,
                    reason=trig.reason,
                    trigger=trig,
                )
            )
            if cluster == "ZONE":
                fresh_zone_sides.add(trig.side)
                retrace_px = (trig.sl_anchor_low + trig.sl_anchor_high) / 2.0
                self._zone_memory[trig.side] = TouchedZoneMemory(
                    zone_id=trig.zone_id,
                    category_id=trig.category_id,
                    category_name=trig.category_name,
                    side=trig.side,
                    zone_low=trig.sl_anchor_low,
                    zone_high=trig.sl_anchor_high,
                    retrace_price=retrace_px,
                    sl_anchor_low=trig.sl_anchor_low,
                    sl_anchor_high=trig.sl_anchor_high,
                    confidence=conf,
                    reason=trig.reason,
                    weight=trig.weight,
                    touched_at=now_utc,
                    expires_at=now_utc + ttl_delta,
                    sl_distance_override=trig.sl_distance_override,
                    tp_distance_override=trig.tp_distance_override,
                )

        # Inject unexpired ZoneTouchMemory if price recently touched a Layer-2 POI and hasn't broken its SL anchor
        for z_side, zm in list(self._zone_memory.items()):
            if now_utc > zm.expires_at or zm.zone_id in used_zone_ids:
                self._zone_memory.pop(z_side, None)
                continue
            if (z_side == "BUY" and bid < zm.sl_anchor_low) or (z_side == "SELL" and ask > zm.sl_anchor_high):
                self._zone_memory.pop(z_side, None)
                continue
            if z_side not in fresh_zone_sides:
                mem_trig = StrategyTrigger(
                    category_id=zm.category_id,
                    category_name=zm.category_name,
                    side=zm.side,
                    zone_id=zm.zone_id,
                    sl_anchor_low=zm.sl_anchor_low,
                    sl_anchor_high=zm.sl_anchor_high,
                    reason=f"{zm.reason} (ZoneTouched TTL aktif)",
                    weight=zm.weight,
                    sl_distance_override=zm.sl_distance_override,
                    tp_distance_override=zm.tp_distance_override,
                )
                signals.append(
                    SkillSignal(
                        skill_id=zm.category_id,
                        name=f"{zm.category_name} [Memory]",
                        cluster="ZONE",
                        direction=zm.side,
                        confidence=round(max(0.65, zm.confidence - 0.03), 3),
                        reason=mem_trig.reason,
                        trigger=mem_trig,
                    )
                )

        # Micro Sweep + Rejection inside active touched POI also counts as a valid Layer-3 micro trigger
        for check_side in ("BUY", "SELL"):
            has_zone_for_side = any(s.cluster == "ZONE" and s.direction == check_side for s in signals)
            has_trig_for_side = any(s.cluster == "TRIGGER" and s.direction == check_side for s in signals)
            if has_zone_for_side and not has_trig_for_side:
                if _detect_recent_liquidity_sweep(m1_rates, check_side):  # type: ignore[arg-type]
                    tick_ok = (
                        (prev_ask is None or ask >= prev_ask)
                        if check_side == "BUY"
                        else (prev_bid is None or bid <= prev_bid)
                    )
                    if tick_ok:
                        signals.append(
                            SkillSignal(
                                skill_id="micro_sweep_rejection",
                                name="M1 Micro Liquidity Sweep & Rejection",
                                cluster="TRIGGER",
                                direction=check_side,  # type: ignore[arg-type]
                                confidence=0.82,
                                reason=f"Micro Liquidity Sweep + Wick Rejection M1 ({check_side}) di dalam Zona POI",
                            )
                        )

        # Determine which analytical clusters are enabled by the user
        enabled_clusters: set[str] = {"BIAS"}  # HTF structure bias is always active
        for cid in enabled_category_ids:
            cl = SKILL_CLUSTER_MAP.get(cid)
            if cl in ("ZONE", "TRIGGER"):
                enabled_clusters.add(cl)

        layered = evaluate_non_overlapping_decision(
            signals,
            conflict_margin=self.cfg.conflict_margin,
            min_score=self.cfg.min_confluence_score,
            htf_regime=htf_regime,
            enabled_clusters=enabled_clusters,
        )

        if not layered.approved or layered.direction not in ("BUY", "SELL") or layered.representative_trigger is None:
            # If an Armed Retrace is still active in background, keep reporting its stage clearly
            if self._armed_retrace is not None:
                ar = self._armed_retrace
                rem_s = max(0, int((ar.expires_at - now_utc).total_seconds()))
                self.last_stage = ExecutionStage.WAIT_RETRACE_OR_SWEEP
                dec = GatekeeperDecision(
                    action=GateAction.WAIT_STATE,
                    stage=ExecutionStage.WAIT_RETRACE_OR_SWEEP,
                    code="ARMED_WAITING_RETRACE",
                    reason=f"WAIT_RETRACE: Menunggu pullback {ar.side} ke {ar.target_price:.2f} (TTL {rem_s}s) | {ar.gate_note}",
                    target_price=ar.target_price,
                    score=ar.skill_score,
                    htf_regime=htf_regime,
                    diagnostics={"clusters": layered.cluster_summary},
                )
                self.last_decision = dec
                return dec

            self.last_stage = layered.stage
            dec = GatekeeperDecision(
                action=GateAction.REJECT if layered.code.startswith("VETO") else GateAction.WAIT_STATE,
                stage=layered.stage,
                code=layered.code,
                reason=layered.reason,
                score=layered.score,
                htf_regime=htf_regime,
                diagnostics={"clusters": layered.cluster_summary},
            )
            self.last_decision = dec
            return dec

        direction: Literal["BUY", "SELL"] = layered.direction  # type: ignore[assignment]
        rep_trig = layered.representative_trigger
        ref_price = ask if direction == "BUY" else bid

        # ── Step 2: Global Spatial & Temporal Anti-Stacking Guard ──
        stack_ok, stack_reason = check_anti_stacking_guard(
            side=direction,
            ref_price=ref_price,
            open_positions=open_positions,
            atr_m5=atr_m5,
            point=point,
            now_utc=now_utc,
            cfg=self.cfg,
            last_open_time=self._last_open_time,
        )
        if not stack_ok:
            self.last_stage = ExecutionStage.BIAS_READY
            dec = GatekeeperDecision(
                action=GateAction.REJECT,
                stage=ExecutionStage.BIAS_READY,
                code="VETO_ANTI_STACKING",
                reason=stack_reason,
                trigger=rep_trig,
                score=layered.score,
                htf_regime=htf_regime,
                diagnostics={"clusters": layered.cluster_summary},
            )
            self.last_decision = dec
            return dec

        # ── Step 3: Anti-Pucuk Decision Gatekeeper (Location, Opposing Room, Extension, Exhaustion) ──
        deal_lo, deal_hi = self._compute_dealing_range(
            htf_regime=htf_regime,
            direction=direction,
            h1_rates=h1_rates,
            m15_rates=m15_rates,
            m5_rates=m5_rates,
            m1_rates=m1_rates,
            ref_price=ref_price,
        )
        dist_opp = _compute_dist_to_opposing_poi(
            side=direction,
            ref_price=ref_price,
            h1_rates=h1_rates,
            m5_rates=m5_rates,
            atr_m5=atr_m5 if atr_m5 > 0 else eff_atr,
            htf_regime=htf_regime,
            h1_bias=h1_struct.bias,
        )
        sweep_ok = _detect_recent_liquidity_sweep(m1_rates, direction) or _detect_recent_liquidity_sweep(
            m5_rates, direction
        )
        retrace_px = _compute_retrace_target(
            side=direction,
            ref_price=ref_price,
            ema21_m1=eff_ema,
            atr14_m1=eff_atr,
            m1_rates=m1_rates,
            m5_rates=m5_rates,
            rep_trigger=rep_trig,
            digits=digits,
        )
        knife, rej_ok = self._is_falling_knife_against(
            side=direction, m1_rates=m1_rates, atr14_m1=eff_atr
        )

        m_state = MarketState(
            direction=direction,
            price=ref_price,
            ema21=eff_ema,
            atr14=eff_atr,
            last_candle_body=last_body,
            swing_high_htf=deal_hi,
            swing_low_htf=deal_lo,
            dist_to_opposing_poi=dist_opp,
            htf_regime=htf_regime,
            sweep_confirmed=sweep_ok,
            retrace_zone_price=retrace_px,
            skill_score=layered.score,
            atr14_m5=atr_m5 if atr_m5 > 0 else eff_atr,
            is_falling_knife=knife,
            micro_rejection_confirmed=rej_ok,
        )
        g_action, g_reason, g_price = anti_pucuk_gatekeeper(m_state, self.cfg)
        ext_ratio = round(abs(ref_price - eff_ema) / max(eff_atr, 1e-6), 2)
        eq_val = round((deal_hi + deal_lo) / 2.0, digits)
        opp_atr = round(dist_opp / max(atr_m5 if atr_m5 > 0 else eff_atr, 1e-6), 2)
        opp_wall_px = (
            round(ref_price + dist_opp, digits)
            if (dist_opp < 900.0 and direction == "BUY")
            else (round(ref_price - dist_opp, digits) if (dist_opp < 900.0 and direction == "SELL") else None)
        )
        self._last_visual_context.update(
            {
                "dealing_low": round(deal_lo, digits),
                "dealing_high": round(deal_hi, digits),
                "equilibrium": eq_val,
                "extension_ratio": ext_ratio,
                "candidate_direction": direction,
                "opposing_wall_price": opp_wall_px,
                "dist_to_opposing_atr": opp_atr if dist_opp < 900.0 else None,
                "clusters": layered.cluster_summary,
            }
        )

        if g_action == GateAction.PLACE_LIMIT_RETRACE and g_price is not None:
            tol_px = max(0.22 * eff_atr, 18.0 * point)
            self._armed_retrace = ArmedRetraceOrder(
                setup_id=f"ARM_{direction}_{int(now_utc.timestamp())}",
                zone_id=rep_trig.zone_id,
                category_id=rep_trig.category_id,
                category_name=rep_trig.category_name,
                side=direction,
                target_price=g_price,
                tolerance_price=round(tol_px, digits),
                zone_low=rep_trig.sl_anchor_low,
                zone_high=rep_trig.sl_anchor_high,
                sl_anchor_low=rep_trig.sl_anchor_low,
                sl_anchor_high=rep_trig.sl_anchor_high,
                skill_score=layered.score,
                weight=rep_trig.weight,
                base_reason=rep_trig.reason,
                gate_note=g_reason,
                created_at=now_utc,
                expires_at=now_utc + ttl_delta,
                ttl_bars=self.cfg.retrace_ttl_bars,
            )
            self.last_stage = ExecutionStage.WAIT_RETRACE_OR_SWEEP
            dec = GatekeeperDecision(
                action=GateAction.PLACE_LIMIT_RETRACE,
                stage=ExecutionStage.WAIT_RETRACE_OR_SWEEP,
                code="ARMED_RETRACE_OVEREXTENDED",
                reason=g_reason,
                trigger=rep_trig,
                target_price=g_price,
                score=layered.score,
                extension_ratio=ext_ratio,
                equilibrium=eq_val,
                htf_regime=htf_regime,
                dist_to_opposing_atr=opp_atr,
                diagnostics={"clusters": layered.cluster_summary},
            )
            self.last_decision = dec
            return dec

        if g_action == GateAction.MARKET_EXEC:
            enriched_trig = StrategyTrigger(
                category_id=rep_trig.category_id,
                category_name=rep_trig.category_name,
                side=rep_trig.side,
                zone_id=rep_trig.zone_id,
                sl_anchor_low=rep_trig.sl_anchor_low,
                sl_anchor_high=rep_trig.sl_anchor_high,
                reason=f"{rep_trig.reason} | Gatekeeper OK (Score={layered.score:.2f}, Ext={ext_ratio:.2f}xATR, {htf_regime})",
                weight=rep_trig.weight,
                sl_distance_override=rep_trig.sl_distance_override,
                tp_distance_override=rep_trig.tp_distance_override,
            )
            self.last_stage = ExecutionStage.ARMED_EXECUTION
            dec = GatekeeperDecision(
                action=GateAction.MARKET_EXEC,
                stage=ExecutionStage.ARMED_EXECUTION,
                code="APPROVED_GATEKEEPER",
                reason=f"{layered.reason} | {g_reason}",
                trigger=enriched_trig,
                target_price=ref_price,
                score=layered.score,
                extension_ratio=ext_ratio,
                equilibrium=eq_val,
                htf_regime=htf_regime,
                dist_to_opposing_atr=opp_atr,
                diagnostics={"clusters": layered.cluster_summary},
            )
            self.last_decision = dec
            return dec

        code = g_reason.split(":")[0].strip() if ":" in g_reason else "VETO_GATEKEEPER"
        self.last_stage = ExecutionStage.WAIT_RETRACE_OR_SWEEP if g_action == GateAction.WAIT_STATE else ExecutionStage.BIAS_READY
        dec = GatekeeperDecision(
            action=g_action,
            stage=self.last_stage,
            code=code,
            reason=g_reason,
            trigger=rep_trig,
            target_price=g_price,
            score=layered.score,
            extension_ratio=ext_ratio,
            equilibrium=eq_val,
            htf_regime=htf_regime,
            dist_to_opposing_atr=opp_atr,
            diagnostics={"clusters": layered.cluster_summary},
        )
        self.last_decision = dec
        return dec
