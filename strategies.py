"""Deterministic multi-theory strategy evaluators and chart sketch helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

from indicators import compute_atr, compute_ema, compute_ema_series, compute_rsi
from pattern_detectors import (
    detect_candlestick_pattern_signal,
    detect_chart_pattern_signal,
    detect_rbr_dbd_signal,
)
from smc import (
    detect_fvgs,
    detect_order_blocks,
    detect_structure_bias,
    detect_swings,
    find_active_poi_zones,
    is_in_opposing_m5_zone,
)


@dataclass(frozen=True)
class StrategyTrigger:
    category_id: str
    category_name: str
    side: Literal["BUY", "SELL"]
    zone_id: str
    sl_anchor_low: float
    sl_anchor_high: float
    reason: str
    weight: int
    sl_distance_override: Optional[float] = None
    tp_distance_override: Optional[float] = None


def evaluate_smc_category(
    *,
    cat: dict[str, Any],
    h1_rates: Sequence[dict],
    m5_rates: Sequence[dict],
    m1_rates: Sequence[dict],
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    point: float,
    used_zone_ids: set[str],
    m15_rates: Sequence[dict] = (),
) -> Optional[StrategyTrigger]:
    """Evaluate SMC micro structure (M15/M5/M1 BOS/CHoCH + OB/FVG POI + absorbed RBR/DBD base retest)."""
    params = cat.get("params") or {}
    require_htf = bool(params.get("require_htf_alignment", False))
    require_overlap = bool(params.get("require_ob_fvg_overlap", False))
    check_opp = bool(params.get("check_opposing_m5", False))
    absorb_rbr_dbd = bool(params.get("absorb_rbr_dbd", True))
    tol = float(params.get("poi_tolerance_points", 25)) * point

    h1_struct = detect_structure_bias(h1_rates, left=2, right=2)
    m15_struct = detect_structure_bias(m15_rates, left=2, right=2) if len(m15_rates) >= 12 else None
    m5_struct = detect_structure_bias(m5_rates, left=2, right=2)

    if require_htf:
        if h1_struct.bias not in ("BULLISH", "BEARISH") or m5_struct.bias != h1_struct.bias:
            return None
        bias: Literal["BULLISH", "BEARISH"] = h1_struct.bias
    else:
        if m5_struct.bias in ("BULLISH", "BEARISH"):
            bias = m5_struct.bias
        elif m15_struct is not None and m15_struct.bias in ("BULLISH", "BEARISH"):
            bias = m15_struct.bias
        elif h1_struct.bias in ("BULLISH", "BEARISH"):
            bias = h1_struct.bias
        else:
            return None

    ref = ask if bias == "BULLISH" else bid
    if check_opp and is_in_opposing_m5_zone(ref, m5_rates, bias):
        return None

    # 1. Strict OB + FVG overlap POIs across M15 -> M5 -> M1 micro hierarchy
    for tf_lbl, tf_rates in (("M15", m15_rates), ("M5", m5_rates), ("M1", m1_rates)):
        if len(tf_rates) < 10:
            continue
        pois = find_active_poi_zones(tf_rates, bias, used_zone_ids, lookback=80)
        for poi in pois:
            zid = poi.zone_id if tf_lbl == "M1" else f"{tf_lbl}_{poi.zone_id}"
            if zid in used_zone_ids:
                continue
            in_poi = (poi.low - tol) <= ref <= (poi.high + tol)
            if not in_poi and m1_rates:
                cur_b = m1_rates[-1]
                c_hi, c_lo = float(cur_b["high"]), float(cur_b["low"])
                wick_touched = c_lo <= (poi.high + tol) and c_hi >= (poi.low - tol)
                max_rej_reach = max((poi.high - poi.low) * 0.85, tol * 2.5)
                if wick_touched:
                    if bias == "BULLISH" and (poi.low - tol) <= ref <= (poi.high + tol + max_rej_reach):
                        in_poi = True
                    elif bias == "BEARISH" and (poi.low - tol - max_rej_reach) <= ref <= (poi.high + tol):
                        in_poi = True
            if in_poi:
                return StrategyTrigger(
                    category_id=cat["id"],
                    category_name=cat["name"],
                    side="BUY" if bias == "BULLISH" else "SELL",
                    zone_id=zid,
                    sl_anchor_low=poi.ob_low,
                    sl_anchor_high=poi.ob_high,
                    reason=f"SMC {tf_lbl} OB+FVG POI ({poi.low:.2f}-{poi.high:.2f}) | H1={h1_struct.bias} M5={m5_struct.bias}",
                    weight=int(cat.get("weight", 9)),
                )

    # 1b. Absorbed RBR/DBD Base Retest (merged into SMC micro zone map to prevent OB overlap)
    if absorb_rbr_dbd:
        for tf_lbl, tf_rates in (("M5", m5_rates), ("M1", m1_rates)):
            if len(tf_rates) < 18:
                continue
            rbr_match = detect_rbr_dbd_signal(
                rates=tf_rates,
                tf_label=tf_lbl,
                trading_mode="CONSERVATIVE",  # Retest inside base only (never chase leg-out top!)
                bid=bid,
                ask=ask,
                prev_bid=prev_bid,
                prev_ask=prev_ask,
                point=point,
                used_zone_ids=used_zone_ids,
                params={},
            )
            if rbr_match is not None:
                expected_side = "BUY" if bias == "BULLISH" else "SELL"
                if rbr_match.side == expected_side:
                    return StrategyTrigger(
                        category_id=cat["id"],
                        category_name=cat["name"],
                        side=rbr_match.side,
                        zone_id=f"SMC_{rbr_match.zone_id}",
                        sl_anchor_low=rbr_match.sl_anchor_low,
                        sl_anchor_high=rbr_match.sl_anchor_high,
                        reason=f"SMC+Base {rbr_match.reason} | H1={h1_struct.bias}",
                        weight=int(cat.get("weight", 9)),
                    )

    if require_overlap:
        return None

    # 2. Aggressive fallback: unmitigated M1 FVG or OB zones
    fvgs = detect_fvgs(m1_rates, bias_filter=bias, lookback=60)
    obs = detect_order_blocks(m1_rates, bias_filter=bias, lookback=60)
    for z in reversed(fvgs + obs):
        zid = f"SMC_{z.kind}_{bias}_{z.time}"
        if zid in used_zone_ids:
            continue
        in_zone = (z.low - tol) <= ref <= (z.high + tol)
        if not in_zone and m1_rates:
            cur_b = m1_rates[-1]
            c_hi, c_lo = float(cur_b["high"]), float(cur_b["low"])
            wick_touched = c_lo <= (z.high + tol) and c_hi >= (z.low - tol)
            max_rej_reach = max((z.high - z.low) * 0.85, tol * 2.5)
            if wick_touched:
                if bias == "BULLISH" and (z.low - tol) <= ref <= (z.high + tol + max_rej_reach):
                    in_zone = True
                elif bias == "BEARISH" and (z.low - tol - max_rej_reach) <= ref <= (z.high + tol):
                    in_zone = True
        if in_zone:
            if bias == "BULLISH" and prev_ask is not None and ask < prev_ask:
                continue
            if bias == "BEARISH" and prev_bid is not None and bid > prev_bid:
                continue
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side="BUY" if bias == "BULLISH" else "SELL",
                zone_id=zid,
                sl_anchor_low=z.low,
                sl_anchor_high=z.high,
                reason=f"SMC M1 {z.kind} ({z.low:.2f}-{z.high:.2f}) | M5={m5_struct.bias}",
                weight=int(cat.get("weight", 9)),
            )
    return None


def evaluate_snr_category(
    *,
    cat: dict[str, Any],
    h1_rates: Sequence[dict],
    m5_rates: Sequence[dict],
    m1_rates: Sequence[dict],
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    point: float,
    used_zone_ids: set[str],
    h4_rates: Sequence[dict] = (),
) -> Optional[StrategyTrigger]:
    """Evaluate major Support & Resistance (SNR) levels on H4/H1 (with M5 fallback only on short series)."""
    params = cat.get("params") or {}
    tol = float(params.get("zone_tolerance_points", 35)) * point
    lookback = int(params.get("lookback_bars", 80))
    req_bounce = bool(params.get("require_bounce_confirmation", True))
    include_m5_minor = bool(params.get("include_m5_minor", False))

    h4_swings = detect_swings(h4_rates[-80:], left=2, right=2) if len(h4_rates) >= 12 else []
    h1_swings = detect_swings(h1_rates[-80:], left=2, right=2) if len(h1_rates) >= 8 else []

    major_swings = h4_swings[-6:] + h1_swings[-8:]
    if len(major_swings) >= 4 and not include_m5_minor:
        # Dedicated H4/H1 major boundary territory (prevents overlap with M15/M1 SMC micro zones)
        all_swings = major_swings
    else:
        m5_slice = m5_rates[-lookback:] if len(m5_rates) > lookback else m5_rates
        m5_swings = detect_swings(m5_slice, left=2, right=2)
        all_swings = m5_swings[-10:] + major_swings
    supports = [s for s in all_swings if s.kind == "LOW"]
    resistances = [s for s in all_swings if s.kind == "HIGH"]

    for s in reversed(supports):
        zid = f"SNR_BUY_{s.time}"
        if zid in used_zone_ids:
            continue
        if abs(ask - s.price) <= tol and ask >= s.price - tol * 0.5:
            if req_bounce and prev_ask is not None and ask <= prev_ask:
                continue
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side="BUY",
                zone_id=zid,
                sl_anchor_low=s.price - tol,
                sl_anchor_high=s.price + tol,
                reason=f"SNR Support Bounce @ {s.price:.2f} (ask={ask:.2f})",
                weight=int(cat.get("weight", 8)),
            )

    for r in reversed(resistances):
        zid = f"SNR_SELL_{r.time}"
        if zid in used_zone_ids:
            continue
        if abs(bid - r.price) <= tol and bid <= r.price + tol * 0.5:
            if req_bounce and prev_bid is not None and bid >= prev_bid:
                continue
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side="SELL",
                zone_id=zid,
                sl_anchor_low=r.price - tol,
                sl_anchor_high=r.price + tol,
                reason=f"SNR Resistance Rejection @ {r.price:.2f} (bid={bid:.2f})",
                weight=int(cat.get("weight", 8)),
            )
    return None


def evaluate_price_action_category(
    *,
    cat: dict[str, Any],
    m1_rates: Sequence[dict],
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    used_zone_ids: set[str],
) -> Optional[StrategyTrigger]:
    """Evaluate M1 candlestick Price Action (Pin Bar / Engulfing) with tick confirmation."""
    if len(m1_rates) < 4:
        return None
    params = cat.get("params") or {}
    min_wick_ratio = float(params.get("min_wick_ratio", 1.6))
    allow_engulfing = bool(params.get("allow_engulfing", True))
    allow_pinbar = bool(params.get("allow_pinbar", True))

    prev_c = m1_rates[-3]
    last_c = m1_rates[-2]
    t = int(last_c["time"])
    o, h, l, c = float(last_c["open"]), float(last_c["high"]), float(last_c["low"]), float(last_c["close"])
    po, pc = float(prev_c["open"]), float(prev_c["close"])
    body = abs(c - o)
    full_range = h - l
    upper_wick = h - max(o, c)
    lower_wick = min(o, c) - l

    # Filter M1 micro-doji dead noise and climactic exhaustion bars (reduces M1 false signals)
    atr_m1 = 0.0
    if len(m1_rates) >= 20:
        closed_m1 = m1_rates[:-1]
        atr_m1 = compute_atr(
            [float(r["high"]) for r in closed_m1],
            [float(r["low"]) for r in closed_m1],
            [float(r["close"]) for r in closed_m1],
            14,
        )
        if atr_m1 > 0 and full_range < 0.25 * atr_m1:
            return None
    is_exhaustion_bar = atr_m1 > 0 and body > 1.85 * atr_m1

    if allow_pinbar and lower_wick >= max(body, 0.05) * min_wick_ratio and c >= o:
        zid = f"PA_PIN_BUY_{t}"
        if zid not in used_zone_ids and (prev_ask is None or ask >= prev_ask):
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side="BUY",
                zone_id=zid,
                sl_anchor_low=l,
                sl_anchor_high=h,
                reason=f"PA Bullish Pin Bar M1 (low={l:.2f}, close={c:.2f})",
                weight=int(cat.get("weight", 7)),
            )

    if allow_pinbar and upper_wick >= max(body, 0.05) * min_wick_ratio and c <= o:
        zid = f"PA_PIN_SELL_{t}"
        if zid not in used_zone_ids and (prev_bid is None or bid <= prev_bid):
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side="SELL",
                zone_id=zid,
                sl_anchor_low=l,
                sl_anchor_high=h,
                reason=f"PA Bearish Pin Bar M1 (high={h:.2f}, close={c:.2f})",
                weight=int(cat.get("weight", 7)),
            )

    if allow_engulfing and not is_exhaustion_bar and pc < po and c > o and c > po and o <= pc + 0.15:
        zid = f"PA_ENG_BUY_{t}"
        if zid not in used_zone_ids and (prev_ask is None or ask >= prev_ask):
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side="BUY",
                zone_id=zid,
                sl_anchor_low=min(l, float(prev_c["low"])),
                sl_anchor_high=h,
                reason=f"PA Bullish Engulfing M1 (close={c:.2f})",
                weight=int(cat.get("weight", 7)),
            )

    if allow_engulfing and not is_exhaustion_bar and pc > po and c < o and c < po and o >= pc - 0.15:
        zid = f"PA_ENG_SELL_{t}"
        if zid not in used_zone_ids and (prev_bid is None or bid <= prev_bid):
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side="SELL",
                zone_id=zid,
                sl_anchor_low=l,
                sl_anchor_high=max(h, float(prev_c["high"])),
                reason=f"PA Bearish Engulfing M1 (close={c:.2f})",
                weight=int(cat.get("weight", 7)),
            )

    return None


def evaluate_momentum_ema_category(
    *,
    cat: dict[str, Any],
    m1_rates: Sequence[dict],
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    point: float,
    used_zone_ids: set[str],
) -> Optional[StrategyTrigger]:
    """Evaluate M1 EMA fast/slow alignment + RSI healthy momentum pullback."""
    if len(m1_rates) < 30:
        return None
    params = cat.get("params") or {}
    fast_p = int(params.get("ema_fast", 9))
    slow_p = int(params.get("ema_slow", 21))
    rsi_buy_min = float(params.get("rsi_buy_min", 42.0))
    rsi_buy_max = float(params.get("rsi_buy_max", 68.0))
    rsi_sell_min = float(params.get("rsi_sell_min", 32.0))
    rsi_sell_max = float(params.get("rsi_sell_max", 58.0))

    closes = [float(r["close"]) for r in m1_rates[:-1]]
    ema_fast = compute_ema(closes, fast_p)
    ema_slow = compute_ema(closes, slow_p)
    rsi = compute_rsi(closes, 14)
    last_bar = m1_rates[-2]
    bar_t = int(last_bar["time"])
    proximity = 45 * point

    if ema_fast > ema_slow + 5 * point and rsi_buy_min <= rsi <= rsi_buy_max:
        zid = f"EMA_BUY_{bar_t}"
        if (
            zid not in used_zone_ids
            and abs(ask - ema_fast) <= proximity
            and (prev_ask is None or ask > prev_ask)
        ):
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side="BUY",
                zone_id=zid,
                sl_anchor_low=min(float(last_bar["low"]), ema_slow) - 30 * point,
                sl_anchor_high=ema_fast,
                reason=f"Momentum EMA{fast_p}>{slow_p} BUY (RSI={rsi:.1f}, EMA={ema_fast:.2f})",
                weight=int(cat.get("weight", 7)),
            )

    if ema_fast < ema_slow - 5 * point and rsi_sell_min <= rsi <= rsi_sell_max:
        zid = f"EMA_SELL_{bar_t}"
        if (
            zid not in used_zone_ids
            and abs(bid - ema_fast) <= proximity
            and (prev_bid is None or bid < prev_bid)
        ):
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side="SELL",
                zone_id=zid,
                sl_anchor_low=ema_fast,
                sl_anchor_high=max(float(last_bar["high"]), ema_slow) + 30 * point,
                reason=f"Momentum EMA{fast_p}<{slow_p} SELL (RSI={rsi:.1f}, EMA={ema_fast:.2f})",
                weight=int(cat.get("weight", 7)),
            )
    return None


def extract_snr_levels(
    rates: Sequence[dict],
    *,
    min_gap_price: float = 0.60,
    max_levels: int = 4,
) -> dict[str, list[float]]:
    """Extract distinct Support and Resistance horizontal levels for chart overlay."""
    swings = detect_swings(rates, left=2, right=2)
    supports_raw = [s.price for s in reversed(swings) if s.kind == "LOW"]
    resistances_raw = [s.price for s in reversed(swings) if s.kind == "HIGH"]

    def _dedupe(levels: list[float]) -> list[float]:
        chosen: list[float] = []
        for px in levels:
            if all(abs(px - c) >= min_gap_price for c in chosen):
                chosen.append(round(px, 2))
            if len(chosen) >= max_levels:
                break
        return chosen

    return {
        "supports": _dedupe(supports_raw),
        "resistances": _dedupe(resistances_raw),
    }


def detect_price_action_markers(
    rates: Sequence[dict],
    *,
    min_wick_ratio: float = 1.6,
) -> list[dict[str, Any]]:
    """Detect Pin Bar and Engulfing markers across visible closed candles."""
    markers: list[dict[str, Any]] = []
    if len(rates) < 4:
        return markers

    for i in range(1, len(rates) - 1):
        prev_c = rates[i - 1]
        cur = rates[i]
        t = int(cur["time"])
        o, h, l, c = float(cur["open"]), float(cur["high"]), float(cur["low"]), float(cur["close"])
        po, pc = float(prev_c["open"]), float(prev_c["close"])
        body = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l

        if lower_wick >= max(body, 0.05) * min_wick_ratio and c >= o:
            markers.append({"time": t, "price": l, "side": "BUY", "label": "PIN▲"})
        elif upper_wick >= max(body, 0.05) * min_wick_ratio and c <= o:
            markers.append({"time": t, "price": h, "side": "SELL", "label": "PIN▼"})
        elif pc < po and c > o and c > po and o <= pc + 0.15:
            markers.append({"time": t, "price": l, "side": "BUY", "label": "ENG▲"})
        elif pc > po and c < o and c < po and o >= pc - 0.15:
            markers.append({"time": t, "price": h, "side": "SELL", "label": "ENG▼"})

    return markers[-12:]


def evaluate_strict_execution_rules(
    *,
    cat: dict[str, Any],
    h4_rates: Sequence[dict],
    h1_rates: Sequence[dict],
    m15_rates: Sequence[dict],
    bid: float,
    ask: float,
    point: float,
    used_zone_ids: set[str],
) -> Optional[StrategyTrigger]:
    """Evaluate Hybrid Trend Following (H4) + SMC Fresh POI (H1) + M15 Micro Trigger."""
    if len(h4_rates) < 40 or len(h1_rates) < 40 or len(m15_rates) < 25:
        return None

    params = cat.get("params") or {}
    ema_fast_p = int(params.get("ema_fast", 50))
    ema_slow_p = int(params.get("ema_slow", 200))
    max_ema_atr_dist = float(params.get("max_ema_atr_distance", 3.0))
    choppy_max = int(params.get("choppy_crossovers_max", 3))
    require_fresh_poi = bool(params.get("require_fresh_poi", True))
    min_confirmations = int(params.get("min_trigger_confirmations", 2))
    min_wick_ratio = float(params.get("min_pinbar_wick_ratio", 2.0))
    sl_atr_buffer = float(params.get("sl_atr_buffer", 0.2))
    min_rr_ratio = float(params.get("min_rr_ratio", 2.0))
    tp_rr_ratio = float(params.get("tp_rr_ratio", 3.0))

    # --- STEP 1: MACRO BIAS FILTER (H4) ---
    h4_highs = [float(r["high"]) for r in h4_rates]
    h4_lows = [float(r["low"]) for r in h4_rates]
    h4_closes = [float(r["close"]) for r in h4_rates]
    ema50_h4 = compute_ema(h4_closes, ema_fast_p)
    ema200_series = compute_ema_series(h4_closes, ema_slow_p)
    ema200_h4 = float(ema200_series[-1])
    atr_h4 = compute_atr(h4_highs, h4_lows, h4_closes, 14)
    if atr_h4 <= 0:
        return None

    # No-Trade Zone 1: choppy crossing of EMA 200 over last 20 H4 bars
    recent_len = min(20, len(h4_closes))
    signs = [
        1 if h4_closes[-recent_len + idx] >= ema200_series[-recent_len + idx] else -1
        for idx in range(recent_len)
    ]
    crossovers = sum(1 for k in range(1, len(signs)) if signs[k] != signs[k - 1])
    if crossovers >= choppy_max:
        return None

    # No-Trade Zone 2: price stretched > 3x ATR from H4 EMA 50
    h4_cur_close = h4_closes[-1]
    if abs(h4_cur_close - ema50_h4) > max_ema_atr_dist * atr_h4:
        return None

    h4_swings = detect_swings(h4_rates, left=2, right=2)
    h4_highs_sw = [s.price for s in h4_swings if s.kind == "HIGH"]
    h4_lows_sw = [s.price for s in h4_swings if s.kind == "LOW"]
    h4_struct = detect_structure_bias(h4_rates, left=2, right=2)

    macro_side: Optional[Literal["BUY", "SELL"]] = None
    if h4_cur_close > ema200_h4 and ema50_h4 > ema200_h4:
        hh_hl = (
            len(h4_highs_sw) >= 2
            and len(h4_lows_sw) >= 2
            and h4_highs_sw[-1] > h4_highs_sw[-2]
            and h4_lows_sw[-1] > h4_lows_sw[-2]
        )
        if hh_hl or h4_struct.bias == "BULLISH":
            macro_side = "BUY"
    elif h4_cur_close < ema200_h4 and ema50_h4 < ema200_h4:
        ll_lh = (
            len(h4_highs_sw) >= 2
            and len(h4_lows_sw) >= 2
            and h4_highs_sw[-1] < h4_highs_sw[-2]
            and h4_lows_sw[-1] < h4_lows_sw[-2]
        )
        if ll_lh or h4_struct.bias == "BEARISH":
            macro_side = "SELL"

    if macro_side is None:
        return None

    # --- STEP 2: POINT OF INTEREST (H1 Fresh Demand/Supply OB + Fib Golden Pocket / EMA 50) ---
    bias_filter = "BULLISH" if macro_side == "BUY" else "BEARISH"
    obs = detect_order_blocks(h1_rates, bias_filter=bias_filter, lookback=min(100, len(h1_rates)))
    if not obs:
        return None

    h1_closes = [float(r["close"]) for r in h1_rates]
    h1_highs = [float(r["high"]) for r in h1_rates]
    h1_lows = [float(r["low"]) for r in h1_rates]
    ema50_h1 = compute_ema(h1_closes, 50)
    atr_h1 = compute_atr(h1_highs, h1_lows, h1_closes, 14)

    h1_swings = detect_swings(h1_rates[-80:], left=2, right=2)
    sw_lows = [s.price for s in h1_swings if s.kind == "LOW"]
    sw_highs = [s.price for s in h1_swings if s.kind == "HIGH"]
    gp_low = gp_high = None
    if sw_lows and sw_highs and sw_highs[-1] > sw_lows[-1]:
        leg_low, leg_high = sw_lows[-1], sw_highs[-1]
        rng = leg_high - leg_low
        if macro_side == "BUY":
            gp_high = leg_high - 0.618 * rng
            gp_low = leg_high - 0.786 * rng
        else:
            gp_low = leg_low + 0.618 * rng
            gp_high = leg_low + 0.786 * rng

    time_to_idx = {int(r["time"]): idx for idx, r in enumerate(h1_rates)}
    ref_px = ask if macro_side == "BUY" else bid
    tol = max(atr_h1 * 0.15, 25 * point)

    best_poi = None
    best_score = -1
    for ob in reversed(obs):
        ob_idx = time_to_idx.get(int(ob.time))
        if ob_idx is None:
            continue
        if require_fresh_poi and ob_idx < len(h1_rates) - 3:
            touched_before = any(
                float(r["low"]) <= ob.high and float(r["high"]) >= ob.low
                for r in h1_rates[ob_idx + 2 : -2]
            )
            if touched_before:
                continue

        # Price must currently be in or touching this H1 POI
        in_zone = (ob.low - tol) <= ref_px <= (ob.high + tol)
        recent_m15_touch = any(
            float(r["low"]) <= ob.high + tol and float(r["high"]) >= ob.low - tol
            for r in m15_rates[-3:]
        )
        if not (in_zone or recent_m15_touch):
            continue

        score = 1
        if gp_low is not None and gp_high is not None:
            if ob.low <= gp_high and ob.high >= gp_low:
                score += 2
        if abs(((ob.low + ob.high) / 2.0) - ema50_h1) <= max(atr_h1 * 0.75, 1.5):
            score += 1
        if score > best_score:
            best_score = score
            best_poi = ob

    if best_poi is None:
        return None

    # --- STEP 3: MICRO ENTRY TRIGGER (M15, minimal 2 of 3) ---
    m15_highs = [float(r["high"]) for r in m15_rates]
    m15_lows = [float(r["low"]) for r in m15_rates]
    m15_closes = [float(r["close"]) for r in m15_rates]
    atr_m15 = compute_atr(m15_highs, m15_lows, m15_closes, 14)
    if atr_m15 <= 0:
        return None

    # Exclude currently forming or very latest bar when measuring prior swing extremes
    prior_m15 = m15_rates[-16:-2]
    if len(prior_m15) < 5:
        return None
    prior_sw_low = min(float(r["low"]) for r in prior_m15)
    prior_sw_high = max(float(r["high"]) for r in prior_m15)

    last_closed = m15_rates[-2]
    prev_closed = m15_rates[-3]
    recent_sweep_bars = m15_rates[-4:-1]

    # Condition 1: Liquidity Sweep
    sweep_ok = False
    sweep_extreme: Optional[float] = None
    if macro_side == "BUY":
        swept = [
            r for r in recent_sweep_bars
            if float(r["low"]) < prior_sw_low and float(r["close"]) > prior_sw_low
        ]
        if swept:
            sweep_ok = True
            sweep_extreme = min(float(r["low"]) for r in swept)
    else:
        swept = [
            r for r in recent_sweep_bars
            if float(r["high"]) > prior_sw_high and float(r["close"]) < prior_sw_high
        ]
        if swept:
            sweep_ok = True
            sweep_extreme = max(float(r["high"]) for r in swept)

    # Condition 2: CHoCH (impulsive candle breaking minor structure + leaving FVG)
    choch_ok = False
    fvgs_m15 = detect_fvgs(m15_rates[-20:], bias_filter=bias_filter)
    minor_swings = detect_swings(m15_rates[-24:-1], left=2, right=2)
    lo = float(last_closed["open"])
    lh = float(last_closed["high"])
    ll = float(last_closed["low"])
    lc = float(last_closed["close"])
    full_range = max(lh - ll, 0.01)
    body = abs(lc - lo)
    impulsive_body = body >= 0.50 * full_range
    if macro_side == "BUY":
        minor_highs = [s.price for s in minor_swings if s.kind == "HIGH"]
        if lc > lo and impulsive_body and minor_highs and lc > minor_highs[-1] and fvgs_m15:
            choch_ok = True
    else:
        minor_lows = [s.price for s in minor_swings if s.kind == "LOW"]
        if lc < lo and impulsive_body and minor_lows and lc < minor_lows[-1] and fvgs_m15:
            choch_ok = True

    # Condition 3: Price Action (Engulfing / Pin Bar wick >= 2x body) + Volume > avg(20)
    pa_ok = False
    po = float(prev_closed["open"])
    pc = float(prev_closed["close"])
    upper_wick = lh - max(lo, lc)
    lower_wick = min(lo, lc) - ll
    vols = [float(r.get("tick_volume") or 1.0) for r in m15_rates[-21:-1]]
    avg_vol_20 = sum(vols) / max(1, len(vols))
    cur_vol = float(last_closed.get("tick_volume") or 1.0)
    vol_above_avg = cur_vol > avg_vol_20 if avg_vol_20 > 1.0 else True

    if macro_side == "BUY":
        is_pin = lower_wick >= max(body, 0.05) * min_wick_ratio and lc >= lo
        is_engulf = pc < po and lc > lo and lc > po and lo <= pc + 0.15
        if (is_pin or is_engulf) and vol_above_avg:
            pa_ok = True
    else:
        is_pin = upper_wick >= max(body, 0.05) * min_wick_ratio and lc <= lo
        is_engulf = pc > po and lc < lo and lc < po and lo >= pc - 0.15
        if (is_pin or is_engulf) and vol_above_avg:
            pa_ok = True

    confirmations = int(sweep_ok) + int(choch_ok) + int(pa_ok)
    if confirmations < min_confirmations:
        return None

    m15_t = int(last_closed["time"])
    zid = f"STRICT_{macro_side}_{int(best_poi.time)}_{m15_t}"
    if zid in used_zone_ids:
        return None

    # --- STEP 4: RISK & ORDER PARAMETERS (R:R >= 1:2 validation) ---
    buf = sl_atr_buffer * atr_m15
    if macro_side == "BUY":
        distal = min(best_poi.low, sweep_extreme) if sweep_extreme is not None else best_poi.low
        sl_price = distal - buf
        sl_dist = max(ref_px - sl_price, atr_m15 * 0.5)
        opposing_targets = [p for p in h1_highs[-60:] if p > ref_px + sl_dist * min_rr_ratio]
        target_px = max(opposing_targets) if opposing_targets else (ref_px + sl_dist * tp_rr_ratio)
        tp_dist = max(target_px - ref_px, sl_dist * tp_rr_ratio)
    else:
        distal = max(best_poi.high, sweep_extreme) if sweep_extreme is not None else best_poi.high
        sl_price = distal + buf
        sl_dist = max(sl_price - ref_px, atr_m15 * 0.5)
        opposing_targets = [p for p in h1_lows[-60:] if p < ref_px - sl_dist * min_rr_ratio]
        target_px = min(opposing_targets) if opposing_targets else (ref_px - sl_dist * tp_rr_ratio)
        tp_dist = max(ref_px - target_px, sl_dist * tp_rr_ratio)

    if sl_dist <= 0 or (tp_dist / sl_dist) < min_rr_ratio:
        return None

    tags = []
    if sweep_ok:
        tags.append("Sweep")
    if choch_ok:
        tags.append("CHoCH+FVG")
    if pa_ok:
        tags.append("PA+Vol")

    return StrategyTrigger(
        category_id=cat["id"],
        category_name=cat["name"],
        side=macro_side,
        zone_id=zid,
        sl_anchor_low=best_poi.low if macro_side == "BUY" else distal,
        sl_anchor_high=distal if macro_side == "SELL" else best_poi.high,
        reason=(
            f"STRICT RULES {macro_side}: H4 EMA50/200 aligned + Fresh H1 POI "
            f"[{best_poi.low:.2f}-{best_poi.high:.2f}] + M15 {'+'.join(tags)} ({confirmations}/3)"
        ),
        weight=int(cat.get("weight", 10)),
        sl_distance_override=round(sl_dist, 4),
        tp_distance_override=round(tp_dist, 4),
    )


def evaluate_chart_patterns_category(
    *,
    cat: dict[str, Any],
    h1_rates: Sequence[dict],
    m5_rates: Sequence[dict],
    m1_rates: Sequence[dict],
    bid: float,
    ask: float,
    point: float,
    used_zone_ids: set[str],
) -> Optional[StrategyTrigger]:
    """Evaluate classical geometric Chart Patterns across M5 (primary) and M1."""
    params = cat.get("params") or {}
    req_htf = bool(params.get("require_htf_alignment", False))
    h1_bias = detect_structure_bias(h1_rates, left=2, right=2).bias if h1_rates else "NEUTRAL"

    for tf_label, rates in (("M5", m5_rates), ("M1", m1_rates)):
        match = detect_chart_pattern_signal(
            rates=rates,
            tf_label=tf_label,
            bid=bid,
            ask=ask,
            point=point,
            used_zone_ids=used_zone_ids,
            params=params,
        )
        if match is None:
            continue
        if req_htf and (
            (match.side == "BUY" and h1_bias == "BEARISH")
            or (match.side == "SELL" and h1_bias == "BULLISH")
        ):
            continue
        return StrategyTrigger(
            category_id=cat["id"],
            category_name=cat["name"],
            side=match.side,
            zone_id=match.zone_id,
            sl_anchor_low=match.sl_anchor_low,
            sl_anchor_high=match.sl_anchor_high,
            reason=f"{match.reason} | H1={h1_bias}",
            weight=int(cat.get("weight", 8)),
        )
    return None


def evaluate_candlestick_patterns_category(
    *,
    cat: dict[str, Any],
    m5_rates: Sequence[dict],
    m1_rates: Sequence[dict],
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    point: float,
    used_zone_ids: set[str],
) -> Optional[StrategyTrigger]:
    """Evaluate Single, Double & Triple/Multi Candlestick models on closed M5/M1 bars."""
    params = cat.get("params") or {}
    scan_targets: list[tuple[str, Sequence[dict]]] = []
    if bool(params.get("scan_m5", True)):
        scan_targets.append(("M5", m5_rates))
    if bool(params.get("scan_m1", True)):
        scan_targets.append(("M1", m1_rates))

    for tf_label, rates in scan_targets:
        match = detect_candlestick_pattern_signal(
            rates=rates,
            tf_label=tf_label,
            bid=bid,
            ask=ask,
            prev_bid=prev_bid,
            prev_ask=prev_ask,
            point=point,
            used_zone_ids=used_zone_ids,
            params=params,
        )
        if match is not None:
            return StrategyTrigger(
                category_id=cat["id"],
                category_name=cat["name"],
                side=match.side,
                zone_id=match.zone_id,
                sl_anchor_low=match.sl_anchor_low,
                sl_anchor_high=match.sl_anchor_high,
                reason=match.reason,
                weight=int(cat.get("weight", 8)),
            )
    return None


def evaluate_rbr_dbd_category(
    *,
    cat: dict[str, Any],
    h1_rates: Sequence[dict],
    m5_rates: Sequence[dict],
    m1_rates: Sequence[dict],
    trading_mode: str,
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    point: float,
    used_zone_ids: set[str],
) -> Optional[StrategyTrigger]:
    """Evaluate fast-momentum Rally-Base-Rally / Drop-Base-Drop adjusted to trading mode."""
    params = cat.get("params") or {}
    is_agg = str(trading_mode).upper() == "AGGRESSIVE"
    prefix = "agg_" if is_agg else "cons_"
    req_htf = bool(params.get(f"{prefix}require_htf_alignment", not is_agg))
    h1_bias = detect_structure_bias(h1_rates, left=2, right=2).bias if h1_rates else "NEUTRAL"

    scan_targets: list[tuple[str, Sequence[dict]]] = []
    if bool(params.get("scan_m5", True)):
        scan_targets.append(("M5", m5_rates))
    if bool(params.get("scan_m1", True)):
        scan_targets.append(("M1", m1_rates))

    for tf_label, rates in scan_targets:
        match = detect_rbr_dbd_signal(
            rates=rates,
            tf_label=tf_label,
            trading_mode=trading_mode,
            bid=bid,
            ask=ask,
            prev_bid=prev_bid,
            prev_ask=prev_ask,
            point=point,
            used_zone_ids=used_zone_ids,
            params=params,
        )
        if match is None:
            continue
        if req_htf and (
            (match.side == "BUY" and h1_bias != "BULLISH")
            or (match.side == "SELL" and h1_bias != "BEARISH")
        ):
            continue
        return StrategyTrigger(
            category_id=cat["id"],
            category_name=cat["name"],
            side=match.side,
            zone_id=match.zone_id,
            sl_anchor_low=match.sl_anchor_low,
            sl_anchor_high=match.sl_anchor_high,
            reason=f"{match.reason} ({'Agresif' if is_agg else 'Konservatif'} | H1={h1_bias})",
            weight=int(cat.get("weight", 9)),
        )
    return None
