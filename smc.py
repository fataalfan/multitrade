"""Deterministic Smart Money Concept (SMC) detector for H1, M5, M1, and Tick execution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional, Sequence


Bias = Literal["BULLISH", "BEARISH", "NEUTRAL"]


@dataclass(frozen=True)
class SwingPoint:
    index: int
    time: int
    price: float
    kind: Literal["HIGH", "LOW"]


@dataclass(frozen=True)
class StructureResult:
    bias: Bias
    last_event: Literal["BOS", "CHoCH", "NONE"]
    last_swing_high: Optional[float]
    last_swing_low: Optional[float]


@dataclass(frozen=True)
class SMCZone:
    kind: Literal["OB", "FVG"]
    bias: Literal["BULLISH", "BEARISH"]
    time: int
    low: float
    high: float


@dataclass(frozen=True)
class POIZone:
    zone_id: str
    bias: Literal["BULLISH", "BEARISH"]
    low: float
    high: float
    ob_low: float
    ob_high: float
    fvg_low: float
    fvg_high: float
    created_time: int


def detect_swings(rates: Sequence[dict], left: int = 2, right: int = 2) -> list[SwingPoint]:
    """Detect fractal swing highs and swing lows on closed candles."""
    closed = rates[:-1] if len(rates) > left + right + 2 else rates
    swings: list[SwingPoint] = []
    for i in range(left, len(closed) - right):
        hi = float(closed[i]["high"])
        lo = float(closed[i]["low"])
        t = int(closed[i]["time"])

        is_high = all(hi >= float(closed[i - k]["high"]) for k in range(1, left + 1)) and all(
            hi > float(closed[i + k]["high"]) for k in range(1, right + 1)
        )
        is_low = all(lo <= float(closed[i - k]["low"]) for k in range(1, left + 1)) and all(
            lo < float(closed[i + k]["low"]) for k in range(1, right + 1)
        )
        if is_high:
            swings.append(SwingPoint(index=i, time=t, price=hi, kind="HIGH"))
        if is_low:
            swings.append(SwingPoint(index=i, time=t, price=lo, kind="LOW"))
    return sorted(swings, key=lambda s: (s.index, 0 if s.kind == "LOW" else 1))


def detect_structure_bias(rates: Sequence[dict], left: int = 2, right: int = 2) -> StructureResult:
    """Determine dominant SMC bias via recent Break of Structure (BOS) or CHoCH."""
    closed = rates[:-1] if len(rates) > 10 else rates
    swings = detect_swings(rates, left=left, right=right)
    highs = [s for s in swings if s.kind == "HIGH"]
    lows = [s for s in swings if s.kind == "LOW"]
    if not highs or not lows:
        return StructureResult("NEUTRAL", "NONE", None, None)

    bias: Bias = "NEUTRAL"
    last_event: Literal["BOS", "CHoCH", "NONE"] = "NONE"

    last_sh: Optional[SwingPoint] = None
    last_sl: Optional[SwingPoint] = None
    swing_map: dict[int, list[SwingPoint]] = {}
    for s in swings:
        swing_map.setdefault(s.index, []).append(s)

    for i, bar in enumerate(closed):
        for s in swing_map.get(i - right, []):
            if s.kind == "HIGH":
                last_sh = s
            else:
                last_sl = s

        close_px = float(bar["close"])
        if last_sh is not None and close_px > last_sh.price:
            last_event = "BOS" if bias == "BULLISH" else "CHoCH"
            bias = "BULLISH"
            last_sh = None
        elif last_sl is not None and close_px < last_sl.price:
            last_event = "BOS" if bias == "BEARISH" else "CHoCH"
            bias = "BEARISH"
            last_sl = None

    return StructureResult(
        bias=bias,
        last_event=last_event,
        last_swing_high=highs[-1].price if highs else None,
        last_swing_low=lows[-1].price if lows else None,
    )


def detect_fvgs(
    rates: Sequence[dict],
    bias_filter: Optional[Literal["BULLISH", "BEARISH"]] = None,
    lookback: int = 80,
) -> list[SMCZone]:
    """Detect unmitigated 3-candle Fair Value Gaps (FVG) on closed candles."""
    closed = rates[:-1] if len(rates) > 5 else rates
    start_idx = max(2, len(closed) - lookback)
    zones: list[SMCZone] = []

    for i in range(start_idx, len(closed)):
        c0 = closed[i - 2]
        c2 = closed[i]
        c0_hi, c0_lo = float(c0["high"]), float(c0["low"])
        c2_hi, c2_lo = float(c2["high"]), float(c2["low"])
        t_mid = int(closed[i - 1]["time"])

        # Bullish FVG: candle[i].low > candle[i-2].high
        if c2_lo > c0_hi and bias_filter in (None, "BULLISH"):
            z_low, z_high = c0_hi, c2_lo
            mitigated = any(float(closed[j]["close"]) < z_low for j in range(i + 1, len(closed)))
            if not mitigated:
                zones.append(SMCZone("FVG", "BULLISH", t_mid, z_low, z_high))

        # Bearish FVG: candle[i].high < candle[i-2].low
        if c2_hi < c0_lo and bias_filter in (None, "BEARISH"):
            z_low, z_high = c2_hi, c0_lo
            mitigated = any(float(closed[j]["close"]) > z_high for j in range(i + 1, len(closed)))
            if not mitigated:
                zones.append(SMCZone("FVG", "BEARISH", t_mid, z_low, z_high))

    return zones


def detect_order_blocks(
    rates: Sequence[dict],
    bias_filter: Optional[Literal["BULLISH", "BEARISH"]] = None,
    lookback: int = 80,
) -> list[SMCZone]:
    """Detect unmitigated Order Blocks (last opposing candle before impulsive displacement)."""
    closed = rates[:-1] if len(rates) > 6 else rates
    start_idx = max(1, len(closed) - lookback)
    zones: list[SMCZone] = []

    for i in range(start_idx, len(closed) - 2):
        ob = closed[i]
        nxt = closed[i + 1]
        nxt2 = closed[i + 2]
        ob_o, ob_c = float(ob["open"]), float(ob["close"])
        ob_hi, ob_lo = float(ob["high"]), float(ob["low"])
        t_ob = int(ob["time"])

        # Bullish OB: bearish candle followed by strong bullish break above ob_hi
        if ob_c < ob_o and bias_filter in (None, "BULLISH"):
            impulsive = float(nxt["close"]) > ob_hi or (
                float(nxt["close"]) > float(nxt["open"]) and float(nxt2["close"]) > ob_hi
            )
            if impulsive:
                mitigated = any(
                    float(closed[j]["close"]) < ob_lo for j in range(i + 2, len(closed))
                )
                if not mitigated:
                    zones.append(SMCZone("OB", "BULLISH", t_ob, ob_lo, ob_hi))

        # Bearish OB: bullish candle followed by strong bearish break below ob_lo
        if ob_c > ob_o and bias_filter in (None, "BEARISH"):
            impulsive = float(nxt["close"]) < ob_lo or (
                float(nxt["close"]) < float(nxt["open"]) and float(nxt2["close"]) < ob_lo
            )
            if impulsive:
                mitigated = any(
                    float(closed[j]["close"]) > ob_hi for j in range(i + 2, len(closed))
                )
                if not mitigated:
                    zones.append(SMCZone("OB", "BEARISH", t_ob, ob_lo, ob_hi))

    return zones


def find_active_poi_zones(
    m1_rates: Sequence[dict],
    bias: Literal["BULLISH", "BEARISH"],
    used_zone_ids: set[str],
    lookback: int = 80,
) -> list[POIZone]:
    """Find unmitigated M1 OB + FVG overlap zones aligned with bias and not yet traded."""
    obs = detect_order_blocks(m1_rates, bias_filter=bias, lookback=lookback)
    fvgs = detect_fvgs(m1_rates, bias_filter=bias, lookback=lookback)

    pois: list[POIZone] = []
    for ob in reversed(obs):
        for fvg in reversed(fvgs):
            # FVG should form right at or immediately after the OB displacement
            if fvg.time < ob.time:
                continue
            ov_low = max(ob.low, fvg.low)
            ov_high = min(ob.high, fvg.high)
            # Strict overlap (or up to $0.10 adjacency tolerance for M1 Gold spreads)
            if ov_low <= ov_high + 0.10:
                zone_low = min(ov_low, ov_high)
                zone_high = max(ov_low, ov_high)
                zone_id = f"{bias}_{ob.time}_{fvg.time}"
                if zone_id in used_zone_ids:
                    continue
                pois.append(
                    POIZone(
                        zone_id=zone_id,
                        bias=bias,
                        low=zone_low,
                        high=zone_high,
                        ob_low=ob.low,
                        ob_high=ob.high,
                        fvg_low=fvg.low,
                        fvg_high=fvg.high,
                        created_time=fvg.time,
                    )
                )
    return pois


def is_in_opposing_m5_zone(
    price: float,
    m5_rates: Sequence[dict],
    bias: Literal["BULLISH", "BEARISH"],
    buffer_price: float = 0.25,
) -> bool:
    """Return True if price sits inside an opposing M5 Order Block or FVG."""
    opposing: Literal["BULLISH", "BEARISH"] = "BEARISH" if bias == "BULLISH" else "BULLISH"
    obs = detect_order_blocks(m5_rates, bias_filter=opposing, lookback=80)
    fvgs = detect_fvgs(m5_rates, bias_filter=opposing, lookback=80)
    for z in obs + fvgs:
        if (z.low - buffer_price) <= price <= (z.high + buffer_price):
            return True
    return False
