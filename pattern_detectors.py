"""Deterministic XAUUSD Chart Pattern & Candlestick Model detectors.

Adapted for 24-hour spot CFD / XAUUSD price feeds:
- Trend-context gating distinguishes Hammer vs Hanging Man and Inverted Hammer vs Shooting Star.
- Gap-based classic patterns (Piercing, Dark Cloud, Tasuki, Kicker, Abandoned Baby, Island) support
  spot CFD tolerance where consecutive M1/M5 opens sit very close to prior closes.
- Swing-based geometric structures (Reversal, Continuation, Bilateral) validate necklines and
  breakouts on closed candles plus live bid/ask triggers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Optional, Sequence

from indicators import compute_atr, compute_ema
from smc import detect_swings


@dataclass(frozen=True)
class PatternMatch:
    """Detected pattern or candlestick signal ready for strategy evaluation."""

    side: Literal["BUY", "SELL"]
    pattern_name: str
    family: str
    zone_id: str
    sl_anchor_low: float
    sl_anchor_high: float
    reason: str


def _candle(bar: dict[str, Any]) -> tuple[int, float, float, float, float]:
    return (
        int(bar["time"]),
        float(bar["open"]),
        float(bar["high"]),
        float(bar["low"]),
        float(bar["close"]),
    )


def _stats(bar: dict[str, Any]) -> dict[str, float]:
    t, o, h, l, c = _candle(bar)
    rng = max(h - l, 1e-6)
    body = abs(c - o)
    upper = max(0.0, h - max(o, c))
    lower = max(0.0, min(o, c) - l)
    return {
        "time": float(t),
        "open": o,
        "high": h,
        "low": l,
        "close": c,
        "range": rng,
        "body": body,
        "upper": upper,
        "lower": lower,
        "mid": (o + c) * 0.5,
        "is_bull": 1.0 if c > o else 0.0,
        "is_bear": 1.0 if c < o else 0.0,
    }


def _prior_trend_direction(bars: Sequence[dict[str, Any]], end_idx: int) -> Literal["UP", "DOWN", "FLAT"]:
    """Determine short-term trend direction immediately preceding index `end_idx`."""
    start = max(0, end_idx - 12)
    window = bars[start:end_idx]
    if len(window) < 4:
        return "FLAT"
    closes = [float(b["close"]) for b in window]
    ema_f = compute_ema(closes, min(5, len(closes)))
    ema_s = compute_ema(closes, min(10, len(closes)))
    slope = closes[-1] - closes[0]
    atr = compute_atr(
        [float(b["high"]) for b in window],
        [float(b["low"]) for b in window],
        closes,
        min(7, len(closes) - 1),
    )
    thresh = max(atr * 0.35, 0.15)
    if slope > thresh and ema_f >= ema_s:
        return "UP"
    if slope < -thresh and ema_f <= ema_s:
        return "DOWN"
    return "FLAT"


def detect_candlestick_pattern_signal(
    *,
    rates: Sequence[dict[str, Any]],
    tf_label: str,
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    point: float,
    used_zone_ids: set[str],
    params: dict[str, Any],
) -> Optional[PatternMatch]:
    """Scan the latest closed bar (+1..4 prior closed bars) for Single, Double, or Triple/Multi candlestick models."""
    if len(rates) < 10:
        return None

    enable_single = bool(params.get("enable_single", True))
    enable_double = bool(params.get("enable_double", True))
    enable_triple = bool(params.get("enable_triple_multi", True))
    req_trend = bool(params.get("require_trend_context", True))
    min_wick_ratio = float(params.get("min_wick_ratio", 2.0))
    level_tol = float(params.get("level_tolerance_points", 8)) * point
    gap_tol = float(params.get("gap_tolerance_points", 5)) * point
    doji_body_ratio = float(params.get("doji_max_body_ratio", 0.12))

    # Closed bars only (rates[-1] is still forming)
    c_idx = len(rates) - 2
    if c_idx < 5:
        return None

    b1 = _stats(rates[c_idx])          # latest closed candle
    b2 = _stats(rates[c_idx - 1])      # 1 candle before
    b3 = _stats(rates[c_idx - 2])      # 2 candles before
    b4 = _stats(rates[c_idx - 3])
    b5 = _stats(rates[c_idx - 4])

    trend = _prior_trend_direction(rates, c_idx)
    t_id = int(b1["time"])
    min_body = max(point * 8.0, 0.04)

    def _is_doji(s: dict[str, float]) -> bool:
        return s["range"] > min_body * 0.5 and s["body"] <= s["range"] * doji_body_ratio

    def _tick_ok(side: Literal["BUY", "SELL"]) -> bool:
        if side == "BUY":
            return prev_ask is None or ask >= prev_ask
        return prev_bid is None or bid <= prev_bid

    def _emit(
        side: Literal["BUY", "SELL"],
        code: str,
        name: str,
        family: str,
        bars_used: Sequence[dict[str, float]],
    ) -> Optional[PatternMatch]:
        if not _tick_ok(side):
            return None
        zid = f"CS_{tf_label}_{code}_{side}_{t_id}"
        if zid in used_zone_ids:
            return None
        low = min(x["low"] for x in bars_used)
        high = max(x["high"] for x in bars_used)
        return PatternMatch(
            side=side,
            pattern_name=name,
            family=family,
            zone_id=zid,
            sl_anchor_low=low,
            sl_anchor_high=high,
            reason=f"{tf_label} {name} ({family}, trend={trend})",
        )

    # ---------------- C. TRIPLE & MULTI-CANDLESTICK PATTERNS ----------------
    if enable_triple:
        # Three White Soldiers / Three Black Crows
        if (
            b3["is_bull"] and b2["is_bull"] and b1["is_bull"]
            and b3["body"] >= min_body and b2["body"] >= min_body and b1["body"] >= min_body
            and b2["close"] > b3["close"] and b1["close"] > b2["close"]
            and b2["open"] >= min(b3["open"], b3["close"]) - level_tol
            and b1["open"] >= min(b2["open"], b2["close"]) - level_tol
            and b1["upper"] <= b1["body"] * 0.45 and b2["upper"] <= b2["body"] * 0.45
        ):
            m = _emit("BUY", "3WS", "Three White Soldiers", "Triple/Multi", (b3, b2, b1))
            if m:
                return m

        if (
            b3["is_bear"] and b2["is_bear"] and b1["is_bear"]
            and b3["body"] >= min_body and b2["body"] >= min_body and b1["body"] >= min_body
            and b2["close"] < b3["close"] and b1["close"] < b2["close"]
            and b2["open"] <= max(b3["open"], b3["close"]) + level_tol
            and b1["open"] <= max(b2["open"], b2["close"]) + level_tol
            and b1["lower"] <= b1["body"] * 0.45 and b2["lower"] <= b2["body"] * 0.45
        ):
            m = _emit("SELL", "3BC", "Three Black Crows", "Triple/Multi", (b3, b2, b1))
            if m:
                return m

        # Advance Block (3 bullish bars with shrinking bodies & growing upper wicks -> Bearish reversal)
        if (
            b3["is_bull"] and b2["is_bull"] and b1["is_bull"]
            and b3["body"] > b2["body"] > b1["body"] >= min_body * 0.5
            and b1["upper"] >= b1["body"] * 0.8
            and (not req_trend or trend == "UP")
        ):
            m = _emit("SELL", "ADV_BLK", "Advance Block", "Triple/Multi", (b3, b2, b1))
            if m:
                return m

        # Abandoned Baby & Morning/Evening Doji Star & Morning/Evening Star
        if b3["is_bear"] and b3["body"] >= min_body and b1["is_bull"] and b1["body"] >= min_body:
            small_mid = b2["body"] <= b3["body"] * 0.45
            if small_mid and b1["close"] >= b3["mid"] and (not req_trend or trend == "DOWN"):
                if _is_doji(b2) and b2["high"] < b3["low"] and b2["high"] < b1["low"]:
                    m = _emit("BUY", "AB_BABY", "Bullish Abandoned Baby", "Triple/Multi", (b3, b2, b1))
                elif _is_doji(b2):
                    m = _emit("BUY", "M_DOJI_STAR", "Morning Doji Star", "Triple/Multi", (b3, b2, b1))
                else:
                    m = _emit("BUY", "M_STAR", "Morning Star", "Triple/Multi", (b3, b2, b1))
                if m:
                    return m

        if b3["is_bull"] and b3["body"] >= min_body and b1["is_bear"] and b1["body"] >= min_body:
            small_mid = b2["body"] <= b3["body"] * 0.45
            if small_mid and b1["close"] <= b3["mid"] and (not req_trend or trend == "UP"):
                if _is_doji(b2) and b2["low"] > b3["high"] and b2["low"] > b1["high"]:
                    m = _emit("SELL", "AB_BABY", "Bearish Abandoned Baby", "Triple/Multi", (b3, b2, b1))
                elif _is_doji(b2):
                    m = _emit("SELL", "E_DOJI_STAR", "Evening Doji Star", "Triple/Multi", (b3, b2, b1))
                else:
                    m = _emit("SELL", "E_STAR", "Evening Star", "Triple/Multi", (b3, b2, b1))
                if m:
                    return m

        # Three Outside Up / Down (Engulfing confirmed by 3rd candle)
        if (
            b3["is_bear"] and b2["is_bull"] and b1["is_bull"]
            and b2["close"] > b3["open"] and b2["open"] <= b3["close"] + gap_tol
            and b1["close"] > b2["close"]
        ):
            m = _emit("BUY", "3_OUT_UP", "Three Outside Up", "Triple/Multi", (b3, b2, b1))
            if m:
                return m

        if (
            b3["is_bull"] and b2["is_bear"] and b1["is_bear"]
            and b2["close"] < b3["open"] and b2["open"] >= b3["close"] - gap_tol
            and b1["close"] < b2["close"]
        ):
            m = _emit("SELL", "3_OUT_DN", "Three Outside Down", "Triple/Multi", (b3, b2, b1))
            if m:
                return m

        # Three Inside Up / Down (Harami confirmed by 3rd candle)
        if (
            b3["is_bear"] and b3["body"] >= min_body
            and b2["is_bull"] and b2["open"] >= b3["close"] - gap_tol and b2["close"] <= b3["open"] + gap_tol
            and b1["is_bull"] and b1["close"] > b3["open"]
        ):
            m = _emit("BUY", "3_IN_UP", "Three Inside Up", "Triple/Multi", (b3, b2, b1))
            if m:
                return m

        if (
            b3["is_bull"] and b3["body"] >= min_body
            and b2["is_bear"] and b2["open"] <= b3["close"] + gap_tol and b2["close"] >= b3["open"] - gap_tol
            and b1["is_bear"] and b1["close"] < b3["open"]
        ):
            m = _emit("SELL", "3_IN_DN", "Three Inside Down", "Triple/Multi", (b3, b2, b1))
            if m:
                return m

        # Stick Sandwich (Bear - Bull - Bear with matching closes -> Bullish reversal)
        if (
            b3["is_bear"] and b2["is_bull"] and b1["is_bear"]
            and b3["body"] >= min_body and b1["body"] >= min_body
            and b2["close"] > b3["close"]
            and abs(b1["close"] - b3["close"]) <= level_tol
            and (not req_trend or trend == "DOWN")
        ):
            m = _emit("BUY", "SANDWICH", "Stick Sandwich", "Triple/Multi", (b3, b2, b1))
            if m:
                return m

        # Tri-Star Doji
        if _is_doji(b3) and _is_doji(b2) and _is_doji(b1):
            if trend == "DOWN" and b2["low"] <= b3["low"]:
                m = _emit("BUY", "TRISTAR", "Bullish Tri-Star", "Triple/Multi", (b3, b2, b1))
                if m:
                    return m
            if trend == "UP" and b2["high"] >= b3["high"]:
                m = _emit("SELL", "TRISTAR", "Bearish Tri-Star", "Triple/Multi", (b3, b2, b1))
                if m:
                    return m

        # Rising / Falling Three Methods & Mat Hold (5 bars: b5 -> b4,b3,b2 -> b1)
        if (
            b5["is_bull"] and b5["body"] >= min_body
            and b4["is_bear"] and b3["is_bear"] and b2["is_bear"]
            and b1["is_bull"] and b1["close"] > b5["close"]
        ):
            inside = (
                max(b4["high"], b3["high"], b2["high"]) <= b5["high"] + level_tol
                and min(b4["low"], b3["low"], b2["low"]) >= b5["low"] - level_tol
            )
            if inside:
                m = _emit("BUY", "RISING_3", "Rising Three Methods", "Triple/Multi", (b5, b4, b3, b2, b1))
                if m:
                    return m
            elif b4["low"] > b5["low"] and b2["low"] > b5["low"]:
                m = _emit("BUY", "MAT_HOLD", "Bullish Mat Hold", "Triple/Multi", (b5, b4, b3, b2, b1))
                if m:
                    return m

        if (
            b5["is_bear"] and b5["body"] >= min_body
            and b4["is_bull"] and b3["is_bull"] and b2["is_bull"]
            and b1["is_bear"] and b1["close"] < b5["close"]
        ):
            inside = (
                max(b4["high"], b3["high"], b2["high"]) <= b5["high"] + level_tol
                and min(b4["low"], b3["low"], b2["low"]) >= b5["low"] - level_tol
            )
            if inside:
                m = _emit("SELL", "FALLING_3", "Falling Three Methods", "Triple/Multi", (b5, b4, b3, b2, b1))
                if m:
                    return m
            elif b4["high"] < b5["high"] and b2["high"] < b5["high"]:
                m = _emit("SELL", "MAT_HOLD", "Bearish Mat Hold", "Triple/Multi", (b5, b4, b3, b2, b1))
                if m:
                    return m

        # Upside / Downside Tasuki Gap
        if b3["is_bull"] and b2["is_bull"] and b1["is_bear"] and b2["open"] > b3["close"]:
            if b1["open"] > b2["open"] and b3["close"] < b1["close"] < b2["open"]:
                m = _emit("BUY", "TASUKI_UP", "Upside Tasuki Gap", "Triple/Multi", (b3, b2, b1))
                if m:
                    return m
        if b3["is_bear"] and b2["is_bear"] and b1["is_bull"] and b2["open"] < b3["close"]:
            if b1["open"] < b2["open"] and b2["open"] < b1["close"] < b3["close"]:
                m = _emit("SELL", "TASUKI_DN", "Downside Tasuki Gap", "Triple/Multi", (b3, b2, b1))
                if m:
                    return m

    # ---------------- B. DOUBLE CANDLESTICK PATTERNS ----------------
    if enable_double:
        # Bullish / Bearish Kicker
        if b2["is_bear"] and b1["is_bull"] and b1["body"] >= min_body and b1["open"] >= b2["open"] - gap_tol and b1["low"] >= b2["mid"]:
            m = _emit("BUY", "KICKER", "Bullish Kicker", "Double", (b2, b1))
            if m:
                return m
        if b2["is_bull"] and b1["is_bear"] and b1["body"] >= min_body and b1["open"] <= b2["open"] + gap_tol and b1["high"] <= b2["mid"]:
            m = _emit("SELL", "KICKER", "Bearish Kicker", "Double", (b2, b1))
            if m:
                return m

        # Bullish / Bearish Engulfing
        if b2["is_bear"] and b1["is_bull"] and b1["body"] >= min_body and b1["close"] > b2["open"] and b1["open"] <= b2["close"] + gap_tol:
            m = _emit("BUY", "ENGULF", "Bullish Engulfing", "Double", (b2, b1))
            if m:
                return m
        if b2["is_bull"] and b1["is_bear"] and b1["body"] >= min_body and b1["close"] < b2["open"] and b1["open"] >= b2["close"] - gap_tol:
            m = _emit("SELL", "ENGULF", "Bearish Engulfing", "Double", (b2, b1))
            if m:
                return m

        # Harami & Harami Cross + Homing Pigeon
        if (
            b2["is_bear"] and b2["body"] >= min_body * 1.3
            and min(b1["open"], b1["close"]) >= b2["close"] - gap_tol
            and max(b1["open"], b1["close"]) <= b2["open"] + gap_tol
            and b1["body"] <= b2["body"] * 0.55
            and (not req_trend or trend == "DOWN")
        ):
            if _is_doji(b1):
                m = _emit("BUY", "HARAMI_X", "Bullish Harami Cross", "Double", (b2, b1))
            elif b1["is_bull"]:
                m = _emit("BUY", "HARAMI", "Bullish Harami", "Double", (b2, b1))
            else:
                m = _emit("BUY", "HOMING", "Homing Pigeon", "Double", (b2, b1))
            if m:
                return m

        if (
            b2["is_bull"] and b2["body"] >= min_body * 1.3
            and max(b1["open"], b1["close"]) <= b2["close"] + gap_tol
            and min(b1["open"], b1["close"]) >= b2["open"] - gap_tol
            and b1["body"] <= b2["body"] * 0.55
            and (not req_trend or trend == "UP")
        ):
            if _is_doji(b1):
                m = _emit("SELL", "HARAMI_X", "Bearish Harami Cross", "Double", (b2, b1))
                if m:
                    return m
            elif b1["is_bear"]:
                m = _emit("SELL", "HARAMI", "Bearish Harami", "Double", (b2, b1))
                if m:
                    return m

        # Piercing Line & Dark Cloud Cover (adapted with gap_tol for spot XAUUSD)
        if (
            b2["is_bear"] and b2["body"] >= min_body
            and b1["is_bull"] and b1["open"] <= b2["low"] + gap_tol
            and b2["mid"] <= b1["close"] < b2["open"]
            and (not req_trend or trend == "DOWN")
        ):
            m = _emit("BUY", "PIERCING", "Piercing Line", "Double", (b2, b1))
            if m:
                return m
        if (
            b2["is_bull"] and b2["body"] >= min_body
            and b1["is_bear"] and b1["open"] >= b2["high"] - gap_tol
            and b2["open"] < b1["close"] <= b2["mid"]
            and (not req_trend or trend == "UP")
        ):
            m = _emit("SELL", "DARK_CLOUD", "Dark Cloud Cover", "Double", (b2, b1))
            if m:
                return m

        # Tweezer Bottom / Top
        if (
            b2["is_bear"] and b1["is_bull"]
            and abs(b1["low"] - b2["low"]) <= level_tol
            and (not req_trend or trend == "DOWN")
        ):
            m = _emit("BUY", "TWEEZER_B", "Tweezer Bottom", "Double", (b2, b1))
            if m:
                return m
        if (
            b2["is_bull"] and b1["is_bear"]
            and abs(b1["high"] - b2["high"]) <= level_tol
            and (not req_trend or trend == "UP")
        ):
            m = _emit("SELL", "TWEEZER_T", "Tweezer Top", "Double", (b2, b1))
            if m:
                return m

        # Counterattack Lines & Matching Low/High
        if (
            b2["is_bear"] and b1["is_bull"] and b2["body"] >= min_body and b1["body"] >= min_body
            and abs(b1["close"] - b2["close"]) <= level_tol
            and b1["open"] < b2["close"] - gap_tol
        ):
            m = _emit("BUY", "COUNTER", "Bullish Counterattack Line", "Double", (b2, b1))
            if m:
                return m
        if (
            b2["is_bull"] and b1["is_bear"] and b2["body"] >= min_body and b1["body"] >= min_body
            and abs(b1["close"] - b2["close"]) <= level_tol
            and b1["open"] > b2["close"] + gap_tol
        ):
            m = _emit("SELL", "COUNTER", "Bearish Counterattack Line", "Double", (b2, b1))
            if m:
                return m
        if (
            b2["is_bear"] and b1["is_bear"] and b2["body"] >= min_body
            and abs(b1["close"] - b2["close"]) <= level_tol
            and (not req_trend or trend == "DOWN")
        ):
            m = _emit("BUY", "MATCH_LOW", "Matching Low", "Double", (b2, b1))
            if m:
                return m
        if (
            b2["is_bull"] and b1["is_bull"] and b2["body"] >= min_body
            and abs(b1["close"] - b2["close"]) <= level_tol
            and (not req_trend or trend == "UP")
        ):
            m = _emit("SELL", "MATCH_HIGH", "Matching High", "Double", (b2, b1))
            if m:
                return m

    # ---------------- A. SINGLE CANDLESTICK PATTERNS ----------------
    if enable_single:
        # Dragonfly Doji / Gravestone Doji
        if _is_doji(b1):
            if b1["lower"] >= b1["range"] * 0.65 and b1["upper"] <= b1["range"] * 0.15:
                if not req_trend or trend == "DOWN":
                    m = _emit("BUY", "DRAGONFLY", "Dragonfly Doji", "Single", (b1,))
                    if m:
                        return m
            if b1["upper"] >= b1["range"] * 0.65 and b1["lower"] <= b1["range"] * 0.15:
                if not req_trend or trend == "UP":
                    m = _emit("SELL", "GRAVESTONE", "Gravestone Doji", "Single", (b1,))
                    if m:
                        return m

        # Hammer / Hanging Man (lower shadow >= min_wick_ratio * body, small upper shadow)
        body_eff = max(b1["body"], min_body * 0.6)
        if b1["lower"] >= body_eff * min_wick_ratio and b1["upper"] <= body_eff * 0.45:
            if not req_trend or trend == "DOWN":
                m = _emit("BUY", "HAMMER", "Hammer", "Single", (b1,))
                if m:
                    return m
            elif trend == "UP":
                m = _emit("SELL", "HANGING_MAN", "Hanging Man", "Single", (b1,))
                if m:
                    return m

        # Inverted Hammer / Shooting Star (upper shadow >= min_wick_ratio * body, small lower shadow)
        if b1["upper"] >= body_eff * min_wick_ratio and b1["lower"] <= body_eff * 0.45:
            if not req_trend or trend == "UP":
                m = _emit("SELL", "SHOOTING_STAR", "Shooting Star", "Single", (b1,))
                if m:
                    return m
            elif trend == "DOWN":
                m = _emit("BUY", "INV_HAMMER", "Inverted Hammer", "Single", (b1,))
                if m:
                    return m

        # Marubozu & Belt Hold
        if b1["body"] >= max(min_body * 1.5, b1["range"] * 0.85):
            if b1["is_bull"]:
                m = _emit("BUY", "MARUBOZU", "Bullish Marubozu", "Single", (b1,))
                if m:
                    return m
            if b1["is_bear"]:
                m = _emit("SELL", "MARUBOZU", "Bearish Marubozu", "Single", (b1,))
                if m:
                    return m

        if b1["is_bull"] and b1["body"] >= b1["range"] * 0.65 and b1["lower"] <= b1["range"] * 0.08:
            if not req_trend or trend == "DOWN":
                m = _emit("BUY", "BELT_HOLD", "Bullish Belt Hold", "Single", (b1,))
                if m:
                    return m
        if b1["is_bear"] and b1["body"] >= b1["range"] * 0.65 and b1["upper"] <= b1["range"] * 0.08:
            if not req_trend or trend == "UP":
                m = _emit("SELL", "BELT_HOLD", "Bearish Belt Hold", "Single", (b1,))
                if m:
                    return m

    return None


def _linreg_slope(vals: Sequence[float]) -> float:
    n = len(vals)
    if n < 2:
        return 0.0
    mx = (n - 1) * 0.5
    my = sum(vals) / n
    num = sum((i - mx) * (v - my) for i, v in enumerate(vals))
    den = sum((i - mx) ** 2 for i in range(n))
    return (num / den) if den > 1e-12 else 0.0


def detect_chart_pattern_signal(
    *,
    rates: Sequence[dict[str, Any]],
    tf_label: str,
    bid: float,
    ask: float,
    point: float,
    used_zone_ids: set[str],
    params: dict[str, Any],
) -> Optional[PatternMatch]:
    """Detect Reversal, Continuation & Bilateral chart patterns + neckline/trendline breakouts."""
    lookback = max(25, min(140, int(params.get("lookback_bars", 60))))
    if len(rates) < 26:
        return None

    enable_rev = bool(params.get("enable_reversal", True))
    enable_cont = bool(params.get("enable_continuation", True))
    enable_bil = bool(params.get("enable_bilateral", True))
    tol = float(params.get("level_tolerance_points", 30)) * point
    min_brk = float(params.get("min_breakout_points", 8)) * point

    window = list(rates[-lookback:])
    closed = window[:-1]  # exclude live forming bar for geometric anchors
    last_closed = closed[-1]
    t_last = int(last_closed["time"])
    lc_close = float(last_closed["close"])
    swings = detect_swings(closed, left=2, right=2)
    highs = [s for s in swings if s.kind == "HIGH"]
    lows = [s for s in swings if s.kind == "LOW"]

    def _emit(
        side: Literal["BUY", "SELL"],
        code: str,
        name: str,
        family: str,
        anchor_low: float,
        anchor_high: float,
        detail: str,
    ) -> Optional[PatternMatch]:
        # Anchor zone_id per pattern signature timestamp so the same structure is traded once
        zid = f"CP_{tf_label}_{code}_{side}_{t_last}"
        if zid in used_zone_ids:
            return None
        # Also prevent immediate re-entry on recent bar breakouts of identical code+anchor
        anchor_key = f"CP_{tf_label}_{code}_{side}_{round(anchor_low + anchor_high, 1)}"
        if anchor_key in used_zone_ids:
            return None
        return PatternMatch(
            side=side,
            pattern_name=name,
            family=family,
            zone_id=anchor_key,
            sl_anchor_low=anchor_low,
            sl_anchor_high=anchor_high,
            reason=f"{tf_label} {name} ({family}): {detail}",
        )

    # ---------------- A. REVERSAL PATTERNS ----------------
    if enable_rev:
        # 1. Head & Shoulders (3 peaks: middle highest) -> neckline breakdown
        if len(highs) >= 3 and len(lows) >= 2:
            s1, hd, s2 = highs[-3], highs[-2], highs[-1]
            v_between = [l for l in lows if s1.index < l.index < s2.index]
            if (
                len(v_between) >= 2
                and hd.price > s1.price + tol * 0.5
                and hd.price > s2.price + tol * 0.5
                and abs(s1.price - s2.price) <= tol * 2.5
            ):
                neckline = min(v.price for v in v_between)
                if bid <= neckline - min_brk and lc_close <= neckline + tol * 0.4:
                    m = _emit(
                        "SELL", "HNS", "Head and Shoulders", "Reversal",
                        neckline, max(s2.price, hd.price), f"jebol neckline {neckline:.2f}",
                    )
                    if m:
                        return m

        # 2. Inverse Head & Shoulders (3 troughs: middle lowest) -> neckline breakout
        if len(lows) >= 3 and len(highs) >= 2:
            s1, hd, s2 = lows[-3], lows[-2], lows[-1]
            p_between = [h for h in highs if s1.index < h.index < s2.index]
            if (
                len(p_between) >= 2
                and hd.price < s1.price - tol * 0.5
                and hd.price < s2.price - tol * 0.5
                and abs(s1.price - s2.price) <= tol * 2.5
            ):
                neckline = max(p.price for p in p_between)
                if ask >= neckline + min_brk and lc_close >= neckline - tol * 0.4:
                    m = _emit(
                        "BUY", "IHNS", "Inverse Head and Shoulders", "Reversal",
                        min(s2.price, hd.price), neckline, f"tembus neckline {neckline:.2f}",
                    )
                    if m:
                        return m

        # 3. Triple Top / Double Top (M Pattern)
        if len(highs) >= 3:
            p1, p2, p3 = highs[-3], highs[-2], highs[-1]
            if (
                max(p1.price, p2.price, p3.price) - min(p1.price, p2.price, p3.price) <= tol
                and p3.index - p1.index >= 6
            ):
                mids = [l.price for l in lows if p1.index < l.index < p3.index]
                if mids:
                    support = min(mids)
                    if bid <= support - min_brk and lc_close <= support + tol * 0.3:
                        m = _emit(
                            "SELL", "TRIPLE_TOP", "Triple Top", "Reversal",
                            support, max(p1.price, p2.price, p3.price), f"support {support:.2f} jebol",
                        )
                        if m:
                            return m

        if len(highs) >= 2 and len(lows) >= 1:
            p1, p2 = highs[-2], highs[-1]
            mids = [l.price for l in lows if p1.index < l.index < p2.index]
            if mids and abs(p1.price - p2.price) <= tol and p2.index - p1.index >= 4:
                neckline = min(mids)
                if bid <= neckline - min_brk and lc_close <= neckline + tol * 0.3:
                    m = _emit(
                        "SELL", "DBL_TOP", "Double Top (M)", "Reversal",
                        neckline, max(p1.price, p2.price), f"neckline {neckline:.2f} jebol",
                    )
                    if m:
                        return m

        # 4. Triple Bottom / Double Bottom (W Pattern)
        if len(lows) >= 3:
            l1, l2, l3 = lows[-3], lows[-2], lows[-1]
            if (
                max(l1.price, l2.price, l3.price) - min(l1.price, l2.price, l3.price) <= tol
                and l3.index - l1.index >= 6
            ):
                mids = [h.price for h in highs if l1.index < h.index < l3.index]
                if mids:
                    res = max(mids)
                    if ask >= res + min_brk and lc_close >= res - tol * 0.3:
                        m = _emit(
                            "BUY", "TRIPLE_BOT", "Triple Bottom", "Reversal",
                            min(l1.price, l2.price, l3.price), res, f"resistance {res:.2f} tembus",
                        )
                        if m:
                            return m

        if len(lows) >= 2 and len(highs) >= 1:
            l1, l2 = lows[-2], lows[-1]
            mids = [h.price for h in highs if l1.index < h.index < l2.index]
            if mids and abs(l1.price - l2.price) <= tol and l2.index - l1.index >= 4:
                neckline = max(mids)
                if ask >= neckline + min_brk and lc_close >= neckline - tol * 0.3:
                    m = _emit(
                        "BUY", "DBL_BOT", "Double Bottom (W)", "Reversal",
                        min(l1.price, l2.price), neckline, f"neckline {neckline:.2f} tembus",
                    )
                    if m:
                        return m

        # 5. Rising Wedge (both lines rising & converging, break down) / Falling Wedge (both falling & converging, break up)
        if len(highs) >= 2 and len(lows) >= 2:
            h1, h2 = highs[-2], highs[-1]
            l1, l2 = lows[-2], lows[-1]
            span_start = min(h1.index, l1.index)
            if max(h2.index, l2.index) - span_start >= 6:
                up_slope = (h2.price - h1.price) / max(1, h2.index - h1.index)
                lo_slope = (l2.price - l1.price) / max(1, l2.index - l1.index)
                # Rising Wedge: both rising, lower line steeper (narrowing) -> breakdown
                if up_slope > 0 and lo_slope > up_slope * 1.15 and bid <= l2.price - min_brk:
                    m = _emit(
                        "SELL", "RISE_WEDGE", "Rising Wedge", "Reversal",
                        l2.price, h2.price, f"break bawah wedge {l2.price:.2f}",
                    )
                    if m:
                        return m
                # Falling Wedge: both falling, upper line steeper downward (narrowing) -> breakout up
                if up_slope < 0 and lo_slope < 0 and abs(up_slope) > abs(lo_slope) * 1.15 and ask >= h2.price + min_brk:
                    m = _emit(
                        "BUY", "FALL_WEDGE", "Falling Wedge", "Reversal",
                        l2.price, h2.price, f"break atas wedge {h2.price:.2f}",
                    )
                    if m:
                        return m

        # 6. Diamond Top / Bottom (broadening followed by contraction)
        if len(highs) >= 3 and len(lows) >= 3:
            w_first = highs[-3].price - lows[-3].price
            w_mid = highs[-2].price - lows[-2].price
            w_last = highs[-1].price - lows[-1].price
            if w_mid > w_first * 1.15 and w_last < w_mid * 0.8:
                if ask >= highs[-1].price + min_brk:
                    m = _emit("BUY", "DIAMOND_B", "Diamond Bottom", "Reversal", lows[-2].price, highs[-1].price, "breakout berlian naik")
                    if m:
                        return m
                if bid <= lows[-1].price - min_brk:
                    m = _emit("SELL", "DIAMOND_T", "Diamond Top", "Reversal", lows[-1].price, highs[-2].price, "breakdown berlian turun")
                    if m:
                        return m

        # 7. Rounding Bottom (Saucer) / Rounding Top
        if len(closed) >= 24:
            seg = closed[-24:]
            seg_c = [float(x["close"]) for x in seg]
            left_avg = sum(seg_c[:6]) / 6.0
            mid_avg = sum(seg_c[9:15]) / 6.0
            right_avg = sum(seg_c[-6:]) / 6.0
            rim_high = max(float(x["high"]) for x in seg[:-1])
            rim_low = min(float(x["low"]) for x in seg[:-1])
            if left_avg - mid_avg >= tol and right_avg - mid_avg >= tol and ask >= rim_high - tol * 0.1 and lc_close > right_avg:
                m = _emit("BUY", "SAUCER", "Rounding Bottom (Saucer)", "Reversal", min(seg_c), rim_high, "kurva U breakout")
                if m:
                    return m
            if mid_avg - left_avg >= tol and mid_avg - right_avg >= tol and bid <= rim_low + tol * 0.1 and lc_close < right_avg:
                m = _emit("SELL", "RND_TOP", "Rounding Top", "Reversal", rim_low, max(seg_c), "kubah breakdown")
                if m:
                    return m

    # ---------------- B. CONTINUATION PATTERNS ----------------
    if enable_cont and len(closed) >= 20:
        # 1. Bullish / Bearish Flag & Pennant (sharp impulse pole followed by tight counter-consolidation + break)
        pole = closed[-18:-7]
        cons = closed[-7:]
        pole_move = float(pole[-1]["close"]) - float(pole[0]["open"])
        pole_atr = compute_atr(
            [float(x["high"]) for x in closed[-20:]],
            [float(x["low"]) for x in closed[-20:]],
            [float(x["close"]) for x in closed[-20:]],
            10,
        )
        cons_high = max(float(x["high"]) for x in cons)
        cons_low = min(float(x["low"]) for x in cons)
        cons_slope = _linreg_slope([float(x["close"]) for x in cons])
        cons_range = cons_high - cons_low

        if pole_atr > 0 and cons_range > 0:
            if pole_move >= pole_atr * 2.5 and cons_range <= abs(pole_move) * 0.65 and ask >= cons_high + min_brk:
                name = "Bullish Flag" if cons_slope <= 0 else "Bullish Pennant"
                m = _emit(
                    "BUY", "FLAG_UP", name, "Continuation",
                    cons_low, cons_high, f"flagpole +{pole_move:.2f}, break {cons_high:.2f}",
                )
                if m:
                    return m
            if pole_move <= -pole_atr * 2.5 and cons_range <= abs(pole_move) * 0.65 and bid <= cons_low - min_brk:
                name = "Bearish Flag" if cons_slope >= 0 else "Bearish Pennant"
                m = _emit(
                    "SELL", "FLAG_DN", name, "Continuation",
                    cons_low, cons_high, f"flagpole {pole_move:.2f}, break {cons_low:.2f}",
                )
                if m:
                    return m

        # 2. Cup and Handle / Inverse Cup and Handle
        if len(closed) >= 28:
            cup = closed[-28:-6]
            handle = closed[-6:]
            c_closes = [float(x["close"]) for x in cup]
            rim_l, cup_min, rim_r = c_closes[0], min(c_closes[6:-6]), c_closes[-1]
            cup_max = max(float(x["high"]) for x in cup)
            h_low = min(float(x["low"]) for x in handle)
            cup_depth = cup_max - cup_min
            if (
                cup_depth >= tol * 2.0
                and abs(rim_l - rim_r) <= tol * 1.5
                and rim_l > cup_min + tol
                and h_low > cup_min + cup_depth * 0.45
                and ask >= cup_max + min_brk
            ):
                m = _emit("BUY", "CUP_H", "Cup and Handle", "Continuation", h_low, cup_max, f"break bibir cangkir {cup_max:.2f}")
                if m:
                    return m

            cup_peak = max(c_closes[6:-6])
            cup_low_rim = min(float(x["low"]) for x in cup)
            inv_depth = cup_peak - cup_low_rim
            h_high = max(float(x["high"]) for x in handle)
            if (
                inv_depth >= tol * 2.0
                and abs(rim_l - rim_r) <= tol * 1.5
                and rim_l < cup_peak - tol
                and h_high < cup_peak - inv_depth * 0.45
                and bid <= cup_low_rim - min_brk
            ):
                m = _emit("SELL", "ICUP_H", "Inverse Cup and Handle", "Continuation", cup_low_rim, h_high, f"jebol dasar {cup_low_rim:.2f}")
                if m:
                    return m

        # 3. Bullish / Bearish Rectangle (sideways box inside prevailing trend)
        if len(highs) >= 2 and len(lows) >= 2:
            if abs(highs[-1].price - highs[-2].price) <= tol and abs(lows[-1].price - lows[-2].price) <= tol:
                box_hi = max(highs[-1].price, highs[-2].price)
                box_lo = min(lows[-1].price, lows[-2].price)
                prior = _prior_trend_direction(closed, max(4, min(highs[-2].index, lows[-2].index)))
                if ask >= box_hi + min_brk and prior == "UP":
                    m = _emit("BUY", "RECT_UP", "Bullish Rectangle", "Continuation", box_lo, box_hi, f"break box {box_hi:.2f}")
                    if m:
                        return m
                if bid <= box_lo - min_brk and prior == "DOWN":
                    m = _emit("SELL", "RECT_DN", "Bearish Rectangle", "Continuation", box_lo, box_hi, f"jebol box {box_lo:.2f}")
                    if m:
                        return m

    # ---------------- C. BILATERAL PATTERNS ----------------
    if enable_bil and len(highs) >= 2 and len(lows) >= 2:
        h1, h2 = highs[-2], highs[-1]
        l1, l2 = lows[-2], lows[-1]
        if max(h2.index, l2.index) - min(h1.index, l1.index) >= 6:
            flat_hi = abs(h2.price - h1.price) <= tol * 0.65
            flat_lo = abs(l2.price - l1.price) <= tol * 0.65
            falling_hi = h2.price < h1.price - tol * 0.4
            rising_lo = l2.price > l1.price + tol * 0.4
            rising_hi = h2.price > h1.price + tol * 0.4
            falling_lo = l2.price < l1.price - tol * 0.4

            # Ascending Triangle (flat top, rising lows)
            if flat_hi and rising_lo:
                res = max(h1.price, h2.price)
                if ask >= res + min_brk:
                    m = _emit("BUY", "ASC_TRI", "Ascending Triangle", "Bilateral", l2.price, res, f"break resistance datar {res:.2f}")
                    if m:
                        return m
                if bid <= l2.price - min_brk:
                    m = _emit("SELL", "ASC_TRI", "Ascending Triangle Breakdown", "Bilateral", l2.price, res, f"gagal naik, jebol HL {l2.price:.2f}")
                    if m:
                        return m

            # Descending Triangle (lower highs, flat bottom)
            if falling_hi and flat_lo:
                sup = min(l1.price, l2.price)
                if bid <= sup - min_brk:
                    m = _emit("SELL", "DESC_TRI", "Descending Triangle", "Bilateral", sup, h2.price, f"jebol support datar {sup:.2f}")
                    if m:
                        return m
                if ask >= h2.price + min_brk:
                    m = _emit("BUY", "DESC_TRI", "Descending Triangle Breakout", "Bilateral", sup, h2.price, f"break atas LH {h2.price:.2f}")
                    if m:
                        return m

            # Symmetrical Triangle (lower highs + higher lows converging)
            if falling_hi and rising_lo:
                if ask >= h2.price + min_brk:
                    m = _emit("BUY", "SYM_TRI", "Symmetrical Triangle", "Bilateral", l2.price, h2.price, f"breakout atas apex {h2.price:.2f}")
                    if m:
                        return m
                if bid <= l2.price - min_brk:
                    m = _emit("SELL", "SYM_TRI", "Symmetrical Triangle", "Bilateral", l2.price, h2.price, f"breakdown bawah apex {l2.price:.2f}")
                    if m:
                        return m

            # Broadening Formation (Megaphone: higher highs + lower lows)
            if rising_hi and falling_lo:
                if ask >= h2.price + min_brk:
                    m = _emit("BUY", "MEGAPHONE", "Broadening Formation (Megaphone)", "Bilateral", l2.price, h2.price, "breakout corong atas")
                    if m:
                        return m
                if bid <= l2.price - min_brk:
                    m = _emit("SELL", "MEGAPHONE", "Broadening Formation (Megaphone)", "Bilateral", l2.price, h2.price, "breakdown corong bawah")
                    if m:
                        return m

    return None


def detect_rbr_dbd_signal(
    *,
    rates: Sequence[dict[str, Any]],
    tf_label: str,
    trading_mode: str,
    bid: float,
    ask: float,
    prev_bid: Optional[float],
    prev_ask: Optional[float],
    point: float,
    used_zone_ids: set[str],
    params: dict[str, Any],
) -> Optional[PatternMatch]:
    """Detect fast Rally-Base-Rally (RBR -> BUY) and Drop-Base-Drop (DBD -> SELL) structures.

    Tuned per trading mode:
    - AGGRESSIVE: enters on immediate leg-out breakout OR quick shallow retest of the Base zone.
    - CONSERVATIVE: requires higher impulse ratio and a clean pullback retest into the Base zone.
    """
    if len(rates) < 18 or point <= 0.0:
        return None

    is_agg = str(trading_mode).upper() == "AGGRESSIVE"
    prefix = "agg_" if is_agg else "cons_"

    impulse_mult = float(params.get(f"{prefix}min_impulse_atr_mult", 1.3 if is_agg else 1.8))
    base_max_atr = float(params.get("base_max_atr_mult", 0.95))
    max_base_bars = max(1, min(5, int(params.get("max_base_bars", 3))))
    allow_breakout = bool(params.get(f"{prefix}allow_momentum_breakout", is_agg))
    require_retest = bool(params.get(f"{prefix}require_retest", not is_agg))
    zone_tol = float(params.get("zone_tolerance_points", 18)) * point
    lookback = max(16, min(60, int(params.get("lookback_bars", 32))))

    closed = list(rates[-lookback:-1])
    if len(closed) < 12:
        return None

    atr = compute_atr(
        [float(b["high"]) for b in closed],
        [float(b["low"]) for b in closed],
        [float(b["close"]) for b in closed],
        min(10, len(closed) - 1),
    )
    if atr <= 0.0:
        return None

    min_impulse_px = atr * impulse_mult
    max_base_rng = atr * base_max_atr

    # Scan newest completed RBR / DBD structures first
    for leg_out_idx in range(len(closed) - 1, max_base_bars + 2, -1):
        out_s = _stats(closed[leg_out_idx])
        out_move = out_s["close"] - out_s["open"]
        if abs(out_move) < min_impulse_px or out_s["body"] < out_s["range"] * 0.50:
            continue

        side: Literal["BUY", "SELL"] = "BUY" if out_move > 0 else "SELL"

        for base_len in range(1, max_base_bars + 1):
            base_start = leg_out_idx - base_len
            leg_in_idx = base_start - 1
            if leg_in_idx < 0:
                continue

            in_s = _stats(closed[leg_in_idx])
            in_move = in_s["close"] - in_s["open"]
            # Leg-In must share the same fast impulse direction
            if side == "BUY" and in_move < min_impulse_px * 0.85:
                continue
            if side == "SELL" and -in_move < min_impulse_px * 0.85:
                continue

            base_bars = [_stats(closed[k]) for k in range(base_start, leg_out_idx)]
            base_low = min(b["low"] for b in base_bars)
            base_high = max(b["high"] for b in base_bars)
            if (base_high - base_low) > max_base_rng:
                continue
            # Ensure base bodies stayed relatively compact compared to leg-out
            if max(b["body"] for b in base_bars) > out_s["body"] * 0.70:
                continue

            # Leg-Out must decisively clear the Base boundary
            if side == "BUY" and out_s["close"] <= base_high:
                continue
            if side == "SELL" and out_s["close"] >= base_low:
                continue

            base_t = int(base_bars[0]["time"])
            zid = f"{'RBR' if side == 'BUY' else 'DBD'}_{tf_label}_{base_t}"
            if zid in used_zone_ids:
                continue

            # 1. Immediate momentum breakout right after Leg-Out closes
            is_fresh_breakout = leg_out_idx >= len(closed) - 2
            if allow_breakout and not require_retest and is_fresh_breakout:
                if side == "BUY" and ask >= base_high and (prev_ask is None or ask >= prev_ask):
                    return PatternMatch(
                        side="BUY",
                        pattern_name="Rally-Base-Rally (Breakout)",
                        family="Fast Momentum",
                        zone_id=zid,
                        sl_anchor_low=base_low,
                        sl_anchor_high=base_high,
                        reason=f"{tf_label} RBR Breakout (base {base_low:.2f}-{base_high:.2f}, legOut +{out_move:.2f})",
                    )
                if side == "SELL" and bid <= base_low and (prev_bid is None or bid <= prev_bid):
                    return PatternMatch(
                        side="SELL",
                        pattern_name="Drop-Base-Drop (Breakout)",
                        family="Fast Momentum",
                        zone_id=zid,
                        sl_anchor_low=base_low,
                        sl_anchor_high=base_high,
                        reason=f"{tf_label} DBD Breakout (base {base_low:.2f}-{base_high:.2f}, legOut {out_move:.2f})",
                    )

            # 2. Fresh Base Zone Retest (worked for both Agg fallback & strict Conservative)
            # Check zone has not already been deeply invalidated after leg-out
            subsequent = closed[leg_out_idx + 1 :]
            invalidated = any(
                (float(b["close"]) < base_low - zone_tol)
                if side == "BUY"
                else (float(b["close"]) > base_high + zone_tol)
                for b in subsequent
            )
            if invalidated:
                continue

            ref = ask if side == "BUY" else bid
            if (base_low - zone_tol) <= ref <= (base_high + zone_tol):
                if side == "BUY" and (prev_ask is None or ask >= prev_ask):
                    return PatternMatch(
                        side="BUY",
                        pattern_name="Rally-Base-Rally (Retest)",
                        family="Fast Momentum",
                        zone_id=zid,
                        sl_anchor_low=base_low,
                        sl_anchor_high=base_high,
                        reason=f"{tf_label} RBR Base Retest [{base_low:.2f}-{base_high:.2f}]",
                    )
                if side == "SELL" and (prev_bid is None or bid <= prev_bid):
                    return PatternMatch(
                        side="SELL",
                        pattern_name="Drop-Base-Drop (Retest)",
                        family="Fast Momentum",
                        zone_id=zid,
                        sl_anchor_low=base_low,
                        sl_anchor_high=base_high,
                        reason=f"{tf_label} DBD Base Retest [{base_low:.2f}-{base_high:.2f}]",
                    )

    return None


def collect_chart_overlays(
    *,
    raw_rates: Sequence[dict[str, Any]],
    visible_bars: Sequence[dict[str, Any]],
    timeframe: str,
    bid: float,
    ask: float,
    point: float,
    digits: int,
) -> dict[str, Any]:
    """Collect visual overlay annotations for Candlestick, Chart Pattern, and RBR/DBD skills."""
    if len(raw_rates) < 12 or not visible_bars:
        return {"candlestick_patterns": [], "chart_patterns": [], "rbr_dbd_zones": []}

    vis_start = int(visible_bars[0]["time"])
    vis_end = int(visible_bars[-1]["time"])
    vis_by_time = {int(b["time"]): b for b in visible_bars}
    total_len = len(raw_rates)
    start_offset = max(10, total_len - len(visible_bars))

    # 1. Candlestick patterns across visible bars
    cs_out: list[dict[str, Any]] = []
    seen_cs: set[tuple[int, str]] = set()
    cs_params = {
        "enable_single": True,
        "enable_double": True,
        "enable_triple_multi": True,
        "require_trend_context": True,
    }
    for end_i in range(start_offset, total_len + 1):
        sub = raw_rates[:end_i]
        closed_bar = sub[-2]
        bt = int(closed_bar["time"])
        if bt < vis_start:
            continue
        m = detect_candlestick_pattern_signal(
            rates=sub,
            tf_label=timeframe,
            bid=float(closed_bar["close"]),
            ask=float(closed_bar["close"]),
            prev_bid=None,
            prev_ask=None,
            point=point,
            used_zone_ids=set(),
            params=cs_params,
        )
        if m is not None and (bt, m.pattern_name) not in seen_cs:
            seen_cs.add((bt, m.pattern_name))
            cs_out.append(
                {
                    "time": bt,
                    "side": m.side,
                    "name": m.pattern_name,
                    "family": m.family,
                    "low": round(m.sl_anchor_low, digits),
                    "high": round(m.sl_anchor_high, digits),
                }
            )

    # 2. Chart patterns across trailing windows in visible range
    cp_out: list[dict[str, Any]] = []
    seen_cp: set[str] = set()
    cp_params = {
        "lookback_bars": 60,
        "enable_reversal": True,
        "enable_continuation": True,
        "enable_bilateral": True,
        "level_tolerance_points": 35,
        "min_breakout_points": 8,
    }
    cp_step = max(1, (total_len - max(27, start_offset)) // 18) if total_len > 27 else 1
    win_indices = list(range(max(27, start_offset), total_len + 1, cp_step))
    if win_indices and win_indices[-1] != total_len:
        win_indices.append(total_len)
    for end_i in win_indices:
        sub = raw_rates[:end_i]
        closed_bar = sub[-2]
        bt = int(closed_bar["time"])
        is_live = end_i == total_len
        m = detect_chart_pattern_signal(
            rates=sub,
            tf_label=timeframe,
            bid=bid if is_live else float(closed_bar["close"]),
            ask=ask if is_live else float(closed_bar["close"]),
            point=point,
            used_zone_ids=set(),
            params=cp_params,
        )
        if m is not None and m.zone_id not in seen_cp and bt >= vis_start:
            seen_cp.add(m.zone_id)
            cp_out.append(
                {
                    "time": bt,
                    "side": m.side,
                    "name": m.pattern_name,
                    "family": m.family,
                    "low": round(m.sl_anchor_low, digits),
                    "high": round(m.sl_anchor_high, digits),
                    "reason": m.reason,
                }
            )

    # 3. Fresh RBR / DBD Supply-Demand Base Zones
    rbr_out: list[dict[str, Any]] = []
    closed = list(raw_rates[-min(70, total_len):-1])
    if len(closed) >= 12 and point > 0:
        atr = compute_atr(
            [float(b["high"]) for b in closed],
            [float(b["low"]) for b in closed],
            [float(b["close"]) for b in closed],
            min(10, len(closed) - 1),
        )
        if atr > 0:
            min_imp = atr * 1.25
            max_base = atr * 0.95
            seen_rbr: set[int] = set()
            for leg_out_idx in range(len(closed) - 1, 3, -1):
                out_s = _stats(closed[leg_out_idx])
                out_move = out_s["close"] - out_s["open"]
                if abs(out_move) < min_imp or out_s["body"] < out_s["range"] * 0.50:
                    continue
                side: Literal["BUY", "SELL"] = "BUY" if out_move > 0 else "SELL"
                for base_len in range(1, 4):
                    base_start = leg_out_idx - base_len
                    leg_in_idx = base_start - 1
                    if leg_in_idx < 0:
                        continue
                    in_s = _stats(closed[leg_in_idx])
                    in_move = in_s["close"] - in_s["open"]
                    if (side == "BUY" and in_move < min_imp * 0.85) or (side == "SELL" and -in_move < min_imp * 0.85):
                        continue
                    base_bars = [_stats(closed[k]) for k in range(base_start, leg_out_idx)]
                    b_low = min(b["low"] for b in base_bars)
                    b_high = max(b["high"] for b in base_bars)
                    if (b_high - b_low) > max_base or max(b["body"] for b in base_bars) > out_s["body"] * 0.70:
                        continue
                    if (side == "BUY" and out_s["close"] <= b_high) or (side == "SELL" and out_s["close"] >= b_low):
                        continue
                    base_t = int(base_bars[0]["time"])
                    if base_t in seen_rbr or base_t < vis_start or base_t not in vis_by_time:
                        continue
                    subsequent = closed[leg_out_idx + 1 :]
                    invalidated = any(
                        (float(b["close"]) < b_low - 18 * point) if side == "BUY" else (float(b["close"]) > b_high + 18 * point)
                        for b in subsequent
                    )
                    if invalidated:
                        continue
                    seen_rbr.add(base_t)
                    rbr_out.append(
                        {
                            "kind": "RBR" if side == "BUY" else "DBD",
                            "side": side,
                            "time": base_t,
                            "end_time": vis_end,
                            "low": round(b_low, digits),
                            "high": round(b_high, digits),
                        }
                    )
                    break

    return {
        "candlestick_patterns": cs_out[-16:],
        "chart_patterns": cp_out[-6:],
        "rbr_dbd_zones": list(reversed(rbr_out[:6])),
    }
