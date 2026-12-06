"""Deterministic technical indicators for XAUUSD H1, M5, and M1 candles."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal, Sequence
import numpy as np

from models import CandleSummary


def compute_ema_series(values: Sequence[float], period: int) -> list[float]:
    """Compute full Exponential Moving Average series matching values length."""
    arr = [float(v) for v in values]
    if not arr:
        return []
    alpha = 2.0 / (period + 1.0)
    series: list[float] = []
    ema = arr[0]
    for idx, price in enumerate(arr):
        if idx < period:
            ema = sum(arr[: idx + 1]) / (idx + 1)
        else:
            ema = alpha * price + (1.0 - alpha) * ema
        series.append(round(ema, 4))
    return series


def compute_ema(values: Sequence[float], period: int) -> float:
    """Compute the latest Exponential Moving Average value."""
    series = compute_ema_series(values, period)
    return float(series[-1]) if series else 0.0


def compute_rsi(closes: Sequence[float], period: int = 14) -> float:
    """Compute Wilder's RSI(14)."""
    arr = np.asarray(closes, dtype=float)
    if len(arr) <= period:
        return 50.0

    deltas = np.diff(arr)
    gains = np.where(deltas > 0, deltas, 0.0)
    losses = np.where(deltas < 0, -deltas, 0.0)

    avg_gain = float(np.mean(gains[:period]))
    avg_loss = float(np.mean(losses[:period]))

    for i in range(period, len(deltas)):
        avg_gain = (avg_gain * (period - 1) + float(gains[i])) / period
        avg_loss = (avg_loss * (period - 1) + float(losses[i])) / period

    if avg_loss == 0.0:
        return 100.0 if avg_gain > 0 else 50.0
    rs = avg_gain / avg_loss
    return float(100.0 - (100.0 / (1.0 + rs)))


def compute_atr(
    highs: Sequence[float],
    lows: Sequence[float],
    closes: Sequence[float],
    period: int = 14,
) -> float:
    """Compute Average True Range using Wilder smoothing."""
    h = np.asarray(highs, dtype=float)
    l = np.asarray(lows, dtype=float)
    c = np.asarray(closes, dtype=float)
    if len(c) < 2:
        return float(h[-1] - l[-1]) if len(h) else 0.0

    prev_c = c[:-1]
    tr = np.maximum(
        h[1:] - l[1:],
        np.maximum(np.abs(h[1:] - prev_c), np.abs(l[1:] - prev_c)),
    )
    if len(tr) < period:
        return float(np.mean(tr))

    atr = float(np.mean(tr[:period]))
    for val in tr[period:]:
        atr = (atr * (period - 1) + float(val)) / period
    return float(atr)


def summarize_candles(
    timeframe: Literal["H4", "H1", "M15", "M5", "M1"],
    rates: Sequence[dict],
    digits: int = 2,
) -> CandleSummary:
    """Build a compact CandleSummary from MT5 rates dicts/structured records."""
    if len(rates) < 5:
        raise ValueError(f"Insufficient candles for {timeframe}: got {len(rates)}")

    opens = [float(r["open"]) for r in rates]
    highs = [float(r["high"]) for r in rates]
    lows = [float(r["low"]) for r in rates]
    closes = [float(r["close"]) for r in rates]

    if timeframe == "H4":
        ema_fast = compute_ema(closes, 50)
        ema_slow = compute_ema(closes, 200)
        ema_trend = ema_slow
    elif timeframe == "H1":
        ema_fast = compute_ema(closes, 20)
        ema_slow = compute_ema(closes, 50)
        ema_trend = compute_ema(closes, 200)
    elif timeframe in ("M15", "M5"):
        ema_fast = compute_ema(closes, 20)
        ema_slow = compute_ema(closes, 50)
        ema_trend = None
    else:
        ema_fast = compute_ema(closes, 9)
        ema_slow = compute_ema(closes, 21)
        ema_trend = None

    rsi_val = compute_rsi(closes, 14)
    atr_val = compute_atr(highs, lows, closes, 14)

    lookback = min(20, len(highs))
    swing_high = max(highs[-lookback:])
    swing_low = min(lows[-lookback:])

    last_close = closes[-1]
    threshold = max(atr_val * 0.15, 0.2)
    if ema_fast > ema_slow + threshold and last_close > ema_slow:
        trend_label: Literal["BULLISH", "BEARISH", "RANGING"] = "BULLISH"
    elif ema_fast < ema_slow - threshold and last_close < ema_slow:
        trend_label = "BEARISH"
    else:
        trend_label = "RANGING"

    tail = rates[-8:]
    recent_candles: list[dict[str, float | str]] = []
    for r in tail:
        t_val = int(r["time"])
        ts_str = datetime.fromtimestamp(t_val, tz=timezone.utc).strftime("%H:%M")
        recent_candles.append(
            {
                "t": ts_str,
                "o": round(float(r["open"]), digits),
                "h": round(float(r["high"]), digits),
                "l": round(float(r["low"]), digits),
                "c": round(float(r["close"]), digits),
            }
        )

    return CandleSummary(
        timeframe=timeframe,
        last_close=round(last_close, digits),
        last_open=round(opens[-1], digits),
        last_high=round(highs[-1], digits),
        last_low=round(lows[-1], digits),
        ema_fast=round(ema_fast, digits),
        ema_slow=round(ema_slow, digits),
        ema_trend=round(ema_trend, digits) if ema_trend is not None else None,
        rsi_14=round(rsi_val, 2),
        atr_14=round(atr_val, digits),
        swing_high=round(swing_high, digits),
        swing_low=round(swing_low, digits),
        trend_label=trend_label,
        recent_candles=recent_candles,
    )
