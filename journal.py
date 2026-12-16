"""Trade Journaling classification, metrics, and summary helpers."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Optional


VALID_OUTCOMES = ("OPEN", "TP", "SL+", "BE", "SL", "MANUAL")
VALID_SOURCES = ("AGENT", "MANUAL")
VALID_SESSIONS = (
    "Asia (Tokyo)",
    "London",
    "London–NY Overlap",
    "New York",
    "Sydney / Late NY",
)


def parse_utc_iso(raw: Optional[str]) -> Optional[datetime]:
    """Parse an ISO-8601 timestamp into an aware UTC datetime."""
    if not raw:
        return None
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def classify_market_session(dt_or_iso: datetime | str | None) -> str:
    """Map a UTC timestamp to the institutional Gold/FX trading session."""
    dt = parse_utc_iso(dt_or_iso) if isinstance(dt_or_iso, str) else dt_or_iso
    if dt is None:
        return "London"
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    h = dt.astimezone(timezone.utc).hour
    if 0 <= h < 7:
        return "Asia (Tokyo)"
    if 7 <= h < 12:
        return "London"
    if 12 <= h < 16:
        return "London–NY Overlap"
    if 16 <= h < 21:
        return "New York"
    return "Sydney / Late NY"


def format_duration_id(seconds: Optional[float]) -> str:
    """Format duration in seconds into concise Indonesian readable form."""
    if seconds is None:
        return "-"
    sec = max(0, int(round(float(seconds))))
    if sec < 60:
        return f"{sec}d"
    mins, rem_s = divmod(sec, 60)
    if mins < 60:
        return f"{mins}m {rem_s}d" if rem_s else f"{mins}m"
    hrs, rem_m = divmod(mins, 60)
    if hrs < 24:
        return f"{hrs}j {rem_m}m" if rem_m else f"{hrs}j"
    days, rem_h = divmod(hrs, 24)
    return f"{days}h {rem_h}j" if rem_h else f"{days}h"


def compute_rr_metrics(
    *,
    side: str,
    entry_price: Optional[float],
    sl_price: Optional[float],
    tp_price: Optional[float],
    close_price: Optional[float],
) -> tuple[Optional[float], Optional[float]]:
    """Compute (rr_planned, rr_realized) safely from prices."""
    if not entry_price or not sl_price or entry_price <= 0 or sl_price <= 0:
        return None, None
    s = str(side or "").upper()
    risk = (entry_price - sl_price) if s == "BUY" else (sl_price - entry_price)
    if risk <= 1e-6:
        risk = abs(entry_price - sl_price)
    if risk <= 1e-6:
        return None, None

    rr_planned: Optional[float] = None
    if tp_price and tp_price > 0:
        reward = (tp_price - entry_price) if s == "BUY" else (entry_price - tp_price)
        if reward > 0:
            rr_planned = round(reward / risk, 2)

    rr_realized: Optional[float] = None
    if close_price and close_price > 0:
        move = (close_price - entry_price) if s == "BUY" else (entry_price - close_price)
        rr_realized = round(move / risk, 2)

    return rr_planned, rr_realized


def classify_actual_outcome(
    *,
    status: str,
    side: str,
    entry_price: Optional[float] = None,
    close_price: Optional[float] = None,
    sl_price: Optional[float] = None,
    tp_price: Optional[float] = None,
    net_pnl: Optional[float] = None,
    exit_reason: Optional[str] = None,
    close_reason_code: Optional[str] = None,
    comment: Optional[str] = None,
    be_locked: bool = False,
) -> str:
    """Classify actual exit outcome into OPEN | TP | SL+ | BE | SL | MANUAL."""
    if str(status or "").upper() == "OPEN":
        return "OPEN"

    pnl = float(net_pnl) if net_pnl is not None else 0.0
    ex = str(exit_reason or "").strip().upper()
    rc = str(close_reason_code or "").strip().upper()
    cmt = str(comment or "").strip().lower()

    # 1. Explicit TP indicators
    if ex in ("TP", "TP_HIT") or rc == "TP" or "[tp" in cmt:
        return "TP"

    # 2. Explicit BE+ / Trailing Stop Profit Lock indicators
    if ex in ("SL+", "BE+_TRAIL", "BE_TRAIL", "TRAIL_PROFIT"):
        if pnl > 0.05:
            return "SL+"
        if abs(pnl) <= 0.05:
            return "BE"
        return "SL"

    # 3. Explicit SL indicators (distinguish SL+ vs BE vs SL!)
    if ex in ("SL", "SL_HIT") or rc in ("SL", "SO") or "[sl" in cmt:
        if pnl > 0.05:
            return "SL+"
        if abs(pnl) <= 0.05:
            return "BE"
        return "SL"

    # 4. Price proximity fallback against planned TP / SL
    s = str(side or "").upper()
    if close_price and close_price > 0:
        if tp_price and tp_price > 0:
            tp_hit = (
                (s == "BUY" and close_price >= tp_price - 0.15)
                or (s == "SELL" and close_price <= tp_price + 0.15)
            )
            if tp_hit and pnl > 0:
                return "TP"
        if sl_price and sl_price > 0:
            near_sl = abs(close_price - sl_price) <= 0.35
            sl_crossed = (
                (s == "BUY" and close_price <= sl_price + 0.15)
                or (s == "SELL" and close_price >= sl_price - 0.15)
            )
            if near_sl or (sl_crossed and pnl <= 0):
                if pnl > 0.05:
                    return "SL+"
                if abs(pnl) <= 0.05:
                    return "BE"
                return "SL"

    # 5. If BE+ was locked and trade closed with small/positive profit
    if be_locked:
        if pnl > 0.05:
            return "SL+"
        if abs(pnl) <= 0.05:
            return "BE"

    return "MANUAL"


def build_journal_summary(entries: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute real-time KPIs & outcome distribution for the Jurnaling dashboard."""
    total = len(entries)
    agent_count = sum(1 for e in entries if str(e.get("source") or "").upper() == "AGENT")
    manual_count = sum(1 for e in entries if str(e.get("source") or "").upper() == "MANUAL")
    open_count = sum(1 for e in entries if str(e.get("status") or "").upper() == "OPEN")
    unreviewed_count = sum(1 for e in entries if not str(e.get("entry_reason") or "").strip())

    closed = [e for e in entries if str(e.get("status") or "").upper() == "CLOSED"]
    wins = sum(1 for e in closed if float(e.get("net_pnl") or 0.0) > 0)
    losses = sum(1 for e in closed if float(e.get("net_pnl") or 0.0) < 0)
    net_pnl = round(sum(float(e.get("net_pnl") or 0.0) for e in closed), 2)
    win_rate = round((wins / len(closed)) * 100.0, 1) if closed else 0.0

    durations = [
        float(e["duration_seconds"])
        for e in closed
        if e.get("duration_seconds") is not None and float(e["duration_seconds"]) >= 0
    ]
    avg_dur = round(sum(durations) / len(durations), 1) if durations else 0.0

    rrs = [
        float(e["rr_realized"])
        for e in closed
        if e.get("rr_realized") is not None
    ]
    avg_rr = round(sum(rrs) / len(rrs), 2) if rrs else 0.0

    outcomes: dict[str, int] = {k: 0 for k in VALID_OUTCOMES}
    sessions: dict[str, dict[str, Any]] = {}
    for e in entries:
        out = str(e.get("actual_outcome") or "MANUAL").upper()
        outcomes[out] = outcomes.get(out, 0) + 1
        sess = str(e.get("market_session") or "Lainnya")
        bucket = sessions.setdefault(sess, {"count": 0, "wins": 0, "closed": 0, "net_pnl": 0.0})
        bucket["count"] += 1
        if str(e.get("status") or "").upper() == "CLOSED":
            bucket["closed"] += 1
            p = float(e.get("net_pnl") or 0.0)
            bucket["net_pnl"] = round(bucket["net_pnl"] + p, 2)
            if p > 0:
                bucket["wins"] += 1

    return {
        "total": total,
        "closed_count": len(closed),
        "open_count": open_count,
        "agent_count": agent_count,
        "manual_count": manual_count,
        "unreviewed_count": unreviewed_count,
        "wins": wins,
        "losses": losses,
        "win_rate_pct": win_rate,
        "net_pnl": net_pnl,
        "avg_duration_seconds": avg_dur,
        "avg_duration_label": format_duration_id(avg_dur) if durations else "-",
        "avg_rr_realized": avg_rr,
        "outcome_counts": outcomes,
        "by_session": sessions,
    }
