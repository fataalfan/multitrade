"""Shared real-time PnL statistics, Daily/Weekly/Monthly recaps, and Monthly Calendar builder."""

from __future__ import annotations

import calendar
from datetime import datetime, timedelta, timezone
from typing import Any, Optional, Sequence

from models import ClosedTradeRecord


def compute_trade_stats(trades: Sequence[ClosedTradeRecord]) -> dict[str, Any]:
    """Compute win rate, profit factor, net PnL, avg win, and avg loss over closed trades."""
    total = len(trades)
    wins = [t.net_pnl for t in trades if t.net_pnl > 0]
    losses = [t.net_pnl for t in trades if t.net_pnl < 0]

    gross_profit = sum(wins)
    gross_loss = abs(sum(losses))
    net_pnl = round(sum(t.net_pnl for t in trades), 2)
    win_rate = round((len(wins) / total) * 100.0, 2) if total > 0 else 0.0

    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    avg_win = round(gross_profit / len(wins), 2) if wins else 0.0
    avg_loss = round(sum(losses) / len(losses), 2) if losses else 0.0

    return {
        "total_trades": total,
        "wins": len(wins),
        "losses": len(losses),
        "breakeven": total - len(wins) - len(losses),
        "win_rate_pct": win_rate,
        "profit_factor": profit_factor,
        "net_pnl": net_pnl,
        "gross_profit": round(gross_profit, 2),
        "gross_loss": round(gross_loss, 2),
        "avg_win": avg_win,
        "avg_loss": avg_loss,
    }


def _to_local(time_utc_iso: str, tz_offset_hours: int) -> datetime:
    dt = datetime.fromisoformat(time_utc_iso.replace("Z", "+00:00"))
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone(timedelta(hours=tz_offset_hours)))


def build_period_recaps_and_calendar(
    trades: Sequence[ClosedTradeRecord],
    *,
    tz_offset_hours: int = 7,
    month_str: Optional[str] = None,
    now_utc: Optional[datetime] = None,
) -> dict[str, Any]:
    """Group closed trades into Daily, Weekly, Monthly recaps and a date-by-date calendar."""
    tz = timezone(timedelta(hours=tz_offset_hours))
    now_local = (now_utc or datetime.now(timezone.utc)).astimezone(tz)
    today_date = now_local.date()
    week_start = today_date - timedelta(days=today_date.weekday())  # Monday

    if month_str:
        try:
            year_num, month_num = map(int, month_str.split("-"))
            if not (1 <= month_num <= 12):
                raise ValueError
        except ValueError:
            year_num, month_num = today_date.year, today_date.month
    else:
        year_num, month_num = today_date.year, today_date.month

    month_key = f"{year_num:04d}-{month_num:02d}"
    first_weekday, days_in_month = calendar.monthrange(year_num, month_num)

    daily_trades: list[ClosedTradeRecord] = []
    weekly_trades: list[ClosedTradeRecord] = []
    current_month_trades: list[ClosedTradeRecord] = []
    selected_month_trades: list[ClosedTradeRecord] = []
    days_map: dict[str, list[ClosedTradeRecord]] = {}

    for t in trades:
        local_dt = _to_local(t.time_utc, tz_offset_hours)
        d = local_dt.date()
        if d == today_date:
            daily_trades.append(t)
        if d >= week_start:
            weekly_trades.append(t)
        if d.year == today_date.year and d.month == today_date.month:
            current_month_trades.append(t)
        if d.year == year_num and d.month == month_num:
            selected_month_trades.append(t)
            days_map.setdefault(d.strftime("%Y-%m-%d"), []).append(t)

    calendar_days: dict[str, dict[str, Any]] = {}
    win_days = 0
    loss_days = 0
    for day_num in range(1, days_in_month + 1):
        d_key = f"{year_num:04d}-{month_num:02d}-{day_num:02d}"
        d_trades = days_map.get(d_key, [])
        stats = compute_trade_stats(d_trades)
        if d_trades:
            if stats["net_pnl"] > 0:
                win_days += 1
            elif stats["net_pnl"] < 0:
                loss_days += 1
        calendar_days[d_key] = {
            "date": d_key,
            "day": day_num,
            **stats,
            "trades_detail": [
                {
                    "ticket": x.ticket,
                    "symbol": x.symbol,
                    "side": x.side,
                    "volume": x.volume,
                    "price": x.price,
                    "net_pnl": x.net_pnl,
                    "time_local": _to_local(x.time_utc, tz_offset_hours).strftime("%H:%M:%S"),
                    "comment": x.comment,
                }
                for x in d_trades
            ],
        }

    return {
        "tz_offset_hours": tz_offset_hours,
        "today_date": today_date.strftime("%Y-%m-%d"),
        "daily": compute_trade_stats(daily_trades),
        "weekly": compute_trade_stats(weekly_trades),
        "monthly": compute_trade_stats(current_month_trades),
        "calendar": {
            "month": month_key,
            "year": year_num,
            "month_num": month_num,
            "first_weekday": first_weekday,  # 0=Mon .. 6=Sun
            "days_in_month": days_in_month,
            "winning_days": win_days,
            "losing_days": loss_days,
            "summary": compute_trade_stats(selected_month_trades),
            "days": calendar_days,
        },
    }
