"""Shared real-time PnL statistics, Daily/Weekly/Monthly recaps, and Monthly Calendar builder."""

from __future__ import annotations

import calendar
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Sequence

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


def resolve_daily_drawdown(
    *,
    storage: Any,
    today_local: str,
    equity: float,
    daily_total: float,
    account_login: Optional[int] = None,
) -> tuple[float, float]:
    """Compute (effective_capital_baseline, daily_drawdown_pct) resilient to intra-day deposits & withdrawals.

    Since `equity = balance + credit + floating` and `daily_total = daily_realized + floating`,
    `equity - daily_total` equals `balance + credit - daily_realized` — i.e. the exact start-of-day
    capital PLUS all intra-day top-up deposits MINUS any withdrawals. Using this prevents a small
    first deposit (e.g. 500c) from locking the DD denominator after a subsequent larger top-up (4000+c).
    """
    eq_f = float(equity or 0.0)
    dt_f = float(daily_total or 0.0)
    implied_base = round(eq_f - dt_f, 2)

    stored_base = (
        float(
            storage.get_or_set_daily_start_equity(
                today_local,
                implied_base if implied_base > 0 else eq_f,
                account_login=account_login,
            )
        )
        if storage is not None
        else (implied_base if implied_base > 0 else eq_f)
    )

    effective_base = implied_base if implied_base > 0 else stored_base
    if (
        storage is not None
        and implied_base > 0
        and (stored_base <= 0 or abs(implied_base - stored_base) >= 0.01)
    ):
        set_fn = getattr(storage, "set_daily_start_equity", None)
        if callable(set_fn):
            set_fn(today_local, implied_base, account_login=account_login)

    if effective_base > 0 and dt_f < 0:
        dd_pct = round(abs(dt_f) / effective_base * 100.0, 2)
    else:
        dd_pct = 0.0
    return round(effective_base, 2), dd_pct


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


def _default_infer_skill_id(comment: str) -> str:
    txt = str(comment or "").strip().lower()
    if not txt:
        return "manual_other"
    mapping = (
        ("smc", "smc"),
        ("snr", "snr"),
        ("price_action", "price_action"),
        ("momentum", "momentum_ema"),
        ("ema", "momentum_ema"),
        ("rbr", "rbr_dbd"),
        ("dbd", "rbr_dbd"),
        ("chart_pattern", "chart_patterns"),
        ("candlestick", "candlestick_patterns"),
        ("strict", "strict_execution_rules"),
        ("layer", "layering"),
        ("runner", "runner_hold"),
        ("fsm", "aggressive_velocity_fsm"),
        ("arbitrade", "arbitrade"),
    )
    for token, sid in mapping:
        if token in txt:
            return sid
    return "manual_other"


def build_account_statistics(
    *,
    trades: Sequence[ClosedTradeRecord],
    balance_ops: Sequence[dict[str, Any]] = (),
    account_info: Optional[dict[str, Any]] = None,
    open_positions: Sequence[dict[str, Any]] = (),
    skill_perf: Optional[dict[str, dict[str, Any]]] = None,
    skill_categories: Sequence[dict[str, Any]] = (),
    pnl_snapshots: Sequence[dict[str, Any]] = (),
    tz_offset_hours: int = 7,
    range_key: str = "30d",
    now_utc: Optional[datetime] = None,
    infer_skill_fn: Optional[Callable[[str], Optional[str]]] = None,
) -> dict[str, Any]:
    """Build complete real-time account statistics: equity curve, deposit/WD, win/loss, buy/sell, and skills."""
    now = now_utc or datetime.now(timezone.utc)
    tz = timezone(timedelta(hours=tz_offset_hours))
    now_local = now.astimezone(tz)

    rk = str(range_key or "30d").lower()
    if rk == "today":
        cutoff_local = now_local.replace(hour=0, minute=0, second=0, microsecond=0)
        cutoff_utc: Optional[datetime] = cutoff_local.astimezone(timezone.utc)
    elif rk == "7d":
        cutoff_utc = now - timedelta(days=7)
    elif rk == "30d":
        cutoff_utc = now - timedelta(days=30)
    elif rk == "90d":
        cutoff_utc = now - timedelta(days=90)
    else:
        rk = "all"
        cutoff_utc = None

    filtered_trades: list[ClosedTradeRecord] = []
    for t in trades:
        dt = _to_local(t.time_utc, tz_offset_hours).astimezone(timezone.utc)
        if cutoff_utc is None or dt >= cutoff_utc:
            filtered_trades.append(t)
    chrono_trades = sorted(filtered_trades, key=lambda r: r.time_utc)

    filtered_ops: list[dict[str, Any]] = []
    for op in balance_ops:
        try:
            dt = _to_local(str(op.get("time_utc") or ""), tz_offset_hours).astimezone(timezone.utc)
            if cutoff_utc is None or dt >= cutoff_utc:
                filtered_ops.append(dict(op))
        except Exception:
            continue

    base_stats = compute_trade_stats(chrono_trades)
    floating_pnl = round(
        sum(float(p.get("profit", 0.0)) + float(p.get("swap", 0.0)) for p in open_positions),
        2,
    )
    live_balance = float(account_info["balance"]) if (account_info and account_info.get("balance") is not None) else 0.0
    live_equity = (
        float(account_info["equity"])
        if (account_info and account_info.get("equity") is not None)
        else round(live_balance + floating_pnl, 2)
    )

    # --- 1. Deposit & Withdrawal cashflow ---
    def _summarize_cashflow(ops_list: Sequence[dict[str, Any]]) -> dict[str, Any]:
        dep_total = round(sum(float(o.get("abs_amount", 0.0)) for o in ops_list if o.get("kind") == "DEPOSIT"), 2)
        wd_total = round(sum(float(o.get("abs_amount", 0.0)) for o in ops_list if o.get("kind") == "WITHDRAWAL"), 2)
        dep_cnt = sum(1 for o in ops_list if o.get("kind") == "DEPOSIT")
        wd_cnt = sum(1 for o in ops_list if o.get("kind") == "WITHDRAWAL")
        gross = dep_total + wd_total
        return {
            "total_deposit": dep_total,
            "total_withdrawal": wd_total,
            "net_funding": round(dep_total - wd_total, 2),
            "deposit_count": dep_cnt,
            "withdrawal_count": wd_cnt,
            "deposit_pct": round((dep_total / gross) * 100.0, 1) if gross > 0 else 0.0,
            "withdrawal_pct": round((wd_total / gross) * 100.0, 1) if gross > 0 else 0.0,
            "recent_ops": sorted(ops_list, key=lambda o: str(o.get("time_utc") or ""), reverse=True)[:12],
        }

    cashflow = _summarize_cashflow(filtered_ops)
    cashflow_all = _summarize_cashflow(balance_ops)

    # --- 2. Win / Loss, Streaks, Best / Worst, Expectancy, Payoff ---
    best_trade = round(max((t.net_pnl for t in chrono_trades), default=0.0), 2)
    worst_trade = round(min((t.net_pnl for t in chrono_trades), default=0.0), 2)
    max_win_streak = 0
    max_loss_streak = 0
    cur_w = 0
    cur_l = 0
    total_lots = 0.0
    for t in chrono_trades:
        total_lots += float(t.volume or 0.0)
        if t.net_pnl > 0:
            cur_w += 1
            cur_l = 0
            if cur_w > max_win_streak:
                max_win_streak = cur_w
        elif t.net_pnl < 0:
            cur_l += 1
            cur_w = 0
            if cur_l > max_loss_streak:
                max_loss_streak = cur_l
        else:
            cur_w = 0
            cur_l = 0

    total_trades = base_stats["total_trades"]
    expectancy = round(base_stats["net_pnl"] / total_trades, 2) if total_trades > 0 else 0.0
    payoff_ratio = (
        round(base_stats["avg_win"] / abs(base_stats["avg_loss"]), 2)
        if base_stats["avg_loss"] < 0
        else (99.99 if base_stats["avg_win"] > 0 else 0.0)
    )
    loss_rate_pct = round((base_stats["losses"] / total_trades) * 100.0, 2) if total_trades > 0 else 0.0

    win_loss = {
        "wins": base_stats["wins"],
        "losses": base_stats["losses"],
        "breakeven": base_stats["breakeven"],
        "win_rate_pct": base_stats["win_rate_pct"],
        "loss_rate_pct": loss_rate_pct,
        "gross_profit": base_stats["gross_profit"],
        "gross_loss": base_stats["gross_loss"],
        "avg_win": base_stats["avg_win"],
        "avg_loss": base_stats["avg_loss"],
        "best_trade": best_trade,
        "worst_trade": worst_trade,
        "max_win_streak": max_win_streak,
        "max_loss_streak": max_loss_streak,
        "expectancy": expectancy,
        "payoff_ratio": payoff_ratio,
    }

    # --- 3. Buy vs Sell Breakdown ---
    buy_trades = [t for t in chrono_trades if str(t.side).upper() == "BUY"]
    sell_trades = [t for t in chrono_trades if str(t.side).upper() == "SELL"]
    buy_s = compute_trade_stats(buy_trades)
    sell_s = compute_trade_stats(sell_trades)
    buy_sell = {
        "buy": {
            "count": buy_s["total_trades"],
            "pct": round((buy_s["total_trades"] / total_trades) * 100.0, 1) if total_trades > 0 else 0.0,
            "wins": buy_s["wins"],
            "losses": buy_s["losses"],
            "win_rate_pct": buy_s["win_rate_pct"],
            "net_pnl": buy_s["net_pnl"],
            "gross_profit": buy_s["gross_profit"],
            "gross_loss": buy_s["gross_loss"],
            "profit_factor": buy_s["profit_factor"],
            "volume_lots": round(sum(float(t.volume or 0.0) for t in buy_trades), 2),
        },
        "sell": {
            "count": sell_s["total_trades"],
            "pct": round((sell_s["total_trades"] / total_trades) * 100.0, 1) if total_trades > 0 else 0.0,
            "wins": sell_s["wins"],
            "losses": sell_s["losses"],
            "win_rate_pct": sell_s["win_rate_pct"],
            "net_pnl": sell_s["net_pnl"],
            "gross_profit": sell_s["gross_profit"],
            "gross_loss": sell_s["gross_loss"],
            "profit_factor": sell_s["profit_factor"],
            "volume_lots": round(sum(float(t.volume or 0.0) for t in sell_trades), 2),
        },
    }

    # --- 4. Equity Curve & Max Drawdown ---
    # Reconstruct balance progression backwards from live_balance using trade net_pnl + cashflow ops
    events: list[tuple[str, str, float]] = []
    for t in chrono_trades:
        events.append((t.time_utc, "TRADE", float(t.net_pnl)))
    for op in filtered_ops:
        events.append((str(op["time_utc"]), str(op["kind"]), float(op["amount"])))
    events.sort(key=lambda x: x[0])

    total_delta = sum(e[2] for e in events)
    start_balance = round(live_balance - total_delta, 2) if live_balance > 0 else 0.0

    equity_curve: list[dict[str, Any]] = []
    running_bal = start_balance
    cum_trade_pnl = 0.0
    peak_bal = max(start_balance, 0.0)
    max_dd_usd = 0.0
    max_dd_pct = 0.0

    if events:
        first_lbl = _to_local(events[0][0], tz_offset_hours).strftime("%d/%m %H:%M")
        equity_curve.append(
            {
                "time_utc": events[0][0],
                "label": f"Start ({first_lbl})",
                "balance": round(start_balance, 2),
                "equity": round(start_balance, 2),
                "cumulative_pnl": 0.0,
                "drawdown_pct": 0.0,
                "kind": "START",
            }
        )
        for ev_time, ev_kind, ev_val in events:
            running_bal = round(running_bal + ev_val, 2)
            if ev_kind == "TRADE":
                cum_trade_pnl = round(cum_trade_pnl + ev_val, 2)
            if running_bal > peak_bal:
                peak_bal = running_bal
            dd_usd = round(max(0.0, peak_bal - running_bal), 2)
            dd_pct = round((dd_usd / peak_bal) * 100.0, 2) if peak_bal > 0 else 0.0
            if dd_usd > max_dd_usd:
                max_dd_usd = dd_usd
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct
            lbl = _to_local(ev_time, tz_offset_hours).strftime("%d/%m %H:%M")
            equity_curve.append(
                {
                    "time_utc": ev_time,
                    "label": lbl,
                    "balance": running_bal,
                    "equity": running_bal,
                    "cumulative_pnl": cum_trade_pnl,
                    "drawdown_pct": dd_pct,
                    "kind": ev_kind,
                }
            )
    elif pnl_snapshots:
        for snap in pnl_snapshots[-80:]:
            bal = round(float(snap.get("balance", 0.0)), 2)
            eq = round(float(snap.get("equity", bal)), 2)
            if eq > peak_bal:
                peak_bal = eq
            dd_usd = round(max(0.0, peak_bal - eq), 2)
            dd_pct = round((dd_usd / peak_bal) * 100.0, 2) if peak_bal > 0 else 0.0
            if dd_usd > max_dd_usd:
                max_dd_usd = dd_usd
            if dd_pct > max_dd_pct:
                max_dd_pct = dd_pct
            ts_iso = str(snap.get("timestamp_utc") or now.isoformat())
            lbl = _to_local(ts_iso, tz_offset_hours).strftime("%d/%m %H:%M")
            equity_curve.append(
                {
                    "time_utc": ts_iso,
                    "label": lbl,
                    "balance": bal,
                    "equity": eq,
                    "cumulative_pnl": round(float(snap.get("daily_total_pnl", 0.0)), 2),
                    "drawdown_pct": dd_pct,
                    "kind": "SNAPSHOT",
                }
            )

    # Append live real-time point at the tail
    if live_balance > 0 or live_equity > 0 or equity_curve:
        if live_equity > peak_bal:
            peak_bal = live_equity
        live_dd_usd = round(max(0.0, peak_bal - live_equity), 2)
        live_dd_pct = round((live_dd_usd / peak_bal) * 100.0, 2) if peak_bal > 0 else 0.0
        if live_dd_usd > max_dd_usd:
            max_dd_usd = live_dd_usd
        if live_dd_pct > max_dd_pct:
            max_dd_pct = live_dd_pct
        equity_curve.append(
            {
                "time_utc": now.isoformat(),
                "label": "LIVE",
                "balance": round(live_balance, 2),
                "equity": round(live_equity, 2),
                "cumulative_pnl": round(cum_trade_pnl + floating_pnl, 2),
                "drawdown_pct": live_dd_pct,
                "kind": "LIVE",
            }
        )

    # Downsample curve gently if > 160 points (keep first, peaks/valleys, and final LIVE)
    if len(equity_curve) > 160:
        step = max(1, len(equity_curve) // 140)
        sampled = [equity_curve[0]] + equity_curve[1:-1:step] + [equity_curve[-1]]
        equity_curve = sampled

    # --- 5. Skill Usage & Statistics (ranked by most frequently used) ---
    cat_meta: dict[str, dict[str, Any]] = {
        str(c.get("id")): {
            "name": str(c.get("name") or c.get("id")),
            "enabled": bool(c.get("enabled")),
            "weight": int(c.get("weight", 5)),
        }
        for c in skill_categories
        if c.get("id")
    }
    valid_cat_ids = set(cat_meta.keys())

    skill_buckets: dict[str, list[ClosedTradeRecord]] = {}
    for t in chrono_trades:
        sid: Optional[str] = None
        if infer_skill_fn is not None:
            try:
                sid = infer_skill_fn(t.comment)
            except Exception:
                sid = None
        if not sid:
            sid = _default_infer_skill_id(t.comment)
        if sid not in valid_cat_ids and sid not in ("manual_other", "runner_hold"):
            sid = "manual_other"
        skill_buckets.setdefault(sid, []).append(t)

    # Fallback to SQLite skill_perf when closed MT5 trades are empty or missing skill breakdown
    skill_rows: list[dict[str, Any]] = []
    if skill_buckets:
        total_skill_trades = sum(len(v) for v in skill_buckets.values())
        for sid, s_trades in skill_buckets.items():
            st = compute_trade_stats(s_trades)
            meta = cat_meta.get(sid) or {}
            default_label = (
                "Manual / Lainnya"
                if sid == "manual_other"
                else ("Runner Hold" if sid == "runner_hold" else sid.upper())
            )
            skill_rows.append(
                {
                    "skill_id": sid,
                    "name": meta.get("name") or default_label,
                    "enabled": meta.get("enabled", sid not in ("manual_other",)),
                    "trades": st["total_trades"],
                    "usage_pct": round((st["total_trades"] / total_skill_trades) * 100.0, 1)
                    if total_skill_trades > 0
                    else 0.0,
                    "wins": st["wins"],
                    "losses": st["losses"],
                    "win_rate_pct": st["win_rate_pct"],
                    "net_pnl": st["net_pnl"],
                    "gross_profit": st["gross_profit"],
                    "gross_loss": st["gross_loss"],
                    "profit_factor": st["profit_factor"],
                    "avg_pnl": round(st["net_pnl"] / st["total_trades"], 2) if st["total_trades"] > 0 else 0.0,
                }
            )
    elif skill_perf:
        total_perf_trades = sum(int(p.get("total_trades", 0)) for p in skill_perf.values())
        for sid, p in skill_perf.items():
            cnt = int(p.get("total_trades", 0))
            if cnt <= 0:
                continue
            meta = cat_meta.get(sid) or {}
            wins_c = int(p.get("total_wins", round(cnt * float(p.get("total_win_rate_pct", 0.0)) / 100.0)))
            losses_c = max(0, cnt - wins_c)
            net_p = round(float(p.get("total_pnl", 0.0)), 2)
            skill_rows.append(
                {
                    "skill_id": sid,
                    "name": meta.get("name") or sid.upper(),
                    "enabled": meta.get("enabled", True),
                    "trades": cnt,
                    "usage_pct": round((cnt / total_perf_trades) * 100.0, 1) if total_perf_trades > 0 else 0.0,
                    "wins": wins_c,
                    "losses": losses_c,
                    "win_rate_pct": round(float(p.get("total_win_rate_pct", 0.0)), 1),
                    "net_pnl": net_p,
                    "gross_profit": max(0.0, net_p),
                    "gross_loss": abs(min(0.0, net_p)),
                    "profit_factor": round(float(p.get("profit_factor", 0.0)), 2),
                    "avg_pnl": round(net_p / cnt, 2) if cnt > 0 else 0.0,
                }
            )

    skill_rows.sort(key=lambda r: (r["trades"], r["net_pnl"]), reverse=True)

    # --- 6. Daily PnL Bars (last 21 active days) ---
    daily_map: dict[str, list[ClosedTradeRecord]] = {}
    for t in chrono_trades:
        d_key = _to_local(t.time_utc, tz_offset_hours).strftime("%Y-%m-%d")
        daily_map.setdefault(d_key, []).append(t)
    daily_bars = []
    for d_key in sorted(daily_map.keys())[-21:]:
        ds = compute_trade_stats(daily_map[d_key])
        daily_bars.append(
            {
                "date": d_key,
                "label": d_key[5:],
                "net_pnl": ds["net_pnl"],
                "trades": ds["total_trades"],
                "win_rate_pct": ds["win_rate_pct"],
            }
        )

    roi_base = (
        cashflow_all["net_funding"]
        if cashflow_all["net_funding"] > 0
        else (start_balance if start_balance > 0 else live_balance)
    )
    roi_pct = round(((base_stats["net_pnl"] + floating_pnl) / roi_base) * 100.0, 2) if roi_base > 0 else 0.0

    return {
        "range": rk,
        "generated_at_utc": now.isoformat(),
        "summary": {
            "balance": round(live_balance, 2),
            "equity": round(live_equity, 2),
            "floating_pnl": floating_pnl,
            "start_balance": round(start_balance, 2),
            "net_profit": base_stats["net_pnl"],
            "total_pnl_with_floating": round(base_stats["net_pnl"] + floating_pnl, 2),
            "roi_pct": roi_pct,
            "profit_factor": base_stats["profit_factor"],
            "win_rate_pct": base_stats["win_rate_pct"],
            "expectancy": expectancy,
            "payoff_ratio": payoff_ratio,
            "max_drawdown_usd": round(max_dd_usd, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "total_trades": total_trades,
            "total_volume_lots": round(total_lots, 2),
            "open_positions_count": len(open_positions),
        },
        "equity_curve": equity_curve,
        "cashflow": cashflow,
        "cashflow_all_time": cashflow_all,
        "win_loss": win_loss,
        "buy_sell": buy_sell,
        "skills": skill_rows,
        "daily_bars": daily_bars,
    }


# ═══════════════════════════════════════════════════════════════════════════
# High-Impact News Statistics (NFP, FOMC, CPI, PCE, PPI, GDP, ISM, etc.)
# ═══════════════════════════════════════════════════════════════════════════

MONTH_NAMES_ID: tuple[str, ...] = (
    "Januari",
    "Februari",
    "Maret",
    "April",
    "Mei",
    "Juni",
    "Juli",
    "Agustus",
    "September",
    "Oktober",
    "November",
    "Desember",
)

NEWS_CATEGORY_META: dict[str, dict[str, str]] = {
    "NFP": {"label": "NFP (Non-Farm Payrolls)", "short": "NFP"},
    "FOMC": {"label": "FOMC / Federal Reserve", "short": "FOMC"},
    "CPI": {"label": "CPI (Inflasi Konsumen)", "short": "CPI"},
    "PCE": {"label": "PCE (Inflasi Fed)", "short": "PCE"},
    "PPI": {"label": "PPI (Harga Produsen)", "short": "PPI"},
    "GDP": {"label": "GDP (Pertumbuhan AS)", "short": "GDP"},
    "ISM": {"label": "ISM PMI", "short": "ISM"},
    "RETAIL": {"label": "US Retail Sales", "short": "RETAIL"},
    "CLAIMS": {"label": "Jobless Claims", "short": "CLAIMS"},
    "OTHER_HIGH": {"label": "High-Impact USD Lainnya", "short": "OTHER"},
}

_CORE_NEWS_CATEGORIES = ("NFP", "FOMC", "CPI")
_NUM_UNIT_RE = re.compile(r"([+-]?\d+(?:[.,]\d+)?)\s*(bps|[KMBT%])?", re.IGNORECASE)
_UNIT_MULT = {"": 1.0, "%": 1.0, "bps": 1.0, "K": 1e3, "M": 1e6, "B": 1e9, "T": 1e12}


def _parse_macro_value(raw: str) -> tuple[Optional[float], str, float]:
    """Parse macro numeric string like '215K', '3.4%', '-0.1%' -> (raw_num, unit, scaled_num)."""
    txt = str(raw or "").strip().replace(",", "")
    if not txt:
        return None, "", 0.0
    m = _NUM_UNIT_RE.search(txt)
    if not m:
        return None, "", 0.0
    try:
        num = float(m.group(1))
    except ValueError:
        return None, "", 0.0
    unit_raw = (m.group(2) or "").strip()
    unit = unit_raw.lower() if unit_raw.lower() == "bps" else unit_raw.upper()
    mult = _UNIT_MULT.get(unit, 1.0)
    return num, unit, num * mult


def _format_macro_delta(diff_scaled: float, unit: str) -> str:
    mult = _UNIT_MULT.get(unit, 1.0)
    val = diff_scaled / mult if mult else diff_scaled
    sign = "+" if val > 0 else ""
    if abs(val) >= 100 or (unit in ("K", "M", "B") and abs(val - round(val)) < 1e-6):
        return f"{sign}{val:.0f}{unit}"
    if abs(val) >= 10:
        return f"{sign}{val:.1f}{unit}"
    return f"{sign}{val:.2f}{unit}".rstrip("0").rstrip(".") + (unit if unit and not f"{sign}{val:.2f}{unit}".endswith(unit) else "")


def evaluate_news_surprise(
    previous: str,
    consensus: str,
    actual: str,
    *,
    category: str = "",
    title: str = "",
) -> dict[str, Any]:
    """Evaluate ACT vs CONS (or PREV fallback) and estimate USD/XAU directional implication."""
    act_str = str(actual or "").strip()
    cons_str = str(consensus or "").strip()
    prev_str = str(previous or "").strip()

    if not act_str:
        return {
            "status": "PENDING",
            "label": "Belum Rilis",
            "delta_text": "-",
            "xau_bias": "Menunggu rilis data",
            "tone": "muted",
            "ref_kind": "CONS" if cons_str else "PREV",
        }

    act_num, act_unit, act_scaled = _parse_macro_value(act_str)
    ref_kind = "CONS"
    ref_num, ref_unit, ref_scaled = _parse_macro_value(cons_str)
    if ref_num is None:
        ref_kind = "PREV"
        ref_num, ref_unit, ref_scaled = _parse_macro_value(prev_str)

    if act_num is None or ref_num is None:
        return {
            "status": "RELEASED",
            "label": f"ACT: {act_str}",
            "delta_text": act_str,
            "xau_bias": "Data dirilis (cek detail)",
            "tone": "neutral",
            "ref_kind": ref_kind,
        }

    diff_scaled = act_scaled - ref_scaled
    display_unit = act_unit or ref_unit
    t_low = (title or "").lower()
    cat_up = (category or "").upper()
    inverse_usd = (
        cat_up == "CLAIMS"
        or "unemployment" in t_low
        or "jobless" in t_low
        or "claims" in t_low
    )

    if abs(diff_scaled) <= 1e-9:
        return {
            "status": "INLINE",
            "label": f"Sesuai {ref_kind}",
            "delta_text": "0",
            "xau_bias": "Netral / Konsolidasi XAU",
            "tone": "neutral",
            "ref_kind": ref_kind,
        }

    # Format clean delta
    mult = _UNIT_MULT.get(display_unit, 1.0)
    delta_in_unit = diff_scaled / mult if mult else diff_scaled
    sign = "+" if delta_in_unit > 0 else ""
    if abs(delta_in_unit - round(delta_in_unit)) < 1e-6 and display_unit in ("", "K", "bps"):
        delta_text = f"{sign}{int(round(delta_in_unit))}{display_unit}"
    else:
        num_fmt = f"{delta_in_unit:.2f}".rstrip("0").rstrip(".")
        delta_text = f"{sign}{num_fmt}{display_unit}"

    if diff_scaled > 0:
        status = "BEAT"
        label = f"ACT > {ref_kind} ({delta_text})"
        if inverse_usd:
            xau_bias = "USD Lemah -> Bullish XAU"
            tone = "bullish"
        else:
            xau_bias = "USD Kuat -> Tekanan Bearish XAU"
            tone = "bearish"
    else:
        status = "MISS"
        label = f"ACT < {ref_kind} ({delta_text})"
        if inverse_usd:
            xau_bias = "USD Kuat -> Tekanan Bearish XAU"
            tone = "bearish"
        else:
            xau_bias = "USD Lemah -> Bullish XAU"
            tone = "bullish"

    return {
        "status": status,
        "label": label,
        "delta_text": delta_text,
        "xau_bias": xau_bias,
        "tone": tone,
        "ref_kind": ref_kind,
    }


def _shift_year_month(year: int, month: int, delta_months: int) -> tuple[int, int]:
    total = (year * 12 + (month - 1)) + delta_months
    return total // 12, (total % 12) + 1


def _parse_iso_utc(raw: str) -> Optional[datetime]:
    txt = str(raw or "").strip()
    if not txt:
        return None
    try:
        dt = datetime.fromisoformat(txt.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            return dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except ValueError:
        return None


def build_news_statistics(
    *,
    events: Sequence[dict[str, Any]],
    trades: Sequence[ClosedTradeRecord],
    tz_offset_hours: int = 7,
    month_str: Optional[str] = None,
    range_months: int = 3,
    category_filter: str = "ALL",
    window_minutes: int = 60,
    now_utc: Optional[datetime] = None,
) -> dict[str, Any]:
    """Build News Trading Statistics (NFP, FOMC, CPI, etc.) with shiftable calendar & PREV/CONS/ACT."""
    now = now_utc or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    tz = timezone(timedelta(hours=tz_offset_hours))
    now_local = now.astimezone(tz)

    year, month = now_local.year, now_local.month
    if month_str:
        try:
            parts = str(month_str).strip().split("-")
            if len(parts) == 2:
                y, m = int(parts[0]), int(parts[1])
                if 2000 <= y <= 2100 and 1 <= m <= 12:
                    year, month = y, m
        except ValueError:
            pass

    rm = max(1, min(12, int(range_months or 1)))
    win_min = max(15, min(240, int(window_minutes or 60)))
    pre_min = min(30, win_min)
    cat_filter = (category_filter or "ALL").strip().upper() or "ALL"

    days_in_month = calendar.monthrange(year, month)[1]
    month_start_local = datetime(year, month, 1, 0, 0, 0, tzinfo=tz)
    month_end_local = datetime(year, month, days_in_month, 23, 59, 59, tzinfo=tz)

    start_y, start_m = _shift_year_month(year, month, -(rm - 1))
    range_start_local = datetime(start_y, start_m, 1, 0, 0, 0, tzinfo=tz)
    range_start_utc = range_start_local.astimezone(timezone.utc)
    range_end_utc = month_end_local.astimezone(timezone.utc)

    # Pre-parse trades with UTC timestamps for fast window matching
    parsed_trades: list[tuple[datetime, ClosedTradeRecord]] = []
    for t in trades:
        dt = _parse_iso_utc(t.time_utc)
        if dt is not None:
            parsed_trades.append((dt, t))

    # Filter & enrich events inside [range_start_utc, range_end_utc]
    enriched_all: list[dict[str, Any]] = []
    event_trade_map: dict[str, list[ClosedTradeRecord]] = {}

    for ev in events:
        ev_dt = _parse_iso_utc(str(ev.get("event_time_utc") or ""))
        if ev_dt is None:
            continue
        if not (range_start_utc <= ev_dt <= range_end_utc):
            continue

        lo = ev_dt - timedelta(minutes=pre_min)
        hi = ev_dt + timedelta(minutes=win_min)
        matched = [t for (tdt, t) in parsed_trades if lo <= tdt <= hi]
        matched.sort(key=lambda x: x.time_utc, reverse=True)

        ev_id = str(ev.get("event_id") or "")
        cat = str(ev.get("category") or "OTHER_HIGH").upper()
        title = str(ev.get("title") or "")
        prev_v = str(ev.get("previous") or "")
        cons_v = str(ev.get("consensus") or "")
        act_v = str(ev.get("actual") or "")
        notes_v = str(ev.get("notes") or "")

        ev_stats = compute_trade_stats(matched)
        buy_tr = [t for t in matched if str(t.side).upper() == "BUY"]
        sell_tr = [t for t in matched if str(t.side).upper() == "SELL"]
        surprise = evaluate_news_surprise(prev_v, cons_v, act_v, category=cat, title=title)

        ev_local = ev_dt.astimezone(tz)
        event_trade_map[ev_id] = matched
        enriched_all.append(
            {
                "event_id": ev_id,
                "event_time_utc": ev_dt.strftime("%Y-%m-%dT%H:%M:%S+00:00"),
                "date_local": ev_local.strftime("%Y-%m-%d"),
                "time_local": ev_local.strftime("%H:%M"),
                "datetime_local": ev_local.strftime("%Y-%m-%d %H:%M"),
                "in_selected_month": (ev_local.year == year and ev_local.month == month),
                "category": cat,
                "category_label": NEWS_CATEGORY_META.get(cat, {}).get("short", cat),
                "title": title,
                "country": str(ev.get("country") or "USD"),
                "impact": str(ev.get("impact") or "High"),
                "previous": prev_v,
                "consensus": cons_v,
                "actual": act_v,
                "notes": notes_v,
                "source": str(ev.get("source") or "feed"),
                "surprise": surprise,
                "stats": {
                    "trades": ev_stats["total_trades"],
                    "wins": ev_stats["wins"],
                    "losses": ev_stats["losses"],
                    "win_rate_pct": ev_stats["win_rate_pct"],
                    "profit_factor": ev_stats["profit_factor"],
                    "net_pnl": ev_stats["net_pnl"],
                    "buy_count": len(buy_tr),
                    "sell_count": len(sell_tr),
                    "buy_pnl": round(sum(t.net_pnl for t in buy_tr), 2),
                    "sell_pnl": round(sum(t.net_pnl for t in sell_tr), 2),
                },
                "trades_detail": [
                    {
                        "ticket": t.ticket,
                        "side": str(t.side).upper(),
                        "volume": round(float(t.volume), 2),
                        "net_pnl": round(float(t.net_pnl), 2),
                        "time_local": _to_local(t.time_utc, tz_offset_hours).strftime("%H:%M:%S"),
                        "date_local": _to_local(t.time_utc, tz_offset_hours).strftime("%Y-%m-%d"),
                        "comment": str(t.comment or ""),
                    }
                    for t in matched[:25]
                ],
            }
        )

    enriched_all.sort(key=lambda e: e["event_time_utc"], reverse=True)

    # Category breakdown (always keep NFP, FOMC, CPI visible + any other active category)
    cat_events: dict[str, list[dict[str, Any]]] = {c: [] for c in _CORE_NEWS_CATEGORIES}
    for e in enriched_all:
        cat_events.setdefault(e["category"], []).append(e)

    ordered_cats = list(_CORE_NEWS_CATEGORIES) + [
        c for c in sorted(cat_events.keys()) if c not in _CORE_NEWS_CATEGORIES
    ]
    by_category: list[dict[str, Any]] = []
    for cat in ordered_cats:
        evs = cat_events.get(cat, [])
        # Deduplicate trades by ticket inside each category (no double-count on same-minute releases)
        dedup_trades: dict[int, ClosedTradeRecord] = {}
        traded_ev_count = 0
        for e in evs:
            tr_list = event_trade_map.get(e["event_id"], [])
            if tr_list:
                traded_ev_count += 1
            for t in tr_list:
                dedup_trades[t.ticket] = t
        unique_list = list(dedup_trades.values())
        st = compute_trade_stats(unique_list)
        buy_tr = [t for t in unique_list if str(t.side).upper() == "BUY"]
        sell_tr = [t for t in unique_list if str(t.side).upper() == "SELL"]
        meta = NEWS_CATEGORY_META.get(cat, {"label": cat, "short": cat})
        by_category.append(
            {
                "category": cat,
                "short": meta["short"],
                "label": meta["label"],
                "events_count": len(evs),
                "traded_events_count": traded_ev_count,
                "trades": st["total_trades"],
                "wins": st["wins"],
                "losses": st["losses"],
                "win_rate_pct": st["win_rate_pct"],
                "profit_factor": st["profit_factor"],
                "net_pnl": st["net_pnl"],
                "avg_pnl": round(st["net_pnl"] / st["total_trades"], 2) if st["total_trades"] > 0 else 0.0,
                "buy_count": len(buy_tr),
                "sell_count": len(sell_tr),
                "buy_pnl": round(sum(t.net_pnl for t in buy_tr), 2),
                "sell_pnl": round(sum(t.net_pnl for t in sell_tr), 2),
            }
        )

    # Filtered events & overall summary (deduplicated by ticket)
    filtered_events = (
        enriched_all
        if cat_filter == "ALL"
        else [e for e in enriched_all if e["category"] == cat_filter]
    )
    overall_dedup: dict[int, ClosedTradeRecord] = {}
    traded_events_total = 0
    for e in filtered_events:
        tr_list = event_trade_map.get(e["event_id"], [])
        if tr_list:
            traded_events_total += 1
        for t in tr_list:
            overall_dedup[t.ticket] = t

    overall_trades = list(overall_dedup.values())
    overall_stats = compute_trade_stats(overall_trades)
    overall_buy = [t for t in overall_trades if str(t.side).upper() == "BUY"]
    overall_sell = [t for t in overall_trades if str(t.side).upper() == "SELL"]

    traded_cats = [c for c in by_category if c["trades"] > 0]
    best_cat = max(traded_cats, key=lambda c: c["net_pnl"])["category"] if traded_cats else "-"
    worst_cat = min(traded_cats, key=lambda c: c["net_pnl"])["category"] if traded_cats else "-"

    # Monthly Calendar grid for the selected month (YYYY-MM)
    first_weekday = month_start_local.weekday()  # 0=Mon..6=Sun
    cal_days: dict[str, dict[str, Any]] = {}
    day_tickets: dict[str, dict[int, ClosedTradeRecord]] = {}

    for e in filtered_events:
        if not e["in_selected_month"]:
            continue
        dk = e["date_local"]
        entry = cal_days.setdefault(
            dk,
            {
                "date": dk,
                "day": int(dk.split("-")[2]),
                "events_count": 0,
                "categories": [],
                "titles": [],
                "has_actual": False,
                "has_pending": False,
            },
        )
        entry["events_count"] += 1
        if e["category"] not in entry["categories"]:
            entry["categories"].append(e["category"])
        if len(entry["titles"]) < 4:
            entry["titles"].append(e["title"])
        if e["actual"]:
            entry["has_actual"] = True
        else:
            entry["has_pending"] = True

        dt_map = day_tickets.setdefault(dk, {})
        for t in event_trade_map.get(e["event_id"], []):
            dt_map[t.ticket] = t

    for dk, entry in cal_days.items():
        d_trades = list(day_tickets.get(dk, {}).values())
        ds = compute_trade_stats(d_trades)
        entry["trades"] = ds["total_trades"]
        entry["wins"] = ds["wins"]
        entry["losses"] = ds["losses"]
        entry["net_pnl"] = ds["net_pnl"]
        entry["win_rate_pct"] = ds["win_rate_pct"]

    return {
        "month": f"{year:04d}-{month:02d}",
        "year": year,
        "month_num": month,
        "month_label": f"{MONTH_NAMES_ID[month - 1]} {year}",
        "range_months": rm,
        "range_label": (
            f"{MONTH_NAMES_ID[month - 1]} {year}"
            if rm == 1
            else f"{MONTH_NAMES_ID[start_m - 1]} {start_y} - {MONTH_NAMES_ID[month - 1]} {year} ({rm} Bln)"
        ),
        "category_filter": cat_filter,
        "window_minutes": win_min,
        "pre_window_minutes": pre_min,
        "generated_at_utc": now.isoformat(),
        "summary": {
            "total_events": len(filtered_events),
            "traded_events": traded_events_total,
            "total_trades": overall_stats["total_trades"],
            "wins": overall_stats["wins"],
            "losses": overall_stats["losses"],
            "breakeven": overall_stats["breakeven"],
            "win_rate_pct": overall_stats["win_rate_pct"],
            "profit_factor": overall_stats["profit_factor"],
            "net_pnl": overall_stats["net_pnl"],
            "gross_profit": overall_stats["gross_profit"],
            "gross_loss": overall_stats["gross_loss"],
            "avg_win": overall_stats["avg_win"],
            "avg_loss": overall_stats["avg_loss"],
            "buy_count": len(overall_buy),
            "sell_count": len(overall_sell),
            "buy_pnl": round(sum(t.net_pnl for t in overall_buy), 2),
            "sell_pnl": round(sum(t.net_pnl for t in overall_sell), 2),
            "best_category": best_cat,
            "worst_category": worst_cat,
        },
        "by_category": by_category,
        "calendar": {
            "month": f"{year:04d}-{month:02d}",
            "month_label": f"{MONTH_NAMES_ID[month - 1]} {year}",
            "first_weekday": first_weekday,
            "days_in_month": days_in_month,
            "days": cal_days,
        },
        "events": filtered_events,
    }
