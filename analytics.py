"""Shared real-time PnL statistics, Daily/Weekly/Monthly recaps, and Monthly Calendar builder."""

from __future__ import annotations

import calendar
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
