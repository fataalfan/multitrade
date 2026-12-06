"""Agent 4: Real-Time PnL & Portfolio Performance Auditor Agent."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

from analytics import _to_local, compute_trade_stats
from config import Settings
from models import PnLSnapshot
from mt5_bridge import MT5Bridge
from storage import BotStorage


class PnLAuditorAgent:
    """Computes real-time realized/floating PnL, drawdown, win rate, and profit factor from MT5."""

    def __init__(self, mt5_bridge: MT5Bridge, storage: BotStorage) -> None:
        self.mt5 = mt5_bridge
        self.storage = storage
        self.settings: Settings = getattr(mt5_bridge, "settings", Settings())

    def run(self, days: int = 30) -> PnLSnapshot:
        now_utc = datetime.now(timezone.utc)
        tz_offset = self.settings.account_tz_offset_hours
        today_local = (now_utc + timedelta(hours=tz_offset)).strftime("%Y-%m-%d")

        acc = self.mt5.get_account_info()
        acc_login = int(acc["login"]) if acc.get("login") is not None else None
        currency = str(acc.get("currency") or "USD")
        open_positions = self.mt5.get_open_positions(magic_only=False)
        closed_trades = self.mt5.get_closed_trades(
            days=days, magic_only=False, all_symbols=True
        )

        floating_pnl = round(sum(p["profit"] + p["swap"] for p in open_positions), 2)
        daily_realized = round(
            sum(
                t.net_pnl
                for t in closed_trades
                if _to_local(t.time_utc, tz_offset).strftime("%Y-%m-%d") == today_local
            ),
            2,
        )
        daily_total = round(daily_realized + floating_pnl, 2)

        equity = float(acc["equity"])
        start_equity = self.storage.get_or_set_daily_start_equity(
            today_local, equity, account_login=acc_login
        )
        if start_equity > 0 and daily_total < 0:
            daily_dd_pct = round(abs(daily_total) / start_equity * 100.0, 2)
        else:
            daily_dd_pct = 0.0

        stats = compute_trade_stats(closed_trades)

        snapshot = PnLSnapshot(
            timestamp_utc=now_utc.isoformat(),
            account_login=acc_login,
            currency=currency,
            balance=round(float(acc["balance"]), 2),
            equity=round(equity, 2),
            margin_free=round(float(acc["margin_free"]), 2),
            floating_pnl=floating_pnl,
            daily_realized_pnl=daily_realized,
            daily_total_pnl=daily_total,
            daily_drawdown_pct=daily_dd_pct,
            open_positions_count=len(open_positions),
            total_closed_trades=stats["total_trades"],
            win_rate_pct=stats["win_rate_pct"],
            profit_factor=stats["profit_factor"],
            avg_win_usd=stats["avg_win"],
            avg_loss_usd=stats["avg_loss"],
            recent_trades=closed_trades[:30],
        )
        self.storage.save_pnl_snapshot(snapshot)
        return snapshot
