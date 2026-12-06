"""Analytical Layer (pure analysis, zero order execution) for the 5-State FSM."""

from __future__ import annotations

from collections import deque
from typing import Optional

from aggressive_fsm.config import FSMConfig
from aggressive_fsm.models import EntrySignal, OpenPositionState, TickEvent


class AnalyticalLayer:
    """Computes sub-second price velocity, volume surge, spread guard, RAM trailing, and micro-reversals."""

    def __init__(self, cfg: FSMConfig) -> None:
        self.cfg = cfg
        self._window_ticks: deque[TickEvent] = deque()
        self._baseline_ticks: deque[TickEvent] = deque()
        self._prev_bid: Optional[float] = None
        self._consecutive_upticks: int = 0
        self._recent_buy_pressure: deque[bool] = deque(maxlen=max(cfg.reversal_ticks + 2, 5))

    def reset_tracking(self) -> None:
        """Reset micro-reversal counters when exiting or entering a fresh position."""
        self._prev_bid = None
        self._consecutive_upticks = 0
        self._recent_buy_pressure.clear()

    def ingest_tick_scanning(self, tick: TickEvent) -> Optional[EntrySignal]:
        """Evaluate SCANNING conditions: Spread Guard + Price Velocity Drop + Volume Surge."""
        self._window_ticks.append(tick)
        self._baseline_ticks.append(tick)

        cutoff_win = tick.timestamp_ms - self.cfg.velocity_window_ms
        while self._window_ticks and self._window_ticks[0].timestamp_ms < cutoff_win:
            self._window_ticks.popleft()

        cutoff_base = tick.timestamp_ms - max(self.cfg.velocity_window_ms * 10, 5000)
        while self._baseline_ticks and self._baseline_ticks[0].timestamp_ms < cutoff_base:
            self._baseline_ticks.popleft()

        # 1. Spread Guard
        if tick.spread > self.cfg.max_spread:
            return None

        if len(self._window_ticks) < 2:
            return None

        # 2. Price Velocity Drop within short window (200ms - 1000ms)
        high_in_window = max(t.bid for t in self._window_ticks)
        price_drop = high_in_window - tick.bid
        if price_drop < self.cfg.velocity_threshold:
            return None

        # 3. Tick Volume Surge
        win_vol = sum(max(t.volume, 1.0) for t in self._window_ticks)
        if win_vol < self.cfg.min_tick_volume_window:
            return None

        base_vol_total = sum(max(t.volume, 1.0) for t in self._baseline_ticks)
        window_count_in_base = max(1.0, 10.0)
        avg_win_vol = base_vol_total / window_count_in_base
        if avg_win_vol > 0 and win_vol < avg_win_vol * self.cfg.volume_surge_multiplier:
            return None

        return EntrySignal(
            side="SELL",
            trigger_price=tick.bid,
            spread=tick.spread,
            price_drop=round(price_drop, 5),
            window_volume=win_vol,
            baseline_volume=round(avg_win_vol, 2),
            timestamp_ms=tick.timestamp_ms,
        )

    def update_tracking(
        self, pos: OpenPositionState, tick: TickEvent
    ) -> tuple[OpenPositionState, Optional[str]]:
        """Update lowest_price + RAM trailing_stop_price and check Micro-Reversal / Trailing exit."""
        # Track lowest_price in RAM and ratchet trailing_stop_price downward
        new_lowest = min(pos.lowest_price, tick.bid)
        new_trail = round(new_lowest + self.cfg.trailing_distance, 5)
        if new_trail < pos.trailing_stop_price:
            pos = OpenPositionState(
                position_id=pos.position_id,
                sl_order_id=pos.sl_order_id,
                requested_price=pos.requested_price,
                entry_price=pos.entry_price,
                volume=pos.volume,
                hard_sl_price=pos.hard_sl_price,
                lowest_price=new_lowest,
                trailing_stop_price=new_trail,
                opened_at_ms=pos.opened_at_ms,
                entry_exec_ms=pos.entry_exec_ms,
                slippage=pos.slippage,
            )

        # Check consecutive upticks + dominant buy pressure (seed baseline from entry_price on 1st tick)
        ref_prev = pos.entry_price if self._prev_bid is None else self._prev_bid
        if tick.bid > ref_prev:
            self._consecutive_upticks += 1
            self._recent_buy_pressure.append(tick.side in ("BUY", "UNKNOWN"))
        elif tick.bid < ref_prev:
            self._consecutive_upticks = 0
            self._recent_buy_pressure.append(False)
        self._prev_bid = tick.bid

        # Exit Condition 1: Price bounces up to or above RAM trailing_stop_price
        # Use ask (realistic BUY-to-close price) or bid depending on tick; ask >= trailing_stop protects cleanly
        if tick.bid >= pos.trailing_stop_price:
            return pos, f"TRAILING_STOP_HIT (bid={tick.bid:.2f} >= trail={pos.trailing_stop_price:.2f})"

        # Exit Condition 2: Micro-Reversal (N consecutive upticks with dominant buy ticks)
        if self._consecutive_upticks >= self.cfg.reversal_ticks:
            buy_count = sum(1 for b in self._recent_buy_pressure if b)
            if buy_count >= max(1, (len(self._recent_buy_pressure) + 1) // 2):
                return (
                    pos,
                    f"MICRO_REVERSAL ({self._consecutive_upticks} upticks, buy_pressure={buy_count}/{len(self._recent_buy_pressure)})",
                )

        return pos, None
