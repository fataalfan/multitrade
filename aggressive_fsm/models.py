"""Shared state enum, tick event, and execution result types for the FSM bot."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Literal, Optional


class BotState(str, Enum):
    SCANNING = "SCANNING"
    ENTERING = "ENTERING"
    TRACKING = "TRACKING"
    EXITING = "EXITING"
    COOLDOWN = "COOLDOWN"


@dataclass(frozen=True)
class TickEvent:
    """Normalized real-time tick payload received from WebSocket."""

    symbol: str
    bid: float
    ask: float
    last_price: float
    volume: float
    side: Literal["BUY", "SELL", "UNKNOWN"]
    timestamp_ms: int

    @property
    def spread(self) -> float:
        return round(self.ask - self.bid, 6)


@dataclass(frozen=True)
class EntrySignal:
    """Signal emitted by Analytical Layer when velocity + volume + spread pass."""

    side: Literal["SELL"]
    trigger_price: float
    spread: float
    price_drop: float
    window_volume: float
    baseline_volume: float
    timestamp_ms: int


@dataclass(frozen=True)
class OpenPositionState:
    """In-memory RAM tracking state for the currently active SELL position."""

    position_id: str
    sl_order_id: Optional[str]
    requested_price: float
    entry_price: float
    volume: float
    hard_sl_price: float
    lowest_price: float
    trailing_stop_price: float
    opened_at_ms: int
    entry_exec_ms: float
    slippage: float


@dataclass(frozen=True)
class CloseReport:
    """Execution telemetry recorded during EXITING."""

    position_id: str
    entry_price: float
    exit_price: float
    volume: float
    pnl_usd: float
    slippage: float
    exit_exec_ms: float
    exit_reason: str
