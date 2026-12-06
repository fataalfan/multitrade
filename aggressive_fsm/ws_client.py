"""Resilient WebSocket tick stream client with exponential backoff auto-reconnect."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Awaitable, Callable

import websockets

from aggressive_fsm.config import FSMConfig
from aggressive_fsm.models import TickEvent

logger = logging.getLogger("xauusd_bot.fsm.ws")


def parse_tick_message(raw_msg: str, default_symbol: str) -> TickEvent:
    """Normalize JSON tick payload (supports MT5 stream or generic exchange WS formats)."""
    data = json.loads(raw_msg)
    # Handle nested Binance/Bybit style {"data": {...}} if present
    if "data" in data and isinstance(data["data"], dict):
        data = data["data"]

    bid = float(data.get("bid") or data.get("b") or data.get("last") or data.get("p") or 0.0)
    ask = float(data.get("ask") or data.get("a") or bid)
    last_px = float(data.get("last") or data.get("p") or bid)
    vol = float(data.get("volume") or data.get("q") or data.get("v") or 1.0)
    ts_ms = int(data.get("timestamp_ms") or data.get("E") or data.get("T") or time.time() * 1000)

    raw_side = str(data.get("side", "UNKNOWN")).upper()
    if raw_side not in {"BUY", "SELL"}:
        # Binance isBuyerMaker: True means seller-initiated market order
        if "m" in data:
            raw_side = "SELL" if bool(data["m"]) else "BUY"
        else:
            raw_side = "UNKNOWN"

    return TickEvent(
        symbol=str(data.get("symbol") or data.get("s") or default_symbol),
        bid=bid,
        ask=ask,
        last_price=last_px,
        volume=vol,
        side=raw_side,  # type: ignore[arg-type]
        timestamp_ms=ts_ms,
    )


class TickWebSocketClient:
    """Consumes real-time WebSocket ticks with automatic reconnect and clean shutdown."""

    def __init__(self, cfg: FSMConfig) -> None:
        self.cfg = cfg

    async def stream(
        self,
        on_tick: Callable[[TickEvent], Awaitable[None]],
        stop_event: asyncio.Event,
    ) -> None:
        backoff = self.cfg.ws_reconnect_base_delay
        while not stop_event.is_set():
            try:
                logger.info("[FSM-WS] Menghubungkan WebSocket ke %s ...", self.cfg.ws_tick_url)
                async with websockets.connect(
                    self.cfg.ws_tick_url,
                    ping_interval=20,
                    ping_timeout=10,
                    close_timeout=5,
                ) as ws:
                    logger.info("[FSM-WS] WebSocket terhubung!")
                    backoff = self.cfg.ws_reconnect_base_delay
                    async for raw in ws:
                        if stop_event.is_set():
                            break
                        try:
                            tick = parse_tick_message(str(raw), self.cfg.symbol)
                            if tick.bid > 0 and tick.ask > 0:
                                await on_tick(tick)
                        except Exception:
                            logger.exception("[FSM-WS] Gagal memproses payload tick")
            except asyncio.CancelledError:
                break
            except Exception as exc:
                if stop_event.is_set():
                    break
                logger.warning(
                    "[FSM-WS] Koneksi terputus (%s). Reconnect dalam %.1fs ...",
                    exc,
                    backoff,
                )
                try:
                    await asyncio.wait_for(stop_event.wait(), timeout=backoff)
                except asyncio.TimeoutError:
                    pass
                backoff = min(backoff * 2.0, self.cfg.ws_reconnect_max_delay)
