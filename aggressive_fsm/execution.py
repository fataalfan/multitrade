"""Execution Layer (async Market/IOC SELL + server Hard SL + instant close & SL cancel)."""

from __future__ import annotations

import asyncio
import time
from abc import ABC, abstractmethod
from typing import Optional

from aggressive_fsm.config import FSMConfig
from aggressive_fsm.models import CloseReport, EntrySignal, OpenPositionState
from config import Settings
from mt5_bridge import MT5Bridge


class ExecutionAdapter(ABC):
    """Abstract async execution interface separating order routing from FSM/analysis."""

    @abstractmethod
    async def open_sell_with_hard_sl(
        self, signal: EntrySignal
    ) -> OpenPositionState:
        """Send async SELL Market/IOC order and attach emergency server-side Hard SL."""

    @abstractmethod
    async def close_position_and_cancel_sl(
        self, pos: OpenPositionState, current_ask: float, reason: str
    ) -> CloseReport:
        """Force-close position with BUY Market and cancel any remaining server SL order."""


class PaperExecutionAdapter(ExecutionAdapter):
    """In-memory deterministic adapter for safe testing without touching real/demo brokers."""

    def __init__(self, cfg: FSMConfig) -> None:
        self.cfg = cfg
        self._counter = 1000

    async def open_sell_with_hard_sl(self, signal: EntrySignal) -> OpenPositionState:
        t0 = time.perf_counter()
        await asyncio.sleep(0)
        self._counter += 1
        pos_id = f"PAPER_POS_{self._counter}"
        sl_id = f"PAPER_SL_{self._counter}"
        entry_px = signal.trigger_price
        hard_sl = round(entry_px + self.cfg.hard_sl_distance, 5)
        trail = round(entry_px + self.cfg.trailing_distance, 5)
        exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return OpenPositionState(
            position_id=pos_id,
            sl_order_id=sl_id,
            requested_price=signal.trigger_price,
            entry_price=entry_px,
            volume=self.cfg.order_volume,
            hard_sl_price=hard_sl,
            lowest_price=entry_px,
            trailing_stop_price=trail,
            opened_at_ms=int(time.time() * 1000),
            entry_exec_ms=exec_ms,
            slippage=0.0,
        )

    async def close_position_and_cancel_sl(
        self, pos: OpenPositionState, current_ask: float, reason: str
    ) -> CloseReport:
        t0 = time.perf_counter()
        await asyncio.sleep(0)
        exit_px = current_ask
        pnl = round((pos.entry_price - exit_px) * pos.volume * 100.0, 2)
        exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return CloseReport(
            position_id=pos.position_id,
            entry_price=pos.entry_price,
            exit_price=exit_px,
            volume=pos.volume,
            pnl_usd=pnl,
            slippage=0.0,
            exit_exec_ms=exec_ms,
            exit_reason=reason,
        )


class MT5ExecutionAdapter(ExecutionAdapter):
    """MetaTrader 5 async executor (wraps blocking IPC calls in asyncio.to_thread)."""

    def __init__(self, cfg: FSMConfig, settings: Optional[Settings] = None) -> None:
        self.cfg = cfg
        self.settings = settings or Settings()
        self.bridge = MT5Bridge(self.settings)
        self._connected = False

    def _ensure_connected(self) -> None:
        if not self._connected:
            self.bridge.connect()
            self._connected = True

    def _open_sync(self, signal: EntrySignal) -> OpenPositionState:
        self._ensure_connected()
        t0 = time.perf_counter()
        spec = self.bridge.get_symbol_spec()
        tick = self.bridge.get_tick(spec)
        requested = float(tick["bid"])
        hard_sl = round(requested + self.cfg.hard_sl_distance, spec.digits)
        tp = 0.0  # Exit managed dynamically in RAM trailing / micro-reversal

        if self.cfg.dry_run or self.settings.dry_run:
            exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            return OpenPositionState(
                position_id=f"DRY_MT5_{int(time.time() * 1000)}",
                sl_order_id="ATTACHED_SERVER_SL",
                requested_price=requested,
                entry_price=requested,
                volume=self.cfg.order_volume,
                hard_sl_price=hard_sl,
                lowest_price=requested,
                trailing_stop_price=round(requested + self.cfg.trailing_distance, spec.digits),
                opened_at_ms=int(time.time() * 1000),
                entry_exec_ms=exec_ms,
                slippage=0.0,
            )

        cli = self.bridge.client
        term = cli.terminal_info()
        if term is not None and not term.trade_allowed:
            raise RuntimeError("Algo Trading belum diaktifkan di terminal MT5!")

        filling = cli.ORDER_FILLING_IOC if self.cfg.order_type == "IOC_LIMIT" else spec.filling_mode
        request = {
            "action": cli.TRADE_ACTION_DEAL,
            "symbol": self.bridge.symbol,
            "volume": float(self.cfg.order_volume),
            "type": cli.ORDER_TYPE_SELL,
            "price": requested,
            "sl": hard_sl,
            "tp": tp,
            "deviation": 25,
            "magic": self.settings.mt5_magic,
            "comment": "FSM_AGGR_SELL",
            "type_time": cli.ORDER_TIME_GTC,
            "type_filling": filling,
        }
        result = cli.order_send(request)
        if result is None or result.retcode != cli.TRADE_RETCODE_DONE:
            code, msg = cli.last_error()
            ret = getattr(result, "retcode", None)
            raise RuntimeError(f"MT5 SELL gagal (ret={ret}, err={code}:{msg})")

        filled_px = float(result.price) if result.price else requested
        slippage = round(requested - filled_px, spec.digits)
        exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # Resolve open position ticket associated with order
        pos_ticket = str(result.order)
        positions = self.bridge.get_open_positions(magic_only=True)
        if positions:
            pos_ticket = str(positions[-1]["ticket"])

        return OpenPositionState(
            position_id=pos_ticket,
            sl_order_id="ATTACHED_SERVER_SL",
            requested_price=requested,
            entry_price=filled_px,
            volume=float(self.cfg.order_volume),
            hard_sl_price=hard_sl,
            lowest_price=filled_px,
            trailing_stop_price=round(filled_px + self.cfg.trailing_distance, spec.digits),
            opened_at_ms=int(time.time() * 1000),
            entry_exec_ms=exec_ms,
            slippage=slippage,
        )

    def _close_sync(
        self, pos: OpenPositionState, current_ask: float, reason: str
    ) -> CloseReport:
        self._ensure_connected()
        t0 = time.perf_counter()
        if pos.position_id.startswith("DRY_MT5_"):
            exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            pnl = round((pos.entry_price - current_ask) * pos.volume * 100.0, 2)
            return CloseReport(
                position_id=pos.position_id,
                entry_price=pos.entry_price,
                exit_price=current_ask,
                volume=pos.volume,
                pnl_usd=pnl,
                slippage=0.0,
                exit_exec_ms=exec_ms,
                exit_reason=reason,
            )

        res = self.bridge.close_position(int(pos.position_id))
        if not res.executed:
            raise RuntimeError(f"MT5 close posisi #{pos.position_id} gagal: {res.comment}")
        exit_px = float(res.price or current_ask)
        slippage = round(exit_px - current_ask, 5)
        exec_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        deals = self.bridge.get_closed_trades(days=1, magic_only=True)
        matched = deals[0] if deals else None
        pnl_val = matched.net_pnl if matched else round((pos.entry_price - exit_px) * pos.volume * 100.0, 2)

        return CloseReport(
            position_id=pos.position_id,
            entry_price=pos.entry_price,
            exit_price=exit_px,
            volume=pos.volume,
            pnl_usd=pnl_val,
            slippage=slippage,
            exit_exec_ms=exec_ms,
            exit_reason=reason,
        )

    async def open_sell_with_hard_sl(self, signal: EntrySignal) -> OpenPositionState:
        return await asyncio.to_thread(self._open_sync, signal)

    async def close_position_and_cancel_sl(
        self, pos: OpenPositionState, current_ask: float, reason: str
    ) -> CloseReport:
        return await asyncio.to_thread(self._close_sync, pos, current_ask, reason)

    def shutdown(self) -> None:
        if self._connected:
            self.bridge.shutdown()
            self._connected = False
