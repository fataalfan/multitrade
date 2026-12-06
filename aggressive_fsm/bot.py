"""5-State Finite State Machine Orchestrator (SCANNING -> ENTERING -> TRACKING -> EXITING -> COOLDOWN)."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from typing import Any, Callable, Optional

from aggressive_fsm.analytical import AnalyticalLayer
from aggressive_fsm.config import FSMConfig
from aggressive_fsm.execution import ExecutionAdapter
from aggressive_fsm.models import BotState, CloseReport, OpenPositionState, TickEvent

logger = logging.getLogger("xauusd_bot.fsm")


class AggressiveScalpingFSM:
    """Strict 5-state finite state machine with lock protection against duplicate orders."""

    def __init__(
        self,
        cfg: FSMConfig,
        analytical: AnalyticalLayer,
        execution: ExecutionAdapter,
        on_state_change: Optional[Callable[[dict[str, Any]], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.analytical = analytical
        self.execution = execution
        self.on_state_change = on_state_change

        self.state: BotState = BotState.SCANNING
        self.position: Optional[OpenPositionState] = None
        self.cooldown_until_monotonic: float = 0.0
        self.last_report: Optional[CloseReport] = None
        self.total_trades: int = 0
        self.total_pnl: float = 0.0

        self._lock = asyncio.Lock()

    def snapshot(self) -> dict[str, Any]:
        return {
            "state": self.state.value,
            "symbol": self.cfg.symbol,
            "backend": self.cfg.execution_backend,
            "total_trades": self.total_trades,
            "total_pnl": round(self.total_pnl, 2),
            "position": (
                {
                    "position_id": self.position.position_id,
                    "entry_price": self.position.entry_price,
                    "lowest_price": self.position.lowest_price,
                    "trailing_stop_price": self.position.trailing_stop_price,
                    "hard_sl_price": self.position.hard_sl_price,
                    "volume": self.position.volume,
                    "entry_exec_ms": self.position.entry_exec_ms,
                    "slippage": self.position.slippage,
                }
                if self.position
                else None
            ),
            "last_report": (
                {
                    "position_id": self.last_report.position_id,
                    "pnl_usd": self.last_report.pnl_usd,
                    "slippage": self.last_report.slippage,
                    "exit_exec_ms": self.last_report.exit_exec_ms,
                    "exit_reason": self.last_report.exit_reason,
                }
                if self.last_report
                else None
            ),
            "updated_at_ms": int(time.time() * 1000),
        }

    def _emit_state(self) -> None:
        if self.on_state_change is not None:
            try:
                self.on_state_change(self.snapshot())
            except Exception:
                logger.exception("[FSM] Gagal menyimpan telemetry state")

    def _set_state(self, next_state: BotState) -> None:
        if self.state != next_state:
            logger.info("[FSM] %s -> %s", self.state.value, next_state.value)
            self.state = next_state
            self._emit_state()

    async def handle_tick(self, tick: TickEvent) -> None:
        """Process a single WebSocket tick strictly according to the active FSM state."""
        # Non-blocking fast check if already entering/exiting under lock
        if self._lock.locked():
            return

        async with self._lock:
            now_mono = time.monotonic()

            if self.state == BotState.COOLDOWN:
                if now_mono >= self.cooldown_until_monotonic:
                    self.analytical.reset_tracking()
                    self._set_state(BotState.SCANNING)
                return

            if self.state == BotState.SCANNING:
                signal = self.analytical.ingest_tick_scanning(tick)
                if signal is None:
                    return

                # Transition SCANNING -> ENTERING
                self._set_state(BotState.ENTERING)
                try:
                    pos = await self.execution.open_sell_with_hard_sl(signal)
                    self.position = pos
                    self.analytical.reset_tracking()
                    logger.info(
                        "[FSM:ENTERING] SELL dibuka #%s @ %.2f (HardSL=%.2f, slip=%.4f, exec=%.2fms, drop=%.3f)",
                        pos.position_id,
                        pos.entry_price,
                        pos.hard_sl_price,
                        pos.slippage,
                        pos.entry_exec_ms,
                        signal.price_drop,
                    )
                    self._set_state(BotState.TRACKING)
                except Exception as exc:
                    logger.error("[FSM:ENTERING] Gagal kirim order SELL: %s", exc)
                    self.position = None
                    self.cooldown_until_monotonic = time.monotonic() + self.cfg.cooldown_seconds
                    self._set_state(BotState.COOLDOWN)
                return

            if self.state == BotState.TRACKING:
                if self.position is None:
                    self._set_state(BotState.SCANNING)
                    return

                updated_pos, exit_reason = self.analytical.update_tracking(self.position, tick)
                if updated_pos.lowest_price < self.position.lowest_price:
                    self.position = updated_pos
                    self._emit_state()
                else:
                    self.position = updated_pos

                if exit_reason is None:
                    return

                # Transition TRACKING -> EXITING
                self._set_state(BotState.EXITING)
                try:
                    report = await self.execution.close_position_and_cancel_sl(
                        self.position, tick.ask, exit_reason
                    )
                    self.last_report = report
                    self.total_trades += 1
                    self.total_pnl += report.pnl_usd
                    logger.info(
                        "[FSM:EXITING] Posisi #%s CLOSED | PnL=$%.2f | slip=%.4f | exec=%.2fms | %s",
                        report.position_id,
                        report.pnl_usd,
                        report.slippage,
                        report.exit_exec_ms,
                        report.exit_reason,
                    )
                except Exception as exc:
                    logger.error("[FSM:EXITING] Error saat close posisi: %s", exc)
                finally:
                    self.position = None
                    self.cooldown_until_monotonic = time.monotonic() + self.cfg.cooldown_seconds
                    self._set_state(BotState.COOLDOWN)
                    self._schedule_cooldown_reset()

    def _schedule_cooldown_reset(self) -> None:
        try:
            loop = asyncio.get_running_loop()
            loop.create_task(self._cooldown_timer())
        except RuntimeError:
            pass

    async def _cooldown_timer(self) -> None:
        await asyncio.sleep(max(0.05, self.cfg.cooldown_seconds))
        async with self._lock:
            if self.state == BotState.COOLDOWN and time.monotonic() >= self.cooldown_until_monotonic:
                self.analytical.reset_tracking()
                self._set_state(BotState.SCANNING)
