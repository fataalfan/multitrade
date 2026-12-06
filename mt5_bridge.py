"""MetaTrader 5 bridge for market data, account state, PnL history, and safe execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import time
from typing import Any, Optional

from config import Settings
from indicators import summarize_candles
from models import ClosedTradeRecord, ExecutionResult, MarketSnapshot

try:
    import MetaTrader5 as mt5
except ImportError:  # Allows running tests or inspecting code without MT5 installed
    mt5 = None  # type: ignore[assignment]


@dataclass(frozen=True)
class SymbolSpec:
    """Broker-specific specification required for exact lot & price rounding."""

    name: str
    digits: int
    point: float
    trade_tick_size: float
    trade_tick_value: float
    volume_min: float
    volume_max: float
    volume_step: float
    filling_mode: int
    trade_stops_level: int = 0


class MT5Bridge:
    """Encapsulates all communication with the local MetaTrader 5 terminal."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._connected = False
        self._resolved_symbol: Optional[str] = None
        self._broker_offset_sec: Optional[int] = None
        self._broker_offset_checked_at: float = 0.0

    def get_broker_utc_offset_seconds(self) -> int:
        """Auto-detect broker server timezone offset vs UTC (rounded to 30m)."""
        now_mono = time.monotonic()
        if self._broker_offset_sec is not None and (now_mono - self._broker_offset_checked_at) < 60.0:
            return self._broker_offset_sec
        now_utc = datetime.now(timezone.utc)
        is_weekend_closed = (
            now_utc.weekday() == 5
            or (now_utc.weekday() == 4 and now_utc.hour >= 22)
            or (now_utc.weekday() == 6 and now_utc.hour < 22)
        )
        if is_weekend_closed:
            return self._broker_offset_sec if self._broker_offset_sec is not None else 7200
        try:
            tick = mt5.symbol_info_tick(self.symbol)
            if tick is not None and tick.time > 0:
                diff = float(tick.time) - time.time()
                if -43200 <= diff <= 50400:
                    offset = int(round(diff / 1800.0) * 1800)
                    self._broker_offset_sec = offset
                    self._broker_offset_checked_at = now_mono
                    return offset
        except Exception:
            pass
        return self._broker_offset_sec if self._broker_offset_sec is not None else 7200

    def connect(self) -> None:
        """Initialize connection to the local MT5 desktop terminal."""
        if mt5 is None:
            raise RuntimeError(
                "Package 'MetaTrader5' belum terinstall. Jalankan: pip install -r requirements.txt"
            )

        init_kwargs: dict[str, Any] = {}
        if self.settings.mt5_path:
            init_kwargs["path"] = self.settings.mt5_path
        if self.settings.mt5_login is not None:
            init_kwargs["login"] = self.settings.mt5_login
            init_kwargs["password"] = self.settings.mt5_password
            init_kwargs["server"] = self.settings.mt5_server

        if not mt5.initialize(**init_kwargs):
            code, msg = mt5.last_error()
            raise RuntimeError(f"Gagal initialize MT5 ({code}): {msg}")

        self._connected = True
        self._enforce_demo_guardrail()
        self._resolved_symbol = self._resolve_symbol(self.settings.mt5_symbol)

    def shutdown(self) -> None:
        if mt5 is not None and self._connected:
            mt5.shutdown()
            self._connected = False

    def _enforce_demo_guardrail(self) -> None:
        acc = mt5.account_info()
        if acc is None:
            raise RuntimeError("MT5 belum login ke akun trading.")
        if self.settings.demo_only and acc.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise PermissionError(
                f"DEMO_ONLY=true aktif, tetapi akun #{acc.login} bukan akun DEMO "
                f"(trade_mode={acc.trade_mode}). Eksekusi diblokir demi keamanan."
            )

    def _resolve_symbol(self, preferred: str) -> str:
        info = mt5.symbol_info(preferred)
        if info is not None:
            if not info.visible:
                mt5.symbol_select(preferred, True)
            return preferred

        candidates = [
            s.name
            for s in (mt5.symbols_get() or [])
            if preferred.upper() in s.name.upper() or "GOLD" in s.name.upper()
        ]
        if not candidates:
            raise RuntimeError(f"Symbol '{preferred}' tidak ditemukan di Market Watch broker.")
        chosen = sorted(candidates, key=len)[0]
        mt5.symbol_select(chosen, True)
        return chosen

    @property
    def symbol(self) -> str:
        if not self._resolved_symbol:
            raise RuntimeError("MT5Bridge belum terkoneksi. Panggil connect() terlebih dahulu.")
        return self._resolved_symbol

    def get_account_info(self) -> dict[str, Any]:
        acc = mt5.account_info()
        if acc is None:
            raise RuntimeError("Gagal membaca account_info dari MT5.")
        term = mt5.terminal_info()
        return {
            "login": acc.login,
            "server": acc.server,
            "currency": acc.currency,
            "leverage": acc.leverage,
            "balance": float(acc.balance),
            "equity": float(acc.equity),
            "margin": float(acc.margin),
            "margin_free": float(acc.margin_free),
            "profit": float(acc.profit),
            "trade_mode": int(acc.trade_mode),
            "is_demo": acc.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
            "algo_trading_enabled": bool(term.trade_allowed) if term is not None else True,
        }

    def get_symbol_spec(self) -> SymbolSpec:
        info = mt5.symbol_info(self.symbol)
        if info is None:
            raise RuntimeError(f"Gagal membaca symbol_info untuk {self.symbol}")

        # Bitmask: 1 = FOK, 2 = IOC
        if info.filling_mode & 2:
            filling = mt5.ORDER_FILLING_IOC
        elif info.filling_mode & 1:
            filling = mt5.ORDER_FILLING_FOK
        else:
            filling = mt5.ORDER_FILLING_RETURN

        return SymbolSpec(
            name=info.name,
            digits=int(info.digits),
            point=float(info.point),
            trade_tick_size=float(info.trade_tick_size),
            trade_tick_value=float(info.trade_tick_value),
            volume_min=float(info.volume_min),
            volume_max=float(info.volume_max),
            volume_step=float(info.volume_step),
            filling_mode=filling,
            trade_stops_level=int(getattr(info, "trade_stops_level", 0) or 0),
        )

    def get_tick(self, spec: Optional[SymbolSpec] = None) -> dict[str, Any]:
        """Fast tick lookup for sub-second scalping loop."""
        s = spec or self.get_symbol_spec()
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            raise RuntimeError(f"Tick tidak tersedia untuk {self.symbol}")
        bid = round(float(tick.bid), s.digits)
        ask = round(float(tick.ask), s.digits)
        spread_points = int(round((ask - bid) / s.point))
        return {
            "bid": bid,
            "ask": ask,
            "spread_points": spread_points,
            "time_msc": int(getattr(tick, "time_msc", 0) or int(tick.time) * 1000),
        }

    def get_rates(self, timeframe: str, bars: int = 150) -> list[dict[str, float | int]]:
        """Fetch raw OHLCV dicts for one timeframe ('H4', 'H1', 'M15', 'M5', or 'M1')."""
        tf_map = {
            "H4": mt5.TIMEFRAME_H4,
            "H1": mt5.TIMEFRAME_H1,
            "M15": mt5.TIMEFRAME_M15,
            "M5": mt5.TIMEFRAME_M5,
            "M1": mt5.TIMEFRAME_M1,
        }
        tf_const = tf_map[timeframe.upper()]
        raw = mt5.copy_rates_from_pos(self.symbol, tf_const, 0, bars)
        if raw is None or len(raw) < 10:
            code, msg = mt5.last_error()
            got = 0 if raw is None else len(raw)
            raise RuntimeError(
                f"Data candle {self.symbol} {timeframe} tidak mencukupi (got={got}, err={code}:{msg})."
            )
        has_tick_vol = "tick_volume" in (raw.dtype.names or ())
        return [
            {
                "time": int(row["time"]),
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "tick_volume": int(row["tick_volume"]) if has_tick_vol else 1,
            }
            for row in raw
        ]

    def get_rates_range(
        self,
        timeframe: str,
        date_from_utc: datetime,
        date_to_utc: datetime,
    ) -> list[dict[str, float | int]]:
        """Fetch historical OHLCV dicts in a UTC window with timestamps normalized to UTC epoch."""
        tf_map = {
            "H4": mt5.TIMEFRAME_H4,
            "H1": mt5.TIMEFRAME_H1,
            "M15": mt5.TIMEFRAME_M15,
            "M5": mt5.TIMEFRAME_M5,
            "M1": mt5.TIMEFRAME_M1,
        }
        tf_const = tf_map[timeframe.upper()]
        df = date_from_utc if date_from_utc.tzinfo else date_from_utc.replace(tzinfo=timezone.utc)
        dt = date_to_utc if date_to_utc.tzinfo else date_to_utc.replace(tzinfo=timezone.utc)
        offset = self.get_broker_utc_offset_seconds()
        broker_from = df.astimezone(timezone.utc) + timedelta(seconds=offset)
        broker_to = dt.astimezone(timezone.utc) + timedelta(seconds=offset)
        raw = mt5.copy_rates_range(self.symbol, tf_const, broker_from, broker_to)
        if raw is None or len(raw) == 0:
            return []
        has_tick_vol = "tick_volume" in (raw.dtype.names or ())
        has_spread = "spread" in (raw.dtype.names or ())
        return [
            {
                "time": int(row["time"]) - offset,
                "open": float(row["open"]),
                "high": float(row["high"]),
                "low": float(row["low"]),
                "close": float(row["close"]),
                "tick_volume": int(row["tick_volume"]) if has_tick_vol else 1,
                "spread": int(row["spread"]) if has_spread else 0,
            }
            for row in raw
        ]

    def get_market_snapshot(self, bars: int = 240) -> MarketSnapshot:
        """Fetch H4, H1, M15, M5, M1 candles and live Bid/Ask for XAUUSD."""
        spec = self.get_symbol_spec()
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            raise RuntimeError(f"Gagal membaca tick terbaru untuk {self.symbol}")

        tf_map = {
            "H4": mt5.TIMEFRAME_H4,
            "H1": mt5.TIMEFRAME_H1,
            "M15": mt5.TIMEFRAME_M15,
            "M5": mt5.TIMEFRAME_M5,
            "M1": mt5.TIMEFRAME_M1,
        }
        summaries = {}
        for label, tf_const in tf_map.items():
            raw = mt5.copy_rates_from_pos(self.symbol, tf_const, 0, bars)
            if raw is None or len(raw) < 20:
                if label in ("H4", "M15"):
                    summaries[label] = None
                    continue
                raise RuntimeError(f"Data candle {self.symbol} {label} tidak mencukupi.")
            records = [
                {
                    "time": int(row["time"]),
                    "open": float(row["open"]),
                    "high": float(row["high"]),
                    "low": float(row["low"]),
                    "close": float(row["close"]),
                }
                for row in raw
            ]
            summaries[label] = summarize_candles(label, records, digits=spec.digits)  # type: ignore[arg-type]

        spread_points = int(round((tick.ask - tick.bid) / spec.point))
        return MarketSnapshot(
            symbol=self.symbol,
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            bid=round(float(tick.bid), spec.digits),
            ask=round(float(tick.ask), spec.digits),
            spread_points=spread_points,
            point=spec.point,
            digits=spec.digits,
            h4=summaries.get("H4"),
            h1=summaries["H1"],
            m15=summaries.get("M15"),
            m5=summaries["M5"],
            m1=summaries["M1"],
        )

    def get_open_positions(self, magic_only: bool = True) -> list[dict[str, Any]]:
        positions = mt5.positions_get(symbol=self.symbol) or []
        offset = self.get_broker_utc_offset_seconds()
        results = []
        for pos in positions:
            if magic_only and pos.magic != self.settings.mt5_magic:
                continue
            results.append(
                {
                    "ticket": int(pos.ticket),
                    "symbol": pos.symbol,
                    "type": "BUY" if pos.type == mt5.POSITION_TYPE_BUY else "SELL",
                    "volume": float(pos.volume),
                    "price_open": float(pos.price_open),
                    "price_current": float(getattr(pos, "price_current", pos.price_open)),
                    "sl": float(pos.sl),
                    "tp": float(pos.tp),
                    "profit": float(pos.profit),
                    "swap": float(pos.swap),
                    "magic": int(pos.magic),
                    "is_bot": int(pos.magic) == self.settings.mt5_magic,
                    "time_utc": datetime.fromtimestamp(int(pos.time) - offset, tz=timezone.utc).isoformat(),
                    "comment": pos.comment,
                }
            )
        return results

    def close_position(self, ticket: int) -> ExecutionResult:
        """Close an open MT5 position by ticket (enforces DEMO_ONLY guardrail)."""
        self._enforce_demo_guardrail()
        positions = mt5.positions_get(ticket=ticket) or []
        if not positions:
            raise ValueError(f"Posisi ticket #{ticket} tidak ditemukan di MT5.")
        pos = positions[0]
        spec = self.get_symbol_spec() if pos.symbol == self.symbol else None
        tick = mt5.symbol_info_tick(pos.symbol)
        if tick is None:
            raise RuntimeError(f"Tick tidak tersedia untuk {pos.symbol}.")

        is_buy_pos = pos.type == mt5.POSITION_TYPE_BUY
        close_type = mt5.ORDER_TYPE_SELL if is_buy_pos else mt5.ORDER_TYPE_BUY
        price = float(tick.bid if is_buy_pos else tick.ask)
        filling = spec.filling_mode if spec else mt5.ORDER_FILLING_IOC

        term = mt5.terminal_info()
        if term is not None and not term.trade_allowed:
            raise RuntimeError("Algo Trading belum diaktifkan di terminal MT5.")

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "volume": float(pos.volume),
            "type": close_type,
            "position": int(pos.ticket),
            "price": price,
            "deviation": 30,
            "magic": int(pos.magic),
            "comment": "WebUI_Close",
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling,
        }
        result = mt5.order_send(request)
        if result is None:
            code, msg = mt5.last_error()
            raise RuntimeError(f"Gagal close posisi #{ticket} ({code}): {msg}")

        ok = result.retcode == mt5.TRADE_RETCODE_DONE
        return ExecutionResult(
            executed=ok,
            dry_run=False,
            ticket=int(pos.ticket),
            symbol=pos.symbol,
            action="CLOSE_SELL" if is_buy_pos else "CLOSE_BUY",
            lot_size=float(pos.volume),
            price=float(result.price) if result.price else price,
            retcode=int(result.retcode),
            comment=str(result.comment),
        )

    def modify_position_sl_tp(
        self, ticket: int, stop_loss: Optional[float], take_profit: Optional[float]
    ) -> ExecutionResult:
        """Update SL/TP of an open MT5 position by ticket."""
        self._enforce_demo_guardrail()
        positions = mt5.positions_get(ticket=ticket) or []
        if not positions:
            raise ValueError(f"Posisi ticket #{ticket} tidak ditemukan di MT5.")
        pos = positions[0]
        info = mt5.symbol_info(pos.symbol)
        digits = int(info.digits) if info else 2

        new_sl = round(float(stop_loss), digits) if stop_loss is not None else float(pos.sl)
        new_tp = round(float(take_profit), digits) if take_profit is not None else float(pos.tp)

        request = {
            "action": mt5.TRADE_ACTION_SLTP,
            "symbol": pos.symbol,
            "position": int(pos.ticket),
            "sl": new_sl,
            "tp": new_tp,
        }
        result = mt5.order_send(request)
        if result is None:
            code, msg = mt5.last_error()
            raise RuntimeError(f"Gagal modify SL/TP #{ticket} ({code}): {msg}")

        ok = result.retcode == mt5.TRADE_RETCODE_DONE
        return ExecutionResult(
            executed=ok,
            dry_run=False,
            ticket=int(pos.ticket),
            symbol=pos.symbol,
            action="MODIFY_SLTP",
            lot_size=float(pos.volume),
            stop_loss=new_sl,
            take_profit=new_tp,
            retcode=int(result.retcode),
            comment=str(result.comment),
        )

    def get_closed_trades(
        self, days: int = 7, magic_only: bool = True, all_symbols: bool = False
    ) -> list[ClosedTradeRecord]:
        now = datetime.now(timezone.utc)
        start = now - timedelta(days=days)
        end = now + timedelta(days=2)  # Buffer for broker server clocks ahead of UTC
        offset = self.get_broker_utc_offset_seconds()
        deals = mt5.history_deals_get(start, end) or []
        records: list[ClosedTradeRecord] = []
        for deal in deals:
            if deal.entry not in (mt5.DEAL_ENTRY_OUT, mt5.DEAL_ENTRY_INOUT):
                continue
            if not all_symbols and self.symbol and deal.symbol != self.symbol:
                continue
            if magic_only and deal.magic != self.settings.mt5_magic:
                continue
            net = float(deal.profit) + float(deal.swap) + float(deal.commission)
            side = "BUY" if deal.type == mt5.DEAL_TYPE_BUY else "SELL"
            records.append(
                ClosedTradeRecord(
                    ticket=int(deal.ticket),
                    order_id=int(deal.order),
                    symbol=deal.symbol,
                    side=side,
                    volume=float(deal.volume),
                    price=float(deal.price),
                    profit=float(deal.profit),
                    swap=float(deal.swap),
                    commission=float(deal.commission),
                    net_pnl=round(net, 2),
                    time_utc=datetime.fromtimestamp(int(deal.time) - offset, tz=timezone.utc).isoformat(),
                    comment=deal.comment,
                )
            )
        return sorted(records, key=lambda r: r.time_utc, reverse=True)

    def send_market_order(
        self,
        action: str,
        lot_size: float,
        stop_loss: float,
        take_profit: float,
        comment: str = "XAU_Agent",
    ) -> ExecutionResult:
        """Send a BUY or SELL market order to MT5 (or simulate in DRY_RUN mode)."""
        self._enforce_demo_guardrail()
        spec = self.get_symbol_spec()
        tick = mt5.symbol_info_tick(self.symbol)
        if tick is None:
            raise RuntimeError("Tick tidak tersedia saat hendak eksekusi order.")

        is_buy = action.upper() == "BUY"
        order_type = mt5.ORDER_TYPE_BUY if is_buy else mt5.ORDER_TYPE_SELL
        price = round(float(tick.ask if is_buy else tick.bid), spec.digits)
        sl = round(float(stop_loss), spec.digits)
        tp = round(float(take_profit), spec.digits)

        if self.settings.dry_run:
            return ExecutionResult(
                executed=False,
                dry_run=True,
                symbol=self.symbol,
                action=action.upper(),
                lot_size=lot_size,
                price=price,
                stop_loss=sl,
                take_profit=tp,
                comment="DRY_RUN=true: Order disimulasikan tanpa dikirim ke broker.",
            )

        term = mt5.terminal_info()
        if term is not None and not term.trade_allowed:
            raise RuntimeError(
                "Algo Trading belum diaktifkan di terminal MT5! Klik tombol 'Algo Trading' di MT5."
            )

        request = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": float(lot_size),
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 25,
            "magic": self.settings.mt5_magic,
            "comment": comment[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": spec.filling_mode,
        }
        result = mt5.order_send(request)
        if result is None:
            code, msg = mt5.last_error()
            raise RuntimeError(f"order_send mengembalikan None ({code}): {msg}")

        ok = result.retcode == mt5.TRADE_RETCODE_DONE
        return ExecutionResult(
            executed=ok,
            dry_run=False,
            ticket=int(result.order) if ok else None,
            symbol=self.symbol,
            action=action.upper(),
            lot_size=lot_size,
            price=float(result.price) if result.price else price,
            stop_loss=sl,
            take_profit=tp,
            retcode=int(result.retcode),
            comment=str(result.comment),
        )
