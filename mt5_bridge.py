"""MetaTrader 5 bridge for market data, account state, PnL history, and safe execution."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
import re
import threading
import time
from types import SimpleNamespace
from typing import Any, Optional

from config import Settings
from indicators import summarize_candles
from models import ClosedTradeRecord, ExecutionResult, MarketSnapshot

try:
    import MetaTrader5 as mt5
except ImportError:  # Allows running on Linux (via RPyC) or offline tests without Windows MT5 wheel
    mt5 = None  # type: ignore[assignment]

try:
    import rpyc
except ImportError:
    rpyc = None  # type: ignore[assignment]


_RPYC_REMOTE_HELPERS = """
import json as _rpyc_json
import threading as _rpyc_threading
from datetime import datetime as _rpyc_dt, timezone as _rpyc_tz
import MetaTrader5 as _rpyc_mt5

_rpyc_lock = getattr(_rpyc_mt5, "_global_rpyc_lock", None)
if _rpyc_lock is None:
    _rpyc_lock = _rpyc_threading.RLock()
    try:
        setattr(_rpyc_mt5, "_global_rpyc_lock", _rpyc_lock)
    except Exception:
        pass

def _rpyc_const(name):
    return getattr(_rpyc_mt5, name)

def _rpyc_initialize(kw_json):
    kw = _rpyc_json.loads(kw_json)
    with _rpyc_lock:
        return bool(_rpyc_mt5.initialize(**kw))

def _rpyc_login(login, password, server, timeout_ms=15000):
    with _rpyc_lock:
        fn = getattr(_rpyc_mt5, "login", None)
        if fn is None:
            return bool(_rpyc_mt5.initialize(login=int(login), password=str(password), server=str(server)))
        return bool(fn(int(login), password=str(password), server=str(server), timeout=int(timeout_ms)))

def _rpyc_shutdown():
    with _rpyc_lock:
        return _rpyc_mt5.shutdown()

def _rpyc_last_error():
    with _rpyc_lock:
        err = _rpyc_mt5.last_error()
    return _rpyc_json.dumps([int(err[0]), str(err[1])]) if err else _rpyc_json.dumps([0, ""])

def _rpyc_account_info():
    with _rpyc_lock:
        a = _rpyc_mt5.account_info()
    if a is None:
        return None
    return _rpyc_json.dumps({
        "login": int(a.login),
        "server": str(a.server),
        "currency": str(a.currency),
        "leverage": int(a.leverage),
        "balance": float(a.balance),
        "equity": float(a.equity),
        "margin": float(a.margin),
        "margin_free": float(a.margin_free),
        "profit": float(a.profit),
        "trade_mode": int(a.trade_mode),
    })

def _rpyc_terminal_info():
    with _rpyc_lock:
        t = _rpyc_mt5.terminal_info()
    if t is None:
        return None
    return _rpyc_json.dumps({
        "trade_allowed": bool(getattr(t, "trade_allowed", True)),
        "connected": bool(getattr(t, "connected", True)),
    })

def _rpyc_symbol_info(sym):
    with _rpyc_lock:
        s = _rpyc_mt5.symbol_info(sym)
    if s is None:
        return None
    return _rpyc_json.dumps({
        "name": str(s.name),
        "visible": bool(s.visible),
        "digits": int(s.digits),
        "point": float(s.point),
        "trade_tick_size": float(s.trade_tick_size),
        "trade_tick_value": float(s.trade_tick_value),
        "volume_min": float(s.volume_min),
        "volume_max": float(s.volume_max),
        "volume_step": float(s.volume_step),
        "filling_mode": int(s.filling_mode),
        "trade_stops_level": int(getattr(s, "trade_stops_level", 0) or 0),
        "trade_mode": int(getattr(s, "trade_mode", 4) if getattr(s, "trade_mode", None) is not None else 4),
    })

def _rpyc_symbol_select(sym, enable):
    with _rpyc_lock:
        return bool(_rpyc_mt5.symbol_select(sym, bool(enable)))

def _rpyc_symbols_get():
    with _rpyc_lock:
        syms = _rpyc_mt5.symbols_get() or []
    return _rpyc_json.dumps([str(s.name) for s in syms])

def _rpyc_symbol_info_tick(sym):
    with _rpyc_lock:
        t = _rpyc_mt5.symbol_info_tick(sym)
    if t is None:
        return None
    return _rpyc_json.dumps({
        "time": int(t.time),
        "time_msc": int(getattr(t, "time_msc", 0) or int(t.time) * 1000),
        "bid": float(t.bid),
        "ask": float(t.ask),
    })

def _rpyc_rates_to_json(raw):
    if raw is None or len(raw) == 0:
        return None
    names = getattr(raw.dtype, "names", None) or ()
    has_tv = "tick_volume" in names
    has_sp = "spread" in names
    out = [
        {
            "time": int(r["time"]),
            "open": float(r["open"]),
            "high": float(r["high"]),
            "low": float(r["low"]),
            "close": float(r["close"]),
            "tick_volume": int(r["tick_volume"]) if has_tv else 1,
            "spread": int(r["spread"]) if has_sp else 0,
        }
        for r in raw
    ]
    return _rpyc_json.dumps(out)

def _rpyc_copy_rates_from_pos(sym, tf, start_pos, count):
    with _rpyc_lock:
        raw = _rpyc_mt5.copy_rates_from_pos(sym, int(tf), int(start_pos), int(count))
    return _rpyc_rates_to_json(raw)

def _rpyc_copy_rates_range(sym, tf, ts_from, ts_to):
    df = _rpyc_dt.fromtimestamp(float(ts_from), tz=_rpyc_tz.utc)
    dt = _rpyc_dt.fromtimestamp(float(ts_to), tz=_rpyc_tz.utc)
    with _rpyc_lock:
        raw = _rpyc_mt5.copy_rates_range(sym, int(tf), df, dt)
    return _rpyc_rates_to_json(raw)

def _rpyc_positions_get(sym=None, ticket=None):
    with _rpyc_lock:
        if ticket is not None:
            ps = _rpyc_mt5.positions_get(ticket=int(ticket)) or []
        elif sym is not None:
            ps = _rpyc_mt5.positions_get(symbol=sym) or []
        else:
            ps = _rpyc_mt5.positions_get() or []
    return _rpyc_json.dumps([
        {
            "ticket": int(p.ticket),
            "symbol": str(p.symbol),
            "type": int(p.type),
            "volume": float(p.volume),
            "price_open": float(p.price_open),
            "price_current": float(getattr(p, "price_current", p.price_open)),
            "sl": float(p.sl),
            "tp": float(p.tp),
            "profit": float(p.profit),
            "swap": float(p.swap),
            "magic": int(p.magic),
            "time": int(p.time),
            "comment": str(p.comment),
        }
        for p in ps
    ])

def _rpyc_history_deals_get(ts_from, ts_to):
    df = _rpyc_dt.fromtimestamp(float(ts_from), tz=_rpyc_tz.utc)
    dt = _rpyc_dt.fromtimestamp(float(ts_to), tz=_rpyc_tz.utc)
    with _rpyc_lock:
        deals = _rpyc_mt5.history_deals_get(df, dt) or []
    return _rpyc_json.dumps([
        {
            "ticket": int(d.ticket),
            "order": int(d.order),
            "symbol": str(d.symbol),
            "type": int(d.type),
            "entry": int(d.entry),
            "volume": float(d.volume),
            "price": float(d.price),
            "profit": float(d.profit),
            "swap": float(d.swap),
            "commission": float(d.commission),
            "magic": int(d.magic),
            "time": int(d.time),
            "comment": str(d.comment),
        }
        for d in deals
    ])

def _rpyc_order_send(req_json):
    req = _rpyc_json.loads(req_json)
    with _rpyc_lock:
        res = _rpyc_mt5.order_send(req)
    if res is None:
        return None
    return _rpyc_json.dumps({
        "retcode": int(res.retcode),
        "order": int(getattr(res, "order", 0) or 0),
        "price": float(getattr(res, "price", 0.0) or 0.0),
        "comment": str(getattr(res, "comment", "")),
    })
"""


class _RemoteRatesList(list):
    """List of rate dicts exposing `.dtype.names` so caller parsing works identically to numpy."""

    dtype = SimpleNamespace(
        names=("time", "open", "high", "low", "close", "tick_volume", "spread")
    )


class _RPyCMT5Client:
    """Thread-safe JSON-over-RPyC client speaking to Windows Python + MetaTrader5 inside Wine."""

    def __init__(self, host: str, port: int = 8001, timeout: int = 10) -> None:
        if rpyc is None:
            raise RuntimeError("Package 'rpyc' belum terinstall untuk koneksi MT5 Linux.")
        self.host = host
        self.port = port
        self.timeout = timeout
        self._lock = threading.RLock()
        self._conn: Any = None
        self._consts: dict[str, Any] = {}

    def _ensure_conn(self) -> Any:
        if self._conn is not None:
            try:
                self._conn.ping()
                return self._conn
            except Exception:
                self._close_conn()

        conn = rpyc.classic.connect(self.host, self.port)
        conn._config["sync_request_timeout"] = self.timeout
        conn.execute(_RPYC_REMOTE_HELPERS)
        self._conn = conn
        return conn

    def _close_conn(self) -> None:
        if self._conn is not None:
            try:
                self._conn.close()
            except Exception:
                pass
            self._conn = None

    def _call(self, fn_name: str, *args: Any) -> Any:
        with self._lock:
            for attempt in range(2):
                try:
                    conn = self._ensure_conn()
                    fn = conn.namespace[fn_name]
                    return fn(*args)
                except TimeoutError:
                    self._close_conn()
                    raise
                except Exception as exc:
                    self._close_conn()
                    if attempt == 1 or "timed out" in str(exc).lower():
                        raise

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        if name in self._consts:
            return self._consts[name]
        val = self._call("_rpyc_const", name)
        self._consts[name] = val
        return val

    def initialize(self, **kwargs: Any) -> bool:
        return bool(self._call("_rpyc_initialize", json.dumps(kwargs)))

    def login(
        self, login: int, password: str = "", server: str = "", timeout: int = 15000
    ) -> bool:
        return bool(self._call("_rpyc_login", int(login), str(password), str(server), int(timeout)))

    def shutdown(self) -> None:
        # Close only the RPyC TCP socket so the shared MT5 terminal inside Wine stays warm
        self._close_conn()

    def last_error(self) -> tuple[int, str]:
        raw = self._call("_rpyc_last_error")
        arr = json.loads(raw)
        return int(arr[0]), str(arr[1])

    def account_info(self) -> Optional[SimpleNamespace]:
        raw = self._call("_rpyc_account_info")
        return SimpleNamespace(**json.loads(raw)) if raw else None

    def terminal_info(self) -> Optional[SimpleNamespace]:
        raw = self._call("_rpyc_terminal_info")
        return SimpleNamespace(**json.loads(raw)) if raw else None

    def symbol_info(self, symbol: str) -> Optional[SimpleNamespace]:
        raw = self._call("_rpyc_symbol_info", symbol)
        return SimpleNamespace(**json.loads(raw)) if raw else None

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        return bool(self._call("_rpyc_symbol_select", symbol, enable))

    def symbols_get(self) -> list[SimpleNamespace]:
        raw = self._call("_rpyc_symbols_get")
        return [SimpleNamespace(name=n) for n in (json.loads(raw) if raw else [])]

    def symbol_info_tick(self, symbol: str) -> Optional[SimpleNamespace]:
        raw = self._call("_rpyc_symbol_info_tick", symbol)
        return SimpleNamespace(**json.loads(raw)) if raw else None

    def copy_rates_from_pos(
        self, symbol: str, timeframe: int, start_pos: int, count: int
    ) -> Optional[_RemoteRatesList]:
        raw = self._call("_rpyc_copy_rates_from_pos", symbol, timeframe, start_pos, count)
        return _RemoteRatesList(json.loads(raw)) if raw else None

    def copy_rates_range(
        self, symbol: str, timeframe: int, date_from: datetime, date_to: datetime
    ) -> Optional[_RemoteRatesList]:
        ts_from = (
            date_from if date_from.tzinfo else date_from.replace(tzinfo=timezone.utc)
        ).timestamp()
        ts_to = (
            date_to if date_to.tzinfo else date_to.replace(tzinfo=timezone.utc)
        ).timestamp()
        raw = self._call("_rpyc_copy_rates_range", symbol, timeframe, ts_from, ts_to)
        return _RemoteRatesList(json.loads(raw)) if raw else None

    def positions_get(
        self, symbol: Optional[str] = None, ticket: Optional[int] = None
    ) -> list[SimpleNamespace]:
        raw = self._call("_rpyc_positions_get", symbol, ticket)
        return [SimpleNamespace(**d) for d in (json.loads(raw) if raw else [])]

    def history_deals_get(
        self, date_from: datetime, date_to: datetime
    ) -> list[SimpleNamespace]:
        ts_from = (
            date_from if date_from.tzinfo else date_from.replace(tzinfo=timezone.utc)
        ).timestamp()
        ts_to = (
            date_to if date_to.tzinfo else date_to.replace(tzinfo=timezone.utc)
        ).timestamp()
        raw = self._call("_rpyc_history_deals_get", ts_from, ts_to)
        return [SimpleNamespace(**d) for d in (json.loads(raw) if raw else [])]

    def order_send(self, request: dict[str, Any]) -> Optional[SimpleNamespace]:
        raw = self._call("_rpyc_order_send", json.dumps(request))
        return SimpleNamespace(**json.loads(raw)) if raw else None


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


_MT5_CONNECT_LOCK = threading.RLock()
_RESOLVED_SYMBOL_CACHE: dict[tuple[str, int, int, str, str], str] = {}


class MT5Bridge:
    """Encapsulates all communication with the local MetaTrader 5 terminal."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._connected = False
        self._resolved_symbol: Optional[str] = None
        self._broker_offset_sec: Optional[int] = None
        self._broker_offset_checked_at: float = 0.0
        self._rpyc_client: Optional[_RPyCMT5Client] = None

    @property
    def client(self) -> Any:
        if self.settings.mt5_rpyc_host:
            if self._rpyc_client is None:
                self._rpyc_client = _RPyCMT5Client(
                    self.settings.mt5_rpyc_host,
                    self.settings.mt5_rpyc_port,
                )
            return self._rpyc_client
        if mt5 is None:
            raise RuntimeError(
                "Package 'MetaTrader5' belum terinstall. Di Linux set MT5_RPYC_HOST (misal: mt5)."
            )
        return mt5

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
            tick = self.client.symbol_info_tick(self.symbol)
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

    def connect(self, lock_timeout: float = 5.0) -> None:
        """Initialize connection to the local MT5 terminal or remote Linux RPyC bridge."""
        acquired = _MT5_CONNECT_LOCK.acquire(timeout=max(0.5, float(lock_timeout)))
        if not acquired:
            raise TimeoutError("Terminal MT5 sedang sibuk memproses koneksi/login lain.")
        try:
            cli = self.client

            base_kwargs: dict[str, Any] = {}
            if self.settings.mt5_path:
                base_kwargs["path"] = self.settings.mt5_path

            init_kwargs: dict[str, Any] = dict(base_kwargs)
            if self.settings.mt5_login is not None:
                init_kwargs["login"] = self.settings.mt5_login
                init_kwargs["password"] = self.settings.mt5_password
                init_kwargs["server"] = self.settings.mt5_server

            # Attach first without credentials when warm/remote so we don't spam re-login on every 1s poll
            attached = False
            if self.settings.mt5_rpyc_host:
                attached = bool(cli.initialize())
            if not attached:
                attached = bool(cli.initialize(**init_kwargs))
                if not attached and self.settings.mt5_rpyc_host and "path" in init_kwargs:
                    kw_no_path = {k: v for k, v in init_kwargs.items() if k != "path"}
                    attached = bool(cli.initialize(**kw_no_path))
            if not attached:
                code, msg = cli.last_error()
                prefix = "Gagal initialize MT5 RPyC" if self.settings.mt5_rpyc_host else "Gagal initialize MT5"
                raise RuntimeError(f"{prefix} ({code}): {msg}")

            # Ensure shared/warm MT5 terminal is actually on the requested account; only switch on mismatch!
            cached_acc: Any = None
            if self.settings.mt5_login is not None:
                target_login = int(self.settings.mt5_login)
                target_server = str(self.settings.mt5_server or "").strip()
                acc = cli.account_info()
                server_mismatch = bool(
                    acc is not None
                    and target_server
                    and str(getattr(acc, "server", "") or "").strip().lower() != target_server.lower()
                )
                if acc is None or int(acc.login) != target_login or server_mismatch:
                    login_fn = getattr(cli, "login", None)
                    if callable(login_fn):
                        ok_login = login_fn(
                            target_login,
                            password=self.settings.mt5_password,
                            server=target_server,
                        )
                        if not ok_login:
                            code, msg = cli.last_error()
                            raise RuntimeError(
                                f"Gagal login akun MT5 #{target_login} ({target_server}) [{code}: {msg}]"
                            )
                    else:
                        if not cli.initialize(**init_kwargs):
                            code, msg = cli.last_error()
                            raise RuntimeError(
                                f"Gagal login akun MT5 #{target_login} ({target_server}) [{code}: {msg}]"
                            )
                    # Wait up to 6 seconds for terminal64.exe to complete account & currency handshake
                    for _ in range(24):
                        acc = cli.account_info()
                        srv_ok = bool(
                            acc is not None
                            and (
                                not target_server
                                or str(getattr(acc, "server", "") or "").strip().lower() == target_server.lower()
                            )
                        )
                        if (
                            acc is not None
                            and int(acc.login) == target_login
                            and srv_ok
                            and str(getattr(acc, "currency", "") or "").strip() != ""
                        ):
                            break
                        time.sleep(0.25)
                    if acc is None or int(acc.login) != target_login:
                        cur_id = getattr(acc, "login", None) if acc is not None else None
                        code, msg = cli.last_error()
                        err_hint = f" | MT5 last_error=({code}: {msg})" if (code or msg) else ""
                        raise RuntimeError(
                            f"Terminal MT5 belum berpindah ke akun #{target_login} (aktif saat ini: #{cur_id}){err_hint}. "
                            "Pastikan password benar, akun demo belum kedaluwarsa di broker, dan server sudah terdaftar di MT5."
                        )
                cached_acc = acc

            self._connected = True
            self._enforce_demo_guardrail(acc=cached_acc)
            cache_key = self._symbol_cache_key()
            cached_sym = _RESOLVED_SYMBOL_CACHE.get(cache_key) if cache_key is not None else None
            if cached_sym:
                self._resolved_symbol = cached_sym
            else:
                self._resolved_symbol = self._resolve_symbol(self.settings.mt5_symbol)
                if cache_key is not None and self._resolved_symbol:
                    _RESOLVED_SYMBOL_CACHE[cache_key] = self._resolved_symbol
        finally:
            _MT5_CONNECT_LOCK.release()

    def _symbol_cache_key(self) -> Optional[tuple[str, int, int, str, str]]:
        host = str(self.settings.mt5_rpyc_host or "").strip()
        if not host or self.settings.mt5_login is None:
            return None
        return (
            host,
            int(self.settings.mt5_rpyc_port or 8001),
            int(self.settings.mt5_login),
            str(self.settings.mt5_server or "").strip().lower(),
            str(self.settings.mt5_symbol or "XAUUSD").strip().upper(),
        )

    def shutdown(self) -> None:
        if self._connected:
            try:
                self.client.shutdown()
            except Exception:
                pass
            self._connected = False

    def _enforce_demo_guardrail(self, acc: Any = None) -> None:
        cli = self.client
        acc = acc if acc is not None else cli.account_info()
        if acc is None:
            raise RuntimeError("MT5 belum login ke akun trading.")
        if self.settings.demo_only and acc.trade_mode != cli.ACCOUNT_TRADE_MODE_DEMO:
            raise PermissionError(
                f"DEMO_ONLY=true aktif, tetapi akun #{acc.login} bukan akun DEMO "
                f"(trade_mode={acc.trade_mode}). Eksekusi diblokir demi keamanan."
            )

    def _resolve_symbol(self, preferred: str) -> str:
        cli = self.client
        pref = (preferred or "XAUUSD").strip()
        if not pref or pref.startswith("#") or "GOLDMAN" in pref.upper():
            pref = "XAUUSD"

        info = cli.symbol_info(pref)
        if info is not None and int(getattr(info, "trade_mode", 4) or 0) != 0:
            if not info.visible:
                cli.symbol_select(pref, True)
            return pref

        pref_up = pref.upper()
        is_gold_query = "XAU" in pref_up or "GOLD" in pref_up

        def _candidate_rank(name: str) -> Optional[tuple[int, int, str]]:
            up = name.upper()
            if up == pref_up:
                return (0, len(name), name)
            if up.startswith(pref_up):
                return (1, len(name), name)
            if pref_up in up:
                return (2, len(name), name)
            if is_gold_query:
                if "XAUUSD" in up:
                    return (3, len(name), name)
                if re.match(r"^GOLD([._+\-]|C|M|S|CENT|MICRO)?$", up):
                    return (4, len(name), name)
            return None

        ranked: list[tuple[tuple[int, int, str], str]] = []
        for sym in cli.symbols_get() or []:
            rk = _candidate_rank(sym.name)
            if rk is not None:
                ranked.append((rk, sym.name))
        ranked.sort(key=lambda item: item[0])

        candidates = [name for _, name in ranked]
        tradeable: list[str] = []
        for name in candidates:
            s_info = cli.symbol_info(name)
            if s_info is not None and int(getattr(s_info, "trade_mode", 4) or 0) != 0:
                tradeable.append(name)

        if tradeable:
            chosen = tradeable[0]
            cli.symbol_select(chosen, True)
            return chosen
        if info is not None:
            if not info.visible:
                cli.symbol_select(pref, True)
            return pref
        if not candidates:
            raise RuntimeError(f"Symbol '{pref}' tidak ditemukan di Market Watch broker.")
        chosen = candidates[0]
        cli.symbol_select(chosen, True)
        return chosen

    @staticmethod
    def detect_cent_account(currency: str, server: str = "", symbol: str = "") -> bool:
        cur = (currency or "").strip().upper()
        srv = (server or "").strip().upper()
        sym = (symbol or "").strip()
        if cur in {"USC", "USCENT", "USCS", "CENT", "CEN", "EURC", "EUCENT", "GBPC", "GBCENT"}:
            return True
        if "CENT" in cur or "CENT" in srv:
            return True
        if sym.lower().endswith(("usdc", "usd.c", "goldc", "gold.c")):
            return True
        return False

    @property
    def symbol(self) -> str:
        if not self._resolved_symbol:
            raise RuntimeError("MT5Bridge belum terkoneksi. Panggil connect() terlebih dahulu.")
        return self._resolved_symbol

    def get_account_info(self) -> dict[str, Any]:
        cli = self.client
        acc = cli.account_info()
        if acc is None:
            raise RuntimeError("Gagal membaca account_info dari MT5.")
        term = cli.terminal_info()
        trade_mode = int(acc.trade_mode)
        is_demo = trade_mode == cli.ACCOUNT_TRADE_MODE_DEMO
        account_type = "DEMO" if is_demo else ("CONTEST" if trade_mode == 1 else "REAL")
        raw_currency = str(acc.currency or "USD").strip().upper()
        sym_name = self._resolved_symbol or self.settings.mt5_symbol
        is_cent = self.detect_cent_account(raw_currency, str(acc.server or ""), sym_name)
        display_currency = (
            "USC"
            if (is_cent and raw_currency in {"USD", "USC", "USCENT", "USCS", "CENT", "CEN"})
            else raw_currency
        )
        return {
            "login": acc.login,
            "server": acc.server,
            "currency": display_currency,
            "raw_currency": raw_currency,
            "is_cent": is_cent,
            "leverage": acc.leverage,
            "balance": float(acc.balance),
            "equity": float(acc.equity),
            "margin": float(acc.margin),
            "margin_free": float(acc.margin_free),
            "profit": float(acc.profit),
            "trade_mode": trade_mode,
            "is_demo": is_demo,
            "account_type": account_type,
            "symbol": sym_name,
            "algo_trading_enabled": bool(term.trade_allowed) if term is not None else True,
        }

    def get_symbol_spec(self) -> SymbolSpec:
        cli = self.client
        info = cli.symbol_info(self.symbol)
        if info is None:
            cache_key = self._symbol_cache_key()
            if cache_key is not None:
                _RESOLVED_SYMBOL_CACHE.pop(cache_key, None)
            raise RuntimeError(f"Gagal membaca symbol_info untuk {self.symbol}")

        # Bitmask: 1 = FOK, 2 = IOC
        if info.filling_mode & 2:
            filling = cli.ORDER_FILLING_IOC
        elif info.filling_mode & 1:
            filling = cli.ORDER_FILLING_FOK
        else:
            filling = cli.ORDER_FILLING_RETURN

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
        tick = self.client.symbol_info_tick(self.symbol)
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
        cli = self.client
        tf_map = {
            "H4": cli.TIMEFRAME_H4,
            "H1": cli.TIMEFRAME_H1,
            "M15": cli.TIMEFRAME_M15,
            "M5": cli.TIMEFRAME_M5,
            "M1": cli.TIMEFRAME_M1,
        }
        tf_const = tf_map[timeframe.upper()]
        raw = cli.copy_rates_from_pos(self.symbol, tf_const, 0, bars)
        if raw is None or len(raw) < 10:
            code, msg = cli.last_error()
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
        cli = self.client
        tf_map = {
            "H4": cli.TIMEFRAME_H4,
            "H1": cli.TIMEFRAME_H1,
            "M15": cli.TIMEFRAME_M15,
            "M5": cli.TIMEFRAME_M5,
            "M1": cli.TIMEFRAME_M1,
        }
        tf_const = tf_map[timeframe.upper()]
        df = date_from_utc if date_from_utc.tzinfo else date_from_utc.replace(tzinfo=timezone.utc)
        dt = date_to_utc if date_to_utc.tzinfo else date_to_utc.replace(tzinfo=timezone.utc)
        offset = self.get_broker_utc_offset_seconds()
        broker_from = df.astimezone(timezone.utc) + timedelta(seconds=offset)
        broker_to = dt.astimezone(timezone.utc) + timedelta(seconds=offset)
        raw = cli.copy_rates_range(self.symbol, tf_const, broker_from, broker_to)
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
        cli = self.client
        spec = self.get_symbol_spec()
        tick = cli.symbol_info_tick(self.symbol)
        if tick is None:
            raise RuntimeError(f"Gagal membaca tick terbaru untuk {self.symbol}")

        tf_map = {
            "H4": cli.TIMEFRAME_H4,
            "H1": cli.TIMEFRAME_H1,
            "M15": cli.TIMEFRAME_M15,
            "M5": cli.TIMEFRAME_M5,
            "M1": cli.TIMEFRAME_M1,
        }
        summaries = {}
        for label, tf_const in tf_map.items():
            raw = cli.copy_rates_from_pos(self.symbol, tf_const, 0, bars)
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
        cli = self.client
        positions = cli.positions_get(symbol=self.symbol) or []
        offset = self.get_broker_utc_offset_seconds()
        results = []
        for pos in positions:
            if magic_only and pos.magic != self.settings.mt5_magic:
                continue
            results.append(
                {
                    "ticket": int(pos.ticket),
                    "symbol": pos.symbol,
                    "type": "BUY" if pos.type == cli.POSITION_TYPE_BUY else "SELL",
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
        cli = self.client
        positions = cli.positions_get(ticket=ticket) or []
        if not positions:
            raise ValueError(f"Posisi ticket #{ticket} tidak ditemukan di MT5.")
        pos = positions[0]
        spec = self.get_symbol_spec() if pos.symbol == self.symbol else None
        tick = cli.symbol_info_tick(pos.symbol)
        if tick is None:
            raise RuntimeError(f"Tick tidak tersedia untuk {pos.symbol}.")

        is_buy_pos = pos.type == cli.POSITION_TYPE_BUY
        close_type = cli.ORDER_TYPE_SELL if is_buy_pos else cli.ORDER_TYPE_BUY
        price = float(tick.bid if is_buy_pos else tick.ask)
        filling = spec.filling_mode if spec else cli.ORDER_FILLING_IOC

        term = cli.terminal_info()
        if term is not None and not term.trade_allowed:
            raise RuntimeError("Algo Trading belum diaktifkan di terminal MT5.")

        request = {
            "action": cli.TRADE_ACTION_DEAL,
            "symbol": pos.symbol,
            "volume": float(pos.volume),
            "type": close_type,
            "position": int(pos.ticket),
            "price": price,
            "deviation": 30,
            "magic": int(pos.magic),
            "comment": "WebUI_Close",
            "type_time": cli.ORDER_TIME_GTC,
            "type_filling": filling,
        }
        result = cli.order_send(request)
        if result is None:
            code, msg = cli.last_error()
            raise RuntimeError(f"Gagal close posisi #{ticket} ({code}): {msg}")

        ok = result.retcode == cli.TRADE_RETCODE_DONE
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
        cli = self.client
        positions = cli.positions_get(ticket=ticket) or []
        if not positions:
            raise ValueError(f"Posisi ticket #{ticket} tidak ditemukan di MT5.")
        pos = positions[0]
        info = cli.symbol_info(pos.symbol)
        digits = int(info.digits) if info else 2

        new_sl = round(float(stop_loss), digits) if stop_loss is not None else float(pos.sl)
        new_tp = round(float(take_profit), digits) if take_profit is not None else float(pos.tp)

        request = {
            "action": cli.TRADE_ACTION_SLTP,
            "symbol": pos.symbol,
            "position": int(pos.ticket),
            "sl": new_sl,
            "tp": new_tp,
        }
        result = cli.order_send(request)
        if result is None:
            code, msg = cli.last_error()
            raise RuntimeError(f"Gagal modify SL/TP #{ticket} ({code}): {msg}")

        ok = result.retcode == cli.TRADE_RETCODE_DONE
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
        cli = self.client
        now = datetime.now(timezone.utc)
        start = now - timedelta(days=days)
        end = now + timedelta(days=2)  # Buffer for broker server clocks ahead of UTC
        offset = self.get_broker_utc_offset_seconds()
        deals = cli.history_deals_get(start, end) or []
        records: list[ClosedTradeRecord] = []
        for deal in deals:
            if deal.entry not in (cli.DEAL_ENTRY_OUT, cli.DEAL_ENTRY_INOUT):
                continue
            if not all_symbols and self.symbol and deal.symbol != self.symbol:
                continue
            if magic_only and deal.magic != self.settings.mt5_magic:
                continue
            net = float(deal.profit) + float(deal.swap) + float(deal.commission)
            side = "BUY" if deal.type == cli.DEAL_TYPE_BUY else "SELL"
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

    def get_journal_history(
        self, days: int = 30, all_symbols: bool = False
    ) -> list[dict[str, Any]]:
        """Pair MT5 IN and OUT deals by position_id for complete Trade Journaling (entry, close, SL, TP, duration, reason)."""
        cli = self.client
        now = datetime.now(timezone.utc)
        start = now - timedelta(days=days)
        end = now + timedelta(days=2)
        offset = self.get_broker_utc_offset_seconds()
        deals = cli.history_deals_get(start, end) or []

        # Optionally index historical orders by position_id to recover initial SL / TP
        orders_by_pos: dict[int, list[Any]] = {}
        try:
            hist_orders = cli.history_orders_get(start, end) or []
            for o in hist_orders:
                pid = int(getattr(o, "position_id", 0) or 0)
                if pid > 0:
                    orders_by_pos.setdefault(pid, []).append(o)
        except Exception:
            pass

        entry_in = int(getattr(cli, "DEAL_ENTRY_IN", 0))
        entry_out = int(getattr(cli, "DEAL_ENTRY_OUT", 1))
        entry_inout = int(getattr(cli, "DEAL_ENTRY_INOUT", 2))
        entry_out_by = int(getattr(cli, "DEAL_ENTRY_OUT_BY", 3))
        type_buy = int(getattr(cli, "DEAL_TYPE_BUY", 0))
        type_sell = int(getattr(cli, "DEAL_TYPE_SELL", 1))
        reason_sl = int(getattr(cli, "DEAL_REASON_SL", 4))
        reason_tp = int(getattr(cli, "DEAL_REASON_TP", 5))
        reason_so = int(getattr(cli, "DEAL_REASON_SO", 6))
        reason_expert = int(getattr(cli, "DEAL_REASON_EXPERT", 3))

        in_deals: dict[int, Any] = {}
        out_deals: dict[int, list[Any]] = {}
        for deal in deals:
            dtype = int(getattr(deal, "type", -1))
            if dtype not in (type_buy, type_sell):
                continue
            sym = str(getattr(deal, "symbol", "") or "")
            if not all_symbols and self.symbol and sym != self.symbol:
                continue
            d_entry = int(getattr(deal, "entry", -1))
            pid = int(getattr(deal, "position_id", 0) or getattr(deal, "order", 0) or getattr(deal, "ticket", 0))
            if pid <= 0:
                continue
            if d_entry == entry_in:
                in_deals[pid] = deal
            elif d_entry in (entry_out, entry_inout, entry_out_by):
                out_deals.setdefault(pid, []).append(deal)

        results: list[dict[str, Any]] = []
        for pid, outs in out_deals.items():
            outs_sorted = sorted(outs, key=lambda d: int(getattr(d, "time", 0)))
            last_out = outs_sorted[-1]
            in_d = in_deals.get(pid)

            symbol = str(getattr(last_out, "symbol", "") or (getattr(in_d, "symbol", "") if in_d else "") or self.symbol)
            if in_d is not None:
                side = "BUY" if int(getattr(in_d, "type", 0)) == type_buy else "SELL"
                entry_price = float(getattr(in_d, "price", 0.0) or 0.0)
                open_ts = int(getattr(in_d, "time", 0) or 0)
            else:
                # OUT deal side is opposite of the original position side
                side = "SELL" if int(getattr(last_out, "type", 0)) == type_buy else "BUY"
                entry_price = 0.0
                open_ts = int(getattr(last_out, "time", 0) or 0)

            close_ts = int(getattr(last_out, "time", 0) or 0)
            close_price = float(getattr(last_out, "price", 0.0) or 0.0)
            total_vol = round(sum(float(getattr(d, "volume", 0.0) or 0.0) for d in outs_sorted), 4)
            net_pnl = round(
                sum(
                    float(getattr(d, "profit", 0.0) or 0.0)
                    + float(getattr(d, "swap", 0.0) or 0.0)
                    + float(getattr(d, "commission", 0.0) or 0.0)
                    for d in outs_sorted
                ),
                2,
            )
            magic_in = int(getattr(in_d, "magic", 0) or 0) if in_d is not None else 0
            magic_out = int(getattr(last_out, "magic", 0) or 0)
            is_bot = (magic_in == self.settings.mt5_magic) or (magic_out == self.settings.mt5_magic)

            sl_px = float(getattr(last_out, "sl", 0.0) or 0.0)
            tp_px = float(getattr(last_out, "tp", 0.0) or 0.0)
            if (sl_px <= 0 or tp_px <= 0) and pid in orders_by_pos:
                for o in orders_by_pos[pid]:
                    o_sl = float(getattr(o, "sl", 0.0) or 0.0)
                    o_tp = float(getattr(o, "tp", 0.0) or 0.0)
                    if sl_px <= 0 and o_sl > 0:
                        sl_px = o_sl
                    if tp_px <= 0 and o_tp > 0:
                        tp_px = o_tp

            raw_reason = int(getattr(last_out, "reason", -1))
            if raw_reason == reason_tp:
                close_code = "TP"
            elif raw_reason == reason_sl:
                close_code = "SL"
            elif raw_reason == reason_so:
                close_code = "SO"
            elif raw_reason == reason_expert:
                close_code = "EXPERT"
            else:
                close_code = "MANUAL"

            in_cmt = str(getattr(in_d, "comment", "") or "").strip() if in_d is not None else ""
            out_cmt = str(getattr(last_out, "comment", "") or "").strip()
            combined_cmt = " | ".join(c for c in (in_cmt, out_cmt) if c and c != in_cmt) if (in_cmt and out_cmt and out_cmt != in_cmt) else (out_cmt or in_cmt)

            opened_iso = datetime.fromtimestamp(max(0, open_ts - offset), tz=timezone.utc).isoformat()
            closed_iso = datetime.fromtimestamp(max(0, close_ts - offset), tz=timezone.utc).isoformat()
            dur_sec = max(0.0, float(close_ts - open_ts)) if (in_d is not None and close_ts >= open_ts) else None

            results.append(
                {
                    "ticket": pid,
                    "symbol": symbol,
                    "side": side,
                    "volume": total_vol,
                    "entry_price": entry_price if entry_price > 0 else None,
                    "close_price": close_price if close_price > 0 else None,
                    "sl_price": sl_px if sl_px > 0 else None,
                    "tp_price": tp_px if tp_px > 0 else None,
                    "net_pnl": net_pnl,
                    "opened_at_utc": opened_iso,
                    "closed_at_utc": closed_iso,
                    "duration_seconds": dur_sec,
                    "magic": magic_in or magic_out,
                    "is_bot": is_bot,
                    "close_reason_code": close_code,
                    "comment": combined_cmt,
                }
            )
        return sorted(results, key=lambda r: str(r["opened_at_utc"]), reverse=True)

    def get_balance_operations(self, days: int = 365) -> list[dict[str, Any]]:
        """Fetch Deposit and Withdrawal balance deals (DEAL_TYPE_BALANCE) from MT5 history."""
        cli = self.client
        now = datetime.now(timezone.utc)
        start = now - timedelta(days=days)
        end = now + timedelta(days=2)
        offset = self.get_broker_utc_offset_seconds()
        deals = cli.history_deals_get(start, end) or []
        balance_type = int(getattr(cli, "DEAL_TYPE_BALANCE", 2))
        credit_type = int(getattr(cli, "DEAL_TYPE_CREDIT", 3))
        bonus_type = int(getattr(cli, "DEAL_TYPE_BONUS", 6))
        ops: list[dict[str, Any]] = []
        for deal in deals:
            dtype = int(getattr(deal, "type", -1))
            if dtype not in (balance_type, credit_type, bonus_type):
                continue
            amount = round(float(getattr(deal, "profit", 0.0)), 2)
            if abs(amount) < 1e-6:
                continue
            kind = "DEPOSIT" if amount > 0 else "WITHDRAWAL"
            ops.append(
                {
                    "ticket": int(getattr(deal, "ticket", 0)),
                    "kind": kind,
                    "deal_type": "BALANCE" if dtype == balance_type else ("CREDIT" if dtype == credit_type else "BONUS"),
                    "amount": amount,
                    "abs_amount": round(abs(amount), 2),
                    "time_utc": datetime.fromtimestamp(
                        int(getattr(deal, "time", 0)) - offset, tz=timezone.utc
                    ).isoformat(),
                    "comment": str(getattr(deal, "comment", "") or ""),
                }
            )
        return sorted(ops, key=lambda x: x["time_utc"], reverse=True)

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
        cli = self.client
        spec = self.get_symbol_spec()
        tick = cli.symbol_info_tick(self.symbol)
        if tick is None:
            raise RuntimeError("Tick tidak tersedia saat hendak eksekusi order.")

        is_buy = action.upper() == "BUY"
        order_type = cli.ORDER_TYPE_BUY if is_buy else cli.ORDER_TYPE_SELL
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

        term = cli.terminal_info()
        if term is not None and not term.trade_allowed:
            raise RuntimeError(
                "Algo Trading belum diaktifkan di terminal MT5! Klik tombol 'Algo Trading' di MT5."
            )

        request = {
            "action": cli.TRADE_ACTION_DEAL,
            "symbol": self.symbol,
            "volume": float(lot_size),
            "type": order_type,
            "price": price,
            "sl": sl,
            "tp": tp,
            "deviation": 25,
            "magic": self.settings.mt5_magic,
            "comment": comment[:31],
            "type_time": cli.ORDER_TIME_GTC,
            "type_filling": spec.filling_mode,
        }
        result = cli.order_send(request)
        if result is None:
            code, msg = cli.last_error()
            raise RuntimeError(f"order_send mengembalikan None ({code}): {msg}")

        ok = result.retcode == cli.TRADE_RETCODE_DONE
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
