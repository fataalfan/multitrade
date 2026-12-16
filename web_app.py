"""FastAPI local/VPS monitoring dashboard for the XAUUSD Multi-Agent MT5 Bot."""

from __future__ import annotations

import asyncio
import base64
import csv
import hashlib
import hmac
import io
import math
import secrets
import shutil
import threading
import time
from collections import deque
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable, Optional

from fastapi import Cookie, Depends, FastAPI, Header, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

from agents.agent_hub import AGENT_PROFILES, chat_with_agent, get_agents_roster
from agents.master_agent import (
    DEFAULT_MASTER_SETTINGS,
    apply_master_update,
    clear_stale_news_blackout_wait,
    clear_stale_wait_category,
    merge_master_settings,
)
from agents.meta_brain_agent import MetaBrainAgent, _infer_category_from_comment
from agents.news_agent import classify_news_category, fetch_high_impact_usd_events
from agents.risk_agent import MoneyManagementAgent
from analytics import (
    _to_local,
    build_account_statistics,
    build_news_statistics,
    build_period_recaps_and_calendar,
    compute_trade_stats,
    resolve_daily_drawdown,
)
from backtester import HistoricalBacktester
from config import (
    Settings,
    apply_account_profile,
    apply_guardrails_profile,
    apply_llm_profile,
    extract_guardrails_snapshot,
    sanitize_guardrails_payload,
)
from cost_governor import CostGovernor, install_usage_sink
from decision_gatekeeper import _compute_tf_atr_ema21
from gemini_client import GeminiStructuredClient, llm_agent, resolve_provider_and_base_url
from indicators import compute_ema_series
from journal import (
    build_journal_summary,
    classify_actual_outcome,
    classify_market_session,
    format_duration_id,
    parse_utc_iso,
)
from mt5_bridge import MT5Bridge
from orchestrator import TradingOrchestrator
from pattern_detectors import collect_chart_overlays
from skill_manager import MANAGEMENT_CATEGORY_IDS, SkillManager
from smc import (
    detect_fvgs,
    detect_order_blocks,
    detect_structure_bias,
    detect_swings,
    find_active_poi_zones,
)
from storage import BotStorage
from strategies import detect_price_action_markers, extract_snr_levels


class PauseRequest(BaseModel):
    paused: bool


class TradingModeRequest(BaseModel):
    mode: str


class RunOnceRequest(BaseModel):
    bypass_prefilter: bool = True


class AgentChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=2000)


class SelfLearnRequest(BaseModel):
    auto_apply: bool = True


class MasterSettingsUpdateRequest(BaseModel):
    enabled: Optional[bool] = None
    modes: Optional[dict[str, dict[str, Any]]] = None


class BacktestRequest(BaseModel):
    date_from: Optional[str] = None
    date_to: Optional[str] = None
    days: int = Field(default=3, ge=1, le=60)
    mode: str = "multi_category"
    categories: Optional[list[str]] = None
    spread_points: int = Field(default=36, ge=5, le=250)
    clear_previous: bool = False


class NewsEventUpsertRequest(BaseModel):
    event_id: Optional[str] = None
    title: str = Field(min_length=2, max_length=160)
    category: Optional[str] = None
    event_time_utc: Optional[str] = None
    date_local: Optional[str] = None
    time_local: Optional[str] = None
    impact: str = "High"
    previous: str = ""
    consensus: str = ""
    actual: str = ""
    notes: str = ""


class SkillUpdateRequest(BaseModel):
    content: str = Field(min_length=20)


class ModifyPositionRequest(BaseModel):
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


class BulkModifyPositionsRequest(BaseModel):
    side: str = "ALL"
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None


class CategoryUpdateRequest(BaseModel):
    name: Optional[str] = None
    description: Optional[str] = None
    enabled: Optional[bool] = None
    use_in_aggressive: Optional[bool] = None
    use_in_conservative: Optional[bool] = None
    weight: Optional[int] = None
    params: Optional[dict[str, Any]] = None
    markdown: Optional[str] = None


class CategoryCreateRequest(BaseModel):
    id: str = Field(min_length=2)
    name: str = Field(min_length=2)
    description: str = ""
    markdown: str = "# Teori Analisa Baru\n"
    weight: int = 5
    use_in_aggressive: bool = False
    use_in_conservative: bool = True


class LoginRequest(BaseModel):
    username: str = Field(min_length=1, max_length=120)
    password: str = Field(min_length=1, max_length=256)


class AccountSaveRequest(BaseModel):
    account_id: Optional[str] = None
    label: str = Field(min_length=1, max_length=80)
    login: int = Field(ge=1)
    password: str = Field(default="", max_length=256)
    server: str = Field(min_length=1, max_length=120)
    symbol: str = Field(default="XAUUSD", min_length=2, max_length=32)
    demo_only: bool = True
    account_mode: Optional[str] = None
    auto_detect_mode: bool = False
    activate: bool = False
    verify_connection: bool = True


class AccountActivateRequest(BaseModel):
    verify_connection: bool = True
    auto_detect_mode: bool = False


class LlmModelsFetchRequest(BaseModel):
    provider: str = "auto"
    base_url: str = ""
    api_key: str = ""


class LlmSettingsUpdateRequest(BaseModel):
    provider: str = "auto"
    base_url: str = ""
    api_key: str = ""
    analyst_model: str = Field(min_length=1, max_length=120)
    news_model: str = Field(min_length=1, max_length=120)
    brain_model: str = Field(min_length=1, max_length=120)
    fallback_model: str = Field(default="", max_length=120)
    test_connection: bool = True


class GuardrailsUpdateRequest(BaseModel):
    max_daily_loss_pct: Optional[float] = None
    risk_per_trade_pct: Optional[float] = None
    min_lot: Optional[float] = None
    max_lot: Optional[float] = None
    max_open_positions: Optional[int] = None
    allow_second_entry_only_if_be: Optional[bool] = None
    require_htf_alignment: Optional[bool] = None
    max_spread_points: Optional[int] = None
    min_rr_ratio: Optional[float] = None
    trade_cooldown_minutes: Optional[int] = None
    trade_cooldown_seconds: Optional[int] = None
    be_trigger_points: Optional[int] = None
    be_lock_points: Optional[int] = None
    trailing_distance_points: Optional[int] = None
    trailing_step_points: Optional[int] = None
    hard_tp_points: Optional[int] = None
    time_stop_no_progress_seconds: Optional[int] = None
    time_stop_total_seconds: Optional[int] = None
    session_start_utc: Optional[int] = None
    session_end_utc: Optional[int] = None
    dry_run: Optional[bool] = None
    gatekeeper_enabled: Optional[bool] = None
    gatekeeper_max_extension_atr: Optional[float] = None
    gatekeeper_exhaustion_body_atr: Optional[float] = None
    gatekeeper_min_opposing_atr: Optional[float] = None
    gatekeeper_min_layer_atr: Optional[float] = None
    gatekeeper_retrace_ttl_bars: Optional[int] = None
    gatekeeper_conflict_margin: Optional[float] = None
    gatekeeper_min_confluence_score: Optional[float] = None


class JournalEntryCreateRequest(BaseModel):
    ticket: Optional[int] = None
    symbol: str = Field(default="XAUUSD", min_length=2, max_length=32)
    side: str = Field(default="BUY", min_length=3, max_length=8)
    source: str = Field(default="MANUAL", min_length=4, max_length=12)
    status: str = Field(default="CLOSED", min_length=4, max_length=12)
    volume: float = Field(default=0.01, ge=0.0)
    entry_price: Optional[float] = None
    close_price: Optional[float] = None
    sl_price: Optional[float] = None
    tp_price: Optional[float] = None
    actual_outcome: str = Field(default="MANUAL", max_length=16)
    net_pnl: Optional[float] = None
    opened_at_utc: Optional[str] = None
    closed_at_utc: Optional[str] = None
    duration_seconds: Optional[float] = None
    market_bias: str = Field(default="", max_length=160)
    news_condition: str = Field(default="", max_length=200)
    market_session: str = Field(default="", max_length=64)
    setup_name: str = Field(default="", max_length=120)
    entry_reason: str = Field(default="", max_length=2000)
    exit_notes: str = Field(default="", max_length=2000)
    emotion_tag: str = Field(default="", max_length=64)
    rating: int = Field(default=0, ge=0, le=5)
    comment: str = Field(default="", max_length=240)


class JournalEntryUpdateRequest(BaseModel):
    symbol: Optional[str] = Field(default=None, max_length=32)
    side: Optional[str] = Field(default=None, max_length=8)
    source: Optional[str] = Field(default=None, max_length=12)
    status: Optional[str] = Field(default=None, max_length=12)
    volume: Optional[float] = None
    entry_price: Optional[float] = None
    close_price: Optional[float] = None
    sl_price: Optional[float] = None
    tp_price: Optional[float] = None
    actual_outcome: Optional[str] = Field(default=None, max_length=16)
    net_pnl: Optional[float] = None
    opened_at_utc: Optional[str] = None
    closed_at_utc: Optional[str] = None
    duration_seconds: Optional[float] = None
    market_bias: Optional[str] = Field(default=None, max_length=160)
    news_condition: Optional[str] = Field(default=None, max_length=200)
    market_session: Optional[str] = Field(default=None, max_length=64)
    setup_name: Optional[str] = Field(default=None, max_length=120)
    entry_reason: Optional[str] = Field(default=None, max_length=2000)
    exit_notes: Optional[str] = Field(default=None, max_length=2000)
    emotion_tag: Optional[str] = Field(default=None, max_length=64)
    rating: Optional[int] = Field(default=None, ge=0, le=5)
    comment: Optional[str] = Field(default=None, max_length=240)


_SESSION_COOKIE_NAME = "mt5_session"
_SESSION_TTL_SECONDS = 7 * 24 * 3600
_LOGIN_WINDOW_SECONDS = 60
_LOGIN_MAX_ATTEMPTS = 5
_FALLBACK_LOGIN_HTML = """<!DOCTYPE html><html><body style="background:#080c14;color:#e8eef7;font-family:sans-serif;display:grid;place-items:center;min-height:100vh;">
<form id="login-form" method="post" action="/api/auth/login"><h2>Login Required</h2>
<input name="username" placeholder="Username" required /><input name="password" type="password" placeholder="Password" required />
<button type="submit">Masuk</button></form></body></html>"""


def _constant_time_eq(a: str, b: str) -> bool:
    return hmac.compare_digest(
        hashlib.sha256(a.encode("utf-8")).digest(),
        hashlib.sha256(b.encode("utf-8")).digest(),
    )


def _load_or_create_session_secret(cfg: Settings) -> str:
    if cfg.web_session_secret:
        return cfg.web_session_secret
    if cfg.web_dashboard_token.strip():
        return cfg.web_dashboard_token.strip()
    secret_path = cfg.data_dir / ".web_session_secret"
    if secret_path.exists():
        stored = secret_path.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    generated = secrets.token_hex(32)
    secret_path.parent.mkdir(parents=True, exist_ok=True)
    secret_path.write_text(generated, encoding="utf-8")
    try:
        secret_path.chmod(0o600)
    except OSError:
        pass
    return generated


def _sign_session_cookie(username: str, secret: str, ttl_seconds: int = _SESSION_TTL_SECONDS) -> str:
    exp_ts = int(time.time()) + ttl_seconds
    payload_b64 = base64.urlsafe_b64encode(f"{username}\n{exp_ts}".encode("utf-8")).decode("ascii")
    sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    return f"{payload_b64}.{sig}"


def _verify_session_cookie(cookie_val: Optional[str], expected_username: str, secret: str) -> bool:
    if not cookie_val or "." not in cookie_val or not expected_username or not secret:
        return False
    payload_b64, sig = cookie_val.rsplit(".", 1)
    expected_sig = hmac.new(secret.encode("utf-8"), payload_b64.encode("ascii"), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(sig, expected_sig):
        return False
    try:
        decoded = base64.urlsafe_b64decode(payload_b64.encode("ascii")).decode("utf-8")
        username, exp_raw = decoded.rsplit("\n", 1)
        return int(time.time()) < int(exp_raw) and _constant_time_eq(username, expected_username)
    except Exception:
        return False


def _tail_lines(file_path: Path, max_lines: int = 120) -> list[str]:
    if not file_path.exists():
        return []
    with file_path.open("r", encoding="utf-8", errors="replace") as fh:
        return [line.rstrip("\r\n") for line in deque(fh, maxlen=max_lines)]


def _build_period_buckets(
    trades: list[Any],
    *,
    floating_pnl: float,
    tz_offset_hours: int,
    now_utc: datetime,
) -> dict[str, dict[str, Any]]:
    recap = build_period_recaps_and_calendar(
        trades, tz_offset_hours=tz_offset_hours, now_utc=now_utc
    )
    return {
        key: {
            **recap[key],
            "floating_pnl": floating_pnl,
            "total_pnl": round(float(recap[key]["net_pnl"]) + floating_pnl, 2),
        }
        for key in ("daily", "weekly", "monthly")
    }


class _FlightCall:
    """In-flight single-flight execution state shared across concurrent callers."""

    def __init__(self) -> None:
        self.done = threading.Event()
        self.timed_out = False
        self.result: Any = None
        self.exc: Optional[BaseException] = None


class _SingleFlightSlot:
    """Coalesce concurrent blocking MT5 calls and prevent zombie thread pileups."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._inflight: dict[Any, _FlightCall] = {}

    def is_busy(self) -> bool:
        with self._lock:
            return any(not fl.done.is_set() for fl in self._inflight.values())

    def run(
        self,
        key: Any,
        fn: Callable[[], Any],
        timeout_sec: float,
        timeout_msg: str,
    ) -> Any:
        wait_sec = max(0.5, float(timeout_sec))
        is_owner = False
        with self._lock:
            flight = self._inflight.get(key)
            if flight is None or flight.done.is_set():
                flight = _FlightCall()
                self._inflight[key] = flight
                is_owner = True

        if is_owner:
            def _target() -> None:
                try:
                    flight.result = fn()
                except BaseException as exc:
                    flight.exc = exc
                finally:
                    with self._lock:
                        if self._inflight.get(key) is flight:
                            self._inflight.pop(key, None)
                    flight.done.set()

            t = threading.Thread(target=_target, daemon=True)
            t.start()
        elif flight.timed_out:
            # Avoid queuing on a thread that already hung on Wine RPyC; return fast so HTTP never piles up.
            wait_sec = min(0.6, wait_sec)

        if not flight.done.wait(timeout=wait_sec):
            flight.timed_out = True
            raise TimeoutError(timeout_msg)
        if flight.exc is not None:
            raise flight.exc
        return flight.result


def _run_with_timeout(
    fn: Callable[[], Any],
    timeout_sec: float,
    timeout_msg: str,
    *,
    flight_slot: Optional[_SingleFlightSlot] = None,
    flight_key: Any = "default",
) -> Any:
    """Execute a blocking bridge call in a daemon thread so stalled MT5/RPyC never hangs HTTP handlers."""
    if flight_slot is not None:
        return flight_slot.run(flight_key, fn, timeout_sec, timeout_msg)

    result_box: dict[str, Any] = {}
    err_box: dict[str, BaseException] = {}
    done = threading.Event()

    def _target() -> None:
        try:
            result_box["value"] = fn()
        except BaseException as exc:
            err_box["exc"] = exc
        finally:
            done.set()

    t = threading.Thread(target=_target, daemon=True)
    t.start()
    if not done.wait(timeout=max(0.5, float(timeout_sec))):
        raise TimeoutError(timeout_msg)
    if "exc" in err_box:
        raise err_box["exc"]
    return result_box.get("value")


def _read_mt5_live_sync(
    cfg: Settings,
    bridge_factory: Callable[[Settings], Any],
    storage: Optional[BotStorage] = None,
    *,
    light: bool = False,
    closed_cache: Optional[dict[str, Any]] = None,
    trends_cache: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    bridge = bridge_factory(cfg)
    try:
        bridge.connect()
        acc = bridge.get_account_info()
        open_positions = bridge.get_open_positions(magic_only=False)

        now_mono = time.monotonic()
        acc_key = (int(acc.get("login") or cfg.mt5_login or 0), str(acc.get("server") or cfg.mt5_server or ""))
        open_count = len(open_positions)
        use_cached_closed = (
            closed_cache is not None
            and closed_cache.get("key") == acc_key
            and closed_cache.get("open_count") == open_count
            and (now_mono - float(closed_cache.get("ts", 0.0))) < 8.0
        )
        if use_cached_closed:
            closed_31d = list(closed_cache["trades"])  # type: ignore[index]
        else:
            closed_31d = bridge.get_closed_trades(days=31, magic_only=False, all_symbols=True)
            if closed_cache is not None:
                closed_cache["key"] = acc_key
                closed_cache["open_count"] = open_count
                closed_cache["ts"] = now_mono
                closed_cache["trades"] = list(closed_31d)

        closed_trades = [t.model_dump() for t in closed_31d]
        trend_key = (*acc_key, str(acc.get("symbol") or cfg.mt5_symbol))
        has_fast_tick = hasattr(bridge, "get_tick") and hasattr(bridge, "get_symbol_spec")
        use_cached_trends = (
            not light
            and has_fast_tick
            and trends_cache is not None
            and trends_cache.get("key") == trend_key
            and (now_mono - float(trends_cache.get("ts", 0.0))) < 12.0
        )
        if (light and has_fast_tick) or use_cached_trends:
            spec = bridge.get_symbol_spec()
            tick = bridge.get_tick(spec)
            bid_px = float(tick["bid"])
            ask_px = float(tick["ask"])
            spread_pts = int(
                tick.get("spread_points")
                if tick.get("spread_points") is not None
                else round((ask_px - bid_px) / spec.point)
            )
            market_info: dict[str, Any] = {
                "symbol": spec.name,
                "bid": bid_px,
                "ask": ask_px,
                "spread_points": spread_pts,
                "digits": spec.digits,
            }
            if use_cached_trends and isinstance(trends_cache.get("trends"), dict):
                market_info.update(trends_cache["trends"])
        else:
            snap = bridge.get_market_snapshot(bars=30)
            trends_payload = {
                "h4_trend": snap.h4.trend_label if snap.h4 else None,
                "h4_rsi": snap.h4.rsi_14 if snap.h4 else None,
                "h4_atr": snap.h4.atr_14 if snap.h4 else None,
                "h1_trend": snap.h1.trend_label,
                "h1_rsi": snap.h1.rsi_14,
                "h1_atr": snap.h1.atr_14,
                "m15_trend": snap.m15.trend_label if snap.m15 else None,
                "m5_trend": snap.m5.trend_label,
                "m5_rsi": snap.m5.rsi_14,
                "m1_trend": snap.m1.trend_label,
            }
            if trends_cache is not None:
                trends_cache["key"] = trend_key
                trends_cache["ts"] = now_mono
                trends_cache["trends"] = dict(trends_payload)
            market_info = {
                "symbol": snap.symbol,
                "bid": snap.bid,
                "ask": snap.ask,
                "spread_points": snap.spread_points,
                "digits": snap.digits,
                **trends_payload,
            }

        now_utc = datetime.now(timezone.utc)
        tz_offset = cfg.account_tz_offset_hours
        today_local = (now_utc + timedelta(hours=tz_offset)).strftime("%Y-%m-%d")
        floating_pnl = round(sum(p["profit"] + p["swap"] for p in open_positions), 2)
        periods = _build_period_buckets(
            closed_31d,
            floating_pnl=floating_pnl,
            tz_offset_hours=tz_offset,
            now_utc=now_utc,
        )
        daily_realized = round(float(periods["daily"]["net_pnl"]), 2)
        daily_total = round(daily_realized + floating_pnl, 2)
        equity = float(acc["equity"])
        balance_val = round(float(acc["balance"]), 2)
        acc_login = int(acc["login"]) if acc.get("login") is not None else None
        effective_base, daily_dd_pct = resolve_daily_drawdown(
            storage=storage,
            today_local=today_local,
            equity=equity,
            daily_total=daily_total,
            account_login=acc_login,
        )
        if storage is not None and hasattr(storage, "refresh_latest_pnl_drawdown"):
            try:
                storage.refresh_latest_pnl_drawdown(
                    account_login=acc_login,
                    today_local=today_local,
                    tz_offset_hours=tz_offset,
                    daily_drawdown_pct=daily_dd_pct,
                    daily_realized_pnl=daily_realized,
                    daily_total_pnl=daily_total,
                    floating_pnl=floating_pnl,
                    equity=equity,
                    balance=balance_val,
                )
            except Exception:
                pass
        stats = compute_trade_stats(closed_31d)
        live_pnl = {
            "timestamp_utc": now_utc.isoformat(),
            "today_date": today_local,
            "tz_offset_hours": tz_offset,
            "account_login": acc_login,
            "currency": str(acc.get("currency") or "USD"),
            "balance": balance_val,
            "equity": round(equity, 2),
            "daily_capital_base": effective_base,
            "margin_free": round(float(acc.get("margin_free", equity)), 2),
            "floating_pnl": floating_pnl,
            "daily_realized_pnl": daily_realized,
            "daily_total_pnl": daily_total,
            "daily_drawdown_pct": daily_dd_pct,
            "open_positions_count": len(open_positions),
            "total_closed_trades": stats["total_trades"],
            "win_rate_pct": stats["win_rate_pct"],
            "profit_factor": stats["profit_factor"],
            "avg_win_usd": stats["avg_win"],
            "avg_loss_usd": stats["avg_loss"],
            "periods": periods,
        }

        return {
            "connected": True,
            "error": None,
            "account": acc,
            "open_positions": open_positions,
            "closed_trades": closed_trades[:30],
            "live_pnl": live_pnl,
            "market": market_info,
        }
    finally:
        try:
            bridge.shutdown()
        except Exception:
            pass


def _read_mt5_live(
    cfg: Settings,
    bridge_factory: Callable[[Settings], Any],
    storage: Optional[BotStorage] = None,
    *,
    light: bool = False,
    closed_cache: Optional[dict[str, Any]] = None,
    trends_cache: Optional[dict[str, Any]] = None,
    flight_slot: Optional[_SingleFlightSlot] = None,
    switch_in_progress: Optional[threading.Event] = None,
    timeout_sec: float = 7.0,
) -> dict[str, Any]:
    if switch_in_progress is not None and switch_in_progress.is_set():
        return {
            "connected": False,
            "error": "Sedang berpindah akun MT5...",
            "account": None,
            "open_positions": [],
            "closed_trades": [],
            "live_pnl": None,
            "market": None,
        }

    try:
        return _run_with_timeout(
            lambda: _read_mt5_live_sync(
                cfg,
                bridge_factory,
                storage,
                light=light,
                closed_cache=closed_cache,
                trends_cache=trends_cache,
            ),
            timeout_sec=timeout_sec,
            timeout_msg=f"Koneksi MT5 timeout (>{timeout_sec:.0f}s) — dashboard tetap dimuat dari cache.",
            flight_slot=flight_slot,
            flight_key=("live", bool(light)),
        )
    except Exception as exc:
        return {
            "connected": False,
            "error": str(exc),
            "account": None,
            "open_positions": [],
            "closed_trades": [],
            "live_pnl": None,
            "market": None,
        }


def _compute_scheduler_status(heartbeat_iso: Optional[str]) -> dict[str, Any]:
    if not heartbeat_iso:
        return {"online": False, "last_heartbeat_utc": None, "age_seconds": None}
    try:
        hb = datetime.fromisoformat(heartbeat_iso.replace("Z", "+00:00"))
        age = max(0, int((datetime.now(timezone.utc) - hb).total_seconds()))
        return {
            "online": age <= 120,
            "last_heartbeat_utc": heartbeat_iso,
            "age_seconds": age,
        }
    except ValueError:
        return {"online": False, "last_heartbeat_utc": heartbeat_iso, "age_seconds": None}


def _compute_live_cooldown(
    storage: BotStorage,
    rcfg: Settings,
    trading_mode: str,
    now_utc: datetime,
) -> dict[str, Any]:
    mode_u = str(trading_mode or "AGGRESSIVE").upper()
    if mode_u == "AGGRESSIVE":
        total_sec = max(0, int(rcfg.trade_cooldown_seconds))
        last_dt = storage.get_last_scalp_close_time() or storage.get_last_executed_trade_time()
    else:
        total_sec = max(0, int(rcfg.trade_cooldown_minutes) * 60)
        last_dt = storage.get_last_executed_trade_time()
    if total_sec <= 0 or last_dt is None:
        return {
            "active": False,
            "remaining_seconds": 0,
            "total_seconds": total_sec,
            "mode": mode_u,
            "ends_at_utc": None,
        }
    elapsed = (now_utc - last_dt).total_seconds()
    if elapsed >= total_sec:
        return {
            "active": False,
            "remaining_seconds": 0,
            "total_seconds": total_sec,
            "mode": mode_u,
            "ends_at_utc": None,
        }
    rem = max(1, int(math.ceil(total_sec - elapsed)))
    ends_at = last_dt + timedelta(seconds=total_sec)
    return {
        "active": True,
        "remaining_seconds": rem,
        "total_seconds": total_sec,
        "mode": mode_u,
        "ends_at_utc": ends_at.isoformat(),
    }


def _resolve_effective_pnl(
    storage: BotStorage,
    rcfg: Settings,
    mt5_live: dict[str, Any],
    active_account: Optional[dict[str, Any]],
    accounts: list[dict[str, Any]],
    now_utc: datetime,
) -> Optional[dict[str, Any]]:
    effective_pnl = mt5_live.get("live_pnl")
    if effective_pnl is not None:
        return effective_pnl
    latest_pnl = storage.get_latest_pnl()
    pnl_matches_active = (
        latest_pnl is not None
        and (
            active_account is None
            or (
                latest_pnl.account_login is not None
                and int(latest_pnl.account_login) == int(active_account["login"])
            )
            or (latest_pnl.account_login is None and len(accounts) <= 1)
        )
    )
    if not (pnl_matches_active and latest_pnl is not None):
        return None
    tz_off = rcfg.account_tz_offset_hours
    today_local = (now_utc + timedelta(hours=tz_off)).strftime("%Y-%m-%d")
    snap_day = _to_local(latest_pnl.timestamp_utc, tz_off).strftime("%Y-%m-%d")
    dumped = latest_pnl.model_dump()
    if snap_day != today_local:
        dumped["floating_pnl"] = 0.0
        dumped["daily_realized_pnl"] = 0.0
        dumped["daily_total_pnl"] = 0.0
        dumped["daily_drawdown_pct"] = 0.0
        dumped["stale_day_reset"] = True
    dumped["today_date"] = today_local
    dumped["tz_offset_hours"] = tz_off
    dumped["periods"] = _build_period_buckets(
        list(latest_pnl.recent_trades or []),
        floating_pnl=float(dumped.get("floating_pnl") or 0.0),
        tz_offset_hours=tz_off,
        now_utc=now_utc,
    )
    return dumped


def _compute_overview_blockers(
    *,
    rcfg: Settings,
    storage: BotStorage,
    mt5_live: dict[str, Any],
    sched: dict[str, Any],
    trading_mode: str,
    paused: bool,
    in_session: bool,
    now_utc: datetime,
    skill_categories: list[dict[str, Any]],
    smc_state: Optional[dict[str, Any]],
    cooldown_info: dict[str, Any],
) -> list[str]:
    tz_off = rcfg.account_tz_offset_hours
    wib_start = (rcfg.session_start_utc + tz_off) % 24
    wib_end = (rcfg.session_end_utc + tz_off) % 24
    session_wib_label = (
        f"Market {wib_start:02d}:00 WIB (24j)"
        if rcfg.session_start_utc == rcfg.session_end_utc
        else f"{wib_start:02d}:00-{wib_end:02d}:00 WIB"
    )
    blockers: list[str] = []
    if not sched["online"]:
        blockers.append("Scheduler belum aktif (jalankan: python main.py run-scheduler)")
    if rcfg.dry_run:
        blockers.append("DRY_RUN=true (simulasi saja, belum kirim order ke MT5)")
    if paused:
        blockers.append("Bot di-PAUSE dari Web Dashboard")
    if not in_session:
        if rcfg.session_start_utc == rcfg.session_end_utc:
            blockers.append(
                f"Market libur akhir pekan (buka kembali Senin {wib_start:02d}:00 WIB / {rcfg.session_start_utc:02d}:00 UTC)"
            )
        else:
            blockers.append(
                f"Di luar jam sesi trading ({session_wib_label}, sekarang {now_utc.strftime('%H:%M UTC')})"
            )
    if not mt5_live["connected"]:
        blockers.append(f"MT5 belum terhubung: {mt5_live['error']}")
    elif mt5_live["account"] and mt5_live["account"].get("algo_trading_enabled") is False:
        blockers.append("Tombol 'Algo Trading' di terminal MT5 belum aktif (klik sampai hijau)!")
    if trading_mode == "AGGRESSIVE":
        excluded = MANAGEMENT_CATEGORY_IDS | {"aggressive_velocity_fsm"}
        agg_entry_ids = [
            c["id"]
            for c in skill_categories
            if c.get("enabled")
            and c.get("use_in_aggressive")
            and c.get("id") not in excluded
        ]
        if not agg_entry_ids:
            blockers.append(
                "Mode AGRESIF tidak memiliki skill entry yang aktif (semua skill entry OFF di tab Skill)."
            )
        elif agg_entry_ids == ["strict_execution_rules"]:
            blockers.append(
                "Mode AGRESIF hanya mengaktifkan STRICT EXECUTION RULES (butuh setup ketat H4+H1+M15); "
                "aktifkan skill cepat M1/M5 (SMC/SNR/Price Action/Momentum EMA/RBR-DBD) agar lebih responsif."
            )
        elif cooldown_info.get("active") and sched["online"]:
            blockers.append(
                f"Status Agresif: Cooldown agresif aktif ({cooldown_info['remaining_seconds']}s / {cooldown_info['total_seconds']}s)."
            )
        elif smc_state and smc_state.get("aggressive_wait_reason") and sched["online"]:
            master_cfg_now = merge_master_settings(storage.get_master_settings_raw())
            agg_risk_cap = str((master_cfg_now["modes"].get("AGGRESSIVE") or {}).get("max_news_risk") or "").upper()
            wait_cat = smc_state.get("aggressive_wait_category")
            is_stale_blackout = wait_cat == "NEWS_BLACKOUT" and agg_risk_cap == "BLACKOUT"
            is_stale_cooldown = wait_cat == "COOLDOWN" and not cooldown_info.get("active")
            is_stale_be_guard = wait_cat == "BE_GUARD" and not rcfg.allow_second_entry_only_if_be
            if not is_stale_blackout and not is_stale_cooldown and not is_stale_be_guard:
                blockers.append(f"Status Agresif: {smc_state['aggressive_wait_reason']}")
    elif cooldown_info.get("active") and sched["online"]:
        blockers.append(
            f"Cooldown Mode Konservatif aktif ({cooldown_info['remaining_seconds']}s / {cooldown_info['total_seconds']}s)."
        )
    return blockers


def create_app(
    settings: Optional[Settings] = None,
    bridge_factory: Optional[Callable[[Settings], Any]] = None,
) -> FastAPI:
    """Create configured FastAPI monitoring app."""
    cfg = settings or Settings()
    cfg.ensure_dirs()
    storage = BotStorage(cfg.db_path)
    storage.ensure_default_mt5_account(cfg)
    install_usage_sink(storage)
    skill_mgr = SkillManager(cfg)
    mk_bridge = bridge_factory or MT5Bridge
    mt5_closed_cache: dict[str, Any] = {}
    mt5_trends_cache: dict[str, Any] = {}
    mt5_stats_cache: dict[str, Any] = {}
    mt5_news_trades_cache: dict[str, Any] = {}
    mt5_live_slot = _SingleFlightSlot()
    mt5_chart_slot = _SingleFlightSlot()
    account_switch_lock = threading.Lock()
    switch_in_progress = threading.Event()

    def _clear_mt5_caches() -> None:
        mt5_closed_cache.clear()
        mt5_trends_cache.clear()
        mt5_stats_cache.clear()
        mt5_news_trades_cache.clear()

    def _runtime_cfg() -> Settings:
        resolved = apply_account_profile(cfg, storage.get_active_mt5_account())
        resolved = apply_llm_profile(resolved, storage.get_llm_settings())
        return apply_guardrails_profile(resolved, storage.get_guardrails_settings())

    def _sanitized_llm_info(rcfg: Settings) -> dict[str, object]:
        prov, url = resolve_provider_and_base_url(
            rcfg.gemini_api_key, provider=rcfg.llm_provider, base_url=rcfg.llm_base_url
        )
        clean_key = (rcfg.gemini_api_key or "").strip()
        has_key = bool(clean_key and clean_key != "your_gemini_api_key_here")
        return {
            "provider": rcfg.llm_provider,
            "resolved_provider": prov,
            "base_url": url,
            "has_api_key": has_key,
            "api_key_masked": storage.mask_api_key(clean_key),
            "analyst_model": rcfg.gemini_analyst_model,
            "news_model": rcfg.gemini_news_model,
            "brain_model": rcfg.gemini_brain_model,
            "fallback_model": rcfg.gemini_fallback_model,
        }

    def _verify_mt5_profile(profile_cfg: Settings) -> dict[str, Any]:
        with account_switch_lock:
            switch_in_progress.set()
            _clear_mt5_caches()
            bridge = mk_bridge(profile_cfg)
            try:
                bridge.connect()
                return bridge.get_account_info()
            finally:
                switch_in_progress.clear()
                try:
                    bridge.shutdown()
                except Exception:
                    pass

    app = FastAPI(title="XAUUSD Multi-Agent MT5 Dashboard", version="1.1.0")
    password_login_enabled = bool(cfg.web_username and cfg.web_password)
    token_auth_enabled = bool(cfg.web_dashboard_token.strip())
    session_secret = _load_or_create_session_secret(cfg) if password_login_enabled else ""
    login_failures: dict[str, deque[float]] = {}

    def _is_cookie_valid(session_cookie: Optional[str]) -> bool:
        return password_login_enabled and _verify_session_cookie(
            session_cookie, cfg.web_username, session_secret
        )

    def _is_token_valid(supplied: Optional[str]) -> bool:
        expected = cfg.web_dashboard_token.strip()
        return bool(expected and supplied and _constant_time_eq(supplied.strip(), expected))

    def _is_authenticated(
        x_dashboard_token: Optional[str],
        token: Optional[str],
        session_cookie: Optional[str],
    ) -> bool:
        if not password_login_enabled and not token_auth_enabled:
            return True
        return _is_cookie_valid(session_cookie) or _is_token_valid(x_dashboard_token or token)

    def verify_token(
        x_dashboard_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
        mt5_session: Optional[str] = Cookie(default=None),
    ) -> None:
        if not _is_authenticated(x_dashboard_token, token, mt5_session):
            raise HTTPException(status_code=401, detail="Invalid or missing authentication.")

    @app.get("/", response_class=HTMLResponse)
    def index(
        x_dashboard_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
        mt5_session: Optional[str] = Cookie(default=None),
    ) -> HTMLResponse:
        if password_login_enabled and not _is_authenticated(x_dashboard_token, token, mt5_session):
            login_path = cfg.web_dir / "login.html"
            html = login_path.read_text(encoding="utf-8") if login_path.exists() else _FALLBACK_LOGIN_HTML
            return HTMLResponse(html, headers={"Cache-Control": "no-store"})
        html_path = cfg.web_dir / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="web/index.html tidak ditemukan.")
        headers = {"Cache-Control": "no-store"} if password_login_enabled else {}
        return HTMLResponse(html_path.read_text(encoding="utf-8"), headers=headers)

    @app.get("/assets/{asset_name}")
    def static_asset(asset_name: str) -> FileResponse:
        assets_dir = (cfg.web_dir / "assets").resolve()
        candidate = (assets_dir / asset_name).resolve()
        if candidate.parent != assets_dir or not candidate.is_file():
            raise HTTPException(status_code=404, detail="Asset tidak ditemukan.")
        return FileResponse(candidate)

    @app.get("/api/auth/status")
    def auth_status(
        x_dashboard_token: Optional[str] = Header(default=None),
        token: Optional[str] = Query(default=None),
        mt5_session: Optional[str] = Cookie(default=None),
    ) -> dict[str, object]:
        authed = _is_authenticated(x_dashboard_token, token, mt5_session)
        return {
            "auth_required": password_login_enabled or token_auth_enabled,
            "password_login_enabled": password_login_enabled,
            "authenticated": authed,
            "username": cfg.web_username if _is_cookie_valid(mt5_session) else None,
        }

    @app.post("/api/auth/login")
    def login(body: LoginRequest, request: Request, response: Response) -> dict[str, object]:
        if not password_login_enabled:
            raise HTTPException(status_code=400, detail="Login username/password belum dikonfigurasi.")
        client_ip = request.client.host if request.client else "unknown"
        now_mono = time.monotonic()
        attempts = login_failures.setdefault(client_ip, deque())
        while attempts and (now_mono - attempts[0]) > _LOGIN_WINDOW_SECONDS:
            attempts.popleft()
        if len(attempts) >= _LOGIN_MAX_ATTEMPTS:
            raise HTTPException(
                status_code=429,
                detail="Terlalu banyak percobaan login gagal. Coba lagi dalam 1 menit.",
            )

        user_ok = _constant_time_eq(body.username.strip(), cfg.web_username)
        pass_ok = _constant_time_eq(body.password, cfg.web_password)
        if not (user_ok and pass_ok):
            attempts.append(now_mono)
            raise HTTPException(status_code=401, detail="Username atau password salah.")

        login_failures.pop(client_ip, None)
        proto = request.headers.get("x-forwarded-proto", request.url.scheme).split(",")[0].strip().lower()
        response.set_cookie(
            key=_SESSION_COOKIE_NAME,
            value=_sign_session_cookie(cfg.web_username, session_secret),
            max_age=_SESSION_TTL_SECONDS,
            httponly=True,
            samesite="lax",
            secure=(proto == "https"),
            path="/",
        )
        return {"ok": True, "username": cfg.web_username}

    @app.post("/api/auth/logout")
    def logout(response: Response) -> dict[str, object]:
        response.delete_cookie(key=_SESSION_COOKIE_NAME, path="/")
        return {"ok": True}

    @app.get("/api/overview", dependencies=[Depends(verify_token)])
    def overview() -> dict[str, object]:
        rcfg = _runtime_cfg()
        latest_pnl = storage.get_latest_pnl()
        latest_news = storage.get_latest_news()
        pnl_history = storage.get_pnl_history(limit=100)
        daily_trade_log_stats = storage.get_daily_cycle_stats(
            tz_offset_hours=rcfg.account_tz_offset_hours
        )
        cycles = storage.get_cycles_for_overview(
            tz_offset_hours=rcfg.account_tz_offset_hours, max_limit=200
        )
        skill_categories = skill_mgr.list_categories()
        smc_state = storage.get_smc_state()
        proposals = storage.list_skill_proposals(limit=20)
        active_skill = (
            rcfg.active_skill_path.read_text(encoding="utf-8")
            if rcfg.active_skill_path.exists()
            else ""
        )
        logs = _tail_lines(rcfg.data_dir / "bot.log", max_lines=100)
        mt5_live = _read_mt5_live(
            rcfg,
            mk_bridge,
            storage=storage,
            closed_cache=mt5_closed_cache,
            trends_cache=mt5_trends_cache,
            flight_slot=mt5_live_slot,
            switch_in_progress=switch_in_progress,
        )
        sched = _compute_scheduler_status(storage.get_scheduler_heartbeat())
        now_utc = datetime.now(timezone.utc)
        in_session = MoneyManagementAgent.is_within_session(
            now_utc, rcfg.session_start_utc, rcfg.session_end_utc
        )
        paused = storage.is_bot_paused()
        trading_mode = storage.get_trading_mode(rcfg.default_trading_mode)

        tz_off = rcfg.account_tz_offset_hours
        wib_start = (rcfg.session_start_utc + tz_off) % 24
        wib_end = (rcfg.session_end_utc + tz_off) % 24
        session_utc_label = (
            f"{rcfg.session_start_utc:02d}:00 UTC (24h Market)"
            if rcfg.session_start_utc == rcfg.session_end_utc
            else f"{rcfg.session_start_utc:02d}:00-{rcfg.session_end_utc:02d}:00 UTC"
        )
        session_wib_label = (
            f"Market {wib_start:02d}:00 WIB (24j)"
            if rcfg.session_start_utc == rcfg.session_end_utc
            else f"{wib_start:02d}:00-{wib_end:02d}:00 WIB"
        )

        cooldown_info = _compute_live_cooldown(storage, rcfg, trading_mode, now_utc)
        blockers = _compute_overview_blockers(
            rcfg=rcfg,
            storage=storage,
            mt5_live=mt5_live,
            sched=sched,
            trading_mode=trading_mode,
            paused=paused,
            in_session=in_session,
            now_utc=now_utc,
            skill_categories=skill_categories,
            smc_state=smc_state,
            cooldown_info=cooldown_info,
        )

        accounts = storage.list_mt5_accounts()
        active_account = next((a for a in accounts if a.get("is_active")), None)

        live_acc = mt5_live.get("account") or {}
        live_matches_active = bool(
            mt5_live.get("connected")
            and live_acc
            and active_account is not None
            and (
                live_acc.get("login") is None
                or int(live_acc["login"]) == int(active_account["login"])
            )
        )
        if live_matches_active and active_account is not None:
            is_demo_live = bool(live_acc.get("is_demo", rcfg.demo_only))
            acct_type_live = str(
                live_acc.get("account_type") or ("DEMO" if is_demo_live else "REAL")
            ).upper()
            curr_live = str(live_acc.get("currency") or "").upper()
            is_cent_live = bool(
                live_acc.get("is_cent")
                or MT5Bridge.detect_cent_account(
                    curr_live,
                    str(live_acc.get("server") or active_account.get("server") or ""),
                    str(live_acc.get("symbol") or rcfg.mt5_symbol),
                )
            )
            storage.sync_mt5_account_metadata(
                active_account["account_id"],
                is_demo=is_demo_live,
                account_type=acct_type_live,
                currency=curr_live,
                is_cent=is_cent_live,
                symbol=str(live_acc.get("symbol") or "") or None,
                update_demo_only=(str(active_account.get("account_mode") or "AUTO").upper() == "AUTO"),
            )
            accounts = storage.list_mt5_accounts()
            active_account = next((a for a in accounts if a.get("is_active")), None)

        effective_pnl = _resolve_effective_pnl(
            storage, rcfg, mt5_live, active_account, accounts, now_utc
        )
        currency = (
            (str(live_acc.get("currency") or "").upper() if (mt5_live.get("connected") and live_acc) else "")
            or str((active_account or {}).get("currency") or "").upper()
            or str((effective_pnl or {}).get("currency") or "").upper()
            or "USD"
        )
        is_cent = bool(
            live_acc.get("is_cent")
            if mt5_live.get("connected") and live_acc
            else (
                (active_account or {}).get("is_cent")
                or MT5Bridge.detect_cent_account(
                    currency,
                    str((active_account or {}).get("server") or rcfg.mt5_server),
                    str((active_account or {}).get("symbol") or rcfg.mt5_symbol),
                )
            )
        )
        account_type = (
            str(live_acc.get("account_type") or "").upper()
            if mt5_live.get("connected") and live_acc
            else str((active_account or {}).get("account_type") or ("DEMO" if rcfg.demo_only else "REAL")).upper()
        )
        resolved_symbol = (
            str(live_acc.get("symbol") or "")
            if mt5_live.get("connected") and live_acc
            else rcfg.mt5_symbol
        ) or rcfg.mt5_symbol

        master_cfg_ov = merge_master_settings(storage.get_master_settings_raw())
        active_mode_risk = str((master_cfg_ov["modes"].get(trading_mode) or {}).get("max_news_risk") or "").upper()
        news_payload = latest_news.model_dump() if latest_news else None
        if news_payload is not None:
            news_payload["blackout_overridden"] = bool(
                news_payload.get("block_new_trades") and active_mode_risk == "BLACKOUT"
            )

        return {
            "config": {
                "version": rcfg.app_version,
                "symbol": resolved_symbol,
                "currency": currency,
                "is_cent": is_cent,
                "account_type": account_type,
                "account_login": int(live_acc["login"]) if live_acc.get("login") is not None else (int(active_account["login"]) if active_account else rcfg.mt5_login),
                "tz_offset_hours": rcfg.account_tz_offset_hours,
                "timeframes": ["H1", "M5", "M1"],
                "trading_mode": trading_mode,
                "smc_scalping_enabled": rcfg.smc_scalping_enabled,
                "tick_poll_ms": rcfg.tick_poll_ms,
                "trade_cooldown_seconds": rcfg.trade_cooldown_seconds,
                "min_lot": rcfg.min_lot,
                "max_lot": rcfg.max_lot,
                "be_trigger_points": rcfg.be_trigger_points,
                "trailing_distance_points": rcfg.trailing_distance_points,
                "trailing_step_points": rcfg.trailing_step_points,
                "demo_only": rcfg.demo_only,
                "dry_run": rcfg.dry_run,
                "paused": paused,
                "in_session": in_session,
                "now_utc": now_utc.strftime("%Y-%m-%d %H:%M:%S UTC"),
                "risk_per_trade_pct": rcfg.risk_per_trade_pct,
                "max_daily_loss_pct": rcfg.max_daily_loss_pct,
                "max_open_positions": rcfg.max_open_positions,
                "max_spread_points": rcfg.max_spread_points,
                "min_rr_ratio": rcfg.min_rr_ratio,
                "gatekeeper_enabled": rcfg.gatekeeper_enabled,
                "gatekeeper_max_extension_atr": rcfg.gatekeeper_max_extension_atr,
                "gatekeeper_exhaustion_body_atr": rcfg.gatekeeper_exhaustion_body_atr,
                "gatekeeper_min_opposing_atr": rcfg.gatekeeper_min_opposing_atr,
                "gatekeeper_min_layer_atr": rcfg.gatekeeper_min_layer_atr,
                "gatekeeper_retrace_ttl_bars": rcfg.gatekeeper_retrace_ttl_bars,
                "gatekeeper_conflict_margin": rcfg.gatekeeper_conflict_margin,
                "gatekeeper_min_confluence_score": rcfg.gatekeeper_min_confluence_score,
                "session_utc": session_utc_label,
                "session_wib": session_wib_label,
                "models": {
                    "analyst": rcfg.gemini_analyst_model,
                    "news": rcfg.gemini_news_model,
                    "meta_brain": rcfg.gemini_brain_model,
                    "fallback": rcfg.gemini_fallback_model,
                },
                "llm": _sanitized_llm_info(rcfg),
                "auth_enabled": bool(rcfg.web_dashboard_token.strip()),
            },
            "accounts": accounts,
            "active_account": active_account,
            "scheduler": sched,
            "cooldown": cooldown_info,
            "readiness_notes": blockers,
            "gatekeeper": (smc_state or {}).get("gatekeeper") if isinstance(smc_state, dict) else None,
            "mt5_live": mt5_live,
            "smc_state": smc_state,
            "fsm_state": storage.get_fsm_state(),
            "effectiveness": storage.get_effectiveness_metrics(),
            "pnl": effective_pnl,
            "news": news_payload,
            "pnl_history": pnl_history,
            "cycles": cycles,
            "daily_trade_log_stats": daily_trade_log_stats,
            "proposals": proposals,
            "skill_categories": skill_categories,
            "skill_performance": storage.get_skill_performance(rcfg.account_tz_offset_hours),
            "agents": get_agents_roster(rcfg, storage, mt5_live, bool(sched["online"])),
            "cost": CostGovernor(storage, rcfg.account_tz_offset_hours).status(),
            "master_decisions": storage.get_master_decisions(limit=15),
            "pending_gm_order": storage.get_json_state("pending_gm_order"),
            "lessons": storage.list_agent_lessons(limit=25),
            "active_skill": active_skill,
            "logs": logs,
        }

    @app.get("/api/live-pulse", dependencies=[Depends(verify_token)])
    def live_pulse() -> dict[str, object]:
        """Lightweight 1-second endpoint for live quotes, open positions, PnL, and cooldown countdown."""
        rcfg = _runtime_cfg()
        now_utc = datetime.now(timezone.utc)
        mt5_live = _read_mt5_live(
            rcfg,
            mk_bridge,
            storage=storage,
            light=True,
            closed_cache=mt5_closed_cache,
            flight_slot=mt5_live_slot,
            switch_in_progress=switch_in_progress,
        )
        sched = _compute_scheduler_status(storage.get_scheduler_heartbeat())
        in_session = MoneyManagementAgent.is_within_session(
            now_utc, rcfg.session_start_utc, rcfg.session_end_utc
        )
        paused = storage.is_bot_paused()
        trading_mode = storage.get_trading_mode(rcfg.default_trading_mode)
        cooldown_info = _compute_live_cooldown(storage, rcfg, trading_mode, now_utc)
        skill_categories = skill_mgr.list_categories()
        smc_state = storage.get_smc_state()
        blockers = _compute_overview_blockers(
            rcfg=rcfg,
            storage=storage,
            mt5_live=mt5_live,
            sched=sched,
            trading_mode=trading_mode,
            paused=paused,
            in_session=in_session,
            now_utc=now_utc,
            skill_categories=skill_categories,
            smc_state=smc_state,
            cooldown_info=cooldown_info,
        )
        accounts = storage.list_mt5_accounts()
        active_account = next((a for a in accounts if a.get("is_active")), None)
        effective_pnl = _resolve_effective_pnl(
            storage, rcfg, mt5_live, active_account, accounts, now_utc
        )
        live_acc = mt5_live.get("account") or {}
        currency = (
            (str(live_acc.get("currency") or "").upper() if (mt5_live.get("connected") and live_acc) else "")
            or str((active_account or {}).get("currency") or "").upper()
            or str((effective_pnl or {}).get("currency") or "").upper()
            or "USD"
        )
        is_cent = bool(
            live_acc.get("is_cent")
            if mt5_live.get("connected") and live_acc
            else (
                (active_account or {}).get("is_cent")
                or MT5Bridge.detect_cent_account(
                    currency,
                    str((active_account or {}).get("server") or rcfg.mt5_server),
                    str((active_account or {}).get("symbol") or rcfg.mt5_symbol),
                )
            )
        )
        account_type = (
            str(live_acc.get("account_type") or "").upper()
            if mt5_live.get("connected") and live_acc
            else str((active_account or {}).get("account_type") or ("DEMO" if rcfg.demo_only else "REAL")).upper()
        )
        resolved_symbol = (
            str(live_acc.get("symbol") or "")
            if mt5_live.get("connected") and live_acc
            else rcfg.mt5_symbol
        ) or rcfg.mt5_symbol

        journal_all = storage.list_journal_entries(limit=500)
        journal_unreviewed = sum(
            1 for j in journal_all if not str(j.get("entry_reason") or "").strip()
        )
        return {
            "server_now_utc": now_utc.isoformat(),
            "symbol": resolved_symbol,
            "currency": currency,
            "is_cent": is_cent,
            "account_type": account_type,
            "trading_mode": trading_mode,
            "journal_count": len(journal_all),
            "journal_unreviewed": journal_unreviewed,
            "paused": paused,
            "in_session": in_session,
            "max_daily_loss_pct": rcfg.max_daily_loss_pct,
            "tz_offset_hours": rcfg.account_tz_offset_hours,
            "scheduler": sched,
            "cooldown": cooldown_info,
            "readiness_notes": blockers,
            "gatekeeper": (smc_state or {}).get("gatekeeper") if isinstance(smc_state, dict) else None,
            "mt5_live": {
                "connected": mt5_live.get("connected"),
                "error": mt5_live.get("error"),
                "account": mt5_live.get("account"),
                "market": mt5_live.get("market"),
                "open_positions": mt5_live.get("open_positions") or [],
            },
            "pnl": effective_pnl,
        }

    @app.get("/api/statistics", dependencies=[Depends(verify_token)])
    def account_statistics(
        range: str = Query(default="30d"),  # noqa: A002
    ) -> dict[str, object]:
        """Real-time comprehensive account statistics: equity curve, deposit/WD, win/loss, buy/sell, skills."""
        rcfg = _runtime_cfg()
        now_utc = datetime.now(timezone.utc)
        rk = str(range or "30d").strip().lower()
        days_map = {"today": 2, "7d": 8, "30d": 32, "90d": 92, "all": 365}
        if rk not in days_map:
            rk = "30d"
        fetch_days = days_map[rk]

        accounts = storage.list_mt5_accounts()
        active_account = next((a for a in accounts if a.get("is_active")), None)
        skill_categories = skill_mgr.list_categories()
        valid_skill_ids = {str(c["id"]) for c in skill_categories if c.get("id")}
        skill_perf = storage.get_skill_performance(rcfg.account_tz_offset_hours, now_utc=now_utc)
        pnl_snapshots = list(reversed(storage.get_pnl_history(limit=120)))

        connected = False
        err_msg: Optional[str] = None
        live_acc: Optional[dict[str, Any]] = None
        open_positions: list[dict[str, Any]] = []
        closed_trades: list[Any] = []
        balance_ops: list[dict[str, Any]] = []

        bridge = mk_bridge(rcfg)
        try:
            bridge.connect()
            connected = True
            live_acc = bridge.get_account_info()
            open_positions = bridge.get_open_positions(magic_only=False)
            acc_key = (
                int((live_acc or {}).get("login") or rcfg.mt5_login or 0),
                str((live_acc or {}).get("server") or rcfg.mt5_server or ""),
                fetch_days,
                len(open_positions),
            )
            now_mono = time.monotonic()
            cached = mt5_stats_cache.get("entry")
            if cached and cached.get("key") == acc_key and (now_mono - float(cached.get("ts", 0.0))) < 4.0:
                closed_trades = list(cached["trades"])
                balance_ops = list(cached["balance_ops"])
            else:
                closed_trades = bridge.get_closed_trades(
                    days=fetch_days, magic_only=False, all_symbols=True
                )
                if hasattr(bridge, "get_balance_operations"):
                    try:
                        balance_ops = bridge.get_balance_operations(days=365)
                    except Exception:
                        balance_ops = []
                mt5_stats_cache["entry"] = {
                    "key": acc_key,
                    "ts": now_mono,
                    "trades": list(closed_trades),
                    "balance_ops": list(balance_ops),
                }
        except Exception as exc:
            err_msg = str(exc)
            latest_pnl = storage.get_latest_pnl()
            if latest_pnl is not None:
                live_acc = {
                    "login": latest_pnl.account_login,
                    "balance": latest_pnl.balance,
                    "equity": latest_pnl.equity,
                    "currency": latest_pnl.currency,
                }
                closed_trades = list(latest_pnl.recent_trades or [])
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

        currency = (
            (str((live_acc or {}).get("currency") or "").upper())
            or str((active_account or {}).get("currency") or "").upper()
            or "USD"
        )
        is_cent = bool(
            (live_acc or {}).get("is_cent")
            or (active_account or {}).get("is_cent")
            or MT5Bridge.detect_cent_account(
                currency,
                str((live_acc or {}).get("server") or (active_account or {}).get("server") or rcfg.mt5_server),
                str((live_acc or {}).get("symbol") or (active_account or {}).get("symbol") or rcfg.mt5_symbol),
            )
        )
        account_type = str(
            (live_acc or {}).get("account_type")
            or (active_account or {}).get("account_type")
            or ("DEMO" if rcfg.demo_only else "REAL")
        ).upper()

        stats = build_account_statistics(
            trades=closed_trades,
            balance_ops=balance_ops,
            account_info=live_acc,
            open_positions=open_positions,
            skill_perf=skill_perf,
            skill_categories=skill_categories,
            pnl_snapshots=pnl_snapshots,
            tz_offset_hours=rcfg.account_tz_offset_hours,
            range_key=rk,
            now_utc=now_utc,
            infer_skill_fn=lambda cmt: _infer_category_from_comment(cmt, valid_skill_ids, default_id=""),
        )
        return {
            "connected": connected,
            "error": err_msg,
            "currency": currency,
            "is_cent": is_cent,
            "account_type": account_type,
            "tz_offset_hours": rcfg.account_tz_offset_hours,
            **stats,
        }

    @app.get("/api/news-statistics", dependencies=[Depends(verify_token)])
    def news_statistics(
        month: Optional[str] = Query(default=None),
        months: int = Query(default=3, ge=1, le=12),
        category: str = Query(default="ALL"),
        window_min: int = Query(default=60, ge=15, le=240),
        auto_sync: bool = Query(default=False),
    ) -> dict[str, object]:
        """High-Impact News trading statistics (NFP, FOMC, CPI, etc.) with calendar & PREV/CONS/ACT."""
        rcfg = _runtime_cfg()
        now_utc = datetime.now(timezone.utc)
        tz = timezone(timedelta(hours=rcfg.account_tz_offset_hours))
        now_local = now_utc.astimezone(tz)

        # Compute how many days of MT5 closed trades we need so shifted months are covered
        sel_year, sel_month = now_local.year, now_local.month
        if month:
            try:
                p = str(month).strip().split("-")
                if len(p) == 2 and 2000 <= int(p[0]) <= 2100 and 1 <= int(p[1]) <= 12:
                    sel_year, sel_month = int(p[0]), int(p[1])
            except ValueError:
                pass
        approx_months_back = max(0, (now_local.year - sel_year) * 12 + (now_local.month - sel_month)) + months
        fetch_days = max(35, min(400, approx_months_back * 32 + 10))

        accounts = storage.list_mt5_accounts()
        active_account = next((a for a in accounts if a.get("is_active")), None)

        connected = False
        err_msg: Optional[str] = None
        live_acc: Optional[dict[str, Any]] = None
        closed_trades: list[Any] = []

        bridge = mk_bridge(rcfg)
        try:
            bridge.connect()
            connected = True
            live_acc = bridge.get_account_info()
            acc_key = (
                int((live_acc or {}).get("login") or rcfg.mt5_login or 0),
                str((live_acc or {}).get("server") or rcfg.mt5_server or ""),
                fetch_days,
            )
            now_mono = time.monotonic()
            cached = mt5_news_trades_cache.get("entry")
            if cached and cached.get("key") == acc_key and (now_mono - float(cached.get("ts", 0.0))) < 5.0:
                closed_trades = list(cached["trades"])
            else:
                closed_trades = bridge.get_closed_trades(
                    days=fetch_days, magic_only=False, all_symbols=True
                )
                mt5_news_trades_cache["entry"] = {
                    "key": acc_key,
                    "ts": now_mono,
                    "trades": list(closed_trades),
                }
        except Exception as exc:
            err_msg = str(exc)
            latest_pnl = storage.get_latest_pnl()
            if latest_pnl is not None:
                live_acc = {
                    "login": latest_pnl.account_login,
                    "balance": latest_pnl.balance,
                    "equity": latest_pnl.equity,
                    "currency": latest_pnl.currency,
                }
                closed_trades = list(latest_pnl.recent_trades or [])
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

        stored_events = storage.list_news_events(limit=1500)
        if auto_sync or not stored_events:
            try:
                fetched = fetch_high_impact_usd_events(
                    now_utc,
                    include_adjacent_weeks=True,
                    force_refresh=auto_sync,
                )
                if fetched:
                    storage.upsert_news_events(fetched)
                    stored_events = storage.list_news_events(limit=1500)
            except Exception:
                pass

        currency = (
            (str((live_acc or {}).get("currency") or "").upper())
            or str((active_account or {}).get("currency") or "").upper()
            or "USD"
        )
        is_cent = bool(
            (live_acc or {}).get("is_cent")
            or (active_account or {}).get("is_cent")
            or MT5Bridge.detect_cent_account(
                currency,
                str((live_acc or {}).get("server") or (active_account or {}).get("server") or rcfg.mt5_server),
                str((live_acc or {}).get("symbol") or (active_account or {}).get("symbol") or rcfg.mt5_symbol),
            )
        )
        account_type = str(
            (live_acc or {}).get("account_type")
            or (active_account or {}).get("account_type")
            or ("DEMO" if rcfg.demo_only else "REAL")
        ).upper()

        payload = build_news_statistics(
            events=stored_events,
            trades=closed_trades,
            tz_offset_hours=rcfg.account_tz_offset_hours,
            month_str=month,
            range_months=months,
            category_filter=category,
            window_minutes=window_min,
            now_utc=now_utc,
        )
        return {
            "connected": connected,
            "error": err_msg,
            "currency": currency,
            "is_cent": is_cent,
            "account_type": account_type,
            "tz_offset_hours": rcfg.account_tz_offset_hours,
            "stored_events_total": len(stored_events),
            **payload,
        }

    @app.post("/api/news-statistics/sync", dependencies=[Depends(verify_token)])
    def sync_news_calendar_events() -> dict[str, object]:
        """Sync USD High-Impact events (last/this/next week) from ForexFactory into local SQLite."""
        now_utc = datetime.now(timezone.utc)
        fetched = fetch_high_impact_usd_events(
            now_utc, include_adjacent_weeks=True, force_refresh=True
        )
        synced = storage.upsert_news_events(fetched)
        return {
            "ok": True,
            "fetched_count": len(fetched),
            "synced_count": synced,
            "stored_events_total": len(storage.list_news_events(limit=1500)),
        }

    @app.post("/api/news-statistics/events", dependencies=[Depends(verify_token)])
    def upsert_news_event_endpoint(body: NewsEventUpsertRequest) -> dict[str, object]:
        """Add a new historical/upcoming news event or update PREV / CONS / ACT / notes."""
        rcfg = _runtime_cfg()
        tz = timezone(timedelta(hours=rcfg.account_tz_offset_hours))
        event_time_utc = (body.event_time_utc or "").strip()
        if not event_time_utc:
            d_str = (body.date_local or "").strip()
            t_str = (body.time_local or "19:30").strip()
            if not d_str:
                raise HTTPException(
                    status_code=400,
                    detail="Tanggal event (date_local) atau event_time_utc wajib diisi.",
                )
            try:
                if len(t_str) == 5:
                    t_str = f"{t_str}:00"
                dt_local = datetime.strptime(f"{d_str} {t_str}", "%Y-%m-%d %H:%M:%S").replace(tzinfo=tz)
                event_time_utc = dt_local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S+00:00")
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Format tanggal/jam tidak valid: {exc}") from exc

        raw_cat = (body.category or "").strip().upper()
        category = (
            raw_cat
            if raw_cat and raw_cat not in ("AUTO", "ALL")
            else classify_news_category(body.title)
        )
        slug = hashlib.sha1(body.title.strip().lower().encode("utf-8")).hexdigest()[:8]
        event_id = (body.event_id or "").strip() or f"{event_time_utc[:16]}_{category}_{slug}"

        record = {
            "event_id": event_id,
            "event_time_utc": event_time_utc,
            "category": category,
            "title": body.title.strip(),
            "country": "USD",
            "impact": (body.impact or "High").strip() or "High",
            "previous": (body.previous or "").strip(),
            "consensus": (body.consensus or "").strip(),
            "actual": (body.actual or "").strip(),
            "notes": (body.notes or "").strip(),
            "source": "manual",
        }
        storage.upsert_news_events([record])
        return {"ok": True, "event": record}

    @app.delete("/api/news-statistics/events/{event_id}", dependencies=[Depends(verify_token)])
    def delete_news_event_endpoint(event_id: str) -> dict[str, object]:
        deleted = storage.delete_news_event(event_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Event news tidak ditemukan.")
        return {"ok": True, "event_id": event_id}

    @app.get("/api/accounts", dependencies=[Depends(verify_token)])
    def list_accounts() -> dict[str, object]:
        accounts = storage.list_mt5_accounts()
        active = next((a for a in accounts if a.get("is_active")), None)
        return {
            "accounts": accounts,
            "active_account_id": active["account_id"] if active else None,
        }

    @app.post("/api/accounts", dependencies=[Depends(verify_token)])
    def save_account(body: AccountSaveRequest) -> dict[str, object]:
        existing = storage.get_mt5_account(body.account_id) if body.account_id else None
        effective_pw = body.password or (str(existing["password"]) if existing else "")
        if not effective_pw:
            raise HTTPException(status_code=400, detail="Password MT5 wajib diisi untuk akun baru.")

        verified_info: Optional[dict[str, Any]] = None
        effective_mode = (
            body.account_mode.strip().upper()
            if body.account_mode
            else ("AUTO" if body.auto_detect_mode else ("DEMO" if body.demo_only else "REAL"))
        )
        if effective_mode not in {"AUTO", "DEMO", "REAL"}:
            effective_mode = "AUTO"
        is_auto = body.auto_detect_mode or effective_mode == "AUTO"
        srv_lower = body.server.strip().lower()
        inferred_real = ("live" in srv_lower or "real" in srv_lower) and "demo" not in srv_lower
        detected_demo = False if (effective_mode == "REAL" or is_auto) else body.demo_only
        detected_type: Optional[str] = (
            "REAL"
            if (effective_mode == "REAL" or (is_auto and inferred_real))
            else ("DEMO" if body.demo_only else "REAL")
        )
        detected_currency: Optional[str] = None
        detected_cent: Optional[bool] = None
        detected_symbol = body.symbol.strip() or "XAUUSD"
        if detected_symbol.startswith("#") or "GOLDMAN" in detected_symbol.upper():
            detected_symbol = "XAUUSD"

        if body.activate and body.verify_connection:
            candidate_cfg = apply_account_profile(
                cfg,
                {
                    "login": body.login,
                    "password": effective_pw,
                    "server": body.server.strip(),
                    "symbol": detected_symbol,
                    "account_mode": effective_mode,
                    "demo_only": False if is_auto else (effective_mode == "DEMO"),
                },
            )
            try:
                verified_info = _verify_mt5_profile(candidate_cfg)
            except PermissionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Gagal login ke MT5 #{body.login} ({body.server}): {exc}",
                ) from exc

            if verified_info and (
                verified_info.get("login") is None or int(verified_info["login"]) == int(body.login)
            ):
                if is_auto:
                    detected_demo = bool(verified_info.get("is_demo", False))
                detected_type = str(
                    verified_info.get("account_type") or ("DEMO" if detected_demo else "REAL")
                ).upper()
                detected_currency = str(verified_info.get("currency") or "").upper() or None
                detected_cent = bool(
                    verified_info.get("is_cent")
                    or MT5Bridge.detect_cent_account(
                        detected_currency or "",
                        body.server.strip(),
                        str(verified_info.get("symbol") or detected_symbol),
                    )
                )
                if verified_info.get("symbol"):
                    detected_symbol = str(verified_info["symbol"])

        try:
            saved = storage.upsert_mt5_account(
                label=body.label,
                login=body.login,
                password=body.password,
                server=body.server,
                symbol=detected_symbol,
                demo_only=detected_demo,
                account_mode=effective_mode,
                account_type=detected_type,
                currency=detected_currency,
                is_cent=detected_cent,
                account_id=body.account_id,
                activate=body.activate,
            )
            if body.activate:
                _clear_mt5_caches()
            return {"ok": True, "account": saved, "account_info": verified_info}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/accounts/{account_id}/activate", dependencies=[Depends(verify_token)])
    def activate_account(
        account_id: str,
        body: Optional[AccountActivateRequest] = None,
    ) -> dict[str, object]:
        profile = storage.get_mt5_account(account_id)
        if profile is None:
            raise HTTPException(status_code=404, detail=f"Akun '{account_id}' tidak ditemukan.")

        verify = True if body is None else body.verify_connection
        auto_detect = (
            (False if body is None else body.auto_detect_mode)
            or str(profile.get("account_mode") or "").upper() == "AUTO"
        )
        verified_info: Optional[dict[str, Any]] = None
        if verify:
            probe_profile = dict(profile)
            if auto_detect:
                probe_profile["account_mode"] = "AUTO"
                probe_profile["demo_only"] = False
            candidate_cfg = apply_account_profile(cfg, probe_profile)
            try:
                verified_info = _verify_mt5_profile(candidate_cfg)
            except PermissionError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Gagal login ke MT5 #{profile['login']} ({profile['server']}): {exc}",
                ) from exc

        if verified_info and (
            verified_info.get("login") is None
            or int(verified_info["login"]) == int(profile["login"])
        ):
            is_demo_live = bool(verified_info.get("is_demo", profile.get("demo_only", True)))
            acct_type_live = str(
                verified_info.get("account_type") or ("DEMO" if is_demo_live else "REAL")
            ).upper()
            curr_live = str(verified_info.get("currency") or "").upper()
            is_cent_live = bool(
                verified_info.get("is_cent")
                or MT5Bridge.detect_cent_account(
                    curr_live,
                    str(profile.get("server") or ""),
                    str(verified_info.get("symbol") or profile.get("symbol") or ""),
                )
            )
            storage.sync_mt5_account_metadata(
                account_id,
                is_demo=is_demo_live,
                account_type=acct_type_live,
                currency=curr_live,
                is_cent=is_cent_live,
                symbol=str(verified_info.get("symbol") or "") or None,
                update_demo_only=auto_detect,
            )

        activated = storage.activate_mt5_account(account_id)
        _clear_mt5_caches()
        return {"ok": True, "account": activated, "account_info": verified_info}

    @app.delete("/api/accounts/{account_id}", dependencies=[Depends(verify_token)])
    def delete_account(account_id: str) -> dict[str, object]:
        try:
            deleted = storage.delete_mt5_account(account_id)
            if not deleted:
                raise HTTPException(status_code=404, detail=f"Akun '{account_id}' tidak ditemukan.")
            return {"ok": True}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/chart", dependencies=[Depends(verify_token)])
    def chart_data(
        tf: str = Query(default="M1"),
        bars: int = Query(default=70, ge=30, le=120),
    ) -> dict[str, object]:
        timeframe = tf.upper()
        if timeframe not in {"M1", "M5", "M15", "H1", "H4"}:
            raise HTTPException(status_code=400, detail="Timeframe harus M1, M5, M15, H1, atau H4.")

        def _fetch_chart_mt5() -> tuple[Any, dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
            bridge = mk_bridge(_runtime_cfg())
            try:
                bridge.connect()
                spec = bridge.get_symbol_spec()
                tick = bridge.get_tick(spec)
                fetch_bars = bars + (160 if timeframe == "H4" else 30)
                raw_rates = bridge.get_rates(timeframe, bars=fetch_bars)
                open_positions = bridge.get_open_positions(magic_only=False)
                return spec, tick, raw_rates, open_positions
            finally:
                try:
                    bridge.shutdown()
                except Exception:
                    pass

        try:
            spec, tick, raw_rates, open_positions = _run_with_timeout(
                _fetch_chart_mt5,
                timeout_sec=7.5,
                timeout_msg="Chart MT5 timeout (>7.5s).",
                flight_slot=mt5_chart_slot,
                flight_key=("chart", timeframe, int(bars)),
            )
        except Exception as exc:
            return {"connected": False, "error": str(exc), "timeframe": timeframe}

        visible = raw_rates[-bars:]
        closes = [float(r["close"]) for r in raw_rates]
        ema_fast_p = 9 if timeframe == "M1" else (50 if timeframe == "H4" else 20)
        ema_slow_p = 21 if timeframe == "M1" else (200 if timeframe == "H4" else 50)
        ema_fast_full = compute_ema_series(closes, ema_fast_p)
        ema_slow_full = compute_ema_series(closes, ema_slow_p)

        struct = detect_structure_bias(raw_rates, left=2, right=2)
        swings = detect_swings(visible, left=2, right=2)
        obs = detect_order_blocks(raw_rates, bias_filter=None, lookback=bars)
        fvgs = detect_fvgs(raw_rates, bias_filter=None, lookback=bars)
        used_ids = storage.get_used_poi_ids()
        pois = []
        if struct.bias in ("BULLISH", "BEARISH"):
            pois = find_active_poi_zones(raw_rates, struct.bias, used_ids, lookback=bars)

        snr = extract_snr_levels(raw_rates, min_gap_price=0.60 if timeframe == "M1" else 1.20)
        pa_markers = detect_price_action_markers(visible)
        overlays = collect_chart_overlays(
            raw_rates=raw_rates,
            visible_bars=visible,
            timeframe=timeframe,
            bid=float(tick["bid"]),
            ask=float(tick["ask"]),
            point=spec.point,
            digits=spec.digits,
        )
        vis_times = {int(c["time"]) for c in visible}
        rt_cfg = _runtime_cfg()

        # Build live Analyst & Gatekeeper Visual Confluence Overlay
        now_utc = datetime.now(timezone.utc)
        smc_state = storage.get_smc_state() or {}
        gk = dict(smc_state.get("gatekeeper") or {}) if isinstance(smc_state.get("gatekeeper"), dict) else {}
        trading_mode = storage.get_trading_mode(rt_cfg.default_trading_mode)
        is_paused = storage.is_bot_paused()
        cur_price = float(tick["bid"])
        digits = int(spec.digits)
        point = float(spec.point or 0.01)

        # Dealing Range & Equilibrium 50% (prefer live Gatekeeper range on M1/M5 if in price sync, else chart TF range)
        tf_window = raw_rates[-36:] if len(raw_rates) >= 36 else raw_rates
        tf_lo = min((float(r["low"]) for r in tf_window), default=cur_price - 1.0)
        tf_hi = max((float(r["high"]) for r in tf_window), default=cur_price + 1.0)
        gk_lo = gk.get("dealing_low")
        gk_hi = gk.get("dealing_high")
        use_gk_range = (
            timeframe in ("M1", "M5")
            and isinstance(gk_lo, (int, float))
            and isinstance(gk_hi, (int, float))
            and float(gk_hi) > float(gk_lo)
            and float(gk_lo) <= tf_hi + 2.0
            and float(gk_hi) >= tf_lo - 2.0
        )
        deal_lo = round(float(gk_lo), digits) if use_gk_range else round(tf_lo, digits)
        deal_hi = round(float(gk_hi), digits) if use_gk_range else round(tf_hi, digits)
        deal_span = max(deal_hi - deal_lo, 1e-6)
        eq_val = round((deal_lo + deal_hi) / 2.0, digits)
        pos_pct = round(max(0.0, min(100.0, ((cur_price - deal_lo) / deal_span) * 100.0)), 1)
        zone_lbl = "DISCOUNT" if pos_pct < 47.0 else ("PREMIUM" if pos_pct > 53.0 else "EQUILIBRIUM")

        # Anti-Pucuk Extension Ratio (EMA21 / ATR14)
        tf_atr14, tf_ema21 = _compute_tf_atr_ema21(raw_rates)
        if timeframe == "M1" and isinstance(gk.get("atr14_m1"), (int, float)) and float(gk["atr14_m1"]) > 0 and isinstance(gk.get("ema21"), (int, float)) and float(gk["ema21"]) > 0:
            ext_atr = float(gk["atr14_m1"])
            ext_ema = float(gk["ema21"])
        else:
            ext_atr = tf_atr14 if tf_atr14 > 0 else 0.5
            ext_ema = tf_ema21 if tf_ema21 > 0 else cur_price
        ext_ratio = round(abs(cur_price - ext_ema) / max(ext_atr, 1e-6), 2)
        max_ext = float(gk.get("max_extension_atr") or rt_cfg.gatekeeper_max_extension_atr)
        ext_status = "OVEREXTENDED" if ext_ratio > max_ext else ("STRETCHED" if ext_ratio >= max_ext * 0.78 else "SAFE")

        # Structure & Clusters
        h1_bias = str(smc_state.get("h1_bias") or (struct.bias if timeframe == "H1" else "NEUTRAL")).upper()
        m5_bias = str(smc_state.get("m5_bias") or (struct.bias if timeframe == "M5" else "NEUTRAL")).upper()
        htf_regime = str(gk.get("htf_regime") or ("TRENDING" if (h1_bias in ("BULLISH", "BEARISH") and m5_bias == h1_bias) else "RANGING")).upper()
        clusters_raw = gk.get("clusters") if isinstance(gk.get("clusters"), dict) else {}
        clusters: dict[str, Any] = {k: v for k, v in clusters_raw.items() if isinstance(v, dict)}
        if "BIAS" not in clusters:
            b_dir = "BUY" if h1_bias == "BULLISH" else ("SELL" if h1_bias == "BEARISH" else ("BUY" if m5_bias == "BULLISH" else ("SELL" if m5_bias == "BEARISH" else "NEUTRAL")))
            clusters["BIAS"] = {"direction": b_dir, "confidence": 0.85 if (h1_bias == m5_bias and b_dir != "NEUTRAL") else (0.72 if b_dir != "NEUTRAL" else 0.0), "skill_id": "htf_structure"}

        # Active Armed Retrace & Touched Zones (adjust TTL slightly by state age if stale)
        state_age_sec = 0.0
        upd_raw = smc_state.get("updated_at_utc") or smc_state.get("aggressive_wait_updated_at_utc")
        if upd_raw:
            try:
                upd_dt = datetime.fromisoformat(str(upd_raw).replace("Z", "+00:00"))
                if upd_dt.tzinfo is None:
                    upd_dt = upd_dt.replace(tzinfo=timezone.utc)
                state_age_sec = max(0.0, (now_utc - upd_dt).total_seconds())
            except ValueError:
                state_age_sec = 0.0

        armed_retrace = None
        if isinstance(gk.get("armed_retrace"), dict):
            ar = dict(gk["armed_retrace"])
            rem = max(0, int(float(ar.get("expires_in_sec") or 0) - state_age_sec))
            if rem > 0 and ar.get("target_price"):
                ar["expires_in_sec"] = rem
                armed_retrace = ar

        active_touched_zones: list[dict[str, Any]] = []
        raw_tz = gk.get("active_touched_zones")
        if isinstance(raw_tz, dict):
            for z_side, z_info in raw_tz.items():
                if not isinstance(z_info, dict):
                    continue
                rem = max(0, int(float(z_info.get("expires_in_sec") or 0) - state_age_sec))
                if rem > 0:
                    active_touched_zones.append({
                        "side": str(z_info.get("side") or z_side).upper(),
                        "zone_id": str(z_info.get("zone_id") or ""),
                        "category_id": str(z_info.get("category_id") or ""),
                        "category_name": str(z_info.get("category_name") or z_info.get("category_id") or "POI"),
                        "zone_low": round(float(z_info.get("zone_low") or 0.0), digits),
                        "zone_high": round(float(z_info.get("zone_high") or 0.0), digits),
                        "retrace_price": round(float(z_info.get("retrace_price") or 0.0), digits) if z_info.get("retrace_price") else None,
                        "expires_in_sec": rem,
                    })

        # Planned Setup (Priority: 1. Armed Retrace -> 2. Pending GM Order -> 3. Recent Analyst/Cycle BUY/SELL)
        planned_setup: Optional[dict[str, Any]] = None
        if armed_retrace is not None:
            side = str(armed_retrace.get("side") or "").upper()
            ep = float(armed_retrace["target_price"])
            min_sl_px = rt_cfg.min_sl_points * point
            max_sl_px = float(rt_cfg.max_sl_price_distance)
            pad_px = max(0.35 * ext_atr, 15.0 * point)
            if side == "BUY":
                anchor_sl = float(armed_retrace.get("sl_anchor_low") or armed_retrace.get("zone_low") or (ep - min_sl_px)) - pad_px
                sl_dist = min(max_sl_px, max(min_sl_px, abs(ep - anchor_sl)))
                sl_px = round(ep - sl_dist, digits)
                tp_px = round(ep + sl_dist * rt_cfg.min_rr_ratio, digits)
            else:
                anchor_sl = float(armed_retrace.get("sl_anchor_high") or armed_retrace.get("zone_high") or (ep + min_sl_px)) + pad_px
                sl_dist = min(max_sl_px, max(min_sl_px, abs(anchor_sl - ep)))
                sl_px = round(ep + sl_dist, digits)
                tp_px = round(ep - sl_dist * rt_cfg.min_rr_ratio, digits)
            planned_setup = {
                "source": "ARMED_RETRACE",
                "side": side,
                "setup_name": str(armed_retrace.get("category_name") or armed_retrace.get("category_id") or "Armed Retrace"),
                "entry_price": round(ep, digits),
                "stop_loss": sl_px,
                "take_profit": tp_px,
                "rr_ratio": round(rt_cfg.min_rr_ratio, 2),
                "tolerance_price": float(armed_retrace.get("tolerance_price") or 0.0),
                "expires_in_sec": int(armed_retrace["expires_in_sec"]),
                "reason": str(armed_retrace.get("note") or ""),
            }
        else:
            pending_gm = storage.get_json_state("pending_gm_order")
            if isinstance(pending_gm, dict) and str(pending_gm.get("action") or "").upper() in ("BUY", "SELL"):
                exp_raw = pending_gm.get("expires_at_utc")
                still_valid = True
                rem_gm = 0
                if exp_raw:
                    try:
                        exp_dt = datetime.fromisoformat(str(exp_raw).replace("Z", "+00:00"))
                        if exp_dt.tzinfo is None:
                            exp_dt = exp_dt.replace(tzinfo=timezone.utc)
                        rem_gm = int((exp_dt - now_utc).total_seconds())
                        still_valid = rem_gm > 0
                    except ValueError:
                        still_valid = False
                if still_valid and pending_gm.get("entry_price") and pending_gm.get("stop_loss") and pending_gm.get("take_profit"):
                    ep = float(pending_gm["entry_price"])
                    sl_px = float(pending_gm["stop_loss"])
                    tp_px = float(pending_gm["take_profit"])
                    sl_d = abs(ep - sl_px)
                    rr = round(abs(tp_px - ep) / sl_d, 2) if sl_d > 0 else 0.0
                    planned_setup = {
                        "source": "PENDING_GM",
                        "side": str(pending_gm["action"]).upper(),
                        "setup_name": str(pending_gm.get("setup_name") or "GM Pending Setup"),
                        "entry_price": round(ep, digits),
                        "stop_loss": round(sl_px, digits),
                        "take_profit": round(tp_px, digits),
                        "rr_ratio": rr,
                        "expires_in_sec": max(0, rem_gm),
                        "reason": str(pending_gm.get("reasoning") or pending_gm.get("summary") or ""),
                    }

        if planned_setup is None:
            # Fallback to latest BUY/SELL Technical Analyst proposal or Cycle run (within 90 mins & near current market)
            max_plan_dist = max(25.0, ext_atr * 25.0)
            for cyc in storage.get_recent_cycles(limit=8):
                act = str(cyc.get("action") or "").upper()
                if act not in ("BUY", "SELL"):
                    continue
                sig = cyc.get("signal") if isinstance(cyc.get("signal"), dict) else {}
                ep = sig.get("entry_price")
                sl_px = sig.get("stop_loss")
                tp_px = sig.get("take_profit")
                if not (ep and sl_px and tp_px):
                    continue
                if abs(float(ep) - cur_price) > max_plan_dist:
                    continue
                age_min = 0
                c_time = cyc.get("created_at_utc")
                if c_time:
                    try:
                        c_dt = datetime.fromisoformat(str(c_time).replace("Z", "+00:00"))
                        if c_dt.tzinfo is None:
                            c_dt = c_dt.replace(tzinfo=timezone.utc)
                        age_min = max(0, int((now_utc - c_dt).total_seconds() // 60))
                        if age_min > 90:
                            continue
                    except ValueError:
                        pass
                sl_d = abs(float(ep) - float(sl_px))
                rr = round(abs(float(tp_px) - float(ep)) / sl_d, 2) if sl_d > 0 else 0.0
                planned_setup = {
                    "source": "ANALYST_PLAN",
                    "side": act,
                    "setup_name": str(cyc.get("setup_name") or sig.get("setup_name") or "Analyst Plan"),
                    "entry_price": round(float(ep), digits),
                    "stop_loss": round(float(sl_px), digits),
                    "take_profit": round(float(tp_px), digits),
                    "rr_ratio": rr,
                    "age_minutes": age_min,
                    "reason": str(sig.get("reasoning") or ""),
                }
                break

        # Opposing Wall (only show if within visible price vicinity)
        opposing_wall = None
        opp_px = gk.get("opposing_wall_price")
        if isinstance(opp_px, (int, float)) and abs(float(opp_px) - cur_price) <= max(25.0, ext_atr * 25.0):
            opposing_wall = {
                "price": round(float(opp_px), digits),
                "dist_atr": gk.get("dist_to_opposing_atr"),
            }

        # News Status Summary
        latest_news = storage.get_latest_news()
        m_cfg_now = merge_master_settings(storage.get_json_state("master_agent_settings"))
        allow_blackout = bool((m_cfg_now.get("modes") or {}).get(trading_mode, {}).get("allow_news_blackout", False))
        news_summary = {
            "risk_level": latest_news.risk_level if latest_news else "LOW",
            "macro_bias": latest_news.macro_bias if latest_news else "NEUTRAL",
            "block_new_trades": bool(latest_news.block_new_trades) if latest_news else False,
            "blackout_overridden": bool(latest_news and latest_news.block_new_trades and allow_blackout),
        }

        # Clean 1-line live headline of what MultiTrade is actively doing
        wait_cat = str(smc_state.get("aggressive_wait_category") or "")
        wait_reason = str(smc_state.get("aggressive_wait_reason") or gk.get("last_reason") or "")
        gk_stage = str(gk.get("stage") or ("WAIT_RETRACE_OR_SWEEP" if armed_retrace else "BIAS_READY"))
        if is_paused:
            headline = "Bot dalam status PAUSE — analisis chart tetap live, eksekusi ditahan."
        elif armed_retrace is not None:
            headline = (
                f"ARMED RETRACE {armed_retrace['side']} @ {float(armed_retrace['target_price']):.{digits}f} "
                f"(TTL {armed_retrace['expires_in_sec']}s) — menunggu pullback & konfirmasi rejection."
            )
        elif active_touched_zones:
            tz0 = active_touched_zones[0]
            headline = (
                f"Harga menyentuh POI {tz0['side']} ({tz0['category_name']} "
                f"{tz0['zone_low']:.{digits}f}–{tz0['zone_high']:.{digits}f}) — menunggu konfirmasi Layer-3 Trigger."
            )
        elif wait_reason:
            headline = wait_reason[:150]
        elif h1_bias in ("BULLISH", "BEARISH"):
            target_zone = "Discount (< Eq 50%)" if h1_bias == "BULLISH" else "Premium (> Eq 50%)"
            headline = f"Memantau peluang searah H1 {h1_bias} ({htf_regime}) di area {target_zone}."
        else:
            headline = f"Memindai struktur {timeframe} & zona POI ({len(pois)} zona aktif)."

        analyst_overlay = {
            "trading_mode": trading_mode,
            "paused": is_paused,
            "stage": gk_stage,
            "htf_regime": htf_regime,
            "h1_bias": h1_bias,
            "m5_bias": m5_bias,
            "htf_aligned": bool(smc_state.get("htf_aligned", h1_bias in ("BULLISH", "BEARISH") and h1_bias == m5_bias)),
            "score": round(float(gk.get("last_score") or 0.0), 2),
            "min_confluence_score": round(float(gk.get("min_confluence_score") or rt_cfg.gatekeeper_min_confluence_score), 2),
            "dealing_range": {
                "low": deal_lo,
                "high": deal_hi,
                "equilibrium": eq_val,
                "pos_pct": pos_pct,
                "zone": zone_lbl,
                "source": "GATEKEEPER" if use_gk_range else timeframe,
            },
            "extension": {
                "ratio": ext_ratio,
                "max_ratio": round(max_ext, 2),
                "ema21": round(ext_ema, digits),
                "atr14": round(ext_atr, max(digits, 3)),
                "status": ext_status,
            },
            "clusters": clusters,
            "armed_retrace": armed_retrace,
            "active_touched_zones": active_touched_zones,
            "active_pois": (smc_state.get("active_pois") or [])[:5],
            "opposing_wall": opposing_wall,
            "planned_setup": planned_setup,
            "news": news_summary,
            "wait_category": wait_cat,
            "wait_reason": wait_reason,
            "last_action": gk.get("last_action"),
            "last_code": gk.get("last_code"),
            "headline": headline,
        }

        return {
            "connected": True,
            "symbol": spec.name,
            "timeframe": timeframe,
            "digits": spec.digits,
            "tick": tick,
            "candles": visible,
            "ema_fast": ema_fast_full[-len(visible):],
            "ema_slow": ema_slow_full[-len(visible):],
            "ema_fast_period": ema_fast_p,
            "ema_slow_period": ema_slow_p,
            "structure": {
                "bias": struct.bias,
                "last_event": struct.last_event,
                "swings": [
                    {"time": s.time, "price": round(s.price, spec.digits), "kind": s.kind}
                    for s in swings
                ],
            },
            "obs": [
                {"bias": z.bias, "time": z.time, "low": round(z.low, spec.digits), "high": round(z.high, spec.digits)}
                for z in obs
                if z.time in vis_times or z.time >= int(visible[0]["time"])
            ][-8:],
            "fvgs": [
                {"bias": z.bias, "time": z.time, "low": round(z.low, spec.digits), "high": round(z.high, spec.digits)}
                for z in fvgs
                if z.time in vis_times or z.time >= int(visible[0]["time"])
            ][-8:],
            "pois": [
                {"bias": p.bias, "low": round(p.low, spec.digits), "high": round(p.high, spec.digits)}
                for p in pois[:5]
            ],
            "snr": snr,
            "price_action": pa_markers,
            "candlestick_patterns": overlays["candlestick_patterns"],
            "chart_patterns": overlays["chart_patterns"],
            "rbr_dbd": overlays["rbr_dbd_zones"],
            "open_positions": open_positions,
            "analyst_overlay": analyst_overlay,
        }

    @app.get("/api/pnl/recap", dependencies=[Depends(verify_token)])
    def pnl_recap(
        month: Optional[str] = Query(default=None, description="YYYY-MM"),
        days: int = Query(default=120, ge=30, le=365),
        source: str = Query(default="all", description="all | live | backtest"),
    ) -> dict[str, object]:
        """Return real-time Daily, Weekly, Monthly recaps and Monthly PnL Calendar."""
        src = source.strip().lower()
        if src not in {"all", "live", "backtest"}:
            src = "all"
        bt_trades = storage.get_backtest_trades(days=days)
        bt_runs = storage.list_backtest_runs(limit=10)
        available_skills = [
            {
                "id": c["id"],
                "name": c["name"],
                "enabled": bool(c.get("enabled")),
                "weight": int(c.get("weight", 5)),
                "backtestable": c["id"] in HistoricalBacktester.BACKTESTABLE_IDS,
            }
            for c in skill_mgr.list_categories()
        ]

        def _pick_trades(live_list: list[Any]) -> list[Any]:
            if src == "live":
                return live_list
            if src == "backtest":
                return bt_trades
            return sorted([*live_list, *bt_trades], key=lambda t: t.time_utc, reverse=True)

        bridge = mk_bridge(_runtime_cfg())
        try:
            bridge.connect()
            acc = bridge.get_account_info()
            currency = str(acc.get("currency") or "USD")
            live_trades = bridge.get_closed_trades(
                days=days, magic_only=False, all_symbols=True
            )
            combined = _pick_trades(live_trades)
            recap = build_period_recaps_and_calendar(
                combined,
                tz_offset_hours=cfg.account_tz_offset_hours,
                month_str=month,
            )
            return {
                "connected": True,
                "currency": currency,
                "account_balance": round(float(acc["balance"]), 2),
                "account_equity": round(float(acc["equity"]), 2),
                "source": src,
                "live_trade_count": len(live_trades),
                "backtest_trade_count": len(bt_trades),
                "backtest_runs": bt_runs,
                "available_skills": available_skills,
                **recap,
            }
        except Exception as exc:
            latest = storage.get_latest_pnl()
            active_acc = storage.get_active_mt5_account()
            all_accs = storage.list_mt5_accounts()
            matches_active = (
                latest is not None
                and (
                    active_acc is None
                    or (
                        latest.account_login is not None
                        and int(latest.account_login) == int(active_acc["login"])
                    )
                    or (latest.account_login is None and len(all_accs) <= 1)
                )
            )
            live_fallback = latest.recent_trades if matches_active and latest else []
            combined = _pick_trades(live_fallback)
            recap = build_period_recaps_and_calendar(
                combined,
                tz_offset_hours=cfg.account_tz_offset_hours,
                month_str=month,
            )
            fallback_curr = (
                (str(active_acc.get("currency") or "").upper() if active_acc else "")
                or (latest.currency if matches_active and latest else "")
                or (str(bt_runs[0]["currency"]) if bt_runs else "USD")
            )
            return {
                "connected": False,
                "error": str(exc),
                "currency": fallback_curr,
                "source": src,
                "live_trade_count": len(live_fallback),
                "backtest_trade_count": len(bt_trades),
                "backtest_runs": bt_runs,
                "available_skills": available_skills,
                **recap,
            }
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

    @app.post("/api/control/pause", dependencies=[Depends(verify_token)])
    def set_pause(body: PauseRequest) -> dict[str, object]:
        storage.set_bot_paused(body.paused)
        return {"paused": storage.is_bot_paused()}

    @app.post("/api/control/mode", dependencies=[Depends(verify_token)])
    def set_trading_mode(body: TradingModeRequest) -> dict[str, object]:
        try:
            mode = storage.set_trading_mode(body.mode)
            return {"trading_mode": mode}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/skill/active", dependencies=[Depends(verify_token)])
    def update_active_skill(body: SkillUpdateRequest) -> dict[str, object]:
        if cfg.active_skill_path.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            backup_path = cfg.backups_dir / f"xauusd_h1_m5_m1_{stamp}.md"
            shutil.copy2(cfg.active_skill_path, backup_path)
        cfg.active_skill_path.write_text(body.content, encoding="utf-8")
        return {"ok": True, "path": str(cfg.active_skill_path)}

    @app.get("/api/skills/categories", dependencies=[Depends(verify_token)])
    def list_skill_categories() -> dict[str, object]:
        return {"categories": skill_mgr.list_categories()}

    @app.post("/api/skills/categories", dependencies=[Depends(verify_token)])
    def create_skill_category(body: CategoryCreateRequest) -> dict[str, object]:
        try:
            cat = skill_mgr.create_category(
                category_id=body.id,
                name=body.name,
                description=body.description,
                markdown=body.markdown,
                weight=body.weight,
                use_in_aggressive=body.use_in_aggressive,
                use_in_conservative=body.use_in_conservative,
            )
            return {"ok": True, "category": cat}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.put("/api/skills/categories/{category_id}", dependencies=[Depends(verify_token)])
    def update_skill_category(category_id: str, body: CategoryUpdateRequest) -> dict[str, object]:
        try:
            cat = skill_mgr.update_category(
                category_id,
                name=body.name,
                description=body.description,
                enabled=body.enabled,
                use_in_aggressive=body.use_in_aggressive,
                use_in_conservative=body.use_in_conservative,
                weight=body.weight,
                params=body.params,
                markdown=body.markdown,
            )
            return {"ok": True, "category": cat}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/positions/bulk-modify", dependencies=[Depends(verify_token)])
    def bulk_modify_positions(body: BulkModifyPositionsRequest) -> dict[str, object]:
        if body.stop_loss is None and body.take_profit is None:
            raise HTTPException(status_code=400, detail="Isi minimal Stop Loss atau Take Profit.")
        side_filter = str(body.side or "ALL").strip().upper()
        if side_filter not in {"ALL", "BUY", "SELL"}:
            raise HTTPException(status_code=400, detail="Filter side harus ALL, BUY, atau SELL.")
        if body.stop_loss is not None and body.stop_loss < 0:
            raise HTTPException(status_code=400, detail="Stop Loss tidak boleh negatif.")
        if body.take_profit is not None and body.take_profit < 0:
            raise HTTPException(status_code=400, detail="Take Profit tidak boleh negatif.")

        bridge = mk_bridge(_runtime_cfg())
        try:
            bridge.connect()
            positions = bridge.get_open_positions(magic_only=False)
            targets = [
                p
                for p in positions
                if side_filter == "ALL" or str(p.get("type") or "").upper() == side_filter
            ]
            updated = 0
            skipped = 0
            failed: list[str] = []
            for p in targets:
                ticket = int(p["ticket"])
                cur_sl = float(p.get("sl") or 0.0)
                cur_tp = float(p.get("tp") or 0.0)
                sl_same = body.stop_loss is None or abs(float(body.stop_loss) - cur_sl) < 1e-4
                tp_same = body.take_profit is None or abs(float(body.take_profit) - cur_tp) < 1e-4
                if sl_same and tp_same:
                    skipped += 1
                    continue
                try:
                    res = bridge.modify_position_sl_tp(ticket, body.stop_loss, body.take_profit)
                    if res.executed:
                        updated += 1
                    elif int(res.retcode or 0) == 10025 or "no change" in str(res.comment or "").lower():
                        skipped += 1
                    else:
                        failed.append(f"#{ticket}: {res.comment or res.retcode}")
                except Exception as exc:
                    failed.append(f"#{ticket}: {exc}")

            return {
                "ok": len(failed) == 0,
                "side": side_filter,
                "total_matched": len(targets),
                "updated": updated,
                "skipped": skipped,
                "failed": failed,
            }
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

    @app.post("/api/positions/{ticket}/close", dependencies=[Depends(verify_token)])
    def close_position(ticket: int) -> dict[str, object]:
        bridge = mk_bridge(_runtime_cfg())
        try:
            bridge.connect()
            res = bridge.close_position(ticket)
            return {"ok": res.executed, "execution": res.model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

    @app.post("/api/positions/{ticket}/modify", dependencies=[Depends(verify_token)])
    def modify_position(ticket: int, body: ModifyPositionRequest) -> dict[str, object]:
        bridge = mk_bridge(_runtime_cfg())
        try:
            bridge.connect()
            res = bridge.modify_position_sl_tp(ticket, body.stop_loss, body.take_profit)
            return {"ok": res.executed, "execution": res.model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

    @app.post("/api/proposals/{proposal_id}/promote", dependencies=[Depends(verify_token)])
    def promote_proposal(proposal_id: str) -> dict[str, object]:
        orch = TradingOrchestrator(cfg)
        try:
            active_path = orch.promote_skill(proposal_id)
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"status": "APPROVED", "active_skill_path": active_path}

    @app.post("/api/proposals/{proposal_id}/reject", dependencies=[Depends(verify_token)])
    def reject_proposal(proposal_id: str) -> dict[str, object]:
        row = storage.get_proposal(proposal_id)
        if row is None:
            raise HTTPException(status_code=404, detail=f"Proposal '{proposal_id}' tidak ditemukan.")
        storage.mark_proposal_status(proposal_id, "REJECTED")
        return {"status": "REJECTED", "proposal_id": proposal_id}

    @app.post("/api/actions/news-check", dependencies=[Depends(verify_token)])
    def trigger_news_check() -> dict[str, object]:
        orch = TradingOrchestrator(_runtime_cfg())
        try:
            res = orch.run_news_research()
            return {"ok": True, "news": res.model_dump()}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.post("/api/actions/pnl-report", dependencies=[Depends(verify_token)])
    def trigger_pnl_report() -> dict[str, object]:
        orch = TradingOrchestrator(_runtime_cfg())
        try:
            snap = orch.run_pnl_monitor()
            return {"ok": True, "pnl": snap.model_dump()}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            orch.mt5.shutdown()

    @app.post("/api/actions/backtest", dependencies=[Depends(verify_token)])
    def run_historical_backtest(body: BacktestRequest) -> dict[str, object]:
        tz_local = timezone(timedelta(hours=cfg.account_tz_offset_hours))
        try:
            if body.date_from and body.date_to:
                dt_from = (
                    datetime.strptime(body.date_from, "%Y-%m-%d")
                    .replace(tzinfo=tz_local)
                    .astimezone(timezone.utc)
                )
                dt_to = (
                    datetime.strptime(body.date_to, "%Y-%m-%d")
                    .replace(hour=23, minute=59, second=59, tzinfo=tz_local)
                    .astimezone(timezone.utc)
                )
            else:
                dt_to = datetime.now(timezone.utc)
                dt_from = dt_to - timedelta(days=body.days)
            if dt_to <= dt_from:
                raise ValueError("date_to harus lebih besar dari date_from.")
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        if body.clear_previous:
            storage.clear_backtest_data()

        rcfg = _runtime_cfg()
        bridge = mk_bridge(rcfg)
        try:
            bridge.connect()
            bt = HistoricalBacktester(rcfg, storage)
            result = bt.run(
                date_from_utc=dt_from,
                date_to_utc=dt_to,
                mode=body.mode,
                categories=body.categories,
                spread_points=body.spread_points,
                bridge=bridge,
            )
            return {"ok": True, "backtest": result}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

    @app.delete("/api/backtest/clear", dependencies=[Depends(verify_token)])
    def clear_historical_backtest() -> dict[str, object]:
        deleted = storage.clear_backtest_data()
        return {"ok": True, "deleted_trades": deleted}

    @app.post("/api/actions/run-once", dependencies=[Depends(verify_token)])
    def trigger_run_once(body: RunOnceRequest) -> dict[str, object]:
        orch = TradingOrchestrator(_runtime_cfg())
        try:
            res = orch.run_trading_cycle(bypass_prefilter=body.bypass_prefilter)
            return {"ok": True, "result": res}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            orch.mt5.shutdown()

    @app.post("/api/actions/evolve-skill", dependencies=[Depends(verify_token)])
    def trigger_evolve_skill() -> dict[str, object]:
        orch = TradingOrchestrator(_runtime_cfg())
        try:
            res = orch.run_meta_brain()
            return {"ok": True, "proposal": res}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc
        finally:
            orch.mt5.shutdown()

    def _optional_gemini(rcfg: Optional[Settings] = None) -> Optional[GeminiStructuredClient]:
        target = rcfg or _runtime_cfg()
        key = (target.gemini_api_key or "").strip()
        if not key or key == "your_gemini_api_key_here":
            return None
        try:
            return GeminiStructuredClient(
                key,
                fallback_model=target.gemini_fallback_model,
                provider=target.llm_provider,
                base_url=target.llm_base_url,
            )
        except Exception:
            return None

    @app.get("/api/llm/settings", dependencies=[Depends(verify_token)])
    def get_llm_settings_api() -> dict[str, object]:
        return _sanitized_llm_info(_runtime_cfg())

    @app.post("/api/llm/models", dependencies=[Depends(verify_token)])
    def list_llm_models_api(body: Optional[LlmModelsFetchRequest] = None) -> dict[str, object]:
        rcfg = _runtime_cfg()
        req = body or LlmModelsFetchRequest(
            provider=rcfg.llm_provider, base_url=rcfg.llm_base_url, api_key=""
        )
        effective_key = req.api_key.strip() or rcfg.gemini_api_key
        try:
            return GeminiStructuredClient.list_available_models(
                effective_key,
                provider=req.provider,
                base_url=req.base_url,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Gagal memuat daftar model: {exc}") from exc

    @app.put("/api/llm/settings", dependencies=[Depends(verify_token)])
    def update_llm_settings_api(body: LlmSettingsUpdateRequest) -> dict[str, object]:
        rcfg = _runtime_cfg()
        effective_key = body.api_key.strip() or rcfg.gemini_api_key
        if not effective_key or effective_key == "your_gemini_api_key_here":
            raise HTTPException(status_code=400, detail="API Key wajib diisi.")

        test_reply: Optional[str] = None
        if body.test_connection:
            try:
                client = GeminiStructuredClient(
                    effective_key,
                    fallback_model=body.fallback_model.strip(),
                    provider=body.provider,
                    base_url=body.base_url,
                )
                with llm_agent("system", "connection_test"):
                    test_reply = client.generate_text(
                        model=body.news_model.strip(),
                        system_instruction="Respond briefly.",
                        prompt="Reply with OK",
                        temperature=0.0,
                    )
            except Exception as exc:
                raise HTTPException(
                    status_code=400,
                    detail=f"Tes koneksi AI gagal: {exc}",
                ) from exc

        storage.save_llm_settings(
            provider=body.provider,
            base_url=body.base_url,
            api_key=effective_key,
            analyst_model=body.analyst_model,
            news_model=body.news_model,
            brain_model=body.brain_model,
            fallback_model=body.fallback_model,
        )
        return {
            "ok": True,
            "llm": _sanitized_llm_info(_runtime_cfg()),
            "test_reply": test_reply,
        }

    @app.get("/api/guardrails", dependencies=[Depends(verify_token)])
    def get_guardrails_api() -> dict[str, object]:
        rcfg = _runtime_cfg()
        return {
            "guardrails": extract_guardrails_snapshot(rcfg),
            "defaults": extract_guardrails_snapshot(cfg),
            "tz_offset_hours": rcfg.account_tz_offset_hours,
            "has_overrides": storage.get_guardrails_settings() is not None,
        }

    @app.put("/api/guardrails", dependencies=[Depends(verify_token)])
    def update_guardrails_api(body: GuardrailsUpdateRequest) -> dict[str, object]:
        payload = body.model_dump(exclude_none=True)
        cleaned = sanitize_guardrails_payload(payload)
        if not cleaned:
            raise HTTPException(status_code=400, detail="Tidak ada parameter guardrail yang valid untuk disimpan.")
        storage.save_guardrails_settings(cleaned)
        if cleaned.get("allow_second_entry_only_if_be") is False:
            clear_stale_wait_category(storage, {"BE_GUARD"})
        rcfg = _runtime_cfg()
        return {
            "ok": True,
            "guardrails": extract_guardrails_snapshot(rcfg),
            "defaults": extract_guardrails_snapshot(cfg),
            "has_overrides": True,
        }

    @app.delete("/api/guardrails", dependencies=[Depends(verify_token)])
    def reset_guardrails_api() -> dict[str, object]:
        storage.reset_guardrails_settings()
        rcfg = _runtime_cfg()
        return {
            "ok": True,
            "guardrails": extract_guardrails_snapshot(rcfg),
            "defaults": extract_guardrails_snapshot(cfg),
            "has_overrides": False,
        }

    @app.get("/api/master/settings", dependencies=[Depends(verify_token)])
    def get_master_settings_api() -> dict[str, object]:
        rcfg = _runtime_cfg()
        return {
            "settings": merge_master_settings(storage.get_master_settings_raw()),
            "defaults": DEFAULT_MASTER_SETTINGS,
            "decisions": storage.get_master_decisions(limit=20),
            "trading_mode": storage.get_trading_mode(rcfg.default_trading_mode),
            "skills": [
                {"id": c["id"], "name": c["name"], "enabled": bool(c.get("enabled"))}
                for c in skill_mgr.list_categories()
            ],
        }

    @app.put("/api/master/settings", dependencies=[Depends(verify_token)])
    def update_master_settings_api(body: MasterSettingsUpdateRequest) -> dict[str, object]:
        current = merge_master_settings(storage.get_master_settings_raw())
        updated = apply_master_update(
            current, {"enabled": body.enabled, "modes": body.modes or {}}
        )
        storage.save_master_settings_raw(updated)
        clear_stale_news_blackout_wait(storage, "AGGRESSIVE")
        return {"ok": True, "settings": updated}

    @app.get("/api/agents", dependencies=[Depends(verify_token)])
    def list_agents() -> dict[str, object]:
        rcfg = _runtime_cfg()
        mt5_live = _read_mt5_live(
            rcfg,
            mk_bridge,
            storage=storage,
            light=True,
            closed_cache=mt5_closed_cache,
            flight_slot=mt5_live_slot,
            switch_in_progress=switch_in_progress,
        )
        sched = _compute_scheduler_status(storage.get_scheduler_heartbeat())
        return {
            "agents": get_agents_roster(rcfg, storage, mt5_live, bool(sched["online"])),
            "cost": CostGovernor(storage, rcfg.account_tz_offset_hours).status(),
            "master_decisions": storage.get_master_decisions(limit=15),
            "pending_gm_order": storage.get_json_state("pending_gm_order"),
            "lessons": storage.list_agent_lessons(limit=25),
        }

    @app.get("/api/agents/{agent_id}/messages", dependencies=[Depends(verify_token)])
    def get_agent_chat_messages(
        agent_id: str, limit: int = Query(default=40, ge=5, le=100)
    ) -> dict[str, object]:
        if agent_id not in AGENT_PROFILES:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' tidak ditemukan.")
        return {
            "agent_id": agent_id,
            "messages": storage.get_agent_messages(agent_id, limit=limit),
        }

    @app.post("/api/agents/{agent_id}/chat", dependencies=[Depends(verify_token)])
    def post_agent_chat(agent_id: str, body: AgentChatRequest) -> dict[str, object]:
        if agent_id not in AGENT_PROFILES:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' tidak ditemukan.")
        rcfg = _runtime_cfg()
        mt5_live = _read_mt5_live(
            rcfg,
            mk_bridge,
            storage=storage,
            closed_cache=mt5_closed_cache,
            trends_cache=mt5_trends_cache,
            flight_slot=mt5_live_slot,
            switch_in_progress=switch_in_progress,
        )
        sched = _compute_scheduler_status(storage.get_scheduler_heartbeat())
        try:
            res = chat_with_agent(
                agent_id=agent_id,
                user_message=body.message,
                settings=rcfg,
                storage=storage,
                mt5_live=mt5_live,
                gemini=_optional_gemini(rcfg),
                scheduler_online=bool(sched["online"]),
            )
            return {"ok": True, **res}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except Exception as exc:
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    @app.delete("/api/agents/{agent_id}/messages", dependencies=[Depends(verify_token)])
    def clear_agent_chat(agent_id: str) -> dict[str, object]:
        if agent_id not in AGENT_PROFILES:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' tidak ditemukan.")
        deleted = storage.clear_agent_messages(agent_id)
        return {"ok": True, "deleted": deleted}

    @app.get("/api/lessons", dependencies=[Depends(verify_token)])
    def get_lessons(skill_id: Optional[str] = Query(default=None)) -> dict[str, object]:
        return {"lessons": storage.list_agent_lessons(skill_id=skill_id, limit=40)}

    @app.get("/api/cost", dependencies=[Depends(verify_token)])
    def get_cost_status_api() -> dict[str, object]:
        rcfg = _runtime_cfg()
        return CostGovernor(storage, rcfg.account_tz_offset_hours).status()

    @app.put("/api/cost", dependencies=[Depends(verify_token)])
    def update_cost_settings_api(body: dict[str, Any]) -> dict[str, object]:
        rcfg = _runtime_cfg()
        gov = CostGovernor(storage, rcfg.account_tz_offset_hours)
        gov.save_settings(body or {})
        return {"ok": True, **gov.status()}

    @app.get("/api/agents/{agent_id}/reports", dependencies=[Depends(verify_token)])
    def get_agent_reports_api(
        agent_id: str, limit: int = Query(default=40, ge=5, le=150)
    ) -> dict[str, object]:
        if agent_id not in AGENT_PROFILES:
            raise HTTPException(status_code=404, detail=f"Agent '{agent_id}' tidak ditemukan.")
        rcfg = _runtime_cfg()
        gov = CostGovernor(storage, rcfg.account_tz_offset_hours).status()
        per_agent = (gov.get("usage") or {}).get("per_agent") or {}
        reports = storage.get_agent_reports(agent_id=agent_id, limit=limit)
        out: dict[str, object] = {
            "agent_id": agent_id,
            "profile": AGENT_PROFILES[agent_id],
            "usage_today": per_agent.get(agent_id) or {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0},
            "reports": reports,
            "cost_overview": gov,
        }
        if agent_id == "master_agent":
            out["meetings"] = storage.get_master_decisions(limit=limit)
            out["pending_order"] = storage.get_json_state("pending_gm_order")
        return out

    @app.post("/api/master/confirm-order", dependencies=[Depends(verify_token)])
    def confirm_pending_gm_order(body: dict[str, Any]) -> dict[str, object]:
        pending = storage.get_json_state("pending_gm_order")
        if not isinstance(pending, dict):
            raise HTTPException(status_code=404, detail="Tidak ada order GM yang menunggu konfirmasi.")
        approve = bool((body or {}).get("approve", False))
        storage.set_json_state("pending_gm_order", None)
        if not approve:
            storage.save_agent_report(
                agent_id="master_agent",
                kind="DECISION",
                stance="NEUTRAL",
                headline=f"Order pending dibatalkan user: {pending.get('action')} {pending.get('setup_name')}",
                meeting_id=str(pending.get("meeting_id") or ""),
            )
            return {"ok": True, "executed": False, "cancelled": True}

        rcfg = _runtime_cfg()
        bridge = mk_bridge(rcfg)
        try:
            bridge.connect()
            res = bridge.send_market_order(
                action=str(pending["action"]),
                lot_size=float(pending["lot_size"]),
                stop_loss=float(pending["stop_loss"]),
                take_profit=float(pending["take_profit"]),
                comment=f"AI_{str(pending.get('setup_name') or 'GM')[:20]}",
            )
            return {"ok": True, "executed": bool(res.executed), "execution": res.model_dump()}
        except Exception as exc:
            raise HTTPException(status_code=500, detail=f"Eksekusi MT5 gagal: {exc}") from exc
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

    @app.post("/api/actions/self-learn", dependencies=[Depends(verify_token)])
    def trigger_self_learning(body: SelfLearnRequest) -> dict[str, object]:
        rcfg = _runtime_cfg()
        gemini = _optional_gemini(rcfg)
        ext_trades: list[dict[str, Any]] = []
        bridge = mk_bridge(rcfg)
        try:
            bridge.connect()
            closed = bridge.get_closed_trades(days=30, magic_only=False, all_symbols=True)
            ext_trades = [t.model_dump() for t in closed]
        except Exception:
            ext_trades = []
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass
        brain = MetaBrainAgent(rcfg, gemini, storage)
        try:
            res = brain.run_self_learning(
                auto_apply=body.auto_apply,
                use_llm=gemini is not None,
                external_trades=ext_trades or None,
            )
            return {"ok": True, "learning": res}
        except Exception as exc:
            storage.update_agent_status(
                "development", "ACTIVE", "Siap riset mandiri", last_output=f"Error: {str(exc)[:140]}"
            )
            raise HTTPException(status_code=500, detail=str(exc)) from exc

    # ---- MANAGEMENT: TRADE JOURNALING (AUTO-SYNC AGENT & MANUAL + EDITABLE) ----

    def _sync_trade_journals(days: int = 60) -> dict[str, Any]:
        """Auto-sync open & closed trades from MT5 + local scalp_trades/cycle_runs into trade_journals."""
        now_utc = datetime.now(timezone.utc)
        rcfg = _runtime_cfg()
        smc_state = storage.get_smc_state() or {}
        h1_b = str(smc_state.get("h1_bias") or "NEUTRAL").upper()
        m5_b = str(smc_state.get("m5_bias") or "NEUTRAL").upper()
        live_bias = f"H1 {h1_b} / M5 {m5_b}" if (h1_b != "NEUTRAL" or m5_b != "NEUTRAL") else ""
        latest_news = storage.get_latest_news()
        live_news_lbl = (
            f"{latest_news.risk_level} · {latest_news.macro_bias}"
            + (" (Blackout)" if latest_news.block_new_trades else "")
            if latest_news
            else "LOW · NEUTRAL"
        )
        scalp_map = storage.get_scalp_trades_map(limit=600)
        recent_cycles = storage.get_recent_cycles(limit=250)
        cycle_by_ticket: dict[int, dict[str, Any]] = {}
        for cyc in recent_cycles:
            exe = cyc.get("execution") if isinstance(cyc.get("execution"), dict) else {}
            tkt = exe.get("ticket")
            if tkt:
                try:
                    cycle_by_ticket[int(tkt)] = cyc
                except (TypeError, ValueError):
                    pass

        news_events = storage.list_news_events(
            start_utc=(now_utc - timedelta(days=max(days, 30))).isoformat(),
            end_utc=(now_utc + timedelta(days=2)).isoformat(),
            limit=400,
        )

        def _news_context_for_time(ts_iso: Optional[str]) -> str:
            dt = parse_utc_iso(ts_iso)
            if dt is not None:
                near: list[str] = []
                for ev in news_events:
                    ev_dt = parse_utc_iso(ev.get("event_time_utc"))
                    if ev_dt and abs((dt - ev_dt).total_seconds()) <= 7200:
                        cat = str(ev.get("category") or ev.get("title") or "NEWS")
                        act = str(ev.get("actual") or "").strip()
                        near.append(f"{cat} ({act})" if act else cat)
                if near:
                    return f"HIGH · {', '.join(near[:2])}"
                if (now_utc - dt).total_seconds() <= 6 * 3600:
                    return live_news_lbl
            return "Normal / No High News"

        synced_count = 0
        mt5_connected = False
        currency = "USD"
        active_open_tickets: set[int] = set()
        valid_cat_ids = {str(c.get("id") or "") for c in skill_mgr.list_categories()}

        # 1. Sync from live MT5 (open positions + paired closed history for BOTH Agent and Manual orders)
        bridge = mk_bridge(rcfg)
        try:
            bridge.connect()
            mt5_connected = True
            try:
                acc_info = bridge.get_account_info() or {}
                currency = str(acc_info.get("currency") or "USD").upper()
            except Exception:
                currency = "USD"

            open_positions = bridge.get_open_positions(magic_only=False) or []
            for pos in open_positions:
                tkt = int(pos.get("ticket") or 0)
                if tkt <= 0:
                    continue
                active_open_tickets.add(tkt)
                sc = scalp_map.get(tkt)
                cyc = cycle_by_ticket.get(tkt)
                sig = (cyc.get("signal") if isinstance(cyc, dict) and isinstance(cyc.get("signal"), dict) else {})
                is_bot = bool(pos.get("is_bot")) or (sc is not None) or (cyc is not None)
                opened_iso = str(pos.get("time_utc") or (sc.get("opened_at_utc") if sc else "") or now_utc.isoformat())
                dt_o = parse_utc_iso(opened_iso)
                dur = max(0.0, (now_utc - dt_o).total_seconds()) if dt_o else 0.0
                cmt = str(pos.get("comment") or "")
                inferred_cat = (
                    str(sc.get("strategy_category") or "").upper()
                    if sc
                    else (
                        str(sig.get("setup_name") or "")
                        or (
                            _infer_category_from_comment(cmt, valid_cat_ids, default_id="manual").upper()
                            if is_bot
                            else "Manual Trade"
                        )
                    )
                )
                reason_txt = ""
                if is_bot:
                    reason_txt = str(sig.get("reasoning") or sig.get("m1_trigger") or (f"Eksekusi otomatis Agent ({inferred_cat})" if sc else cmt))
                bias_txt = (
                    f"H1 {sig.get('h1_bias')} / {sig.get('m5_structure')}"
                    if sig.get("h1_bias")
                    else live_bias
                )
                storage.upsert_auto_journal_entry(
                    {
                        "ticket": tkt,
                        "symbol": str(pos.get("symbol") or rcfg.mt5_symbol),
                        "side": str(pos.get("type") or "BUY").upper(),
                        "source": "AGENT" if is_bot else "MANUAL",
                        "status": "OPEN",
                        "volume": float(pos.get("volume") or 0.0),
                        "entry_price": float(pos.get("price_open") or 0.0),
                        "close_price": float(pos.get("price_current") or 0.0) or None,
                        "sl_price": float(pos.get("sl") or 0.0) or (float(sc["initial_sl"]) if (sc and sc.get("initial_sl")) else None),
                        "tp_price": float(pos.get("tp") or 0.0) or (float(sc["tp"]) if (sc and sc.get("tp")) else None),
                        "actual_outcome": "OPEN",
                        "net_pnl": round(float(pos.get("profit") or 0.0) + float(pos.get("swap") or 0.0), 2),
                        "opened_at_utc": opened_iso,
                        "duration_seconds": round(dur, 1),
                        "market_bias": bias_txt,
                        "news_condition": _news_context_for_time(opened_iso),
                        "market_session": classify_market_session(opened_iso),
                        "setup_name": inferred_cat,
                        "entry_reason": reason_txt,
                        "comment": cmt,
                    }
                )
                synced_count += 1

            # Closed history: prefer paired IN/OUT `get_journal_history`, fallback to `get_closed_trades`
            closed_items: list[dict[str, Any]] = []
            if hasattr(bridge, "get_journal_history"):
                closed_items = bridge.get_journal_history(days=days, all_symbols=True) or []
            else:
                for ct in bridge.get_closed_trades(days=days, magic_only=False, all_symbols=True) or []:
                    closed_items.append(
                        {
                            "ticket": int(ct.order_id or ct.ticket),
                            "symbol": ct.symbol,
                            "side": ct.side,
                            "volume": ct.volume,
                            "entry_price": None,
                            "close_price": ct.price,
                            "sl_price": None,
                            "tp_price": None,
                            "net_pnl": ct.net_pnl,
                            "opened_at_utc": ct.time_utc,
                            "closed_at_utc": ct.time_utc,
                            "duration_seconds": None,
                            "is_bot": False,
                            "close_reason_code": None,
                            "comment": ct.comment,
                        }
                    )

            for item in closed_items:
                tkt = int(item.get("ticket") or 0)
                if tkt <= 0:
                    continue
                sc = scalp_map.get(tkt)
                cyc = cycle_by_ticket.get(tkt)
                sig = (cyc.get("signal") if isinstance(cyc, dict) and isinstance(cyc.get("signal"), dict) else {})
                cmt = str(item.get("comment") or "")
                inferred_from_cmt = _infer_category_from_comment(cmt, valid_cat_ids, default_id="manual")
                is_bot = (
                    bool(item.get("is_bot"))
                    or (sc is not None)
                    or (cyc is not None)
                    or inferred_from_cmt not in ("", "unknown", "manual")
                )
                opened_iso = str((sc.get("opened_at_utc") if sc else "") or item.get("opened_at_utc") or now_utc.isoformat())
                closed_iso = str(item.get("closed_at_utc") or (sc.get("closed_at_utc") if sc else "") or opened_iso)
                dur = item.get("duration_seconds")
                if dur is None and sc and sc.get("hold_seconds") is not None:
                    dur = float(sc["hold_seconds"])
                entry_px = item.get("entry_price") or (float(sc["entry_price"]) if (sc and sc.get("entry_price")) else (sig.get("entry_price") or None))
                sl_px = item.get("sl_price") or (float(sc["initial_sl"]) if (sc and sc.get("initial_sl")) else (sig.get("stop_loss") or None))
                tp_px = item.get("tp_price") or (float(sc["tp"]) if (sc and sc.get("tp")) else (sig.get("take_profit") or None))
                setup_lbl = (
                    str(sc.get("strategy_category") or "").upper()
                    if sc
                    else (
                        str(sig.get("setup_name") or "")
                        or (inferred_from_cmt.upper() if (is_bot and inferred_from_cmt not in ("", "unknown")) else "Manual Trade")
                    )
                )
                reason_txt = ""
                if is_bot:
                    reason_txt = str(
                        sig.get("reasoning")
                        or sig.get("m1_trigger")
                        or (f"Eksekusi otomatis Agent ({setup_lbl})" if (sc or is_bot) else "")
                    )
                bias_txt = (
                    f"H1 {sig.get('h1_bias')} / {sig.get('m5_structure')}"
                    if sig.get("h1_bias")
                    else (live_bias if (parse_utc_iso(opened_iso) and (now_utc - parse_utc_iso(opened_iso)).total_seconds() <= 6 * 3600) else "")
                )
                storage.upsert_auto_journal_entry(
                    {
                        "ticket": tkt,
                        "symbol": str(item.get("symbol") or rcfg.mt5_symbol),
                        "side": str((sc.get("side") if sc else "") or item.get("side") or "BUY").upper(),
                        "source": "AGENT" if is_bot else "MANUAL",
                        "status": "CLOSED",
                        "volume": float(item.get("volume") or (sc.get("volume") if sc else 0.0) or 0.0),
                        "entry_price": float(entry_px) if entry_px else None,
                        "close_price": float(item["close_price"]) if item.get("close_price") else None,
                        "sl_price": float(sl_px) if sl_px else None,
                        "tp_price": float(tp_px) if tp_px else None,
                        "net_pnl": float(item["net_pnl"]) if item.get("net_pnl") is not None else None,
                        "opened_at_utc": opened_iso,
                        "closed_at_utc": closed_iso,
                        "duration_seconds": float(dur) if dur is not None else None,
                        "exit_reason": (sc.get("exit_reason") if sc else None),
                        "close_reason_code": item.get("close_reason_code"),
                        "be_locked": bool(sc and int(sc.get("be_locked") or 0) == 1),
                        "market_bias": bias_txt,
                        "news_condition": _news_context_for_time(opened_iso),
                        "market_session": classify_market_session(opened_iso),
                        "setup_name": setup_lbl,
                        "entry_reason": reason_txt,
                        "comment": cmt,
                    }
                )
                synced_count += 1
        except Exception:
            mt5_connected = False
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

        # 2. Also ensure local scalp_trades (Agent executions) exist in trade_journals even if MT5 is offline
        for tkt, sc in scalp_map.items():
            if tkt in active_open_tickets:
                continue
            cyc = cycle_by_ticket.get(tkt)
            sig = (cyc.get("signal") if isinstance(cyc, dict) and isinstance(cyc.get("signal"), dict) else {})
            st = str(sc.get("status") or "OPEN").upper()
            opened_iso = str(sc.get("opened_at_utc") or now_utc.isoformat())
            setup_lbl = str(sc.get("strategy_category") or "smc").upper()
            storage.upsert_auto_journal_entry(
                {
                    "ticket": tkt,
                    "symbol": rcfg.mt5_symbol,
                    "side": str(sc.get("side") or "BUY").upper(),
                    "source": "AGENT",
                    "status": st,
                    "volume": float(sc.get("volume") or 0.0),
                    "entry_price": float(sc.get("entry_price") or 0.0) or None,
                    "close_price": float(sc.get("close_price") or 0.0) or None,
                    "sl_price": float(sc.get("initial_sl") or 0.0) or None,
                    "tp_price": float(sc.get("tp") or 0.0) or None,
                    "net_pnl": float(sc["net_pnl"]) if sc.get("net_pnl") is not None else None,
                    "opened_at_utc": opened_iso,
                    "closed_at_utc": sc.get("closed_at_utc"),
                    "duration_seconds": float(sc["hold_seconds"]) if sc.get("hold_seconds") is not None else None,
                    "exit_reason": sc.get("exit_reason"),
                    "be_locked": bool(int(sc.get("be_locked") or 0) == 1),
                    "market_bias": (
                        f"H1 {sig.get('h1_bias')} / {sig.get('m5_structure')}"
                        if sig.get("h1_bias")
                        else live_bias
                    ),
                    "news_condition": _news_context_for_time(opened_iso),
                    "market_session": classify_market_session(opened_iso),
                    "setup_name": setup_lbl,
                    "entry_reason": str(sig.get("reasoning") or sig.get("m1_trigger") or f"Eksekusi otomatis Agent ({setup_lbl})"),
                }
            )
            synced_count += 1

        if not mt5_connected:
            pnl_snap = storage.get_latest_pnl()
            if pnl_snap and pnl_snap.currency:
                currency = str(pnl_snap.currency).upper()

        return {
            "synced": synced_count,
            "mt5_connected": mt5_connected,
            "currency": currency,
        }

    @app.get("/api/journal", dependencies=[Depends(verify_token)])
    def get_trade_journals(
        days: int = Query(default=30, ge=0, le=365),
        source: str = Query(default="ALL"),
        outcome: str = Query(default="ALL"),
        session: str = Query(default="ALL"),
        status: str = Query(default="ALL"),
        missing_reason: bool = Query(default=False),
        search: str = Query(default=""),
        sync: bool = Query(default=True),
        limit: int = Query(default=300, ge=10, le=1000),
    ) -> dict[str, object]:
        sync_meta = {"synced": 0, "mt5_connected": False, "currency": "USD"}
        if sync:
            sync_meta = _sync_trade_journals(days=max(days or 60, 30))
        else:
            pnl_snap = storage.get_latest_pnl()
            if pnl_snap and pnl_snap.currency:
                sync_meta["currency"] = str(pnl_snap.currency).upper()

        entries = storage.list_journal_entries(
            days=days if days > 0 else None,
            source=source if source.upper() != "ALL" else None,
            outcome=outcome if outcome.upper() != "ALL" else None,
            session=session if session.upper() != "ALL" else None,
            status=status if status.upper() != "ALL" else None,
            missing_reason_only=missing_reason,
            search=search or None,
            limit=limit,
        )
        now_utc = datetime.now(timezone.utc)
        for e in entries:
            if str(e.get("status") or "").upper() == "OPEN":
                dt_o = parse_utc_iso(e.get("opened_at_utc"))
                if dt_o:
                    e["duration_seconds"] = round(max(0.0, (now_utc - dt_o).total_seconds()), 1)
            e["duration_label"] = format_duration_id(e.get("duration_seconds"))

        summary = build_journal_summary(entries)
        return {
            "entries": entries,
            "summary": summary,
            "currency": sync_meta["currency"],
            "mt5_connected": sync_meta["mt5_connected"],
            "synced": sync_meta["synced"],
        }

    @app.post("/api/journal/sync", dependencies=[Depends(verify_token)])
    def sync_trade_journals_endpoint(days: int = Query(default=60, ge=1, le=365)) -> dict[str, object]:
        meta = _sync_trade_journals(days=days)
        entries = storage.list_journal_entries(limit=300)
        return {"ok": True, **meta, "total_journals": len(entries)}

    @app.post("/api/journal", dependencies=[Depends(verify_token)])
    def create_journal_entry_endpoint(req: JournalEntryCreateRequest) -> dict[str, object]:
        created = storage.create_manual_journal_entry(req.model_dump())
        created["duration_label"] = format_duration_id(created.get("duration_seconds"))
        return {"ok": True, "entry": created}

    @app.put("/api/journal/{journal_id}", dependencies=[Depends(verify_token)])
    def update_journal_entry_endpoint(journal_id: str, req: JournalEntryUpdateRequest) -> dict[str, object]:
        payload = {k: v for k, v in req.model_dump().items() if v is not None}
        updated = storage.update_journal_entry(journal_id, payload)
        if updated is None:
            raise HTTPException(status_code=404, detail=f"Jurnal '{journal_id}' tidak ditemukan.")
        updated["duration_label"] = format_duration_id(updated.get("duration_seconds"))
        return {"ok": True, "entry": updated}

    @app.delete("/api/journal/{journal_id}", dependencies=[Depends(verify_token)])
    def delete_journal_entry_endpoint(journal_id: str) -> dict[str, object]:
        deleted = storage.delete_journal_entry(journal_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Jurnal '{journal_id}' tidak ditemukan.")
        return {"ok": True}

    @app.get("/api/journal/export.csv", dependencies=[Depends(verify_token)])
    def export_journal_csv(
        days: int = Query(default=90, ge=0, le=365),
        source: str = Query(default="ALL"),
        outcome: str = Query(default="ALL"),
        session: str = Query(default="ALL"),
    ) -> Response:
        entries = storage.list_journal_entries(
            days=days if days > 0 else None,
            source=source if source.upper() != "ALL" else None,
            outcome=outcome if outcome.upper() != "ALL" else None,
            session=session if session.upper() != "ALL" else None,
            limit=1000,
        )
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow([
            "Journal ID", "Ticket", "Opened UTC", "Closed UTC", "Durasi", "Sesi Market",
            "Sumber", "Symbol", "Side", "Lot", "Entry", "Close", "SL", "TP",
            "Aktual", "Net PnL", "R:R Plan", "R:R Real", "Bias Market", "Kondisi News",
            "Setup", "Alasan Entry", "Catatan Exit", "Psikologi", "Rating",
        ])
        for e in entries:
            writer.writerow([
                e.get("journal_id", ""),
                e.get("ticket", ""),
                e.get("opened_at_utc", ""),
                e.get("closed_at_utc", ""),
                format_duration_id(e.get("duration_seconds")),
                e.get("market_session", ""),
                e.get("source", ""),
                e.get("symbol", ""),
                e.get("side", ""),
                e.get("volume", ""),
                e.get("entry_price", ""),
                e.get("close_price", ""),
                e.get("sl_price", ""),
                e.get("tp_price", ""),
                e.get("actual_outcome", ""),
                e.get("net_pnl", ""),
                e.get("rr_planned", ""),
                e.get("rr_realized", ""),
                e.get("market_bias", ""),
                e.get("news_condition", ""),
                e.get("setup_name", ""),
                e.get("entry_reason", ""),
                e.get("exit_notes", ""),
                e.get("emotion_tag", ""),
                e.get("rating", 0),
            ])
        return Response(
            content=buf.getvalue(),
            media_type="text/csv; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="multitrade_journal.csv"'},
        )

    @app.websocket("/ws/ticks")
    async def ws_ticks(websocket: WebSocket) -> None:
        """Stream real-time MT5 XAUUSD ticks over WebSocket for the FSM Analytical Layer."""
        if not _is_authenticated(
            websocket.headers.get("x-dashboard-token"),
            websocket.query_params.get("token"),
            websocket.cookies.get(_SESSION_COOKIE_NAME),
        ):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        active_epoch = storage.get_mt5_account_epoch()
        bridge = mk_bridge(_runtime_cfg())
        last_tick_key: Optional[tuple[int, float, float]] = None
        prev_bid: Optional[float] = None
        try:
            await asyncio.wait_for(asyncio.to_thread(bridge.connect), timeout=7.5)
            spec = await asyncio.wait_for(asyncio.to_thread(bridge.get_symbol_spec), timeout=5.0)
            while True:
                if switch_in_progress.is_set() or mt5_live_slot.is_busy() or mt5_chart_slot.is_busy():
                    await asyncio.sleep(0.35)
                    continue
                cur_epoch = storage.get_mt5_account_epoch()
                if cur_epoch != active_epoch:
                    active_epoch = cur_epoch
                    try:
                        await asyncio.to_thread(bridge.shutdown)
                    except Exception:
                        pass
                    bridge = mk_bridge(_runtime_cfg())
                    await asyncio.wait_for(asyncio.to_thread(bridge.connect), timeout=7.5)
                    spec = await asyncio.wait_for(asyncio.to_thread(bridge.get_symbol_spec), timeout=5.0)
                    last_tick_key = None
                    prev_bid = None
                tick = await asyncio.wait_for(asyncio.to_thread(bridge.get_tick, spec), timeout=5.0)
                cur_msc = int(tick.get("time_msc") or 0)
                bid = float(tick["bid"])
                ask = float(tick["ask"])
                tick_key = (cur_msc, round(bid, spec.digits), round(ask, spec.digits))
                if tick_key != last_tick_key:
                    side = "UNKNOWN"
                    if prev_bid is not None:
                        side = "BUY" if bid > prev_bid else ("SELL" if bid < prev_bid else "UNKNOWN")
                    prev_bid = bid
                    last_tick_key = tick_key
                    spread_pts = int(
                        tick.get("spread_points")
                        if tick.get("spread_points") is not None
                        else round((ask - bid) / spec.point)
                    )
                    await websocket.send_json(
                        {
                            "symbol": spec.name or bridge.symbol,
                            "bid": bid,
                            "ask": ask,
                            "spread_points": spread_pts,
                            "digits": spec.digits,
                            "last": bid,
                            "volume": 1.0,
                            "side": side,
                            "timestamp_ms": cur_msc,
                        }
                    )
                await asyncio.sleep(0.35)
        except WebSocketDisconnect:
            pass
        except Exception as exc:
            try:
                await websocket.send_json({"error": str(exc)})
            except Exception:
                pass
        finally:
            try:
                bridge.shutdown()
            except Exception:
                pass

    return app
