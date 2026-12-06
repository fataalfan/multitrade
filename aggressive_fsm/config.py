"""Environment-backed configuration for the 5-State Sub-Second Aggressive Scalping Bot."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env", override=True)


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


@dataclass(frozen=True)
class FSMConfig:
    """All sensitive credentials and FSM tuning thresholds loaded from .env."""

    # Credentials & Endpoints (never hardcoded)
    exchange_api_key: str = os.getenv("EXCHANGE_API_KEY", "").strip()
    exchange_api_secret: str = os.getenv("EXCHANGE_API_SECRET", "").strip()
    ws_tick_url: str = os.getenv("WS_TICK_URL", "ws://127.0.0.1:8000/ws/ticks").strip()
    execution_backend: str = os.getenv("FSM_EXECUTION_BACKEND", "mt5").strip().lower()  # mt5 | paper
    symbol: str = os.getenv("MT5_SYMBOL", "XAUUSD").strip()
    demo_only: bool = _env_bool("DEMO_ONLY", True)
    dry_run: bool = _env_bool("DRY_RUN", True)

    # Analytical Layer (SCANNING)
    velocity_window_ms: int = _env_int("VELOCITY_WINDOW_MS", 600)
    velocity_threshold: float = _env_float("VELOCITY_THRESHOLD", 0.45)
    min_tick_volume_window: int = _env_int("MIN_TICK_VOLUME_WINDOW", 3)
    volume_surge_multiplier: float = _env_float("VOLUME_SURGE_MULTIPLIER", 1.4)
    max_spread: float = _env_float("MAX_SPREAD", 0.45)

    # Execution Layer (ENTERING)
    order_type: str = os.getenv("FSM_ORDER_TYPE", "MARKET").strip().upper()  # MARKET | IOC_LIMIT
    order_volume: float = _env_float("FSM_LOT_SIZE", 0.05)
    hard_sl_distance: float = _env_float("HARD_SL_DISTANCE", 2.00)

    # Dynamic RAM Trailing & Micro-Reversal (TRACKING)
    trailing_distance: float = _env_float("TRAILING_DISTANCE", 0.40)
    reversal_ticks: int = _env_int("REVERSAL_TICKS", 3)

    # Cooldown (COOLDOWN)
    cooldown_seconds: float = _env_float("COOLDOWN_SECONDS", 5.0)

    # WebSocket Auto-Reconnect
    ws_reconnect_base_delay: float = _env_float("WS_RECONNECT_BASE_DELAY", 1.0)
    ws_reconnect_max_delay: float = _env_float("WS_RECONNECT_MAX_DELAY", 15.0)
