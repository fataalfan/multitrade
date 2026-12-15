"""Configuration loader for the XAUUSD Multi-Agent MT5 Trading Bot."""

from __future__ import annotations

import os
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any
from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)


def _get_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _get_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _get_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return float(raw)


def _read_app_version() -> str:
    env_ver = os.getenv("BOT_VERSION", "").strip()
    if env_ver:
        return env_ver
    ver_file = BASE_DIR / "VERSION"
    if ver_file.exists():
        txt = ver_file.read_text(encoding="utf-8").strip()
        if txt:
            return txt
    return "1.0.0"


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    # Paths
    base_dir: Path = BASE_DIR
    data_dir: Path = BASE_DIR / "data"
    db_path: Path = BASE_DIR / "data" / "trading_bot.db"
    skills_dir: Path = BASE_DIR / "skills"
    active_skill_path: Path = BASE_DIR / "skills" / "xauusd_h1_m5_m1_active.md"
    proposals_dir: Path = BASE_DIR / "skills" / "proposals"
    backups_dir: Path = BASE_DIR / "skills" / "backups"

    # Gemini / Multi-Provider AI
    llm_provider: str = os.getenv("LLM_PROVIDER", "auto").strip().lower()
    llm_base_url: str = os.getenv("LLM_BASE_URL", "").strip()
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "").strip()
    gemini_analyst_model: str = os.getenv("GEMINI_ANALYST_MODEL", "gemini-4-hydrogen")
    gemini_news_model: str = os.getenv("GEMINI_NEWS_MODEL", "gemini-4-hydrogen")
    gemini_brain_model: str = os.getenv("GEMINI_BRAIN_MODEL", "gemini-4-hydrogen")
    gemini_fallback_model: str = os.getenv("GEMINI_FALLBACK_MODEL", "gemini-3.5-flash-lite")
    use_google_search_tool: bool = _get_bool("USE_GOOGLE_SEARCH_TOOL", False)

    # MT5
    mt5_symbol: str = os.getenv("MT5_SYMBOL", "XAUUSD")
    mt5_magic: int = _get_int("MT5_MAGIC", 20261204)
    mt5_login: int | None = int(os.environ["MT5_LOGIN"]) if os.getenv("MT5_LOGIN", "").strip() else None
    mt5_password: str = os.getenv("MT5_PASSWORD", "")
    mt5_server: str = os.getenv("MT5_SERVER", "")
    mt5_path: str = os.getenv("MT5_PATH", r"C:\Program Files\MetaTrader 5\terminal64.exe")
    mt5_rpyc_host: str = os.getenv("MT5_RPYC_HOST", "").strip()
    mt5_rpyc_port: int = _get_int("MT5_RPYC_PORT", 8001)

    # Safety
    demo_only: bool = _get_bool("DEMO_ONLY", True)
    dry_run: bool = _get_bool("DRY_RUN", True)

    # Risk guardrails & Dynamic Lot
    risk_per_trade_pct: float = _get_float("RISK_PER_TRADE_PCT", 0.5)
    dynamic_lot_based_on_equity: bool = _get_bool("DYNAMIC_LOT_BASED_ON_EQUITY", True)
    min_lot: float = _get_float("MIN_LOT", 0.01)
    max_lot: float = _get_float("MAX_LOT", 2.0)
    max_daily_loss_pct: float = _get_float("MAX_DAILY_LOSS_PCT", 3.0)
    max_open_positions: int = _get_int("MAX_OPEN_POSITIONS", 2)
    allow_second_entry_only_if_be: bool = _get_bool("ALLOW_SECOND_ENTRY_ONLY_IF_BE", True)
    require_htf_alignment: bool = _get_bool("REQUIRE_HTF_ALIGNMENT", True)
    max_spread_points: int = _get_int("MAX_SPREAD_POINTS", 45)
    min_rr_ratio: float = _get_float("MIN_RR_RATIO", 1.5)
    min_sl_price_distance: float = _get_float("MIN_SL_PRICE_DISTANCE", 1.5)
    max_sl_price_distance: float = _get_float("MAX_SL_PRICE_DISTANCE", 25.0)
    trade_cooldown_minutes: int = _get_int("TRADE_COOLDOWN_MINUTES", 5)
    trade_cooldown_seconds: int = _get_int("TRADE_COOLDOWN_SECONDS", 20)

    # SMC Sub-Second Scalping Engine
    default_trading_mode: str = os.getenv("DEFAULT_TRADING_MODE", "AGGRESSIVE").strip().upper()
    smc_scalping_enabled: bool = _get_bool("SMC_SCALPING_ENABLED", True)
    tick_poll_ms: int = _get_int("TICK_POLL_MS", 300)
    smc_refresh_seconds: int = _get_int("SMC_REFRESH_SECONDS", 5)
    require_micro_rejection: bool = _get_bool("REQUIRE_MICRO_REJECTION", True)
    micro_rejection_points: int = _get_int("MICRO_REJECTION_POINTS", 12)
    min_sl_points: int = _get_int("MIN_SL_POINTS", 150)
    max_sl_points: int = _get_int("MAX_SL_POINTS", 250)
    sl_buffer_points: int = _get_int("SL_BUFFER_POINTS", 30)
    be_trigger_points: int = _get_int("BE_TRIGGER_POINTS", 55)
    be_lock_points: int = _get_int("BE_LOCK_POINTS", 5)
    trailing_distance_points: int = _get_int("TRAILING_DISTANCE_POINTS", 40)
    trailing_step_points: int = _get_int("TRAILING_STEP_POINTS", 15)
    hard_tp_points: int = _get_int("HARD_TP_POINTS", 400)
    time_stop_no_progress_seconds: int = _get_int("TIME_STOP_NO_PROGRESS_SECONDS", 60)
    time_stop_total_seconds: int = _get_int("TIME_STOP_TOTAL_SECONDS", 240)

    # Anti-Pucuk Decision Gatekeeper & 4-Layer Non-Overlapping Skill Pipeline
    gatekeeper_enabled: bool = _get_bool("GATEKEEPER_ENABLED", True)
    gatekeeper_max_extension_atr: float = _get_float("GATEKEEPER_MAX_EXTENSION_ATR", 1.35)
    gatekeeper_exhaustion_body_atr: float = _get_float("GATEKEEPER_EXHAUSTION_BODY_ATR", 1.80)
    gatekeeper_min_opposing_atr: float = _get_float("GATEKEEPER_MIN_OPPOSING_ATR", 1.50)
    gatekeeper_min_layer_atr: float = _get_float("GATEKEEPER_MIN_LAYER_ATR", 1.00)
    gatekeeper_retrace_ttl_bars: int = _get_int("GATEKEEPER_RETRACE_TTL_BARS", 5)
    gatekeeper_conflict_margin: float = _get_float("GATEKEEPER_CONFLICT_MARGIN", 0.25)
    gatekeeper_min_confluence_score: float = _get_float("GATEKEEPER_MIN_CONFLUENCE_SCORE", 0.70)

    # Session window (UTC): default 21:00-21:00 UTC = 04:00-04:00 WIB (full market hours Mon-Fri)
    session_start_utc: int = _get_int("SESSION_START_UTC", 21)
    session_end_utc: int = _get_int("SESSION_END_UTC", 21)
    account_tz_offset_hours: int = _get_int("ACCOUNT_TZ_OFFSET_HOURS", 7)

    # Scheduler
    news_interval_minutes: int = _get_int("NEWS_INTERVAL_MINUTES", 30)
    cycle_interval_seconds: int = _get_int("CYCLE_INTERVAL_SECONDS", 60)
    pnl_monitor_minutes: int = _get_int("PNL_MONITOR_MINUTES", 5)
    meta_brain_daily_utc: str = os.getenv("META_BRAIN_DAILY_UTC", "22:05")

    # Web Monitoring Dashboard
    app_version: str = _read_app_version()
    web_host: str = os.getenv("WEB_HOST", "127.0.0.1")
    web_port: int = _get_int("WEB_PORT", 8000)
    web_dashboard_token: str = os.getenv("WEB_DASHBOARD_TOKEN", "")
    web_username: str = os.getenv("WEB_USERNAME", "").strip()
    web_password: str = os.getenv("WEB_PASSWORD", "")
    web_session_secret: str = os.getenv("WEB_SESSION_SECRET", "").strip()
    web_dir: Path = BASE_DIR / "web"

    def ensure_dirs(self) -> None:
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.skills_dir.mkdir(parents=True, exist_ok=True)
        self.proposals_dir.mkdir(parents=True, exist_ok=True)
        self.backups_dir.mkdir(parents=True, exist_ok=True)


def apply_account_profile(settings: Settings, profile: dict[str, Any] | None) -> Settings:
    """Return a Settings copy overridden by an active saved MT5 account profile."""
    if not profile:
        return settings
    mode = str(profile.get("account_mode") or "").strip().upper()
    if mode == "AUTO":
        effective_demo_only = False
    elif mode == "DEMO":
        effective_demo_only = True
    elif mode == "REAL":
        effective_demo_only = False
    else:
        effective_demo_only = bool(profile.get("demo_only", True))
    return replace(
        settings,
        mt5_login=int(profile["login"]),
        mt5_password=str(profile.get("password") or ""),
        mt5_server=str(profile["server"]),
        mt5_symbol=str(profile.get("symbol") or settings.mt5_symbol or "XAUUSD"),
        demo_only=effective_demo_only,
    )


def apply_llm_profile(settings: Settings, profile: dict[str, Any] | None) -> Settings:
    """Return a Settings copy overridden by saved web AI provider/model settings."""
    if not profile:
        return settings
    api_key = str(profile.get("api_key") or "").strip() or settings.gemini_api_key
    provider = str(profile.get("provider") or settings.llm_provider or "auto").strip().lower()
    base_url = str(profile.get("base_url") if profile.get("base_url") is not None else settings.llm_base_url).strip()
    analyst_model = str(profile.get("analyst_model") or settings.gemini_analyst_model).strip()
    news_model = str(profile.get("news_model") or settings.gemini_news_model).strip()
    brain_model = str(profile.get("brain_model") or settings.gemini_brain_model).strip()
    fallback_model = str(profile.get("fallback_model") or settings.gemini_fallback_model).strip()
    return replace(
        settings,
        llm_provider=provider,
        llm_base_url=base_url,
        gemini_api_key=api_key,
        gemini_analyst_model=analyst_model,
        gemini_news_model=news_model,
        gemini_brain_model=brain_model,
        gemini_fallback_model=fallback_model,
    )



GUARDRAIL_FIELD_SPECS: dict[str, tuple[str, float, float]] = {
    "max_daily_loss_pct": ("float", 0.2, 50.0),
    "risk_per_trade_pct": ("float", 0.05, 10.0),
    "min_lot": ("float", 0.01, 10.0),
    "max_lot": ("float", 0.01, 100.0),
    "max_open_positions": ("int", 1, 10),
    "allow_second_entry_only_if_be": ("bool", 0, 1),
    "require_htf_alignment": ("bool", 0, 1),
    "max_spread_points": ("int", 5, 500),
    "min_rr_ratio": ("float", 0.5, 10.0),
    "trade_cooldown_minutes": ("int", 0, 120),
    "trade_cooldown_seconds": ("int", 0, 1800),
    "be_trigger_points": ("int", 10, 500),
    "be_lock_points": ("int", 0, 200),
    "trailing_distance_points": ("int", 10, 500),
    "trailing_step_points": ("int", 5, 200),
    "hard_tp_points": ("int", 50, 5000),
    "time_stop_no_progress_seconds": ("int", 15, 3600),
    "time_stop_total_seconds": ("int", 30, 7200),
    "session_start_utc": ("int", 0, 23),
    "session_end_utc": ("int", 0, 24),
    "dry_run": ("bool", 0, 1),
    "gatekeeper_enabled": ("bool", 0, 1),
    "gatekeeper_max_extension_atr": ("float", 0.5, 4.0),
    "gatekeeper_exhaustion_body_atr": ("float", 0.8, 5.0),
    "gatekeeper_min_opposing_atr": ("float", 0.3, 5.0),
    "gatekeeper_min_layer_atr": ("float", 0.2, 5.0),
    "gatekeeper_retrace_ttl_bars": ("int", 1, 20),
    "gatekeeper_conflict_margin": ("float", 0.05, 0.60),
    "gatekeeper_min_confluence_score": ("float", 0.40, 0.95),
}


_GUARDRAIL_KEY_ALIASES: dict[str, str] = {
    "second_entry_only_if_be": "allow_second_entry_only_if_be",
    "require_be_for_second_entry": "allow_second_entry_only_if_be",
    "be_guard": "allow_second_entry_only_if_be",
    "max_positions": "max_open_positions",
    "max_spread": "max_spread_points",
    "daily_loss_limit_pct": "max_daily_loss_pct",
    "cooldown_seconds": "trade_cooldown_seconds",
    "cooldown_minutes": "trade_cooldown_minutes",
    "anti_pucuk": "gatekeeper_enabled",
    "extension_ratio": "gatekeeper_max_extension_atr",
    "max_extension_atr": "gatekeeper_max_extension_atr",
    "exhaustion_atr": "gatekeeper_exhaustion_body_atr",
    "min_opposing_room_atr": "gatekeeper_min_opposing_atr",
    "min_layer_atr_m5": "gatekeeper_min_layer_atr",
    "retrace_ttl": "gatekeeper_retrace_ttl_bars",
    "conflict_margin": "gatekeeper_conflict_margin",
    "min_confluence_score": "gatekeeper_min_confluence_score",
}


def sanitize_guardrails_payload(raw: dict[str, Any]) -> dict[str, Any]:
    """Validate and clamp incoming guardrail overrides into safe Settings types (case-insensitive)."""
    if not isinstance(raw, dict):
        return {}
    normalized: dict[str, Any] = {}
    for raw_k, raw_v in raw.items():
        lk = str(raw_k).strip().lower()
        canonical = _GUARDRAIL_KEY_ALIASES.get(lk, lk)
        if canonical not in normalized or lk == canonical:
            normalized[canonical] = raw_v

    cleaned: dict[str, Any] = {}
    for key, (kind, lo, hi) in GUARDRAIL_FIELD_SPECS.items():
        if key not in normalized or normalized[key] is None:
            continue
        val = normalized[key]
        try:
            if kind == "bool":
                if isinstance(val, str):
                    cleaned[key] = val.strip().lower() in {"1", "true", "yes", "on"}
                else:
                    cleaned[key] = bool(val)
            elif kind == "int":
                cleaned[key] = max(int(lo), min(int(hi), int(float(val))))
            else:
                cleaned[key] = round(max(float(lo), min(float(hi), float(val))), 4)
        except (TypeError, ValueError):
            continue
    if "min_lot" in cleaned and "max_lot" in cleaned and cleaned["max_lot"] < cleaned["min_lot"]:
        cleaned["max_lot"] = cleaned["min_lot"]
    return cleaned


def apply_guardrails_profile(settings: Settings, profile: dict[str, Any] | None) -> Settings:
    """Return a Settings copy overridden by saved web risk/drawdown/guardrail settings."""
    if not profile:
        return settings
    updates = sanitize_guardrails_payload(profile)
    if not updates:
        return settings
    if "min_lot" in updates and "max_lot" not in updates and updates["min_lot"] > settings.max_lot:
        updates["max_lot"] = updates["min_lot"]
    if "max_lot" in updates and "min_lot" not in updates and updates["max_lot"] < settings.min_lot:
        updates["min_lot"] = updates["max_lot"]
    return replace(settings, **updates)


def extract_guardrails_snapshot(settings: Settings) -> dict[str, Any]:
    """Extract current editable guardrail fields from a resolved Settings object."""
    return {key: getattr(settings, key) for key in GUARDRAIL_FIELD_SPECS}
