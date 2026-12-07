"""Cost Governor: token usage ledger + daily AI budget tied to money management.

Every LLM call (Gemini Interactions or OpenAI-compatible gateways such as Sumopod) is
recorded with its agent, model, tokens and estimated USD cost. Before an agent spends
tokens it asks the governor for permission; the governor compares today's AI spend with
the daily budget and with today's realized trading profit so the bot never burns more on
tokens than it earns.
"""

from __future__ import annotations

import copy
import logging
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from gemini_client import set_usage_sink
from storage import BotStorage

logger = logging.getLogger("xauusd_bot.cost")

COST_SETTINGS_KEY = "cost_governor_settings"

# Prices are USD per 1M tokens: [input, output]. They are estimates and editable from the web.
DEFAULT_PRICES: dict[str, list[float]] = {
    "gpt-4o-mini": [0.15, 0.60],
    "gpt-4.1-mini": [0.40, 1.60],
    "gpt-4o": [2.50, 10.00],
    "gemini-3.5-flash-lite": [0.10, 0.40],
    "gemini-2.5-flash-lite": [0.10, 0.40],
    "gemini-2.5-flash": [0.30, 2.50],
    "gemini-2.5-pro": [1.25, 10.00],
    "gemini-4-hydrogen": [1.25, 10.00],
    "default": [0.50, 2.00],
}

DEFAULT_COST_SETTINGS: dict[str, Any] = {
    "enabled": True,
    "daily_budget_usd": 2.0,
    "max_cost_to_profit_pct": 20.0,
    "free_allowance_usd": 0.5,
    "analyst_min_interval_seconds": 300,
    "analyst_require_trigger": True,
    "news_min_interval_minutes": 30,
    "gm_llm_grey_zone": True,
    "prices": DEFAULT_PRICES,
}

_NUMERIC_LIMITS: dict[str, tuple[float, float]] = {
    "daily_budget_usd": (0.0, 500.0),
    "max_cost_to_profit_pct": (0.0, 100.0),
    "free_allowance_usd": (0.0, 100.0),
    "analyst_min_interval_seconds": (30, 7200),
    "news_min_interval_minutes": (5, 720),
}
_BOOL_KEYS = ("enabled", "analyst_require_trigger", "gm_llm_grey_zone")

# Priorities: who may still spend tokens in each budget level
PRIORITY_USER = "user"          # user-initiated chat / connection tests
PRIORITY_DECISION = "decision"  # Master Agent grey-zone deliberation
PRIORITY_CRITICAL = "critical"  # protecting open positions on news shock
PRIORITY_ROUTINE = "routine"    # periodic scans, news refresh, self-learning enrichment

LEVEL_NORMAL = "NORMAL"
LEVEL_SAVING = "HEMAT"
LEVEL_STOP = "STOP"


def merge_cost_settings(raw: Optional[dict[str, Any]]) -> dict[str, Any]:
    cfg = copy.deepcopy(DEFAULT_COST_SETTINGS)
    if not isinstance(raw, dict):
        return cfg
    for key in _BOOL_KEYS:
        if key in raw:
            cfg[key] = bool(raw[key])
    for key, (lo, hi) in _NUMERIC_LIMITS.items():
        if key in raw:
            try:
                val = float(raw[key])
            except (TypeError, ValueError):
                continue
            val = max(lo, min(hi, val))
            cfg[key] = int(val) if isinstance(DEFAULT_COST_SETTINGS[key], int) else round(val, 4)
    prices = raw.get("prices")
    if isinstance(prices, dict):
        merged = dict(cfg["prices"])
        for model, pair in prices.items():
            try:
                pin, pout = float(pair[0]), float(pair[1])
            except (TypeError, ValueError, IndexError, KeyError):
                continue
            name = str(model).strip().lower()
            if name and pin >= 0 and pout >= 0:
                merged[name] = [round(pin, 4), round(pout, 4)]
        cfg["prices"] = merged
    return cfg


def price_for_model(prices: dict[str, list[float]], model: str) -> tuple[list[float], str]:
    """Exact match first, then the longest price key contained in the model name, else default."""
    name = str(model or "").strip().lower().replace("models/", "")
    if name in prices:
        return prices[name], name
    best = ""
    for key in prices:
        if key != "default" and key in name and len(key) > len(best):
            best = key
    if best:
        return prices[best], best
    return prices.get("default", DEFAULT_PRICES["default"]), "default"


def compute_cost_usd(prices: dict[str, list[float]], model: str, tin: int, tout: int) -> float:
    pair, _ = price_for_model(prices, model)
    return (max(0, tin) * pair[0] + max(0, tout) * pair[1]) / 1_000_000.0


class CostGovernor:
    """Decides whether an agent may spend tokens right now, based on budget and today's PnL."""

    def __init__(self, storage: BotStorage, tz_offset_hours: int = 7) -> None:
        self.storage = storage
        self.tz_offset_hours = int(tz_offset_hours)

    # ------------------------------------------------------------------ settings
    def get_settings(self) -> dict[str, Any]:
        return merge_cost_settings(self.storage.get_json_state(COST_SETTINGS_KEY))

    def save_settings(self, update: dict[str, Any]) -> dict[str, Any]:
        current = self.get_settings()
        raw = {**current, **{k: v for k, v in (update or {}).items() if k != "prices"}}
        if isinstance(update, dict) and isinstance(update.get("prices"), dict):
            raw["prices"] = {**current["prices"], **update["prices"]}
        merged = merge_cost_settings(raw)
        self.storage.set_json_state(COST_SETTINGS_KEY, merged)
        return merged

    # ------------------------------------------------------------------ day window
    def day_start_utc(self, now_utc: Optional[datetime] = None) -> datetime:
        now = now_utc or datetime.now(timezone.utc)
        local = now + timedelta(hours=self.tz_offset_hours)
        local_midnight = local.replace(hour=0, minute=0, second=0, microsecond=0)
        return local_midnight - timedelta(hours=self.tz_offset_hours)

    def today_usage(self, now_utc: Optional[datetime] = None) -> dict[str, Any]:
        return self.storage.get_llm_usage_summary(self.day_start_utc(now_utc).isoformat())

    def today_realized_pnl_usd(self, now_utc: Optional[datetime] = None) -> float:
        snap = self.storage.get_latest_pnl()
        if snap is None:
            return 0.0
        try:
            ts = datetime.fromisoformat(str(snap.timestamp_utc).replace("Z", "+00:00"))
        except ValueError:
            return 0.0
        if ts < self.day_start_utc(now_utc):
            return 0.0
        pnl = float(snap.daily_realized_pnl or 0.0)
        if str(snap.currency or "").upper().startswith("USC"):
            pnl /= 100.0  # cent account -> USD
        return pnl

    # ------------------------------------------------------------------ decision
    def status(self, now_utc: Optional[datetime] = None) -> dict[str, Any]:
        cfg = self.get_settings()
        usage = self.today_usage(now_utc)
        spent = float(usage["total"]["cost_usd"])
        pnl = self.today_realized_pnl_usd(now_utc)
        budget = float(cfg["daily_budget_usd"])
        level = LEVEL_NORMAL
        reason = "Biaya AI masih dalam batas aman."
        profit_cap = max(0.0, pnl) * float(cfg["max_cost_to_profit_pct"]) / 100.0
        if not cfg["enabled"]:
            reason = "Cost Governor dimatikan (tanpa batas biaya)."
        elif spent >= budget:
            level = LEVEL_STOP
            reason = (
                f"Anggaran harian habis (${spent:.3f} ≥ ${budget:.2f}). AI berhenti; "
                "bot lanjut dengan skill + risk deterministik."
            )
        elif spent >= float(cfg["free_allowance_usd"]) and spent >= profit_cap:
            level = LEVEL_SAVING
            reason = (
                f"Mode hemat: biaya ${spent:.3f} sudah melewati jatah gratis "
                f"${float(cfg['free_allowance_usd']):.2f} dan > {cfg['max_cost_to_profit_pct']:.0f}% "
                f"profit hari ini (${pnl:.2f}). Hanya keputusan GM yang boleh pakai AI."
            )
        return {
            "level": level,
            "reason": reason,
            "spent_usd": round(spent, 4),
            "budget_usd": budget,
            "remaining_usd": round(max(0.0, budget - spent), 4),
            "today_realized_pnl_usd": round(pnl, 2),
            "profit_cap_usd": round(profit_cap, 4),
            "net_after_ai_usd": round(pnl - spent, 2),
            "usage": usage,
            "settings": cfg,
        }

    def allow(self, agent_id: str, priority: str = PRIORITY_ROUTINE) -> tuple[bool, str]:
        st = self.status()
        level = st["level"]
        if priority == PRIORITY_USER or level == LEVEL_NORMAL:
            return True, st["reason"]
        if level == LEVEL_SAVING and priority in (PRIORITY_DECISION, PRIORITY_CRITICAL):
            return True, st["reason"]
        return False, f"[{level}] {st['reason']}"


def install_usage_sink(storage: BotStorage) -> None:
    """Route every LLM call's usage into the SQLite cost ledger for this process."""

    def _sink(evt: dict[str, Any]) -> None:
        cfg = merge_cost_settings(storage.get_json_state(COST_SETTINGS_KEY))
        cost = compute_cost_usd(
            cfg["prices"], evt["model"], evt["input_tokens"], evt["output_tokens"]
        )
        storage.record_llm_usage(
            agent_id=evt.get("agent_id") or "unknown",
            purpose=evt.get("purpose") or "",
            model=evt.get("model") or "",
            input_tokens=evt["input_tokens"],
            output_tokens=evt["output_tokens"],
            cost_usd=cost,
            estimated=bool(evt.get("estimated")),
        )

    set_usage_sink(_sink)
