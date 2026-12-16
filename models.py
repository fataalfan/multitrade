"""Pydantic data models shared across all agents, risk guardrails, and MT5 bridge."""

from __future__ import annotations

from typing import Any, Literal, Optional
from pydantic import BaseModel, Field, field_validator


class CandleSummary(BaseModel):
    """Compact OHLCV + indicator summary for one timeframe."""

    timeframe: Literal["H4", "H1", "M15", "M5", "M1"]
    last_close: float
    last_open: float
    last_high: float
    last_low: float
    ema_fast: float
    ema_slow: float
    ema_trend: Optional[float] = None
    rsi_14: float
    atr_14: float
    swing_high: float
    swing_low: float
    trend_label: Literal["BULLISH", "BEARISH", "RANGING"]
    recent_candles: list[dict[str, float | str]] = Field(default_factory=list)


class MarketSnapshot(BaseModel):
    """Multi-timeframe market snapshot for XAUUSD."""

    symbol: str
    timestamp_utc: str
    bid: float
    ask: float
    spread_points: int
    point: float
    digits: int
    h4: Optional[CandleSummary] = None
    h1: CandleSummary
    m15: Optional[CandleSummary] = None
    m5: CandleSummary
    m1: CandleSummary


class NewsAssessment(BaseModel):
    """Structured output from the Research News Agent."""

    timestamp_utc: str = Field(description="UTC ISO timestamp when news was evaluated.")
    risk_level: Literal["LOW", "MEDIUM", "HIGH", "BLACKOUT"] = Field(
        description="BLACKOUT if high-impact USD/Gold release is imminent or just released."
    )
    macro_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = Field(
        description="Macro directional bias for XAUUSD based on USD, yields, Fed, and geopolitics."
    )
    block_new_trades: bool = Field(
        description="True if new entries should be blocked due to imminent high-impact news volatility."
    )
    upcoming_events: list[str] = Field(
        default_factory=list,
        description="Key scheduled economic events or catalysts today affecting USD/Gold.",
    )
    sources_summary: str = Field(
        description="Concise summary of current macro/gold catalysts and why risk_level was chosen."
    )

    @field_validator("risk_level", mode="before")
    @classmethod
    def _coerce_risk_level(cls, value: Any) -> str:
        s = str(value or "LOW").strip().upper()
        return s if s in ("LOW", "MEDIUM", "HIGH", "BLACKOUT") else "LOW"

    @field_validator("macro_bias", mode="before")
    @classmethod
    def _coerce_macro_bias(cls, value: Any) -> str:
        s = str(value or "NEUTRAL").strip().upper()
        if s in ("BULLISH", "BUY", "UP"):
            return "BULLISH"
        if s in ("BEARISH", "SELL", "DOWN"):
            return "BEARISH"
        return "NEUTRAL"

    @field_validator("sources_summary", mode="before")
    @classmethod
    def _coerce_sources_summary(cls, value: Any) -> str:
        if value is None:
            return ""
        return value if isinstance(value, str) else str(value)

    @field_validator("upcoming_events", mode="before")
    @classmethod
    def _coerce_upcoming_events(cls, value: Any) -> list[str]:
        """Coerce LLM dict objects or single strings in upcoming_events into readable strings."""
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if not isinstance(value, (list, tuple)):
            return [str(value)]
        out: list[str] = []
        for item in value:
            if isinstance(item, str):
                s = item.strip()
                if s:
                    out.append(s)
            elif isinstance(item, dict):
                ts = str(item.get("time_utc") or item.get("date") or item.get("published") or "").strip()
                imp = str(item.get("impact") or "").strip()
                title = str(item.get("title") or item.get("event") or item.get("name") or "").strip()
                parts = []
                if ts:
                    parts.append(ts)
                if imp:
                    parts.append(f"[{imp}]")
                if title:
                    parts.append(title)
                if parts:
                    out.append(" ".join(parts))
                else:
                    compact = ", ".join(f"{k}: {v}" for k, v in item.items() if v not in (None, ""))
                    if compact:
                        out.append(compact)
            elif item is not None:
                out.append(str(item))
        return out


class TradeSignal(BaseModel):
    """Structured output from the Market Analyst Agent."""

    action: Literal["BUY", "SELL", "WAIT"] = Field(
        default="WAIT",
        description="Trading decision. Choose WAIT unless H1, M5, and M1 align clearly.",
    )
    confidence: float = Field(
        default=0.0,
        ge=0.0,
        le=1.0,
        description="Confidence score from 0.0 to 1.0.",
    )
    setup_name: str = Field(
        default="NO_SETUP",
        description="Short name of the setup from the active skill, e.g. 'H1_Trend_M5_Pullback_M1_Rejection' (use 'NO_SETUP' when WAIT, never null).",
    )
    entry_price: Optional[float] = Field(
        default=None,
        description="Proposed market entry reference price (Ask for BUY, Bid for SELL, null for WAIT).",
    )
    stop_loss: Optional[float] = Field(
        default=None,
        description="Proposed Stop Loss price level (null if WAIT).",
    )
    take_profit: Optional[float] = Field(
        default=None,
        description="Proposed Take Profit price level (null if WAIT).",
    )
    h1_bias: Literal["BULLISH", "BEARISH", "NEUTRAL"] = "NEUTRAL"
    m5_structure: str = Field(default="", description="Brief assessment of M5 structure/pullback.")
    m1_trigger: str = Field(default="", description="Brief assessment of M1 entry trigger.")
    reasoning: str = Field(default="", description="Concise explanation referencing H1, M5, M1, and news context.")

    @field_validator("action", mode="before")
    @classmethod
    def _coerce_action(cls, value: Any) -> str:
        s = str(value or "WAIT").strip().upper()
        return s if s in ("BUY", "SELL", "WAIT") else "WAIT"

    @field_validator("confidence", mode="before")
    @classmethod
    def _coerce_confidence(cls, value: Any) -> float:
        if value in (None, ""):
            return 0.0
        try:
            v = float(value)
        except (TypeError, ValueError):
            return 0.0
        if 1.0 < v <= 100.0:
            v = v / 100.0
        return max(0.0, min(1.0, v))

    @field_validator("setup_name", mode="before")
    @classmethod
    def _coerce_setup_name(cls, value: Any) -> str:
        if value is None:
            return "NO_SETUP"
        s = str(value).strip()
        return s if s else "NO_SETUP"

    @field_validator("h1_bias", mode="before")
    @classmethod
    def _coerce_h1_bias(cls, value: Any) -> str:
        s = str(value or "NEUTRAL").strip().upper()
        if s in ("BULLISH", "BUY", "UP", "UPTREND"):
            return "BULLISH"
        if s in ("BEARISH", "SELL", "DOWN", "DOWNTREND"):
            return "BEARISH"
        return "NEUTRAL"

    @field_validator("m5_structure", "m1_trigger", "reasoning", mode="before")
    @classmethod
    def _coerce_text_fields(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value
        if isinstance(value, (list, tuple)):
            return "; ".join(str(x) for x in value if x not in (None, ""))
        return str(value)

    @field_validator("entry_price", "stop_loss", "take_profit", mode="before")
    @classmethod
    def _coerce_opt_prices(cls, value: Any) -> Optional[float]:
        if value in (None, "", "null", "None"):
            return None
        try:
            v = float(value)
            return v if v > 0 else None
        except (TypeError, ValueError):
            return None


class RiskDecision(BaseModel):
    """Deterministic validation and position-sizing decision from the Money Management Agent."""

    approved: bool
    reason: str
    lot_size: float = 0.0
    risk_amount_usd: float = 0.0
    risk_percent: float = 0.0
    sl_distance_price: float = 0.0
    rr_ratio: float = 0.0
    kill_switch_triggered: bool = False


class ExecutionResult(BaseModel):
    """Result of order execution or dry-run simulation."""

    executed: bool
    dry_run: bool
    ticket: Optional[int] = None
    symbol: str
    action: str
    lot_size: float = 0.0
    price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    retcode: Optional[int] = None
    comment: str = ""


class ClosedTradeRecord(BaseModel):
    """Summary of a closed MT5 deal/trade."""

    ticket: int
    order_id: int
    symbol: str
    side: str
    volume: float
    price: float
    profit: float
    swap: float
    commission: float
    net_pnl: float
    time_utc: str
    comment: str = ""


class PnLSnapshot(BaseModel):
    """Portfolio and PnL report generated by the PnL Auditor Agent."""

    timestamp_utc: str
    account_login: Optional[int] = None
    currency: str = "USD"
    balance: float
    equity: float
    margin_free: float
    floating_pnl: float
    daily_realized_pnl: float
    daily_total_pnl: float
    daily_drawdown_pct: float
    open_positions_count: int
    total_closed_trades: int
    win_rate_pct: float
    profit_factor: float
    avg_win_usd: float
    avg_loss_usd: float
    recent_trades: list[ClosedTradeRecord] = Field(default_factory=list)


class SkillProposal(BaseModel):
    """Structured skill/strategy update proposed by the Meta-Brain Agent."""

    diagnosis: str = Field(
        description="Root cause analysis of recent wins/losses and missed opportunities."
    )
    hypothesis: str = Field(
        description="Specific change expected to improve risk-adjusted expectancy."
    )
    proposed_skill_markdown: str = Field(
        description="Complete updated Markdown playbook for xauusd_h1_m5_m1_active.md."
    )
    suggested_parameter_notes: list[str] = Field(
        default_factory=list,
        description="Optional suggested tuning notes for .env risk/session parameters (human must apply).",
    )
    expected_impact: str = Field(
        default="",
        description="Expected effect on win rate, drawdown, or trade frequency.",
    )

    @field_validator("diagnosis", "hypothesis", "proposed_skill_markdown", "expected_impact", mode="before")
    @classmethod
    def _coerce_proposal_text(cls, value: Any) -> str:
        if value is None:
            return ""
        return value if isinstance(value, str) else str(value)

    @field_validator("suggested_parameter_notes", mode="before")
    @classmethod
    def _coerce_param_notes(cls, value: Any) -> list[str]:
        if value is None:
            return []
        if isinstance(value, str):
            return [value.strip()] if value.strip() else []
        if isinstance(value, (list, tuple)):
            return [str(x).strip() for x in value if x not in (None, "")]
        return [str(value)]
