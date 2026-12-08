"""Agent 3: Deterministic Money Management & Risk Guardrail Agent."""

from __future__ import annotations

import math
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

from agents.team_protocol import AgentReport
from config import Settings
from models import MarketSnapshot, NewsAssessment, PnLSnapshot, RiskDecision, TradeSignal
from mt5_bridge import SymbolSpec


class MoneyManagementAgent:
    """Enforces hard risk guardrails and exact MT5 lot-size math (100% deterministic)."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings

    @staticmethod
    def is_within_session(now_utc: datetime, start_hour: int, end_hour: int) -> bool:
        hour = now_utc.hour
        wd = now_utc.weekday()
        if start_hour == end_hour:
            # 24h market-hours mode starting at start_hour UTC (e.g. 21:00 UTC = 04:00 WIB Mon open)
            if wd == 5:
                return False
            if wd == 4 and hour >= 22:
                return False
            if wd == 6 and hour < start_hour:
                return False
            return True
        if start_hour < end_hour:
            return start_hour <= hour < end_hour
        return hour >= start_hour or hour < end_hour

    @staticmethod
    def is_position_at_breakeven(pos: dict[str, Any]) -> bool:
        """Return True if an open position has SL locked at or beyond entry price."""
        sl = float(pos.get("sl") or 0.0)
        entry = float(pos.get("price_open") or 0.0)
        if sl <= 0.0 or entry <= 0.0:
            return False
        if str(pos.get("type", "")).upper() == "BUY":
            return sl >= entry
        return sl <= entry

    def calculate_dynamic_lot(
        self,
        *,
        account_equity: float,
        sl_distance_price: float,
        spec: SymbolSpec,
    ) -> tuple[float, float, float, Optional[str]]:
        """Compute equity-based MT5 lot floored to volume_step and clamped to [min_lot, max_lot]."""
        if spec.trade_tick_size <= 0 or spec.trade_tick_value <= 0 or account_equity <= 0:
            return 0.0, 0.0, 0.0, "Symbol tick specification atau equity akun tidak valid untuk hitung lot."

        risk_budget_usd = account_equity * (self.settings.risk_per_trade_pct / 100.0)
        loss_per_1_lot = (sl_distance_price / spec.trade_tick_size) * spec.trade_tick_value
        if loss_per_1_lot <= 0:
            return 0.0, 0.0, 0.0, "Loss per lot <= 0."

        raw_lot = risk_budget_usd / loss_per_1_lot
        steps = math.floor(raw_lot / spec.volume_step)
        lot_size = round(steps * spec.volume_step, 4)

        min_allowed = max(spec.volume_min, self.settings.min_lot)
        max_allowed = min(spec.volume_max, self.settings.max_lot)

        if lot_size < min_allowed:
            min_lot_risk_usd = min_allowed * loss_per_1_lot
            min_lot_risk_pct = (min_lot_risk_usd / account_equity) * 100.0
            if min_lot_risk_pct > self.settings.risk_per_trade_pct * 2.0:
                return (
                    0.0,
                    0.0,
                    0.0,
                    (
                        f"Equity/SL membuat lot minimal ({min_allowed}) berisiko "
                        f"{min_lot_risk_pct:.2f}% > 2x batas {self.settings.risk_per_trade_pct:.2f}%."
                    ),
                )
            lot_size = min_allowed

        lot_size = round(min(lot_size, max_allowed), 4)
        actual_risk_usd = round(lot_size * loss_per_1_lot, 2)
        actual_risk_pct = round((actual_risk_usd / account_equity) * 100.0, 2)
        return lot_size, actual_risk_usd, actual_risk_pct, None

    def evaluate(
        self,
        *,
        signal: TradeSignal,
        snapshot: MarketSnapshot,
        spec: SymbolSpec,
        account_equity: float,
        open_positions: list[dict[str, Any]],
        news: Optional[NewsAssessment],
        pnl: Optional[PnLSnapshot],
        last_trade_time_utc: Optional[datetime],
        now_utc: Optional[datetime] = None,
        allow_news_blackout: bool = False,
    ) -> RiskDecision:
        now = now_utc or datetime.now(timezone.utc)

        # 1. Daily drawdown kill-switch
        if pnl is not None and pnl.daily_drawdown_pct >= self.settings.max_daily_loss_pct:
            return RiskDecision(
                approved=False,
                kill_switch_triggered=True,
                reason=(
                    f"Kill-switch aktif: daily drawdown {pnl.daily_drawdown_pct:.2f}% "
                    f">= batas {self.settings.max_daily_loss_pct:.2f}%."
                ),
            )

        # 2. Action check
        if signal.action == "WAIT":
            return RiskDecision(approved=False, reason="Analyst memberi sinyal WAIT.")

        # 3. Minimum confidence check
        if signal.confidence < 0.65:
            return RiskDecision(
                approved=False,
                reason=f"Confidence terlalu rendah ({signal.confidence:.2f} < 0.65).",
            )

        # 4. News blackout check
        if news is not None and news.block_new_trades and not allow_news_blackout:
            return RiskDecision(
                approved=False,
                reason=f"Diblokir News Agent ({news.risk_level}): {news.sources_summary}",
            )

        # 5. Session filter
        if not self.is_within_session(
            now, self.settings.session_start_utc, self.settings.session_end_utc
        ):
            return RiskDecision(
                approved=False,
                reason=(
                    f"Di luar jam sesi trading UTC ({self.settings.session_start_utc:02d}:00-"
                    f"{self.settings.session_end_utc:02d}:00, sekarang {now.hour:02d}:00 UTC)."
                ),
            )

        # 6. Spread check
        if snapshot.spread_points > self.settings.max_spread_points:
            return RiskDecision(
                approved=False,
                reason=(
                    f"Spread terlalu lebar ({snapshot.spread_points} pts "
                    f"> maks {self.settings.max_spread_points} pts)."
                ),
            )

        # 7. Max open positions & BE+ second-entry rule
        if len(open_positions) >= self.settings.max_open_positions:
            return RiskDecision(
                approved=False,
                reason=(
                    f"Batas posisi terbuka tercapai ({len(open_positions)}"
                    f"/{self.settings.max_open_positions})."
                ),
            )
        if (
            len(open_positions) > 0
            and self.settings.allow_second_entry_only_if_be
            and not all(self.is_position_at_breakeven(p) for p in open_positions)
        ):
            return RiskDecision(
                approved=False,
                reason="Posisi pertama belum terkunci di BE+ (ALLOW_SECOND_ENTRY_ONLY_IF_BE=true).",
            )

        # 8. Trade cooldown check
        if last_trade_time_utc is not None:
            elapsed = now - last_trade_time_utc
            cooldown = timedelta(seconds=self.settings.trade_cooldown_seconds)
            if elapsed < cooldown:
                remaining = int((cooldown - elapsed).total_seconds()) + 1
                return RiskDecision(
                    approved=False,
                    reason=f"Cooldown antar-trade aktif (tunggu ~{remaining} detik lagi).",
                )

        # 9. SL/TP geometry & RR ratio check
        if signal.stop_loss is None or signal.take_profit is None:
            return RiskDecision(approved=False, reason="Stop Loss atau Take Profit tidak tersedia.")

        entry_ref = snapshot.ask if signal.action == "BUY" else snapshot.bid
        if signal.action == "BUY":
            if not (signal.stop_loss < entry_ref < signal.take_profit):
                return RiskDecision(
                    approved=False,
                    reason=(
                        f"Level BUY tidak valid: SL={signal.stop_loss}, "
                        f"Entry={entry_ref}, TP={signal.take_profit}."
                    ),
                )
            sl_dist = entry_ref - signal.stop_loss
            tp_dist = signal.take_profit - entry_ref
        else:
            if not (signal.take_profit < entry_ref < signal.stop_loss):
                return RiskDecision(
                    approved=False,
                    reason=(
                        f"Level SELL tidak valid: TP={signal.take_profit}, "
                        f"Entry={entry_ref}, SL={signal.stop_loss}."
                    ),
                )
            sl_dist = signal.stop_loss - entry_ref
            tp_dist = entry_ref - signal.take_profit

        if sl_dist < self.settings.min_sl_price_distance:
            return RiskDecision(
                approved=False,
                sl_distance_price=round(sl_dist, spec.digits),
                reason=(
                    f"Jarak SL terlalu sempit (${sl_dist:.2f} < "
                    f"min ${self.settings.min_sl_price_distance:.2f})."
                ),
            )

        if sl_dist > self.settings.max_sl_price_distance:
            return RiskDecision(
                approved=False,
                sl_distance_price=round(sl_dist, spec.digits),
                reason=(
                    f"Jarak SL terlalu lebar (${sl_dist:.2f} > "
                    f"maks ${self.settings.max_sl_price_distance:.2f})."
                ),
            )

        rr_ratio = tp_dist / sl_dist
        if rr_ratio < self.settings.min_rr_ratio:
            return RiskDecision(
                approved=False,
                sl_distance_price=round(sl_dist, spec.digits),
                rr_ratio=round(rr_ratio, 2),
                reason=(
                    f"Risk:Reward terlalu kecil ({rr_ratio:.2f} < "
                    f"min {self.settings.min_rr_ratio:.2f})."
                ),
            )

        # 10. Exact MT5 Lot Size Calculation (bounded by min_lot & max_lot)
        lot_size, actual_risk_usd, actual_risk_pct, lot_err = self.calculate_dynamic_lot(
            account_equity=account_equity,
            sl_distance_price=sl_dist,
            spec=spec,
        )
        if lot_err is not None:
            return RiskDecision(
                approved=False,
                sl_distance_price=round(sl_dist, spec.digits),
                rr_ratio=round(rr_ratio, 2),
                reason=lot_err,
            )

        return RiskDecision(
            approved=True,
            reason=(
                f"Approved: lot={lot_size}, risk=${actual_risk_usd:.2f} "
                f"({actual_risk_pct:.2f}%), RR={rr_ratio:.2f}."
            ),
            lot_size=lot_size,
            risk_amount_usd=actual_risk_usd,
            risk_percent=actual_risk_pct,
            sl_distance_price=round(sl_dist, spec.digits),
            rr_ratio=round(rr_ratio, 2),
        )

    def assess_proposal(
        self,
        *,
        signal: TradeSignal,
        snapshot: MarketSnapshot,
        spec: SymbolSpec,
        account_equity: float,
        open_positions: list[dict[str, Any]],
        news: Optional[NewsAssessment],
        pnl: Optional[PnLSnapshot],
        last_trade_time_utc: Optional[datetime],
        now_utc: Optional[datetime] = None,
        allow_news_blackout: bool = False,
    ) -> tuple[AgentReport, RiskDecision]:
        """Committee risk evaluation: hard-veto ONLY for capital safety, soft flags otherwise."""
        now = now_utc or datetime.now(timezone.utc)

        def _hard(reason: str, *, kill: bool = False, sl_d: float = 0.0, rr: float = 0.0) -> tuple[AgentReport, RiskDecision]:
            dec = RiskDecision(
                approved=False,
                kill_switch_triggered=kill,
                sl_distance_price=sl_d,
                rr_ratio=rr,
                reason=reason,
            )
            rep = AgentReport(
                agent_id="execution_risk",
                stance="NEUTRAL",
                conviction=1.0,
                veto=True,
                veto_reason=reason,
                flags=[reason],
                headline=f"HARD VETO · {reason[:120]}",
                evidence={"kill_switch": kill, "spread_points": snapshot.spread_points},
            )
            return rep, dec

        if pnl is not None and pnl.daily_drawdown_pct >= self.settings.max_daily_loss_pct:
            return _hard(
                f"Kill-switch aktif: daily drawdown {pnl.daily_drawdown_pct:.2f}% >= batas {self.settings.max_daily_loss_pct:.2f}%.",
                kill=True,
            )

        if signal.action == "WAIT" or signal.stop_loss is None or signal.take_profit is None:
            return _hard("Tidak ada proposal entry atau level SL/TP dari Analyst.")

        if news is not None and news.block_new_trades and not allow_news_blackout:
            return _hard(f"Diblokir News Agent ({news.risk_level}): {news.sources_summary}")

        if not self.is_within_session(now, self.settings.session_start_utc, self.settings.session_end_utc):
            return _hard(
                f"Di luar jam sesi trading UTC ({self.settings.session_start_utc:02d}:00-{self.settings.session_end_utc:02d}:00)."
            )

        if snapshot.spread_points > int(self.settings.max_spread_points * 1.5):
            return _hard(
                f"Spread ekstrem ({snapshot.spread_points} pts > 1.5x batas {self.settings.max_spread_points} pts)."
            )

        if len(open_positions) >= self.settings.max_open_positions:
            return _hard(
                f"Batas posisi terbuka tercapai ({len(open_positions)}/{self.settings.max_open_positions})."
            )

        entry_ref = snapshot.ask if signal.action == "BUY" else snapshot.bid
        if signal.action == "BUY":
            if not (signal.stop_loss < entry_ref < signal.take_profit):
                return _hard(f"Level BUY tidak valid: SL={signal.stop_loss}, Entry={entry_ref}, TP={signal.take_profit}.")
            sl_dist = entry_ref - signal.stop_loss
            tp_dist = signal.take_profit - entry_ref
        else:
            if not (signal.take_profit < entry_ref < signal.stop_loss):
                return _hard(f"Level SELL tidak valid: TP={signal.take_profit}, Entry={entry_ref}, SL={signal.stop_loss}.")
            sl_dist = signal.stop_loss - entry_ref
            tp_dist = entry_ref - signal.take_profit

        rr_ratio = tp_dist / sl_dist if sl_dist > 0 else 0.0
        if sl_dist < self.settings.min_sl_price_distance:
            return _hard(
                f"Jarak SL terlalu sempit (${sl_dist:.2f} < min ${self.settings.min_sl_price_distance:.2f}).",
                sl_d=round(sl_dist, spec.digits),
                rr=round(rr_ratio, 2),
            )
        if sl_dist > self.settings.max_sl_price_distance * 1.5:
            return _hard(
                f"Jarak SL terlalu ekstrem (${sl_dist:.2f} > 1.5x maks ${self.settings.max_sl_price_distance:.2f}).",
                sl_d=round(sl_dist, spec.digits),
                rr=round(rr_ratio, 2),
            )
        if rr_ratio < 0.9:
            return _hard(
                f"Risk:Reward terlalu buruk ({rr_ratio:.2f} < 0.90).",
                sl_d=round(sl_dist, spec.digits),
                rr=round(rr_ratio, 2),
            )

        lot_size, actual_risk_usd, actual_risk_pct, lot_err = self.calculate_dynamic_lot(
            account_equity=account_equity,
            sl_distance_price=sl_dist,
            spec=spec,
        )
        if lot_err is not None or lot_size <= 0:
            return _hard(
                lot_err or "Lot dinamis <= 0.",
                sl_d=round(sl_dist, spec.digits),
                rr=round(rr_ratio, 2),
            )

        # Soft warnings (inform Master Agent GM instead of blocking)
        flags: list[str] = []
        penalty = 0.0
        lot_mult = 1.0
        if snapshot.spread_points > self.settings.max_spread_points:
            flags.append(f"Spread agak lebar ({snapshot.spread_points} pts > {self.settings.max_spread_points}) (-0.12)")
            penalty += 0.12
            lot_mult = min(lot_mult, 0.75)
        if (
            len(open_positions) > 0
            and self.settings.allow_second_entry_only_if_be
            and not all(self.is_position_at_breakeven(p) for p in open_positions)
        ):
            flags.append("Posisi ke-1 belum BE+ (risiko posisi ganda) (-0.22)")
            penalty += 0.22
            lot_mult = min(lot_mult, 0.5)
        if last_trade_time_utc is not None:
            elapsed = now - last_trade_time_utc
            cooldown = timedelta(seconds=self.settings.trade_cooldown_seconds)
            if elapsed < cooldown:
                rem = int((cooldown - elapsed).total_seconds()) + 1
                if rem > (self.settings.trade_cooldown_seconds * 0.65):
                    return _hard(f"Cooldown antar-trade baru saja mulai (tunggu {rem}s lagi).", sl_d=round(sl_dist, spec.digits), rr=round(rr_ratio, 2))
                flags.append(f"Cooldown tersisa {rem}s (-0.08)")
                penalty += 0.08
        if signal.confidence < 0.65:
            flags.append(f"Confidence rendah ({signal.confidence:.2f} < 0.65) -> ditimbang lewat skor GM (-0.08)")
            penalty += 0.08
        if rr_ratio < self.settings.min_rr_ratio:
            flags.append(f"R:R di bawah target ({rr_ratio:.2f} < {self.settings.min_rr_ratio:.2f}) (-0.12)")
            penalty += 0.12

        if lot_mult < 0.99:
            steps = math.floor((lot_size * lot_mult) / spec.volume_step)
            lot_size = round(max(spec.volume_min, steps * spec.volume_step), 4)
            loss_per_lot = (sl_dist / spec.trade_tick_size) * spec.trade_tick_value
            actual_risk_usd = round(lot_size * loss_per_lot, 2)
            actual_risk_pct = round((actual_risk_usd / account_equity) * 100.0, 2) if account_equity > 0 else 0.0

        dec = RiskDecision(
            approved=True,
            reason=(
                f"Pass Risk Guard: lot={lot_size}, risk=${actual_risk_usd:.2f} "
                f"({actual_risk_pct:.2f}%), RR=1:{rr_ratio:.2f}."
                + (f" | Notes: {'; '.join(flags[:2])}" if flags else "")
            ),
            lot_size=lot_size,
            risk_amount_usd=actual_risk_usd,
            risk_percent=actual_risk_pct,
            sl_distance_price=round(sl_dist, spec.digits),
            rr_ratio=round(rr_ratio, 2),
        )
        rep = AgentReport(
            agent_id="execution_risk",
            stance=signal.action,
            conviction=min(1.0, round(0.5 + min(0.5, rr_ratio * 0.15), 2)),
            veto=False,
            flags=flags,
            flag_penalties=round(penalty, 3),
            proposed_side=signal.action,
            rr_ratio=round(rr_ratio, 2),
            lot_size=lot_size,
            risk_amount_usd=actual_risk_usd,
            risk_percent=actual_risk_pct,
            headline=f"PASS · Lot={lot_size} (${actual_risk_usd:.2f} / {actual_risk_pct:.2f}%) · R:R 1:{rr_ratio:.2f}",
            evidence={
                "sl_distance_price": round(sl_dist, spec.digits),
                "rr_ratio": round(rr_ratio, 2),
                "spread_points": snapshot.spread_points,
                "open_positions_count": len(open_positions),
            },
        )
        return rep, dec
