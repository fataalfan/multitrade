"""Coordinates the 5 agents (News, Analyst, Risk, PnL, Meta-Brain) and MT5 execution."""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import Optional

from agents.analyst_agent import MarketAnalystAgent
from agents.master_agent import MasterAgent, apply_lot_multiplier
from agents.meta_brain_agent import MetaBrainAgent, _infer_category_from_comment
from agents.news_agent import NewsResearchAgent
from agents.pnl_agent import PnLAuditorAgent
from agents.risk_agent import MoneyManagementAgent
from config import (
    Settings,
    apply_account_profile,
    apply_guardrails_profile,
    apply_llm_profile,
)
from gemini_client import GeminiStructuredClient
from models import ExecutionResult, NewsAssessment, PnLSnapshot, RiskDecision, TradeSignal
from mt5_bridge import MT5Bridge
from skill_manager import SkillManager
from storage import BotStorage

logger = logging.getLogger("xauusd_bot")


class TradingOrchestrator:
    """Runs individual agent jobs and full XAUUSD multi-agent trading cycles."""

    def __init__(self, settings: Settings) -> None:
        self.base_settings = settings
        self.base_settings.ensure_dirs()
        self.storage = BotStorage(settings.db_path)
        self.storage.ensure_default_mt5_account(settings)
        self._account_epoch = self.storage.get_mt5_account_epoch()
        self._llm_epoch = self.storage.get_llm_epoch()
        self._guardrails_epoch = self.storage.get_guardrails_epoch()
        resolved = apply_account_profile(settings, self.storage.get_active_mt5_account())
        resolved = apply_llm_profile(resolved, self.storage.get_llm_settings())
        resolved = apply_guardrails_profile(resolved, self.storage.get_guardrails_settings())
        self.settings = resolved
        self.mt5 = MT5Bridge(resolved)
        self.risk_agent = MoneyManagementAgent(resolved)
        self.pnl_agent = PnLAuditorAgent(self.mt5, self.storage)
        self._gemini: Optional[GeminiStructuredClient] = None

    def _resolve_latest_settings(self) -> Settings:
        resolved = apply_account_profile(self.base_settings, self.storage.get_active_mt5_account())
        resolved = apply_llm_profile(resolved, self.storage.get_llm_settings())
        return apply_guardrails_profile(resolved, self.storage.get_guardrails_settings())

    def _sync_llm_settings(self) -> bool:
        llm_epoch = self.storage.get_llm_epoch()
        if llm_epoch != self._llm_epoch:
            self.settings = apply_llm_profile(self.settings, self.storage.get_llm_settings())
            self._llm_epoch = llm_epoch
            self._gemini = None
            return True
        return False

    def _sync_guardrails_settings(self) -> bool:
        guard_epoch = self.storage.get_guardrails_epoch()
        if guard_epoch != self._guardrails_epoch:
            self.settings = self._resolve_latest_settings()
            self.mt5.settings = self.settings
            self.risk_agent.settings = self.settings
            self._guardrails_epoch = guard_epoch
            logger.info(
                "[GuardrailsSync] Update diterapkan: MaxDD=%.2f%% | Risk=%.2f%% | MaxSpread=%d | DryRun=%s",
                self.settings.max_daily_loss_pct,
                self.settings.risk_per_trade_pct,
                self.settings.max_spread_points,
                self.settings.dry_run,
            )
            return True
        return False

    def sync_active_account(self, reconnect: bool = True) -> bool:
        """Reload active saved MT5 account, AI model settings, or risk guardrails if changed from Web."""
        llm_changed = self._sync_llm_settings()
        guard_changed = self._sync_guardrails_settings()
        epoch = self.storage.get_mt5_account_epoch()
        if epoch == self._account_epoch:
            return llm_changed or guard_changed

        resolved = self._resolve_latest_settings()
        was_connected = self.mt5._connected
        if was_connected:
            self.mt5.shutdown()
        self.settings = resolved
        self.mt5.settings = resolved
        self.mt5._resolved_symbol = None
        self.mt5._broker_offset_sec = None
        self.risk_agent.settings = resolved
        self._account_epoch = epoch
        logger.info(
            "[AccountSync] Beralih ke akun MT5 #%s (%s | demo_only=%s)",
            resolved.mt5_login,
            resolved.mt5_server,
            resolved.demo_only,
        )
        if reconnect and was_connected:
            self.mt5.connect()
        return True

    def _get_gemini(self) -> GeminiStructuredClient:
        self._sync_llm_settings()
        if self._gemini is None:
            self._gemini = GeminiStructuredClient(
                self.settings.gemini_api_key,
                fallback_model=self.settings.gemini_fallback_model,
                provider=self.settings.llm_provider,
                base_url=self.settings.llm_base_url,
            )
        return self._gemini

    def ensure_mt5_connected(self) -> None:
        self.sync_active_account(reconnect=False)
        if not self.mt5._connected:
            self.mt5.connect()

    def run_news_research(self) -> NewsAssessment:
        """Run News Research Agent and persist latest assessment."""
        self.storage.update_agent_status(
            "news_research", "WORKING", "Memindai berita makro USD & kalender ekonomi XAUUSD..."
        )
        agent = NewsResearchAgent(self.settings, self._get_gemini())
        assessment = agent.run()
        self.storage.save_news_assessment(assessment)
        self.storage.update_agent_status(
            "news_research",
            "ACTIVE",
            "Memantau rilis berita makro & risiko blackout USD/Gold",
            last_output=f"Risk={assessment.risk_level} | Bias={assessment.macro_bias} | {assessment.sources_summary[:140]}",
        )
        logger.info(
            "[NewsAgent] risk=%s | bias=%s | block=%s | %s",
            assessment.risk_level,
            assessment.macro_bias,
            assessment.block_new_trades,
            assessment.sources_summary,
        )
        return assessment

    def _get_fresh_news(self) -> NewsAssessment:
        latest = self.storage.get_latest_news()
        if latest is not None:
            try:
                ts = datetime.fromisoformat(latest.timestamp_utc.replace("Z", "+00:00"))
                age = datetime.now(timezone.utc) - ts
                if age < timedelta(minutes=self.settings.news_interval_minutes):
                    return latest
            except ValueError:
                pass
        return self.run_news_research()

    def run_pnl_monitor(self) -> PnLSnapshot:
        """Run PnL Auditor Agent and warn if drawdown approaches kill-switch."""
        self.ensure_mt5_connected()
        snapshot = self.pnl_agent.run(days=7)
        logger.info(
            "[PnLAgent] balance=%.2f | equity=%.2f | floating=%.2f | daily=%.2f | dd=%.2f%% | WR=%.1f%% | PF=%.2f",
            snapshot.balance,
            snapshot.equity,
            snapshot.floating_pnl,
            snapshot.daily_total_pnl,
            snapshot.daily_drawdown_pct,
            snapshot.win_rate_pct,
            snapshot.profit_factor,
        )
        if snapshot.daily_drawdown_pct >= self.settings.max_daily_loss_pct:
            logger.warning(
                "[PnLAgent] KILL-SWITCH THRESHOLD REACHED (%.2f%% >= %.2f%%)!",
                snapshot.daily_drawdown_pct,
                self.settings.max_daily_loss_pct,
            )
        return snapshot

    def run_trading_cycle(self, bypass_prefilter: bool = False) -> dict[str, object]:
        """Execute one full multi-agent cycle: PnL -> News -> Market -> Analyst -> Risk -> MT5."""
        self.ensure_mt5_connected()
        pnl = self.run_pnl_monitor()

        try:
            news = self._get_fresh_news()
        except Exception as exc:
            logger.warning("[NewsAgent] Gagal mengambil berita (%s). Menggunakan mode hati-hati.", exc)
            news = NewsAssessment(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                risk_level="HIGH",
                macro_bias="NEUTRAL",
                block_new_trades=False,
                upcoming_events=[],
                sources_summary=f"Fallback news assessment karena error: {exc}",
            )

        snapshot = self.mt5.get_market_snapshot()
        spec = self.mt5.get_symbol_spec()
        open_positions = self.mt5.get_open_positions(magic_only=True)
        last_trade_time = self.storage.get_last_executed_trade_time()
        now_utc = datetime.now(timezone.utc)

        # Deterministic pre-filter before invoking Gemini Analyst to save latency & API cost
        if not bypass_prefilter:
            prefilter_reason = self._check_prefilter(
                pnl=pnl,
                news=news,
                spread_points=snapshot.spread_points,
                open_count=len(open_positions),
                last_trade_time=last_trade_time,
                now_utc=now_utc,
            )
            if prefilter_reason is not None:
                logger.info("[PreFilter] Skip Analyst LLM: %s", prefilter_reason)
                return {
                    "skipped": True,
                    "reason": prefilter_reason,
                    "market": snapshot.model_dump(),
                    "news": news.model_dump(),
                    "pnl": pnl.model_dump(),
                }

        self.storage.update_agent_status(
            "technical_analyst",
            "WORKING",
            f"Menganalisis {snapshot.symbol} top-down (H4/H1/M15/M5/M1) dengan skill aktif...",
        )
        analyst = MarketAnalystAgent(self.settings, self._get_gemini())
        signal: TradeSignal = analyst.run(snapshot, news, open_positions)
        skill_mgr = SkillManager(self.settings)
        valid_ids = {str(c["id"]) for c in skill_mgr.list_categories()}
        inferred_skill = _infer_category_from_comment(
            f"AI_{signal.setup_name}",
            valid_ids,
            default_id=(
                "strict_execution_rules"
                if any(c.get("id") == "strict_execution_rules" and c.get("enabled") for c in skill_mgr.list_categories())
                else "smc"
            ),
        )

        # Enforce Master Agent minimum TP target (e.g. >= 1000 points / 100 pips in CONSERVATIVE) before Risk validation
        try:
            master_llm = self._get_gemini()
        except Exception:
            master_llm = None
        master = MasterAgent(self.settings, self.storage, master_llm)
        exec_prof = master.execution_profile("CONSERVATIVE", inferred_skill)
        if signal.action in ("BUY", "SELL") and signal.take_profit is not None and exec_prof["master_controlled"]:
            min_tp_px = int(exec_prof["min_tp_points"]) * spec.point
            ref_px = snapshot.ask if signal.action == "BUY" else snapshot.bid
            if signal.action == "BUY" and signal.take_profit < (ref_px + min_tp_px):
                signal = signal.model_copy(
                    update={"take_profit": round(ref_px + min_tp_px, spec.digits)}
                )
            elif signal.action == "SELL" and signal.take_profit > (ref_px - min_tp_px):
                signal = signal.model_copy(
                    update={"take_profit": round(ref_px - min_tp_px, spec.digits)}
                )

        self.storage.update_agent_status(
            "technical_analyst",
            "ACTIVE",
            f"Memantau struktur & bias {snapshot.symbol}",
            last_output=f"{signal.action} (conf={signal.confidence:.2f}, setup={signal.setup_name}, H1={signal.h1_bias})",
        )
        logger.info(
            "[AnalystAgent] action=%s | conf=%.2f | setup=%s | H1=%s | %s",
            signal.action,
            signal.confidence,
            signal.setup_name,
            signal.h1_bias,
            signal.reasoning,
        )

        self.storage.update_agent_status(
            "execution_risk",
            "WORKING",
            f"Memvalidasi guardrail risiko & dynamic lot untuk sinyal {signal.action}...",
        )
        risk: RiskDecision = self.risk_agent.evaluate(
            signal=signal,
            snapshot=snapshot,
            spec=spec,
            account_equity=pnl.equity,
            open_positions=open_positions,
            news=news,
            pnl=pnl,
            last_trade_time_utc=last_trade_time,
            now_utc=now_utc,
        )
        self.storage.update_agent_status(
            "execution_risk",
            "ACTIVE",
            f"Mengawal {len(open_positions)} posisi aktif & spread guard",
            last_output=f"Approved={risk.approved} | Lot={risk.lot_size} | {risk.reason[:120]}",
        )
        logger.info("[RiskAgent] approved=%s | %s", risk.approved, risk.reason)

        # Master Agent (CEO): final gate merging news, bias, spread, loss streak and analyst confidence
        if risk.approved and signal.action in ("BUY", "SELL"):
            verdict = master.review_entry(
                mode="CONSERVATIVE",
                side=signal.action,
                confidence=signal.confidence,
                h1_bias=signal.h1_bias,
                m5_bias=snapshot.m5.trend_label,
                spread_points=snapshot.spread_points,
                max_spread_points=self.settings.max_spread_points,
                news=news,
                skill_id=inferred_skill,
                setup=signal.setup_name,
            )
            if verdict is not None:
                logger.info("[MasterAgent] %s | %s", verdict.action, verdict.summary)
                if verdict.action == "VETO":
                    risk = risk.model_copy(
                        update={
                            "approved": False,
                            "reason": f"Master Agent VETO: {'; '.join(verdict.reasons[:3])}",
                        }
                    )
                elif verdict.action == "REDUCE":
                    new_lot = apply_lot_multiplier(
                        risk.lot_size, verdict.lot_multiplier, spec.volume_min, spec.volume_step
                    )
                    ratio = (new_lot / risk.lot_size) if risk.lot_size > 0 else 1.0
                    risk = risk.model_copy(
                        update={
                            "lot_size": new_lot,
                            "risk_amount_usd": risk.risk_amount_usd * ratio,
                            "risk_percent": risk.risk_percent * ratio,
                            "reason": f"{risk.reason} | Master Agent REDUCE x{verdict.lot_multiplier}",
                        }
                    )

        execution: Optional[ExecutionResult] = None
        if risk.approved and signal.stop_loss is not None and signal.take_profit is not None:
            execution = self.mt5.send_market_order(
                action=signal.action,
                lot_size=risk.lot_size,
                stop_loss=signal.stop_loss,
                take_profit=signal.take_profit,
                comment=f"AI_{signal.setup_name[:20]}",
            )
            if not execution.executed and not execution.dry_run and execution.comment:
                risk = risk.model_copy(
                    update={"reason": f"{risk.reason} | MT5 Gagal: {execution.comment}"}
                )
            elif execution.executed and execution.ticket:
                risk = risk.model_copy(
                    update={"reason": f"{risk.reason} | Ticket #{execution.ticket} @ {execution.price}"}
                )
                ref_px_open = snapshot.ask if signal.action == "BUY" else snapshot.bid
                self.storage.record_scalp_open(
                    ticket=execution.ticket,
                    zone_id=f"AI_{inferred_skill}_{int(now_utc.timestamp())}",
                    strategy_category=inferred_skill,
                    side=signal.action,
                    volume=risk.lot_size,
                    entry_price=float(execution.price or ref_px_open),
                    initial_sl=float(signal.stop_loss),
                    tp=float(signal.take_profit),
                    opened_at_utc=now_utc.isoformat(),
                )
            logger.info(
                "[Execution] executed=%s | dry_run=%s | %s lot=%.2f @ %s | %s",
                execution.executed,
                execution.dry_run,
                execution.action,
                execution.lot_size,
                execution.price,
                execution.comment,
            )

        if not (signal.reasoning or "").strip():
            signal = signal.model_copy(
                update={
                    "reasoning": (
                        f"Sinyal {signal.action} pada {signal.setup_name or '-'} "
                        f"(H1={signal.h1_bias}, M5={signal.m5_structure})."
                    )
                }
            )

        self.storage.log_cycle(snapshot.symbol, signal, risk, execution)
        return {
            "skipped": False,
            "market": snapshot.model_dump(),
            "news": news.model_dump(),
            "signal": signal.model_dump(),
            "risk": risk.model_dump(),
            "execution": execution.model_dump() if execution else None,
            "pnl": pnl.model_dump(),
        }

    def _check_prefilter(
        self,
        *,
        pnl: PnLSnapshot,
        news: NewsAssessment,
        spread_points: int,
        open_count: int,
        last_trade_time: Optional[datetime],
        now_utc: datetime,
    ) -> Optional[str]:
        if self.storage.is_bot_paused():
            return "Bot sedang di-PAUSE melalui Web Dashboard."
        if pnl.daily_drawdown_pct >= self.settings.max_daily_loss_pct:
            return f"Kill-switch aktif (drawdown {pnl.daily_drawdown_pct:.2f}%)."
        if news.block_new_trades:
            return f"News blackout ({news.risk_level})."
        if not self.risk_agent.is_within_session(
            now_utc, self.settings.session_start_utc, self.settings.session_end_utc
        ):
            return f"Di luar sesi trading ({now_utc.hour:02d}:00 UTC)."
        if spread_points > self.settings.max_spread_points:
            return f"Spread terlalu lebar ({spread_points} pts)."
        if open_count >= self.settings.max_open_positions:
            return f"Maks posisi terbuka tercapai ({open_count})."
        if last_trade_time is not None:
            elapsed = now_utc - last_trade_time
            if elapsed < timedelta(minutes=self.settings.trade_cooldown_minutes):
                return "Cooldown antar-trade masih aktif."
        return None

    def _fetch_mt5_closed_dicts(self, days: int = 30) -> list[dict[str, object]]:
        try:
            self.ensure_mt5_connected()
            closed = self.mt5.get_closed_trades(days=days, magic_only=False, all_symbols=True)
            return [t.model_dump() for t in closed]
        except Exception:
            return []

    def run_meta_brain(self) -> dict[str, object]:
        """Run Meta-Brain Agent to audit recent performance, self-learn lessons, and draft a skill proposal."""
        self._sync_llm_settings()
        try:
            pnl = self.run_pnl_monitor()
        except Exception:
            pnl = self.storage.get_latest_pnl() or PnLSnapshot(
                timestamp_utc=datetime.now(timezone.utc).isoformat(),
                balance=0.0,
                equity=0.0,
                margin_free=0.0,
                floating_pnl=0.0,
                daily_realized_pnl=0.0,
                daily_total_pnl=0.0,
                daily_drawdown_pct=0.0,
                open_positions_count=0,
                total_closed_trades=0,
                win_rate_pct=0.0,
                profit_factor=0.0,
                avg_win_usd=0.0,
                avg_loss_usd=0.0,
            )
        ext = [t.model_dump() for t in pnl.recent_trades] if pnl.recent_trades else self._fetch_mt5_closed_dicts()
        brain = MetaBrainAgent(self.settings, self._get_gemini(), self.storage)
        learn_res = brain.run_self_learning(
            auto_apply=True,
            use_llm=True,
            external_trades=ext or None,
        )
        proposal_id, file_path, proposal = brain.generate_proposal(pnl)
        logger.info(
            "[MetaBrain] Proposal baru dibuat: %s -> %s | Self-learn: %s",
            proposal_id,
            file_path,
            learn_res.get("summary", ""),
        )
        return {
            "proposal_id": proposal_id,
            "file_path": str(file_path),
            "diagnosis": proposal.diagnosis,
            "hypothesis": proposal.hypothesis,
            "expected_impact": proposal.expected_impact,
            "self_learning": learn_res,
        }

    def run_self_learning(self, auto_apply: bool = True) -> dict[str, object]:
        """Run Development Agent autonomous trade audit & skill adaptation."""
        self._sync_llm_settings()
        gemini = None
        if self.settings.gemini_api_key and self.settings.gemini_api_key != "your_gemini_api_key_here":
            try:
                gemini = self._get_gemini()
            except Exception:
                gemini = None
        ext = self._fetch_mt5_closed_dicts()
        brain = MetaBrainAgent(self.settings, gemini, self.storage)
        return brain.run_self_learning(
            auto_apply=auto_apply,
            use_llm=gemini is not None,
            external_trades=ext or None,
        )

    def promote_skill(self, proposal_id: str) -> str:
        """Promote a reviewed skill proposal into the active playbook."""
        brain = MetaBrainAgent(self.settings, self._gemini, self.storage)
        active_path = brain.promote_proposal(proposal_id)
        return str(active_path)
