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
from agents.team_protocol import (
    build_technical_report,
    compute_situational_sl_tp_hold,
    evaluate_skill_board,
    news_to_report,
)
from config import (
    Settings,
    apply_account_profile,
    apply_guardrails_profile,
    apply_llm_profile,
)
from cost_governor import (
    PRIORITY_ROUTINE,
    CostGovernor,
    install_usage_sink,
)
from decision_gatekeeper import (
    GateAction,
    MarketState,
    anti_pucuk_gatekeeper,
    check_anti_stacking_guard,
    gatekeeper_config_from_settings,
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
        install_usage_sink(self.storage)
        self.cost_governor = CostGovernor(self.storage, resolved.account_tz_offset_hours)
        self._last_analyst_ctx_sig: str = ""
        self._last_analyst_llm_at: Optional[datetime] = None
        self._cached_llm_signal: Optional[TradeSignal] = None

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
            self.cost_governor.tz_offset_hours = self.settings.account_tz_offset_hours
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
        prev_news = self.storage.get_latest_news()
        cached_hash = str(self.storage.get_json_state("news_feed_hash") or "")
        allow_llm, gov_note = self.cost_governor.allow("news_research", PRIORITY_ROUTINE)
        gemini_client: Optional[GeminiStructuredClient] = None
        if allow_llm:
            try:
                gemini_client = self._get_gemini()
            except Exception:
                gemini_client = None
        agent = NewsResearchAgent(self.settings, gemini_client)
        assessment = agent.run(
            allow_llm=allow_llm,
            cached_hash=cached_hash,
            previous=prev_news,
        )
        if getattr(agent, "last_feed_hash", ""):
            self.storage.set_json_state("news_feed_hash", agent.last_feed_hash)
        if getattr(agent, "last_high_impact_events", None):
            try:
                self.storage.upsert_news_events(agent.last_high_impact_events)
            except Exception:
                pass
        self.storage.save_news_assessment(assessment)

        flipped = prev_news is not None and (
            prev_news.macro_bias != assessment.macro_bias
            or prev_news.risk_level != assessment.risk_level
            or prev_news.block_new_trades != assessment.block_new_trades
        )
        is_shock = assessment.risk_level in ("HIGH", "BLACKOUT") or assessment.block_new_trades or flipped
        active_mode_now = self.storage.get_trading_mode(self.settings.default_trading_mode)
        master_allows_blk = MasterAgent(self.settings, self.storage, None).allows_news_blackout(active_mode_now)
        news_rep = news_to_report(assessment, allow_blackout=master_allows_blk)
        self.storage.save_agent_report(
            agent_id="news_research",
            kind="ALERT" if is_shock else "REPORT",
            stance=news_rep.stance,
            conviction=news_rep.conviction,
            veto=news_rep.veto,
            headline=news_rep.headline + (f" [{gov_note}]" if not allow_llm else ""),
            payload={**news_rep.evidence, "used_llm": bool(getattr(agent, "last_used_llm", False)), "flipped": flipped},
        )
        if is_shock:
            try:
                self.storage.save_agent_report(
                    agent_id="master_agent",
                    kind="ALERT",
                    stance=news_rep.stance,
                    conviction=news_rep.conviction,
                    veto=bool(assessment.block_new_trades and not master_allows_blk),
                    headline=f"Konfirmasi News -> GM: {assessment.risk_level} ({assessment.macro_bias}) · {assessment.sources_summary[:100]}",
                    payload={"source": "news_research", "risk_level": assessment.risk_level, "macro_bias": assessment.macro_bias, "allow_blackout": master_allows_blk},
                )
            except Exception:
                pass
        self.storage.update_agent_status(
            "news_research",
            "ACTIVE",
            "Memantau rilis berita makro & risiko blackout USD/Gold",
            last_output=f"Risk={assessment.risk_level} | Bias={assessment.macro_bias} | {assessment.sources_summary[:140]}",
        )
        logger.info(
            "[NewsAgent] risk=%s | bias=%s | block=%s | llm=%s | %s",
            assessment.risk_level,
            assessment.macro_bias,
            assessment.block_new_trades,
            getattr(agent, "last_used_llm", False),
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
        policy_mode = (
            self.storage.get_trading_mode(self.settings.default_trading_mode)
            if bypass_prefilter
            else "CONSERVATIVE"
        )
        allow_news_blackout = MasterAgent(self.settings, self.storage, None).allows_news_blackout(policy_mode)

        # Deterministic pre-filter before invoking Gemini Analyst to save latency & API cost
        if not bypass_prefilter:
            prefilter_reason = self._check_prefilter(
                pnl=pnl,
                news=news,
                spread_points=snapshot.spread_points,
                open_count=len(open_positions),
                last_trade_time=last_trade_time,
                now_utc=now_utc,
                allow_news_blackout=allow_news_blackout,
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

        cost_cfg = self.cost_governor.get_settings()
        skill_mgr = SkillManager(self.settings)
        valid_ids = {str(c["id"]) for c in skill_mgr.list_categories()}

        try:
            master_llm = self._get_gemini()
        except Exception:
            master_llm = None
        master = MasterAgent(self.settings, self.storage, master_llm)
        con_prof = master.mode_profile("CONSERVATIVE")
        committee_on = bool(con_prof and con_prof.get("committee_enabled", True))

        # 0-token Skill Board scan before deciding whether Analyst LLM needs to spend tokens
        rates_by_tf = {}
        if hasattr(self.mt5, "get_rates"):
            try:
                rates_by_tf = {
                    "H1": self.mt5.get_rates("H1", bars=120),
                    "M5": self.mt5.get_rates("M5", bars=120),
                    "M1": self.mt5.get_rates("M1", bars=120),
                }
                try:
                    rates_by_tf["H4"] = self.mt5.get_rates("H4", bars=160)
                    rates_by_tf["M15"] = self.mt5.get_rates("M15", bars=120)
                except Exception:
                    pass
            except Exception:
                rates_by_tf = {}
        skill_board = evaluate_skill_board(
            self.settings,
            snapshot,
            rates_by_tf=rates_by_tf or None,
            trading_mode="CONSERVATIVE",
            used_zone_ids=self.storage.get_used_poi_ids(),
        )
        m5_ts = snapshot.m5.recent_candles[-1].get("time") if snapshot.m5.recent_candles else ""
        ctx_sig = (
            f"{m5_ts}|{snapshot.h1.trend_label}|{snapshot.m5.trend_label}|"
            f"{skill_board.get('dominant_side')}|{skill_board.get('triggers_count')}|{news.timestamp_utc}"
        )
        min_llm_interval = timedelta(seconds=int(cost_cfg.get("analyst_min_interval_seconds", 300)))
        interval_ok = (
            self._last_analyst_llm_at is None
            or (now_utc - self._last_analyst_llm_at) >= min_llm_interval
        )
        has_trigger = bool(skill_board.get("triggers_count", 0) > 0)
        require_trigger = bool(cost_cfg.get("analyst_require_trigger", True))
        context_changed = ctx_sig != self._last_analyst_ctx_sig

        # Skip pure idle waiting cycles (no trigger, no news change, no open positions, not bypassed) to save API cost
        if (
            not bypass_prefilter
            and require_trigger
            and not has_trigger
            and not context_changed
            and len(open_positions) == 0
            and not interval_ok
        ):
            logger.info("[CostGovernor] Konteks M5/News sama & belum ada trigger skill — skip LLM.")
            return {
                "skipped": True,
                "reason": "Pasar sama & belum ada trigger skill baru (hemat token AI).",
                "market": snapshot.model_dump(),
                "news": news.model_dump(),
                "pnl": pnl.model_dump(),
            }

        allow_ta_llm, ta_gov_note = self.cost_governor.allow("technical_analyst", PRIORITY_ROUTINE)
        should_call_ta_llm = (
            bypass_prefilter
            or (
                allow_ta_llm
                and (has_trigger or (context_changed and interval_ok) or (len(open_positions) > 0 and interval_ok))
            )
        )
        llm_signal: Optional[TradeSignal] = None
        if should_call_ta_llm:
            self.storage.update_agent_status(
                "technical_analyst",
                "WORKING",
                f"Menganalisis {snapshot.symbol} top-down (H4/H1/M15/M5/M1) dengan skill aktif...",
            )
            analyst = MarketAnalystAgent(self.settings, self._get_gemini())
            llm_signal = analyst.run(snapshot, news, open_positions)
            self._last_analyst_ctx_sig = ctx_sig
            self._last_analyst_llm_at = now_utc
            self._cached_llm_signal = llm_signal
        elif not context_changed and self._cached_llm_signal is not None:
            llm_signal = self._cached_llm_signal
        else:
            self._last_analyst_ctx_sig = ctx_sig
            logger.info("[AnalystAgent] Mode deterministik (%s).", ta_gov_note if not allow_ta_llm else "tanpa trigger LLM")

        if committee_on:
            tech_report, signal = build_technical_report(
                self.settings,
                snapshot,
                skill_board,
                llm_signal=llm_signal,
                exec_prof=master.execution_profile("CONSERVATIVE"),
            )
            inferred_skill = (
                tech_report.skill_id
                if tech_report.skill_id in valid_ids
                else _infer_category_from_comment(
                    f"AI_{signal.setup_name}",
                    valid_ids,
                    default_id="smc",
                )
            )
        else:
            assert llm_signal is not None
            signal = llm_signal
            inferred_skill = _infer_category_from_comment(
                f"AI_{signal.setup_name}",
                valid_ids,
                default_id=(
                    "strict_execution_rules"
                    if any(c.get("id") == "strict_execution_rules" and c.get("enabled") for c in skill_mgr.list_categories())
                    else "smc"
                ),
            )
            tech_report = None  # type: ignore[assignment]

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

        situational_profile: Optional[dict[str, object]] = None
        if committee_on:
            risk_report, risk = self.risk_agent.assess_proposal(
                signal=signal,
                snapshot=snapshot,
                spec=spec,
                account_equity=pnl.equity,
                open_positions=open_positions,
                news=news,
                pnl=pnl,
                last_trade_time_utc=last_trade_time,
                now_utc=now_utc,
                allow_news_blackout=allow_news_blackout,
            )
            news_report = news_to_report(news, allow_blackout=allow_news_blackout)
            if tech_report is not None and signal.stop_loss is not None and signal.take_profit is not None:
                ref_px_rr = snapshot.ask if signal.action == "BUY" else snapshot.bid
                sl_d = abs(ref_px_rr - float(signal.stop_loss))
                tp_d = abs(float(signal.take_profit) - ref_px_rr)
                if sl_d > 0:
                    tech_report = tech_report.model_copy(
                        update={
                            "proposed_sl": signal.stop_loss,
                            "proposed_tp": signal.take_profit,
                            "rr_ratio": round(tp_d / sl_d, 2),
                        }
                    )

            gm_dec = master.convene_meeting(
                mode="CONSERVATIVE",
                side=signal.action if signal.action in ("BUY", "SELL") else None,
                tech_report=tech_report,
                news_report=news_report,
                risk_report=risk_report,
                skill_board=skill_board,
                cost_governor=self.cost_governor,
                skill_id=inferred_skill,
                account_is_real=not self.settings.demo_only,
                dry_run=self.settings.dry_run,
            )
            logger.info("[MasterGM] %s | %s", gm_dec.action, gm_dec.summary)

            if gm_dec.action == "WAIT":
                risk = risk.model_copy(update={"approved": False, "reason": gm_dec.summary})
            elif gm_dec.action == "PENDING_CONFIRM" and signal.action in ("BUY", "SELL"):
                self.storage.set_json_state(
                    "pending_gm_order",
                    {
                        "meeting_id": gm_dec.meeting_id,
                        "action": signal.action,
                        "lot_size": risk.lot_size,
                        "stop_loss": signal.stop_loss,
                        "take_profit": signal.take_profit,
                        "setup_name": signal.setup_name,
                        "skill_id": inferred_skill,
                        "summary": gm_dec.summary,
                        "created_at_utc": now_utc.isoformat(),
                    },
                )
                risk = risk.model_copy(update={"approved": False, "reason": gm_dec.summary})
            elif gm_dec.action in ("EXECUTE", "REDUCE") and risk.approved and signal.action in ("BUY", "SELL"):
                if gm_dec.action == "REDUCE":
                    new_lot = apply_lot_multiplier(
                        risk.lot_size, gm_dec.lot_multiplier, spec.volume_min, spec.volume_step
                    )
                    ratio = (new_lot / risk.lot_size) if risk.lot_size > 0 else 1.0
                    risk = risk.model_copy(
                        update={
                            "lot_size": new_lot,
                            "risk_amount_usd": round(risk.risk_amount_usd * ratio, 2),
                            "risk_percent": round(risk.risk_percent * ratio, 2),
                            "reason": f"{risk.reason} | GM REDUCE x{gm_dec.lot_multiplier}",
                        }
                    )
                else:
                    risk = risk.model_copy(update={"reason": f"{risk.reason} | {gm_dec.summary[:120]}"})

                # Stage 4: Situational SL / TP / Hold calculation
                if signal.stop_loss is not None and signal.take_profit is not None:
                    ref_px_sit = snapshot.ask if signal.action == "BUY" else snapshot.bid
                    sit = compute_situational_sl_tp_hold(
                        side=signal.action,
                        entry_px=ref_px_sit,
                        base_sl=float(signal.stop_loss),
                        base_tp=float(signal.take_profit),
                        point=spec.point,
                        digits=spec.digits,
                        settings=self.settings,
                        exec_prof=exec_prof,
                        snapshot=snapshot,
                        news=news,
                        net_score=gm_dec.score,
                        threshold=gm_dec.threshold,
                    )
                    signal = signal.model_copy(
                        update={"stop_loss": sit["sl"], "take_profit": sit["tp"]}
                    )
                    situational_profile = sit
        else:
            risk = self.risk_agent.evaluate(
                signal=signal,
                snapshot=snapshot,
                spec=spec,
                account_equity=pnl.equity,
                open_positions=open_positions,
                news=news,
                pnl=pnl,
                last_trade_time_utc=last_trade_time,
                now_utc=now_utc,
                allow_news_blackout=allow_news_blackout,
            )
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

        # Final Anti-Pucuk & Global Anti-Stacking Decision Gatekeeper before OrderSend
        if risk.approved and signal.action in ("BUY", "SELL") and self.settings.gatekeeper_enabled:
            gk_cfg = gatekeeper_config_from_settings(self.settings)
            ref_gk_px = snapshot.ask if signal.action == "BUY" else snapshot.bid
            atr_m5_val = float(snapshot.m5.atr_14 or 0.0)
            stack_ok, stack_msg = check_anti_stacking_guard(
                side=signal.action,
                ref_price=ref_gk_px,
                open_positions=open_positions,
                atr_m5=atr_m5_val,
                point=spec.point,
                now_utc=now_utc,
                cfg=gk_cfg,
                last_open_time=last_trade_time,
            )
            if not stack_ok:
                risk = risk.model_copy(update={"approved": False, "reason": f"Decision Gatekeeper: {stack_msg}"})
            else:
                ema21_ref = float(snapshot.m5.ema_slow or snapshot.m1.ema_slow or ref_gk_px)
                atr_ref = float(atr_m5_val if atr_m5_val > 0 else (snapshot.m1.atr_14 or 1.0))
                last_body_m5 = abs(float(snapshot.m5.last_close) - float(snapshot.m5.last_open))
                h1_tr = str(snapshot.h1.trend_label).upper()
                m5_tr = str(snapshot.m5.trend_label).upper()
                is_trending = h1_tr in ("BULLISH", "BEARISH") and m5_tr in (h1_tr, "NEUTRAL")
                sw_hi = float(snapshot.h1.swing_high or (ref_gk_px + 3.0 * atr_ref))
                sw_lo = float(snapshot.h1.swing_low or (ref_gk_px - 3.0 * atr_ref))
                gk_state = MarketState(
                    direction=signal.action,
                    price=ref_gk_px,
                    ema21=ema21_ref,
                    atr14=atr_ref,
                    last_candle_body=last_body_m5,
                    swing_high_htf=max(sw_hi, sw_lo + 0.01),
                    swing_low_htf=min(sw_lo, sw_hi - 0.01),
                    dist_to_opposing_poi=999.0,
                    htf_regime="TRENDING" if is_trending else "RANGING",
                    sweep_confirmed=True if is_trending else bool(skill_board.get("triggers_count", 0) > 0),
                    retrace_zone_price=round(ema21_ref, spec.digits),
                    skill_score=max(float(signal.confidence), gk_cfg.min_confluence_score),
                    atr14_m5=atr_ref,
                )
                g_act, g_msg, _ = anti_pucuk_gatekeeper(gk_state, gk_cfg)
                if g_act != GateAction.MARKET_EXEC:
                    logger.info("[Gatekeeper:CONSERVATIVE] Tahan order %s | %s", signal.action, g_msg)
                    risk = risk.model_copy(update={"approved": False, "reason": f"Decision Gatekeeper: {g_msg}"})

        self.storage.update_agent_status(
            "execution_risk",
            "ACTIVE",
            f"Mengawal {len(open_positions)} posisi aktif & spread guard",
            last_output=f"Approved={risk.approved} | Lot={risk.lot_size} | {risk.reason[:120]}",
        )
        logger.info("[RiskAgent] approved=%s | %s", risk.approved, risk.reason)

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
                if situational_profile is not None:
                    profiles = self.storage.get_json_state("scalp_situational_profiles") or {}
                    profiles[str(execution.ticket)] = situational_profile
                    if len(profiles) > 100:
                        for old_k in list(profiles.keys())[:-100]:
                            profiles.pop(old_k, None)
                    self.storage.set_json_state("scalp_situational_profiles", profiles)
                self.storage.save_agent_report(
                    agent_id="execution_risk",
                    kind="EXECUTION",
                    stance=signal.action,
                    conviction=signal.confidence,
                    headline=f"ORDER #{execution.ticket} {signal.action} {risk.lot_size} lot @ {execution.price} | Hold max {int((situational_profile or {}).get('time_stop_total_seconds', exec_prof['time_stop_total_seconds']))}s",
                    payload={"ticket": execution.ticket, "sl": signal.stop_loss, "tp": signal.take_profit, "situational": situational_profile or {}},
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
        if execution and execution.executed and execution.ticket:
            try:
                news_lbl = (
                    f"{news.risk_level} · {news.macro_bias}"
                    + (" (Blackout)" if news.block_new_trades else "")
                )
                self.storage.upsert_auto_journal_entry(
                    {
                        "ticket": execution.ticket,
                        "symbol": snapshot.symbol,
                        "side": signal.action,
                        "source": "AGENT",
                        "status": "OPEN",
                        "volume": risk.lot_size,
                        "entry_price": float(execution.price or signal.entry_price or snapshot.bid),
                        "sl_price": signal.stop_loss,
                        "tp_price": signal.take_profit,
                        "opened_at_utc": datetime.now(timezone.utc).isoformat(),
                        "market_bias": f"H1 {signal.h1_bias} / {signal.m5_structure}",
                        "news_condition": news_lbl,
                        "setup_name": signal.setup_name,
                        "entry_reason": signal.reasoning,
                        "comment": f"AI_{signal.setup_name[:20]}",
                    }
                )
            except Exception:
                pass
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
        allow_news_blackout: bool = False,
    ) -> Optional[str]:
        if self.storage.is_bot_paused():
            return "Bot sedang di-PAUSE melalui Web Dashboard."
        if pnl.daily_drawdown_pct >= self.settings.max_daily_loss_pct:
            return f"Kill-switch aktif (drawdown {pnl.daily_drawdown_pct:.2f}%)."
        if news.block_new_trades and not allow_news_blackout:
            return f"News blackout ({news.risk_level})."
        if not self.risk_agent.is_within_session(
            now_utc, self.settings.session_start_utc, self.settings.session_end_utc
        ):
            return f"Di luar sesi trading ({now_utc.hour:02d}:00 UTC)."
        if spread_points > int(self.settings.max_spread_points * 1.5):
            return f"Spread ekstrem ({spread_points} pts > 1.5x batas {self.settings.max_spread_points})."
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
        allow_llm, _ = self.cost_governor.allow("development", PRIORITY_ROUTINE)
        gemini = None
        if allow_llm and self.settings.gemini_api_key and self.settings.gemini_api_key != "your_gemini_api_key_here":
            try:
                gemini = self._get_gemini()
            except Exception:
                gemini = None
        ext = self._fetch_mt5_closed_dicts()
        brain = MetaBrainAgent(self.settings, gemini, self.storage)
        res = brain.run_self_learning(
            auto_apply=auto_apply,
            use_llm=gemini is not None,
            external_trades=ext or None,
        )
        try:
            self.storage.save_agent_report(
                agent_id="development",
                kind="LEARNING",
                stance="NEUTRAL",
                conviction=1.0,
                headline=str(res.get("summary") or "Audit mandiri selesai")[:240],
                payload={"lessons_count": len(res.get("lessons") or []), "used_llm": bool(res.get("used_llm"))},
            )
        except Exception:
            pass
        return res

    def promote_skill(self, proposal_id: str) -> str:
        """Promote a reviewed skill proposal into the active playbook."""
        brain = MetaBrainAgent(self.settings, self._gemini, self.storage)
        active_path = brain.promote_proposal(proposal_id)
        return str(active_path)
