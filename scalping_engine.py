"""Sub-second Multi-Category Scalping Engine (SMC, SNR, Price Action, Momentum EMA)."""

from __future__ import annotations

import logging
import threading
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Optional, Sequence

from agents.master_agent import (
    MasterAgent,
    apply_lot_multiplier,
    clear_stale_news_blackout_wait,
)
from agents.risk_agent import MoneyManagementAgent
from config import Settings
from decision_gatekeeper import (
    DecisionGatekeeper,
    GateAction,
    GatekeeperDecision,
    SKILL_CLUSTER_MAP,
    _compute_tf_atr_ema21,
    check_anti_stacking_guard,
    gatekeeper_config_from_settings,
)
from models import ExecutionResult, RiskDecision, TradeSignal
from mt5_bridge import MT5Bridge, SymbolSpec
from skill_manager import MANAGEMENT_CATEGORY_IDS, SkillManager
from smc import POIZone, StructureResult, detect_structure_bias, find_active_poi_zones
from storage import BotStorage
from strategies import (
    StrategyTrigger,
    evaluate_candlestick_patterns_category,
    evaluate_chart_patterns_category,
    evaluate_momentum_ema_category,
    evaluate_price_action_category,
    evaluate_rbr_dbd_category,
    evaluate_smc_category,
    evaluate_snr_category,
    evaluate_strict_execution_rules,
)
from trade_management import (
    LAYERING_ID,
    TP_TRAILING_ID,
    compute_tp_trail,
    evaluate_layering_opportunity,
    resolve_layering_params,
    resolve_tp_trailing_params,
)

logger = logging.getLogger("xauusd_bot.scalper")


class SMCScalpingEngine:
    """Executes sub-second entries across enabled theory categories and protects open trades."""

    def __init__(
        self,
        settings: Settings,
        mt5_bridge: MT5Bridge,
        storage: BotStorage,
        risk_agent: MoneyManagementAgent,
        mt5_lock: Optional[threading.RLock] = None,
        on_account_sync: Optional[Callable[[], Optional[Settings]]] = None,
    ) -> None:
        self.settings = settings
        self.mt5 = mt5_bridge
        self.storage = storage
        self.risk_agent = risk_agent
        self.skill_manager = SkillManager(settings)
        self.lock = mt5_lock or threading.RLock()
        self._on_account_sync = on_account_sync

        self._spec: Optional[SymbolSpec] = None
        self._last_smc_refresh: Optional[datetime] = None
        self._last_heartbeat: Optional[datetime] = None
        self._last_account_sync: Optional[datetime] = None
        self._last_rate_warn: Optional[datetime] = None

        self._h1_struct = StructureResult("NEUTRAL", "NONE", None, None)
        self._m5_struct = StructureResult("NEUTRAL", "NONE", None, None)
        self._h4_rates: list[dict[str, Any]] = []
        self._h1_rates: list[dict[str, Any]] = []
        self._m15_rates: list[dict[str, Any]] = []
        self._m5_rates: list[dict[str, Any]] = []
        self._m1_rates: list[dict[str, Any]] = []
        self._active_pois: list[POIZone] = []
        self._prev_bid: Optional[float] = None
        self._prev_ask: Optional[float] = None
        self._master = MasterAgent(settings, storage, gemini=None)
        self._master_veto_until: dict[str, datetime] = {}
        self._last_layer_time: Optional[datetime] = None
        self._last_wait_key: Optional[str] = None
        self._last_wait_reason: str = ""
        self._last_wait_logged_at: Optional[datetime] = None
        self._last_diag_saved_at: Optional[datetime] = None
        self._logged_zone_rejects: dict[str, datetime] = {}
        self._wait_log_interval_seconds: int = 300
        self._gatekeeper = DecisionGatekeeper(gatekeeper_config_from_settings(settings))
        self._last_gate_decision: Optional[GatekeeperDecision] = None
    def refresh_smc_context(self, now_utc: datetime, force: bool = False) -> None:
        """Refresh H1/M5/M1 bars, SMC structure, and category readiness safely."""
        if (
            not force
            and self._last_smc_refresh is not None
            and (now_utc - self._last_smc_refresh).total_seconds()
            < self.settings.smc_refresh_seconds
        ):
            return

        try:
            with self.lock:
                h1_rates = self.mt5.get_rates("H1", bars=160)
                m5_rates = self.mt5.get_rates("M5", bars=160)
                m1_rates = self.mt5.get_rates("M1", bars=160)
                try:
                    h4_rates = self.mt5.get_rates("H4", bars=240)
                    m15_rates = self.mt5.get_rates("M15", bars=120)
                except Exception:
                    h4_rates = self._h4_rates
                    m15_rates = self._m15_rates
        except Exception as exc:
            # Keep previous valid rates during transient MT5 candle rollover
            if self._last_rate_warn is None or (now_utc - self._last_rate_warn).total_seconds() >= 30:
                logger.warning("[Scalper] Gagal refresh candle MT5 (%s), memakai cache terakhir.", exc)
                self._last_rate_warn = now_utc
            self._last_smc_refresh = now_utc
            return

        h1_struct = detect_structure_bias(h1_rates, left=2, right=2)
        m5_struct = detect_structure_bias(m5_rates, left=2, right=2)
        used_ids = self.storage.get_used_poi_ids()

        pois: list[POIZone] = []
        poi_bias = m5_struct.bias if m5_struct.bias in ("BULLISH", "BEARISH") else h1_struct.bias
        if poi_bias in ("BULLISH", "BEARISH"):
            pois = find_active_poi_zones(m1_rates, poi_bias, used_ids, lookback=80)

        self._h4_rates = h4_rates
        self._h1_rates = h1_rates
        self._m15_rates = m15_rates
        self._m5_rates = m5_rates
        self._m1_rates = m1_rates
        self._h1_struct = h1_struct
        self._m5_struct = m5_struct
        self._active_pois = pois
        self._last_smc_refresh = now_utc

        aligned = h1_struct.bias in ("BULLISH", "BEARISH") and m5_struct.bias == h1_struct.bias
        active_cats = [
            c["id"]
            for c in self.skill_manager.list_categories()
            if c.get("enabled")
            and c.get("use_in_aggressive")
            and c.get("id") not in MANAGEMENT_CATEGORY_IDS
        ]
        prev_smc = self.storage.get_smc_state() or {}
        smc_payload: dict[str, Any] = {
            "h1_bias": h1_struct.bias,
            "h1_event": h1_struct.last_event,
            "m5_bias": m5_struct.bias,
            "m5_event": m5_struct.last_event,
            "htf_aligned": aligned,
            "aggressive_categories": active_cats,
            "active_pois_count": len(pois),
            "active_pois": [
                {
                    "zone_id": p.zone_id,
                    "bias": p.bias,
                    "low": round(p.low, 2),
                    "high": round(p.high, 2),
                    "ob_low": round(p.ob_low, 2),
                    "ob_high": round(p.ob_high, 2),
                }
                for p in pois[:6]
            ],
        }
        for k in (
            "aggressive_wait_category",
            "aggressive_wait_reason",
            "aggressive_wait_updated_at_utc",
            "gatekeeper",
        ):
            if k in prev_smc:
                smc_payload[k] = prev_smc[k]
        smc_payload["gatekeeper"] = self._gatekeeper.status_snapshot(now_utc)
        self.storage.save_smc_state(smc_payload)

    def _sync_closed_positions(self, open_tickets: set[int], now_utc: datetime) -> None:
        open_meta = self.storage.get_open_scalp_trades()
        if not open_meta:
            return
        missing = [row for row in open_meta if int(row["ticket"]) not in open_tickets]
        if not missing:
            return

        with self.lock:
            closed_deals = self.mt5.get_closed_trades(days=1, magic_only=True)

        for row in missing:
            ticket = int(row["ticket"])
            opened_dt = datetime.fromisoformat(str(row["opened_at_utc"]).replace("Z", "+00:00"))
            hold_secs = max(0.0, (now_utc - opened_dt).total_seconds())

            matched = next(
                (
                    d
                    for d in closed_deals
                    if abs(d.volume - float(row["volume"])) < 1e-6
                    and datetime.fromisoformat(d.time_utc.replace("Z", "+00:00"))
                    >= opened_dt - timedelta(seconds=5)
                ),
                None,
            )
            net_pnl = matched.net_pnl if matched else None
            close_price = matched.price if matched else None
            if net_pnl is not None:
                if int(row.get("be_locked") or 0) == 1 and net_pnl >= 0:
                    reason = "BE+_TRAIL"
                elif net_pnl > 0:
                    reason = "TP_HIT"
                else:
                    reason = "SL_HIT"
            else:
                reason = "CLOSED_OTHER"

            self.storage.record_scalp_close(
                ticket=ticket,
                close_price=close_price,
                net_pnl=net_pnl,
                hold_seconds=hold_secs,
                exit_reason=reason,
            )
            try:
                self.storage.upsert_auto_journal_entry(
                    {
                        "ticket": ticket,
                        "symbol": self.settings.symbol,
                        "side": str(row.get("side") or "BUY"),
                        "source": "AGENT",
                        "status": "CLOSED",
                        "volume": float(row.get("volume") or 0.0),
                        "entry_price": float(row.get("entry_price") or 0.0),
                        "close_price": close_price,
                        "sl_price": float(row.get("initial_sl") or 0.0),
                        "tp_price": float(row.get("tp") or 0.0),
                        "net_pnl": net_pnl,
                        "opened_at_utc": str(row.get("opened_at_utc") or ""),
                        "closed_at_utc": now_utc.isoformat(),
                        "duration_seconds": round(hold_secs, 1),
                        "exit_reason": reason,
                        "be_locked": bool(int(row.get("be_locked") or 0) == 1),
                        "setup_name": str(row.get("strategy_category") or "smc").upper(),
                    }
                )
            except Exception:
                pass
            if reason == "SL_HIT":
                try:
                    from agents.meta_brain_agent import MetaBrainAgent

                    MetaBrainAgent(self.settings, None, self.storage).run_self_learning(
                        auto_apply=True, use_llm=False
                    )
                except Exception:
                    pass

    def _save_ticket_profile(self, ticket: int, profile: dict[str, Any]) -> None:
        try:
            profiles = self.storage.get_json_state("scalp_situational_profiles") or {}
            profiles[str(ticket)] = profile
            if len(profiles) > 100:
                for old_k in list(profiles.keys())[:-100]:
                    profiles.pop(old_k, None)
            self.storage.set_json_state("scalp_situational_profiles", profiles)
        except Exception:
            pass

    @staticmethod
    def _build_runner_ticket_profile(r_prof: dict[str, Any]) -> dict[str, Any]:
        return {
            "horizon": "RUNNER",
            "be_trigger_points": int(r_prof["be_trigger_points"]),
            "be_lock_points": int(r_prof["be_lock_points"]),
            "trailing_distance_points": int(r_prof["trailing_distance_points"]),
            "trailing_step_points": int(r_prof["trailing_step_points"]),
            "time_stop_no_progress_seconds": int(r_prof["time_stop_no_progress_seconds"]),
            "time_stop_total_seconds": int(r_prof["time_stop_total_seconds"]),
            "tp_follow_ratio": float(r_prof["tp_follow_ratio"]),
            "tp_lead_points": float(r_prof["tp_lead_points"]),
            "tp_extend_step_points": float(r_prof["tp_extend_step_points"]),
            "tp_max_distance_points": float(r_prof["tp_max_distance_points"]),
        }

    def _has_open_runner(self, open_positions: list[dict[str, Any]]) -> bool:
        if not open_positions:
            return False
        profiles = self.storage.get_json_state("scalp_situational_profiles") or {}
        for p in open_positions:
            tp = profiles.get(str(p.get("ticket")))
            if isinstance(tp, dict) and tp.get("horizon") == "RUNNER":
                return True
            if str(p.get("comment") or "").upper().startswith("RUNNER_"):
                return True
        return False

    def _htf_allows_runner(self, side: str, require_htf: bool) -> bool:
        if not require_htf:
            return True
        needed = "BULLISH" if side == "BUY" else "BEARISH"
        opposing = "BEARISH" if side == "BUY" else "BULLISH"
        h1 = self._h1_struct.bias
        m5 = self._m5_struct.bias
        if h1 == needed:
            return m5 != opposing
        return m5 == needed and h1 != opposing

    def _runner_sl_tp(
        self,
        *,
        side: str,
        ref_price: float,
        base_sl_dist: float,
        base_tp_dist: float,
        point: float,
        digits: int,
        r_prof: dict[str, Any],
    ) -> tuple[float, float, float, float]:
        min_sl_px = self.settings.min_sl_points * point
        max_sl_px = float(self.settings.max_sl_price_distance)
        sl_dist = min(max_sl_px, max(base_sl_dist * float(r_prof["sl_multiplier"]), min_sl_px))
        tp_dist = max(
            base_tp_dist,
            sl_dist * float(r_prof["min_rr"]),
            int(r_prof["min_tp_points"]) * point,
        )
        if side == "BUY":
            return sl_dist, tp_dist, round(ref_price - sl_dist, digits), round(ref_price + tp_dist, digits)
        return sl_dist, tp_dist, round(ref_price + sl_dist, digits), round(ref_price - tp_dist, digits)

    def _manage_open_positions(
        self,
        *,
        open_positions: list[dict[str, Any]],
        tick: dict[str, Any],
        spec: SymbolSpec,
        now_utc: datetime,
    ) -> None:
        bid = float(tick["bid"])
        ask = float(tick["ask"])
        spread_pts = int(tick["spread_points"])
        point = spec.point
        min_stop_dist = max(spec.trade_stops_level, 5) * point

        mode = self.storage.get_trading_mode(self.settings.default_trading_mode)
        master_active = self._master.is_active(mode)
        master_news = self.storage.get_latest_news() if master_active else None
        tp_params = resolve_tp_trailing_params(
            self.skill_manager.get_registry_entry(TP_TRAILING_ID), mode
        )
        try:
            cat_by_ticket = {
                int(r["ticket"]): str(r.get("strategy_category") or "")
                for r in self.storage.get_open_scalp_trades()
            }
        except Exception:
            cat_by_ticket = {}
        try:
            sit_profiles = self.storage.get_json_state("scalp_situational_profiles") or {}
        except Exception:
            sit_profiles = {}

        for pos in open_positions:
            ticket = int(pos["ticket"])
            pos_cat = cat_by_ticket.get(ticket) or None
            exec_prof = self._master.execution_profile(mode, pos_cat)
            t_sit = sit_profiles.get(str(ticket))
            ticket_tp_params = tp_params
            if isinstance(t_sit, dict):
                exec_prof = {
                    **exec_prof,
                    **{
                        k: int(t_sit[k])
                        for k in (
                            "be_trigger_points",
                            "be_lock_points",
                            "trailing_distance_points",
                            "trailing_step_points",
                            "time_stop_no_progress_seconds",
                            "time_stop_total_seconds",
                        )
                        if k in t_sit and isinstance(t_sit[k], (int, float))
                    },
                }
                if tp_params is not None and any(
                    k in t_sit for k in ("tp_follow_ratio", "tp_lead_points", "tp_max_distance_points")
                ):
                    ticket_tp_params = {
                        **tp_params,
                        "follow_ratio": float(t_sit.get("tp_follow_ratio", tp_params["follow_ratio"])),
                        "lead_points": float(t_sit.get("tp_lead_points", tp_params["lead_points"])),
                        "extend_step_points": float(t_sit.get("tp_extend_step_points", tp_params["extend_step_points"])),
                        "max_distance_points": float(t_sit.get("tp_max_distance_points", tp_params["max_distance_points"])),
                    }
            side = str(pos["type"]).upper()
            entry = float(pos["price_open"])
            cur_sl = float(pos["sl"] or 0.0)
            cur_tp = float(pos["tp"] or 0.0)

            opened_dt = datetime.fromisoformat(str(pos["time_utc"]).replace("Z", "+00:00"))
            hold_secs = max(0.0, (now_utc - opened_dt).total_seconds())
            profit_pts = ((bid - entry) if side == "BUY" else (entry - ask)) / point
            self.storage.update_scalp_max_profit_points(ticket, profit_pts)
            be_locked = self.risk_agent.is_position_at_breakeven(pos)

            # 0. Master Agent (CEO) supervision: may overrule the original trade decision
            if master_active:
                try:
                    verdict = self._master.review_position(
                        mode=mode,
                        pos=pos,
                        profit_pts=profit_pts,
                        hold_seconds=hold_secs,
                        be_locked=be_locked,
                        h1_bias=self._h1_struct.bias,
                        m5_bias=self._m5_struct.bias,
                        news=master_news,
                        now=now_utc,
                    )
                    if verdict.action != "HOLD":
                        closed, new_sl = self._apply_master_position_verdict(
                            mode=mode,
                            pos=pos,
                            verdict=verdict,
                            spec=spec,
                            bid=bid,
                            ask=ask,
                            hold_secs=hold_secs,
                            min_stop_dist=min_stop_dist,
                        )
                        if closed:
                            continue
                        if new_sl is not None:
                            cur_sl = new_sl
                            pos = {**pos, "sl": new_sl}
                            be_locked = self.risk_agent.is_position_at_breakeven(pos)
                except Exception:
                    logger.exception("[Scalper] Master Agent review gagal untuk #%s", ticket)

            # 1. Time-Stop Stagnan (adjusted per mode & skill via Master Agent)
            no_prog_limit = int(exec_prof["time_stop_no_progress_seconds"])
            if not be_locked and hold_secs >= no_prog_limit:
                with self.lock:
                    res = self.mt5.close_position(ticket)
                if res.executed:
                    net_est = float(pos.get("profit", 0.0)) + float(pos.get("swap", 0.0))
                    self.storage.record_scalp_close(
                        ticket=ticket,
                        close_price=res.price,
                        net_pnl=round(net_est, 2),
                        hold_seconds=hold_secs,
                        exit_reason="TIME_STOP_STAGNANT",
                    )
                    logger.info("[Scalper] Time-Stop Stagnan #%s (%.1fs >= %ds)", ticket, hold_secs, no_prog_limit)
                continue

            # 2. Time-Stop Total (only if not profit-locked)
            total_hold_limit = int(exec_prof["time_stop_total_seconds"])
            if not be_locked and hold_secs >= total_hold_limit:
                with self.lock:
                    res = self.mt5.close_position(ticket)
                if res.executed:
                    net_est = float(pos.get("profit", 0.0)) + float(pos.get("swap", 0.0))
                    self.storage.record_scalp_close(
                        ticket=ticket,
                        close_price=res.price,
                        net_pnl=round(net_est, 2),
                        hold_seconds=hold_secs,
                        exit_reason="TIME_STOP_MAX",
                    )
                    logger.info("[Scalper] Time-Stop Total #%s (%.1fs >= %ds)", ticket, hold_secs, total_hold_limit)
                continue

            # 3. Auto Break-Even (BE+)
            be_trigger = max(int(exec_prof["be_trigger_points"]), spread_pts + 20)
            be_lock_pts = int(exec_prof["be_lock_points"])
            if not be_locked and profit_pts >= be_trigger:
                be_sl = (
                    entry + be_lock_pts * point
                    if side == "BUY"
                    else entry - be_lock_pts * point
                )
                be_sl = round(be_sl, spec.digits)
                valid_dist = (
                    (bid - be_sl >= min_stop_dist)
                    if side == "BUY"
                    else (be_sl - ask >= min_stop_dist)
                )
                if valid_dist:
                    with self.lock:
                        mod = self.mt5.modify_position_sl_tp(ticket, be_sl, cur_tp)
                    if mod.executed:
                        self.storage.mark_scalp_be_locked(ticket)
                        logger.info("[Scalper] Auto-BE+ aktif #%s -> SL=%s", ticket, be_sl)
                continue

            # 4. Stepped Tick Trailing (SL) + TP Trailing skill (TP follows SL / keeps a lead ahead of price)
            if be_locked:
                trail_dist = int(exec_prof["trailing_distance_points"]) * point
                step_dist = int(exec_prof["trailing_step_points"]) * point
                if side == "BUY":
                    candidate_sl = round(bid - trail_dist, spec.digits)
                    improved = cur_sl == 0.0 or (candidate_sl - cur_sl) >= step_dist
                    valid_dist = (bid - candidate_sl) >= min_stop_dist
                else:
                    candidate_sl = round(ask + trail_dist, spec.digits)
                    improved = cur_sl == 0.0 or (cur_sl - candidate_sl) >= step_dist
                    valid_dist = (candidate_sl - ask) >= min_stop_dist

                sl_move = improved and valid_dist
                sl_gain = 0.0
                if sl_move and cur_sl != 0.0:
                    sl_gain = (candidate_sl - cur_sl) if side == "BUY" else (cur_sl - candidate_sl)

                new_tp: Optional[float] = None
                if ticket_tp_params is not None:
                    new_tp = compute_tp_trail(
                        side=side,
                        bid=bid,
                        ask=ask,
                        cur_tp=cur_tp,
                        sl_gain_price=sl_gain,
                        point=point,
                        digits=spec.digits,
                        min_stop_dist=min_stop_dist,
                        params=ticket_tp_params,
                    )

                if sl_move or new_tp is not None:
                    send_sl = candidate_sl if sl_move else cur_sl
                    send_tp = new_tp if new_tp is not None else cur_tp
                    with self.lock:
                        mod = self.mt5.modify_position_sl_tp(ticket, send_sl, send_tp)
                    if mod.executed:
                        if sl_move:
                            logger.info("[Scalper] Trailing SL #%s -> %s", ticket, send_sl)
                        if new_tp is not None:
                            logger.info("[Scalper] Trailing TP #%s -> %s (%s)", ticket, send_tp, mode)

    def _apply_master_position_verdict(
        self,
        *,
        mode: str,
        pos: dict[str, Any],
        verdict: Any,
        spec: SymbolSpec,
        bid: float,
        ask: float,
        hold_secs: float,
        min_stop_dist: float,
    ) -> tuple[bool, Optional[float]]:
        """Execute a Master Agent position verdict. Returns (position_closed, new_sl_if_tightened)."""
        ticket = int(pos["ticket"])
        side = str(pos["type"]).upper()
        entry = float(pos["price_open"])
        cur_sl = float(pos["sl"] or 0.0)
        cur_tp = float(pos["tp"] or 0.0)
        point = spec.point

        if verdict.action == "CLOSE":
            executed = False
            try:
                with self.lock:
                    res = self.mt5.close_position(ticket)
                executed = bool(res.executed)
                if executed:
                    net_est = float(pos.get("profit", 0.0)) + float(pos.get("swap", 0.0))
                    self.storage.record_scalp_close(
                        ticket=ticket,
                        close_price=res.price,
                        net_pnl=round(net_est, 2),
                        hold_seconds=hold_secs,
                        exit_reason="MASTER_EXIT",
                    )
            except Exception:
                logger.exception("[Master] Gagal close #%s", ticket)
            self._master.log_position_action(mode, ticket, verdict, executed)
            logger.info("[Master] CLOSE #%s executed=%s | %s", ticket, executed, verdict.reason)
            return executed, None

        if verdict.action == "TIGHTEN":
            be_sl = (
                entry + self.settings.be_lock_points * point
                if side == "BUY"
                else entry - self.settings.be_lock_points * point
            )
            be_sl = round(be_sl, spec.digits)
            better = (
                cur_sl == 0.0 or be_sl > cur_sl
                if side == "BUY"
                else cur_sl == 0.0 or be_sl < cur_sl
            )
            valid_dist = (bid - be_sl >= min_stop_dist) if side == "BUY" else (be_sl - ask >= min_stop_dist)
            locked = False
            if better and valid_dist:
                try:
                    with self.lock:
                        mod = self.mt5.modify_position_sl_tp(ticket, be_sl, cur_tp)
                    locked = bool(mod.executed)
                    if locked:
                        self.storage.mark_scalp_be_locked(ticket)
                except Exception:
                    logger.exception("[Master] Gagal tighten #%s", ticket)
            self._master.log_position_action(mode, ticket, verdict, locked)
            logger.info("[Master] TIGHTEN #%s locked=%s -> SL=%s | %s", ticket, locked, be_sl, verdict.reason)
            return False, (be_sl if locked else None)

        return False, None

    def _active_entry_categories(self) -> list[dict[str, Any]]:
        excluded = MANAGEMENT_CATEGORY_IDS | {"aggressive_velocity_fsm"}
        cats = [
            c
            for c in self.skill_manager.list_categories()
            if c.get("enabled")
            and c.get("use_in_aggressive")
            and c.get("id") not in excluded
            and self._master.execution_profile("AGGRESSIVE", str(c.get("id")))["skill_enabled"]
        ]
        cats.sort(key=lambda c: int(c.get("weight", 5)), reverse=True)
        return cats

    def _eval_category(
        self,
        cat: dict[str, Any],
        *,
        bid: float,
        ask: float,
        point: float,
        used_ids: set[str],
    ) -> Optional[StrategyTrigger]:
        cid = cat["id"]
        if cid == "smc":
            return evaluate_smc_category(
                cat=cat,
                h1_rates=self._h1_rates,
                m5_rates=self._m5_rates,
                m1_rates=self._m1_rates,
                m15_rates=self._m15_rates,
                bid=bid,
                ask=ask,
                prev_bid=self._prev_bid,
                prev_ask=self._prev_ask,
                point=point,
                used_zone_ids=used_ids,
            )
        if cid == "snr":
            return evaluate_snr_category(
                cat=cat,
                h1_rates=self._h1_rates,
                m5_rates=self._m5_rates,
                m1_rates=self._m1_rates,
                h4_rates=self._h4_rates,
                bid=bid,
                ask=ask,
                prev_bid=self._prev_bid,
                prev_ask=self._prev_ask,
                point=point,
                used_zone_ids=used_ids,
            )
        if cid == "price_action":
            return evaluate_price_action_category(
                cat=cat,
                m1_rates=self._m1_rates,
                bid=bid,
                ask=ask,
                prev_bid=self._prev_bid,
                prev_ask=self._prev_ask,
                used_zone_ids=used_ids,
            )
        if cid == "momentum_ema":
            return evaluate_momentum_ema_category(
                cat=cat,
                m1_rates=self._m1_rates,
                bid=bid,
                ask=ask,
                prev_bid=self._prev_bid,
                prev_ask=self._prev_ask,
                point=point,
                used_zone_ids=used_ids,
            )
        if cid == "strict_execution_rules":
            return evaluate_strict_execution_rules(
                cat=cat,
                h4_rates=self._h4_rates,
                h1_rates=self._h1_rates,
                m15_rates=self._m15_rates,
                bid=bid,
                ask=ask,
                point=point,
                used_zone_ids=used_ids,
            )
        if cid == "chart_patterns":
            return evaluate_chart_patterns_category(
                cat=cat,
                h1_rates=self._h1_rates,
                m5_rates=self._m5_rates,
                m1_rates=self._m1_rates,
                bid=bid,
                ask=ask,
                point=point,
                used_zone_ids=used_ids,
            )
        if cid == "candlestick_patterns":
            return evaluate_candlestick_patterns_category(
                cat=cat,
                m5_rates=self._m5_rates,
                m1_rates=self._m1_rates,
                bid=bid,
                ask=ask,
                prev_bid=self._prev_bid,
                prev_ask=self._prev_ask,
                point=point,
                used_zone_ids=used_ids,
            )
        if cid == "rbr_dbd":
            mode = self.storage.get_trading_mode(self.settings.default_trading_mode)
            return evaluate_rbr_dbd_category(
                cat=cat,
                h1_rates=self._h1_rates,
                m5_rates=self._m5_rates,
                m1_rates=self._m1_rates,
                trading_mode=mode,
                bid=bid,
                ask=ask,
                prev_bid=self._prev_bid,
                prev_ask=self._prev_ask,
                point=point,
                used_zone_ids=used_ids,
            )
        return None

    def _collect_raw_triggers(
        self,
        *,
        bid: float,
        ask: float,
        point: float,
        used_ids: set[str],
        now_utc: Optional[datetime] = None,
    ) -> list[StrategyTrigger]:
        """Collect triggers hierarchically: Layer 1/2/FullPipeline first, Layer 3 only when Zone is active."""
        cats = self._active_entry_categories()
        has_zone_cats = any(SKILL_CLUSTER_MAP.get(str(c.get("id", ""))) == "ZONE" for c in cats)
        out: list[StrategyTrigger] = []
        zone_touched_now = False

        for cat in cats:
            cl = SKILL_CLUSTER_MAP.get(str(cat.get("id", "")), "TRIGGER")
            if self.settings.gatekeeper_enabled and cl == "TRIGGER":
                continue
            try:
                trig = self._eval_category(cat, bid=bid, ask=ask, point=point, used_ids=used_ids)
                if trig is not None:
                    out.append(trig)
                    if cl in ("ZONE", "FULL_PIPELINE"):
                        zone_touched_now = True
            except Exception as exc:
                logger.debug("[Scalper] Skill '%s' skipped on error: %s", cat.get("id"), exc)

        if self.settings.gatekeeper_enabled:
            now = now_utc or datetime.now(timezone.utc)
            if not has_zone_cats or zone_touched_now or self._gatekeeper.has_active_zone_memory(now, used_ids):
                for cat in cats:
                    if SKILL_CLUSTER_MAP.get(str(cat.get("id", "")), "TRIGGER") != "TRIGGER":
                        continue
                    try:
                        trig = self._eval_category(cat, bid=bid, ask=ask, point=point, used_ids=used_ids)
                        if trig is not None:
                            out.append(trig)
                    except Exception as exc:
                        logger.debug("[Scalper] Trigger skill '%s' skipped on error: %s", cat.get("id"), exc)
        return out

    def _evaluate_categories(
        self,
        *,
        bid: float,
        ask: float,
        point: float,
        used_ids: set[str],
        now_utc: Optional[datetime] = None,
        open_positions: Sequence[dict[str, Any]] = (),
        digits: int = 2,
    ) -> Optional[StrategyTrigger]:
        if not (self._h1_rates and self._m5_rates and self._m1_rates):
            return None

        now = now_utc or datetime.now(timezone.utc)
        active_cats = self._active_entry_categories()
        raw_triggers = self._collect_raw_triggers(
            bid=bid, ask=ask, point=point, used_ids=used_ids, now_utc=now
        )
        self._gatekeeper.update_config(gatekeeper_config_from_settings(self.settings))

        if not self.settings.gatekeeper_enabled:
            self._last_gate_decision = None
            return raw_triggers[0] if raw_triggers else None
        dec = self._gatekeeper.evaluate(
            now_utc=now,
            raw_triggers=raw_triggers,
            enabled_category_ids=[str(c["id"]) for c in active_cats],
            h4_rates=self._h4_rates,
            h1_rates=self._h1_rates,
            m15_rates=self._m15_rates,
            m5_rates=self._m5_rates,
            m1_rates=self._m1_rates,
            h1_struct=self._h1_struct,
            m5_struct=self._m5_struct,
            bid=bid,
            ask=ask,
            prev_bid=self._prev_bid,
            prev_ask=self._prev_ask,
            point=point,
            digits=digits,
            open_positions=open_positions,
            used_zone_ids=used_ids,
        )
        self._last_gate_decision = dec
        if dec.action == GateAction.MARKET_EXEC and dec.trigger is not None:
            return dec.trigger
        return None

    def _collect_skill_votes(
        self,
        *,
        bid: float,
        ask: float,
        point: float,
        used_ids: set[str],
    ) -> dict[str, dict[str, Any]]:
        """Ask every enabled entry skill which side it currently favours (cluster-tagged for MAX-pooling)."""
        votes: dict[str, dict[str, Any]] = {}
        for cat in self._active_entry_categories():
            cid = str(cat["id"])
            side: Optional[str] = None
            try:
                trig = self._eval_category(cat, bid=bid, ask=ask, point=point, used_ids=used_ids)
                side = trig.side if trig is not None else None
            except Exception:
                side = None
            votes[cid] = {
                "side": side,
                "weight": int(cat.get("weight", 5)),
                "cluster": SKILL_CLUSTER_MAP.get(cid, "TRIGGER"),
            }
        return votes

    def step_once(self, now_utc: Optional[datetime] = None) -> Optional[dict[str, Any]]:
        """Execute one sub-second tick evaluation + position management + entry check."""
        now = now_utc or datetime.now(timezone.utc)
        if self._last_heartbeat is None or (now - self._last_heartbeat).total_seconds() >= 10:
            self.storage.touch_scheduler_heartbeat()
            self._last_heartbeat = now

        if self._on_account_sync is not None and (
            self._last_account_sync is None
            or (now - self._last_account_sync).total_seconds() >= 2.0
        ):
            self._last_account_sync = now
            new_settings = self._on_account_sync()
            if new_settings is not None:
                self.settings = new_settings
                self.risk_agent.settings = new_settings
                self._master.settings = new_settings
                self._gatekeeper.update_config(gatekeeper_config_from_settings(new_settings))
                self._spec = None
                self._last_smc_refresh = None

        if self._spec is None:
            with self.lock:
                if hasattr(self.mt5, "_connected") and not getattr(self.mt5, "_connected", True):
                    self.mt5.connect()
                self._spec = self.mt5.get_symbol_spec()
        spec = self._spec

        self.refresh_smc_context(now)

        with self.lock:
            tick = self.mt5.get_tick(spec)
            open_positions = self.mt5.get_open_positions(magic_only=True)
            acc = self.mt5.get_account_info()

        open_tickets = {int(p["ticket"]) for p in open_positions}
        self._sync_closed_positions(open_tickets, now)

        if open_positions:
            self._manage_open_positions(
                open_positions=open_positions,
                tick=tick,
                spec=spec,
                now_utc=now,
            )

        bid = float(tick["bid"])
        ask = float(tick["ask"])
        spread_pts = int(tick["spread_points"])

        try:
            mode = self.storage.get_trading_mode(self.settings.default_trading_mode)
            if open_positions:
                layer_res = self._try_layer_position(
                    mode=mode,
                    now=now,
                    bid=bid,
                    ask=ask,
                    spread_pts=spread_pts,
                    spec=spec,
                    open_positions=open_positions,
                    account_equity=float(acc["equity"]),
                )
                if layer_res is not None:
                    return layer_res
            if mode != "AGGRESSIVE":
                return None
            return self._try_entry(
                now=now,
                bid=bid,
                ask=ask,
                spread_pts=spread_pts,
                spec=spec,
                open_positions=open_positions,
                account_equity=float(acc["equity"]),
            )
        finally:
            self._prev_bid = bid
            self._prev_ask = ask

    def _try_layer_position(
        self,
        *,
        mode: str,
        now: datetime,
        bid: float,
        ask: float,
        spread_pts: int,
        spec: SymbolSpec,
        open_positions: list[dict[str, Any]],
        account_equity: float,
    ) -> Optional[dict[str, Any]]:
        layer_params = resolve_layering_params(
            self.skill_manager.get_registry_entry(LAYERING_ID), mode
        )
        if layer_params is None:
            return None
        if self.storage.is_bot_paused():
            return None
        latest_pnl = self.storage.get_latest_pnl()
        eff_dd = self._effective_daily_dd(latest_pnl, account_equity)
        if latest_pnl and eff_dd >= self.settings.max_daily_loss_pct:
            return None
        latest_news = self.storage.get_latest_news()
        if latest_news and latest_news.block_new_trades and not self._master.allows_news_blackout(mode):
            return None
        if not self.risk_agent.is_within_session(
            now, self.settings.session_start_utc, self.settings.session_end_utc
        ):
            return None
        if spread_pts > self.settings.max_spread_points:
            return None
        cooldown = float(layer_params["cooldown_seconds"])
        if self._last_layer_time is not None and (now - self._last_layer_time).total_seconds() < cooldown:
            return None
        try:
            newest_open = max(
                datetime.fromisoformat(str(p["time_utc"]).replace("Z", "+00:00"))
                for p in open_positions
                if p.get("time_utc")
            )
            if (now - newest_open).total_seconds() < cooldown:
                return None
        except Exception:
            pass

        plan = evaluate_layering_opportunity(
            open_positions=open_positions,
            bid=bid,
            ask=ask,
            prev_bid=self._prev_bid,
            prev_ask=self._prev_ask,
            point=spec.point,
            digits=spec.digits,
            volume_min=max(spec.volume_min, self.settings.min_lot),
            volume_max=min(spec.volume_max, self.settings.max_lot),
            volume_step=spec.volume_step,
            be_checker=self.risk_agent.is_position_at_breakeven,
            params=layer_params,
        )
        if plan is None:
            return None

        side = str(plan["side"])
        ref_layer_px = ask if side == "BUY" else bid
        atr_m5_layer, _ = _compute_tf_atr_ema21(self._m5_rates)
        stack_ok, stack_reason = check_anti_stacking_guard(
            side=side,  # type: ignore[arg-type]
            ref_price=ref_layer_px,
            open_positions=open_positions,
            atr_m5=atr_m5_layer,
            point=spec.point,
            now_utc=now,
            cfg=gatekeeper_config_from_settings(self.settings),
            last_open_time=self._gatekeeper._last_open_time,
        )
        if not stack_ok:
            logger.debug("[Layering] Blocked by Anti-Stacking Guard: %s", stack_reason)
            return None

        if bool(layer_params["require_htf_alignment"]):
            needed_bias = "BULLISH" if side == "BUY" else "BEARISH"
            if self._h1_struct.bias != needed_bias or self._m5_struct.bias != needed_bias:
                return None

        lot_size = float(plan["lot_size"])
        if self._master.is_active(mode):
            verdict = self._master.review_entry(
                mode=mode,
                side=side,
                confidence=0.80,
                h1_bias=self._h1_struct.bias,
                m5_bias=self._m5_struct.bias,
                spread_points=spread_pts,
                max_spread_points=self.settings.max_spread_points,
                news=latest_news,
                setup=f"LAYERING_{mode}",
                allow_llm=False,
            )
            if verdict is not None:
                if verdict.action == "VETO":
                    self._last_layer_time = now
                    logger.info("[Master] VETO Layering %s | %s", side, verdict.summary)
                    return None
                if verdict.action == "REDUCE":
                    lot_size = apply_lot_multiplier(
                        lot_size, verdict.lot_multiplier, spec.volume_min, spec.volume_step
                    )

        point = spec.point
        min_sl_px = self.settings.min_sl_points * point
        ref_price = ask if side == "BUY" else bid
        step_px = float(layer_params["step_points"]) * point
        sl_dist = max(min_sl_px, step_px * 0.75)
        tp_dist = max(self.settings.hard_tp_points * point, sl_dist * self.settings.min_rr_ratio)
        is_runner_layer = False
        r_prof = self._master.runner_profile(LAYERING_ID)
        if (
            str(mode).upper() == "AGGRESSIVE"
            and r_prof["enabled"]
            and r_prof["promote_layer"]
            and not self._has_open_runner(open_positions)
            and self._htf_allows_runner(side, r_prof["require_htf_alignment"])
        ):
            is_runner_layer = True
            sl_dist, tp_dist, sl_price, tp_price = self._runner_sl_tp(
                side=side,
                ref_price=ref_price,
                base_sl_dist=sl_dist,
                base_tp_dist=tp_dist,
                point=point,
                digits=spec.digits,
                r_prof=r_prof,
            )
        elif side == "BUY":
            sl_price = round(ref_price - sl_dist, spec.digits)
            tp_price = round(ref_price + tp_dist, spec.digits)
        else:
            sl_price = round(ref_price + sl_dist, spec.digits)
            tp_price = round(ref_price - tp_dist, spec.digits)

        with self.lock:
            execution: ExecutionResult = self.mt5.send_market_order(
                action=side,
                lot_size=lot_size,
                stop_loss=sl_price,
                take_profit=tp_price,
                comment=(f"RUNNER_L{plan['layer_num']}_{mode[:4]}" if is_runner_layer else f"LAYER{plan['layer_num']}_{mode[:4]}"),
            )

        self._last_layer_time = now
        zone_id = f"LAYER_{plan['layer_num']}_{int(now.timestamp())}"
        if execution.executed and execution.ticket:
            self._gatekeeper.notify_order_executed(now)
            self.storage.record_scalp_open(
                ticket=execution.ticket,
                zone_id=zone_id,
                strategy_category=LAYERING_ID,
                side=side,
                volume=lot_size,
                entry_price=float(execution.price or ref_price),
                initial_sl=sl_price,
                tp=tp_price,
                opened_at_utc=now.isoformat(),
            )
            try:
                news_lbl = (
                    f"{latest_news.risk_level} · {latest_news.macro_bias}"
                    if latest_news
                    else "LOW · NEUTRAL"
                )
                self.storage.upsert_auto_journal_entry(
                    {
                        "ticket": execution.ticket,
                        "symbol": spec.name,
                        "side": side,
                        "source": "AGENT",
                        "status": "OPEN",
                        "volume": lot_size,
                        "entry_price": float(execution.price or ref_price),
                        "sl_price": sl_price,
                        "tp_price": tp_price,
                        "opened_at_utc": now.isoformat(),
                        "market_bias": f"H1 {self._h1_struct.bias} / M5 {self._m5_struct.bias}",
                        "news_condition": news_lbl,
                        "setup_name": f"SmartLayering ({mode})",
                        "entry_reason": f"[Smart Layering] {plan['reason']}",
                        "comment": f"LAYER{plan['layer_num']}_{mode[:4]}",
                    }
                )
            except Exception:
                pass
            if is_runner_layer:
                self._save_ticket_profile(execution.ticket, self._build_runner_ticket_profile(r_prof))

        tick_sz = spec.trade_tick_size if spec.trade_tick_size > 0 else spec.point
        est_risk = round((sl_dist / tick_sz) * spec.trade_tick_value * lot_size, 2)
        risk_pct = round((est_risk / account_equity) * 100.0, 2) if account_equity > 0 else 0.0
        signal = TradeSignal(
            action=side,
            confidence=0.82,
            setup_name=f"SmartLayering_{mode}",
            entry_price=ref_price,
            stop_loss=sl_price,
            take_profit=tp_price,
            h1_bias=self._h1_struct.bias,
            m5_structure=f"M5={self._m5_struct.bias}",
            m1_trigger=plan["reason"],
            reasoning=f"[Smart Layering - {mode}] {plan['reason']}",
        )
        risk_dec = RiskDecision(
            approved=True,
            reason=f"Layering Approved ({mode}): lot={lot_size}, risk=${est_risk:.2f}",
            lot_size=lot_size,
            risk_amount_usd=est_risk,
            risk_percent=risk_pct,
            sl_distance_price=round(sl_dist, spec.digits),
            rr_ratio=round(tp_dist / sl_dist, 2),
        )
        self.storage.log_cycle(spec.name, signal, risk_dec, execution)
        logger.info("[Layering:%s] %s | executed=%s dry=%s", mode, plan["reason"], execution.executed, execution.dry_run)
        return {
            "category": LAYERING_ID,
            "signal": signal.model_dump(),
            "risk": risk_dec.model_dump(),
            "execution": execution.model_dump(),
        }

    def _record_aggressive_wait(
        self,
        *,
        now: datetime,
        symbol: str,
        category_key: str,
        setup_name: str,
        analyst_reason: str,
        risk_reason: str,
        action: str = "WAIT",
        ref_price: Optional[float] = None,
        zone_key: Optional[str] = None,
    ) -> None:
        """Persist live aggressive wait diagnostics & throttled Trade Log reasons without tick spam."""
        key_changed = category_key != self._last_wait_key
        if (
            key_changed
            or self._last_diag_saved_at is None
            or (now - self._last_diag_saved_at).total_seconds() >= 1.0
        ):
            self._last_diag_saved_at = now
            state = self.storage.get_smc_state() or {}
            state["aggressive_wait_category"] = category_key
            state["aggressive_wait_reason"] = risk_reason or analyst_reason
            state["aggressive_wait_updated_at_utc"] = now.isoformat()
            state["gatekeeper"] = self._gatekeeper.status_snapshot(now)
            self.storage.save_smc_state(state)

        should_log = False
        if zone_key:
            last_z = self._logged_zone_rejects.get(zone_key)
            if last_z is None or (now - last_z).total_seconds() >= 60.0:
                self._logged_zone_rejects[zone_key] = now
                should_log = True
        elif (
            key_changed
            or self._last_wait_logged_at is None
            or (now - self._last_wait_logged_at).total_seconds() >= self._wait_log_interval_seconds
        ):
            should_log = True

        self._last_wait_key = category_key
        self._last_wait_reason = risk_reason or analyst_reason

        if not should_log:
            return

        self._last_wait_logged_at = now
        signal = TradeSignal(
            action=action,  # type: ignore[arg-type]
            confidence=0.0,
            setup_name=setup_name,
            entry_price=ref_price,
            stop_loss=None,
            take_profit=None,
            h1_bias=self._h1_struct.bias,
            m5_structure=f"M5={self._m5_struct.bias} ({self._m5_struct.last_event})",
            m1_trigger=f"POI={len(self._active_pois)} | {category_key}",
            reasoning=analyst_reason,
        )
        risk_dec = RiskDecision(
            approved=False,
            reason=risk_reason,
        )
        self.storage.log_cycle(symbol, signal, risk_dec, None)
        self.storage.update_agent_status(
            "technical_analyst",
            "ACTIVE",
            f"Mode AGGRESSIVE · memantau {symbol}",
            last_output=f"{action} ({setup_name}): {analyst_reason[:140]}",
        )

    def _effective_daily_dd(self, latest_pnl: Any, account_equity: float) -> float:
        """Re-normalize DD if equity jumped significantly due to an intra-day top-up deposit."""
        if latest_pnl is None:
            return 0.0
        dd = float(getattr(latest_pnl, "daily_drawdown_pct", 0.0) or 0.0)
        snap_eq = float(getattr(latest_pnl, "equity", 0.0) or 0.0)
        daily_tot = float(getattr(latest_pnl, "daily_total_pnl", 0.0) or 0.0)
        if daily_tot < 0 and account_equity > 0 and (snap_eq <= 0 or account_equity > snap_eq * 1.15):
            eff_base = round(account_equity - daily_tot, 2)
            if eff_base > 0:
                return round(abs(daily_tot) / eff_base * 100.0, 2)
        return dd

    def _clear_aggressive_wait(self) -> None:
        self._last_wait_key = None
        self._last_wait_reason = ""
        state = self.storage.get_smc_state()
        if state is not None:
            changed = False
            for k in ("aggressive_wait_category", "aggressive_wait_reason", "aggressive_wait_updated_at_utc"):
                if k in state:
                    state.pop(k, None)
                    changed = True
            state["gatekeeper"] = self._gatekeeper.status_snapshot()
            if changed or "gatekeeper" in state:
                self.storage.save_smc_state(state)

    def _try_entry(
        self,
        *,
        now: datetime,
        bid: float,
        ask: float,
        spread_pts: int,
        spec: SymbolSpec,
        open_positions: list[dict[str, Any]],
        account_equity: float,
    ) -> Optional[dict[str, Any]]:
        if self.storage.is_bot_paused():
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="PAUSED",
                setup_name="Aggressive_Paused",
                analyst_reason="Mode Agresif ditahan karena bot dalam status PAUSE.",
                risk_reason="Bot sedang di-PAUSE melalui Web Dashboard.",
                ref_price=bid,
            )
            return None

        latest_pnl = self.storage.get_latest_pnl()
        eff_dd = self._effective_daily_dd(latest_pnl, account_equity)
        if latest_pnl and eff_dd >= self.settings.max_daily_loss_pct:
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="KILL_SWITCH",
                setup_name="Aggressive_KillSwitch",
                analyst_reason="Mode Agresif dihentikan sementara oleh proteksi drawdown harian.",
                risk_reason=(
                    f"Kill-switch aktif: daily drawdown {eff_dd:.2f}% "
                    f">= batas {self.settings.max_daily_loss_pct:.2f}%."
                ),
                ref_price=bid,
            )
            return None

        latest_news = self.storage.get_latest_news()
        allow_blackout = self._master.allows_news_blackout("AGGRESSIVE")
        if latest_news and latest_news.block_new_trades and not allow_blackout:
            self._blackout_wait_checked = False
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="NEWS_BLACKOUT",
                setup_name="Aggressive_NewsBlackout",
                analyst_reason="Mode Agresif menunggu karena News Agent mengaktifkan blackout berita.",
                risk_reason=f"News blackout ({latest_news.risk_level}): {latest_news.sources_summary[:120]}",
                ref_price=bid,
            )
            return None
        if allow_blackout and (
            self._last_wait_key == "NEWS_BLACKOUT" or not getattr(self, "_blackout_wait_checked", False)
        ):
            self._blackout_wait_checked = True
            if self._last_wait_key == "NEWS_BLACKOUT":
                self._clear_aggressive_wait()
            clear_stale_news_blackout_wait(self.storage, "AGGRESSIVE")

        if not self.risk_agent.is_within_session(
            now, self.settings.session_start_utc, self.settings.session_end_utc
        ):
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="OUT_OF_SESSION",
                setup_name="Aggressive_OutOfSession",
                analyst_reason="Mode Agresif menunggu jam sesi trading aktif.",
                risk_reason=(
                    f"Di luar jam sesi trading ({self.settings.session_start_utc:02d}:00-"
                    f"{self.settings.session_end_utc:02d}:00 UTC, sekarang {now.strftime('%H:%M UTC')})."
                ),
                ref_price=bid,
            )
            return None

        if spread_pts > self.settings.max_spread_points:
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="HIGH_SPREAD",
                setup_name="Aggressive_SpreadGuard",
                analyst_reason=f"Spread {spec.name} terlalu lebar ({spread_pts} pts) untuk scalping agresif.",
                risk_reason=f"Spread {spread_pts} pts > batas maks {self.settings.max_spread_points} pts.",
                ref_price=bid,
            )
            return None

        if len(open_positions) >= self.settings.max_open_positions:
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="MAX_POS",
                setup_name="Aggressive_MaxPositions",
                analyst_reason="Batas maksimal posisi terbuka sudah tercapai.",
                risk_reason=f"Posisi terbuka {len(open_positions)}/{self.settings.max_open_positions}.",
                ref_price=bid,
            )
            return None

        if (
            len(open_positions) > 0
            and self.settings.allow_second_entry_only_if_be
            and not all(self.risk_agent.is_position_at_breakeven(p) for p in open_positions)
        ):
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="BE_GUARD",
                setup_name="Aggressive_BEGuard",
                analyst_reason="Menunggu posisi pertama terkunci BE+ sebelum membuka posisi ke-2.",
                risk_reason="Posisi aktif belum BE+ (ALLOW_SECOND_ENTRY_ONLY_IF_BE=true).",
                ref_price=bid,
            )
            return None
        if not self.settings.allow_second_entry_only_if_be and self._last_wait_key == "BE_GUARD":
            self._clear_aggressive_wait()

        last_close = self.storage.get_last_scalp_close_time() or self.storage.get_last_executed_trade_time()
        if last_close is not None and (now - last_close) < timedelta(
            seconds=self.settings.trade_cooldown_seconds
        ):
            rem = max(
                1,
                int(
                    (
                        timedelta(seconds=self.settings.trade_cooldown_seconds) - (now - last_close)
                    ).total_seconds()
                ),
            )
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="COOLDOWN",
                setup_name="Aggressive_Cooldown",
                analyst_reason=f"Jeda cooldown antar-trade masih berjalan ({rem} detik tersisa).",
                risk_reason=f"Cooldown agresif aktif ({rem}s / {self.settings.trade_cooldown_seconds}s).",
                ref_price=bid,
            )
            return None

        if not (self._h1_rates and self._m5_rates and self._m1_rates):
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="NO_RATES",
                setup_name="Aggressive_NoCandleData",
                analyst_reason="Data candle H1/M5/M1 dari MT5 belum tersedia atau market tutup.",
                risk_reason="Candle MT5 kosong/belum cukup untuk evaluasi teknikal.",
                ref_price=bid,
            )
            return None

        active_cats = self._active_entry_categories()
        if not active_cats:
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="NO_ACTIVE_SKILLS",
                setup_name="Aggressive_NoActiveSkills",
                analyst_reason="Tidak ada skill entry dengan mode Agresif yang diaktifkan di tab Skill.",
                risk_reason="Semua skill entry agresif OFF (aktifkan SMC/SNR/Price Action/Momentum/RBR-DBD).",
                ref_price=bid,
            )
            return None

        used_ids = self.storage.get_used_poi_ids()
        self._last_gate_decision = None
        try:
            trig = self._evaluate_categories(
                bid=bid,
                ask=ask,
                point=spec.point,
                used_ids=used_ids,
                now_utc=now,
                open_positions=open_positions,
                digits=spec.digits,
            )
        except TypeError:
            # Backward-compatible call when a unit test monkey-patches _evaluate_categories(bid, ask, point, used_ids)
            trig = self._evaluate_categories(
                bid=bid,
                ask=ask,
                point=spec.point,
                used_ids=used_ids,
            )
        if trig is None:
            gdec = self._last_gate_decision
            if gdec is not None and gdec.code not in ("WAIT_NO_BIAS", "WAIT_ZONE_POI"):
                # Shadow logging for Gatekeeper vetoes, cluster conflicts, and Armed Retrace setups (PDF Phase 2)
                g_trig = gdec.trigger
                z_key = (
                    f"GK:{gdec.code}:{g_trig.zone_id if g_trig else round(bid, 0)}"
                    if (gdec.action in (GateAction.REJECT, GateAction.PLACE_LIMIT_RETRACE) or gdec.code.startswith("ARMED"))
                    else None
                )
                self._record_aggressive_wait(
                    now=now,
                    symbol=spec.name,
                    category_key=f"GK_{gdec.code}",
                    setup_name=f"Gatekeeper_{gdec.stage.value}",
                    analyst_reason=(
                        f"[{gdec.stage.value}] {gdec.reason}"
                        + (f" | Kandidat: {g_trig.category_name} ({g_trig.reason})" if g_trig else "")
                    ),
                    risk_reason=gdec.reason,
                    action=g_trig.side if (g_trig and gdec.action == GateAction.PLACE_LIMIT_RETRACE) else "WAIT",
                    ref_price=gdec.target_price or bid,
                    zone_key=z_key,
                )
                return None

            cat_ids = [str(c["id"]) for c in active_cats]
            cat_label = ", ".join(cat_ids)
            strict_only_note = (
                " Hanya STRICT EXECUTION RULES yang aktif (membutuhkan konfirmasi ketat H4+H1+M15); "
                "aktifkan skill cepat M1/M5 (SMC/SNR/Price Action/EMA/RBR-DBD) bila ingin entry lebih responsif."
                if cat_ids == ["strict_execution_rules"]
                else ""
            )
            gk_note = f" | {gdec.reason}" if gdec is not None else ""
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="NO_SETUP",
                setup_name="Aggressive_ScanWait",
                analyst_reason=(
                    f"Memindai {len(active_cats)} skill 4-Layer aktif [{cat_label}] @ Bid={bid:.2f}/Ask={ask:.2f}: "
                    f"belum ada trigger setup valid (H1={self._h1_struct.bias}, M5={self._m5_struct.bias}, POI={len(self._active_pois)})"
                    f"{gk_note}.{strict_only_note}"
                ),
                risk_reason=(
                    f"WAIT: {gdec.reason if gdec is not None else f'Belum ada setup entry dari skill [{cat_label}]'} "
                    f"(spread {spread_pts} pts).{strict_only_note}"
                ),
                ref_price=bid,
            )
            return None

        # Global Anti-Stacking Guard right before order sizing (protects even direct/overridden triggers)
        ref_check_px = ask if trig.side == "BUY" else bid
        atr_m5_entry, _ = _compute_tf_atr_ema21(self._m5_rates)
        stack_ok, stack_reason = check_anti_stacking_guard(
            side=trig.side,
            ref_price=ref_check_px,
            open_positions=open_positions,
            atr_m5=atr_m5_entry,
            point=spec.point,
            now_utc=now,
            cfg=gatekeeper_config_from_settings(self.settings),
            last_open_time=self._gatekeeper._last_open_time,
        )
        if not stack_ok:
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="GK_VETO_ANTI_STACKING",
                setup_name=f"{trig.category_id.upper()}_AntiStacking",
                analyst_reason=f"[{trig.category_name}] {trig.reason}",
                risk_reason=stack_reason,
                action="WAIT",
                ref_price=ref_check_px,
                zone_key=f"STACK:{trig.side}:{len(open_positions)}",
            )
            return None

        veto_until = self._master_veto_until.get(trig.zone_id)
        if veto_until is not None and now < veto_until:
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="MASTER_VETO_COOLDOWN",
                setup_name=f"{trig.category_id.upper()}_VetoCooldown",
                analyst_reason=f"Setup {trig.side} ({trig.reason}) baru saja di-veto Master Agent.",
                risk_reason="Menunggu jeda veto Master Agent (45 detik) untuk zona yang sama.",
                ref_price=bid,
            )
            return None

        point = spec.point
        exec_prof = self._master.execution_profile("AGGRESSIVE", trig.category_id)
        r_prof = self._master.runner_profile(trig.category_id)
        horizon = self._master.resolve_skill_horizon("AGGRESSIVE", trig.category_id)
        if (
            horizon == "FAST"
            and len(open_positions) > 0
            and r_prof["enabled"]
            and r_prof["promote_layer"]
            and not self._has_open_runner(open_positions)
            and self._htf_allows_runner(trig.side, r_prof["require_htf_alignment"])
        ):
            horizon = "RUNNER"
        elif horizon == "RUNNER" and not self._htf_allows_runner(trig.side, r_prof["require_htf_alignment"]):
            horizon = "FAST"

        min_tp_floor_px = int(exec_prof["min_tp_points"]) * point
        buffer_px = (spread_pts + self.settings.sl_buffer_points) * point
        min_sl_px = self.settings.min_sl_points * point
        max_sl_px = self.settings.max_sl_points * point
        ref_price = ask if trig.side == "BUY" else bid

        if trig.sl_distance_override is not None and trig.tp_distance_override is not None:
            sl_dist = max(trig.sl_distance_override, min_sl_px)
            tp_dist = max(trig.tp_distance_override, sl_dist * self.settings.min_rr_ratio, min_tp_floor_px)
            if trig.side == "BUY":
                sl_price = round(ref_price - sl_dist, spec.digits)
                tp_price = round(ref_price + tp_dist, spec.digits)
            else:
                sl_price = round(ref_price + sl_dist, spec.digits)
                tp_price = round(ref_price - tp_dist, spec.digits)
        elif trig.side == "BUY":
            raw_sl_dist = max(ref_price - (trig.sl_anchor_low - buffer_px), min_sl_px)
            sl_dist = min(raw_sl_dist, max_sl_px)
            sl_price = round(ref_price - sl_dist, spec.digits)
            tp_dist = max(self.settings.hard_tp_points * point, sl_dist * self.settings.min_rr_ratio, min_tp_floor_px)
            tp_price = round(ref_price + tp_dist, spec.digits)
        else:
            raw_sl_dist = max((trig.sl_anchor_high + buffer_px) - ref_price, min_sl_px)
            sl_dist = min(raw_sl_dist, max_sl_px)
            sl_price = round(ref_price + sl_dist, spec.digits)
            tp_dist = max(self.settings.hard_tp_points * point, sl_dist * self.settings.min_rr_ratio, min_tp_floor_px)
            tp_price = round(ref_price - tp_dist, spec.digits)

        base_sl_dist, base_tp_dist = sl_dist, tp_dist
        if horizon == "RUNNER":
            sl_dist, tp_dist, sl_price, tp_price = self._runner_sl_tp(
                side=trig.side,
                ref_price=ref_price,
                base_sl_dist=base_sl_dist,
                base_tp_dist=base_tp_dist,
                point=point,
                digits=spec.digits,
                r_prof=r_prof,
            )

        lot_size, risk_usd, risk_pct, lot_err = self.risk_agent.calculate_dynamic_lot(
            account_equity=account_equity,
            sl_distance_price=sl_dist,
            spec=spec,
        )
        if lot_err is not None or lot_size <= 0:
            logger.warning("[Scalper] Lot ditolak: %s", lot_err)
            self._record_aggressive_wait(
                now=now,
                symbol=spec.name,
                category_key="LOT_REJECTED",
                setup_name=f"{trig.category_id.upper()}_SubSecond",
                analyst_reason=f"[{trig.category_name}] {trig.reason}",
                risk_reason=f"Lot ditolak Risk Guard: {lot_err or 'lot <= 0'}",
                action=trig.side,
                ref_price=ref_price,
                zone_key=f"LOT:{trig.zone_id}",
            )
            return None

        # Master Agent (CEO) final gate: merges news, bias, spread, loss streak and all skill votes
        master_note = ""
        if self._master.is_active("AGGRESSIVE"):
            votes = self._collect_skill_votes(bid=bid, ask=ask, point=point, used_ids=used_ids)
            verdict = self._master.review_entry(
                mode="AGGRESSIVE",
                side=trig.side,
                confidence=0.85,
                h1_bias=self._h1_struct.bias,
                m5_bias=self._m5_struct.bias,
                spread_points=spread_pts,
                max_spread_points=self.settings.max_spread_points,
                news=self.storage.get_latest_news(),
                skill_votes=votes,
                skill_id=trig.category_id,
                setup=trig.category_id.upper(),
                allow_llm=False,
            )
            if verdict is not None:
                if verdict.action == "VETO":
                    self._master_veto_until[trig.zone_id] = now + timedelta(seconds=45)
                    logger.info("[Master] VETO %s %s | %s", trig.side, trig.category_id, verdict.summary)
                    self._record_aggressive_wait(
                        now=now,
                        symbol=spec.name,
                        category_key="MASTER_VETO",
                        setup_name=f"{trig.category_id.upper()}_SubSecond",
                        analyst_reason=f"[{trig.category_name}] {trig.reason}",
                        risk_reason=f"Master Agent VETO: {'; '.join(verdict.reasons[:3])}",
                        action=trig.side,
                        ref_price=ref_price,
                        zone_key=f"VETO:{trig.zone_id}",
                    )
                    return None
                if verdict.action == "REDUCE":
                    old_lot = lot_size
                    lot_size = apply_lot_multiplier(
                        lot_size, verdict.lot_multiplier, spec.volume_min, spec.volume_step
                    )
                    if old_lot > 0:
                        risk_usd = risk_usd * (lot_size / old_lot)
                        risk_pct = risk_pct * (lot_size / old_lot)
                    master_note = f" | Master REDUCE {old_lot:.2f}->{lot_size:.2f}"
                    logger.info("[Master] REDUCE lot %.2f -> %.2f | %s", old_lot, lot_size, verdict.summary)

        can_dual_runner = (
            horizon == "FAST"
            and r_prof["enabled"]
            and r_prof["dual_entry"]
            and (len(open_positions) + 2) <= self.settings.max_open_positions
            and not self._has_open_runner(open_positions)
            and self._htf_allows_runner(trig.side, r_prof["require_htf_alignment"])
        )
        primary_lot = lot_size
        if can_dual_runner:
            step = spec.volume_step if spec.volume_step > 0 else 0.01
            min_v = max(spec.volume_min, self.settings.min_lot)
            half = int((lot_size * 0.5) / step + 1e-9) * step
            primary_lot = round(max(min_v, half), 4)

        order_prefix = "RUNNER_" if horizon == "RUNNER" else f"{trig.category_id.upper()}_"
        with self.lock:
            execution: ExecutionResult = self.mt5.send_market_order(
                action=trig.side,
                lot_size=primary_lot,
                stop_loss=sl_price,
                take_profit=tp_price,
                comment=f"{order_prefix}{trig.zone_id[-14:]}",
            )

        if execution.executed or execution.dry_run:
            self.storage.mark_poi_used(trig.zone_id, trig.side)
            self._gatekeeper.notify_order_executed(now, trig.zone_id)
            self._clear_aggressive_wait()

        if execution.executed and execution.ticket:
            self.storage.record_scalp_open(
                ticket=execution.ticket,
                zone_id=trig.zone_id,
                strategy_category=trig.category_id,
                side=trig.side,
                volume=primary_lot,
                entry_price=float(execution.price or ref_price),
                initial_sl=sl_price,
                tp=tp_price,
                opened_at_utc=now.isoformat(),
            )
            if horizon == "RUNNER":
                self._save_ticket_profile(execution.ticket, self._build_runner_ticket_profile(r_prof))
            try:
                j_news = self.storage.get_latest_news()
                news_lbl = (
                    f"{j_news.risk_level} · {j_news.macro_bias}"
                    if j_news
                    else "LOW · NEUTRAL"
                )
                self.storage.upsert_auto_journal_entry(
                    {
                        "ticket": execution.ticket,
                        "symbol": spec.name,
                        "side": trig.side,
                        "source": "AGENT",
                        "status": "OPEN",
                        "volume": primary_lot,
                        "entry_price": float(execution.price or ref_price),
                        "sl_price": sl_price,
                        "tp_price": tp_price,
                        "opened_at_utc": now.isoformat(),
                        "market_bias": f"H1 {self._h1_struct.bias} / M5 {self._m5_struct.bias}",
                        "news_condition": news_lbl,
                        "setup_name": f"{trig.category_name}{' (Runner)' if horizon == 'RUNNER' else ''}",
                        "entry_reason": f"[{trig.category_name}] {trig.reason}",
                        "comment": f"{order_prefix}{trig.zone_id[-14:]}",
                    }
                )
            except Exception:
                pass

        if can_dual_runner and (execution.executed or execution.dry_run):
            r_sl_dist, _, r_sl_px, r_tp_px = self._runner_sl_tp(
                side=trig.side,
                ref_price=ref_price,
                base_sl_dist=base_sl_dist,
                base_tp_dist=base_tp_dist,
                point=point,
                digits=spec.digits,
                r_prof=r_prof,
            )
            r_lot, _, _, r_lot_err = self.risk_agent.calculate_dynamic_lot(
                account_equity=account_equity,
                sl_distance_price=r_sl_dist,
                spec=spec,
            )
            if r_lot_err is None and r_lot > 0:
                step = spec.volume_step if spec.volume_step > 0 else 0.01
                min_v = max(spec.volume_min, self.settings.min_lot)
                r_lot = round(max(min_v, int((r_lot * 0.5) / step + 1e-9) * step), 4)
                with self.lock:
                    r_exec: ExecutionResult = self.mt5.send_market_order(
                        action=trig.side,
                        lot_size=r_lot,
                        stop_loss=r_sl_px,
                        take_profit=r_tp_px,
                        comment=f"RUNNER_{trig.category_id[:12].upper()}",
                    )
                if r_exec.executed and r_exec.ticket:
                    self.storage.record_scalp_open(
                        ticket=r_exec.ticket,
                        zone_id=f"{trig.zone_id}_RUNNER",
                        strategy_category=trig.category_id,
                        side=trig.side,
                        volume=r_lot,
                        entry_price=float(r_exec.price or ref_price),
                        initial_sl=r_sl_px,
                        tp=r_tp_px,
                        opened_at_utc=now.isoformat(),
                    )
                    self._save_ticket_profile(r_exec.ticket, self._build_runner_ticket_profile(r_prof))
                    master_note += f" + Runner#{r_exec.ticket} ({r_lot:.2f} lot, TP {r_tp_px:.2f})"

        signal = TradeSignal(
            action=trig.side,
            confidence=0.85,
            setup_name=f"{trig.category_id.upper()}_SubSecond",
            entry_price=ref_price,
            stop_loss=sl_price,
            take_profit=tp_price,
            h1_bias=self._h1_struct.bias,
            m5_structure=f"M5={self._m5_struct.bias} ({self._m5_struct.last_event})",
            m1_trigger=trig.reason,
            reasoning=f"[{trig.category_name}] {trig.reason} | Entry={ref_price:.2f} SL={sl_price:.2f} TP={tp_price:.2f} | spread={spread_pts} pts",
        )
        exec_status_note = (
            f" | Ticket #{execution.ticket} @ {execution.price}"
            if execution.executed
            else (
                " | DRY_RUN simulasi"
                if execution.dry_run
                else f" | MT5 Gagal: {execution.comment or 'unknown error'}"
            )
        )
        risk_dec = RiskDecision(
            approved=True,
            reason=(
                f"Approved ({trig.category_id.upper()}): lot={primary_lot}, risk=${risk_usd:.2f} ({risk_pct:.2f}%)"
                f"{master_note}{exec_status_note}"
            ),
            lot_size=primary_lot,
            risk_amount_usd=risk_usd,
            risk_percent=risk_pct,
            sl_distance_price=round(sl_dist, spec.digits),
            rr_ratio=round(tp_dist / sl_dist, 2),
        )
        self.storage.log_cycle(spec.name, signal, risk_dec, execution)
        logger.info(
            "[Scalper:%s] %s lot=%.2f @ %s | SL=%s TP=%s | executed=%s dry=%s | %s",
            trig.category_id.upper(),
            trig.side,
            lot_size,
            execution.price,
            sl_price,
            tp_price,
            execution.executed,
            execution.dry_run,
            trig.reason,
        )
        return {
            "category": trig.category_id,
            "signal": signal.model_dump(),
            "risk": risk_dec.model_dump(),
            "execution": execution.model_dump(),
        }

    def run_loop(self, stop_event: threading.Event) -> None:
        """Run sub-second polling loop until stop_event is set."""
        sleep_sec = max(0.15, self.settings.tick_poll_ms / 1000.0)
        logger.info(
            "[Scalper] Engine aktif! Poll=%dms | Cooldown=%ds | BE+=%dpts | Trail=%d/%dpts",
            self.settings.tick_poll_ms,
            self.settings.trade_cooldown_seconds,
            self.settings.be_trigger_points,
            self.settings.trailing_distance_points,
            self.settings.trailing_step_points,
        )
        while not stop_event.is_set():
            try:
                self.step_once()
            except Exception:
                logger.exception("[Scalper] Error pada tick cycle")
            stop_event.wait(sleep_sec)
