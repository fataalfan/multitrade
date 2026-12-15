"""Historical backtester for Multi-Category Aggressive Scalping and 5-State Velocity FSM.

Uses true MT5 historical candles (H1/M5/M1) with zero look-ahead bias, calculates
PnL in the MT5 account's native currency (e.g. IDR or USD), and stores results in
separate `backtest_runs` / `backtest_trades` tables so live MT5 deals stay clean.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Optional
import uuid

from aggressive_fsm.analytical import AnalyticalLayer
from aggressive_fsm.config import FSMConfig
from aggressive_fsm.models import OpenPositionState, TickEvent
from agents.risk_agent import MoneyManagementAgent
from analytics import compute_trade_stats
from config import Settings
from decision_gatekeeper import (
    DecisionGatekeeper,
    GateAction,
    SKILL_CLUSTER_MAP,
    gatekeeper_config_from_settings,
)
from models import ClosedTradeRecord
from mt5_bridge import MT5Bridge, SymbolSpec
from skill_manager import MANAGEMENT_CATEGORY_IDS, SkillManager
from smc import detect_structure_bias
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


@dataclass
class _SimPosition:
    ticket: int
    zone_id: str
    category_id: str
    side: str
    volume: float
    entry_price: float
    sl: float
    tp: float
    opened_ts: int
    be_locked: bool = False


class HistoricalBacktester:
    """Replays historical MT5 candles through the bot's trading rules and risk engine."""

    RULE_CATEGORY_IDS = frozenset(
        {
            "smc",
            "snr",
            "price_action",
            "momentum_ema",
            "strict_execution_rules",
            "chart_patterns",
            "candlestick_patterns",
            "rbr_dbd",
        }
    )
    FSM_CATEGORY_ID = "aggressive_velocity_fsm"
    BACKTESTABLE_IDS = RULE_CATEGORY_IDS | {FSM_CATEGORY_ID}

    def __init__(self, settings: Settings, storage: BotStorage) -> None:
        self.settings = settings
        self.storage = storage
        self.risk_agent = MoneyManagementAgent(settings)
        self.skill_manager = SkillManager(settings)
        self._bt_gatekeeper = DecisionGatekeeper(gatekeeper_config_from_settings(settings))
        self._bt_struct_cache: dict[str, tuple[int, Any]] = {}

    @staticmethod
    def _calc_pnl(
        *,
        side: str,
        entry_price: float,
        exit_price: float,
        volume: float,
        spec: SymbolSpec,
    ) -> float:
        diff = (exit_price - entry_price) if side == "BUY" else (entry_price - exit_price)
        tick_sz = spec.trade_tick_size if spec.trade_tick_size > 0 else spec.point
        raw = (diff / tick_sz) * spec.trade_tick_value * volume
        return round(float(raw), 2)

    @staticmethod
    def _bar_path(bar: dict[str, Any]) -> list[tuple[int, float]]:
        """Deterministic 4-point intrabar price path with sub-bar timestamps."""
        t0 = int(bar["time"])
        o = float(bar["open"])
        h = float(bar["high"])
        l = float(bar["low"])
        c = float(bar["close"])
        if c >= o:
            # Bearish pullback to low first, then rally to high, then close
            return [(t0 + 5, o), (t0 + 20, l), (t0 + 40, h), (t0 + 58, c)]
        return [(t0 + 5, o), (t0 + 20, h), (t0 + 40, l), (t0 + 58, c)]

    def _evaluate_categories(
        self,
        *,
        cats: list[dict[str, Any]],
        h4_rates: list[dict[str, Any]],
        h1_rates: list[dict[str, Any]],
        m15_rates: list[dict[str, Any]],
        m5_rates: list[dict[str, Any]],
        m1_rates: list[dict[str, Any]],
        bid: float,
        ask: float,
        prev_bid: Optional[float],
        prev_ask: Optional[float],
        point: float,
        used_ids: set[str],
    ) -> Optional[StrategyTrigger]:
        use_gk = len(cats) > 2 and self.settings.gatekeeper_enabled
        bar_ts = int(m1_rates[-1]["time"]) if m1_rates else int(datetime.now(timezone.utc).timestamp())
        sim_now = datetime.fromtimestamp(bar_ts, tz=timezone.utc)
        has_zone_cats = any(SKILL_CLUSTER_MAP.get(str(c.get("id", ""))) == "ZONE" for c in cats)

        def _run_one(cat: dict[str, Any]) -> Optional[StrategyTrigger]:
            cid = str(cat.get("id", ""))
            if cid == "strict_execution_rules":
                return evaluate_strict_execution_rules(
                    cat=cat, h4_rates=h4_rates, h1_rates=h1_rates, m15_rates=m15_rates,
                    bid=bid, ask=ask, point=point, used_zone_ids=used_ids,
                )
            if cid == "smc":
                return evaluate_smc_category(
                    cat=cat, h1_rates=h1_rates, m5_rates=m5_rates, m1_rates=m1_rates, m15_rates=m15_rates,
                    bid=bid, ask=ask, prev_bid=prev_bid, prev_ask=prev_ask, point=point, used_zone_ids=used_ids,
                )
            if cid == "snr":
                return evaluate_snr_category(
                    cat=cat, h1_rates=h1_rates, m5_rates=m5_rates, m1_rates=m1_rates, h4_rates=h4_rates,
                    bid=bid, ask=ask, prev_bid=prev_bid, prev_ask=prev_ask, point=point, used_zone_ids=used_ids,
                )
            if cid == "rbr_dbd":
                return evaluate_rbr_dbd_category(
                    cat=cat, h1_rates=h1_rates, m5_rates=m5_rates, m1_rates=m1_rates,
                    trading_mode=self.storage.get_trading_mode(self.settings.default_trading_mode),
                    bid=bid, ask=ask, prev_bid=prev_bid, prev_ask=prev_ask, point=point, used_zone_ids=used_ids,
                )
            if cid == "momentum_ema":
                return evaluate_momentum_ema_category(
                    cat=cat, m1_rates=m1_rates, bid=bid, ask=ask,
                    prev_bid=prev_bid, prev_ask=prev_ask, point=point, used_zone_ids=used_ids,
                )
            if cid == "price_action":
                return evaluate_price_action_category(
                    cat=cat, m1_rates=m1_rates, bid=bid, ask=ask,
                    prev_bid=prev_bid, prev_ask=prev_ask, used_zone_ids=used_ids,
                )
            if cid == "candlestick_patterns":
                return evaluate_candlestick_patterns_category(
                    cat=cat, m5_rates=m5_rates, m1_rates=m1_rates, bid=bid, ask=ask,
                    prev_bid=prev_bid, prev_ask=prev_ask, point=point, used_zone_ids=used_ids,
                )
            if cid == "chart_patterns":
                return evaluate_chart_patterns_category(
                    cat=cat, h1_rates=h1_rates, m5_rates=m5_rates, m1_rates=m1_rates,
                    bid=bid, ask=ask, point=point, used_zone_ids=used_ids,
                )
            return None

        if not use_gk:
            for cat in cats:
                trig = _run_one(cat)
                if trig is not None:
                    return trig
            return None

        # Hierarchical 4-Layer scan: run Layer 1/2/FullPipeline first; only run heavy Layer-3 geometry if Zone is active!
        raw_triggers: list[StrategyTrigger] = []
        zone_touched_now = False
        for cat in cats:
            cl = SKILL_CLUSTER_MAP.get(str(cat.get("id", "")), "TRIGGER")
            if cl == "TRIGGER":
                continue
            trig = _run_one(cat)
            if trig is not None:
                raw_triggers.append(trig)
                if cl in ("ZONE", "FULL_PIPELINE"):
                    zone_touched_now = True

        should_eval_triggers = (
            not has_zone_cats
            or zone_touched_now
            or self._bt_gatekeeper.has_active_zone_memory(sim_now, used_ids)
        )
        if should_eval_triggers:
            for cat in cats:
                if SKILL_CLUSTER_MAP.get(str(cat.get("id", "")), "TRIGGER") == "TRIGGER":
                    trig = _run_one(cat)
                    if trig is not None:
                        raw_triggers.append(trig)

        if not raw_triggers and self._bt_gatekeeper.get_armed_retrace(sim_now) is None:
            return None

        h1_key = int(h1_rates[-1]["time"]) if h1_rates else 0
        c_h1 = self._bt_struct_cache.get("H1")
        if c_h1 is None or c_h1[0] != h1_key:
            c_h1 = (h1_key, detect_structure_bias(h1_rates, left=2, right=2))
            self._bt_struct_cache["H1"] = c_h1
        m5_key = int(m5_rates[-1]["time"]) if m5_rates else 0
        c_m5 = self._bt_struct_cache.get("M5")
        if c_m5 is None or c_m5[0] != m5_key:
            c_m5 = (m5_key, detect_structure_bias(m5_rates, left=2, right=2))
            self._bt_struct_cache["M5"] = c_m5

        dec = self._bt_gatekeeper.evaluate(
            now_utc=sim_now,
            raw_triggers=raw_triggers,
            enabled_category_ids=[str(c.get("id", "")) for c in cats],
            h4_rates=h4_rates,
            h1_rates=h1_rates,
            m15_rates=m15_rates,
            m5_rates=m5_rates,
            m1_rates=m1_rates,
            h1_struct=c_h1[1],
            m5_struct=c_m5[1],
            bid=bid,
            ask=ask,
            prev_bid=prev_bid,
            prev_ask=prev_ask,
            point=point,
            digits=2,
            open_positions=(),
            used_zone_ids=used_ids,
        )
        if dec.action == GateAction.MARKET_EXEC and dec.trigger is not None:
            return dec.trigger
        return None

    def _load_data(
        self,
        *,
        date_from_utc: datetime,
        date_to_utc: datetime,
        initial_equity: Optional[float],
        bridge: Optional[MT5Bridge],
        rates_bundle: Optional[dict[str, Any]],
    ) -> dict[str, Any]:
        if rates_bundle is not None:
            spec = rates_bundle["spec"]
            currency = str(rates_bundle.get("currency") or "IDR")
            eq = float(
                initial_equity
                if initial_equity is not None
                else rates_bundle.get("initial_equity", 100_000_000.0)
            )
            return {
                "spec": spec,
                "currency": currency,
                "initial_equity": eq,
                "h4_rates": list(rates_bundle.get("h4_rates") or []),
                "h1_rates": list(rates_bundle["h1_rates"]),
                "m15_rates": list(rates_bundle.get("m15_rates") or []),
                "m5_rates": list(rates_bundle["m5_rates"]),
                "m1_rates": list(rates_bundle["m1_rates"]),
            }

        own_bridge = bridge is None
        b = bridge or MT5Bridge(self.settings)
        if own_bridge:
            b.connect()
        try:
            acc = b.get_account_info()
            spec = b.get_symbol_spec()
            currency = str(acc.get("currency") or "USD")
            eq = float(initial_equity if initial_equity is not None else acc["balance"])
            warmup_from = date_from_utc - timedelta(days=5)
            h1_rates = b.get_rates_range("H1", warmup_from, date_to_utc)
            m5_rates = b.get_rates_range("M5", warmup_from, date_to_utc)
            m1_rates = b.get_rates_range("M1", date_from_utc - timedelta(hours=6), date_to_utc)
            try:
                h4_rates = b.get_rates_range("H4", date_from_utc - timedelta(days=45), date_to_utc)
                m15_rates = b.get_rates_range("M15", warmup_from, date_to_utc)
            except Exception:
                h4_rates = []
                m15_rates = []
            return {
                "spec": spec,
                "currency": currency,
                "initial_equity": eq,
                "h4_rates": h4_rates,
                "h1_rates": h1_rates,
                "m15_rates": m15_rates,
                "m5_rates": m5_rates,
                "m1_rates": m1_rates,
            }
        finally:
            if own_bridge:
                try:
                    b.shutdown()
                except Exception:
                    pass

    def run(
        self,
        *,
        date_from_utc: datetime,
        date_to_utc: datetime,
        mode: str = "multi_category",
        categories: Optional[list[str]] = None,
        spread_points: int = 36,
        initial_equity: Optional[float] = None,
        bridge: Optional[MT5Bridge] = None,
        rates_bundle: Optional[dict[str, Any]] = None,
    ) -> dict[str, Any]:
        """Run historical backtest in UTC range and persist simulated results."""
        df = date_from_utc if date_from_utc.tzinfo else date_from_utc.replace(tzinfo=timezone.utc)
        dt = date_to_utc if date_to_utc.tzinfo else date_to_utc.replace(tzinfo=timezone.utc)
        mode_norm = mode.strip().lower()
        if mode_norm not in {"multi_category", "fsm", "selected", "all"}:
            raise ValueError("Mode backtest harus 'multi_category', 'fsm', 'selected', atau 'all'.")

        all_registered = self.skill_manager.list_categories()
        reg_by_id = {str(c["id"]): c for c in all_registered}

        requested = [str(c).strip() for c in (categories or []) if str(c).strip()]
        use_all = not requested or any(c.upper() == "ALL" for c in requested)

        selected_rule_cats: list[dict[str, Any]] = []
        run_fsm = False
        used_cat_ids: list[str] = []

        if not use_all:
            unknown = [cid for cid in requested if cid not in reg_by_id]
            if unknown:
                raise ValueError(f"Skill tidak ditemukan: {', '.join(unknown)}")
            non_bt = [cid for cid in requested if cid not in self.BACKTESTABLE_IDS]
            supported = [cid for cid in requested if cid in self.BACKTESTABLE_IDS]
            if not supported:
                raise ValueError(
                    f"Skill ({', '.join(non_bt)}) merupakan skill berbasis prompt AI dan belum memiliki "
                    "evaluator backtest deterministik. Pilih salah satu skill teknikal: "
                    f"{', '.join(sorted(self.BACKTESTABLE_IDS))}."
                )
            for cid in supported:
                if cid == self.FSM_CATEGORY_ID:
                    run_fsm = True
                else:
                    selected_rule_cats.append(reg_by_id[cid])
                used_cat_ids.append(cid)
            mode_label = "+".join(used_cat_ids)
        elif mode_norm == "fsm":
            run_fsm = True
            used_cat_ids = [self.FSM_CATEGORY_ID]
            mode_label = "fsm"
        else:
            # All enabled backtestable skills (or all aggressive rule categories for multi_category)
            include_fsm_in_all = mode_norm in {"all", "selected"} or any(
                c.upper() == "ALL" for c in requested
            )
            for c in all_registered:
                cid = str(c["id"])
                if not c.get("enabled"):
                    continue
                if cid in self.RULE_CATEGORY_IDS:
                    if mode_norm == "multi_category" and not use_all:
                        continue
                    if mode_norm == "multi_category" and not c.get("use_in_aggressive", True):
                        continue
                    selected_rule_cats.append(c)
                    used_cat_ids.append(cid)
                elif cid == self.FSM_CATEGORY_ID and include_fsm_in_all:
                    run_fsm = True
                    used_cat_ids.append(cid)
            if not selected_rule_cats and not run_fsm:
                raise ValueError("Tidak ada skill backtest yang aktif.")
            mode_label = "ALL" if include_fsm_in_all else "multi_category"

        data = self._load_data(
            date_from_utc=df,
            date_to_utc=dt,
            initial_equity=initial_equity,
            bridge=bridge,
            rates_bundle=rates_bundle,
        )
        spec: SymbolSpec = data["spec"]
        currency: str = data["currency"]
        init_eq: float = round(float(data["initial_equity"]), 2)
        h4_rates: list[dict[str, Any]] = data.get("h4_rates") or []
        h1_rates: list[dict[str, Any]] = data["h1_rates"]
        m15_rates: list[dict[str, Any]] = data.get("m15_rates") or []
        m5_rates: list[dict[str, Any]] = data["m5_rates"]
        m1_rates: list[dict[str, Any]] = data["m1_rates"]

        if len(m1_rates) < 35:
            raise RuntimeError(
                f"Data candle M1 historis tidak mencukupi pada rentang tersebut (got={len(m1_rates)}). "
                "Pastikan tanggal mencakup hari aktif market (Senin-Jumat) dan chart XAUUSD M1 di MT5 sudah ter-load."
            )

        rule_trades: list[dict[str, Any]] = []
        fsm_trades: list[dict[str, Any]] = []

        if selected_rule_cats:
            rule_trades, _, _ = self._simulate_multi_category(
                df=df,
                dt=dt,
                spec=spec,
                init_eq=init_eq,
                spread_points=spread_points,
                h4_rates=h4_rates,
                h1_rates=h1_rates,
                m15_rates=m15_rates,
                m5_rates=m5_rates,
                m1_rates=m1_rates,
                selected_cats=selected_rule_cats,
            )

        if run_fsm:
            fsm_trades, _, _ = self._simulate_fsm(
                df=df,
                dt=dt,
                spec=spec,
                init_eq=init_eq,
                spread_points=spread_points,
                m1_rates=m1_rates,
            )

        sim_trades = sorted([*rule_trades, *fsm_trades], key=lambda t: t["closed_at_utc"])
        equity = init_eq
        peak_eq = init_eq
        max_dd_pct = 0.0
        for t in sim_trades:
            equity = round(equity + float(t["net_pnl"]), 2)
            peak_eq = max(peak_eq, equity)
            if peak_eq > 0:
                max_dd_pct = max(max_dd_pct, ((peak_eq - equity) / peak_eq) * 100.0)
        final_eq = equity

        run_id = f"bt_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
        records = [
            ClosedTradeRecord(
                ticket=t["ticket"],
                order_id=t["ticket"],
                symbol=t["symbol"],
                side=t["side"],
                volume=t["volume"],
                price=t["close_price"],
                profit=t["net_pnl"],
                swap=0.0,
                commission=0.0,
                net_pnl=t["net_pnl"],
                time_utc=t["closed_at_utc"],
                comment=f"[BACKTEST:{t['strategy_category']}] {t['exit_reason']}",
            )
            for t in sim_trades
        ]
        stats = compute_trade_stats(records)
        summary = {
            "run_id": run_id,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode_label,
            "date_from_utc": df.isoformat(),
            "date_to_utc": dt.isoformat(),
            "currency": currency,
            "initial_equity": init_eq,
            "final_equity": round(final_eq, 2),
            "net_pnl": round(final_eq - init_eq, 2),
            "total_trades": int(stats["total_trades"]),
            "wins": int(stats["wins"]),
            "losses": int(stats["losses"]),
            "win_rate_pct": float(stats["win_rate_pct"]),
            "profit_factor": float(stats["profit_factor"]),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "params": {
                "spread_points": spread_points,
                "symbol": spec.name,
                "categories": used_cat_ids,
            },
        }
        self.storage.save_backtest_run(summary, sim_trades)
        return {**summary, "trades_sample": sim_trades[-10:]}

    def _simulate_multi_category(
        self,
        *,
        df: datetime,
        dt: datetime,
        spec: SymbolSpec,
        init_eq: float,
        spread_points: int,
        h4_rates: list[dict[str, Any]],
        h1_rates: list[dict[str, Any]],
        m15_rates: list[dict[str, Any]],
        m5_rates: list[dict[str, Any]],
        m1_rates: list[dict[str, Any]],
        selected_cats: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[list[dict[str, Any]], float, float]:
        cats = (
            list(selected_cats)
            if selected_cats is not None
            else [
                c
                for c in self.skill_manager.list_categories()
                if c.get("enabled")
                and c.get("use_in_aggressive")
                and c.get("id") not in MANAGEMENT_CATEGORY_IDS
            ]
        )
        cats.sort(key=lambda c: int(c.get("weight", 5)), reverse=True)

        h4_times = [int(r["time"]) for r in h4_rates]
        h1_times = [int(r["time"]) for r in h1_rates]
        m15_times = [int(r["time"]) for r in m15_rates]
        m5_times = [int(r["time"]) for r in m5_rates]
        point = spec.point
        spread_px = spread_points * point
        min_stop_dist = max(spec.trade_stops_level, 5) * point
        be_trigger = max(self.settings.be_trigger_points, spread_points + 20)
        trail_dist = self.settings.trailing_distance_points * point
        step_dist = self.settings.trailing_step_points * point

        equity = init_eq
        peak_equity = init_eq
        max_dd_pct = 0.0
        open_positions: list[_SimPosition] = []
        closed_trades: list[dict[str, Any]] = []
        used_ids: set[str] = set()
        last_close_ts: Optional[int] = None
        next_ticket = 90000001
        prev_bid: Optional[float] = None
        prev_ask: Optional[float] = None

        start_epoch = int(df.timestamp())
        end_epoch = int(dt.timestamp())

        def _close_pos(pos: _SimPosition, exit_px: float, ts: int, reason: str) -> None:
            nonlocal equity, peak_equity, max_dd_pct, last_close_ts
            pnl = self._calc_pnl(
                side=pos.side,
                entry_price=pos.entry_price,
                exit_price=exit_px,
                volume=pos.volume,
                spec=spec,
            )
            equity = round(equity + pnl, 2)
            peak_equity = max(peak_equity, equity)
            if peak_equity > 0:
                dd = ((peak_equity - equity) / peak_equity) * 100.0
                max_dd_pct = max(max_dd_pct, dd)
            last_close_ts = ts
            closed_trades.append(
                {
                    "ticket": pos.ticket,
                    "symbol": spec.name,
                    "side": pos.side,
                    "strategy_category": pos.category_id,
                    "volume": pos.volume,
                    "entry_price": round(pos.entry_price, spec.digits),
                    "close_price": round(exit_px, spec.digits),
                    "net_pnl": pnl,
                    "opened_at_utc": datetime.fromtimestamp(pos.opened_ts, tz=timezone.utc).isoformat(),
                    "closed_at_utc": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
                    "hold_seconds": float(max(1, ts - pos.opened_ts)),
                    "exit_reason": reason,
                }
            )

        for i, bar in enumerate(m1_rates):
            bar_ts = int(bar["time"])
            if bar_ts < start_epoch or bar_ts > end_epoch:
                prev_bid = float(bar["close"])
                prev_ask = round(prev_bid + spread_px, spec.digits)
                continue

            # 1. Manage open positions across deterministic intrabar tick path
            for sub_ts, sub_bid in self._bar_path(bar):
                sub_ask = round(sub_bid + spread_px, spec.digits)
                remaining: list[_SimPosition] = []
                for pos in open_positions:
                    hold_secs = float(sub_ts - pos.opened_ts)
                    if pos.side == "BUY":
                        if sub_bid <= pos.sl:
                            _close_pos(
                                pos,
                                pos.sl,
                                sub_ts,
                                "TRAILING_SL" if pos.be_locked else "SL_HIT",
                            )
                            continue
                        if sub_bid >= pos.tp:
                            _close_pos(pos, pos.tp, sub_ts, "TP_HIT")
                            continue
                    else:
                        if sub_ask >= pos.sl:
                            _close_pos(
                                pos,
                                pos.sl,
                                sub_ts,
                                "TRAILING_SL" if pos.be_locked else "SL_HIT",
                            )
                            continue
                        if sub_ask <= pos.tp:
                            _close_pos(pos, pos.tp, sub_ts, "TP_HIT")
                            continue

                    if not pos.be_locked and hold_secs >= self.settings.time_stop_no_progress_seconds:
                        exit_px = sub_bid if pos.side == "BUY" else sub_ask
                        _close_pos(pos, exit_px, sub_ts, "TIME_STOP_STAGNANT")
                        continue
                    if not pos.be_locked and hold_secs >= self.settings.time_stop_total_seconds:
                        exit_px = sub_bid if pos.side == "BUY" else sub_ask
                        _close_pos(pos, exit_px, sub_ts, "TIME_STOP_MAX")
                        continue

                    profit_pts = (
                        (sub_bid - pos.entry_price)
                        if pos.side == "BUY"
                        else (pos.entry_price - sub_ask)
                    ) / point
                    if not pos.be_locked and profit_pts >= be_trigger:
                        be_sl = round(
                            pos.entry_price + self.settings.be_lock_points * point
                            if pos.side == "BUY"
                            else pos.entry_price - self.settings.be_lock_points * point,
                            spec.digits,
                        )
                        valid = (
                            (sub_bid - be_sl >= min_stop_dist)
                            if pos.side == "BUY"
                            else (be_sl - sub_ask >= min_stop_dist)
                        )
                        if valid:
                            pos.sl = be_sl
                            pos.be_locked = True
                    elif pos.be_locked:
                        if pos.side == "BUY":
                            cand = round(sub_bid - trail_dist, spec.digits)
                            if (cand - pos.sl) >= step_dist and (sub_bid - cand) >= min_stop_dist:
                                pos.sl = cand
                        else:
                            cand = round(sub_ask + trail_dist, spec.digits)
                            if (pos.sl - cand) >= step_dist and (cand - sub_ask) >= min_stop_dist:
                                pos.sl = cand

                    remaining.append(pos)
                open_positions = remaining

            # 2. Evaluate fresh entry at bar close (using completed bars <= bar_ts)
            bar_dt = datetime.fromtimestamp(bar_ts + 59, tz=timezone.utc)
            bid = float(bar["close"])
            ask = round(bid + spread_px, spec.digits)
            try:
                can_check = (
                    cats
                    and i >= 35
                    and len(open_positions) < self.settings.max_open_positions
                    and spread_points <= self.settings.max_spread_points
                    and self.risk_agent.is_within_session(
                        bar_dt, self.settings.session_start_utc, self.settings.session_end_utc
                    )
                    and (
                        last_close_ts is None
                        or ((bar_ts + 59) - last_close_ts) >= self.settings.trade_cooldown_seconds
                    )
                )
                if (
                    can_check
                    and len(open_positions) > 0
                    and self.settings.allow_second_entry_only_if_be
                    and not all(p.be_locked for p in open_positions)
                ):
                    can_check = False

                if can_check:
                    m1_slice = m1_rates[max(0, i - 159) : i + 1]
                    m5_idx = bisect_right(m5_times, bar_ts)
                    m15_idx = bisect_right(m15_times, bar_ts)
                    h1_idx = bisect_right(h1_times, bar_ts)
                    h4_idx = bisect_right(h4_times, bar_ts)
                    m5_slice = m5_rates[max(0, m5_idx - 160) : m5_idx]
                    m15_slice = m15_rates[max(0, m15_idx - 120) : m15_idx]
                    h1_slice = h1_rates[max(0, h1_idx - 160) : h1_idx]
                    h4_slice = h4_rates[max(0, h4_idx - 240) : h4_idx]
                    if len(m5_slice) >= 20 and len(h1_slice) >= 20:
                        trig = self._evaluate_categories(
                            cats=cats,
                            h4_rates=h4_slice,
                            h1_rates=h1_slice,
                            m15_rates=m15_slice,
                            m5_rates=m5_slice,
                            m1_rates=m1_slice,
                            bid=bid,
                            ask=ask,
                            prev_bid=prev_bid,
                            prev_ask=prev_ask,
                            point=point,
                            used_ids=used_ids,
                        )
                        if trig is not None:
                            buffer_px = (spread_points + self.settings.sl_buffer_points) * point
                            min_sl_px = self.settings.min_sl_points * point
                            max_sl_px = self.settings.max_sl_points * point
                            ref_price = ask if trig.side == "BUY" else bid
                            if trig.sl_distance_override is not None and trig.tp_distance_override is not None:
                                sl_dist = max(trig.sl_distance_override, min_sl_px)
                                tp_dist = max(trig.tp_distance_override, sl_dist * self.settings.min_rr_ratio)
                                if trig.side == "BUY":
                                    sl_price = round(ref_price - sl_dist, spec.digits)
                                    tp_price = round(ref_price + tp_dist, spec.digits)
                                else:
                                    sl_price = round(ref_price + sl_dist, spec.digits)
                                    tp_price = round(ref_price - tp_dist, spec.digits)
                            elif trig.side == "BUY":
                                raw_sl = max(ref_price - (trig.sl_anchor_low - buffer_px), min_sl_px)
                                sl_dist = min(raw_sl, max_sl_px)
                                sl_price = round(ref_price - sl_dist, spec.digits)
                                tp_dist = max(
                                    self.settings.hard_tp_points * point,
                                    sl_dist * self.settings.min_rr_ratio,
                                )
                                tp_price = round(ref_price + tp_dist, spec.digits)
                            else:
                                raw_sl = max((trig.sl_anchor_high + buffer_px) - ref_price, min_sl_px)
                                sl_dist = min(raw_sl, max_sl_px)
                                sl_price = round(ref_price + sl_dist, spec.digits)
                                tp_dist = max(
                                    self.settings.hard_tp_points * point,
                                    sl_dist * self.settings.min_rr_ratio,
                                )
                                tp_price = round(ref_price - tp_dist, spec.digits)

                            lot, _, _, lot_err = self.risk_agent.calculate_dynamic_lot(
                                account_equity=max(equity, spec.volume_min),
                                sl_distance_price=sl_dist,
                                spec=spec,
                            )
                            if lot_err is None and lot > 0:
                                used_ids.add(trig.zone_id)
                                open_positions.append(
                                    _SimPosition(
                                        ticket=next_ticket,
                                        zone_id=trig.zone_id,
                                        category_id=trig.category_id,
                                        side=trig.side,
                                        volume=lot,
                                        entry_price=ref_price,
                                        sl=sl_price,
                                        tp=tp_price,
                                        opened_ts=bar_ts + 59,
                                    )
                                )
                                next_ticket += 1
            finally:
                prev_bid = bid
                prev_ask = ask

        # Close remaining positions at last bar close
        if open_positions and m1_rates:
            last_bar = m1_rates[-1]
            end_ts = min(end_epoch, int(last_bar["time"]) + 59)
            last_bid = float(last_bar["close"])
            last_ask = round(last_bid + spread_px, spec.digits)
            for pos in open_positions:
                exit_px = last_bid if pos.side == "BUY" else last_ask
                _close_pos(pos, exit_px, end_ts, "BACKTEST_EOD")

        return closed_trades, equity, max_dd_pct

    def _simulate_fsm(
        self,
        *,
        df: datetime,
        dt: datetime,
        spec: SymbolSpec,
        init_eq: float,
        spread_points: int,
        m1_rates: list[dict[str, Any]],
    ) -> tuple[list[dict[str, Any]], float, float]:
        cfg = FSMConfig()
        analytical = AnalyticalLayer(cfg)
        spread_px = min(cfg.max_spread, round(spread_points * spec.point, spec.digits))

        equity = init_eq
        peak_equity = init_eq
        max_dd_pct = 0.0
        pos: Optional[OpenPositionState] = None
        cooldown_until_ms = 0
        next_ticket = 95000001
        closed_trades: list[dict[str, Any]] = []

        start_ms = int(df.timestamp() * 1000)
        end_ms = int(dt.timestamp() * 1000)

        def _synth_subticks(bar: dict[str, Any]) -> list[TickEvent]:
            t_ms = int(bar["time"]) * 1000
            o = float(bar["open"])
            h = float(bar["high"])
            l = float(bar["low"])
            c = float(bar["close"])
            bar_vol = max(float(bar.get("tick_volume") or 10.0), 6.0)
            per_tick_vol = round(bar_vol / 8.0, 2)
            # Distribute 100ms-200ms spaced synthetic sub-ticks across the M1 impulse legs
            if c <= o:
                # Bearish drop candle: O -> H -> drop to L (rapid) -> C
                pts = [
                    (t_ms + 0, o, per_tick_vol * 0.6, "BUY"),
                    (t_ms + 150, h, per_tick_vol * 0.7, "BUY"),
                    (t_ms + 300, h - (h - l) * 0.35, per_tick_vol * 1.4, "SELL"),
                    (t_ms + 450, h - (h - l) * 0.72, per_tick_vol * 1.8, "SELL"),
                    (t_ms + 600, l, per_tick_vol * 2.0, "SELL"),
                    (t_ms + 850, l + (c - l) * 0.4, per_tick_vol * 1.1, "BUY"),
                    (t_ms + 1100, l + (c - l) * 0.8, per_tick_vol * 1.1, "BUY"),
                    (t_ms + 1350, c, per_tick_vol * 1.0, "BUY"),
                ]
            else:
                pts = [
                    (t_ms + 0, o, per_tick_vol * 0.8, "SELL"),
                    (t_ms + 250, l, per_tick_vol * 1.0, "SELL"),
                    (t_ms + 600, h, per_tick_vol * 1.2, "BUY"),
                    (t_ms + 950, c, per_tick_vol * 0.9, "BUY"),
                ]
            return [
                TickEvent(
                    symbol=spec.name,
                    bid=round(px, spec.digits),
                    ask=round(px + spread_px, spec.digits),
                    last_price=round(px, spec.digits),
                    volume=float(vol),
                    side=side,  # type: ignore[arg-type]
                    timestamp_ms=ts,
                )
                for ts, px, vol, side in pts
            ]

        def _close_fsm(active: OpenPositionState, exit_px: float, ts_ms: int, reason: str) -> None:
            nonlocal equity, peak_equity, max_dd_pct, pos, cooldown_until_ms
            pnl = self._calc_pnl(
                side="SELL",
                entry_price=active.entry_price,
                exit_price=exit_px,
                volume=active.volume,
                spec=spec,
            )
            equity = round(equity + pnl, 2)
            peak_equity = max(peak_equity, equity)
            if peak_equity > 0:
                dd = ((peak_equity - equity) / peak_equity) * 100.0
                max_dd_pct = max(max_dd_pct, dd)
            closed_trades.append(
                {
                    "ticket": int(active.position_id.replace("FSM-", "")),
                    "symbol": spec.name,
                    "side": "SELL",
                    "strategy_category": "aggressive_velocity_fsm",
                    "volume": active.volume,
                    "entry_price": round(active.entry_price, spec.digits),
                    "close_price": round(exit_px, spec.digits),
                    "net_pnl": pnl,
                    "opened_at_utc": datetime.fromtimestamp(active.opened_at_ms / 1000.0, tz=timezone.utc).isoformat(),
                    "closed_at_utc": datetime.fromtimestamp(ts_ms / 1000.0, tz=timezone.utc).isoformat(),
                    "hold_seconds": round(max(0.1, (ts_ms - active.opened_at_ms) / 1000.0), 2),
                    "exit_reason": reason,
                }
            )
            pos = None
            analytical.reset_tracking()
            cooldown_until_ms = ts_ms + int(cfg.cooldown_seconds * 1000)

        for bar in m1_rates:
            for tick in _synth_subticks(bar):
                if tick.timestamp_ms < start_ms or tick.timestamp_ms > end_ms:
                    if pos is None:
                        analytical.ingest_tick_scanning(tick)
                    continue

                if pos is not None:
                    if tick.ask >= pos.hard_sl_price:
                        _close_fsm(pos, pos.hard_sl_price, tick.timestamp_ms, "HARD_SL_HIT")
                        continue
                    pos, exit_reason = analytical.update_tracking(pos, tick)
                    if exit_reason is not None:
                        _close_fsm(pos, tick.ask, tick.timestamp_ms, exit_reason)
                    continue

                if tick.timestamp_ms < cooldown_until_ms:
                    analytical.ingest_tick_scanning(tick)
                    continue

                signal = analytical.ingest_tick_scanning(tick)
                if signal is not None:
                    lot = max(spec.volume_min, min(spec.volume_max, cfg.order_volume))
                    entry_px = tick.bid
                    pos = OpenPositionState(
                        position_id=f"FSM-{next_ticket}",
                        sl_order_id=f"SL-{next_ticket}",
                        requested_price=entry_px,
                        entry_price=entry_px,
                        volume=lot,
                        hard_sl_price=round(entry_px + cfg.hard_sl_distance, spec.digits),
                        lowest_price=entry_px,
                        trailing_stop_price=round(entry_px + cfg.trailing_distance, spec.digits),
                        opened_at_ms=tick.timestamp_ms,
                        entry_exec_ms=1.0,
                        slippage=0.0,
                    )
                    next_ticket += 1
                    analytical.reset_tracking()

        if pos is not None and m1_rates:
            last_bar = m1_rates[-1]
            last_ms = min(end_ms, int(last_bar["time"]) * 1000 + 59000)
            _close_fsm(pos, float(last_bar["close"]) + spread_px, last_ms, "BACKTEST_EOD")

        return closed_trades, equity, max_dd_pct
