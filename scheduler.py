"""APScheduler daemon running News, SMC Sub-Second Scalper, PnL, and Meta-Brain jobs."""

from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timezone

from apscheduler.schedulers.blocking import BlockingScheduler
from apscheduler.triggers.cron import CronTrigger
from apscheduler.triggers.interval import IntervalTrigger

from config import Settings
from orchestrator import TradingOrchestrator
from scalping_engine import SMCScalpingEngine

logger = logging.getLogger("xauusd_bot.scheduler")


def start_scheduler(settings: Settings) -> None:
    """Start the blocking multi-agent trading scheduler + optional SMC sub-second engine."""
    mt5_lock = threading.RLock()
    orch = TradingOrchestrator(settings)
    orch.storage.touch_scheduler_heartbeat()
    for attempt in range(1, 4):
        try:
            with mt5_lock:
                orch.ensure_mt5_connected()
            break
        except Exception as exc:
            logger.warning(
                "Koneksi awal MT5 saat start scheduler belum siap (percobaan %d/3): %s",
                attempt,
                exc,
            )
            if attempt < 3:
                time.sleep(2.0)

    hour_str, minute_str = settings.meta_brain_daily_utc.split(":")
    brain_hour = int(hour_str)
    brain_minute = int(minute_str)

    scheduler = BlockingScheduler(timezone=timezone.utc)

    # 1. Research News Agent (every 30 minutes + immediately on startup)
    scheduler.add_job(
        _safe_wrap("news_research", orch.run_news_research),
        trigger=IntervalTrigger(minutes=settings.news_interval_minutes),
        id="news_research_job",
        next_run_time=datetime.now(timezone.utc),
        max_instances=1,
        coalesce=True,
    )

    # 2. PnL Monitor Agent (every 5 minutes, thread-safe with mt5_lock)
    def _locked_pnl() -> None:
        with mt5_lock:
            orch.run_pnl_monitor()

    scheduler.add_job(
        _safe_wrap("pnl_monitor", _locked_pnl),
        trigger=IntervalTrigger(minutes=settings.pnl_monitor_minutes),
        id="pnl_monitor_job",
        next_run_time=datetime.now(timezone.utc),
        max_instances=1,
        coalesce=True,
    )

    # 3. Meta-Brain Skill Developer Agent (daily after NY close)
    def _locked_brain() -> None:
        with mt5_lock:
            orch.run_meta_brain()

    scheduler.add_job(
        _safe_wrap("meta_brain", _locked_brain),
        trigger=CronTrigger(hour=brain_hour, minute=brain_minute, timezone=timezone.utc),
        id="meta_brain_job",
        max_instances=1,
        coalesce=True,
    )

    # 3b. Autonomous Development Self-Learning (every 60 minutes)
    scheduler.add_job(
        _safe_wrap("self_learning", lambda: orch.run_self_learning(auto_apply=True)),
        trigger=IntervalTrigger(minutes=60),
        id="self_learning_job",
        max_instances=1,
        coalesce=True,
    )

    # 4. Dual-Mode Entry Architecture:
    #    - AGGRESSIVE: SMC Sub-Second Tick Engine executes directly without waiting for LLM Analyst
    #    - CONSERVATIVE: M1 Cron runs MarketAnalystAgent (Gemini) + MoneyManagementAgent curation
    stop_event = threading.Event()
    scalper_thread: threading.Thread | None = None

    def _locked_sync_account() -> Settings | None:
        with mt5_lock:
            if orch.sync_active_account(reconnect=True):
                return orch.settings
        return None

    if settings.smc_scalping_enabled:
        scalper = SMCScalpingEngine(
            settings=orch.settings,
            mt5_bridge=orch.mt5,
            storage=orch.storage,
            risk_agent=orch.risk_agent,
            mt5_lock=mt5_lock,
            on_account_sync=_locked_sync_account,
        )
        scalper_thread = threading.Thread(
            target=scalper.run_loop,
            args=(stop_event,),
            name="smc-subsecond-scalper",
            daemon=True,
        )
        scalper_thread.start()

    if settings.cycle_interval_seconds == 60:
        cycle_trigger = CronTrigger(second="3", timezone=timezone.utc)
    else:
        cycle_trigger = IntervalTrigger(seconds=settings.cycle_interval_seconds)

    def _conservative_cycle() -> None:
        orch.storage.touch_scheduler_heartbeat()
        mode = orch.storage.get_trading_mode(settings.default_trading_mode)
        if mode != "CONSERVATIVE" and settings.smc_scalping_enabled:
            return
        with mt5_lock:
            orch.run_trading_cycle()

    orch.storage.touch_scheduler_heartbeat()
    scheduler.add_job(
        _safe_wrap("heartbeat", orch.storage.touch_scheduler_heartbeat),
        trigger=IntervalTrigger(seconds=30),
        id="scheduler_heartbeat_job",
        max_instances=1,
        coalesce=True,
    )
    scheduler.add_job(
        _safe_wrap("trading_cycle", _conservative_cycle),
        trigger=cycle_trigger,
        id="trading_cycle_job",
        max_instances=1,
        coalesce=True,
    )

    active_mode = orch.storage.get_trading_mode(settings.default_trading_mode)
    sym_label = orch.mt5._resolved_symbol or orch.settings.mt5_symbol
    logger.info(
        "Scheduler aktif! Symbol=%s | Mode=%s | SMC_Scalping=%s | DRY_RUN=%s | DEMO_ONLY=%s | News=%sm | MetaBrain=%s UTC",
        sym_label,
        active_mode,
        settings.smc_scalping_enabled,
        settings.dry_run,
        settings.demo_only,
        settings.news_interval_minutes,
        settings.meta_brain_daily_utc,
    )
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        logger.info("Menghentikan scheduler, SMC scalper & menutup koneksi MT5...")
    finally:
        stop_event.set()
        if scalper_thread is not None:
            scalper_thread.join(timeout=3.0)
        with mt5_lock:
            orch.mt5.shutdown()


def _safe_wrap(name: str, fn):
    def _runner() -> None:
        try:
            fn()
        except Exception:
            logger.exception("Error pada scheduled job '%s'", name)

    return _runner
