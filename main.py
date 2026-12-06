"""CLI entrypoint for the XAUUSD Multi-Agent MetaTrader 5 Trading Bot."""

from __future__ import annotations

import argparse
import json
import logging
import sys

from config import Settings
from orchestrator import TradingOrchestrator
from scheduler import start_scheduler


def _setup_logging(settings: Settings) -> None:
    settings.ensure_dirs()
    log_file = settings.data_dir / "bot.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="XAUUSD Multi-Agent Trading Bot (MetaTrader 5 + Gemini API)"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("check-mt5", help="Cek koneksi MT5, akun Demo, symbol XAUUSD, dan candle H1/M5/M1.")
    sub.add_parser("smc-check", help="Cek struktur SMC (H1/M5 BOS/CHoCH & M1 OB+FVG POI) saat ini.")
    run_once_p = sub.add_parser("run-once", help="Jalankan 1 siklus lengkap multi-agent sekarang.")
    run_once_p.add_argument(
        "--bypass-prefilter",
        action="store_true",
        help="Tetap panggil Market Analyst walau di luar sesi / ada prefilter.",
    )
    sub.add_parser("pnl-report", help="Hitung & tampilkan laporan PnL dan metrik performa.")
    sub.add_parser("news-check", help="Jalankan Research News Agent (Gemini + Google Search).")
    sub.add_parser("evolve-skill", help="Jalankan Meta-Brain Agent untuk membuat proposal skill baru.")
    promote_p = sub.add_parser("promote-skill", help="Aktifkan proposal skill yang sudah direview.")
    promote_p.add_argument("proposal_id", help="ID proposal, misal: skill_20261204_220500")
    sub.add_parser("run-scheduler", help="Jalankan bot secara terjadwal (daemon).")
    web_p = sub.add_parser("web-dashboard", help="Jalankan server web monitoring lokal/VPS.")
    web_p.add_argument("--host", default=None, help="Override WEB_HOST (default 127.0.0.1)")
    web_p.add_argument("--port", type=int, default=None, help="Override WEB_PORT (default 8000)")
    fsm_p = sub.add_parser(
        "run-fsm",
        help="Jalankan bot 5-State Aggressive Take Order FSM via WebSocket tick stream.",
    )
    fsm_p.add_argument(
        "--backend",
        choices=["mt5", "paper"],
        default=None,
        help="Override FSM_EXECUTION_BACKEND (mt5 atau paper).",
    )
    bt_p = sub.add_parser("backtest", help="Jalankan backtest historis pada candle MT5.")
    bt_p.add_argument("--days", type=int, default=2, help="Jumlah hari ke belakang (default 2).")
    bt_p.add_argument("--date-from", default=None, help="Tanggal mulai YYYY-MM-DD (zona akun).")
    bt_p.add_argument("--date-to", default=None, help="Tanggal akhir YYYY-MM-DD (zona akun).")
    bt_p.add_argument(
        "--mode",
        choices=["multi_category", "fsm", "selected", "all"],
        default="multi_category",
        help="Engine backtest: multi_category, fsm, selected, atau all.",
    )
    bt_p.add_argument(
        "--skills",
        default=None,
        help="Daftar ID skill dipisah koma (misal: strict_execution_rules atau smc,snr atau all).",
    )
    bt_p.add_argument("--spread-points", type=int, default=36, help="Spread simulasi dalam points (default 36).")

    args = parser.parse_args()
    settings = Settings()
    _setup_logging(settings)

    if args.command == "run-scheduler":
        start_scheduler(settings)
        return

    if args.command == "web-dashboard":
        import uvicorn
        from web_app import create_app

        host = args.host or settings.web_host
        port = args.port or settings.web_port
        uvicorn.run(create_app(settings), host=host, port=port, log_level="info")
        return

    if args.command == "run-fsm":
        import asyncio
        from aggressive_fsm.analytical import AnalyticalLayer
        from aggressive_fsm.bot import AggressiveScalpingFSM
        from aggressive_fsm.config import FSMConfig
        from aggressive_fsm.execution import MT5ExecutionAdapter, PaperExecutionAdapter
        from aggressive_fsm.ws_client import TickWebSocketClient
        from storage import BotStorage

        fsm_cfg = FSMConfig()
        backend = args.backend or fsm_cfg.execution_backend
        storage = BotStorage(settings.db_path)
        analytical = AnalyticalLayer(fsm_cfg)
        executor = (
            PaperExecutionAdapter(fsm_cfg)
            if backend == "paper"
            else MT5ExecutionAdapter(fsm_cfg, settings)
        )
        fsm = AggressiveScalpingFSM(
            fsm_cfg,
            analytical,
            executor,
            on_state_change=storage.save_fsm_state,
        )
        storage.save_fsm_state(fsm.snapshot())
        ws_client = TickWebSocketClient(fsm_cfg)

        async def _runner() -> None:
            stop_evt = asyncio.Event()
            try:
                await ws_client.stream(fsm.handle_tick, stop_evt)
            finally:
                stop_evt.set()
                if isinstance(executor, MT5ExecutionAdapter):
                    executor.shutdown()

        try:
            asyncio.run(_runner())
        except KeyboardInterrupt:
            pass
        return

    orch = TradingOrchestrator(settings)
    try:
        if args.command == "check-mt5":
            orch.ensure_mt5_connected()
            acc = orch.mt5.get_account_info()
            snap = orch.mt5.get_market_snapshot()
            print(json.dumps({"account": acc, "market": snap.model_dump()}, indent=2))

        elif args.command == "smc-check":
            from datetime import datetime, timezone
            from scalping_engine import SMCScalpingEngine

            orch.ensure_mt5_connected()
            scalper = SMCScalpingEngine(settings, orch.mt5, orch.storage, orch.risk_agent)
            scalper.refresh_smc_context(datetime.now(timezone.utc), force=True)
            print(json.dumps(orch.storage.get_smc_state(), indent=2))

        elif args.command == "run-once":
            res = orch.run_trading_cycle(bypass_prefilter=args.bypass_prefilter)
            print(json.dumps(res, indent=2))

        elif args.command == "pnl-report":
            snap = orch.run_pnl_monitor()
            print(json.dumps(snap.model_dump(), indent=2))

        elif args.command == "news-check":
            assessment = orch.run_news_research()
            print(json.dumps(assessment.model_dump(), indent=2))

        elif args.command == "evolve-skill":
            res = orch.run_meta_brain()
            print(json.dumps(res, indent=2))

        elif args.command == "promote-skill":
            path = orch.promote_skill(args.proposal_id)
            print(f"Skill aktif berhasil diperbarui: {path}")

        elif args.command == "backtest":
            from datetime import datetime, timedelta, timezone
            from backtester import HistoricalBacktester

            tz_local = timezone(timedelta(hours=settings.account_tz_offset_hours))
            if args.date_from and args.date_to:
                dt_from = datetime.strptime(args.date_from, "%Y-%m-%d").replace(
                    tzinfo=tz_local
                ).astimezone(timezone.utc)
                dt_to = (
                    datetime.strptime(args.date_to, "%Y-%m-%d")
                    .replace(hour=23, minute=59, second=59, tzinfo=tz_local)
                    .astimezone(timezone.utc)
                )
            else:
                dt_to = datetime.now(timezone.utc)
                dt_from = dt_to - timedelta(days=args.days)

            orch.ensure_mt5_connected()
            bt = HistoricalBacktester(settings, orch.storage)
            cats = (
                [s.strip() for s in args.skills.split(",") if s.strip()]
                if args.skills
                else None
            )
            res = bt.run(
                date_from_utc=dt_from,
                date_to_utc=dt_to,
                mode=args.mode,
                categories=cats,
                spread_points=args.spread_points,
                bridge=orch.mt5,
            )
            print(json.dumps(res, indent=2))
    finally:
        orch.mt5.shutdown()


if __name__ == "__main__":
    main()
