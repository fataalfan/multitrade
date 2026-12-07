"""Multi-Agent Roster, Live Activity Monitor, and Interactive Chat Hub."""

from __future__ import annotations

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Any, Optional

from agents.master_agent import merge_master_settings
from agents.meta_brain_agent import MetaBrainAgent
from agents.risk_agent import MoneyManagementAgent
from config import Settings
from cost_governor import CostGovernor
from gemini_client import GeminiStructuredClient, llm_agent
from skill_manager import MANAGEMENT_CATEGORY_IDS, SkillManager
from storage import BotStorage

logger = logging.getLogger("xauusd_bot.agent_hub")

CONVERSATION_GUIDELINES = (
    "\n\nAturan Komunikasi 2 Arah:\n"
    "1. Jawab langsung maksud/pertanyaan user terlebih dahulu secara natural dan interaktif dalam Bahasa Indonesia.\n"
    "2. Ingat dan lanjutkan konteks percakapan sebelumnya; jangan mengulang template laporan yang sama di setiap balasan.\n"
    "3. Gunakan HANYA data dari KONTEKS LIVE AGENT (jangan mengarang harga, posisi, atau order yang tidak ada di data).\n"
    "4. Jika user bertanya kenapa belum ada order / kenapa status WAIT / kenapa mode agresif tidak jalan, "
    "jelaskan secara jujur dan spesifik berdasarkan `readiness_blockers`, `aggressive_diagnostics`, `skills_summary`, dan `recent_cycles`.\n"
    "5. Jika pertanyaan user masih ambigu atau ada beberapa opsi tindakan, ajukan pertanyaan klarifikasi singkat di akhir jawaban."
)


AGENT_PROFILES: dict[str, dict[str, str]] = {
    "master_agent": {
        "id": "master_agent",
        "name": "Master Agent (CEO)",
        "role": "Pemimpin Tim Agent: Gerbang Keputusan Akhir Entry & Supervisor Posisi Terbuka",
        "icon": "👑",
        "default_task": (
            "Menggabungkan berita makro/mikro, bias multi-timeframe, konsensus seluruh skill, spread "
            "dan performa terbaru untuk menyetujui, mengecilkan lot, atau memveto entry; serta mengubah "
            "keputusan trade saat market tidak sesuai ekspektasi."
        ),
        "system_prompt": (
            "Anda adalah Master Agent (CEO) dari tim agent trading XAUUSD. Anda berperan sebagai mitra diskusi 2 arah "
            "untuk membantu user memahami keputusan entry (APPROVE/REDUCE/VETO), supervisi posisi (HOLD/TIGHTEN/CLOSE), "
            "blocker sistem, dan pengaturan mode agresif/konservatif berdasarkan data live." + CONVERSATION_GUIDELINES
        ),
    },
    "news_research": {
        "id": "news_research",
        "name": "Research News Agent",
        "role": "Analis Berita Makro & Kalender Ekonomi USD/XAUUSD",
        "icon": "📰",
        "default_task": "Memantau kalender ekonomi USD, Fed, inflasi, dan sentimen geopolitik emas.",
        "system_prompt": (
            "Anda adalah Research News Agent untuk bot trading XAUUSD. Berkomunikasilah secara interaktif 2 arah "
            "dalam Bahasa Indonesia berbasis data LIVE NewsAssessment terbaru, jadwal rilis makro, dan risiko blackout."
            + CONVERSATION_GUIDELINES
        ),
    },
    "technical_analyst": {
        "id": "technical_analyst",
        "name": "Technical Analyst Agent",
        "role": "Analis Multi-Timeframe (H4/H1/M15/M5/M1), Bias Market & Skill Teori",
        "icon": "📈",
        "default_task": "Menganalisis bias market H4/H1/M5/M1, struktur SMC (BOS/CHoCH), OB, FVG, SNR & Strict Rules.",
        "system_prompt": (
            "Anda adalah Technical Analyst Agent untuk XAUUSD. Berkomunikasilah secara interaktif 2 arah dalam Bahasa Indonesia "
            "berdasarkan data market LIVE, bias H4/H1/M5/M1, zona OB/FVG/POI aktif, skill teknikal yang ON/OFF, "
            "serta diagnosa mode Agresif & recent_cycles." + CONVERSATION_GUIDELINES
        ),
    },
    "execution_risk": {
        "id": "execution_risk",
        "name": "Execution & Risk Agent",
        "role": "Eksekutor Order MT5, Dynamic Lot, Spread Guard & Proteksi Posisi",
        "icon": "⚡",
        "default_task": "Mengawal spread guard, lot dinamis berbasis equity, Auto-BE+, Trailing SL & kill-switch drawdown.",
        "system_prompt": (
            "Anda adalah Execution & Risk Management Agent untuk bot trading MT5 XAUUSD. Berkomunikasilah secara interaktif 2 arah "
            "dalam Bahasa Indonesia secara disiplin berdasarkan posisi terbuka, spread, drawdown harian, aturan guardrail, "
            "alasan WAIT/REJECTED di recent_cycles, dan status eksekusi aktual." + CONVERSATION_GUIDELINES
        ),
    },
    "development": {
        "id": "development",
        "name": "Development & Self-Learning Agent",
        "role": "Riset Order Lampau, Deteksi OB Trap/SL Sweep & Adaptasi Mandiri ke Skill",
        "icon": "🧬",
        "default_task": "Meriset histori order tereksekusi & belajar mandiri dari kegagalan (seperti OB fakeout / SL sweep) untuk diadaptasikan ke skill.",
        "system_prompt": (
            "Anda adalah Development & Quantitative Self-Learning Agent. Berkomunikasilah secara interaktif 2 arah dalam Bahasa Indonesia "
            "untuk membantu user meriset histori order, mengevaluasi performa skill, mendeteksi jebakan market (OB fakeout/SL sweep), "
            "dan menyesuaikan aturan skill secara aman." + CONVERSATION_GUIDELINES
        ),
    },
}


def get_agents_roster(
    settings: Settings,
    storage: BotStorage,
    mt5_live: dict[str, Any],
    scheduler_online: bool,
) -> list[dict[str, Any]]:
    """Build real-time status cards for all 4 specialized agents."""
    statuses = storage.get_all_agent_statuses()
    paused = storage.is_bot_paused()
    mode = storage.get_trading_mode(settings.default_trading_mode)
    latest_news = storage.get_latest_news()
    smc = storage.get_smc_state() or {}
    eff = storage.get_effectiveness_metrics(limit=20)
    lessons = storage.list_agent_lessons(limit=20)
    open_pos = mt5_live.get("open_positions") or []

    roster: list[dict[str, Any]] = []
    master_cfg = merge_master_settings(storage.get_master_settings_raw())
    master_active = bool(master_cfg["enabled"]) and bool(
        (master_cfg["modes"].get(mode) or {}).get("enabled")
    )
    decisions = storage.get_master_decisions(limit=1)
    gov_status = CostGovernor(storage, settings.account_tz_offset_hours).status()
    per_agent_usage = (gov_status.get("usage") or {}).get("per_agent") or {}
    for aid, prof in AGENT_PROFILES.items():
        st = statuses.get(aid) or {}
        if aid == "master_agent" and not master_active:
            live_status = "OFF"
        elif paused and aid in ("technical_analyst", "execution_risk"):
            live_status = "PAUSED"
        elif st.get("status"):
            live_status = str(st["status"])
        elif scheduler_online:
            live_status = "ACTIVE"
        else:
            live_status = "STANDBY"

        task = str(st.get("current_task") or prof["default_task"])
        last_out = str(st.get("last_output") or "")

        if aid == "master_agent":
            if not master_cfg["enabled"]:
                task = "Master Agent dimatikan (switch global OFF). Entry & posisi berjalan tanpa supervisi CEO."
            elif not master_active:
                task = f"Master Agent OFF untuk mode {mode}. Nyalakan profil {mode} untuk mengaktifkannya."
            else:
                task = f"Mode {mode} · mengawasi entry baru & posisi terbuka ({len(open_pos)} posisi)"
            if not last_out and decisions:
                last_out = f"{decisions[0].get('action')}: {decisions[0].get('detail', '')}"[:180]
            if not last_out:
                last_out = "Belum ada keputusan. Menunggu sinyal entry berikutnya."
        elif aid == "news_research" and latest_news:
            if not last_out:
                last_out = (
                    f"Risk: {latest_news.risk_level} | Macro Bias: {latest_news.macro_bias} | "
                    f"{latest_news.sources_summary[:120]}"
                )
        elif aid == "technical_analyst":
            if smc:
                task = (
                    f"Mode {mode} · Memindai H1={smc.get('h1_bias','-')} / M5={smc.get('m5_bias','-')} "
                    f"| POI aktif: {smc.get('active_pois_count', 0)}"
                )
                if not last_out:
                    cats = ", ".join(smc.get("aggressive_categories") or [])
                    last_out = f"Kategori aktif: {cats or '-'}"
        elif aid == "execution_risk":
            task = (
                f"Mode {mode} · Mengawal {len(open_pos)} posisi aktif | "
                f"Risk {settings.risk_per_trade_pct}% | Max Spread {settings.max_spread_points} pts"
            )
            if not last_out:
                last_out = (
                    f"Closed scalp: {eff.get('closed_count', 0)} | "
                    f"WR {eff.get('win_rate_pct', 0)}% | Auto-BE+{settings.be_trigger_points} pts"
                )
        elif aid == "development":
            if not last_out:
                last_out = (
                    f"{len(lessons)} pelajaran tersimpan & siap diadaptasikan ke skill "
                    f"(terakhir audit {eff.get('closed_count', 0)} trade)."
                )

        agent_u = per_agent_usage.get(aid) or {"calls": 0, "input_tokens": 0, "output_tokens": 0, "cost_usd": 0.0}
        latest_rep = storage.get_agent_reports(agent_id=aid, limit=1)
        item: dict[str, Any] = {
            "id": aid,
            "name": prof["name"],
            "role": prof["role"],
            "icon": prof["icon"],
            "status": live_status,
            "current_task": task,
            "last_output": last_out,
            "updated_at_utc": st.get("updated_at_utc"),
            "usage_today": agent_u,
            "latest_report": latest_rep[0] if latest_rep else None,
        }
        if aid == "master_agent":
            item["master"] = {
                "enabled": bool(master_cfg["enabled"]),
                "active_for_mode": master_active,
                "mode": mode,
                "mode_enabled": {
                    k: bool(v.get("enabled")) for k, v in master_cfg["modes"].items()
                },
            }
        roster.append(item)
    return roster


def _compute_readiness_blockers(
    settings: Settings,
    storage: BotStorage,
    mt5_live: dict[str, Any],
    scheduler_online: Optional[bool],
    skills: list[dict[str, Any]],
) -> list[str]:
    blockers: list[str] = []
    now_utc = datetime.now(timezone.utc)
    if scheduler_online is False:
        blockers.append("Scheduler belum aktif / offline.")
    if settings.dry_run:
        blockers.append("DRY_RUN=true (simulasi saja, order tidak dikirim ke MT5).")
    if storage.is_bot_paused():
        blockers.append("Bot sedang di-PAUSE.")
    if not MoneyManagementAgent.is_within_session(
        now_utc, settings.session_start_utc, settings.session_end_utc
    ):
        blockers.append(
            f"Di luar jam sesi trading ({settings.session_start_utc:02d}:00-{settings.session_end_utc:02d}:00 UTC, sekarang {now_utc.strftime('%H:%M UTC')})."
        )
    if not mt5_live.get("connected"):
        blockers.append(f"MT5 belum terhubung ({mt5_live.get('error') or 'offline'}).")
    else:
        acc = mt5_live.get("account") or {}
        if acc.get("algo_trading_enabled") is False:
            blockers.append("Tombol 'Algo Trading' di MT5 belum aktif.")
        mkt = mt5_live.get("market") or {}
        sp = mkt.get("spread_points")
        if sp is not None and int(sp) > settings.max_spread_points:
            blockers.append(f"Spread saat ini {sp} pts > batas {settings.max_spread_points} pts.")
    mode = storage.get_trading_mode(settings.default_trading_mode)
    if mode == "AGGRESSIVE":
        excluded = MANAGEMENT_CATEGORY_IDS | {"aggressive_velocity_fsm"}
        agg_entry = [
            c for c in skills
            if c.get("enabled") and c.get("use_in_aggressive") and c.get("id") not in excluded
        ]
        if not agg_entry:
            blockers.append("Mode AGRESIF tidak punya skill entry aktif (semua skill entry OFF).")
        elif [c.get("id") for c in agg_entry] == ["strict_execution_rules"]:
            blockers.append(
                "Mode AGRESIF hanya mengaktifkan STRICT EXECUTION RULES (butuh H4+H1+M15); skill cepat M1/M5 (SMC/SNR/PA/EMA/RBR) sedang OFF."
            )
    return blockers


def _summarize_recent_cycles(storage: BotStorage, limit: int = 8) -> list[dict[str, Any]]:
    rows = storage.get_recent_cycles(limit=limit)
    out: list[dict[str, Any]] = []
    for c in rows:
        out.append(
            {
                "timestamp_utc": c.get("timestamp_utc"),
                "action": c.get("action"),
                "status": c.get("status_label"),
                "setup": c.get("setup_name"),
                "order_reason": c.get("order_reason"),
                "risk_reason": c.get("risk_reason"),
                "executed": c.get("executed"),
            }
        )
    return out


def _build_agent_context(
    agent_id: str,
    settings: Settings,
    storage: BotStorage,
    mt5_live: dict[str, Any],
    scheduler_online: Optional[bool] = None,
) -> dict[str, Any]:
    skill_mgr = SkillManager(settings)
    skills = skill_mgr.list_categories()
    smc_state = storage.get_smc_state() or {}
    now_utc = datetime.now(timezone.utc)
    blockers = _compute_readiness_blockers(settings, storage, mt5_live, scheduler_online, skills)

    base: dict[str, Any] = {
        "symbol": settings.mt5_symbol,
        "trading_mode": storage.get_trading_mode(settings.default_trading_mode),
        "paused": storage.is_bot_paused(),
        "scheduler_online": scheduler_online,
        "mt5_connected": bool(mt5_live.get("connected")),
        "mt5_error": mt5_live.get("error"),
        "readiness_blockers": blockers,
        "daily_trade_log_stats": storage.get_daily_cycle_stats(
            tz_offset_hours=settings.account_tz_offset_hours, now_utc=now_utc
        ),
        "aggressive_diagnostics": {
            "wait_reason": smc_state.get("aggressive_wait_reason"),
            "wait_category": smc_state.get("aggressive_wait_category"),
            "wait_updated_at_utc": smc_state.get("aggressive_wait_updated_at_utc"),
            "active_aggressive_skills": [
                c["id"]
                for c in skills
                if c.get("enabled")
                and c.get("use_in_aggressive")
                and c.get("id") not in (MANAGEMENT_CATEGORY_IDS | {"aggressive_velocity_fsm"})
            ],
            "disabled_skills": [c["id"] for c in skills if not c.get("enabled")],
        },
        "recent_cycles": _summarize_recent_cycles(storage, limit=8),
        "now_utc": now_utc.isoformat(),
    }
    if agent_id == "master_agent":
        base["master_settings"] = merge_master_settings(storage.get_master_settings_raw())
        base["recent_decisions"] = storage.get_master_decisions(limit=10)
        base["latest_news"] = (storage.get_latest_news().model_dump() if storage.get_latest_news() else None)
        base["smc_state"] = smc_state
        base["open_positions"] = mt5_live.get("open_positions")
        base["effectiveness"] = storage.get_effectiveness_metrics(limit=10)
        base["skills"] = [
            {"id": c["id"], "name": c["name"], "enabled": c["enabled"], "use_in_aggressive": c.get("use_in_aggressive"), "weight": c["weight"]}
            for c in skills
        ]
    elif agent_id == "news_research":
        news = storage.get_latest_news()
        base["latest_news"] = news.model_dump() if news else None
    elif agent_id == "technical_analyst":
        base["market"] = mt5_live.get("market")
        base["smc_state"] = smc_state
        base["skills"] = [
            {"id": c["id"], "name": c["name"], "enabled": c["enabled"], "use_in_aggressive": c.get("use_in_aggressive"), "weight": c["weight"]}
            for c in skills
        ]
    elif agent_id == "execution_risk":
        base["account"] = mt5_live.get("account")
        base["open_positions"] = mt5_live.get("open_positions")
        base["live_pnl"] = mt5_live.get("live_pnl")
        base["guardrails"] = {
            "risk_per_trade_pct": settings.risk_per_trade_pct,
            "max_daily_loss_pct": settings.max_daily_loss_pct,
            "max_spread_points": settings.max_spread_points,
            "be_trigger_points": settings.be_trigger_points,
            "trailing_distance_points": settings.trailing_distance_points,
            "dry_run": settings.dry_run,
            "demo_only": settings.demo_only,
            "session_start_utc": settings.session_start_utc,
            "session_end_utc": settings.session_end_utc,
        }
        base["effectiveness"] = storage.get_effectiveness_metrics(limit=10)
    elif agent_id == "development":
        base["skill_performance"] = storage.get_skill_performance(settings.account_tz_offset_hours)
        base["effectiveness"] = storage.get_effectiveness_metrics(limit=15)
        base["lessons"] = storage.list_agent_lessons(limit=15)
        base["proposals"] = storage.list_skill_proposals(limit=5)
        base["skills"] = [
            {"id": c["id"], "name": c["name"], "enabled": c["enabled"], "use_in_aggressive": c.get("use_in_aggressive"), "params": c.get("params")}
            for c in skills
        ]
    return base


def _fallback_agent_reply(
    agent_id: str,
    user_message: str,
    ctx: dict[str, Any],
    action_note: str = "",
    llm_error: Optional[str] = None,
) -> str:
    prefix = f"{action_note}\n\n" if action_note else ""
    low = user_message.lower().strip()
    mode = str(ctx.get("trading_mode") or "AGGRESSIVE")
    blockers: list[str] = list(ctx.get("readiness_blockers") or [])
    diag = ctx.get("aggressive_diagnostics") or {}
    recent_cycles = ctx.get("recent_cycles") or []
    daily = ctx.get("daily_trade_log_stats") or {}

    asks_why_no_order = any(
        kw in low
        for kw in (
            "kenapa", "mengapa", "tidak ada order", "belum order", "gak ada order",
            "ga ada order", "tidak eksekusi", "wait", "stuck", "macet", "alasan", "agresif",
        )
    )
    is_greeting = any(
        low == g or low.startswith(g + " ") or low.startswith(g + ",")
        for g in ("halo", "hai", "hi", "hello", "pagi", "siang", "sore", "malam", "tes", "test", "p")
    )

    if asks_why_no_order:
        reasons: list[str] = []
        if blockers:
            reasons.extend(f"- {b}" for b in blockers)
        if diag.get("wait_reason"):
            reasons.append(f"- Diagnosa Mode Agresif: {diag['wait_reason']}")
        if recent_cycles:
            top = recent_cycles[0]
            reasons.append(
                f"- Siklus terakhir ({top.get('action')} / {top.get('status')}): {top.get('order_reason') or top.get('risk_reason') or '-'}"
            )
        if not reasons:
            reasons.append("- Belum ada setup dari skill aktif yang memenuhi syarat entry saat ini.")
        agent_label = AGENT_PROFILES[agent_id]["name"]
        note_llm = f"\n\n*(Catatan: AI LLM sedang fallback lokal: {llm_error})*" if llm_error else ""
        return (
            f"{prefix}[{agent_label}]\n"
            f"Menjawab pertanyaan Anda soal kenapa belum ada order / muncul status WAIT di mode {mode}:\n"
            + "\n".join(reasons)
            + f"\n\nRingkasan log hari ini ({daily.get('date', '-')}): {daily.get('total_cycles', 0)} siklus "
            f"({daily.get('executed_count', 0)} eksekusi, {daily.get('wait_count', 0)} wait). "
            "Jika ingin saya cek bagian tertentu (skill, spread, atau sesi), beri tahu saja."
            + note_llm
        )

    if is_greeting and agent_id != "master_agent":
        agent_label = AGENT_PROFILES[agent_id]["name"]
        note_llm = f" (Mode fallback lokal: {llm_error})" if llm_error else ""
        return (
            f"{prefix}Halo! Saya {agent_label}.{note_llm}\n"
            f"Saat ini bot berjalan di mode {mode} (Scheduler: {'ONLINE' if ctx.get('scheduler_online') else 'OFFLINE'}, "
            f"MT5: {'Terhubung' if ctx.get('mt5_connected') else 'Offline'}). "
            "Silakan tanya langsung apa yang ingin Anda cek—misalnya kondisi market, alasan WAIT/tidak ada order, "
            "posisi aktif, atau penyesuaian skill."
        )

    if agent_id == "master_agent":
        cfg = ctx.get("master_settings") or {}
        mprof = (cfg.get("modes") or {}).get(mode, {})
        decisions = ctx.get("recent_decisions") or []
        lines = [
            f"{prefix}[Master Agent (CEO)]",
            f"Switch global: {'ON' if cfg.get('enabled') else 'OFF'} | Profil {mode}: "
            f"{'ON' if mprof.get('enabled') else 'OFF'} | LLM: {'ON' if mprof.get('use_llm') else 'OFF'}",
        ]
        if blockers:
            lines.append("Blocker aktif: " + " ; ".join(blockers))
        if decisions:
            top = decisions[0]
            lines.append(f"Keputusan terakhir ({top.get('kind')}): {top.get('action')} - {top.get('detail')}")
        else:
            lines.append("Belum ada keputusan tercatat.")
        return "\n".join(lines)
    if agent_id == "news_research":
        n = ctx.get("latest_news")
        if n:
            return (
                f"{prefix}[Research News Agent - Data Lokal]\n"
                f"Risk Level: {n.get('risk_level')} | Macro Bias: {n.get('macro_bias')} | "
                f"Block Trade: {n.get('block_new_trades')}\n"
                f"Ringkasan: {n.get('sources_summary')}"
            )
        return f"{prefix}Belum ada cache berita terbaru. Klik tombol Refresh News untuk memindai kalender ekonomi USD/XAUUSD."
    if agent_id == "technical_analyst":
        m = ctx.get("market") or {}
        smc = ctx.get("smc_state") or {}
        active_agg = ", ".join(diag.get("active_aggressive_skills") or []) or "TIDAK ADA"
        wait_r = diag.get("wait_reason") or "-"
        return (
            f"{prefix}[Technical Analyst Agent - Data Live]\n"
            f"Quote: Bid {m.get('bid', '-')} / Ask {m.get('ask', '-')} (Spread {m.get('spread_points', '-')} pts)\n"
            f"Trend: H4={m.get('h4_trend', '-')} | H1={m.get('h1_trend', smc.get('h1_bias', '-'))} | "
            f"M15={m.get('m15_trend', '-')} | M5={m.get('m5_trend', smc.get('m5_bias', '-'))} | M1={m.get('m1_trend', '-')}\n"
            f"Skill Agresif Aktif: {active_agg} | POI SMC: {smc.get('active_pois_count', 0)} zona.\n"
            f"Status Analisa: {wait_r}"
        )
    if agent_id == "execution_risk":
        acc = ctx.get("account") or {}
        g = ctx.get("guardrails") or {}
        opens = ctx.get("open_positions") or []
        blocker_line = f"\nBlocker: {' ; '.join(blockers)}" if blockers else ""
        return (
            f"{prefix}[Execution & Risk Agent - Status Aktif]\n"
            f"Mode: {mode} | Paused: {ctx.get('paused')} | Posisi Terbuka: {len(opens)}\n"
            f"Equity: {acc.get('equity', '-')} {acc.get('currency', '')} | Risk/Trade: {g.get('risk_per_trade_pct')}% | "
            f"Max Spread: {g.get('max_spread_points')} pts | Auto-BE+: +{g.get('be_trigger_points')} pts."
            f"{blocker_line}"
        )
    # development
    lessons = ctx.get("lessons") or []
    perf = ctx.get("skill_performance") or {}
    lines = [
        f"{prefix}[Development & Self-Learning Agent]",
        f"Total pelajaran tersimpan: {len(lessons)} | Skill terpantau: {len(perf)}",
    ]
    if lessons:
        top = lessons[0]
        lines.append(f"Pelajaran terakhir: [{top.get('target_skill_id')}] {top.get('title')} -> {top.get('rule_adjustment')}")
    return "\n".join(lines)


def chat_with_agent(
    *,
    agent_id: str,
    user_message: str,
    settings: Settings,
    storage: BotStorage,
    mt5_live: dict[str, Any],
    gemini: Optional[GeminiStructuredClient] = None,
    scheduler_online: Optional[bool] = None,
) -> dict[str, Any]:
    """Send a user message to a specific agent, execute self-learning if requested, and persist chat."""
    if agent_id not in AGENT_PROFILES:
        raise ValueError(f"Agent '{agent_id}' tidak dikenal.")

    prof = AGENT_PROFILES[agent_id]
    text = user_message.strip()
    if not text:
        raise ValueError("Pesan tidak boleh kosong.")

    user_msg = storage.save_agent_message(agent_id, "user", text)
    storage.update_agent_status(agent_id, "WORKING", f"Menanggapi pesan user: {text[:70]}")

    action_meta: dict[str, Any] = {}
    action_note = ""

    # If talking to Development Agent and user asks to learn/adapt or reports an OB fakeout / SL sweep
    low = text.lower()
    if agent_id == "development":
        wants_audit = any(
            kw in low
            for kw in (
                "riset",
                "belajar",
                "audit",
                "evaluasi",
                "adaptasi",
                "analisa order",
                "self learning",
                "tingkatkan",
                "perbaiki",
                "kenapa loss",
            )
        )
        reports_trap = any(
            kw in low for kw in ("tipuan", "fakeout", "sweep", "sapu sl", "stoploss", "jebakan")
        )
        brain = MetaBrainAgent(settings, gemini, storage)
        if reports_trap and any(
            kw in low for kw in ("ob", "order block", "poi", "smc", "snr", "strict", "rbr", "dbd", "chart", "candle")
        ):
            if "strict" in low:
                target_skill = "strict_execution_rules"
            elif "snr" in low:
                target_skill = "snr"
            elif "rbr" in low or "dbd" in low:
                target_skill = "rbr_dbd"
            elif "chart" in low:
                target_skill = "chart_patterns"
            elif "candle" in low:
                target_skill = "candlestick_patterns"
            else:
                target_skill = "smc"
            digest = hashlib.sha1(f"{target_skill}:{low[:80]}".encode("utf-8")).hexdigest()[:8]
            lesson_obj = {
                "lesson_id": f"lsn_{target_skill}_trap_{digest}",
                "target_skill_id": target_skill,
                "pattern_type": "OB_FAKEOUT_SWEEP",
                "title": "Adaptasi Anti-Tipuan Market & Sapuan SL (Instruksi User)",
                "evidence_summary": f"Laporan kasus market langsung: \"{text[:140]}\"",
                "rule_adjustment": (
                    "Jangan langsung entry di sentuhan pertama OB/POI. Tunggu konfirmasi sweep likuiditas "
                    "diikuti candle penutupan kembali ke dalam struktur (CHoCH + konfirmasi wick/volume) agar tidak terjebak tipuan OB."
                ),
                "auto_applied": True,
                "source_tickets": [],
            }
            applied = brain.apply_lesson_to_skill(lesson_obj)
            saved = storage.save_agent_lesson(lesson_obj)
            action_meta["lesson_saved"] = saved
            action_meta["skill_adapted"] = applied
            action_note = (
                f"Pelajaran anti-OB fakeout/SL sweep telah dicatat & diadaptasikan otomatis ke skill `{target_skill}`."
            )
        elif wants_audit:
            learn_res = brain.run_self_learning(
                auto_apply=True,
                use_llm=gemini is not None,
                external_trades=mt5_live.get("closed_trades") or None,
            )
            action_meta["self_learning"] = learn_res
            action_note = learn_res["summary"]

    ctx = _build_agent_context(
        agent_id,
        settings,
        storage,
        mt5_live,
        scheduler_online=scheduler_online,
    )
    history = storage.get_agent_messages(agent_id, limit=14)
    chat_messages = [
        {"role": str(m["role"]), "content": str(m["content"])}
        for m in history
        if str(m.get("content") or "").strip()
    ]
    if not chat_messages:
        chat_messages = [{"role": "user", "content": text}]

    reply_text = ""
    used_llm = False
    llm_error: Optional[str] = None
    if gemini is not None:
        try:
            action_block = (
                f"\n\n### AKSI OTOMATIS YANG BARU DIJALANKAN ###\n{action_note}"
                if action_note
                else ""
            )
            full_system = (
                f"{prof['system_prompt']}\n\n"
                f"### KONTEKS LIVE AGENT ({prof['name']}) ###\n"
                f"{json.dumps(ctx, indent=2, default=str)}"
                f"{action_block}"
            )
            model_name = (
                settings.gemini_news_model
                if agent_id == "news_research"
                else (
                    settings.gemini_brain_model
                    if agent_id in ("development", "master_agent")
                    else settings.gemini_analyst_model
                )
            )
            with llm_agent(agent_id, "user_chat"):
                if hasattr(gemini, "generate_chat"):
                    reply_text = gemini.generate_chat(
                        model=model_name,
                        system_instruction=full_system,
                        messages=chat_messages,
                        temperature=0.4,
                    )
                else:
                    history_lines = "\n".join(
                        f"{'User' if m['role'] == 'user' else prof['name']}: {m['content']}"
                        for m in chat_messages[:-1]
                    )
                    prompt = (
                        (f"### RIWAYAT CHAT ###\n{history_lines}\n\n" if history_lines else "")
                        + f"### PESAN USER ###\n{text}"
                    )
                    reply_text = gemini.generate_text(
                        model=model_name,
                        system_instruction=full_system,
                        prompt=prompt,
                        temperature=0.4,
                    )
            used_llm = True
        except Exception as exc:
            llm_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            logger.warning("[AgentHub:%s] LLM chat fallback (%s)", agent_id, llm_error)
            action_meta["llm_error"] = llm_error
            reply_text = _fallback_agent_reply(
                agent_id, text, ctx, action_note=action_note, llm_error=llm_error
            )
    else:
        action_meta["llm_error"] = "API key AI belum dikonfigurasi."
        reply_text = _fallback_agent_reply(
            agent_id, text, ctx, action_note=action_note
        )

    action_meta["used_llm"] = used_llm
    assistant_msg = storage.save_agent_message(agent_id, "assistant", reply_text, meta=action_meta)
    storage.update_agent_status(
        agent_id,
        "ACTIVE",
        prof["default_task"],
        last_output=reply_text[:180],
    )
    return {
        "agent_id": agent_id,
        "user_message": user_msg,
        "assistant_message": assistant_msg,
        "meta": action_meta,
    }
