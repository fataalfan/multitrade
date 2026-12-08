"""Multi-Agent Roster, Live Activity Monitor, and Interactive Chat Hub."""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from typing import Any, Optional

from agents.master_agent import (
    apply_master_update,
    clear_stale_news_blackout_wait,
    clear_stale_wait_category,
    merge_master_settings,
)
from agents.meta_brain_agent import MetaBrainAgent
from agents.risk_agent import MoneyManagementAgent
from config import (
    Settings,
    apply_guardrails_profile,
    extract_guardrails_snapshot,
    sanitize_guardrails_payload,
)
from cost_governor import CostGovernor
from gemini_client import GeminiStructuredClient, llm_agent
from skill_manager import MANAGEMENT_CATEGORY_IDS, SkillManager
from storage import BotStorage

logger = logging.getLogger("xauusd_bot.agent_hub")

CONVERSATION_GUIDELINES = (
    "\n\nAturan Komunikasi & Otoritas Eksekusi:\n"
    "1. Jawab langsung maksud/pertanyaan user secara natural dan interaktif dalam Bahasa Indonesia.\n"
    "2. Ingat dan lanjutkan konteks percakapan sebelumnya; jangan mengulang template laporan yang sama.\n"
    "3. Gunakan HANYA data dari KONTEKS LIVE AGENT (jangan mengarang angka, posisi, atau order yang tidak ada).\n"
    "4. Anda BUKAN chatbot pasif. Sesuai otoritas agent Anda, JANGAN PERNAH berkata 'saya tidak punya akses mengubah skill' atau 'hanya bisa menyarankan' jika perintah user masih di dalam wewenang Anda — langsung eksekusi perubahannya lewat blok `<AGENT_ACTIONS>`!\n"
    "5. WAJIB: JANGAN PERNAH mengklaim 'eksekusi telah dilakukan', 'peraturan sudah diubah', atau 'perubahan diterapkan' tanpa menyertakan blok `<AGENT_ACTIONS>[...]</AGENT_ACTIONS>` yang valid di akhir balasan Anda.\n"
    "6. Jika permintaan user ambigu atau berdampak besar pada modal, minta konfirmasi singkat sebelum mengeksekusi."
)

AGENT_CAPABILITIES: dict[str, set[str]] = {
    "master_agent": {
        "update_skill",
        "update_master",
        "update_guardrails",
        "set_trading_mode",
        "set_paused",
        "run_self_learning",
        "save_lesson",
    },
    "technical_analyst": {
        "update_skill",
        "update_master",
        "run_self_learning",
        "save_lesson",
    },
    "execution_risk": {
        "update_guardrails",
        "set_paused",
    },
    "development": {
        "update_skill",
        "run_self_learning",
        "save_lesson",
    },
    "news_research": set(),
}

ACTION_PROTOCOL_GUIDE = (
    "\n\n### PROTOKOL EKSEKUSI LANGSUNG (<AGENT_ACTIONS>) ###\n"
    "Jika user menginstruksikan revisi skill, perubahan parameter, pergantian mode, atau riset self-learning "
    "(atau jika Anda perlu menerapkan perbaikan nyata sesuai wewenang Anda: {caps}), "
    "tambahkan PERSIS di bagian paling akhir jawaban Anda:\n"
    "<AGENT_ACTIONS>\n"
    "[\n"
    "  {{\"type\": \"update_skill\", \"skill_id\": \"smc\", \"enabled\": true, \"weight\": 9, "
    "\"use_in_aggressive\": true, \"use_in_conservative\": true, "
    "\"params\": {{\"poi_tolerance_points\": 35}}, \"append_rule\": \"- Aturan revisi...\", \"horizon\": \"RUNNER\"}},\n"
    "  {{\"type\": \"update_master\", \"mode\": \"AGGRESSIVE\", \"fields\": {{\"max_news_risk\": \"BLACKOUT\", \"require_macro_alignment\": false, \"close_on_news_blackout_loss\": false, \"runner_dual_entry\": true, \"loss_streak_limit\": 0}}}},\n"
    "  {{\"type\": \"update_guardrails\", \"fields\": {{\"allow_second_entry_only_if_be\": false, \"max_daily_loss_pct\": 10.0, \"risk_per_trade_pct\": 0.5, \"max_open_positions\": 3}}}},\n"
    "  {{\"type\": \"set_trading_mode\", \"mode\": \"CONSERVATIVE\"}},\n"
    "  {{\"type\": \"set_paused\", \"paused\": false}},\n"
    "  {{\"type\": \"run_self_learning\", \"auto_apply\": true}},\n"
    "  {{\"type\": \"save_lesson\", \"target_skill_id\": \"smc\", \"pattern_type\": \"USER_DIRECTIVE\", "
    "\"title\": \"Judul singkat\", \"evidence_summary\": \"Alasan/evaluasi\", \"rule_adjustment\": \"Aturan konkret\"}}\n"
    "]\n"
    "</AGENT_ACTIONS>\n"
    "Sertakan HANYA aksi yang relevan dengan instruksi user (jangan ubah hal yang tidak diminta). "
    "Catatan skala: `weight` skill bernilai integer 1 s/d 10; `max_news_risk` bernilai LOW/MEDIUM/HIGH/BLACKOUT "
    "(gunakan \"BLACKOUT\" + `require_macro_alignment: false` + `close_on_news_blackout_loss: false` jika user meminta tetap trading saat news blackout)."
)


AGENT_PROFILES: dict[str, dict[str, str]] = {
    "master_agent": {
        "id": "master_agent",
        "name": "Master Agent (CEO)",
        "role": "General Manager: Otoritas Penuh Revisi Skill, Pengaturan Mode, Guardrails & Keputusan Entry",
        "icon": "👑",
        "default_task": (
            "Menggabungkan laporan News, Analyst & Risk, memutuskan eksekusi entry, serta berwenang "
            "merevisi aturan/parameter skill, bobot GM, Runner, dan guardrails atas arahan user."
        ),
        "system_prompt": (
            "Anda adalah Master Agent (General Manager) dengan otoritas penuh atas seluruh ekosistem bot XAUUSD. "
            "Anda MEMILIKI AKSES LANGSUNG untuk mengaktifkan/menonaktifkan & merevisi aturan/parameter skill, "
            "mengubah pengaturan Master/Runner (termasuk horizon FAST/RUNNER), mengubah mode trading, mengatur guardrails, "
            "dan memicu Self-Learning." + CONVERSATION_GUIDELINES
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
            "Anda adalah Technical Analyst Agent & Pemegang Kontrol Panel Skill untuk XAUUSD. "
            "Berkomunikasilah secara interaktif 2 arah dalam Bahasa Indonesia berdasarkan data market LIVE, "
            "bias H4/H1/M5/M1, zona OB/FVG/POI aktif, skill teknikal yang ON/OFF, skill_performance, "
            "serta diagnosa mode Agresif & recent_cycles. Anda MEMILIKI WEWENANG LANGSUNG untuk merevisi "
            "aturan Markdown, bobot (skala 1-10), parameter, ON/OFF, dan horizon skill teknikal, "
            "serta mengubah kebijakan Master Agent per mode (termasuk `max_news_risk='BLACKOUT'` agar tetap trading saat news blackout) melalui `<AGENT_ACTIONS>`."
            + CONVERSATION_GUIDELINES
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
        base["skill_performance"] = storage.get_skill_performance(settings.account_tz_offset_hours)
        base["guardrails"] = extract_guardrails_snapshot(settings)
        base["skills"] = [
            {
                "id": c["id"],
                "name": c["name"],
                "enabled": c["enabled"],
                "use_in_aggressive": c.get("use_in_aggressive"),
                "use_in_conservative": c.get("use_in_conservative"),
                "weight": c["weight"],
                "params": c.get("params") or {},
                "rules_excerpt": str(c.get("markdown") or "")[:360],
            }
            for c in skills
        ]
    elif agent_id == "news_research":
        news = storage.get_latest_news()
        base["latest_news"] = news.model_dump() if news else None
    elif agent_id == "technical_analyst":
        base["market"] = mt5_live.get("market")
        base["smc_state"] = smc_state
        base["master_settings"] = merge_master_settings(storage.get_master_settings_raw())
        base["latest_news"] = (storage.get_latest_news().model_dump() if storage.get_latest_news() else None)
        base["skill_performance"] = storage.get_skill_performance(settings.account_tz_offset_hours)
        base["skills"] = [
            {
                "id": c["id"],
                "name": c["name"],
                "enabled": c["enabled"],
                "use_in_aggressive": c.get("use_in_aggressive"),
                "use_in_conservative": c.get("use_in_conservative"),
                "weight": c["weight"],
                "params": c.get("params") or {},
                "rules_excerpt": str(c.get("markdown") or "")[:360],
            }
            for c in skills
        ]
    elif agent_id == "execution_risk":
        base["account"] = mt5_live.get("account")
        base["open_positions"] = mt5_live.get("open_positions")
        base["live_pnl"] = mt5_live.get("live_pnl")
        base["guardrails"] = {
            **extract_guardrails_snapshot(settings),
            "demo_only": settings.demo_only,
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


_ACTIONS_BLOCK_RE = re.compile(r"<AGENT_ACTIONS>\s*(.*?)\s*</AGENT_ACTIONS>", re.DOTALL | re.IGNORECASE)


_ACTION_TYPE_ALIASES: dict[str, str] = {
    "set_guardrails": "update_guardrails",
    "update_guardrail": "update_guardrails",
    "guardrails": "update_guardrails",
    "set_master": "update_master",
    "master": "update_master",
    "set_skill": "update_skill",
    "skill": "update_skill",
    "trading_mode": "set_trading_mode",
    "pause": "set_paused",
}


def _execute_single_action(
    *,
    agent_id: str,
    act: dict[str, Any],
    settings: Settings,
    storage: BotStorage,
    mt5_live: dict[str, Any],
    gemini: Optional[GeminiStructuredClient],
) -> Optional[str]:
    raw_type = str(act.get("type") or "").strip().lower()
    atype = _ACTION_TYPE_ALIASES.get(raw_type, raw_type)
    allowed = AGENT_CAPABILITIES.get(agent_id, set())
    if atype not in allowed:
        return None

    skill_mgr = SkillManager(settings)
    if atype == "update_skill":
        sid = str(act.get("skill_id") or "").strip().lower()
        valid = {c["id"] for c in skill_mgr.list_categories()}
        if sid not in valid:
            return f"Skill '{sid}' tidak ditemukan."
        cat = skill_mgr.get_category(sid)
        new_md: Optional[str] = None
        if isinstance(act.get("replace_markdown"), str) and act["replace_markdown"].strip():
            new_md = act["replace_markdown"].strip() + "\n"
        elif isinstance(act.get("append_rule"), str) and act["append_rule"].strip():
            stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            rule_txt = act["append_rule"].strip()
            if not rule_txt.startswith("-"):
                rule_txt = f"- {rule_txt}"
            header = f"## Revisi Langsung ({agent_id.upper()})"
            cur_md = str(cat.get("markdown") or "").rstrip()
            line = f"{rule_txt} *({stamp})*"
            new_md = f"{cur_md}\n{line}\n" if header in cur_md else f"{cur_md}\n\n{header}\n{line}\n"

        params = act.get("params") if isinstance(act.get("params"), dict) else None
        skill_mgr.update_category(
            sid,
            enabled=act.get("enabled") if isinstance(act.get("enabled"), bool) else None,
            use_in_aggressive=act.get("use_in_aggressive") if isinstance(act.get("use_in_aggressive"), bool) else None,
            use_in_conservative=act.get("use_in_conservative") if isinstance(act.get("use_in_conservative"), bool) else None,
            weight=int(act["weight"]) if act.get("weight") is not None else None,
            params=params,
            markdown=new_md,
        )
        notes = [f"Skill `{sid}` diperbarui"]
        if isinstance(act.get("enabled"), bool):
            notes.append(f"enabled={act['enabled']}")
        if act.get("weight") is not None:
            notes.append(f"weight={act['weight']}")
        if params:
            notes.append(f"params={params}")
        if new_md is not None:
            notes.append("aturan Markdown direvisi")

        horizon = str(act.get("horizon") or "").strip().upper()
        if horizon in {"AUTO", "FAST", "RUNNER"} and "update_master" in allowed:
            cur_m = merge_master_settings(storage.get_master_settings_raw())
            ov_patch = {"skill_overrides": {sid: {"horizon": horizon}}}
            updated = apply_master_update(cur_m, {"modes": {"AGGRESSIVE": ov_patch}})
            storage.save_master_settings_raw(updated)
            notes.append(f"horizon={horizon}")
        return " · ".join(notes)

    if atype == "update_master":
        cur_m = merge_master_settings(storage.get_master_settings_raw())
        patch: dict[str, Any] = {}
        if isinstance(act.get("enabled"), bool):
            patch["enabled"] = act["enabled"]
        mode = str(act.get("mode") or "").strip().upper()
        fields = dict(act.get("fields")) if isinstance(act.get("fields"), dict) else {}
        for k, v in act.items():
            if k not in ("type", "mode", "modes", "enabled", "fields") and k not in fields:
                fields[k] = v
        if mode in {"CONSERVATIVE", "AGGRESSIVE"} and fields:
            patch["modes"] = {mode: fields}
        if isinstance(act.get("modes"), dict):
            patch["modes"] = act["modes"]
        if not patch:
            return None
        updated = apply_master_update(cur_m, patch)
        storage.save_master_settings_raw(updated)
        clear_stale_news_blackout_wait(storage, mode or settings.default_trading_mode)
        if not mode:
            clear_stale_news_blackout_wait(storage, "AGGRESSIVE")
        return f"Master Agent settings diperbarui ({json.dumps(patch, default=str)[:140]})"

    if atype == "update_guardrails":
        raw_fields: dict[str, Any] = {}
        if isinstance(act.get("fields"), dict):
            raw_fields.update(act["fields"])
        for k, v in act.items():
            if k not in ("type", "fields") and k not in raw_fields:
                raw_fields[k] = v
        cleaned = sanitize_guardrails_payload(raw_fields)
        if not cleaned:
            return None
        storage.save_guardrails_settings(cleaned)
        if cleaned.get("allow_second_entry_only_if_be") is False:
            clear_stale_wait_category(storage, {"BE_GUARD"})
        return f"Guardrails diperbarui ({json.dumps(cleaned, default=str)})"

    if atype == "set_trading_mode":
        mode = str(act.get("mode") or "").strip().upper()
        if mode in {"AGGRESSIVE", "CONSERVATIVE"}:
            storage.set_trading_mode(mode)
            return f"Mode trading diubah ke **{mode}**"
        return None

    if atype == "set_paused":
        if isinstance(act.get("paused"), bool):
            storage.set_bot_paused(bool(act["paused"]))
            return f"Bot {'di-PAUSE' if act['paused'] else 'di-RESUME (AKTIF)'}"
        return None

    if atype == "run_self_learning":
        auto_apply = bool(act.get("auto_apply", True))
        brain = MetaBrainAgent(settings, gemini, storage)
        res = brain.run_self_learning(
            auto_apply=auto_apply,
            use_llm=gemini is not None,
            external_trades=mt5_live.get("closed_trades") or None,
        )
        return f"Self-Learning dijalankan: {res.get('summary', 'selesai')}"

    if atype == "save_lesson":
        sid = str(act.get("target_skill_id") or "smc").strip().lower()
        title = str(act.get("title") or "Revisi Skill").strip()
        adj = str(act.get("rule_adjustment") or "").strip()
        if not adj:
            return None
        digest = hashlib.sha1(f"{sid}:{title}:{adj}".encode("utf-8")).hexdigest()[:8]
        lesson_obj = {
            "lesson_id": f"lsn_{sid}_{digest}",
            "target_skill_id": sid,
            "pattern_type": str(act.get("pattern_type") or "USER_DIRECTIVE").upper()[:28],
            "title": title,
            "evidence_summary": str(act.get("evidence_summary") or "Arahan user via Agent Chat"),
            "rule_adjustment": adj,
            "auto_applied": True,
            "source_tickets": [],
        }
        brain = MetaBrainAgent(settings, gemini, storage)
        applied = brain.apply_lesson_to_skill(lesson_obj)
        storage.save_agent_lesson(lesson_obj)
        return f"Pelajaran disimpan & diterapkan ke skill `{sid}` (md updated={applied})"

    return None


def _append_action_summary(reply_text: str, notes: list[str]) -> str:
    if not notes:
        return reply_text
    lines = "\n".join(f"- {n}" for n in notes)
    header = "✅ **Perubahan Diterapkan Langsung:**"
    if header in (reply_text or ""):
        return f"{reply_text.rstrip()}\n{lines}".strip()
    return f"{(reply_text or '').rstrip()}\n\n{header}\n{lines}".strip()


def _apply_chat_action_items(
    *,
    agent_id: str,
    items: list[dict[str, Any]],
    settings: Settings,
    storage: BotStorage,
    mt5_live: dict[str, Any],
    gemini: Optional[GeminiStructuredClient],
) -> list[str]:
    executed_notes: list[str] = []
    for act in items[:8]:
        if not isinstance(act, dict):
            continue
        try:
            note = _execute_single_action(
                agent_id=agent_id,
                act=act,
                settings=settings,
                storage=storage,
                mt5_live=mt5_live,
                gemini=gemini,
            )
            if note:
                executed_notes.append(note)
        except Exception as exc:
            logger.warning("[AgentHub:%s] Action %s error: %s", agent_id, act.get("type"), exc)

    if executed_notes:
        try:
            storage.save_agent_report(
                agent_id=agent_id,
                kind="ACTION",
                stance="NEUTRAL",
                conviction=1.0,
                headline=" | ".join(executed_notes)[:300],
                payload={"actions": executed_notes},
            )
        except Exception:
            pass
    return executed_notes


def _infer_news_blackout_actions(
    *,
    agent_id: str,
    user_message: str,
    current_mode: str,
    storage: BotStorage,
) -> list[dict[str, Any]]:
    """Deterministically enforce explicit news-blackout chat directives if the LLM omitted <AGENT_ACTIONS>."""
    if agent_id not in ("master_agent", "technical_analyst"):
        return []
    low = (user_message or "").lower().strip()
    if not low or ("blackout" not in low and "blokir news" not in low and "blokir berita" not in low):
        return []

    wants_block = any(
        w in low
        for w in (
            "blokir saat",
            "stop saat",
            "hentikan trading saat",
            "patuhi blackout",
            "aktifkan blackout",
            "jangan trading saat",
            "tahan saat",
        )
    )
    wants_allow = any(
        w in low
        for w in (
            "tetap",
            "lanjut",
            "abaikan",
            "bypass",
            "override",
            "allow",
            "izinkan",
            "ijinkan",
            "jangan stop",
            "jangan blokir",
            "buka entry",
            "eksekusi",
            "lakukan trading",
            "jalan terus",
        )
    )
    is_pure_question = (
        low.endswith("?") or any(q in low for q in ("apakah ", "kenapa ", "mengapa ", "bagaimana ", "gimana "))
    ) and not (wants_allow or wants_block)
    if is_pure_question or (not wants_allow and not wants_block):
        return []

    mentions_agg = any(w in low for w in ("agresif", "aggressive"))
    mentions_con = any(w in low for w in ("konservatif", "conservative"))
    mentions_both = (mentions_agg and mentions_con) or any(
        w in low for w in ("semua mode", "kedua mode", "keduanya", "apalagi", "terutama", "khususnya")
    )
    if mentions_both:
        targets = ["AGGRESSIVE", "CONSERVATIVE"]
    elif mentions_agg:
        targets = ["AGGRESSIVE"]
    elif mentions_con:
        targets = ["CONSERVATIVE"]
    else:
        cm = str(current_mode or "AGGRESSIVE").upper()
        targets = [cm if cm in ("AGGRESSIVE", "CONSERVATIVE") else "AGGRESSIVE"]

    cur_m = merge_master_settings(storage.get_master_settings_raw())
    modes_cfg = cur_m.get("modes") or {}
    actions: list[dict[str, Any]] = []
    for tmode in targets:
        prof = modes_cfg.get(tmode) or {}
        cur_risk = str(prof.get("max_news_risk") or "").upper()
        if wants_block and not wants_allow:
            default_risk = "HIGH" if tmode == "AGGRESSIVE" else "MEDIUM"
            if cur_risk == "BLACKOUT":
                actions.append(
                    {
                        "type": "update_master",
                        "mode": tmode,
                        "fields": {"max_news_risk": default_risk},
                    }
                )
        elif wants_allow:
            if (
                cur_risk != "BLACKOUT"
                or prof.get("require_macro_alignment") is not False
                or prof.get("close_on_news_blackout_loss") is not False
            ):
                actions.append(
                    {
                        "type": "update_master",
                        "mode": tmode,
                        "fields": {
                            "max_news_risk": "BLACKOUT",
                            "require_macro_alignment": False,
                            "close_on_news_blackout_loss": False,
                        },
                    }
                )
    return actions


def _infer_guardrail_actions(
    *,
    agent_id: str,
    user_message: str,
    settings: Settings,
    storage: BotStorage,
) -> list[dict[str, Any]]:
    """Deterministically enforce explicit guardrail chat directives if the LLM omitted or botched <AGENT_ACTIONS>."""
    if agent_id not in ("master_agent", "execution_risk"):
        return []
    low = (user_message or "").lower().strip()
    if not low:
        return []

    mentions_be_guard = (
        "allow_second_entry_only_if_be" in low
        or (
            re.search(r"\b(be\+|be|breakeven|break\s+even)\b", low) is not None
            and any(
                w in low
                for w in (
                    "buka order",
                    "buka posisi",
                    "entry ke",
                    "posisi ke",
                    "second entry",
                    "setelah be",
                    "tunggu be",
                    "belum be",
                    "wajib be",
                    "syarat be",
                    "sistem buka",
                    "order kedua",
                )
            )
        )
    )
    if not mentions_be_guard:
        return []

    wants_disable = any(
        w in low
        for w in (
            "matikan",
            "nonaktifkan",
            "non-aktifkan",
            "disable",
            "false",
            "cabut",
            "hapus",
            "hilangkan",
            "jangan tunggu",
            "tanpa tunggu",
            "tanpa harus",
            "tanpa be",
            "off",
        )
    )
    wants_enable = (
        not wants_disable
        and (
            re.search(r"\b(aktifkan|nyalakan|enable|wajibkan|hidupkan|true|on)\b", low)
            is not None
        )
    )
    if not wants_disable and not wants_enable:
        return []
    is_pure_question = (
        low.endswith("?")
        and any(q in low for q in ("apakah ", "kenapa ", "mengapa ", "bagaimana ", "gimana "))
        and not any(v in low for v in ("tolong", "silakan", "matikan", "nonaktifkan", "disable", "aktifkan", "ubah", "set "))
    )
    if is_pure_question:
        return []

    target_val = False if wants_disable else True
    live_settings = apply_guardrails_profile(settings, storage.get_guardrails_settings())
    if bool(live_settings.allow_second_entry_only_if_be) == target_val:
        return []
    return [
        {
            "type": "update_guardrails",
            "fields": {"allow_second_entry_only_if_be": target_val},
        }
    ]


def _extract_and_run_chat_actions(
    *,
    agent_id: str,
    reply_text: str,
    settings: Settings,
    storage: BotStorage,
    mt5_live: dict[str, Any],
    gemini: Optional[GeminiStructuredClient],
) -> tuple[str, list[str]]:
    matches = _ACTIONS_BLOCK_RE.findall(reply_text or "")
    if not matches:
        return reply_text, []

    cleaned_text = re.sub(r"\n{3,}", "\n\n", _ACTIONS_BLOCK_RE.sub("", reply_text)).strip()
    all_items: list[dict[str, Any]] = []
    for raw_block in matches:
        body = raw_block.strip()
        if body.startswith("```"):
            body = re.sub(r"^```(?:json)?\s*|\s*```$", "", body, flags=re.DOTALL).strip()
        try:
            parsed = json.loads(body)
        except Exception as exc:
            logger.warning("[AgentHub:%s] Gagal parse AGENT_ACTIONS JSON: %s", agent_id, exc)
            continue
        items = parsed if isinstance(parsed, list) else ([parsed] if isinstance(parsed, dict) else [])
        all_items.extend(it for it in items if isinstance(it, dict))

    executed_notes = _apply_chat_action_items(
        agent_id=agent_id,
        items=all_items,
        settings=settings,
        storage=storage,
        mt5_live=mt5_live,
        gemini=gemini,
    )
    cleaned_text = _append_action_summary(cleaned_text, executed_notes)
    return cleaned_text, executed_notes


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
    elif agent_id in ("master_agent", "technical_analyst") and any(
        kw in low for kw in ("riset mandiri", "self learning", "audit order", "analisa order lampau")
    ):
        brain = MetaBrainAgent(settings, gemini, storage)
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
    caps = sorted(AGENT_CAPABILITIES.get(agent_id, set()))
    caps_guide = ACTION_PROTOCOL_GUIDE.format(caps=", ".join(caps)) if caps else ""
    if gemini is not None:
        try:
            action_block = (
                f"\n\n### AKSI OTOMATIS YANG BARU DIJALANKAN ###\n{action_note}"
                if action_note
                else ""
            )
            full_system = (
                f"{prof['system_prompt']}"
                f"{caps_guide}\n\n"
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
            had_action_tags = bool(_ACTIONS_BLOCK_RE.search(reply_text or ""))
            reply_text, applied_actions = _extract_and_run_chat_actions(
                agent_id=agent_id,
                reply_text=reply_text,
                settings=settings,
                storage=storage,
                mt5_live=mt5_live,
                gemini=gemini,
            )
            if applied_actions:
                action_meta["actions_applied"] = applied_actions
        except Exception as exc:
            had_action_tags = False
            llm_error = f"{type(exc).__name__}: {str(exc)[:160]}"
            logger.warning("[AgentHub:%s] LLM chat fallback (%s)", agent_id, llm_error)
            action_meta["llm_error"] = llm_error
            reply_text = _fallback_agent_reply(
                agent_id, text, ctx, action_note=action_note, llm_error=llm_error
            )
    else:
        had_action_tags = False
        action_meta["llm_error"] = "API key AI belum dikonfigurasi."
        reply_text = _fallback_agent_reply(
            agent_id, text, ctx, action_note=action_note
        )

    inferred_items = _infer_news_blackout_actions(
        agent_id=agent_id,
        user_message=text,
        current_mode=str(ctx.get("trading_mode") or settings.default_trading_mode),
        storage=storage,
    ) + _infer_guardrail_actions(
        agent_id=agent_id,
        user_message=text,
        settings=settings,
        storage=storage,
    )
    if inferred_items:
        fallback_notes = _apply_chat_action_items(
            agent_id=agent_id,
            items=inferred_items,
            settings=settings,
            storage=storage,
            mt5_live=mt5_live,
            gemini=gemini,
        )
        if fallback_notes:
            prev_notes = list(action_meta.get("actions_applied") or [])
            action_meta["actions_applied"] = prev_notes + fallback_notes
            reply_text = _append_action_summary(reply_text, fallback_notes)

    if had_action_tags and not action_meta.get("actions_applied"):
        reply_text = (
            f"{reply_text}\n\n"
            "⚠️ **Catatan Sistem:** Blok aksi AI sebelumnya tidak berisi parameter yang valid "
            "sehingga belum ada perubahan yang disimpan ke database."
        ).strip()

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
