"""Multi-Agent Roster, Live Activity Monitor, and Interactive Chat Hub."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from typing import Any, Optional

from agents.master_agent import merge_master_settings
from agents.meta_brain_agent import MetaBrainAgent
from config import Settings
from gemini_client import GeminiStructuredClient
from skill_manager import SkillManager
from storage import BotStorage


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
            "Anda adalah Master Agent (CEO) dari tim agent trading XAUUSD. Jelaskan dalam bahasa Indonesia "
            "keputusan terbaru Anda (APPROVE/REDUCE/VETO untuk entry; HOLD/TIGHTEN/CLOSE untuk posisi), "
            "alasan di balik keputusan tersebut, dan kondisi on/off yang aktif saat ini, berdasarkan data live."
        ),
    },
    "news_research": {
        "id": "news_research",
        "name": "Research News Agent",
        "role": "Analis Berita Makro & Kalender Ekonomi USD/XAUUSD",
        "icon": "📰",
        "default_task": "Memantau kalender ekonomi USD, Fed, inflasi, dan sentimen geopolitik emas.",
        "system_prompt": (
            "Anda adalah Research News Agent untuk bot trading XAUUSD. "
            "Jawab pertanyaan user dalam bahasa Indonesia secara objektif, ringkas, dan berbasis data LIVE "
            "dari NewsAssessment terbaru, jadwal rilis makro, dan risiko blackout."
        ),
    },
    "technical_analyst": {
        "id": "technical_analyst",
        "name": "Technical Analyst Agent",
        "role": "Analis Multi-Timeframe (H4/H1/M15/M5/M1), Bias Market & Skill Teori",
        "icon": "📈",
        "default_task": "Menganalisis bias market H4/H1/M5/M1, struktur SMC (BOS/CHoCH), OB, FVG, SNR & Strict Rules.",
        "system_prompt": (
            "Anda adalah Technical Analyst Agent untuk XAUUSD. "
            "Jawab pertanyaan user dalam bahasa Indonesia secara konkret berdasarkan data market LIVE, "
            "bias H4/H1/M5/M1, zona OB/FVG/POI aktif, dan skill teknikal yang sedang aktif."
        ),
    },
    "execution_risk": {
        "id": "execution_risk",
        "name": "Execution & Risk Agent",
        "role": "Eksekutor Order MT5, Dynamic Lot, Spread Guard & Proteksi Posisi",
        "icon": "⚡",
        "default_task": "Mengawal spread guard, lot dinamis berbasis equity, Auto-BE+, Trailing SL & kill-switch drawdown.",
        "system_prompt": (
            "Anda adalah Execution & Risk Management Agent untuk bot trading MT5 XAUUSD. "
            "Jawab pertanyaan user dalam bahasa Indonesia secara disiplin berdasarkan posisi terbuka, "
            "spread, drawdown harian, aturan risk_per_trade_pct, dan status eksekusi aktual."
        ),
    },
    "development": {
        "id": "development",
        "name": "Development & Self-Learning Agent",
        "role": "Riset Order Lampau, Deteksi OB Trap/SL Sweep & Adaptasi Mandiri ke Skill",
        "icon": "🧬",
        "default_task": "Meriset histori order tereksekusi & belajar mandiri dari kegagalan (seperti OB fakeout / SL sweep) untuk diadaptasikan ke skill.",
        "system_prompt": (
            "Anda adalah Development & Quantitative Self-Learning Agent. "
            "Tugas Anda meriset order yang telah dieksekusi dan lampau, mendeteksi pola jebakan market "
            "(seperti OB fakeout yang menyapu SL, whipsaw, atau false bounce), dan mengadaptasikan "
            "aturan perbaikan ke skill secara aman tanpa melonggarkan manajemen risiko. Jawab dalam bahasa Indonesia."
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

        item: dict[str, Any] = {
            "id": aid,
            "name": prof["name"],
            "role": prof["role"],
            "icon": prof["icon"],
            "status": live_status,
            "current_task": task,
            "last_output": last_out,
            "updated_at_utc": st.get("updated_at_utc"),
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


def _build_agent_context(
    agent_id: str,
    settings: Settings,
    storage: BotStorage,
    mt5_live: dict[str, Any],
) -> dict[str, Any]:
    skill_mgr = SkillManager(settings)
    base: dict[str, Any] = {
        "symbol": settings.mt5_symbol,
        "trading_mode": storage.get_trading_mode(settings.default_trading_mode),
        "paused": storage.is_bot_paused(),
        "now_utc": datetime.now(timezone.utc).isoformat(),
    }
    if agent_id == "master_agent":
        base["master_settings"] = merge_master_settings(storage.get_master_settings_raw())
        base["recent_decisions"] = storage.get_master_decisions(limit=10)
        base["latest_news"] = (storage.get_latest_news().model_dump() if storage.get_latest_news() else None)
        base["smc_state"] = storage.get_smc_state()
        base["open_positions"] = mt5_live.get("open_positions")
        base["effectiveness"] = storage.get_effectiveness_metrics(limit=10)
        base["skills"] = [
            {"id": c["id"], "name": c["name"], "enabled": c["enabled"], "weight": c["weight"]}
            for c in skill_mgr.list_categories()
        ]
    elif agent_id == "news_research":
        news = storage.get_latest_news()
        base["latest_news"] = news.model_dump() if news else None
    elif agent_id == "technical_analyst":
        base["market"] = mt5_live.get("market")
        base["smc_state"] = storage.get_smc_state()
        base["skills"] = [
            {"id": c["id"], "name": c["name"], "enabled": c["enabled"], "weight": c["weight"]}
            for c in skill_mgr.list_categories()
        ]
        base["recent_cycles"] = storage.get_recent_cycles(limit=8)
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
        }
        base["effectiveness"] = storage.get_effectiveness_metrics(limit=10)
    elif agent_id == "development":
        base["skill_performance"] = storage.get_skill_performance(settings.account_tz_offset_hours)
        base["effectiveness"] = storage.get_effectiveness_metrics(limit=15)
        base["lessons"] = storage.list_agent_lessons(limit=15)
        base["proposals"] = storage.list_skill_proposals(limit=5)
        base["skills"] = [
            {"id": c["id"], "name": c["name"], "enabled": c["enabled"], "params": c.get("params")}
            for c in skill_mgr.list_categories()
        ]
    return base


def _fallback_agent_reply(
    agent_id: str,
    user_message: str,
    ctx: dict[str, Any],
    action_note: str = "",
) -> str:
    prefix = f"{action_note}\n\n" if action_note else ""
    if agent_id == "master_agent":
        cfg = ctx.get("master_settings") or {}
        mode = str(ctx.get("trading_mode") or "")
        mprof = (cfg.get("modes") or {}).get(mode, {})
        decisions = ctx.get("recent_decisions") or []
        lines = [
            f"{prefix}[Master Agent (CEO)]",
            f"Switch global: {'ON' if cfg.get('enabled') else 'OFF'} | Profil {mode}: "
            f"{'ON' if mprof.get('enabled') else 'OFF'} | LLM: {'ON' if mprof.get('use_llm') else 'OFF'}",
        ]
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
        return (
            f"{prefix}[Technical Analyst Agent - Data Live]\n"
            f"Quote: Bid {m.get('bid', '-')} / Ask {m.get('ask', '-')} (Spread {m.get('spread_points', '-')} pts)\n"
            f"Trend: H4={m.get('h4_trend', '-')} | H1={m.get('h1_trend', smc.get('h1_bias', '-'))} | "
            f"M15={m.get('m15_trend', '-')} | M5={m.get('m5_trend', smc.get('m5_bias', '-'))} | M1={m.get('m1_trend', '-')}\n"
            f"POI SMC Aktif: {smc.get('active_pois_count', 0)} zona."
        )
    if agent_id == "execution_risk":
        acc = ctx.get("account") or {}
        g = ctx.get("guardrails") or {}
        opens = ctx.get("open_positions") or []
        return (
            f"{prefix}[Execution & Risk Agent - Status Aktif]\n"
            f"Mode: {ctx.get('trading_mode')} | Paused: {ctx.get('paused')} | Posisi Terbuka: {len(opens)}\n"
            f"Equity: {acc.get('equity', '-')} {acc.get('currency', '')} | Risk/Trade: {g.get('risk_per_trade_pct')}% | "
            f"Max Spread: {g.get('max_spread_points')} pts | Auto-BE+: +{g.get('be_trigger_points')} pts."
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

    ctx = _build_agent_context(agent_id, settings, storage, mt5_live)
    history = storage.get_agent_messages(agent_id, limit=10)
    history_lines = "\n".join(
        f"{'User' if m['role'] == 'user' else prof['name']}: {m['content']}"
        for m in history[:-1]
    )

    reply_text = ""
    used_llm = False
    if gemini is not None:
        try:
            action_block = (
                f"### AKSI OTOMATIS YANG BARU DIJALANKAN ###\n{action_note}\n\n"
                if action_note
                else ""
            )
            history_block = (
                f"### RIWAYAT CHAT SINGKAT ###\n{history_lines}\n\n"
                if history_lines
                else ""
            )
            prompt = (
                f"### KONTEKS LIVE AGENT ({prof['name']}) ###\n"
                f"{json.dumps(ctx, indent=2, default=str)}\n\n"
                f"{action_block}"
                f"{history_block}"
                f"### PESAN USER ###\n{text}\n\n"
                "Berikan jawaban yang jelas, tajam, terstruktur, dan langsung merujuk angka/data live di atas."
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
            reply_text = gemini.generate_text(
                model=model_name,
                system_instruction=prof["system_prompt"],
                prompt=prompt,
                temperature=0.3,
            )
            used_llm = True
        except Exception:
            reply_text = _fallback_agent_reply(agent_id, text, ctx, action_note=action_note)
    else:
        reply_text = _fallback_agent_reply(agent_id, text, ctx, action_note=action_note)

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
