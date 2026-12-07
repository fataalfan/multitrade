"""Agent 5: Meta-Brain / Development & Self-Learning Agent."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from pydantic import BaseModel, Field

from config import Settings
from gemini_client import GeminiStructuredClient, llm_agent
from models import PnLSnapshot, SkillProposal
from skill_manager import MANAGEMENT_CATEGORY_IDS, SkillManager
from storage import BotStorage

logger = logging.getLogger("xauusd_bot.meta_brain")


class AutoLessonItem(BaseModel):
    """Structured autonomous lesson produced by the Development Agent."""

    target_skill_id: str = Field(
        description="Skill ID to adapt (e.g. smc, snr, price_action, momentum_ema, strict_execution_rules, chart_patterns, candlestick_patterns, rbr_dbd)."
    )
    pattern_type: str = Field(
        description="Short uppercase tag like OB_FAKEOUT_SWEEP, FALSE_BOUNCE_SNR, WICK_WHIPSAW_PA, LOW_WINRATE_GUARD, SIDE_IMBALANCE_TRAP, WIN_EDGE."
    )
    title: str = Field(description="Concise Indonesian title of the market trap or edge discovered.")
    evidence_summary: str = Field(description="Concrete data evidence from recent executed/historical trades.")
    rule_adjustment: str = Field(description="Actionable rule change in Indonesian to apply to the skill playbook.")


class AutoLessonBatch(BaseModel):
    lessons: list[AutoLessonItem] = Field(default_factory=list)


SYSTEM_INSTRUCTION = """You are the Meta-Brain Quantitative Research & Skill Developer Agent.
Your job is to inspect the bot's recent XAUUSD (H1/M5/M1) trade execution logs, PnL metrics, and the current Active Analytical Skill Playbook, then propose targeted, high-precision improvements to the playbook.

Important rules:
1. Never loosen hard risk rules (never recommend removing SL, increasing leverage, or martingaling).
2. Focus on improving signal quality: trend alignment (H1), pullback discipline (M5), entry timing (M1), ATR-based stop loss sizing, session filtering, and avoiding low-quality chop.
3. Preserve a clear, structured Markdown format for `proposed_skill_markdown` so the Market Analyst Agent can follow it deterministically.
4. Keep changes surgical and justified directly by the data."""


def _infer_category_from_comment(comment: str, valid_ids: set[str], default_id: str = "smc") -> str:
    """Infer strategy category ID from an MT5 or backtest order comment."""
    raw = str(comment or "").strip()
    up = raw.upper()
    if raw.startswith("[BACKTEST:") and "]" in raw:
        cid = raw.split("]", 1)[0].replace("[BACKTEST:", "").strip()
        return cid if cid in valid_ids else default_id

    if up.startswith("AI_") and len(up) > 3:
        up = up[3:]

    prefix_map = (
        ("STRICT_EXECUTION_RULES", "strict_execution_rules"),
        ("STRICT_", "strict_execution_rules"),
        ("CANDLESTICK_PATTERNS", "candlestick_patterns"),
        ("CANDLESTICK_", "candlestick_patterns"),
        ("CHART_PATTERNS", "chart_patterns"),
        ("CHART_", "chart_patterns"),
        ("MOMENTUM_EMA", "momentum_ema"),
        ("MOMENTUM_", "momentum_ema"),
        ("PRICE_ACTION", "price_action"),
        ("RBR_DBD", "rbr_dbd"),
        ("RBR", "rbr_dbd"),
        ("DBD", "rbr_dbd"),
        ("AGGRESSIVE_VELOCITY_FSM", "aggressive_velocity_fsm"),
        ("FSM", "aggressive_velocity_fsm"),
        ("LAYERING", "layering"),
        ("LAYER", "layering"),
        ("TP_TRAILING", "tp_trailing"),
        ("SMC", "smc"),
        ("SNR", "snr"),
        ("PA_", "price_action"),
    )
    for prefix, target in prefix_map:
        if up.startswith(prefix) and target in valid_ids:
            return target
    for cid in valid_ids:
        if cid.upper() in up:
            return cid
    return default_id if default_id in valid_ids else next(iter(valid_ids))


class MetaBrainAgent:
    """Reviews PnL + trade history + cycle logs and evolves skills safely."""

    def __init__(
        self,
        settings: Settings,
        gemini: Optional[GeminiStructuredClient],
        storage: BotStorage,
    ) -> None:
        self.settings = settings
        self.gemini = gemini
        self.storage = storage

    def generate_proposal(self, pnl: PnLSnapshot) -> tuple[str, Path, SkillProposal]:
        """Analyze recent trades & cycles and save a new skill proposal for human review."""
        if self.gemini is None:
            raise RuntimeError("AI client (Gemini/Sumopod) belum terkonfigurasi untuk Meta-Brain.")
        skill_mgr = SkillManager(self.settings)
        current_skill = skill_mgr.build_combined_conservative_playbook()
        recent_cycles = self.storage.get_recent_cycles(limit=30)
        effectiveness = self.storage.get_effectiveness_metrics()

        context = {
            "pnl_snapshot": pnl.model_dump(),
            "effectiveness_by_category": effectiveness,
            "recent_cycles": recent_cycles,
        }
        prompt = (
            "### CURRENT ACTIVE SKILL PLAYBOOK ###\n"
            f"{current_skill}\n\n"
            "### RECENT PERFORMANCE & EXECUTION JOURNAL ###\n"
            f"{json.dumps(context, indent=2, default=str)}\n\n"
            "Diagnose weaknesses or missed filters in the current playbook and output a SkillProposal JSON."
        )
        with llm_agent("development", "skill_proposal"):
            proposal = self.gemini.generate_structured(
                model=self.settings.gemini_brain_model,
                system_instruction=SYSTEM_INSTRUCTION,
                prompt=prompt,
                schema_model=SkillProposal,
                temperature=0.25,
            )

        proposal_id = datetime.now(timezone.utc).strftime("skill_%Y%m%d_%H%M%S")
        proposal_path = self.settings.proposals_dir / f"{proposal_id}.md"
        notes = "\n".join(f"- {n}" for n in proposal.suggested_parameter_notes) or "- None"

        file_body = (
            f"# Skill Proposal: {proposal_id}\n\n"
            f"- **Status:** PENDING APPROVAL (Demo / Review before Live)\n"
            f"- **Diagnosis:** {proposal.diagnosis}\n"
            f"- **Hypothesis:** {proposal.hypothesis}\n"
            f"- **Expected Impact:** {proposal.expected_impact}\n\n"
            f"## Suggested `.env` Parameter Notes\n{notes}\n\n"
            "---\n\n"
            f"{proposal.proposed_skill_markdown}\n"
        )
        proposal_path.write_text(file_body, encoding="utf-8")
        self.storage.save_skill_proposal(proposal_id, proposal_path, proposal)
        return proposal_id, proposal_path, proposal

    def promote_proposal(self, proposal_id: str) -> Path:
        """Promote an approved proposal to active skill, backing up the previous version."""
        row = self.storage.get_proposal(proposal_id)
        if row is None:
            raise ValueError(f"Proposal '{proposal_id}' tidak ditemukan.")

        proposal = SkillProposal.model_validate_json(row["payload_json"])
        if self.settings.active_skill_path.exists():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
            backup_path = self.settings.backups_dir / f"xauusd_h1_m5_m1_{stamp}.md"
            shutil.copy2(self.settings.active_skill_path, backup_path)

        self.settings.active_skill_path.write_text(
            proposal.proposed_skill_markdown, encoding="utf-8"
        )
        self.storage.mark_proposal_status(proposal_id, "APPROVED")
        return self.settings.active_skill_path

    def apply_lesson_to_skill(self, lesson: dict[str, Any]) -> bool:
        """Append an auto-learned rule into the target skill's Markdown & safe params."""
        skill_mgr = SkillManager(self.settings)
        target_id = str(lesson.get("target_skill_id") or "smc")
        valid_ids = {c["id"] for c in skill_mgr.list_categories()}
        if target_id not in valid_ids:
            target_id = "smc" if "smc" in valid_ids else next(iter(valid_ids))

        cat = skill_mgr.get_category(target_id)
        md = str(cat.get("markdown") or "")
        lesson_id = str(lesson["lesson_id"])
        marker = f"[{lesson_id}]"
        if marker in md:
            return False

        header = "## Auto-Learned Market Lessons (Development Agent)"
        stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        bullet = (
            f"- **{marker} ({stamp}) [{lesson['pattern_type']}] {lesson['title']}:** "
            f"{lesson['rule_adjustment']} *(Bukti: {lesson['evidence_summary']})*\n"
        )
        if header in md:
            new_md = md.rstrip() + "\n" + bullet
        else:
            new_md = md.rstrip() + f"\n\n{header}\n{bullet}"

        param_updates: dict[str, Any] = {}
        pat = str(lesson.get("pattern_type") or "").upper()
        cur_params = dict(cat.get("params") or {})

        # Tightening parameter safeguards only — never loosen hard risk limits
        if target_id == "smc" and pat in {"OB_FAKEOUT_SWEEP", "LOW_WINRATE_GUARD", "SIDE_IMBALANCE_TRAP"}:
            param_updates["require_ob_fvg_overlap"] = True
            param_updates["check_opposing_m5"] = True
            if pat != "OB_FAKEOUT_SWEEP":
                param_updates["require_htf_alignment"] = True
        elif target_id == "snr" and pat in {"FALSE_BOUNCE_SNR", "LOW_WINRATE_GUARD"}:
            param_updates["require_bounce_confirmation"] = True
        elif target_id == "price_action" and pat in {"WICK_WHIPSAW_PA", "LOW_WINRATE_GUARD"}:
            cur_ratio = float(cur_params.get("min_wick_ratio", 1.6))
            param_updates["min_wick_ratio"] = round(min(2.4, cur_ratio + 0.15), 2)
        elif target_id == "candlestick_patterns" and pat in {"WICK_WHIPSAW_PA", "LOW_WINRATE_GUARD", "SIDE_IMBALANCE_TRAP"}:
            param_updates["require_trend_context"] = True
            cur_ratio = float(cur_params.get("min_wick_ratio", 2.0))
            param_updates["min_wick_ratio"] = round(min(2.5, cur_ratio + 0.1), 2)
        elif target_id == "chart_patterns" and pat in {"LOW_WINRATE_GUARD", "SIDE_IMBALANCE_TRAP", "OVERTRADING_CLUSTER"}:
            param_updates["require_htf_alignment"] = True
        elif target_id == "rbr_dbd" and pat in {"LOW_WINRATE_GUARD", "SIDE_IMBALANCE_TRAP", "OVERTRADING_CLUSTER"}:
            param_updates["agg_require_htf_alignment"] = True
            param_updates["agg_require_retest"] = True
        elif target_id == "strict_execution_rules" and pat in {"LOW_WINRATE_GUARD", "OB_FAKEOUT_SWEEP"}:
            param_updates["require_fresh_poi"] = True

        skill_mgr.update_category(
            target_id,
            params=param_updates or None,
            markdown=new_md,
        )
        return True

    def _collect_audit_trades(
        self,
        *,
        valid_ids: set[str],
        external_trades: Optional[list[dict[str, Any]]] = None,
    ) -> tuple[list[dict[str, Any]], str]:
        """Collect closed trades across live scalp DB, live MT5 deals, cached PnL snapshots, and backtest."""
        eff = self.storage.get_effectiveness_metrics(limit=150)
        scalp_closed = [r for r in eff.get("recent_trades", []) if r.get("status") == "CLOSED"]

        merged: list[dict[str, Any]] = []
        seen_keys: set[tuple[str, str]] = set()
        sources_used: list[str] = []

        if scalp_closed:
            sources_used.append("live_scalp")
            for r in scalp_closed:
                ticket_s = str(r.get("ticket") or "")
                time_s = str(r.get("closed_at_utc") or r.get("opened_at_utc") or "")
                seen_keys.add((ticket_s, time_s[:16]))
                merged.append(dict(r))

        # External live MT5 deals + cached latest PnL recent_trades
        mt5_pool: list[dict[str, Any]] = []
        if external_trades:
            mt5_pool.extend(dict(t) for t in external_trades)
        else:
            latest_pnl = self.storage.get_latest_pnl()
            if latest_pnl and latest_pnl.recent_trades:
                mt5_pool.extend(t.model_dump() for t in latest_pnl.recent_trades)

        mt5_added = 0
        for t in mt5_pool:
            ticket_s = str(t.get("ticket") or t.get("order_id") or "")
            time_s = str(t.get("time_utc") or "")
            if ticket_s and (ticket_s, time_s[:16]) in seen_keys:
                continue
            seen_keys.add((ticket_s, time_s[:16]))
            pnl_val = float(t.get("net_pnl") or t.get("profit") or 0.0)
            cm = str(t.get("comment") or "")
            cid = _infer_category_from_comment(cm, valid_ids)
            merged.append(
                {
                    "ticket": int(t.get("ticket") or 0),
                    "strategy_category": cid,
                    "side": str(t.get("side") or "").upper(),
                    "volume": float(t.get("volume") or 0.0),
                    "net_pnl": pnl_val,
                    "hold_seconds": 120.0,
                    "exit_reason": "TP_HIT" if pnl_val > 0 else ("SL_HIT" if pnl_val < 0 else "CLOSED"),
                    "closed_at_utc": time_s,
                    "comment": cm,
                }
            )
            mt5_added += 1
        if mt5_added > 0:
            sources_used.append("mt5_history")

        # Fallback to backtest history if no live/MT5 trades exist
        if not merged:
            bt_records = self.storage.get_backtest_trades(days=120)
            if bt_records:
                sources_used.append("backtest_history")
                for rec in bt_records[:250]:
                    cm = str(rec.comment or "")
                    cid = _infer_category_from_comment(cm, valid_ids)
                    reason = cm.split("]", 1)[1].strip() if "]" in cm else "CLOSED"
                    merged.append(
                        {
                            "ticket": rec.ticket,
                            "strategy_category": cid,
                            "side": str(rec.side).upper(),
                            "volume": float(rec.volume),
                            "net_pnl": rec.net_pnl,
                            "hold_seconds": 60.0,
                            "exit_reason": reason or "CLOSED",
                            "closed_at_utc": rec.time_utc,
                            "comment": cm,
                        }
                    )

        source_label = "+".join(sources_used) if sources_used else "system_audit"
        return merged, source_label

    def run_self_learning(
        self,
        *,
        auto_apply: bool = True,
        use_llm: bool = True,
        external_trades: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        """Audit live MT5 deals, scalp history, backtests, and cycles to detect traps & adapt skills."""
        self.storage.update_agent_status(
            "development",
            "WORKING",
            "Menganalisis riwayat order MT5, pola fakeout/whipsaw & performa skill...",
        )
        skill_mgr = SkillManager(self.settings)
        all_cats = skill_mgr.list_categories()
        valid_ids = {c["id"] for c in all_cats}
        entry_ids = [c["id"] for c in all_cats if c.get("enabled") and c["id"] not in MANAGEMENT_CATEGORY_IDS]
        default_target = entry_ids[0] if entry_ids else "smc"

        closed_live, source_label = self._collect_audit_trades(
            valid_ids=valid_ids,
            external_trades=external_trades,
        )

        by_cat: dict[str, list[dict[str, Any]]] = {}
        for r in closed_live:
            cid = str(r.get("strategy_category") or default_target)
            by_cat.setdefault(cid, []).append(r)

        candidates: list[dict[str, Any]] = []

        def _make_id(target: str, pat: str, salt: str) -> str:
            digest = hashlib.sha1(f"{target}:{pat}:{salt}".encode("utf-8")).hexdigest()[:8]
            return f"lsn_{target}_{pat.lower()[:12]}_{digest}"

        # 1. Deterministic Per-Category Pattern Detection
        for cid, rows in by_cat.items():
            target_id = cid if cid in valid_ids else default_target
            sl_rows = [
                r for r in rows
                if str(r.get("exit_reason") or "").upper() == "SL_HIT" or float(r.get("net_pnl") or 0.0) < 0
            ]
            explicit_fast_sl = [
                r for r in rows
                if str(r.get("exit_reason") or "").upper() == "SL_HIT"
                and float(r.get("hold_seconds") or 999) <= 180.0
            ]
            stag_rows = [
                r for r in rows if "TIME_STOP" in str(r.get("exit_reason") or "").upper()
            ]
            wins = [r for r in rows if float(r.get("net_pnl") or 0.0) > 0]
            total = len(rows)
            wr = round((len(wins) / total) * 100.0, 1) if total else 0.0
            net_cat = round(sum(float(r.get("net_pnl") or 0.0) for r in rows), 2)

            if target_id in ("smc", "strict_execution_rules") and len(explicit_fast_sl) >= 2:
                tickets = [int(r.get("ticket") or 0) for r in explicit_fast_sl[:8]]
                candidates.append(
                    {
                        "lesson_id": _make_id(target_id, "OB_FAKEOUT_SWEEP", str(len(explicit_fast_sl) // 2)),
                        "target_skill_id": target_id,
                        "pattern_type": "OB_FAKEOUT_SWEEP",
                        "title": "Deteksi Tipuan Order Block (OB Fakeout / Liquidity Sweep SL)",
                        "evidence_summary": (
                            f"{len(explicit_fast_sl)} order {target_id.upper()} terkena SL cepat (<=180s) "
                            f"dari {total} trade ({source_label}, WR {wr}%)."
                        ),
                        "rule_adjustment": (
                            "Waspadai OB induksi/tipuan yang menyapu SL: wajib tunggu konfirmasi Liquidity Sweep "
                            "+ candle close kembali di dalam zona OB (CHoCH/overlap FVG) dan hindari opposing OB M5 sebelum entry."
                        ),
                        "source_tickets": tickets,
                    }
                )
            elif target_id == "snr" and len(sl_rows) >= 2:
                tickets = [int(r.get("ticket") or 0) for r in sl_rows[:8]]
                candidates.append(
                    {
                        "lesson_id": _make_id(target_id, "FALSE_BOUNCE_SNR", str(len(sl_rows) // 2)),
                        "target_skill_id": target_id,
                        "pattern_type": "FALSE_BOUNCE_SNR",
                        "title": "False Bounce / Stop-Hunt di Area Support & Resistance",
                        "evidence_summary": (
                            f"{len(sl_rows)} order SNR rugi/SL dari {total} trade ({source_label}, WR {wr}%)."
                        ),
                        "rule_adjustment": (
                            "Aktifkan konfirmasi pantulan (require_bounce_confirmation=true) dan hindari entry pada "
                            "sentuhan pertama saat candle impulsif masih menembus level SNR."
                        ),
                        "source_tickets": tickets,
                    }
                )
            elif target_id in ("price_action", "candlestick_patterns") and len(sl_rows) >= 3 and wr < 52.0:
                tickets = [int(r.get("ticket") or 0) for r in sl_rows[:8]]
                candidates.append(
                    {
                        "lesson_id": _make_id(target_id, "WICK_WHIPSAW_PA", str(len(sl_rows) // 3)),
                        "target_skill_id": target_id,
                        "pattern_type": "WICK_WHIPSAW_PA",
                        "title": "Whipsaw Candle Rejection / Sinyal Candlestick Kontra-Tren",
                        "evidence_summary": (
                            f"{len(sl_rows)} loss pada {target_id} ({total} trade, WR {wr}%, {source_label})."
                        ),
                        "rule_adjustment": (
                            "Perketat rasio wick candlestick & wajibkan konteks tren (require_trend_context=true); "
                            "utamakan pola dekat zona POI/SNR searah bias HTF."
                        ),
                        "source_tickets": tickets,
                    }
                )

            if len(stag_rows) >= 3:
                tickets = [int(r.get("ticket") or 0) for r in stag_rows[:8]]
                candidates.append(
                    {
                        "lesson_id": _make_id(target_id, "STAGNANT_CHOP_TRAP", str(len(stag_rows) // 3)),
                        "target_skill_id": target_id,
                        "pattern_type": "STAGNANT_CHOP_TRAP",
                        "title": "Zona Sideways / Stagnan Memicu Time-Stop Berulang",
                        "evidence_summary": (
                            f"{len(stag_rows)} order keluar via Time-Stop pada {target_id.upper()} ({source_label})."
                        ),
                        "rule_adjustment": (
                            "Hindari entry saat volatilitas M1/M5 menyempit atau harga bolak-balik di sekitar EMA; "
                            "tunggu ekspansi impulsif terlebih dahulu."
                        ),
                        "source_tickets": tickets,
                    }
                )

            # Universal Low-Winrate Guard across all active skills (including MT5 real history, RBR/DBD, Chart Patterns)
            if total >= 4 and (wr < 45.0 or (len(sl_rows) >= 3 and net_cat < 0)):
                tickets = [int(r.get("ticket") or 0) for r in sl_rows[:8]]
                candidates.append(
                    {
                        "lesson_id": _make_id(target_id, "LOW_WINRATE_GUARD", f"{total // 4}_{int(wr // 10)}"),
                        "target_skill_id": target_id,
                        "pattern_type": "LOW_WINRATE_GUARD",
                        "title": f"Filter Ketat Winrate Rendah pada {target_id.upper()}",
                        "evidence_summary": (
                            f"Audit {total} trade {target_id}: WR {wr}%, Net {net_cat:+.2f} ({source_label})."
                        ),
                        "rule_adjustment": (
                            "Aktifkan penyaringan tren HTF (require_htf_alignment=true) & wajibkan konfirmasi "
                            "candle/retest sebelum entry untuk memangkas false signal."
                        ),
                        "source_tickets": tickets,
                    }
                )

        # 2. Global Portfolio-Level Audits across closed_live (BUY vs SELL skew + high-WR edge)
        if len(closed_live) >= 4:
            for side_tag in ("BUY", "SELL"):
                side_rows = [r for r in closed_live if str(r.get("side") or "").upper() == side_tag]
                if len(side_rows) >= 4:
                    swins = sum(1 for r in side_rows if float(r.get("net_pnl") or 0.0) > 0)
                    swr = round((swins / len(side_rows)) * 100.0, 1)
                    snet = round(sum(float(r.get("net_pnl") or 0.0) for r in side_rows), 2)
                    if swr <= 30.0 and snet < 0:
                        target_skew = "chart_patterns" if "chart_patterns" in valid_ids else default_target
                        candidates.append(
                            {
                                "lesson_id": _make_id(target_skew, "SIDE_IMBALANCE_TRAP", f"{side_tag}_{len(side_rows) // 4}"),
                                "target_skill_id": target_skew,
                                "pattern_type": "SIDE_IMBALANCE_TRAP",
                                "title": f"Ketidakseimbangan Arah {side_tag} Melawan Arus Utama",
                                "evidence_summary": (
                                    f"Posisi {side_tag} mencatat {len(side_rows)} trade dengan WR {swr}% & Net {snet:+.2f} ({source_label})."
                                ),
                                "rule_adjustment": (
                                    f"Batasi entry {side_tag} saat struktur H1 berlawanan; wajibkan HTF alignment "
                                    "dan hindari counter-trend setup tanpa konfirmasi liquidity sweep kuat."
                                ),
                                "source_tickets": [int(r.get("ticket") or 0) for r in side_rows[:6]],
                            }
                        )

            total_wins = sum(1 for r in closed_live if float(r.get("net_pnl") or 0.0) > 0)
            overall_wr = round((total_wins / len(closed_live)) * 100.0, 1)
            overall_net = round(sum(float(r.get("net_pnl") or 0.0) for r in closed_live), 2)
            if not candidates and overall_wr >= 55.0 and overall_net > 0:
                best_cid = max(
                    by_cat.items(),
                    key=lambda kv: sum(float(x.get("net_pnl") or 0.0) for x in kv[1]),
                )[0]
                target_edge = best_cid if best_cid in valid_ids else default_target
                candidates.append(
                    {
                        "lesson_id": _make_id(target_edge, "WIN_EDGE_REINFORCE", str(len(closed_live) // 5)),
                        "target_skill_id": target_edge,
                        "pattern_type": "WIN_EDGE",
                        "title": f"Konsistensi Edge Positif ({overall_wr}% WR)",
                        "evidence_summary": (
                            f"Audit {len(closed_live)} trade ({source_label}): WR {overall_wr}%, Total Net {overall_net:+.2f}."
                        ),
                        "rule_adjustment": (
                            "Pertahankan disiplin eksekusi searah struktur dominan, kunci BE+ tepat waktu, dan "
                            "optimalkan TP Trailing / Smart Layering hanya saat momentum berjalan searah."
                        ),
                        "source_tickets": [],
                    }
                )

        # 3. Proactive Market & Playbook Audit when zero closed trades exist anywhere yet
        smc_state = self.storage.get_smc_state() or {}
        latest_news = self.storage.get_latest_news()
        if not closed_live and not candidates:
            h1_b = smc_state.get("h1_bias", "NEUTRAL")
            m5_b = smc_state.get("m5_bias", "NEUTRAL")
            news_info = f"{latest_news.risk_level}/{latest_news.macro_bias}" if latest_news else "BELUM_DIPINDAI"
            candidates.append(
                {
                    "lesson_id": _make_id(default_target, "PROACTIVE_AUDIT", f"{h1_b}_{m5_b}"),
                    "target_skill_id": default_target,
                    "pattern_type": "PROACTIVE_AUDIT",
                    "title": f"Audit Kesiapan Live Market (H1={h1_b}, M5={m5_b})",
                    "evidence_summary": (
                        f"Belum ada histori close order; kondisi live H1={h1_b}, M5={m5_b}, News={news_info}."
                    ),
                    "rule_adjustment": (
                        "Prioritaskan entry searah bias dominan H1/M5 setelah konfirmasi candle tertutup + spread terkendali; "
                        "hindari kejar harga sebelum konfirmasi retest atau breakout valid."
                    ),
                    "source_tickets": [],
                }
            )

        # 4. Optional LLM Deep Audit (runs on trades OR live context; never silently breaks offline fallback)
        used_llm = False
        llm_error: Optional[str] = None
        if use_llm and self.gemini is not None:
            try:
                digest_ctx = {
                    "source": source_label,
                    "total_analyzed": len(closed_live),
                    "recent_losses": [
                        r for r in closed_live if float(r.get("net_pnl") or 0.0) < 0
                    ][:25],
                    "recent_wins": [
                        r for r in closed_live if float(r.get("net_pnl") or 0.0) > 0
                    ][:15],
                    "live_market_smc": smc_state,
                    "latest_news": latest_news.model_dump() if latest_news else None,
                    "recent_cycles": self.storage.get_recent_cycles(limit=8),
                    "available_skills": sorted(valid_ids),
                }
                with llm_agent("development", "self_learning"):
                    batch = self.gemini.generate_structured(
                        model=self.settings.gemini_brain_model,
                        system_instruction=(
                            "Anda adalah Autonomous Trading Development Agent. Analisa histori order loss & win "
                            "serta konteks market live (termasuk OB fakeout, SL sweep, whipsaw, RBR/DBD breakout, dan bias arah). "
                            "Hasilkan 1-2 pelajaran JSON konkret dalam bahasa Indonesia di field `lessons`, di mana setiap item "
                            "memiliki key: target_skill_id, pattern_type, title, evidence_summary, rule_adjustment."
                        ),
                        prompt=json.dumps(digest_ctx, indent=2, default=str),
                        schema_model=AutoLessonBatch,
                        temperature=0.25,
                    )
                used_llm = True
                for item in batch.lessons[:2]:
                    tid = item.target_skill_id if item.target_skill_id in valid_ids else default_target
                    candidates.append(
                        {
                            "lesson_id": _make_id(tid, item.pattern_type, item.title[:32]),
                            "target_skill_id": tid,
                            "pattern_type": item.pattern_type.upper()[:30],
                            "title": item.title,
                            "evidence_summary": item.evidence_summary,
                            "rule_adjustment": item.rule_adjustment,
                            "source_tickets": [],
                        }
                    )
            except Exception as exc:
                llm_error = f"{type(exc).__name__}: {str(exc)[:180]}"
                logger.warning("[SelfLearning] LLM enrichment fallback ke aturan deterministik: %s", llm_error)

        saved_lessons: list[dict[str, Any]] = []
        applied_count = 0
        for cand in candidates:
            applied = False
            if auto_apply:
                applied = self.apply_lesson_to_skill(cand)
                if applied:
                    applied_count += 1
            cand["auto_applied"] = applied or auto_apply
            saved_lessons.append(self.storage.save_agent_lesson(cand))

        mode_note = "AI + Deterministik" if used_llm else "Deterministik"
        summary_msg = (
            f"Audit {len(closed_live)} trade ({source_label} · {mode_note}): "
            f"{len(saved_lessons)} pelajaran disimpan, {applied_count} adaptasi baru diterapkan ke skill."
        )
        if llm_error and use_llm:
            summary_msg += f" (Catatan AI: {llm_error})"

        self.storage.update_agent_status(
            "development",
            "ACTIVE",
            "Memantau hasil trade & siap melakukan riset adaptasi skill otomatis",
            last_output=summary_msg[:180],
        )
        return {
            "analyzed_trades": len(closed_live),
            "source": source_label,
            "used_llm": used_llm,
            "llm_error": llm_error,
            "lessons_created": len(saved_lessons),
            "skills_adapted": applied_count,
            "lessons": saved_lessons,
            "summary": summary_msg,
        }
