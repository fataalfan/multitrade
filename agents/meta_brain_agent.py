"""Agent 5: Meta-Brain / Skill Developer Agent that evolves the XAUUSD analytical playbook."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional
import hashlib
from pydantic import BaseModel, Field

from config import Settings
from gemini_client import GeminiStructuredClient
from models import PnLSnapshot, SkillProposal
from skill_manager import SkillManager
from storage import BotStorage


class AutoLessonItem(BaseModel):
    """Structured autonomous lesson produced by the Development Agent."""

    target_skill_id: str = Field(description="Skill ID to adapt, e.g. smc, snr, price_action, momentum_ema, strict_execution_rules.")
    pattern_type: str = Field(description="Short tag like OB_FAKEOUT_SWEEP, FALSE_BOUNCE, CHOPPY_WHIPSAW, WIN_EDGE.")
    title: str = Field(description="Concise Indonesian title of the market trap or edge discovered.")
    evidence_summary: str = Field(description="Concrete data evidence from recent executed/historical trades.")
    rule_adjustment: str = Field(description="Actionable rule change to apply to the skill playbook.")


class AutoLessonBatch(BaseModel):
    lessons: list[AutoLessonItem] = Field(default_factory=list)


SYSTEM_INSTRUCTION = """You are the Meta-Brain Quantitative Research & Skill Developer Agent.
Your job is to inspect the bot's recent XAUUSD (H1/M5/M1) trade execution logs, PnL metrics, and the current Active Analytical Skill Playbook, then propose targeted, high-precision improvements to the playbook.

Important rules:
1. Never loosen hard risk rules (never recommend removing SL, increasing leverage, or martingaling).
2. Focus on improving signal quality: trend alignment (H1), pullback discipline (M5), entry timing (M1), ATR-based stop loss sizing, session filtering, and avoiding low-quality chop.
3. Preserve a clear, structured Markdown format for `proposed_skill_markdown` so the Market Analyst Agent can follow it deterministically.
4. Keep changes surgical and justified directly by the data."""


class MetaBrainAgent:
    """Reviews PnL + cycle history and generates sandboxed skill improvement proposals."""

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
            raise RuntimeError("GeminiStructuredClient belum diinisialisasi untuk Meta-Brain.")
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
            f"{json.dumps(context, indent=2)}\n\n"
            "Diagnose weaknesses or missed filters in the current playbook and output a SkillProposal JSON."
        )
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
        if target_id == "smc" and pat == "OB_FAKEOUT_SWEEP":
            param_updates["require_ob_fvg_overlap"] = True
            param_updates["check_opposing_m5"] = True
        elif target_id == "snr" and pat == "FALSE_BOUNCE_SNR":
            param_updates["require_bounce_confirmation"] = True
        elif target_id == "price_action" and pat == "WICK_WHIPSAW_PA":
            cur_ratio = float(cur_params.get("min_wick_ratio", 1.6))
            param_updates["min_wick_ratio"] = round(min(2.4, cur_ratio + 0.15), 2)

        skill_mgr.update_category(
            target_id,
            params=param_updates or None,
            markdown=new_md,
        )
        return True

    def run_self_learning(
        self,
        *,
        auto_apply: bool = True,
        use_llm: bool = True,
    ) -> dict[str, Any]:
        """Audit executed & historical trades to learn from traps (e.g. OB fakeout / SL sweep) and adapt skills."""
        self.storage.update_agent_status(
            "development",
            "WORKING",
            "Menganalisis riwayat order untuk mendeteksi pola OB fakeout, SL sweep & whipsaw...",
        )
        skill_mgr = SkillManager(self.settings)
        valid_ids = {c["id"] for c in skill_mgr.list_categories()}

        eff = self.storage.get_effectiveness_metrics(limit=100)
        closed_live = [r for r in eff.get("recent_trades", []) if r.get("status") == "CLOSED"]
        source_label = "live_scalp"

        # Fallback to backtest history if live scalp closed trades are still empty
        if not closed_live:
            bt_records = self.storage.get_backtest_trades(days=120)
            if bt_records:
                source_label = "backtest_history"
                for rec in bt_records[:250]:
                    # Comment format: [BACKTEST:<cat>] <exit_reason>
                    cat_id = "smc"
                    reason = "CLOSED"
                    cm = str(rec.comment or "")
                    if cm.startswith("[BACKTEST:") and "]" in cm:
                        head, tail = cm.split("]", 1)
                        cat_id = head.replace("[BACKTEST:", "").strip() or "smc"
                        reason = tail.strip() or "CLOSED"
                    closed_live.append(
                        {
                            "ticket": rec.ticket,
                            "strategy_category": cat_id,
                            "side": rec.side,
                            "net_pnl": rec.net_pnl,
                            "hold_seconds": 60.0,
                            "exit_reason": reason,
                        }
                    )

        by_cat: dict[str, list[dict[str, Any]]] = {}
        for r in closed_live:
            cid = str(r.get("strategy_category") or "smc")
            by_cat.setdefault(cid, []).append(r)

        candidates: list[dict[str, Any]] = []

        def _make_id(target: str, pat: str, salt: str) -> str:
            digest = hashlib.sha1(f"{target}:{pat}:{salt}".encode("utf-8")).hexdigest()[:8]
            return f"lsn_{target}_{pat.lower()[:12]}_{digest}"

        # Deterministic Pattern Detection (always works even offline)
        for cid, rows in by_cat.items():
            target_id = cid if cid in valid_ids else "smc"
            sl_rows = [r for r in rows if str(r.get("exit_reason") or "").upper() == "SL_HIT"]
            fast_sl = [r for r in sl_rows if float(r.get("hold_seconds") or 999) <= 180.0]
            stag_rows = [
                r for r in rows if "TIME_STOP" in str(r.get("exit_reason") or "").upper()
            ]
            wins = [r for r in rows if float(r.get("net_pnl") or 0.0) > 0]
            total = len(rows)
            wr = round((len(wins) / total) * 100.0, 1) if total else 0.0

            if target_id in ("smc", "strict_execution_rules") and len(fast_sl) >= 2:
                tickets = [int(r.get("ticket") or 0) for r in fast_sl[:8]]
                candidates.append(
                    {
                        "lesson_id": _make_id(target_id, "OB_FAKEOUT_SWEEP", str(len(fast_sl) // 2)),
                        "target_skill_id": target_id,
                        "pattern_type": "OB_FAKEOUT_SWEEP",
                        "title": "Deteksi Tipuan Order Block (OB Fakeout / Liquidity Sweep SL)",
                        "evidence_summary": (
                            f"{len(fast_sl)} order {target_id.upper()} terkena SL cepat (<=180s) "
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
                            f"{len(sl_rows)} order SNR terkena SL dari {total} trade ({source_label}, WR {wr}%)."
                        ),
                        "rule_adjustment": (
                            "Aktifkan konfirmasi pantulan (require_bounce_confirmation=true) dan hindari entry pada "
                            "sentuhan pertama saat candle impulsif masih menembus level SNR."
                        ),
                        "source_tickets": tickets,
                    }
                )
            elif target_id == "price_action" and len(sl_rows) >= 3 and wr < 52.0:
                tickets = [int(r.get("ticket") or 0) for r in sl_rows[:8]]
                candidates.append(
                    {
                        "lesson_id": _make_id(target_id, "WICK_WHIPSAW_PA", str(len(sl_rows) // 3)),
                        "target_skill_id": target_id,
                        "pattern_type": "WICK_WHIPSAW_PA",
                        "title": "Whipsaw Candle Rejection / Pin Bar Lemah",
                        "evidence_summary": (
                            f"{len(sl_rows)} SL hit pada Price Action ({total} trade, WR {wr}%, {source_label})."
                        ),
                        "rule_adjustment": (
                            "Perketat rasio ekor Pin Bar (min_wick_ratio naik bertahap) dan prioritaskan "
                            "Engulfing/Pin Bar yang muncul dekat zona POI/SNR searah bias HTF."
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

        # Optional Gemini enrichment when API client is available and trade data exists
        if use_llm and self.gemini is not None and closed_live:
            try:
                digest_ctx = {
                    "source": source_label,
                    "total_analyzed": len(closed_live),
                    "recent_losses": [
                        r for r in closed_live if float(r.get("net_pnl") or 0.0) < 0
                    ][:20],
                    "recent_wins": [
                        r for r in closed_live if float(r.get("net_pnl") or 0.0) > 0
                    ][:10],
                    "available_skills": sorted(valid_ids),
                }
                batch = self.gemini.generate_structured(
                    model=self.settings.gemini_brain_model,
                    system_instruction=(
                        "Anda adalah Autonomous Trading Development Agent. Pelajari histori trade loss & win "
                        "(khususnya kasus OB fakeout / liquidity sweep SL, false breakout, atau whipsaw) "
                        "dan hasilkan 1-2 pelajaran konkret dalam bahasa Indonesia yang aman untuk diadaptasi ke skill."
                    ),
                    prompt=json.dumps(digest_ctx, indent=2),
                    schema_model=AutoLessonBatch,
                    temperature=0.25,
                )
                for item in batch.lessons[:2]:
                    tid = item.target_skill_id if item.target_skill_id in valid_ids else "smc"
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
            except Exception:
                pass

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

        summary_msg = (
            f"Audit {len(closed_live)} trade ({source_label}): "
            f"{len(saved_lessons)} pelajaran disimpan, {applied_count} adaptasi baru diterapkan ke skill."
        )
        self.storage.update_agent_status(
            "development",
            "ACTIVE",
            "Memantau hasil trade & siap melakukan riset adaptasi skill otomatis",
            last_output=summary_msg,
        )
        return {
            "analyzed_trades": len(closed_live),
            "source": source_label,
            "lessons_created": len(saved_lessons),
            "skills_adapted": applied_count,
            "lessons": saved_lessons,
            "summary": summary_msg,
        }
