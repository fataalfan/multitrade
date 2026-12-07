"""Agent 2: Multi-Timeframe Market Analyst Agent (H1 -> M5 -> M1) for XAUUSD."""

from __future__ import annotations

import json
from typing import Any, Optional

from config import Settings
from gemini_client import GeminiStructuredClient
from models import MarketSnapshot, NewsAssessment, TradeSignal
from skill_manager import SkillManager


BASE_SYSTEM_INSTRUCTION = """You are the Senior XAUUSD Technical Analyst & Execution Agent.
You strictly follow ONLY the Active Trading Skill Playbook provided in the prompt (do NOT apply rules from disabled skills).

Critical discipline rules:
1. Default to action='WAIT' unless the active skill criteria and confirmation triggers genuinely align with Risk-to-Reward >= {min_rr:.2f}.
2. Never force a trade in choppy/ranging conditions with unclear invalidation or > 3x ATR overextension.
3. For BUY: entry_price = current Ask, stop_loss < entry_price, take_profit > entry_price.
4. For SELL: entry_price = current Bid, stop_loss > entry_price, take_profit < entry_price.
5. Respect Stop Loss placement logic based on structure and ATR (never ridiculously tight < $1.50 on Gold)."""

STRICT_ADDON = (
    "\n6. STRICT EXECUTION RULES is currently ENABLED: validate H4 macro bias (EMA 50/200 & ATR filter) -> "
    "H1 Fresh POI/Golden Pocket -> M15 micro triggers (>=2/3) and enforce R:R >= 1:2."
)


class MarketAnalystAgent:
    """Reads active skill playbook + H1/M5/M1 market snapshot and outputs structured TradeSignal."""

    def __init__(self, settings: Settings, gemini: GeminiStructuredClient) -> None:
        self.settings = settings
        self.gemini = gemini
        self.skill_manager = SkillManager(settings)

    def load_active_skill(self) -> str:
        return self.skill_manager.build_combined_conservative_playbook()

    def build_system_instruction(self) -> str:
        instr = BASE_SYSTEM_INSTRUCTION.format(min_rr=float(self.settings.min_rr_ratio))
        try:
            strict_cat = self.skill_manager.get_registry_entry("strict_execution_rules")
            if strict_cat and strict_cat.get("enabled") and strict_cat.get("use_in_conservative"):
                instr += STRICT_ADDON
        except Exception:
            pass
        return instr

    def run(
        self,
        snapshot: MarketSnapshot,
        news: Optional[NewsAssessment],
        open_positions: list[dict[str, Any]],
    ) -> TradeSignal:
        skill_text = self.load_active_skill()
        payload = {
            "market_snapshot": snapshot.model_dump(),
            "news_assessment": news.model_dump() if news else None,
            "open_positions": open_positions,
        }
        prompt = (
            "### ACTIVE ANALYTICAL SKILL PLAYBOOK ###\n"
            f"{skill_text}\n\n"
            "### LIVE MARKET & NEWS CONTEXT (JSON) ###\n"
            f"{json.dumps(payload, indent=2)}\n\n"
            "Analyze XAUUSD using ONLY the Active Skill Playbook above "
            "and return your TradeSignal JSON."
        )
        return self.gemini.generate_structured(
            model=self.settings.gemini_analyst_model,
            system_instruction=self.build_system_instruction(),
            prompt=prompt,
            schema_model=TradeSignal,
            temperature=0.15,
        )
