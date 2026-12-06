"""Agent 2: Multi-Timeframe Market Analyst Agent (H1 -> M5 -> M1) for XAUUSD."""

from __future__ import annotations

import json
from typing import Any, Optional

from config import Settings
from gemini_client import GeminiStructuredClient
from models import MarketSnapshot, NewsAssessment, TradeSignal
from skill_manager import SkillManager


SYSTEM_INSTRUCTION = """You are the Senior XAUUSD Technical Analyst & Execution Agent.
You strictly follow the Active Trading Skill Playbook provided in the prompt (including STRICT EXECUTION RULES when enabled).
You analyze multi-timeframe data in top-down order: H4 (macro bias EMA 50/200 & ATR filter when available) -> H1 (POI/OB/Golden Pocket) -> M15/M5 (liquidity sweep, CHoCH, structure) -> M1 (precision execution trigger).

Critical discipline rules:
1. Default to action='WAIT' unless the higher-timeframe macro bias, POI, and micro trigger genuinely align according to the Active Skill Playbook and Risk-to-Reward >= 1:2 (or playbook minimum).
2. Never force a trade in choppy/ranging conditions with unclear invalidation or > 3x ATR overextension.
3. For BUY: entry_price = current Ask, stop_loss < entry_price, take_profit > entry_price.
4. For SELL: entry_price = current Bid, stop_loss > entry_price, take_profit < entry_price.
5. Respect Stop Loss placement logic based on structure and ATR (never ridiculously tight < $1.50 on Gold)."""


class MarketAnalystAgent:
    """Reads active skill playbook + H1/M5/M1 market snapshot and outputs structured TradeSignal."""

    def __init__(self, settings: Settings, gemini: GeminiStructuredClient) -> None:
        self.settings = settings
        self.gemini = gemini
        self.skill_manager = SkillManager(settings)

    def load_active_skill(self) -> str:
        return self.skill_manager.build_combined_conservative_playbook()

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
            "Analyze XAUUSD top-down (H4 -> H1 -> M15/M5 -> M1) using the Active Skill Playbook above "
            "and return your TradeSignal JSON."
        )
        return self.gemini.generate_structured(
            model=self.settings.gemini_analyst_model,
            system_instruction=SYSTEM_INSTRUCTION,
            prompt=prompt,
            schema_model=TradeSignal,
            temperature=0.15,
        )
