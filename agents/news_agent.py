"""Agent 1: Research News & Macro Calendar Agent for XAUUSD."""

from __future__ import annotations

import hashlib
import json
import logging
import xml.etree.ElementTree as ET
from datetime import datetime, timedelta, timezone
from typing import Any, Optional

import requests

from config import Settings
from gemini_client import GeminiStructuredClient, llm_agent
from models import NewsAssessment

logger = logging.getLogger("xauusd_bot.news")

FF_CALENDAR_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
GOLD_NEWS_RSS_URL = (
    "https://news.google.com/rss/search?"
    "q=XAUUSD+OR+%22gold+price%22+OR+%22Federal+Reserve%22&hl=en-US&gl=US&ceid=US:en"
)
_CALENDAR_CACHE: dict[str, Any] = {"fetched_at": None, "events": []}

SYSTEM_INSTRUCTION = """You are the Macro & News Research Agent for an XAUUSD (Gold) algorithmic trading desk.
Your job is to evaluate the live economic calendar and recent financial headlines provided to you.
Focus specifically on high-impact USD and Gold drivers:
- US economic releases today (NFP, CPI, Core PCE, PPI, FOMC rate decisions, Powell speeches, ISM, Retail Sales, Jobless Claims)
- US Dollar Index (DXY) and US 10Y Treasury Yield direction
- Major geopolitical safe-haven catalysts affecting Gold

Rules for block_new_trades:
- Set block_new_trades=true and risk_level='BLACKOUT' ONLY if a Tier-1 US/Fed high-impact event is scheduled within ~30 minutes before or after the current UTC time, or breaking extreme volatility news is actively hitting Gold right now.
- Otherwise set block_new_trades=false and rate risk_level as LOW, MEDIUM, or HIGH accurately.
- Be factual and concise; never invent scheduled events."""


def fetch_economic_calendar_usd(now_utc: datetime, window_hours: int = 24) -> list[dict[str, str]]:
    """Fetch this week's ForexFactory calendar JSON (cached 25m to avoid 429) and filter USD events."""
    fetched_at = _CALENDAR_CACHE.get("fetched_at")
    if fetched_at is not None and (now_utc - fetched_at) < timedelta(minutes=25):
        return filter_usd_events(_CALENDAR_CACHE["events"], now_utc=now_utc, window_hours=window_hours)

    try:
        resp = requests.get(FF_CALENDAR_URL, timeout=10)
        resp.raise_for_status()
        events = resp.json()
        _CALENDAR_CACHE["fetched_at"] = now_utc
        _CALENDAR_CACHE["events"] = events
    except Exception:
        if _CALENDAR_CACHE["events"]:
            events = _CALENDAR_CACHE["events"]
        else:
            raise
    return filter_usd_events(events, now_utc=now_utc, window_hours=window_hours)


def filter_usd_events(
    events: list[dict[str, Any]],
    *,
    now_utc: datetime,
    window_hours: int = 24,
) -> list[dict[str, str]]:
    """Filter USD High/Medium impact calendar entries within +-window_hours of now_utc."""
    filtered: list[dict[str, str]] = []
    lower = now_utc - timedelta(hours=window_hours)
    upper = now_utc + timedelta(hours=window_hours)

    for ev in events:
        if str(ev.get("country", "")).upper() != "USD":
            continue
        impact = str(ev.get("impact", "")).strip()
        if impact not in {"High", "Medium"}:
            continue
        raw_date = str(ev.get("date", "")).strip()
        try:
            ev_dt = datetime.fromisoformat(raw_date).astimezone(timezone.utc)
        except ValueError:
            continue
        if lower <= ev_dt <= upper:
            filtered.append(
                {
                    "time_utc": ev_dt.strftime("%Y-%m-%d %H:%M UTC"),
                    "impact": impact,
                    "title": str(ev.get("title", "")),
                    "forecast": str(ev.get("forecast", "")),
                    "previous": str(ev.get("previous", "")),
                }
            )
    return sorted(filtered, key=lambda x: x["time_utc"])


def fetch_gold_news_headlines(limit: int = 8) -> list[dict[str, str]]:
    """Fetch recent Gold/USD macro headlines from Google News RSS."""
    resp = requests.get(GOLD_NEWS_RSS_URL, timeout=10)
    resp.raise_for_status()
    return parse_rss_headlines(resp.text, limit=limit)


def parse_rss_headlines(xml_text: str, limit: int = 8) -> list[dict[str, str]]:
    """Parse RSS XML items into a compact list of title/pubDate dicts."""
    root = ET.fromstring(xml_text)
    items: list[dict[str, str]] = []
    for item in root.findall("./channel/item")[:limit]:
        title = (item.findtext("title") or "").strip()
        pub_date = (item.findtext("pubDate") or "").strip()
        if title:
            items.append({"title": title, "published": pub_date})
    return items


def deterministic_news_from_feeds(
    now_utc: datetime,
    calendar_events: list[dict[str, str]],
    headlines: list[dict[str, str]],
    *,
    note: str = "",
) -> NewsAssessment:
    """Build a zero-token NewsAssessment from free calendar + RSS feeds."""
    imminent_high: list[str] = []
    upcoming: list[str] = []
    for ev in calendar_events:
        title = str(ev.get("title") or "")
        impact = str(ev.get("impact") or "")
        ts_str = str(ev.get("time_utc") or "")
        upcoming.append(f"{ts_str} [{impact}] {title}".strip())
        try:
            ev_dt = datetime.strptime(ts_str, "%Y-%m-%d %H:%M UTC").replace(tzinfo=timezone.utc)
            if impact == "High" and abs((ev_dt - now_utc).total_seconds()) <= 1800:
                imminent_high.append(title)
        except ValueError:
            pass
    for h in headlines[:4]:
        if h.get("title"):
            upcoming.append(str(h["title"]))

    if imminent_high:
        risk_lvl = "BLACKOUT"
        block = True
        summary = f"Tier-1 USD event dekat (±30m): {', '.join(imminent_high)}."
    elif any(ev.get("impact") == "High" for ev in calendar_events):
        risk_lvl = "HIGH"
        block = False
        summary = "Ada jadwal USD High-impact 24j ini (penilaian deterministik hemat token)."
    elif calendar_events:
        risk_lvl = "MEDIUM"
        block = False
        summary = "Kalender USD Medium-impact terpantau; tidak ada blackout Tier-1."
    else:
        risk_lvl = "LOW"
        block = False
        summary = "Kalender USD sepi; kondisi berita relatif tenang."
    if note:
        summary = f"{summary} ({note})"

    return NewsAssessment(
        timestamp_utc=now_utc.isoformat(),
        risk_level=risk_lvl,  # type: ignore[arg-type]
        macro_bias="NEUTRAL",
        block_new_trades=block,
        upcoming_events=upcoming[:8],
        sources_summary=summary,
    )


def compute_news_feed_hash(
    calendar_events: list[dict[str, str]],
    headlines: list[dict[str, str]],
) -> str:
    payload = json.dumps({"cal": calendar_events, "rss": headlines}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


class NewsResearchAgent:
    """Evaluates live macro catalysts and news blackout windows for XAUUSD."""

    def __init__(self, settings: Settings, gemini: Optional[GeminiStructuredClient]) -> None:
        self.settings = settings
        self.gemini = gemini

    def _run_with_free_feeds(
        self,
        now_utc: datetime,
        *,
        allow_llm: bool = True,
        cached_hash: str = "",
        previous: Optional[NewsAssessment] = None,
    ) -> tuple[NewsAssessment, str, bool]:
        calendar_events: list[dict[str, str]] = []
        headlines: list[dict[str, str]] = []

        try:
            calendar_events = fetch_economic_calendar_usd(now_utc, window_hours=24)
        except Exception as exc:
            logger.warning("Gagal mengambil ForexFactory calendar: %s", exc)

        try:
            headlines = fetch_gold_news_headlines(limit=8)
        except Exception as exc:
            logger.warning("Gagal mengambil Gold RSS headlines: %s", exc)

        feed_hash = compute_news_feed_hash(calendar_events, headlines)
        if cached_hash and feed_hash == cached_hash and previous is not None:
            refreshed = previous.model_copy(update={"timestamp_utc": now_utc.isoformat()})
            return refreshed, feed_hash, False

        if not allow_llm or self.gemini is None:
            return (
                deterministic_news_from_feeds(
                    now_utc,
                    calendar_events,
                    headlines,
                    note="mode hemat token" if not allow_llm else "offline",
                ),
                feed_hash,
                False,
            )

        feed_payload = {
            "current_time_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "usd_calendar_events_24h": calendar_events,
            "recent_gold_headlines": headlines,
        }
        prompt = (
            "Evaluate the live USD economic calendar and recent Gold/Fed headlines below.\n"
            f"{json.dumps(feed_payload, indent=2)}\n\n"
            "Return your NewsAssessment JSON."
        )
        with llm_agent("news_research", "macro_news"):
            res = self.gemini.generate_structured(
                model=self.settings.gemini_news_model,
                system_instruction=SYSTEM_INSTRUCTION,
                prompt=prompt,
                schema_model=NewsAssessment,
                tools=None,
                temperature=0.1,
            )
        return res, feed_hash, True

    def run(
        self,
        *,
        allow_llm: bool = True,
        cached_hash: str = "",
        previous: Optional[NewsAssessment] = None,
    ) -> NewsAssessment:
        now_utc = datetime.now(timezone.utc)
        self.last_feed_hash = ""
        self.last_used_llm = False
        if allow_llm and self.gemini is not None and self.settings.use_google_search_tool:
            prompt = (
                f"Current UTC time: {now_utc.strftime('%Y-%m-%d %H:%M UTC')}.\n"
                "Search for today's US high-impact economic calendar events and latest Gold (XAUUSD) "
                "macro catalysts (USD, Treasury yields, Fed commentary, geopolitics). "
                "Assess whether XAUUSD is currently in a news blackout window or safe for technical trading."
            )
            try:
                with llm_agent("news_research", "macro_news_search"):
                    res = self.gemini.generate_structured(
                        model=self.settings.gemini_news_model,
                        system_instruction=SYSTEM_INSTRUCTION,
                        prompt=prompt,
                        schema_model=NewsAssessment,
                        tools=[{"type": "google_search"}],
                        temperature=0.1,
                    )
                self.last_used_llm = True
                return res
            except Exception as exc:
                logger.warning(
                    "Google Search grounding gagal (%s). Beralih ke kalender ekonomi & RSS gratis.",
                    exc,
                )

        assessment, fhash, used_llm = self._run_with_free_feeds(
            now_utc,
            allow_llm=allow_llm,
            cached_hash=cached_hash,
            previous=previous,
        )
        self.last_feed_hash = fhash
        self.last_used_llm = used_llm
        return assessment
