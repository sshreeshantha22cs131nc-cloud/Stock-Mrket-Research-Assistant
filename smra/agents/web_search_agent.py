"""
Web Search Agent for SMRA.
Searches the internet for real-time stock news, analyst ratings, and market events.

Search priority:
  1. Tavily API  (if TAVILY_API_KEY is set — best quality, financial-focused)
  2. DuckDuckGo  (free, no key needed — always available)
  3. Mock data   (offline fallback)

Results are synthesised by the Groq/Anthropic/OpenAI LLM into a coherent answer.
"""

import os
import sys
import time
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))
from utils.helpers import sentiment_from_text, extract_ticker

# ── Simple TTL cache ────────────────────────────────────────────────────────
_cache: dict = {}
CACHE_TTL = 3600  # 1 hour


def _cache_get(key: str):
    entry = _cache.get(key)
    if entry and (time.time() - entry["ts"]) < CACHE_TTL:
        return entry["data"]
    return None


def _cache_set(key: str, data):
    _cache[key] = {"ts": time.time(), "data": data}


# ── Query builder ───────────────────────────────────────────────────────────

def _build_search_query(query: str, symbol: Optional[str]) -> str:
    """Enrich the user query with financial context for better search results."""
    q = query.strip()
    # If query already has a ticker, add 'stock' context
    if symbol and symbol not in q:
        q = f"{symbol} stock {q}"
    # Add recency signal
    if not any(w in q.lower() for w in ["2025", "2024", "latest", "today", "recent", "news"]):
        q = f"{q} 2025"
    return q


# ── Search backends ─────────────────────────────────────────────────────────

def _search_tavily(query: str, max_results: int = 6) -> list:
    """Search using Tavily API (financial-optimised)."""
    key = os.getenv("TAVILY_API_KEY", "").strip()
    if not key:
        return []
    try:
        from tavily import TavilyClient
        client = TavilyClient(api_key=key)
        results = client.search(
            query=query,
            search_depth="advanced",
            max_results=max_results,
            include_answer=True,
            topic="finance",
        )
        items = []
        for r in results.get("results", []):
            body = r.get("content", "") or r.get("raw_content", "")
            items.append({
                "title":     r.get("title", ""),
                "url":       r.get("url", ""),
                "summary":   body[:500],
                "published": r.get("published_date", "Recent"),
                "source":    "Tavily",
            })
        return items
    except Exception as e:
        print(f"[WebSearch] Tavily error: {e}")
        return []


def _search_ddgs(query: str, max_results: int = 6) -> list:
    """Search using DuckDuckGo (free, no key required)."""
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            return []
    try:
        items = []
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results, safesearch="off", timeout=8))
        for r in results:
            items.append({
                "title":     r.get("title", ""),
                "url":       r.get("href", r.get("url", "")),
                "summary":   r.get("body", r.get("snippet", ""))[:500],
                "published": "Recent",
                "source":    "DuckDuckGo",
            })
        return items
    except Exception as e:
        print(f"[WebSearch] DuckDuckGo error: {e}")
        return []


def _search_ddgs_news(query: str, max_results: int = 6) -> list:
    """Search DuckDuckGo News tab for fresher results."""
    try:
        from ddgs import DDGS
    except ImportError:
        try:
            from duckduckgo_search import DDGS
        except ImportError:
            return []
    try:
        items = []
        with DDGS() as ddgs:
            results = list(ddgs.news(query, max_results=max_results, timeout=8))
        for r in results:
            items.append({
                "title":     r.get("title", ""),
                "url":       r.get("url", ""),
                "summary":   r.get("body", "")[:500],
                "published": r.get("date", "Recent"),
                "source":    "DuckDuckGo News",
            })
        return items
    except Exception as e:
        print(f"[WebSearch] DuckDuckGo News error: {e}")
        return []


# ── Mock fallback ───────────────────────────────────────────────────────────
MOCK_NEWS = {
    "AAPL": [
        {"title": "Apple Reports Record Services Revenue in Q4 2024", "url": "https://example.com/aapl-q4",
         "summary": "Apple's Services segment hit a record $24.2 billion in Q4, driven by App Store, Apple Music, and iCloud subscriptions. CEO Tim Cook highlighted AI integration in iOS 18 as a key growth driver.", "published": "2025-01-15", "source": "Mock"},
        {"title": "Analyst Upgrades Apple to Strong Buy on AI Supercycle Thesis", "url": "https://example.com/aapl-upgrade",
         "summary": "Morgan Stanley raised Apple's price target to $260, citing Apple Intelligence features driving the largest iPhone upgrade cycle since 5G. The analyst projects 15% EPS growth in FY2025.", "published": "2025-01-08", "source": "Mock"},
    ],
    "MSFT": [
        {"title": "Microsoft Azure Growth Accelerates on AI Demand", "url": "https://example.com/msft-azure",
         "summary": "Microsoft reported Azure revenue growth of 31% in the latest quarter, beating estimates of 28%. Copilot AI assistant now has 1.3 million paid enterprise seats.", "published": "2025-01-20", "source": "Mock"},
    ],
    "NVDA": [
        {"title": "NVIDIA Blackwell GPU Demand Exceeds Supply", "url": "https://example.com/nvda-blackwell",
         "summary": "NVIDIA's next-generation Blackwell GPUs face supply constraints with lead times extending to 6-9 months. Major hyperscalers have placed multi-billion dollar orders.", "published": "2025-01-22", "source": "Mock"},
        {"title": "China Export Restrictions Impact NVIDIA Revenue Outlook", "url": "https://example.com/nvda-china",
         "summary": "New US export controls on advanced AI chips to China could impact approximately $5-6 billion in annual NVIDIA revenue.", "published": "2025-01-05", "source": "Mock"},
    ],
    "TSLA": [
        {"title": "Tesla Q4 Deliveries Miss Estimates", "url": "https://example.com/tsla-deliveries",
         "summary": "Tesla delivered 495,570 vehicles in Q4 2024, missing analyst estimates of 510,000. Full-year deliveries of 1.79 million were flat year-over-year.", "published": "2025-01-03", "source": "Mock"},
        {"title": "Tesla Robotaxi Launch Delayed to Q3 2025", "url": "https://example.com/tsla-robotaxi",
         "summary": "Tesla pushed back its Cybercab robotaxi commercial launch from Q1 to Q3 2025, citing regulatory approval timelines.", "published": "2025-01-15", "source": "Mock"},
    ],
    "AMZN": [
        {"title": "Amazon AWS Wins $10B Pentagon Cloud Contract", "url": "https://example.com/amzn-pentagon",
         "summary": "Amazon Web Services secured a $10 billion multi-year contract with the US Department of Defense for cloud infrastructure and AI services.", "published": "2025-01-19", "source": "Mock"},
    ],
    "DEFAULT": [
        {"title": "Markets Rally on Strong Jobs Data", "url": "https://example.com/market-rally",
         "summary": "US equity markets gained 1.2% after the December jobs report showed 256,000 new positions, beating estimates of 165,000.", "published": "2025-01-10", "source": "Mock"},
        {"title": "Fed Signals Cautious Approach to 2025 Rate Cuts", "url": "https://example.com/fed-rates",
         "summary": "Federal Reserve minutes revealed policymakers are in no rush to cut interest rates further in 2025, citing persistent inflation above the 2% target.", "published": "2025-01-08", "source": "Mock"},
    ],
}


def _get_mock(symbol: Optional[str], query: str) -> list:
    if symbol and symbol in MOCK_NEWS:
        items = MOCK_NEWS[symbol]
    else:
        for sym, items_list in MOCK_NEWS.items():
            if sym != "DEFAULT" and sym.lower() in query.lower():
                items = items_list
                break
        else:
            items = MOCK_NEWS["DEFAULT"]
    return [
        {**item, "sentiment": sentiment_from_text(item["title"] + " " + item["summary"])}
        for item in items
    ]


# ── Main agent class ────────────────────────────────────────────────────────

class WebSearchAgent:
    """
    Searches the internet for real-time stock news and synthesises answers with an LLM.
    Uses Tavily → DuckDuckGo News → DuckDuckGo Web → Mock, in that order.
    """

    def __init__(self):
        self._llm = None

    def _get_llm(self):
        if self._llm is not None:
            return self._llm
        from utils.llm_factory import get_llm
        self._llm = get_llm(max_tokens=1024)
        return self._llm

    def _fetch_results(self, query: str, symbol: Optional[str]) -> tuple[list, str]:
        """
        Try each search backend in order.
        Returns (news_items, source_label).
        """
        search_query = _build_search_query(query, symbol)

        # 1. Tavily
        items = _search_tavily(search_query, max_results=6)
        if items:
            return items, "Tavily"

        # 2. DuckDuckGo News (fresher, headline-focused)
        items = _search_ddgs_news(search_query, max_results=6)
        if items:
            # Also grab a few web results for depth
            web = _search_ddgs(search_query, max_results=3)
            return items + web, "DuckDuckGo"

        # 3. DuckDuckGo Web
        items = _search_ddgs(search_query, max_results=6)
        if items:
            return items, "DuckDuckGo"

        # 4. LLM Knowledge (Groq/Claude has training data up to early 2025)
        return [], "LLM Knowledge"

    def _add_sentiment(self, items: list) -> list:
        """Add sentiment label to each item."""
        for item in items:
            if "sentiment" not in item:
                item["sentiment"] = sentiment_from_text(
                    item.get("title", "") + " " + item.get("summary", "")
                )
        return items

    def _overall_sentiment(self, items: list) -> str:
        sentiments = [i.get("sentiment", "Neutral") for i in items]
        pos = sentiments.count("Positive")
        neg = sentiments.count("Negative")
        if pos > neg:
            return "Positive"
        if neg > pos:
            return "Negative"
        return "Neutral"

    def _synthesise(self, query: str, items: list, source_label: str) -> str:
        """Use LLM to produce a coherent answer — from search results or its own knowledge."""
        llm = self._get_llm()

        # ── LLM Knowledge mode: no search results, use model's training data ──
        if source_label == "LLM Knowledge" or not items:
            if llm is None:
                fallback = _get_mock(None, query)
                return fallback[0]["summary"] if fallback else "No information available."
            system = (
                "You are a knowledgeable financial analyst with comprehensive knowledge of "
                "stock markets, companies, economic events, and financial news up to mid-2025. "
                "Answer the user's question with specific facts, figures, and context. Include:\n"
                "- A direct, detailed answer\n"
                "- Recent developments and key trends\n"
                "- Market sentiment and analyst views\n"
                "- Important risks or catalysts\n"
                "Keep the response under 350 words. Do NOT give investment advice.\n"
                "End with a note: '⚠️ Based on LLM training data (up to mid-2025). "
                "Add a Tavily API key in the sidebar for real-time search results.'"
            )
            try:
                from langchain_core.messages import HumanMessage, SystemMessage
                response = llm.invoke([SystemMessage(content=system), HumanMessage(content=query)])
                return response.content
            except Exception as e:
                return f"Unable to retrieve information: {e}"

        # ── Search results mode ───────────────────────────────────────────────
        context_parts = []
        for i, item in enumerate(items[:6], 1):
            context_parts.append(
                f"[{i}] {item['title']} ({item.get('published', 'Recent')})\n"
                f"    {item['summary'][:400]}\n"
                f"    Source: {item.get('url', '')}"
            )
        context = "\n\n".join(context_parts)

        if llm is None:
            sentiments = [i.get("sentiment", "Neutral") for i in items]
            pos = sentiments.count("Positive")
            neg = sentiments.count("Negative")
            overall = "Positive" if pos > neg else ("Negative" if neg > pos else "Neutral")
            lines = [f"**Overall Market Sentiment: {overall}** | Source: {source_label}\n"]
            for item in items[:4]:
                s = item.get("sentiment", "Neutral")
                emoji = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}.get(s, "🟡")
                lines.append(f"**{item['title']}** {emoji}\n{item['summary'][:300]}\n")
            return "\n".join(lines)

        system = (
            "You are a professional financial news analyst. "
            "Given a user's question and real search results, provide a comprehensive, "
            "well-structured answer. Include:\n"
            "- A direct answer to the question\n"
            "- Key facts and figures from the sources\n"
            "- Overall market sentiment\n"
            "- Any important risks or opportunities mentioned\n"
            "Keep the response under 300 words. Cite source numbers like [1], [2]. "
            "Do NOT give investment advice."
        )
        human = (
            f"User question: {query}\n\n"
            f"Search results (source: {source_label}):\n\n{context}\n\n"
            "Provide a comprehensive answer based on these results."
        )
        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            response = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
            return response.content
        except Exception as e:
            lines = [f"**Search results from {source_label}:**\n"]
            for item in items[:4]:
                lines.append(f"**{item['title']}**\n{item['summary'][:300]}\n")
            return "\n".join(lines)

    def run(self, query: str) -> dict:
        """
        Run the web search agent.

        Returns:
            {
                "answer"      : str   — LLM-synthesised answer
                "news_items"  : list  — individual search results with sentiment
                "sentiment"   : str   — overall sentiment (Positive/Neutral/Negative)
                "source_label": str   — which search backend was used
            }
        """
        cache_key = query.lower().strip()
        cached = _cache_get(cache_key)
        if cached:
            return cached

        symbol = extract_ticker(query)
        items, source_label = self._fetch_results(query, symbol)
        items = self._add_sentiment(items)

        answer = self._synthesise(query, items, source_label)
        overall = self._overall_sentiment(items)

        result = {
            "answer":       answer,
            "news_items":   items[:6],
            "sentiment":    overall,
            "source_label": source_label,
        }

        _cache_set(cache_key, result)
        return result
