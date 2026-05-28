"""
Smart query router for SMRA.
Classifies user queries into: SQL, RAG, WEB, HYBRID_SQL_WEB, HYBRID_RAG_SQL
"""

import re
from typing import Literal

RouteType = Literal["SQL", "RAG", "WEB", "HYBRID_SQL_WEB", "HYBRID_RAG_SQL"]

# ── Keyword sets ────────────────────────────────────────────────────────────
SQL_KEYWORDS = [
    r"\bprice\b", r"\bvolume\b", r"\bmoving average\b", r"\bsma\b", r"\bema\b",
    r"\brsi\b", r"\bvolatility\b", r"\breturn\b", r"\bperformance\b",
    r"\bchart\b", r"\bhistorical\b", r"\bohlcv\b", r"\bsector\b",
    r"\bbest\b", r"\bworst\b", r"\btrading\b", r"\bclose\b", r"\bopen\b",
    r"\bhigh\b", r"\blow\b", r"\bcandle\b", r"\btrend\b", r"\bma\b",
    r"\baverage\b", r"\bperform\b", r"\bgain\b", r"\bloss\b",
    r"\bmarketcap\b", r"\bmarket cap\b", r"\bquarter\b", r"\bq[1-4]\b",
    r"\b\d+[- ]?day\b", r"\blast \d+ (days?|weeks?|months?)\b",
    r"\bshow me\b", r"\bplot\b", r"\bgraph\b",
]

RAG_KEYWORDS = [
    r"\bannual report\b", r"\b10-?k\b", r"\bfiling\b", r"\brevenue\b",
    r"\bprofit\b", r"\bearnings\b", r"\bcash flow\b", r"\bdebt\b",
    r"\bguidance\b", r"\brisk factor\b", r"\bbalance sheet\b",
    r"\bincome statement\b", r"\bfree cash\b", r"\beps\b",
    r"\bnet income\b", r"\bgross margin\b", r"\boperating\b",
    r"\bsec\b", r"\bdividend\b", r"\bshare buyback\b", r"\brepurchase\b",
    r"\bfundamental\b", r"\bvaluation\b", r"\bp/e\b", r"\bprice.to.earnings\b",
    r"\bquarterly report\b", r"\bannouncement\b", r"\bforecast\b",
    r"\boutlook\b", r"\bmanagement\b", r"\bceo\b", r"\bstrategy\b",
]

WEB_KEYWORDS = [
    r"\bnews\b", r"\blatest\b", r"\btoday\b", r"\byesterday\b",
    r"\banalyst\b", r"\brating\b", r"\bupgrade\b", r"\bdowngrade\b",
    r"\bearnings date\b", r"\bcurrent\b", r"\brecent\b", r"\bnow\b",
    r"\bbreaking\b", r"\bwhy did\b", r"\bwhat happened\b",
    r"\bsentiment\b", r"\bbuzz\b", r"\bmarket news\b",
    r"\bmacro\b", r"\bfed\b", r"\binterest rate\b", r"\binflation\b",
    r"\bsearch\b", r"\bfind\b", r"\blook up\b", r"\bwhat is happening\b",
    r"\bwhat.*doing\b", r"\bhow is.*doing\b", r"\bprice target\b",
    r"\bshort interest\b", r"\binstitutional\b", r"\bhedge fund\b",
    r"\bipo\b", r"\bmerger\b", r"\bacquisition\b", r"\bbuyout\b",
    r"\bsplit\b", r"\bspin.?off\b", r"\bbankruptcy\b", r"\blayoff\b",
    r"\brecall\b", r"\bregulat\b", r"\blawsuit\b", r"\bsec invest\b",
    r"\bwhat.*think\b", r"\bopinion\b", r"\bforecast\b", r"\boutlook\b",
    r"\bwill.*stock\b", r"\bshould i\b", r"\bbuy or sell\b",
]


def _score(text: str, patterns: list) -> int:
    """Count how many keyword patterns match in text."""
    t = text.lower()
    return sum(1 for p in patterns if re.search(p, t))


def route_query(query: str) -> RouteType:
    """
    Classify a query into a routing category.

    Returns one of: SQL, RAG, WEB, HYBRID_SQL_WEB, HYBRID_RAG_SQL
    """
    sql_score = _score(query, SQL_KEYWORDS)
    rag_score = _score(query, RAG_KEYWORDS)
    web_score = _score(query, WEB_KEYWORDS)

    total = sql_score + rag_score + web_score
    if total == 0:
        # Default: try SQL first (most queries are price-related)
        return "SQL"

    # Hybrid detection
    if web_score >= 1 and sql_score >= 1:
        return "HYBRID_SQL_WEB"
    if rag_score >= 1 and sql_score >= 1:
        return "HYBRID_RAG_SQL"

    # Single-agent routing
    scores = {"SQL": sql_score, "RAG": rag_score, "WEB": web_score}
    return max(scores, key=scores.get)  # type: ignore


class QueryRouter:
    """
    High-level router that classifies and dispatches queries to the
    appropriate agent(s).
    """

    def __init__(self):
        self._sql_agent = None
        self._rag_agent = None
        self._web_agent = None

    # Lazy-load agents to avoid circular imports and slow startup
    def _get_sql_agent(self):
        if self._sql_agent is None:
            from agents.sql_agent import SQLAgent
            self._sql_agent = SQLAgent()
        return self._sql_agent

    def _get_rag_agent(self):
        if self._rag_agent is None:
            from agents.rag_agent import RAGAgent
            self._rag_agent = RAGAgent()
        return self._rag_agent

    def _get_web_agent(self):
        if self._web_agent is None:
            from agents.web_search_agent import WebSearchAgent
            self._web_agent = WebSearchAgent()
        return self._web_agent

    def route(self, query: str) -> RouteType:
        return route_query(query)

    def run(self, query: str) -> dict:
        """
        Route the query and execute the appropriate agent(s).

        Returns a unified result dict:
        {
            "route"     : str,
            "answer"    : str,
            "data"      : DataFrame | None,
            "chart"     : plotly Figure | None,
            "sources"   : list | None,
            "news_items": list | None,
            "sentiment" : str | None,
        }
        """
        route = self.route(query)
        result = {
            "route": route,
            "answer": "",
            "data": None,
            "chart": None,
            "sources": None,
            "news_items": None,
            "sentiment": None,
            "source_label": None,
        }

        try:
            if route == "SQL":
                r = self._get_sql_agent().run(query)
                # SQL agent may have internally re-routed to web
                if r.get("_routed_to_web"):
                    result["route"] = "WEB"
                    result["answer"] = r.get("answer", "")
                    result["news_items"] = r.get("news_items")
                    result["sentiment"] = r.get("sentiment")
                    result["source_label"] = r.get("source_label", "")
                else:
                    result["answer"] = r.get("answer", "")
                    result["data"] = r.get("data")
                    result["chart"] = r.get("chart")

            elif route == "RAG":
                r = self._get_rag_agent().run(query)
                result["answer"] = r.get("answer", "")
                result["sources"] = r.get("sources")

            elif route == "WEB":
                r = self._get_web_agent().run(query)
                result["answer"] = r.get("answer", "")
                result["news_items"] = r.get("news_items")
                result["sentiment"] = r.get("sentiment")
                result["source_label"] = r.get("source_label", "")

            elif route == "HYBRID_SQL_WEB":
                sql_r = self._get_sql_agent().run(query)
                web_r = self._get_web_agent().run(query)
                result["answer"] = (
                    "**📊 Price Analysis:**\n" + sql_r.get("answer", "") +
                    "\n\n**📰 Latest News:**\n" + web_r.get("answer", "")
                )
                result["data"] = sql_r.get("data")
                result["chart"] = sql_r.get("chart")
                result["news_items"] = web_r.get("news_items")
                result["sentiment"] = web_r.get("sentiment")
                result["source_label"] = web_r.get("source_label", "")

            elif route == "HYBRID_RAG_SQL":
                rag_r = self._get_rag_agent().run(query)
                sql_r = self._get_sql_agent().run(query)
                result["answer"] = (
                    "**📄 Fundamental Analysis:**\n" + rag_r.get("answer", "") +
                    "\n\n**📊 Price Data:**\n" + sql_r.get("answer", "")
                )
                result["sources"] = rag_r.get("sources")
                result["data"] = sql_r.get("data")
                result["chart"] = sql_r.get("chart")

        except Exception as e:
            result["answer"] = f"⚠️ Error processing query: {str(e)}"

        return result
