"""
SQL Agent for SMRA.
Converts natural-language queries into tool calls against the SQLite database.
Falls back to rule-based routing when no LLM API key is available.
"""

import os
import re
from typing import Optional

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

# ── Lazy imports for optional LLM deps ─────────────────────────────────────
def _try_import_langchain():
    try:
        from langchain_core.tools import tool
        from langchain_core.messages import HumanMessage, SystemMessage
        return True
    except ImportError:
        return False


# ── Tool wrappers (plain functions, decorated later if LangChain available) ─
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from tools.sql_tools import (
    get_ohlcv,
    calculate_sma,
    calculate_ema,
    calculate_rsi,
    calculate_daily_returns,
    calculate_rolling_volatility,
    get_sector_aggregation,
    get_best_worst_performers,
    get_latest_prices,
    get_available_symbols,
)
from tools.chart_tools import (
    plot_price_with_sma,
    plot_returns_bar,
    plot_sector_heatmap,
    plot_rsi,
    plot_volatility,
)
from utils.helpers import extract_ticker, extract_window, n_trading_days_ago, today_str

SECTORS = [
    "Technology", "Financials", "Healthcare",
    "Energy", "Consumer Discretionary", "Consumer Staples",
]

SECTOR_ALIASES = {
    "tech": "Technology", "technology": "Technology",
    "financial": "Financials", "financials": "Financials", "finance": "Financials", "banking": "Financials",
    "health": "Healthcare", "healthcare": "Healthcare", "pharma": "Healthcare",
    "energy": "Energy", "oil": "Energy",
    "consumer discretionary": "Consumer Discretionary", "consumer disc": "Consumer Discretionary",
    "consumer staples": "Consumer Staples", "staples": "Consumer Staples",
}


def _extract_sector(text: str) -> Optional[str]:
    t = text.lower()
    for alias, sector in SECTOR_ALIASES.items():
        if alias in t:
            return sector
    return None


def _extract_date_range(text: str):
    """Return (start_date, end_date) based on query text."""
    t = text.lower()

    # "last N days/weeks/months"
    m = re.search(r"last\s+(\d+)\s+(day|week|month)", t)
    if m:
        n, unit = int(m.group(1)), m.group(2)
        if unit == "week":
            n *= 7
        elif unit == "month":
            n *= 30
        return n_trading_days_ago(n), today_str()

    # "Q1/Q2/Q3/Q4 YYYY"
    m = re.search(r"q([1-4])\s*(\d{4})?", t)
    if m:
        q = int(m.group(1))
        yr = int(m.group(2)) if m.group(2) else 2025
        from utils.helpers import quarter_dates
        return quarter_dates(yr, q)

    # "YYYY" alone
    m = re.search(r"\b(202[0-9])\b", t)
    if m:
        yr = m.group(1)
        return f"{yr}-01-01", f"{yr}-12-31"

    # Default: last 30 trading days
    return n_trading_days_ago(30), today_str()


class SQLAgent:
    """
    Routes natural-language stock queries to the appropriate SQL tool,
    generates a natural-language answer, and optionally a chart.
    """

    def __init__(self):
        self._llm = None

    def _get_llm(self):
        """Lazy-load LLM client via shared factory."""
        if self._llm is not None:
            return self._llm
        from utils.llm_factory import get_llm
        self._llm = get_llm(max_tokens=1024)
        return self._llm

    # ── Rule-based dispatcher ───────────────────────────────────────────────

    def _rule_based_run(self, query: str) -> dict:
        """
        Keyword-driven dispatcher — works with zero API keys.
        Returns {"answer": str, "data": DataFrame|None, "chart": Figure|None}
        """
        q = query.lower()
        symbol = extract_ticker(query)
        start, end = _extract_date_range(query)
        sector = _extract_sector(query)
        window = extract_window(query, default=20)

        data = None
        chart = None
        answer = ""

        # ── RSI ─────────────────────────────────────────────────────────────
        if "rsi" in q:
            if not symbol:
                return {"answer": "Please specify a stock symbol (e.g. AAPL, TSLA).", "data": None, "chart": None}
            df = calculate_rsi(symbol)
            if df.empty:
                return {"answer": f"No RSI data found for {symbol}.", "data": None, "chart": None}
            latest = df.iloc[-1]
            status = "overbought (>70)" if latest["rsi"] > 70 else ("oversold (<30)" if latest["rsi"] < 30 else "neutral")
            answer = (
                f"**RSI-14 for {symbol}**\n\n"
                f"- Latest RSI: **{latest['rsi']:.2f}** ({status})\n"
                f"- Latest Close: **${latest['close']:.2f}**\n\n"
                f"RSI above 70 suggests overbought conditions; below 30 suggests oversold."
            )
            chart = plot_rsi(symbol, df.tail(60))
            data = df.tail(20)[["date", "close", "rsi"]]

        # ── EMA ─────────────────────────────────────────────────────────────
        elif "ema" in q or "exponential" in q:
            if not symbol:
                return {"answer": "Please specify a stock symbol.", "data": None, "chart": None}
            df = calculate_ema(symbol, span=window, start_date=start, end_date=end)
            if df.empty:
                return {"answer": f"No EMA data found for {symbol} in the requested range.", "data": None, "chart": None}
            col = f"ema_{window}"
            latest = df.iloc[-1]
            answer = (
                f"**EMA-{window} for {symbol}**\n\n"
                f"- Latest Close: **${latest['close']:.2f}**\n"
                f"- EMA-{window}: **${latest[col]:.2f}**\n\n"
                f"Price is {'above' if latest['close'] > latest[col] else 'below'} the EMA-{window}, "
                f"suggesting a {'bullish' if latest['close'] > latest[col] else 'bearish'} short-term trend."
            )
            ohlcv = get_ohlcv(symbol, start_date=start, end_date=end)
            # Align indicator series to ohlcv dates
            merged = ohlcv.merge(df[["date", col]], on="date", how="left")
            chart = plot_price_with_sma(symbol, ohlcv, {col: merged[col]})
            data = df.tail(20)

        # ── SMA / Moving Average ─────────────────────────────────────────────
        elif any(k in q for k in ["sma", "moving average", "ma ", "ma-"]):
            if not symbol:
                return {"answer": "Please specify a stock symbol.", "data": None, "chart": None}
            df = calculate_sma(symbol, window=window, start_date=start, end_date=end)
            if df.empty:
                return {"answer": f"No SMA data found for {symbol} in the requested range.", "data": None, "chart": None}
            col = f"sma_{window}"
            latest = df.iloc[-1]
            answer = (
                f"**SMA-{window} for {symbol}**\n\n"
                f"- Latest Close: **${latest['close']:.2f}**\n"
                f"- SMA-{window}: **${latest[col]:.2f}**\n\n"
                f"The price is {'above' if latest['close'] > latest[col] else 'below'} the {window}-day moving average."
            )
            ohlcv = get_ohlcv(symbol, start_date=start, end_date=end)
            # Align indicator series to ohlcv dates
            merged = ohlcv.merge(df[["date", col]], on="date", how="left")
            chart = plot_price_with_sma(symbol, ohlcv, {col: merged[col]})
            data = df.tail(20)

        # ── Volatility ───────────────────────────────────────────────────────
        elif "volatility" in q or "volatile" in q:
            if not symbol:
                return {"answer": "Please specify a stock symbol.", "data": None, "chart": None}
            df = calculate_rolling_volatility(symbol)
            if df.empty:
                return {"answer": f"No volatility data found for {symbol}.", "data": None, "chart": None}
            latest = df.iloc[-1]
            answer = (
                f"**30-Day Rolling Volatility for {symbol}**\n\n"
                f"- Current Annualised Volatility: **{latest['volatility_ann']:.2f}%**\n"
                f"- Latest Close: **${latest['close']:.2f}**\n\n"
                f"{'High' if latest['volatility_ann'] > 30 else 'Moderate' if latest['volatility_ann'] > 15 else 'Low'} "
                f"volatility relative to typical equity benchmarks."
            )
            chart = plot_volatility(symbol, df.tail(60))
            data = df.tail(20)

        # ── Best / Worst performers ──────────────────────────────────────────
        elif any(k in q for k in ["best", "worst", "top", "perform", "return"]):
            df = get_best_worst_performers(start_date=start, end_date=end, top_n=5)
            best = df[df["rank"].str.startswith("Top")].sort_values("return_pct", ascending=False)
            worst = df[df["rank"].str.startswith("Bottom")].sort_values("return_pct")
            answer = (
                f"**Top 5 Performers ({start} → {end})**\n\n"
                + "\n".join(f"- **{r['symbol']}** ({r['sector']}): {r['return_pct']:+.2f}%" for _, r in best.iterrows())
                + f"\n\n**Bottom 5 Performers**\n\n"
                + "\n".join(f"- **{r['symbol']}** ({r['sector']}): {r['return_pct']:+.2f}%" for _, r in worst.iterrows())
            )
            chart = plot_returns_bar(df[["symbol", "return_pct"]], title=f"Best & Worst Performers ({start} → {end})")
            data = df[["symbol", "company", "sector", "return_pct", "rank"]]

        # ── Sector aggregation ───────────────────────────────────────────────
        elif sector and any(k in q for k in ["sector", "aggregat", "average", "overview"]):
            df = get_sector_aggregation(sector, start_date=start, end_date=end)
            answer = (
                f"**{sector} Sector Aggregation ({start} → {end})**\n\n"
                + "\n".join(
                    f"- **{r['symbol']}** ({r['company']}): Avg Close ${r['avg_close']:.2f}, "
                    f"Total Volume {r['total_volume']:,}, Avg MCap ${r['avg_marketcap']:.1f}B"
                    for _, r in df.iterrows()
                )
            )
            chart = plot_sector_heatmap(df)
            data = df

        # ── Daily returns ────────────────────────────────────────────────────
        elif any(k in q for k in ["daily return", "daily change", "percent change", "pct change"]):
            if not symbol:
                return {"answer": "Please specify a stock symbol.", "data": None, "chart": None}
            df = calculate_daily_returns(symbol, start_date=start, end_date=end)
            avg = df["daily_return_pct"].mean()
            answer = (
                f"**Daily Returns for {symbol} ({start} → {end})**\n\n"
                f"- Average Daily Return: **{avg:+.3f}%**\n"
                f"- Best Day: **{df['daily_return_pct'].max():+.2f}%** on {df.loc[df['daily_return_pct'].idxmax(), 'date'].strftime('%Y-%m-%d')}\n"
                f"- Worst Day: **{df['daily_return_pct'].min():+.2f}%** on {df.loc[df['daily_return_pct'].idxmin(), 'date'].strftime('%Y-%m-%d')}"
            )
            data = df.tail(20)

        # ── Latest prices ────────────────────────────────────────────────────
        elif any(k in q for k in ["latest price", "current price", "all stocks", "all symbols", "overview"]):
            df = get_latest_prices()
            answer = (
                "**Latest Closing Prices (All 30 Symbols)**\n\n"
                + "\n".join(
                    f"- **{r['symbol']}** ({r['sector']}): ${r['close']:.2f}"
                    for _, r in df.iterrows()
                )
            )
            data = df

        # ── OHLCV / price history ────────────────────────────────────────────
        elif symbol:
            df = get_ohlcv(symbol, start_date=start, end_date=end)
            if df.empty:
                # Try full history as fallback
                df = get_ohlcv(symbol)
                if df.empty:
                    # Symbol not in DB — signal caller to use web search
                    return {"answer": None, "data": None, "chart": None, "_unknown_symbol": symbol}
                df = df.tail(30).reset_index(drop=True)
                start = str(df.iloc[0]["date"])[:10]
                end   = str(df.iloc[-1]["date"])[:10]
            latest = df.iloc[-1]
            first = df.iloc[0]
            cum_return = (latest["close"] - first["close"]) / first["close"] * 100
            answer = (
                f"**{symbol} Price History ({start} → {end})**\n\n"
                f"- Latest Close: **${latest['close']:.2f}**\n"
                f"- Period Return: **{cum_return:+.2f}%**\n"
                f"- Period High: **${df['high'].max():.2f}**\n"
                f"- Period Low: **${df['low'].min():.2f}**\n"
                f"- Avg Volume: **{int(df['volume'].mean()):,}**"
            )
            # Add SMA-20 overlay — align on date
            sma_df = calculate_sma(symbol, window=20, start_date=start, end_date=end)
            if not sma_df.empty:
                merged = df.merge(sma_df[["date", "sma_20"]], on="date", how="left")
                sma_dict = {"sma_20": merged["sma_20"]}
            else:
                sma_dict = {}
            chart = plot_price_with_sma(symbol, df, sma_dict)
            data = df.tail(20)

        else:
            # No symbol and no keyword match — signal to use web search
            return {"answer": None, "data": None, "chart": None, "_use_web": True}

        return {"answer": answer, "data": data, "chart": chart}

    # ── LLM-assisted run ────────────────────────────────────────────────────

    def _llm_synthesise(self, query: str, tool_result: dict) -> str:
        """Use LLM to produce a polished natural-language answer."""
        llm = self._get_llm()
        if llm is None:
            return tool_result.get("answer", "")

        data_summary = ""
        if tool_result.get("data") is not None:
            df = tool_result["data"]
            data_summary = df.head(10).to_string(index=False)

        system = (
            "You are a professional stock market analyst assistant. "
            "Given a user query and structured data, provide a concise, insightful analysis. "
            "Be factual, reference specific numbers, and keep the response under 200 words. "
            "Do NOT give investment advice."
        )
        human = (
            f"User query: {query}\n\n"
            f"Pre-computed answer:\n{tool_result.get('answer', '')}\n\n"
            f"Data sample:\n{data_summary}\n\n"
            "Provide a refined, professional analysis."
        )

        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            response = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
            return response.content
        except Exception:
            return tool_result.get("answer", "")

    def run(self, query: str) -> dict:
        """
        Execute the SQL agent for a given query.

        Returns:
            {
                "answer"  : str,
                "data"    : pd.DataFrame | None,
                "chart"   : plotly Figure | None,
                "sql_used": str,
                "route"   : str,   # may be overridden to WEB
            }
        """
        result = self._rule_based_run(query)

        # ── Unknown symbol or no match → delegate to web search ─────────────
        if result.get("_unknown_symbol") or result.get("_use_web"):
            symbol = result.get("_unknown_symbol", "")
            try:
                from agents.web_search_agent import WebSearchAgent
                web_result = WebSearchAgent().run(query)
                return {
                    "answer":       web_result.get("answer", ""),
                    "data":         None,
                    "chart":        None,
                    "sql_used":     "",
                    "news_items":   web_result.get("news_items"),
                    "sentiment":    web_result.get("sentiment"),
                    "source_label": web_result.get("source_label", ""),
                    "_routed_to_web": True,
                }
            except Exception as e:
                result["answer"] = (
                    f"**{symbol or 'This stock'} is not in the local database** (30 US large-caps only).\n\n"
                    f"Try asking about: AAPL, MSFT, GOOGL, NVDA, META, TSLA, AMZN, JPM, and more.\n\n"
                    f"Or rephrase as a news query: *'Latest news about {symbol or 'this stock'}'*"
                )
                result["data"] = None
                result["chart"] = None

        # Optionally enhance answer with LLM
        if self._get_llm() is not None and result.get("answer"):
            result["answer"] = self._llm_synthesise(query, result)

        result["sql_used"] = ""
        return result
