"""
Shared utility helpers for SMRA.
"""

import re
from datetime import date, timedelta
from typing import Optional


# ── Date helpers ────────────────────────────────────────────────────────────

def today_str() -> str:
    # Data covers 2025; cap "today" at the last trading day in the DB
    d = date.today()
    if d > date(2025, 12, 31):
        d = date(2025, 12, 31)
    return d.isoformat()


def n_trading_days_ago(n: int) -> str:
    """Approximate n trading days ago (calendar days × 1.4), capped to DB range."""
    approx_days = int(n * 1.4) + 5
    ref = date.today()
    if ref > date(2025, 12, 31):
        ref = date(2025, 12, 31)
    result = ref - timedelta(days=approx_days)
    # Don't go before the DB start date
    if result < date(2025, 1, 2):
        result = date(2025, 1, 2)
    return result.isoformat()


def quarter_dates(year: int, quarter: int):
    """Return (start_date, end_date) strings for a calendar quarter."""
    starts = {1: (1, 1), 2: (4, 1), 3: (7, 1), 4: (10, 1)}
    ends   = {1: (3, 31), 2: (6, 30), 3: (9, 30), 4: (12, 31)}
    m_s, d_s = starts[quarter]
    m_e, d_e = ends[quarter]
    return (
        date(year, m_s, d_s).isoformat(),
        date(year, m_e, d_e).isoformat(),
    )


# ── Text helpers ────────────────────────────────────────────────────────────

def extract_ticker(text: str) -> Optional[str]:
    """
    Extract the first stock ticker symbol from a text string.
    Looks for 1-5 uppercase letters that match known symbols.
    """
    known = {
        "AAPL", "MSFT", "GOOGL", "NVDA", "META",
        "JPM", "BAC", "GS", "V", "MA",
        "JNJ", "UNH", "PFE", "ABBV", "MRK",
        "XOM", "CVX", "COP", "SLB", "EOG",
        "AMZN", "TSLA", "HD", "MCD", "NKE",
        "PG", "KO", "WMT", "COST", "CL",
    }
    # Try exact match first
    for word in re.findall(r"\b[A-Z]{1,5}\b", text.upper()):
        if word in known:
            return word
    return None


def extract_window(text: str, default: int = 20) -> int:
    """Extract a numeric window size from text (e.g. '20-day' → 20)."""
    match = re.search(r"(\d+)[- ]?day", text, re.IGNORECASE)
    if match:
        return int(match.group(1))
    match = re.search(r"\b(\d+)\b", text)
    if match:
        val = int(match.group(1))
        if 2 <= val <= 252:
            return val
    return default


def sentiment_label(score: float) -> str:
    """Convert a numeric sentiment score to a label."""
    if score > 0.1:
        return "Positive"
    if score < -0.1:
        return "Negative"
    return "Neutral"


def sentiment_from_text(text: str) -> str:
    """Simple keyword-based sentiment classifier."""
    text_lower = text.lower()
    positive_words = [
        "surge", "rally", "gain", "rise", "beat", "record", "strong",
        "growth", "profit", "upgrade", "buy", "bullish", "outperform",
        "positive", "increase", "higher", "up", "soar", "jump",
    ]
    negative_words = [
        "drop", "fall", "decline", "miss", "loss", "weak", "cut",
        "downgrade", "sell", "bearish", "underperform", "negative",
        "decrease", "lower", "down", "plunge", "crash", "concern",
    ]
    pos = sum(1 for w in positive_words if w in text_lower)
    neg = sum(1 for w in negative_words if w in text_lower)
    if pos > neg:
        return "Positive"
    if neg > pos:
        return "Negative"
    return "Neutral"


def format_large_number(n: float) -> str:
    """Format large numbers with B/M/K suffixes."""
    if n >= 1e9:
        return f"{n/1e9:.2f}B"
    if n >= 1e6:
        return f"{n/1e6:.2f}M"
    if n >= 1e3:
        return f"{n/1e3:.2f}K"
    return str(n)


DISCLAIMER = (
    "⚠️ **Disclaimer:** This information is for educational purposes only and does "
    "not constitute financial advice. Always consult a licensed financial advisor "
    "before making investment decisions."
)
