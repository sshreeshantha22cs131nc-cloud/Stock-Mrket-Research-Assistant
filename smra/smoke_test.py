"""Final smoke test — run with: python smoke_test.py"""
import warnings
warnings.filterwarnings("ignore")

# ── Import check ────────────────────────────────────────────────────────────
from agents.router import QueryRouter
from agents.sql_agent import SQLAgent
from agents.rag_agent import RAGAgent
from agents.web_search_agent import WebSearchAgent
from tools.sql_tools import get_ohlcv, calculate_sma, calculate_rsi
from tools.chart_tools import plot_price_with_sma, plot_rsi
from utils.helpers import extract_ticker, today_str, n_trading_days_ago
import plotly.graph_objects as go
import pandas as pd
import streamlit

print("All imports: OK")
print(f"Streamlit version: {streamlit.__version__}")
print()

# ── Full pipeline smoke test ─────────────────────────────────────────────────
router = QueryRouter()

queries = [
    "Show NVDA 20-day moving average for last 30 trading days",
    "Which stocks had the best performance in Q1 2025?",
    "What is the RSI for TSLA?",
    "Show sector aggregation for Technology",
    "Calculate 30-day volatility for AAPL",
    "Show me the worst performing stocks in 2025",
    "What was Apple revenue in the latest annual report?",
    "Tell me about NVIDIA risk factors",
    "Latest news about MSFT",
    "Any analyst upgrades for TSLA today?",
]

all_ok = True
for q in queries:
    try:
        r = router.run(q)
        route   = r["route"]
        has_ans = bool(r["answer"])
        has_chart = r["chart"] is not None
        has_data  = r["data"] is not None
        print(f"  OK  [{route:<18}] ans={has_ans} chart={has_chart} data={has_data}  |  {q[:55]}")
    except Exception as e:
        print(f"  FAIL {q[:55]} -> {e}")
        all_ok = False

print()
print("=" * 60)
print("Smoke test:", "ALL PASSED ✅" if all_ok else "SOME FAILURES ❌")
print("=" * 60)
print()
print("To launch the app run:")
print("  streamlit run app.py")
