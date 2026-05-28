"""Verify the chat fix works — simulates button clicks and chat input."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from agents.router import QueryRouter
router = QueryRouter()

queries = [
    "Show NVDA 20-day moving average for the last 30 trading days",
    "What was Apple revenue in the latest annual report?",
    "Latest news about MSFT",
    "What is the RSI for TSLA?",
    "Which stocks had the best performance in Q1 2025?",
    "Calculate 30-day volatility for AAPL",
]

all_ok = True
for q in queries:
    try:
        r = router.run(q)
        route = r["route"]
        answer = r["answer"]
        has_chart = r["chart"] is not None
        has_data  = r["data"] is not None

        assert answer, f"Empty answer for: {q}"
        assert len(answer) > 20, f"Answer too short for: {q}"

        preview = answer[:100].replace("\n", " ")
        print(f"  OK  [{route:<18}] chart={has_chart} data={has_data}")
        print(f"       {preview}")
        print()
    except Exception as e:
        print(f"  FAIL {q}")
        print(f"       {e}")
        all_ok = False

print("=" * 60)
print("Result:", "ALL PASSED ✅" if all_ok else "FAILURES ❌")
