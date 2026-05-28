"""Test edge cases: unknown symbols, general questions, duplicate keys."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

from agents.router import QueryRouter
router = QueryRouter()

cases = [
    ("TCS stock analysis",                    "should web-search TCS"),
    ("Tell me about Reliance Industries",     "should web-search Reliance"),
    ("What is happening in the market today", "should web-search market"),
    ("Show AAPL price last 30 days",          "should SQL AAPL"),
    ("Latest news about NVDA",                "should WEB NVDA"),
    ("What was Apple revenue in annual report", "should RAG"),
]

print("=" * 65)
all_ok = True
for query, desc in cases:
    try:
        r = router.run(query)
        route = r["route"]
        has_answer = bool(r.get("answer", "").strip())
        has_error = "duplicate" in r.get("answer", "").lower() or "error" in r.get("answer", "").lower()
        ans_preview = r["answer"][:100].replace("\n", " ")
        status = "OK  " if has_answer and not has_error else "FAIL"
        print(f"  {status} [{route:<18}] {desc}")
        print(f"       {ans_preview}")
        if not has_answer or has_error:
            all_ok = False
    except Exception as e:
        print(f"  FAIL {desc} -> {e}")
        all_ok = False
    print()

print("=" * 65)
print("Result:", "ALL PASSED ✅" if all_ok else "SOME FAILURES ❌")
