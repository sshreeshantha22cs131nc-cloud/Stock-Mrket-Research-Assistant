"""Test live search capabilities."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

from agents.web_search_agent import WebSearchAgent
agent = WebSearchAgent()

queries = [
    "Latest news about NVDA stock",
    "Why did TSLA stock drop recently?",
    "What are analysts saying about Apple?",
    "Federal Reserve interest rate outlook 2025",
    "What is happening in the AI chip sector?",
    "MSFT earnings results",
]

print("=" * 65)
print("LIVE SEARCH TEST")
print("=" * 65)

for q in queries:
    r = agent.run(q)
    source = r.get("source_label", "?")
    n_results = len(r.get("news_items", []))
    sentiment = r.get("sentiment", "?")
    answer = r["answer"][:200].replace("\n", " ")

    print(f"\nQ: {q}")
    print(f"   Source: {source} | Results: {n_results} | Sentiment: {sentiment}")
    print(f"   Answer: {answer}...")
    if r.get("news_items"):
        print(f"   Top result: {r['news_items'][0]['title'][:70]}")

print("\n" + "=" * 65)
print("All live search queries completed ✅")
