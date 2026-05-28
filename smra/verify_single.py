"""Quick single-query test to verify search + LLM answer quality."""
import sys, os, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(__file__))

from agents.web_search_agent import WebSearchAgent
agent = WebSearchAgent()

q = "Latest news about NVDA stock"
print(f"Query: {q}")
print("-" * 60)
r = agent.run(q)
print(f"Source: {r['source_label']} | Results: {len(r['news_items'])} | Sentiment: {r['sentiment']}")
print()
print("ANSWER:")
print(r["answer"])
print()
if r["news_items"]:
    print("TOP RESULTS:")
    for item in r["news_items"][:3]:
        print(f"  - {item['title']}")
        print(f"    {item['summary'][:120]}...")
