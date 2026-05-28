# 📈 Stock Market Research Assistant (SMRA)

An AI-powered investment research agent combining RAG, Text-to-SQL, and live web search.

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                   Streamlit Chat UI                      │
└────────────────────────┬────────────────────────────────┘
                         │ user query
                         ▼
┌─────────────────────────────────────────────────────────┐
│                  Smart Query Router                      │
│   SQL keywords → SQL Agent                              │
│   RAG keywords → RAG Agent                              │
│   WEB keywords → Web Search Agent                       │
│   Mixed        → Hybrid (SQL+Web or RAG+SQL)            │
└──────┬──────────────────┬──────────────────┬────────────┘
       │                  │                  │
       ▼                  ▼                  ▼
┌────────────┐   ┌──────────────┐   ┌──────────────────┐
│ SQL Agent  │   │  RAG Agent   │   │ Web Search Agent │
│            │   │              │   │                  │
│ SQLite DB  │   │ FAISS Vector │   │ Tavily API /     │
│ OHLCV data │   │ Store + PDFs │   │ Mock news data   │
│ SMA/EMA/   │   │ 10-K filings │   │ Sentiment        │
│ RSI/Vol    │   │ Annual rpts  │   │ analysis         │
└────────────┘   └──────────────┘   └──────────────────┘
       │                  │                  │
       └──────────────────┴──────────────────┘
                         │
                         ▼
              Plotly Charts + Tables + Text
```

## Setup

### 1. Install dependencies

```bash
cd smra
pip install -r requirements.txt
```

### 2. Configure environment variables

```bash
copy .env.example .env
# Edit .env and add your API keys
```

| Variable | Required | Description |
|---|---|---|
| `ANTHROPIC_API_KEY` | Optional | Claude Sonnet for LLM synthesis |
| `OPENAI_API_KEY` | Optional | GPT-4o or text-embedding-3-small |
| `TAVILY_API_KEY` | Optional | Live news search |
| `DB_PATH` | Optional | SQLite path (default: `data/smra.db`) |
| `LLM_PROVIDER` | Optional | `anthropic` or `openai` (default: `anthropic`) |

> **Works without any API keys!** The system uses rule-based SQL analytics, a built-in financial knowledge base for RAG, and mock news data.

### 3. Generate the database

```bash
python data/generate_db.py
```

This creates `data/smra.db` with 7,560 rows of synthetic OHLCV data for 30 stocks across 2025.

### 4. Run the app

```bash
streamlit run app.py
```

The database is also auto-generated on first launch if it doesn't exist.

## Sample Queries

### SQL Analytics
- `Show NVDA's 20-day moving average for the last 30 trading days`
- `Which stocks had the best performance in Q1 2025?`
- `What is the RSI for TSLA?`
- `Show sector aggregation for Technology`
- `Calculate 30-day volatility for AAPL`
- `Show MSFT price history for the last 60 days`
- `What are the worst performing stocks in 2025?`

### RAG (Financial Reports)
- `What was Apple's revenue in the latest annual report?`
- `What is Microsoft's Azure growth rate?`
- `What are NVIDIA's key risk factors?`
- `Tell me about Amazon's AWS profitability`
- `What is Tesla's gross margin trend?`

### Web Search
- `Latest news about MSFT`
- `What happened to TSLA yesterday?`
- `Any analyst upgrades for AAPL?`
- `What is the market sentiment for NVDA?`

### Hybrid
- `Why did TSLA drop? Is it a buying opportunity?`
- `Compare Apple's fundamentals with its recent price performance`

## Project Structure

```
smra/
├── app.py                    # Streamlit UI
├── requirements.txt
├── .env.example
├── data/
│   ├── generate_db.py        # Synthetic data generator
│   └── smra.db               # SQLite database (auto-generated)
├── agents/
│   ├── router.py             # Smart query router
│   ├── sql_agent.py          # Text-to-SQL agent
│   ├── rag_agent.py          # RAG agent
│   └── web_search_agent.py   # Web search + sentiment
├── tools/
│   ├── sql_tools.py          # SQL analytics functions
│   └── chart_tools.py        # Plotly chart generators
└── utils/
    └── helpers.py            # Shared utilities
```

## Stock Universe

| Sector | Symbols |
|---|---|
| Technology | AAPL, MSFT, GOOGL, NVDA, META |
| Financials | JPM, BAC, GS, V, MA |
| Healthcare | JNJ, UNH, PFE, ABBV, MRK |
| Energy | XOM, CVX, COP, SLB, EOG |
| Consumer Discretionary | AMZN, TSLA, HD, MCD, NKE |
| Consumer Staples | PG, KO, WMT, COST, CL |

## Technical Indicators Supported

| Indicator | Description |
|---|---|
| SMA-N | Simple Moving Average (5, 10, 20, 50, 200-day) |
| EMA-N | Exponential Moving Average |
| RSI-14 | Relative Strength Index |
| Daily Returns | Day-over-day % change |
| Rolling Volatility | 30-day annualised standard deviation |
| Sector Aggregation | Avg close, total volume, avg market cap |
| Best/Worst Performers | Cumulative return ranking |
