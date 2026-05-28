"""
Stock Market Research Assistant (SMRA) — Streamlit UI
Run: streamlit run app.py
"""

import os
import sys
import tempfile

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ── Path setup ──────────────────────────────────────────────────────────────
sys.path.insert(0, os.path.dirname(__file__))

# ── Page config ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="SMRA — Stock Market Research Assistant",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .route-badge {
        display: inline-block;
        padding: 2px 10px;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-bottom: 6px;
    }
    .badge-SQL { background: #1e3a5f; color: #60a5fa; }
    .badge-RAG { background: #1a3a2a; color: #34d399; }
    .badge-WEB { background: #3a1a2a; color: #f472b6; }
    .badge-HYBRID_SQL_WEB { background: #2a2a1a; color: #fbbf24; }
    .badge-HYBRID_RAG_SQL { background: #1a2a3a; color: #a78bfa; }
    .sentiment-positive { color: #34d399; font-weight: 600; }
    .sentiment-negative { color: #f87171; font-weight: 600; }
    .sentiment-neutral  { color: #94a3b8; font-weight: 600; }
    .news-card {
        border: 1px solid #334155;
        border-radius: 8px;
        padding: 12px;
        margin-bottom: 8px;
        background: #0f172a;
    }
    .source-chip {
        display: inline-block;
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 6px;
        padding: 2px 8px;
        font-size: 0.72rem;
        color: #94a3b8;
        margin: 2px;
    }
    .disclaimer {
        background: #1c1917;
        border-left: 3px solid #f59e0b;
        padding: 10px 14px;
        border-radius: 4px;
        font-size: 0.82rem;
        color: #d6d3d1;
        margin-top: 16px;
    }
    div[data-testid="stChatMessage"] { padding: 8px 0; }
</style>
""", unsafe_allow_html=True)

# ── Session state ────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "router" not in st.session_state:
    st.session_state.router = None
if "rag_agent" not in st.session_state:
    st.session_state.rag_agent = None


# ── Helpers ──────────────────────────────────────────────────────────────────
ROUTE_LABELS = {
    "SQL": "📊 SQL Analytics",
    "RAG": "📄 Document RAG",
    "WEB": "🌐 Web Search",
    "HYBRID_SQL_WEB": "🔀 Hybrid: SQL + Web",
    "HYBRID_RAG_SQL": "🔀 Hybrid: RAG + SQL",
}

SENTIMENT_EMOJI = {"Positive": "🟢", "Negative": "🔴", "Neutral": "🟡"}


def get_router():
    if st.session_state.router is None:
        from agents.router import QueryRouter
        st.session_state.router = QueryRouter()
    return st.session_state.router


def get_rag_agent():
    if st.session_state.rag_agent is None:
        from agents.rag_agent import RAGAgent
        st.session_state.rag_agent = RAGAgent()
    return st.session_state.rag_agent


def ensure_db():
    """Generate the database if it doesn't exist."""
    db_path = os.getenv("DB_PATH", "data/smra.db")
    if not os.path.exists(db_path):
        with st.spinner("⚙️ Generating stock price database for the first time…"):
            try:
                from data.generate_db import create_database
                create_database(db_path)
                st.success("✅ Database ready!")
            except Exception as e:
                st.error(f"Failed to create database: {e}")
                return False
    return True


def render_route_badge(route: str):
    label = ROUTE_LABELS.get(route, route)
    css_class = f"badge-{route}"
    st.markdown(
        f'<span class="route-badge {css_class}">{label}</span>',
        unsafe_allow_html=True,
    )


def render_news_items(news_items: list, source_label: str = ""):
    if not news_items:
        return
    header = f"**📰 Search Results**"
    if source_label:
        src_color = {"Tavily": "#10b981", "DuckDuckGo": "#f59e0b", "Mock (offline)": "#64748b"}.get(source_label, "#94a3b8")
        header += f' &nbsp;<span style="background:{src_color}22;color:{src_color};border:1px solid {src_color}44;border-radius:8px;padding:1px 8px;font-size:0.72rem;font-weight:600">{source_label}</span>'
    st.markdown(header, unsafe_allow_html=True)
    for item in news_items[:6]:
        sentiment = item.get("sentiment", "Neutral")
        emoji = SENTIMENT_EMOJI.get(sentiment, "🟡")
        title = item.get("title", "No title")
        summary = item.get("summary", "")
        url = item.get("url", "#")
        published = item.get("published", "")
        with st.container():
            st.markdown(
                f"""<div class="news-card">
                <strong>{title}</strong><br>
                <small style="color:#64748b">{published}</small>
                &nbsp;&nbsp;<span class="sentiment-{sentiment.lower()}">{emoji} {sentiment}</span><br>
                <span style="color:#cbd5e1;font-size:0.88rem">{summary[:300]}{'…' if len(summary)>300 else ''}</span><br>
                <a href="{url}" target="_blank" style="font-size:0.78rem;color:#60a5fa">🔗 Read more</a>
                </div>""",
                unsafe_allow_html=True,
            )


def render_sources(sources: list):
    if not sources:
        return
    st.markdown("**📚 Sources:**")
    chips = " ".join(
        f'<span class="source-chip">📄 {s["source"]} — {s["section"]}</span>'
        for s in sources[:5]
    )
    st.markdown(chips, unsafe_allow_html=True)


def render_result(result: dict):
    """Render a full agent result in the chat."""
    # Use a per-render counter to guarantee unique widget keys
    if "render_count" not in st.session_state:
        st.session_state.render_count = 0
    st.session_state.render_count += 1
    uid = st.session_state.render_count

    route = result.get("route", "SQL")
    render_route_badge(route)

    # Main answer
    st.markdown(result.get("answer", ""))

    # Chart
    if result.get("chart") is not None:
        st.plotly_chart(result["chart"], use_container_width=True, key=f"chart_{uid}")

    # Data table
    if result.get("data") is not None:
        df = result["data"]
        if not df.empty:
            with st.expander("📋 View Data Table", expanded=False):
                if "date" in df.columns:
                    df = df.copy()
                    df["date"] = df["date"].astype(str).str[:10]
                st.dataframe(df, use_container_width=True)
                csv = df.to_csv(index=False)
                st.download_button(
                    "⬇️ Download CSV",
                    data=csv,
                    file_name="smra_data.csv",
                    mime="text/csv",
                    key=f"dl_{uid}",
                )

    # News items
    if result.get("news_items"):
        render_news_items(result["news_items"], result.get("source_label", ""))

    # Sources
    if result.get("sources"):
        render_sources(result["sources"])

    # Disclaimer
    st.markdown(
        '<div class="disclaimer">⚠️ <strong>Disclaimer:</strong> This information is for '
        'educational purposes only and does <strong>not</strong> constitute financial advice. '
        'Always consult a licensed financial advisor before making investment decisions.</div>',
        unsafe_allow_html=True,
    )


# ── Sidebar ──────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("## 📈 SMRA Settings")
    st.markdown("---")

    st.markdown("### 🔑 API Keys")
    st.caption("Keys are stored in session only, not saved to disk.")

    groq_key = st.text_input(
        "Groq API Key (Llama-3.3-70b) ⭐ Recommended",
        value=os.getenv("GROQ_API_KEY", ""),
        type="password",
        placeholder="gsk_...",
    )
    anthropic_key = st.text_input(
        "Anthropic API Key (Claude 3.5)",
        value=os.getenv("ANTHROPIC_API_KEY", ""),
        type="password",
        placeholder="sk-ant-...",
    )
    openai_key = st.text_input(
        "OpenAI API Key (GPT-4o)",
        value=os.getenv("OPENAI_API_KEY", ""),
        type="password",
        placeholder="sk-...",
    )
    tavily_key = st.text_input(
        "Tavily API Key (live news)",
        value=os.getenv("TAVILY_API_KEY", ""),
        type="password",
        placeholder="tvly-...",
    )

    if st.button("💾 Apply Keys", use_container_width=True):
        if groq_key:
            os.environ["GROQ_API_KEY"] = groq_key
            os.environ["LLM_PROVIDER"] = "groq"
        if anthropic_key:
            os.environ["ANTHROPIC_API_KEY"] = anthropic_key
            if not groq_key:
                os.environ["LLM_PROVIDER"] = "anthropic"
        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key
            if not groq_key and not anthropic_key:
                os.environ["LLM_PROVIDER"] = "openai"
        if tavily_key:
            os.environ["TAVILY_API_KEY"] = tavily_key
        # Reset agents so they pick up new keys
        st.session_state.router = None
        st.session_state.rag_agent = None
        st.success("Keys applied! Agents reloaded.")

    # Show active provider
    try:
        from utils.llm_factory import active_provider
        provider_label = active_provider()
    except Exception:
        provider_label = "Unknown"
    st.caption(f"🤖 Active LLM: **{provider_label}**")

    st.markdown("---")
    st.markdown("### 📄 Upload Financial PDF")
    uploaded_pdf = st.file_uploader(
        "Upload annual report / 10-K",
        type=["pdf"],
        help="PDF will be chunked and added to the RAG knowledge base.",
    )
    if uploaded_pdf is not None:
        if st.button("📥 Ingest PDF", use_container_width=True):
            with st.spinner("Ingesting PDF…"):
                try:
                    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                        tmp.write(uploaded_pdf.read())
                        tmp_path = tmp.name
                    rag = get_rag_agent()
                    n_chunks = rag.ingest_pdf(tmp_path)
                    os.unlink(tmp_path)
                    st.success(f"✅ Ingested {n_chunks} chunks from '{uploaded_pdf.name}'")
                except Exception as e:
                    st.error(f"Ingestion failed: {e}")

    st.markdown("---")
    st.markdown("### ℹ️ About")
    st.markdown("""
**SMRA** is an AI-powered stock research assistant combining:
- 📊 **SQL Analytics** — historical OHLCV, SMA, EMA, RSI
- 📄 **RAG** — financial reports & 10-K filings
- 🌐 **Web Search** — live news & sentiment

**30 stocks** across 6 sectors | **2025 data**
    """)

    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()


# ── Main UI ──────────────────────────────────────────────────────────────────
st.title("📈 Stock Market Research Assistant")
st.caption("Ask about stock prices, financial reports, or the latest market news.")

# Ensure DB exists
if not ensure_db():
    st.stop()

# ── Sample query buttons ─────────────────────────────────────────────────────
SAMPLE_QUERIES = [
    "Show NVDA's 20-day moving average for the last 30 trading days",
    "Which stocks had the best performance in Q1 2025?",
    "What is the RSI for TSLA?",
    "Show sector aggregation for Technology",
    "What was Apple's revenue in the latest annual report?",
    "Latest news about MSFT",
    "Calculate 30-day volatility for AAPL",
    "Why did NVDA stock drop recently?",
    "What are analysts saying about TSLA?",
    "Show me the worst performing stocks in 2025",
    "What is happening in the AI chip sector?",
    "Federal Reserve interest rate outlook 2025",
]

st.markdown("**💡 Try a sample query:**")
cols = st.columns(3)
for i, q in enumerate(SAMPLE_QUERIES):
    if cols[i % 3].button(q[:42] + ("…" if len(q) > 42 else ""), key=f"sample_{i}", use_container_width=True):
        if not st.session_state.messages or st.session_state.messages[-1].get("content") != q:
            st.session_state.messages.append({"role": "user", "content": q})
        st.rerun()

st.markdown("---")

# ── Chat history ─────────────────────────────────────────────────────────────
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.markdown(msg["content"])
        else:
            if isinstance(msg["content"], dict):
                render_result(msg["content"])
            else:
                st.markdown(msg["content"])

# ── Process any pending unanswered message (from sample buttons or rerun) ────
def _process_query(prompt: str):
    """Run the router and append the assistant response to session state."""
    with st.chat_message("assistant"):
        with st.spinner("🔍 Analysing…"):
            try:
                router = get_router()
                result = router.run(prompt)
                render_result(result)
                st.session_state.messages.append({"role": "assistant", "content": result})
            except Exception as e:
                error_msg = f"⚠️ Error: {str(e)}\n\nPlease check your API keys or try a different query."
                st.error(error_msg)
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": {
                        "route": "SQL", "answer": error_msg,
                        "data": None, "chart": None,
                        "sources": None, "news_items": None, "sentiment": None,
                    }
                })

# If the last message is from the user with no assistant reply yet, process it
if (
    st.session_state.messages
    and st.session_state.messages[-1]["role"] == "user"
):
    _process_query(st.session_state.messages[-1]["content"])

# ── Chat input ───────────────────────────────────────────────────────────────
if prompt := st.chat_input("Ask about stocks, financials, or market news…"):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    _process_query(prompt)
