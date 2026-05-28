"""
RAG Agent for SMRA.
Answers questions from financial PDFs (annual reports, 10-K filings).
Falls back to a built-in knowledge base when no PDFs are loaded.
"""

import os
import sys
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

# ── Built-in financial knowledge base ──────────────────────────────────────
KNOWLEDGE_BASE = [
    # Apple
    {"company": "Apple Inc.", "symbol": "AAPL", "source": "Apple 10-K FY2024", "section": "Financial Highlights",
     "content": "Apple Inc. reported total net sales of $391.0 billion for fiscal year 2024, compared to $383.3 billion in FY2023, representing a 2% increase. iPhone revenue was $201.2 billion (51% of total), Services revenue reached $96.2 billion (25% of total), a record high. Mac revenue was $29.9 billion, iPad $26.7 billion, and Wearables/Home/Accessories $37.0 billion. Gross margin improved to 46.2% from 44.1% in FY2023, driven by higher-margin Services growth."},
    {"company": "Apple Inc.", "symbol": "AAPL", "source": "Apple 10-K FY2024", "section": "Cash Flow",
     "content": "Apple generated $118.3 billion in operating cash flow in FY2024. Free cash flow was $108.8 billion after $9.5 billion in capital expenditures. The company returned $110.2 billion to shareholders through $15.0 billion in dividends and $95.2 billion in share repurchases. Apple held $65.2 billion in cash and marketable securities at year-end, with total debt of $101.3 billion."},
    {"company": "Apple Inc.", "symbol": "AAPL", "source": "Apple 10-K FY2024", "section": "Risk Factors",
     "content": "Key risks include: dependence on iPhone revenue (51% of sales), intense competition in all product categories, supply chain concentration in Asia (particularly China), regulatory scrutiny of App Store practices in the EU and US, and macroeconomic sensitivity affecting consumer spending on premium devices."},

    # Microsoft
    {"company": "Microsoft Corporation", "symbol": "MSFT", "source": "Microsoft 10-K FY2024", "section": "Financial Highlights",
     "content": "Microsoft reported revenue of $245.1 billion for fiscal year 2024, up 16% year-over-year. Intelligent Cloud segment (Azure) grew 21% to $105.4 billion. Productivity and Business Processes (Office, LinkedIn) grew 12% to $77.7 billion. More Personal Computing declined 3% to $62.0 billion. Operating income was $109.4 billion with an operating margin of 44.6%. Net income reached $88.1 billion."},
    {"company": "Microsoft Corporation", "symbol": "MSFT", "source": "Microsoft 10-K FY2024", "section": "Azure Growth",
     "content": "Azure and other cloud services revenue grew 29% in Q4 FY2024. Microsoft Cloud revenue surpassed $135 billion annually. AI services contributed approximately 7 percentage points to Azure growth. Microsoft Copilot integration across Office 365 drove enterprise adoption. Capital expenditure increased to $55.7 billion to support AI infrastructure buildout."},

    # NVIDIA
    {"company": "NVIDIA Corporation", "symbol": "NVDA", "source": "NVIDIA 10-K FY2024", "section": "Financial Highlights",
     "content": "NVIDIA reported record revenue of $60.9 billion for fiscal year 2024 (ending Jan 2024), up 122% year-over-year. Data Center segment revenue was $47.5 billion, up 217%, driven by AI/ML training demand for H100 GPUs. Gaming revenue was $10.4 billion, up 15%. Gross margin expanded to 72.7% from 56.9%. Net income was $29.8 billion, up 581%."},
    {"company": "NVIDIA Corporation", "symbol": "NVDA", "source": "NVIDIA 10-K FY2024", "section": "AI Strategy",
     "content": "NVIDIA's AI platform includes H100/H200 GPUs, NVLink interconnects, and the CUDA software ecosystem. The company launched Blackwell architecture GPUs in 2024 with 2.5x performance improvement over Hopper. NVIDIA DGX Cloud partnerships with major hyperscalers (AWS, Azure, GCP) expanded. The company guides for continued strong Data Center demand driven by generative AI workloads."},

    # Amazon
    {"company": "Amazon.com Inc.", "symbol": "AMZN", "source": "Amazon 10-K FY2024", "section": "Financial Highlights",
     "content": "Amazon reported net sales of $637.9 billion for FY2024, up 11% year-over-year. AWS revenue grew 17% to $107.6 billion with operating income of $39.8 billion (37% margin). North America retail operating income was $19.0 billion. International retail returned to profitability at $3.8 billion. Advertising revenue grew 18% to $56.2 billion. Total operating income was $68.6 billion, up 201%."},

    # Tesla
    {"company": "Tesla Inc.", "symbol": "TSLA", "source": "Tesla 10-K FY2024", "section": "Financial Highlights",
     "content": "Tesla reported total revenue of $97.7 billion for FY2024, up 1% year-over-year. Automotive revenue was $77.1 billion, down 6% due to price reductions. Energy Generation and Storage revenue grew 67% to $10.1 billion. Services revenue grew 27% to $10.5 billion. Gross margin declined to 17.9% from 19.3% due to aggressive pricing. Net income was $7.1 billion, down 53%."},

    # JPMorgan
    {"company": "JPMorgan Chase & Co.", "symbol": "JPM", "source": "JPMorgan 10-K FY2024", "section": "Financial Highlights",
     "content": "JPMorgan Chase reported record net income of $58.5 billion for FY2024, up 18% year-over-year. Net revenue was $177.6 billion. Return on equity was 17%. Net interest income was $92.6 billion, benefiting from higher interest rates. Investment Banking fees recovered 31% to $8.9 billion. The bank maintained a CET1 ratio of 15.7%, well above regulatory requirements."},

    # Meta
    {"company": "Meta Platforms Inc.", "symbol": "META", "source": "Meta 10-K FY2024", "section": "Financial Highlights",
     "content": "Meta reported revenue of $164.5 billion for FY2024, up 22% year-over-year, driven by advertising. Daily Active People across the Family of Apps reached 3.35 billion. Operating income was $69.4 billion with a 42% operating margin. Reality Labs segment lost $17.7 billion. Capital expenditure guidance for 2025 was raised to $60-65 billion for AI infrastructure. Free cash flow was $52.1 billion."},

    # Alphabet/Google
    {"company": "Alphabet Inc.", "symbol": "GOOGL", "source": "Alphabet 10-K FY2024", "section": "Financial Highlights",
     "content": "Alphabet reported revenue of $350.0 billion for FY2024, up 14% year-over-year. Google Search revenue grew 13% to $198.1 billion. Google Cloud grew 28% to $43.2 billion with operating income of $11.4 billion. YouTube advertising revenue was $36.1 billion. Operating income was $112.4 billion with a 32% margin. Net income was $100.1 billion. The company announced its first-ever dividend of $0.20 per share."},

    # Johnson & Johnson
    {"company": "Johnson & Johnson", "symbol": "JNJ", "source": "J&J 10-K FY2024", "section": "Financial Highlights",
     "content": "Johnson & Johnson reported sales of $88.8 billion for FY2024, up 4.3% operationally. MedTech segment grew 4.4% to $31.4 billion. Innovative Medicine (Pharmaceuticals) grew 4.2% to $57.4 billion. Key growth drivers included Darzalex (multiple myeloma), Tremfya, and Erleada. The company completed the Kenvue spin-off of consumer health products in 2023. Adjusted EPS was $9.98."},

    # ExxonMobil
    {"company": "Exxon Mobil Corporation", "symbol": "XOM", "source": "ExxonMobil 10-K FY2024", "section": "Financial Highlights",
     "content": "ExxonMobil reported earnings of $33.7 billion for FY2024, down from $55.7 billion in FY2023 due to lower commodity prices. Revenue was $398.7 billion. The company completed the $60 billion acquisition of Pioneer Natural Resources, adding 1.3 million BOE/day of production. Capital expenditure was $23.2 billion. The company returned $19.8 billion to shareholders through dividends and buybacks."},

    # Walmart
    {"company": "Walmart Inc.", "symbol": "WMT", "source": "Walmart 10-K FY2025", "section": "Financial Highlights",
     "content": "Walmart reported net sales of $680.0 billion for fiscal year 2025 (ending Jan 2025), up 5.1% year-over-year. US comparable sales grew 4.9%. Sam's Club US comparable sales grew 7.0%. Walmart International grew 8.0% in constant currency. Operating income grew 8.3% to $27.5 billion. eCommerce sales grew 22% globally. Advertising revenue (Walmart Connect) grew 28%."},

    # General sector summaries
    {"company": "Technology Sector", "symbol": "TECH", "source": "Sector Analysis 2024", "section": "Overview",
     "content": "The Technology sector in 2024 was dominated by AI infrastructure spending. NVIDIA, Microsoft, and Alphabet led gains driven by generative AI adoption. Key themes: cloud computing growth (AWS, Azure, GCP), AI chip demand (NVIDIA H100/H200), software monetization of AI (Microsoft Copilot, Google Gemini). The sector saw P/E multiple expansion as investors priced in AI-driven earnings growth."},
    {"company": "Energy Sector", "symbol": "ENERGY", "source": "Sector Analysis 2024", "section": "Overview",
     "content": "The Energy sector faced headwinds in 2024 from lower oil prices (WTI averaged ~$77/barrel vs $82 in 2023). Major themes: consolidation (ExxonMobil-Pioneer, Chevron-Hess), LNG export expansion, energy transition investments. Permian Basin production hit record highs. Natural gas prices remained depressed due to oversupply. Dividend yields remained attractive at 3-5%."},
    {"company": "Healthcare Sector", "symbol": "HEALTH", "source": "Sector Analysis 2024", "section": "Overview",
     "content": "Healthcare sector in 2024 was shaped by GLP-1 weight-loss drug demand (Ozempic, Wegovy), biosimilar competition for aging biologics, and Medicare drug price negotiations under the Inflation Reduction Act. UnitedHealth Group faced regulatory scrutiny. Pfizer struggled post-COVID with declining vaccine revenue. M&A activity remained elevated as companies sought pipeline replenishment."},
]


class RAGAgent:
    """
    Retrieval-Augmented Generation agent for financial document Q&A.
    Uses FAISS for vector search and falls back to keyword search if unavailable.
    """

    def __init__(self):
        self._vectorstore = None
        self._embeddings = None
        self._llm = None
        self._initialized = False

    def _get_embeddings(self):
        if self._embeddings is not None:
            return self._embeddings
        # Try OpenAI embeddings first
        openai_key = os.getenv("OPENAI_API_KEY", "").strip()
        if openai_key:
            try:
                from langchain_openai import OpenAIEmbeddings
                self._embeddings = OpenAIEmbeddings(
                    model="text-embedding-3-small",
                    api_key=openai_key,
                )
                return self._embeddings
            except Exception:
                pass
        # Fallback: HuggingFace sentence-transformers (offline)
        try:
            try:
                from langchain_huggingface import HuggingFaceEmbeddings
            except ImportError:
                from langchain_community.embeddings import HuggingFaceEmbeddings
            self._embeddings = HuggingFaceEmbeddings(
                model_name="all-MiniLM-L6-v2",
                model_kwargs={"device": "cpu"},
            )
            return self._embeddings
        except Exception:
            return None

    def _get_llm(self):
        if self._llm is not None:
            return self._llm
        from utils.llm_factory import get_llm
        self._llm = get_llm(max_tokens=1024)
        return self._llm

    def _init_vectorstore(self):
        """Build FAISS index from the built-in knowledge base."""
        if self._initialized:
            return
        embeddings = self._get_embeddings()
        if embeddings is None:
            self._initialized = True
            return
        try:
            from langchain_community.vectorstores import FAISS
            from langchain_core.documents import Document

            docs = [
                Document(
                    page_content=item["content"],
                    metadata={
                        "source": item["source"],
                        "section": item["section"],
                        "company": item["company"],
                        "symbol": item["symbol"],
                    },
                )
                for item in KNOWLEDGE_BASE
            ]
            self._vectorstore = FAISS.from_documents(docs, embeddings)
        except Exception:
            self._vectorstore = None
        self._initialized = True

    def ingest_pdf(self, pdf_path: str) -> int:
        """
        Ingest a PDF file into the vector store.
        Returns the number of chunks added.
        """
        self._init_vectorstore()
        embeddings = self._get_embeddings()
        if embeddings is None:
            raise RuntimeError("No embedding model available. Set OPENAI_API_KEY or install sentence-transformers.")

        try:
            from langchain_community.document_loaders import PyPDFLoader
            from langchain.text_splitter import RecursiveCharacterTextSplitter
            from langchain_community.vectorstores import FAISS

            loader = PyPDFLoader(pdf_path)
            pages = loader.load()

            splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                separators=["\n\n", "\n", ". ", " "],
            )
            chunks = splitter.split_documents(pages)

            # Tag with source filename
            fname = os.path.basename(pdf_path)
            for chunk in chunks:
                chunk.metadata["source"] = fname

            if self._vectorstore is None:
                self._vectorstore = FAISS.from_documents(chunks, embeddings)
            else:
                self._vectorstore.add_documents(chunks)

            return len(chunks)
        except Exception as e:
            raise RuntimeError(f"PDF ingestion failed: {e}")

    def _keyword_search(self, query: str, top_k: int = 5) -> list:
        """Fallback keyword-based search over the knowledge base."""
        q_words = set(query.lower().split())
        scored = []
        for item in KNOWLEDGE_BASE:
            text = (item["content"] + " " + item["company"] + " " + item["symbol"]).lower()
            score = sum(1 for w in q_words if w in text)
            scored.append((score, item))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:top_k] if _ > 0]

    def _retrieve(self, query: str, top_k: int = 5) -> list:
        """Retrieve relevant documents using vector search or keyword fallback."""
        self._init_vectorstore()
        if self._vectorstore is not None:
            try:
                docs = self._vectorstore.similarity_search(query, k=top_k)
                return [
                    {
                        "content": d.page_content,
                        "source": d.metadata.get("source", "Unknown"),
                        "section": d.metadata.get("section", ""),
                        "company": d.metadata.get("company", ""),
                    }
                    for d in docs
                ]
            except Exception:
                pass
        # Fallback
        results = self._keyword_search(query, top_k)
        return [
            {
                "content": r["content"],
                "source": r["source"],
                "section": r["section"],
                "company": r["company"],
            }
            for r in results
        ]

    def _synthesise(self, query: str, context_docs: list) -> str:
        """Generate an answer from retrieved context."""
        context = "\n\n---\n\n".join(
            f"[{d['source']} | {d['section']}]\n{d['content']}"
            for d in context_docs
        )

        llm = self._get_llm()
        if llm is None:
            # Rule-based: return the most relevant chunk with a header
            if context_docs:
                best = context_docs[0]
                return (
                    f"**From {best['source']} — {best['section']}:**\n\n"
                    f"{best['content']}\n\n"
                    + (f"*Additional context from {context_docs[1]['source']}:*\n{context_docs[1]['content'][:300]}..." if len(context_docs) > 1 else "")
                )
            return "I don't have specific information about that in my knowledge base. Try uploading a relevant PDF."

        system = (
            "You are a financial analyst assistant. Answer the user's question using ONLY "
            "the provided context from financial documents. Be precise, cite specific numbers, "
            "and reference the source document. If the context doesn't contain the answer, "
            "say so clearly. Keep the response under 250 words."
        )
        human = f"Context:\n{context}\n\nQuestion: {query}"

        try:
            from langchain_core.messages import HumanMessage, SystemMessage
            response = llm.invoke([SystemMessage(content=system), HumanMessage(content=human)])
            return response.content
        except Exception as e:
            if context_docs:
                return f"**From {context_docs[0]['source']}:**\n\n{context_docs[0]['content']}"
            return f"Error generating response: {e}"

    def run(self, query: str) -> dict:
        """
        Run the RAG agent.

        Returns:
            {
                "answer" : str,
                "sources": list[dict],
            }
        """
        docs = self._retrieve(query, top_k=5)
        answer = self._synthesise(query, docs)

        sources = [
            {"source": d["source"], "section": d["section"], "company": d["company"]}
            for d in docs
        ]

        return {"answer": answer, "sources": sources}
