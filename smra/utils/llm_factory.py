"""
Centralised LLM factory for SMRA.
Supports Anthropic (Claude), OpenAI (GPT-4o), and Groq (Llama / Mixtral).
Priority: explicit provider env var → first available key.
"""

import os
from dotenv import load_dotenv

load_dotenv()


def get_llm(max_tokens: int = 1024):
    """
    Return a LangChain chat model based on available API keys.

    Priority order:
      1. LLM_PROVIDER env var (anthropic | openai | groq)
      2. First key that is set: GROQ → ANTHROPIC → OPENAI
    Returns None if no key is available.
    """
    provider   = os.getenv("LLM_PROVIDER", "").lower().strip()
    groq_key   = os.getenv("GROQ_API_KEY", "").strip()
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    # If provider is explicitly set, try that first
    if provider == "groq" and groq_key:
        return _groq(groq_key, max_tokens)
    if provider == "anthropic" and anthropic_key:
        return _anthropic(anthropic_key, max_tokens)
    if provider == "openai" and openai_key:
        return _openai(openai_key, max_tokens)

    # Auto-detect: first available key
    if groq_key:
        return _groq(groq_key, max_tokens)
    if anthropic_key:
        return _anthropic(anthropic_key, max_tokens)
    if openai_key:
        return _openai(openai_key, max_tokens)

    return None


def _groq(api_key: str, max_tokens: int):
    try:
        from langchain_groq import ChatGroq
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            api_key=api_key,
            max_tokens=max_tokens,
            temperature=0.1,
        )
    except Exception as e:
        print(f"[LLM Factory] Groq init failed: {e}")
        return None


def _anthropic(api_key: str, max_tokens: int):
    try:
        from langchain_anthropic import ChatAnthropic
        return ChatAnthropic(
            model="claude-3-5-sonnet-20241022",
            api_key=api_key,
            max_tokens=max_tokens,
        )
    except Exception as e:
        print(f"[LLM Factory] Anthropic init failed: {e}")
        return None


def _openai(api_key: str, max_tokens: int):
    try:
        from langchain_openai import ChatOpenAI
        return ChatOpenAI(
            model="gpt-4o",
            api_key=api_key,
            max_tokens=max_tokens,
        )
    except Exception as e:
        print(f"[LLM Factory] OpenAI init failed: {e}")
        return None


def active_provider() -> str:
    """Return a human-readable label for the active LLM provider."""
    provider   = os.getenv("LLM_PROVIDER", "").lower().strip()
    groq_key   = os.getenv("GROQ_API_KEY", "").strip()
    anthropic_key = os.getenv("ANTHROPIC_API_KEY", "").strip()
    openai_key = os.getenv("OPENAI_API_KEY", "").strip()

    if provider == "groq" and groq_key:
        return "Groq (Llama-3.3-70b)"
    if provider == "anthropic" and anthropic_key:
        return "Anthropic (Claude 3.5 Sonnet)"
    if provider == "openai" and openai_key:
        return "OpenAI (GPT-4o)"
    if groq_key:
        return "Groq (Llama-3.3-70b)"
    if anthropic_key:
        return "Anthropic (Claude 3.5 Sonnet)"
    if openai_key:
        return "OpenAI (GPT-4o)"
    return "None (rule-based fallback)"
