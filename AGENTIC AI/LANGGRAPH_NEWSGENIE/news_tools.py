import os
import requests
from datetime import datetime, timezone
import tavily
from typing import Dict, List, Any
import settings
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import Tool
from langchain_core.output_parsers import JsonOutputParser

# ---------- LLM Bind Tools ----------
def create_news_tools():
    """Create LangChain tools for news processing"""
    if not settings.OPENAI_API_KEY:
        return []
        
    llm = ChatOpenAI(
        model="gpt-4-turbo-preview",
        temperature=0.2,
        openai_api_key=settings.OPENAI_API_KEY
    )

    # Tool for extracting entities from query
    entity_prompt = ChatPromptTemplate.from_messages([
        ("system", "Extract key entities and topics from the query. Return as JSON list."),
        ("human", "{query}")
    ])
    entity_parser = JsonOutputParser()
    entity_chain = entity_prompt | llm | entity_parser
    
    entity_tool = Tool(
        name="extract_entities",
        description="Extracts key entities and topics from a query",
        func=lambda x: entity_chain.invoke({"query": x})
    )

    # Tool for summarizing news
    summarize_prompt = ChatPromptTemplate.from_messages([
        ("system", "Summarize the news content concisely and professionally. Include key facts and context."),
        ("human", "{content}")
    ])
    summarize_chain = summarize_prompt | llm
    
    summarize_tool = Tool(
        name="summarize_news",
        description="Summarizes news content into a concise form",
        func=lambda x: summarize_chain.invoke({"content": x})
    )

    return [entity_tool, summarize_tool]

# ---------- LLM helper (with LangChain integration) ----------
def llm_answer(prompt: str) -> str:
    """
    Returns a helpful answer using LangChain and OpenAI.
    Falls back to rule-based if no API key.
    """
    if settings.OPENAI_API_KEY:
        try:
            llm = ChatOpenAI(
                model="gpt-4-turbo-preview",
                temperature=0.2,
                openai_api_key=settings.OPENAI_API_KEY
            )
            prompt_template = ChatPromptTemplate.from_messages([
                ("system", "Be concise and helpful."),
                ("human", "{query}")
            ])
            chain = prompt_template | llm
            response = chain.invoke({"query": prompt})
            return response.content
        except Exception as e:
            return f"(LLM fallback) {simple_rule_based_answer(prompt)}\n\n[LLM error: {e}]"
    return simple_rule_based_answer(prompt)

def simple_rule_based_answer(prompt: str) -> str:
    # super simple fallback so the app is always functional
    prompt = prompt.strip()
    if len(prompt) < 12:
        return f"You asked: {prompt}\nHere’s a brief answer: (demo mode) This is a general reply."
    return f"(demo mode) Here's a concise answer to your question:\n\n{prompt}\n\nConsider asking 'news about <topic>' for curated headlines."

# ---------- News fetch ----------
def fetch_news(q: str, page_size: int = 8) -> List[Dict[str, Any]]:
    """
    Fetches news from NewsAPI.org (if key present). Returns a list of dicts with:
    title, url, source, published_at, description
    """
    key = settings.NEWS_API_KEY
    if not key:
        return []  # no key → no remote calls; app will gracefully fallback

    try:
        r = requests.get(
            "https://newsapi.org/v2/everything",
            params={
                "q": q,
                "language": "en",
                "pageSize": page_size,
                "sortBy": "publishedAt",
                "apiKey": key,
            },
            timeout=12,
        )
        data = r.json()
        articles = data.get("articles", [])
        def norm(a):
            return {
                "title": a.get("title"),
                "url": a.get("url"),
                "source": (a.get("source") or {}).get("name"),
                "published_at": a.get("publishedAt"),
                "description": a.get("description"),
            }
        return [norm(a) for a in articles if a.get("title") and a.get("url")]
    except Exception:
        return []

# ---------- Web search (stub; keep optional to avoid extra deps) ----------
def web_search_snippets(q: str, k: int = 5) -> List[Dict[str, str]]:
    """
    Uses Tavily API for web search results.
    Returns list of dicts with title, url, and snippet.
    """
    try:
        client = tavily.TavilyClient(api_key=settings.TAVILY_API_KEY)
        res = client.search(q, max_results=k)
        return [{"title": it["title"], "url": it["url"], "snippet": it["content"][:160]} 
                for it in res["results"]]
    except Exception as e:
        print(f"Tavily search error: {e}")
        return []

# ---------- Reliability filters ----------
def _within_days(iso_ts: str, days: int) -> bool:
    try:
        dt = datetime.fromisoformat(iso_ts.replace("Z", "+00:00"))
        return (datetime.now(timezone.utc) - dt).days <= days
    except Exception:
        return True  # if missing/invalid timestamp, don't discard outright

def filter_and_dedupe(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out, seen = [], set()
    for it in items:
        title = (it.get("title") or "")[:140]
        src = it.get("source") or ""
        ok_src = (src in settings.WHITELIST) if settings.STRICT_SOURCES else True
        ok_time = _within_days(it.get("published_at") or "", settings.RECENCY_DAYS)
        if title and title not in seen and ok_src and ok_time:
            seen.add(title)
            out.append(it)
    return out[:8]
