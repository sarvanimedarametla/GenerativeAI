from langgraph.graph import StateGraph
from langgraph.checkpoint.sqlite import SqliteSaver
from typing import Literal
import os
from state import NewsGenieState
import settings
from news_tools import llm_answer, fetch_news, web_search_snippets, filter_and_dedupe, create_news_tools
from langchain_core.tools import BaseTool as Tool

# --------- Tool helpers ---------
def _run_tool(state: NewsGenieState, tool: Tool) -> NewsGenieState:
    """Helper to run a LangChain tool and update state"""
    try:
        result = tool.run(state.user_query)
        if tool.name == "extract_entities":
            state.entities.extend(result)
        elif tool.name == "summarize_news":
            state.draft = result
    except Exception as e:
        print(f"Tool {tool.name} failed: {e}")
    return state

# --------- Node implementations ---------
def classify_intent(state: NewsGenieState) -> NewsGenieState:
    text = (state.user_query or "").lower()
    news_markers = ["news", "headlines", "breaking", "earnings", "market", "transfer", "score"]
    state.intent = "news" if any(k in text for k in news_markers) else "general"

    # quick category guess if not provided
    if not state.category:
        for alias, name in [("tech", "technology"), ("ai", "technology"),
                            ("stock", "finance"), ("finance", "finance"),
                            ("sports", "sports"), ("game", "sports")]:
            if alias in text:
                state.category = name
                break
    return state

def expand_query(state: NewsGenieState) -> NewsGenieState:
    words = [w.strip(".,!?:;()[]") for w in state.user_query.split() if len(w) > 3]
    # simple dedupe while preserving order
    uniq = []
    for w in words:
        if w.lower() not in [u.lower() for u in uniq]:
            uniq.append(w)
    state.entities = uniq[:12]
    return state

def do_fetch_news(state: NewsGenieState) -> NewsGenieState:
    q = " ".join(state.entities) or state.user_query
    items = fetch_news(q=q, page_size=8)
    state.news_items = filter_and_dedupe(items)
    if state.news_items:
        state.response_source = "News API"
    else:
        state.flags["needs_fallback"] = True
    return state

def do_search(state: NewsGenieState) -> NewsGenieState:
    q = " ".join(state.entities) or state.user_query
    state.web_results = web_search_snippets(q, k=5)
    if state.web_results:
        state.response_source = "Tavily/Web Search"
    return state

def summarize_and_cite(state: NewsGenieState) -> NewsGenieState:
    if state.news_items:
        bullets = [
            f"- **{it['title']}** — {it.get('source','?')} ([link]({it['url']}))"
            for it in state.news_items
        ]
        state.final_answer = "Here’s the latest:\n\n" + "\n".join(bullets)
        state.response_source = state.response_source or "News API"
        return state

    if state.web_results:
        bullets = [
            f"- **{it['title']}** ([link]({it['url']})) — {it.get('snippet','')}"
            for it in state.web_results
        ]
        state.final_answer = "Couldn’t verify via trusted sources; showing general web results:\n\n" + "\n".join(bullets)
        state.response_source = state.response_source or "Tavily/Web Search"
    else:
        state.final_answer = "No reliable recent items found. Try a broader query or different keywords."
        state.response_source = "None"
    return state

def general_qa(state: NewsGenieState) -> NewsGenieState:
    state.final_answer = llm_answer(f"Answer concisely.\nQ: {state.user_query}")
    state.response_source = "LLM"
    return state

def finalize(state: NewsGenieState) -> NewsGenieState:
    return state

# --------- Graph wiring ---------
def build_graph():
    # Initialize LangChain tools
    news_tools = create_news_tools()
    
    g = StateGraph(NewsGenieState)

    # Add core nodes
    g.add_node("classify_intent", classify_intent)
    g.add_node("expand_query", expand_query)
    g.add_node("do_fetch_news", do_fetch_news)
    g.add_node("do_search", do_search)
    g.add_node("summarize_and_cite", summarize_and_cite)
    g.add_node("general_qa", general_qa)
    g.add_node("finalize", finalize)
    
    # Add LangChain tool nodes if available
    if news_tools:
        for tool in news_tools:
            g.add_node(f"tool_{tool.name}", lambda state, t=tool: _run_tool(state, t))

    g.set_entry_point("classify_intent")
    g.add_edge("classify_intent", "expand_query")

    # route news vs general
    def _route(state: NewsGenieState) -> Literal["news", "general"]:
        return "news" if state.intent == "news" else "general"

    g.add_conditional_edges("expand_query", _route, {
        "news": "do_fetch_news",
        "general": "general_qa",
    })

    # news branch
    g.add_edge("do_fetch_news", "do_search")            # optional: complementary search
    g.add_edge("do_search", "summarize_and_cite")
    g.add_edge("summarize_and_cite", "finalize")

    # general branch
    g.add_edge("general_qa", "finalize")

    # db_path = os.path.join(os.path.dirname(__file__), "newsgenie_ckpt.db")
    # checkpointer = SqliteSaver.from_conn_string(f"sqlite:///{db_path}").__enter__()
    
    # graph = g.compile(checkpointer=checkpointer)
    graph = g.compile()
    return graph

# Optional CLI entry
if __name__ == "__main__":
    app = build_graph()
    res = app.invoke(NewsGenieState(user_query="tech news about NVIDIA AI"))
    print(res.final_answer)
