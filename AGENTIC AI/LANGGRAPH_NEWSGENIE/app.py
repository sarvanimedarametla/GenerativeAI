import os
import streamlit as st
from graph import build_graph
from state import NewsGenieState
import settings
import settings as runtime_settings

st.set_page_config(page_title="NewsGenie", layout="wide")
st.title("🧠 NewsGenie")

with st.sidebar:
    st.subheader("Settings")
    # show loaded env status (not values)
    st.caption(f"NEWS_API_KEY set: {'✅' if bool(settings.NEWS_API_KEY) else '❌'}")
    st.caption(f"OPENAI_API_KEY set: {'✅' if bool(settings.OPENAI_API_KEY) else '❌'}")
    strict = st.toggle("Strict sources only", value=settings.STRICT_SOURCES, help="Filter to trusted outlets.")
    category = st.selectbox("Default category (optional)", ["", "technology", "finance", "sports", "world", "local"])

st.divider()

# conversation memory
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# replay history
for role, content in st.session_state["messages"]:
    with st.chat_message(role):
        st.markdown(content)

query = st.chat_input("Ask for news or anything else…")

if query:
    st.session_state["messages"].append(("user", query))
    with st.chat_message("user"):
        st.markdown(query)

    # ensure runtime flags match sidebar
    runtime_settings.STRICT_SOURCES = strict  # update for this session

    app = build_graph()
    init_state = NewsGenieState(
        user_query=query,
        category=category or None,
        messages=[{"role": role, "content": content} for role, content in st.session_state["messages"]]
    )
    
    # Use event_loop to run the async graph
    result = app.invoke(
        init_state,
        config={
            "configurable": {
                "thread_id": "default",
                "checkpoint_id": "default",
                "checkpoint_ns": "newsgenie"
            }
        }
    )
    with st.chat_message("assistant"):
        st.markdown(result.get('final_answer') or "_No answer._")
        source = result.get('response_source', None)
        if source:
            st.caption(f"Source: {source}")

    st.session_state["messages"].append(("assistant", result.get('final_answer') or "_No answer._"))
