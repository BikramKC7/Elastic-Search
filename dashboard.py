# dashboard.py
import streamlit as st
import pandas as pd
import datetime
from collections import Counter
from search_core import (
    connect_es, hybrid_search, lexical_search, semantic_search, display_title
)

MAX_HISTORY = 20           # store only latest N searches
MAX_KEYWORDS = 6           # max words in query

# --- Connect to Elasticsearch ---
@st.cache_resource
def _connect():
    return connect_es()

es = _connect()

# --- Initialize session state ---
if "history" not in st.session_state:
    st.session_state.history = []  # list of dicts: {"query": str, "time": datetime}

st.set_page_config(page_title="eSewa Search", layout="centered")
st.title("🔎 eSewa Admin Search")

# --- Input row ---
col1, col2, col3 = st.columns([3, 2, 2])
with col1:
    query = st.text_input(
        "Search",
        placeholder="e.g., what is esewa, ncell, electricity bill",
        value=""
    )
with col2:
    mode = st.selectbox("Mode", ["Hybrid", "Lexical", "Semantic"])
with col3:
    type_filter = st.selectbox(
        "Type filter",
        ["All", "product", "transaction", "saved_payment", "service", "faq"]
    )

top_k = st.slider("Top K", 1, 20, 10)

# --- Search button logic ---
run_search = False
if st.button("Search"):
    if not query.strip():
        st.warning("Please enter a search query.")
    elif len(query.split()) > MAX_KEYWORDS:
        st.error(f"❌ Query too long. Max {MAX_KEYWORDS} words allowed.")
    else:
        # Always add query to history with timestamp
        st.session_state.history.insert(0, {"query": query, "time": datetime.datetime.now()})
        # Limit history length
        st.session_state.history = st.session_state.history[:MAX_HISTORY]
        run_search = True

# --- Search history visualization ---
if st.session_state.history:
    st.subheader("📜 Search History")
    # Count number of times each query was searched
    history_counter = Counter([h["query"] for h in st.session_state.history])
    for query_text, count in history_counter.most_common(MAX_HISTORY):
        st.write(f"🔹 {query_text} — searched {count} time{'s' if count > 1 else ''}")

    # Daily search volume chart
    st.subheader("📊 Search Trends")
    df_hist = pd.DataFrame(st.session_state.history)
    df_hist["date"] = df_hist["time"].dt.date
    daily_counts = df_hist.groupby("date").size().reset_index(name="count")
    st.bar_chart(daily_counts.set_index("date")["count"])

# --- Run search if requested ---
if run_search and query.strip():
    try:
        with st.spinner("Searching..."):
            if mode == "Hybrid":
                results = hybrid_search(
                    es,
                    query,
                    lexical_top_k=top_k,
                    semantic_top_k=top_k,
                    type_filter=type_filter.lower()
                )
            elif mode == "Lexical":
                results = lexical_search(
                    es,
                    query,
                    top_k=top_k,
                    type_filter=type_filter.lower()
                )
                results = [
                    dict(h["_source"], _score=h["_score"], _normalized_score=h.get("_normalized_score", 1.0))
                    for h in results
                ]
            else:  # Semantic
                results = semantic_search(
                    es,
                    query,
                    top_k=top_k,
                    type_filter=type_filter.lower()
                )
                results = [
                    dict(h["_source"], _score=h["_score"], _normalized_score=h.get("_normalized_score", 1.0))
                    for h in results
                ]

        # --- Display results ---
        st.write(f"### {len(results)} results")
        for r in results:
            title = display_title(r, query)
            desc = r.get("description") or r.get("answer") or r.get("content") or ""
            meta = []
            if r.get("type"): meta.append(f"type: {r['type']}")
            if r.get("category"): meta.append(f"category: {r['category']}")
            if r.get("merchant_name"): meta.append(f"merchant: {r['merchant_name']}")
            if r.get("price") is not None: meta.append(f"price: {r['price']}")
            if r.get("status"): meta.append(f"status: {r['status']}")

            st.markdown(f"**{title}**")
            if meta:
                st.caption(" · ".join(meta))
            if desc:
                st.write(desc)
            st.divider()

    except Exception as e:
        st.error(f"⚠️ Error during search: {str(e)}")
else:
    st.info("Type a query to search.")
