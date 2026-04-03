from __future__ import annotations

import json
import logging

import streamlit as st

from rag_pipeline import get_rag_service

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bank_rag")

st.set_page_config(page_title="NUST Bank RAG Assistant", page_icon="🏦", layout="wide")


@st.cache_resource
def load_service():
    return get_rag_service()


def parse_uploaded_json(raw_bytes: bytes) -> list[dict]:
    payload = json.loads(raw_bytes.decode("utf-8"))
    if not isinstance(payload, list):
        raise ValueError("Uploaded file must contain a JSON array.")
    records: list[dict] = []
    for item in payload:
        if not isinstance(item, dict):
            continue
        if "messages" in item and isinstance(item["messages"], list):
            user_text = None
            assistant_text = None
            for msg in item["messages"]:
                if not isinstance(msg, dict):
                    continue
                role = str(msg.get("role", "")).lower()
                content = str(msg.get("content", "")).strip()
                if not content:
                    continue
                if role == "user" and user_text is None:
                    user_text = content
                elif role == "assistant" and assistant_text is None:
                    assistant_text = content
            if user_text and assistant_text:
                records.append(
                    {
                        "category": item.get("category", "Uploaded"),
                        "short_name": item.get("short_name", "UPL"),
                        "type": item.get("type", "account"),
                        "question": user_text,
                        "answer": assistant_text,
                    }
                )
            continue

        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        if question and answer:
            records.append(
                {
                    "category": item.get("category", "Uploaded"),
                    "short_name": item.get("short_name", "UPL"),
                    "type": item.get("type", "account"),
                    "question": question,
                    "answer": answer,
                }
            )
    return records


st.title("NUST Bank Customer Support Assistant")
st.caption("Fine-tuned LLM + RAG (SentenceTransformers + FAISS)")

with st.spinner("Loading retriever and model..."):
    service = load_service()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "debug_context" not in st.session_state:
    st.session_state.debug_context = []

all_categories = sorted({x.get("category", "Unknown") for x in service.retriever.index_manager.metadata})

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-K", min_value=3, max_value=8, value=5, step=1)
    threshold = st.slider("Similarity threshold", min_value=0.10, max_value=0.95, value=0.35, step=0.05)
    category_filter = st.selectbox("Category filter (optional)", ["Auto"] + all_categories)
    show_context = st.checkbox("Show retrieved context", value=True)

    st.divider()
    st.subheader("Upload JSON")
    uploaded = st.file_uploader("Add new Q&A JSON", type=["json"])
    if uploaded is not None and st.button("Add to index"):
        try:
            rows = parse_uploaded_json(uploaded.getvalue())
            added = service.retriever.index_manager.add_documents(rows)
            if added > 0:
                st.success(f"Added {added} records.")
                load_service.clear()
            else:
                st.warning("No valid records found in uploaded file.")
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a banking question...")

if prompt is not None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    forced_category = None if category_filter == "Auto" else category_filter
    response = service.ask(
        query=prompt,
        top_k=top_k,
        similarity_threshold=threshold,
        category_filter=forced_category,
    )
    answer = response.answer
    st.session_state.debug_context = response.retrieved

    logger.info("query=%s top_score=%s category_filter=%s", prompt, response.top_score, forced_category)

    st.session_state.messages.append({"role": "assistant", "content": answer})
    with st.chat_message("assistant"):
        st.markdown(answer)

if show_context and st.session_state.debug_context:
    with st.expander("Retrieved context (debug)", expanded=False):
        st.json(st.session_state.debug_context)
