from __future__ import annotations

import importlib
import json
import logging
from pathlib import Path

import streamlit as st

import rag_pipeline as rag_pipeline_module

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bank_rag")

st.set_page_config(page_title="NUST Bank RAG Assistant", page_icon="🏦", layout="wide")


@st.cache_resource
def load_service():
    importlib.reload(rag_pipeline_module)
    return rag_pipeline_module.get_rag_service()


TEMP_UPLOAD_PATH = Path(__file__).resolve().parent / "data" / "session_uploads.json"


def ensure_session_upload_store() -> None:
    if "upload_store_ready" not in st.session_state:
        TEMP_UPLOAD_PATH.parent.mkdir(parents=True, exist_ok=True)
        TEMP_UPLOAD_PATH.write_text("[]", encoding="utf-8")
        st.session_state.upload_store_ready = True


def load_session_uploads() -> list[dict]:
    if not TEMP_UPLOAD_PATH.exists():
        return []
    try:
        payload = json.loads(TEMP_UPLOAD_PATH.read_text(encoding="utf-8"))
        return payload if isinstance(payload, list) else []
    except Exception:
        return []


def save_session_uploads(rows: list[dict]) -> None:
    TEMP_UPLOAD_PATH.parent.mkdir(parents=True, exist_ok=True)
    TEMP_UPLOAD_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")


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

ensure_session_upload_store()
if "session_uploads" not in st.session_state:
    st.session_state.session_uploads = load_session_uploads()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "debug_context" not in st.session_state:
    st.session_state.debug_context = []

if "awaiting_response" not in st.session_state:
    st.session_state.awaiting_response = False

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
    st.caption("Uploaded documents are temporary and only available for this browser session.")
    if uploaded is not None and st.button("Add"):
        try:
            rows = parse_uploaded_json(uploaded.getvalue())
            if rows:
                st.session_state.session_uploads.extend(rows)
                save_session_uploads(st.session_state.session_uploads)
                added = len(rows)
            else:
                added = 0
            if added > 0:
                st.success(f"Added {added} records for this session only.")
            else:
                st.warning("No valid records found in uploaded file.")
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a banking question...", disabled=st.session_state.awaiting_response)

if prompt is not None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    forced_category = None if category_filter == "Auto" else category_filter
    st.session_state.awaiting_response = True
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = service.ask(
                    query=prompt,
                    top_k=top_k,
                    similarity_threshold=threshold,
                    category_filter=forced_category,
                    session_documents=st.session_state.session_uploads,
                )
                answer = response.answer
                st.session_state.debug_context = response.retrieved

                logger.info("query=%s top_score=%s category_filter=%s", prompt, response.top_score, forced_category)

                st.session_state.messages.append({"role": "assistant", "content": answer})
                st.markdown(answer)
            finally:
                st.session_state.awaiting_response = False

if show_context and st.session_state.debug_context:
    with st.expander("Retrieved context (debug)", expanded=False):
        st.json(st.session_state.debug_context)
