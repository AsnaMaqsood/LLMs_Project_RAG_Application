from __future__ import annotations

import importlib
import logging
from pathlib import Path

import streamlit as st

import rag_pipeline as rag_pipeline_module
from upload_ingestion import (
    PERMANENT_UPLOAD_FILE,
    UploadedFileSummary,
    append_records,
    ensure_upload_directories,
    load_records,
    parse_uploaded_file,
)

ADMIN_PASSCODE = "secure123"

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("bank_rag")

st.set_page_config(page_title="NUST Bank RAG Assistant", page_icon="🏦", layout="wide")


@st.cache_resource
def load_service():
    importlib.reload(rag_pipeline_module)
    return rag_pipeline_module.get_rag_service()


def initialize_upload_state() -> None:
    ensure_upload_directories()
    if "upload_store_ready" not in st.session_state:
        st.session_state.upload_store_ready = True
        st.session_state.uploaded_file_summaries = []

    if "session_uploads" not in st.session_state:
        st.session_state.session_uploads = []

    if "permanent_uploads" not in st.session_state:
        st.session_state.permanent_uploads = load_records(PERMANENT_UPLOAD_FILE)

    if "uploaded_file_summaries" not in st.session_state:
        st.session_state.uploaded_file_summaries = []


def build_uploaded_file_summary(file_name: str, record_count: int, saved_permanently: bool) -> UploadedFileSummary:
    suffix = Path(file_name).suffix.lower().lstrip(".") or "unknown"
    return UploadedFileSummary(
        name=file_name,
        kind=suffix,
        record_count=record_count,
        saved_permanently=saved_permanently,
    )


st.title("NUST Bank Customer Support Assistant")
st.caption("Fine-tuned LLM + RAG (SentenceTransformers + FAISS)")

initialize_upload_state()

with st.spinner("Loading retriever and model..."):
    service = load_service()

if "messages" not in st.session_state:
    st.session_state.messages = []

if "debug_context" not in st.session_state:
    st.session_state.debug_context = []

if "awaiting_response" not in st.session_state:
    st.session_state.awaiting_response = False

base_categories = {x.get("category", "Unknown") for x in service.retriever.index_manager.metadata}
upload_categories = {x.get("category", "Unknown") for x in st.session_state.permanent_uploads}
upload_categories.update(x.get("category", "Unknown") for x in st.session_state.session_uploads)
all_categories = sorted(base_categories | upload_categories)

with st.sidebar:
    st.header("Settings")
    top_k = st.slider("Top-K", min_value=3, max_value=8, value=5, step=1)
    threshold = st.slider("Similarity threshold", min_value=0.10, max_value=0.95, value=0.35, step=0.05)
    category_filter = st.selectbox("Category filter (optional)", ["Auto"] + all_categories)
    show_context = st.checkbox("Show retrieved context", value=True)

    st.divider()
    st.subheader("Upload documents")
    uploaded_files = st.file_uploader(
        "Upload documents",
        type=["json", "pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    persist_option = st.toggle("Save permanently (Admin only)")
    passcode = st.text_input("Enter admin passcode", type="password") if persist_option else ""

    allow_permanent_storage = persist_option and passcode == ADMIN_PASSCODE
    if persist_option and passcode and passcode != ADMIN_PASSCODE:
        st.error("Invalid passcode. Cannot save permanently.")

    if uploaded_files:
        uploaded_names = [file.name for file in uploaded_files]
        st.caption("Uploaded files: " + ", ".join(uploaded_names))

    if uploaded_files and st.button("Add files"):
        session_added = 0
        permanent_added = 0
        upload_summaries: list[UploadedFileSummary] = []
        try:
            for uploaded_file in uploaded_files:
                records = parse_uploaded_file(uploaded_file.getvalue(), uploaded_file.name)
                if not records:
                    continue

                session_added += len(records)
                st.session_state.session_uploads.extend(records)
                upload_summaries.append(build_uploaded_file_summary(uploaded_file.name, len(records), False))

                if allow_permanent_storage and uploaded_file.name.lower().endswith(".json"):
                    permanent_added += append_records(PERMANENT_UPLOAD_FILE, records)
                    st.session_state.permanent_uploads = load_records(PERMANENT_UPLOAD_FILE)
                    upload_summaries[-1] = build_uploaded_file_summary(uploaded_file.name, len(records), True)
                elif persist_option and not uploaded_file.name.lower().endswith(".json"):
                    st.warning(f"{uploaded_file.name}: permanent storage accepts JSON only. Saved for this session only.")

            st.session_state.uploaded_file_summaries.extend(upload_summaries)

            if session_added > 0:
                if allow_permanent_storage and permanent_added > 0:
                    st.success(f"Added {session_added} records this session and {permanent_added} records permanently.")
                else:
                    st.success(f"Added {session_added} records for this session only.")
            else:
                st.warning("No valid records found in uploaded files.")
        except Exception as exc:
            st.error(f"Upload failed: {exc}")

    if st.session_state.uploaded_file_summaries:
        st.divider()
        st.subheader("Uploaded files")
        for item in st.session_state.uploaded_file_summaries:
            badge = "permanent" if item.saved_permanently else "session"
            st.write(f"- {item.name} ({item.kind}, {item.record_count} records, {badge})")

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

prompt = st.chat_input("Ask a banking question...", disabled=st.session_state.awaiting_response)

if prompt is not None:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    forced_category = None if category_filter == "Auto" else category_filter
    combined_uploads = st.session_state.permanent_uploads + st.session_state.session_uploads
    st.session_state.awaiting_response = True
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = service.ask(
                    query=prompt,
                    top_k=top_k,
                    similarity_threshold=threshold,
                    category_filter=forced_category,
                    session_documents=combined_uploads,
                    chat_history=st.session_state.messages[:-1],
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
