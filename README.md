# Banking Domain QA

This repository contains a banking Q&A assistant built with:

- A local fine-tuned Hugging Face model with LoRA weights
- Sentence-Transformers embeddings (`all-MiniLM-L6-v2`)
- FAISS for retrieval
- Streamlit for the chat UI
- Intent-based guardrails for security
- Session-based and permanent document ingestion

## How It Works

User Query -> Guardrail Check -> Retrieval -> Category Filtering -> Answer Extraction / Generation -> Output Filter -> Final Answer

The guardrail layer runs before retrieval. It blocks sensitive requests and jailbreak attempts even if matching data exists in the corpus. A second output filter protects against leakage in the final response.

## Data

The active dataset for this workspace is:

- [data/combined_bank_chatbot_dataset.json](data/combined_bank_chatbot_dataset.json)

Expected row format:

```json
{
  "category": "Current Deposit Account",
  "short_name": "CDA",
  "type": "account",
  "question": "...",
  "answer": "..."
}
```

Uploaded documents now support two paths:

- Session uploads: `.pdf`, `.txt`, `.md`, and `.json` files can be used during the active session only; they are stored in memory and cleared when the app restarts
- Permanent storage: JSON only, passcode-protected, stored in `data/permanent_uploads/`, and available in future queries

## Key Files

- [app.py](app.py)
  - Streamlit UI
  - Multi-format uploads
  - Session/permanent storage controls
  - Loading indicator and disabled chat input while waiting for a reply

- [rag_pipeline.py](rag_pipeline.py)
  - Service orchestration
  - Guardrails before retrieval
  - Output filtering after generation

- [guardrails.py](guardrails.py)
  - Sensitive intent detection
  - Jailbreak detection
  - Semantic guardrail matching
  - Final response leakage filter

- [retriever.py](retriever.py)
  - Semantic search and category filtering
  - Session/permanent document retrieval support

- [index.py](index.py)
  - FAISS index creation and loading
  - Dataset metadata management

- [generator.py](generator.py)
  - Local LLM fallback
  - Strict prompt template to reduce leakage

- [embeddings.py](embeddings.py)
  - Embedding service and text normalization helpers

## Generated Files

These files are runtime artifacts and are intentionally ignored by git:

- `data/faiss_index.bin`
- `data/metadata.pkl`
- `data/permanent_uploads/`
- `__pycache__/`
- `.streamlit/`

## Installation

```bash
pip install -r requirements.txt
```

## Run

### Streamlit

```bash
streamlit run app.py
```

### CLI

```bash
python main.py
```

## Security Behavior

- Sensitive request: blocked with a polite refusal
- Jailbreak attempt: blocked with a banking-only refusal
- Normal FAQ: answered through the standard RAG pipeline
- Fallback answer: used only when the dataset does not contain a safe match

## Upload Rules

- Session uploads are kept only in memory for the current Streamlit session.
- Permanent uploads require the admin passcode and accept JSON only.
- Session and permanent uploaded records are merged with the base corpus at query time, so answers can use all data available in that session.

## Notes

- The application prefers grounded answers from the dataset over free-form generation.
- Uploaded Q&A files are session-scoped and disappear when the browser session ends.