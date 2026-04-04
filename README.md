# Banking Domain QA

## Course Documentation

For the complete CS416 project report (introduction, architecture, SD techniques, branch audit, requirement mapping, and rubric-oriented analysis), see:

- [PROJECT_DOCUMENTATION_CS416.md](PROJECT_DOCUMENTATION_CS416.md)

This repository contains a banking Q&A assistant built with:

- A local fine-tuned Hugging Face model with LoRA weights
- Sentence-Transformers embeddings (`all-MiniLM-L6-v2`)
- FAISS for retrieval
- Streamlit for the chat UI
- Intent-based guardrails for security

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

Uploaded JSON files are temporary and only available for the current browser session. They are not written back into the main dataset.

## Key Files

- [app.py](app.py)
  - Streamlit UI
  - Session-only uploads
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
  - Session-document retrieval support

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
- `data/session_uploads.json`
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

## Notes

- The application prefers grounded answers from the dataset over free-form generation.
- Uploaded Q&A files are session-scoped and disappear when the browser session ends.