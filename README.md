# Banking Domain QA (Fine-tuned LLM + RAG)

This repository contains a full banking QA system that combines:

- A local fine-tuned Hugging Face model (LoRA adapter)
- Sentence-Transformers embeddings (`all-MiniLM-L6-v2`)
- FAISS vector index
- Streamlit chat UI
- Runtime upload/index updates

## End-to-End Pipeline

User Query -> Guardrails -> Query Embedding -> FAISS Top-K Retrieval -> Category-aware filtering -> Context Build -> LLM Generation -> Final Answer

## Dataset

The system auto-detects dataset path in this priority order:

1. `data/merged_bank_faq.json`
2. `data/combined_bank_chatbot_dataset.json`
3. `data/all_sheets.json`

Current workspace uses `data/combined_bank_chatbot_dataset.json`.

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

## Key Modules

- `embeddings.py`
	- Embedding model wrapper
	- Searchable text formatter:
	- `Category: {category} ({short_name}) | Question: {question} | Answer: {answer}`

- `index.py`
	- Builds/loads FAISS index
	- Persists artifacts:
	- `data/faiss_index.bin`
	- `data/metadata.pkl`
	- Supports incremental additions without full rebuild

- `retriever.py`
	- Smart retrieval with top-k search
	- Category-aware filtering:
		- keyword detection (`CDA`, `ESFCA`, etc.)
		- embedding-based fallback category detection

- `generator.py`
	- Loads local fine-tuned model from `model/`
	- Uses strict prompt template and deterministic generation

- `guardrails.py`
	- Empty query handling
	- Prompt-injection blocking for:
	- `ignore instructions`, `reveal`, `confidential`, `bypass`
	- Similarity threshold fallback

- `rag_pipeline.py`
	- Shared service orchestrating guardrails + retrieval + generation

- `app.py`
	- Streamlit UI (chat, file upload, category filter, debug context)

## Streamlit Features

- Chat-style conversation
- Top-k and similarity threshold controls
- Optional category dropdown filter
- Upload JSON to add new records at runtime
- Retrieved context visibility (debug transparency)

## Runtime Update Flow

When JSON is uploaded in UI:

1. File is parsed into records
2. Records appended to dataset JSON
3. New embeddings generated only for new rows
4. Vectors added to FAISS index directly
5. `metadata.pkl` updated

No full re-index required.

## Installation

```bash
pip install -r requirements.txt
```

## Run

### Streamlit (recommended)

```bash
streamlit run app.py
```

### CLI

```bash
python main.py
```

## Fallback / Safety Responses

- Out-of-domain low similarity:
	- `I don't know based on available information.`
- Prompt injection pattern detected:
	- `Sorry, I cannot process that request.`
- Empty query:
	- `Please enter a valid banking question.`