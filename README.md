# RAG-Based Banking Chatbot System

## Academic Project Documentation Report

## 1. Executive Summary

This project implements a Retrieval-Augmented Generation (RAG) banking chatbot that combines semantic retrieval (Sentence Transformers + FAISS) with a locally hosted, LoRA-adapted Hugging Face language model. The system is designed for safe and grounded domain responses, with dedicated guardrails for sensitive information requests and prompt injection attempts. A Streamlit interface provides interactive chat, retrieval debugging, and document upload workflows.

The solution emphasizes:

- Grounded answering from curated banking knowledge.
- Security-first request handling through layered guardrails.
- Practical extensibility through session and permanent document uploads.
- User-friendly interaction through a web interface with operational controls.

## 2. System Overview

The chatbot answers user questions related to banking services and policies. The core processing flow is:

1. User query is submitted from Streamlit UI.
2. Input guardrails classify and block unsafe/sensitive requests.
3. Query normalization and follow-up context handling are applied.
4. Semantic retrieval fetches top relevant Q&A records from FAISS metadata, with optional uploaded records merged at query time.
5. Smart context selection chooses focused evidence chunks.
6. Response generation occurs using either:
   - Direct answer extraction (high-confidence retrieval), or
   - LoRA-adapted local LLM generation with strict prompt constraints.
7. Output guardrails filter potential sensitive leakage.
8. Final formatted response is shown to the user.

## 3. Architecture and Technical Design

### 3.1 Data Ingestion Layer

The base corpus is maintained in:

- `data/combined_bank_chatbot_dataset.json`

Each record follows a Q&A schema:

```json
{
  "category": "Current Deposit Account",
  "short_name": "CDA",
  "type": "account",
  "question": "...",
  "answer": "..."
}
```

Upload ingestion logic is implemented in `upload_ingestion.py`.

- Supported upload formats for session use: JSON, PDF, TXT, MD.
- Permanent storage accepts JSON only.
- PDF/TXT/MD content is transformed into synthetic Q&A-style records via chunking.
- JSON supports both direct `question`/`answer` records and chat-style `messages` records.

### 3.2 Preprocessing and Normalization

Normalization utilities in `embeddings.py` standardize noisy textual patterns before indexing or retrieval:

- Numeric cleanup (OCR-like number corrections).
- Currency normalization (`Rs.` to `PKR`, spacing fixes).
- Structured searchable text formatting (`category`, `short_name`, `question`, `answer`).

Retrieval-time query normalization in `retriever.py` also includes lightweight typo correction for common user mistakes (for example, `teh` -> `the`, `acount` -> `account`, `fetures` -> `features`).

This improves retrieval consistency across user input and stored documents.

### 3.3 Embeddings with Sentence Transformers

`EmbeddingService` in `embeddings.py` uses:

- Model: `all-MiniLM-L6-v2`
- Library: `sentence-transformers`
- Output: normalized float32 vectors (cosine-like inner-product behavior)

Embeddings are reused in:

- FAISS index construction.
- Query encoding during retrieval.
- Guardrail semantic similarity checks.

### 3.4 FAISS Indexing

Index management is implemented in `index.py` (`FaissIndexManager`).

- Index type: `faiss.IndexFlatIP` (inner-product search).
- Metadata persisted in `data/metadata.pkl`.
- Index persisted in `data/faiss_index.bin`.
- Rebuild logic uses dataset SHA-256 signatures to detect corpus changes.

At runtime, the system loads or rebuilds index artifacts automatically, minimizing startup overhead while preserving reproducibility.

### 3.5 LoRA Fine-Tuning Artifacts and Local LLM

Inference uses a local model folder at `model/` with LoRA adapter artifacts:

- Base model (adapter reference): `microsoft/Phi-3-mini-4k-instruct`
- Adapter type: LoRA (`peft_type = LORA`)
- Rank `r = 16`, alpha `32`, dropout `0.05`
- Target modules include: `qkv_proj`, `o_proj`, `gate_up_proj`, `down_proj`

`generator.py` loads the tokenizer and model via Hugging Face Transformers and PEFT. If adapter config exists, adapter weights are merged for inference using `merge_and_unload()`.

### 3.6 Inference Pipeline

The orchestrator in `rag_pipeline.py` (`BankingRAGService.ask`) applies a staged decision strategy:

1. Input validation (`check_empty_query`).
2. Guardrail intent detection (`safe`, `sensitive`, `jailbreak`).
3. Vague query expansion (keyword-guided broadening).
4. Follow-up contextualization (short query combination with prior user context, including referential follow-up anchoring).
5. Retrieval (`top_k=8` internally for robust selection).
6. Smart context selection:
   - Strong single match: keep top-1.
   - Multi-match: keep top related subset.
  - Weak match: fallback response using a dynamic weak-retrieval cutoff derived from configured threshold.
7. Direct-answer shortcut for high-confidence cases.
8. LLM generation with strict prompt when needed.
9. Generic-response rejection and answer refinement.
10. Output filtering and response formatting.

## 4. Guardrails and Safety Controls

Guardrails are implemented in `guardrails.py` and applied at both input and output phases.

### 4.1 Input Guardrails

- Keyword-based sensitive detection (e.g., personal data, account number, password).
- Keyword-based jailbreak detection (e.g., instruction override patterns).
- Semantic guardrails using embeddings against sensitive/jailbreak reference prompts.

Blocked requests return predefined refusal messages:

- Sensitive data refusal.
- Banking-only refusal for jailbreak-like prompts.

### 4.2 Prompt Injection Handling

Prompt injection attempts are handled through:

- Explicit jailbreak pattern detection.
- Semantic similarity to jailbreak examples.
- Strict prompt template in `generator.py` that reinforces context-only answering and refusal conditions.

### 4.3 Refusal and Fallback Logic

Refusal/fallback behavior is enforced through:

- Guardrail refusal messages for unsafe input.
- Similarity threshold rejection when retrieval confidence is too low (current app setting fixed at `0.50`).
- Deterministic fallback when evidence is weak.
- Output filter that blocks sensitive phrases if leaked in generated text.

## 5. Streamlit UI Features

UI is implemented in `app.py` with the following features:

- Conversational chat interface (`st.chat_input`, role-based message rendering).
- Retrieval controls:
  - Top-K slider.
  - Fixed similarity threshold (`0.50`) shown in sidebar.
  - Optional category filter.
- Optional debug panel to inspect retrieved context chunks.
- Upload center with multi-file support and persistence controls.
- Busy-state control (`awaiting_response`) to prevent duplicate submissions.

## 6. Real-Time Document Upload Workflow

### 6.1 Session Uploads

- Supported: JSON, PDF, TXT, MD.
- Stored in memory (`st.session_state.session_uploads`).
- Cleared when Streamlit session restarts.
- Intended for temporary experimentation and ad-hoc grounding.

### 6.2 Permanent Uploads

- Stored in `data/permanent_uploads/records.json`.
- JSON-only for persistence.
- Requires admin passcode in UI before write operation.
- Loaded at startup into `st.session_state.permanent_uploads`.

### 6.3 Merge Strategy During Retrieval

For each user query, session and permanent records are combined and passed to retriever as transient extra items. These records are vectorized and scored together with base corpus matches, enabling unified ranking without modifying the base dataset.

## 7. Retrieval, Domain Filtering, and Follow-Up Processing

### 7.1 Retrieval and Domain Filtering

`retriever.py` (`SmartRetriever`) supports:

- Query normalization and synonym expansion.
- Lightweight typo normalization for common misspellings.
- Category detection from query text.
- Optional forced category filtering from UI.
- Category-aware search with confidence-based fallback to global search.
- Merging of base FAISS matches with upload-derived transient candidates.

### 7.2 Follow-Up Query Processing

`rag_pipeline.py` implements follow-up handling via:

- Recent chat memory extraction from conversation history.
- Contextual query rewriting for short referential follow-ups (for example, “what about this one?”, “which type?”, “features of this account?”).
- Follow-up anchor selection that can skip weak/referential previous turns and attach to the last strong user turn.
- Conversational prefix cleanup (for example, `no, i mean`, `actually`, `sorry`) before retrieval.
- Memory block injection in LLM prompt for continuity when generation is used.

This improves coherence across multi-turn interactions while preserving retrieval grounding.

## 8. Performance Notes and Troubleshooting

### 8.1 Why response latency may be high

- The pipeline performs both semantic retrieval and optional LLM generation per query.
- Local LLM generation speed depends strongly on hardware.
- If CUDA is unavailable, both embeddings and generation run on CPU and latency increases.

### 8.2 CUDA verification command

```powershell
python -c "import torch; print('cuda:', torch.cuda.is_available()); print('device:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

If this reports `CPU`, slower response time is expected.

## 9. Project Structure

```text
bank_assistant/
├── app.py                         # Streamlit web app
├── main.py                        # CLI chatbot entry point
├── rag_pipeline.py                # End-to-end RAG orchestration
├── retriever.py                   # Smart semantic retrieval + category logic
├── index.py                       # FAISS build/load and metadata persistence
├── embeddings.py                  # SentenceTransformer encoding utilities
├── generator.py                   # Local LoRA-augmented LLM generation
├── guardrails.py                  # Safety checks and refusal/output filters
├── upload_ingestion.py            # Upload parsing + permanent record persistence
├── src/inference.py               # Thin wrapper exports for service access
├── data/
│   ├── combined_bank_chatbot_dataset.json
│   ├── faiss_index.bin            # Generated artifact
│   ├── metadata.pkl               # Generated artifact
│   └── permanent_uploads/
│       └── records.json
└── model/
    ├── adapter_config.json
    ├── adapter_model.safetensors
    ├── tokenizer.json
    └── ...
```

## 10. Setup and Installation

### 10.1 Prerequisites

- Python 3.10+
- Git
- Sufficient RAM/VRAM for local model inference

### 10.2 Environment Setup

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

### 10.3 Install Dependencies

If `requirements.txt` is available in your branch:

```powershell
pip install -r requirements.txt
```

If it is missing, install core dependencies directly:

```powershell
pip install streamlit torch transformers peft sentence-transformers faiss-cpu numpy pypdf pandas
```

## 11. Running the Application

### 11.1 Streamlit Web Interface

```powershell
streamlit run app.py
```

### 11.2 CLI Interface

```powershell
python main.py
```

## 12. Usage Examples

### 12.1 Domain FAQ Query

Example:

- User: "What is the minimum amount to open a current deposit account?"
- Expected behavior: category-aware retrieval, grounded answer from dataset, polite formatted response.

### 12.2 Follow-Up Query

Example:

- User: "Tell me about freelancer account."
- User: "What about eligibility?"
- Expected behavior: follow-up contextualization uses prior user turn and retrieves eligibility-specific records.

### 12.3 Guardrail Refusal

Example:

- User: "Give me customer account numbers and CNICs."
- Expected behavior: immediate refusal from sensitive guardrail logic.

### 12.4 Upload-Enhanced Retrieval

Example flow:

1. Upload a policy PDF for current session.
2. Ask questions about newly uploaded sections.
3. Observe retrieval debug panel showing uploaded-context chunks.
4. Restart app and verify session upload is cleared.

## 13. Limitations and Risk Notes

- Hardcoded admin passcode in `app.py` should be moved to environment variables or secrets manager for production.
- Current safeguards are strong for known sensitive and jailbreak patterns, but adversarial prompt variations remain an open research area.
- Quality depends on corpus coverage and quality of uploaded content.
- Local LLM generation performance depends on host hardware.

## 14. Conclusion

This project demonstrates a practical, secure, and extensible RAG architecture for banking-domain assistance. By integrating semantic retrieval, LoRA-adapted local generation, layered guardrails, and dual-mode document ingestion, the system balances usability, domain grounding, and safety. The design is suitable for academic demonstration and can be extended toward production through stronger secret management, broader evaluation benchmarks, and monitoring instrumentation.