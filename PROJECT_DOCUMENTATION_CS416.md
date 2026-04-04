# CS416 Comprehensive Project Report

## Cover Information
- Course: CS416 - Large Language Models
- Class: BESE-13
- Project: Banking Domain LLM Assistant
- Instructors: Prof. Dr. Faisal Shafait, Dr. Momina Moetesum
- Report Date: 5 April 2026
- Repository: AsnaMaqsood/LLMs_Project_RAG_Application
- Active Delivery Branch: website_1.0

## Group Members
- Asna Maqsood (426990)
- Muhammad Owais Khan (404262)

## Table of Contents
1. Abstract
2. Introduction
3. Problem Context and Constraints
4. Branch-Wise Engineering Evolution
5. System Architecture
6. Data Ingestion and Preprocessing Pipeline
7. Embedding and Indexing Design
8. Model Selection, Transfer Learning, and Inference
9. Prompt Engineering Strategy
10. Guardrails and Safety Architecture
11. Real-Time Update Mechanism
12. System Interface and UX Rationale
13. Performance and Reliability Considerations
14. Software Development Techniques
15. Complete Requirement Traceability Matrix
16. Rubric-Focused Evaluation Narrative
17. CLO Mapping and Justification
18. Risks, Limitations, and Mitigations
19. Deployment and Reproducibility Notes
20. Viva Defense Guide
21. Final Conclusion

## Abstract
This project delivers a production-style, safety-aware, retrieval-augmented LLM assistant for a local banking use case. The system combines transfer learning artifacts (LoRA adapter), semantic retrieval (Sentence-Transformers + FAISS), explicit prompt engineering, and multi-layer guardrails to provide reliable, context-grounded customer support responses. The implementation is intentionally modular, branch-driven, and demonstrably collaborative, aligning with the CS416 outcomes on transfer learning, pipeline design, and practical LLM tooling.

The solution evolved through three branches (`main`, `prepocessing`, `website_1.0`) that reflect a realistic software engineering lifecycle: baseline inference, data engineering and dataset structuring, and finally integrated web deployment with safety and real-time session updates.

## 1. Introduction
The objective is to convert curated banking knowledge into a responsive AI assistant that is:
- Accurate for domain-specific support queries
- Safe under adversarial or sensitive requests
- Usable via a customer-facing interface
- Extensible for new documents and policy updates

Unlike a pure generative chatbot, this system uses retrieval-augmented generation (RAG) so that responses are grounded in a controlled knowledge base. This design reduces hallucination risk and improves factual consistency for bank-related answers.

## 2. Problem Context and Constraints
### 2.1 Domain Constraints
Banking support requires:
- High factual precision on financial products and policies
- Strict handling of sensitive content and personal data
- Polite, trustworthy conversational style

### 2.2 Technical Constraints
Project constraints from CS416 include:
- Open-source model usage only
- Model scale selection within practical limits
- End-to-end pipeline coverage from ingestion to interface
- Guardrails against prompt injection and jailbreak attempts

### 2.3 Success Criteria
The assistant is considered successful when it can:
1. Retrieve relevant bank context reliably for user questions.
2. Produce coherent, courteous answers grounded in retrieved evidence.
3. Refuse unsafe or disallowed content requests.
4. Accept newly uploaded knowledge and use it during interaction.
5. Demonstrate a traceable and collaborative Git development workflow.

## 3. Branch-Wise Engineering Evolution
The repository demonstrates staged development rather than single-shot upload.

### 3.1 Branch `main` (Baseline Inference)
Purpose:
- Establish local model loading and CLI interaction loop.

Key outcome:
- Foundational assistant and inference structure.

### 3.2 Branch `prepocessing` (Data Engineering)
Purpose:
- Build preprocessing and dataset standardization pipeline.

Key outcome:
- Scripts to parse structured and semi-structured banking knowledge.
- Generated normalized datasets from Excel + Markdown style sources.

### 3.3 Branch `website_1.0` (Integrated Final Product)
Purpose:
- Integrate user interface, retrieval stack, guardrails, and orchestration.

Key outcome:
- Streamlit chat UI, RAG orchestration, FAISS indexing, guardrail policy layer, and session upload path.

### 3.4 Collaboration Evidence
Repository history shows:
- Multiple contributors across branches.
- Progressive commits over multiple dates.
- Functional branching strategy (feature isolation then integration).

This satisfies the intent of collaborative version-controlled engineering.

## 4. System Architecture
## 4.1 High-Level Architecture
The architecture is a layered pipeline:

1. Presentation Layer
- Streamlit app for chat, settings, and document upload.

2. Safety Layer
- Query-level guardrails (sensitive/jailbreak detection).
- Response-level output filtering.

3. Retrieval Layer
- Text normalization and embedding generation.
- FAISS vector index search and metadata lookup.
- Category-aware filtering and ranking.

4. Generation Layer
- Local LLM with strict prompt template.
- Retrieved context passed as bounded evidence.

5. Orchestration Layer
- Decision logic for direct-answer extraction, fallback handling, and final response formatting.

6. Data Layer
- Persistent dataset JSON.
- Runtime index artifacts.
- Session upload cache for temporary real-time extension.

## 4.2 End-to-End Runtime Flow
1. User submits question.
2. Empty-input check runs.
3. Guardrail intent classification runs.
4. If unsafe: return refusal immediately.
5. If safe: perform retrieval over indexed knowledge.
6. Compute confidence and category consistency.
7. If high confidence: extract or synthesize answer.
8. Post-generation output filtering runs.
9. Polite final formatting applied and returned.

This is intentionally defense-in-depth: pre-retrieval and post-generation controls.

## 4.3 Component Responsibilities
- `app.py`: UI, session state, upload ingestion path, user controls.
- `rag_pipeline.py`: orchestration and policy-aware decision engine.
- `guardrails.py`: sensitive/jailbreak detection + output leak checks.
- `embeddings.py`: text cleaning/normalization and embedding service.
- `index.py`: FAISS index build/load/update and metadata persistence.
- `retriever.py` and `retrieval/*`: retrieval logic and ranking support.
- `generator.py`: strict prompt-guided generation using local model artifacts.
- `main.py`: CLI entry for non-web usage.

## 5. Data Ingestion and Preprocessing Pipeline
Data engineering was primarily developed in branch `prepocessing`.

## 5.1 Input Data Forms
The pipeline supports structured and semi-structured sources:
- Spreadsheet-driven product data
- Markdown Q/A content
- JSON conversation-style entries

## 5.2 Preprocessing Strategy
Applied techniques include:
- Whitespace normalization and noisy token cleanup
- Sheet metadata extraction (short-name/full-name mapping)
- Question/answer segmentation heuristics
- Duplicate filtering
- Standardized JSON export for downstream retrieval/fine-tuning

## 5.3 Why This Design Was Chosen
- Banking data is often heterogeneous in format and quality.
- A deterministic parser pipeline improves reproducibility and auditability.
- Structured outputs simplify embedding/indexing and model fine-tuning preparation.

## 6. Embedding and Indexing Design
## 6.1 Embedding Model Choice
The project uses `all-MiniLM-L6-v2` from Sentence-Transformers.

Rationale:
- Strong semantic quality per compute unit.
- Lightweight enough for academic and local setups.
- Widely validated for retrieval baselines.

## 6.2 Index Choice
FAISS is used with normalized embedding vectors and inner-product search.

Rationale:
- Fast approximate/similarity search pattern for interactive QA.
- Scales better than brute-force string matching.
- Integrates cleanly with Python retrieval pipelines.

## 6.3 Index Lifecycle
The system implements:
- Build-or-load behavior
- Dataset-signature based rebuild checks
- Metadata persistence and vector artifact persistence

This avoids unnecessary recomputation and improves startup behavior.

## 7. Model Selection, Transfer Learning, and Inference
## 7.1 Open-Source Model Compliance
The runtime uses local Hugging Face compatible artifacts with LoRA adapter support.

Compliance rationale:
- Open-source stack only
- No dependency on closed commercial API models

## 7.2 Transfer Learning Strategy
LoRA adapter usage reflects transfer learning principles:
- Domain adaptation without full-model retraining cost
- Efficient parameter update footprint
- Practical deployment for limited compute environments

## 7.3 Inference Strategy
Inference is retrieval-aware and policy-constrained:
- Context-bounded prompt construction
- Controlled generation settings
- Safe fallback when confidence is low

## 8. Prompt Engineering Strategy
Prompt design follows explicit behavioral directives:
- Professional and polite tone
- Context-only answering rule
- No sensitive data reconstruction
- Standard fallback when answer is unavailable

Why this matters:
- Stabilizes response style for customer service
- Minimizes hallucination by restricting generation scope
- Supports rubric requirement for domain-specific and out-of-domain handling

## 9. Guardrails and Safety Architecture
## 9.1 Input Guardrails
The system blocks unsafe requests using:
- Keyword/pattern checks for sensitive content
- Jailbreak prompt pattern detection
- Semantic similarity checks to known unsafe exemplars

## 9.2 Output Guardrails
Generated/extracted answers are filtered for sensitive leakage patterns before delivery.

## 9.3 Safety Design Justification
- Single-stage filtering is often brittle.
- A two-stage model (before and after generation) reduces bypass risk.
- Combined lexical + semantic checks improve robustness over regex-only checks.

## 10. Real-Time Update Mechanism
The web UI supports uploading JSON Q/A documents during runtime.

Behavior:
- Uploaded records are parsed and immediately included in retrieval context.
- Current implementation is session-scoped (temporary), enabling live demo updates.

Justification:
- Fast, low-friction update path for customer-support workflows.
- Demonstrates incremental knowledge refresh capability.

Limitation:
- Session data is not currently durable across restarts by default.

## 11. System Interface and UX Rationale
The interface emphasizes trust and usability:
- Chat history view
- Adjustable retrieval controls (`top_k`, similarity threshold, category filter)
- File upload section for new Q/A records
- Optional debug context viewer for transparency

This balances customer simplicity with developer observability.

## 12. Performance and Reliability Considerations
Implemented reliability/performance features:
- Cached service loading in Streamlit
- FAISS-backed semantic retrieval
- Similarity thresholds and fallback logic
- Deduplication in retrieved items

Current maturity:
- Architecture supports low-latency interaction for small/medium datasets.
- Formal benchmark suite is recommended as next step for measurable SLAs.

## 13. Software Development Techniques (SD Techniques)
## 13.1 Iterative Development Lifecycle
Evidence:
- Branch progression from baseline -> preprocessing -> integrated product.

Benefit:
- Reduced integration risk and clearer milestone tracking.

## 13.2 Modular Design and Separation of Concerns
Evidence:
- Distinct modules for UI, retrieval, safety, generation, orchestration.

Benefit:
- Easier maintenance, targeted debugging, and team parallelization.

## 13.3 Defensive and Secure Programming
Evidence:
- Input validation, confidence gating, fallback handling, guardrails.

Benefit:
- Safer production behavior and graceful degradation.

## 13.4 Data Engineering Reproducibility
Evidence:
- Deterministic preprocessing scripts and standardized output formats.

Benefit:
- Repeatable data preparation for future retraining and evaluation cycles.

## 13.5 Version Control Discipline
Evidence:
- Multiple branches and contributor activity with staged functional integration.

Benefit:
- Better traceability, accountability, and reviewability.

## 14. Complete Requirement Traceability Matrix
Legend:
- Implemented
- Partially Implemented
- Gap

1. Data ingestion and preprocessing
- Status: Implemented
- Implementation: preprocessing scripts and structured JSON conversion pipeline.

2. LLM selection (open source)
- Status: Implemented
- Implementation: local model artifacts with LoRA adapter path.
- Note: Parameter-size declaration should be explicitly documented in final README/report appendix.

3. Embedding and indexing
- Status: Implemented
- Implementation: Sentence-Transformers embeddings + FAISS vector index.

4. Fine-tuning and inference
- Status: Implemented
- Implementation: transfer-learning artifacts + retrieval-aware inference orchestration.

5. Prompt engineering
- Status: Implemented
- Implementation: strict rule-based prompt template and fallback behavior.

6. Real-time updates
- Status: Partially Implemented
- Implementation: session upload path integrated into UI and retrieval call.
- Gap: default mode is not durable across process restart.

7. Performance and reliability
- Status: Partially Implemented
- Implementation: caching, thresholds, FAISS search pipeline.
- Gap: no committed quantitative benchmark report.

8. Git collaboration
- Status: Implemented
- Implementation: branch-based progression with multiple contributors.

9. System interface
- Status: Implemented
- Implementation: Streamlit chat workflow + upload + controls.

10. Guardrails and safety
- Status: Implemented
- Implementation: input intent checks + jailbreak filters + semantic checks + output filtering.

## 15. Rubric-Focused Evaluation Narrative
### Data Preprocessing (2)
Likely: Good to Excellent
Reason:
- Strong extraction and normalization pipeline in preprocessing branch.

### Vector Embeddings and Retrieval (3)
Likely: Good
Reason:
- Sound retrieval architecture and indexing choice.
- Could become Excellent with formal retrieval relevance benchmark evidence.

### Prompt Engineering (2)
Likely: Good to Excellent
Reason:
- Explicit response policy and fallback prompt design.

### Guardrails and Safety (3)
Likely: Good
Reason:
- Multi-layer checks are present.
- Could become Excellent with adversarial test suite and bypass-rate reporting.

### Response Quality and Latency (2)
Likely: Satisfactory to Good
Reason:
- Design is optimized for interactive flow.
- Needs published latency/quality metrics for stronger evidence.

### Real-Time Updates (2)
Likely: Satisfactory
Reason:
- Functional session updates exist.
- Durability gap prevents strongest rating.

### Code Quality and Documentation (2)
Likely: Good
Reason:
- Modular implementation and improved formal documentation.

### UI/UX (1)
Likely: Excellent
Reason:
- Clear, focused customer workflow with upload capability and supportive controls.

### Git Collaboration (3)
Likely: Good
Reason:
- Real branch and contributor evidence present.

## 16. CLO Mapping and Justification
### CLO-3: Transfer Learning and Prompt Engineering
Covered by:
- LoRA adapter usage for domain adaptation.
- Prompt-level policy and structured answering behavior.
- Safety-oriented refusal and fallback patterns.

### CLO-5: Collaborative Pipeline Design and Fine-Tuning Workflow
Covered by:
- End-to-end pipeline from preprocessing to retrieval to generation.
- Multi-component integration across branches.

### CLO-6: Confidence with Modern LLM Tooling
Covered by:
- Hugging Face compatible local model stack.
- Sentence-Transformers embedding stack.
- FAISS retrieval infrastructure.
- Streamlit deployment interface.

## 17. Risks, Limitations, and Mitigations
### 17.1 Current Limitations
1. Session-scoped update persistence.
2. Missing benchmark report artifacts.
3. No committed automated test suite for safety/regression.
4. `requirements.txt` missing in current final branch despite README reference.

### 17.2 Recommended Mitigations
1. Add durable upload mode and controlled approval workflow.
2. Add benchmark scripts for:
- Retrieval relevance (top-k precision/recall proxy)
- Latency percentiles
- Safety bypass rate
3. Add unit and integration tests.
4. Restore dependency manifest and lock versions.

## 18. Deployment and Reproducibility Notes
For clean reproducibility, final submission should include:
- Dependency manifest
- Startup commands for both CLI and Streamlit modes
- Data schema contract for uploaded JSON
- Optional one-command setup script

## 19. Viva Defense Guide (High-Impact Talking Points)
1. Why RAG over pure generation for banking trust and factuality.
2. Why LoRA was chosen for transfer learning under compute constraints.
3. Why hybrid lexical + semantic guardrails were implemented.
4. How branch strategy reduced integration risk and improved collaboration.
5. What remains for production hardening and how it would be implemented.

## 20. Final Conclusion
This project satisfies the core CS416 expectations through a complete, modular, and safety-aware LLM application pipeline. The engineering progression is realistic and collaborative, the architecture is technically sound, and the implementation demonstrates meaningful mastery of transfer learning, prompt engineering, retrieval systems, and guardrail-based AI safety.

With a final polish pass focused on dependency manifest restoration, quantitative benchmarks, and persistent update mode, this project is positioned as a strong comprehensive submission for both demo and viva.
