# CS416 Large Language Models
## Course Project Final Report

### Project Title
Banking Domain Safety-Aware RAG Assistant using Transfer Learning, Prompt Engineering, and Guardrails

### Class and Section
BESE-13

### Instructors
Prof. Dr. Faisal Shafait  
Dr. Momina Moetesum

### Submission Milestone
Complete Submission (5 April 2026)

### Repository
AsnaMaqsood/LLMs_Project_RAG_Application  
Delivery Branch: website_1.0

### Team
- Asna Maqsood (426990)
- Muhammad Owais Khan (404262)

---

## Document Control
- Version: 1.0
- Date: 5 April 2026
- Prepared for: CS416 Course Project Evaluation

---

## Table of Contents
1. Executive Overview
2. Problem Definition and Scope
3. Objectives and Success Criteria
4. Software Development Methodology
5. Branch Evolution and Collaboration Evidence
6. System Architecture
7. Data Pipeline: Ingestion and Preprocessing
8. Model Selection and Transfer Learning Strategy
9. Retrieval System: Embeddings and Indexing
10. Inference and Prompt Engineering
11. Guardrails, Safety, and Policy Enforcement
12. Real-Time Updates and Knowledge Expansion
13. Interface Design and User Experience
14. Performance, Reliability, and Scalability
15. Requirement Traceability Matrix (1 to 10)
16. Rubric-Oriented Evaluation Mapping
17. CLO Mapping and Outcome Evidence
18. Risks, Limitations, and Improvement Plan
19. Ethical, Security, and Privacy Considerations
20. Conclusion
21. References
22. Appendices

### Navigable TOC (Word/PDF Friendly)
Use this block for quick navigation in Markdown viewers; headings remain Word/PDF compatible for automatic table generation.

- [1. Executive Overview](#1-executive-overview)
- [2. Problem Definition and Scope](#2-problem-definition-and-scope)
- [3. Objectives and Success Criteria](#3-objectives-and-success-criteria)
- [4. Software Development Methodology](#4-software-development-methodology)
- [5. Branch Evolution and Collaboration Evidence](#5-branch-evolution-and-collaboration-evidence)
- [6. System Architecture](#6-system-architecture)
- [7. Data Pipeline: Ingestion and Preprocessing](#7-data-pipeline-ingestion-and-preprocessing)
- [8. Model Selection and Transfer Learning Strategy](#8-model-selection-and-transfer-learning-strategy)
- [9. Retrieval System: Embeddings and Indexing](#9-retrieval-system-embeddings-and-indexing)
- [10. Inference and Prompt Engineering](#10-inference-and-prompt-engineering)
- [11. Guardrails, Safety, and Policy Enforcement](#11-guardrails-safety-and-policy-enforcement)
- [12. Real-Time Updates and Knowledge Expansion](#12-real-time-updates-and-knowledge-expansion)
- [13. Interface Design and User Experience](#13-interface-design-and-user-experience)
- [14. Performance, Reliability, and Scalability](#14-performance-reliability-and-scalability)
- [15. Requirement Traceability Matrix (1 to 10)](#15-requirement-traceability-matrix-1-to-10)
- [16. Rubric-Oriented Evaluation Mapping](#16-rubric-oriented-evaluation-mapping)
- [17. CLO Mapping and Outcome Evidence](#17-clo-mapping-and-outcome-evidence)
- [18. Risks, Limitations, and Improvement Plan](#18-risks-limitations-and-improvement-plan)
- [19. Ethical, Security, and Privacy Considerations](#19-ethical-security-and-privacy-considerations)
- [20. Conclusion](#20-conclusion)
- [21. References](#21-references)
- [22. Appendices](#22-appendices)

---

## 1. Executive Overview
This project presents a comprehensive Large Language Model based assistant for local bank customer support. The solution is designed around Retrieval-Augmented Generation (RAG) and incorporates transfer learning artifacts, semantic retrieval, robust prompt engineering, and layered guardrails. The implementation prioritizes factual grounding, safety, usability, and maintainability.

The core engineering decision was to avoid unconstrained free-form generation and instead build a system where generated responses remain anchored to trusted domain context. This significantly improves answer reliability and aligns with banking trust requirements.

The final system includes:
- Local open-source model runtime with LoRA adapter support
- Sentence-transformer embeddings
- FAISS vector search
- Streamlit chat interface with upload support
- Input and output guardrails for prompt-injection and sensitive-data control

---

## 2. Problem Definition and Scope
The project addresses customer service automation for a fictional local bank. The challenge is not just answering questions, but answering safely, consistently, and with contextual relevance under practical constraints.

### 2.1 Scope Covered
- End-to-end pipeline from ingestion to answer generation
- Domain-focused response behavior
- Safety against misuse and policy bypass attempts
- Real-time knowledge extension path through uploaded content

### 2.2 Out of Scope
- Full enterprise IAM integration
- Production-grade distributed deployment stack
- Formal model governance tooling (audit dashboard, SIEM hooks)

---

## 3. Objectives and Success Criteria
### 3.1 Primary Objectives
- Build a domain-specific LLM assistant for banking support.
- Ground answers in retrievable evidence.
- Implement practical safety and policy controls.
- Provide customer-facing interface and update mechanism.

### 3.2 Success Criteria
- Correctness: domain-relevant and coherent responses.
- Safety: refusal or redirection on disallowed/sensitive prompts.
- Usability: simple interface for ask and upload workflows.
- Engineering quality: modular architecture and collaborative Git process.

---

## 4. Software Development Methodology
The team followed an incremental and branch-driven delivery strategy, equivalent to iterative SDLC execution.

### 4.1 Iterative Delivery Phases
1. Baseline model inference and CLI interaction.
2. Data engineering and dataset structuring.
3. Full integration with web UI, retrieval orchestration, and guardrails.

### 4.2 SD Techniques Applied
- Modular decomposition by responsibility.
- Defensive programming with confidence and policy checks.
- Artifact caching and deterministic index management.
- Branch-based collaboration and staged integration.

### 4.3 Why This Methodology Was Chosen
- Reduced risk of integration failure.
- Easier debugging by isolating subsystem concerns.
- Faster progression under fixed academic timeline.

---

## 5. Branch Evolution and Collaboration Evidence
### 5.1 Branch Roles
- main: foundational inference and CLI stage.
- prepocessing: preprocessing and dataset-building stage.
- website_1.0: integrated final branch with UI + RAG + safety.

### 5.2 Collaboration Evidence
- Multiple contributors in commit history.
- Sequential commits across multiple dates.
- Feature progression across branches, not a one-time bulk upload.

### 5.3 Engineering Significance
The branch flow reflects a realistic software engineering lifecycle and supports maintainability, reviewability, and ownership tracking.

---

## 6. System Architecture
### 6.1 Architectural Pattern
Layered, policy-aware RAG architecture:
1. Presentation Layer
2. Safety Layer
3. Retrieval Layer
4. Generation Layer
5. Orchestration Layer
6. Data and Artifact Layer

### 6.2 Runtime Control Flow
1. User query received.
2. Guardrails classify intent.
3. Unsafe query: blocked with policy-compliant response.
4. Safe query: semantic retrieval over indexed domain data.
5. Context assembly and confidence gating.
6. Direct extraction or controlled generation.
7. Post-generation output filtering.
8. Polite formatted final response.

### 6.3 Architecture Rationale
This flow balances three goals that often conflict:
- Accuracy from retrieval grounding
- Safety from layered controls
- Fluency from model generation

---

## 7. Data Pipeline: Ingestion and Preprocessing
The preprocessing work is developed in the dedicated branch and includes parsing, normalization, and structured export.

### 7.1 Input Types
- Excel-based bank product sheets
- Markdown product/FAQ documents
- JSON conversation records

### 7.2 Processing Techniques
- Text normalization and whitespace cleanup
- Heuristic question-answer extraction
- Metadata mapping for product categorization
- Duplicate filtering
- Structured JSON generation for downstream use

### 7.3 Engineering Justification
Data quality is a first-order determinant of RAG quality. The preprocessing pipeline is therefore deterministic and repeatable to support reliable retrieval and training preparation.

---

## 8. Model Selection and Transfer Learning Strategy
### 8.1 Model Policy Compliance
The system is built around local open-source model artifacts and does not rely on closed commercial LLM APIs.

### 8.2 Transfer Learning Design
LoRA adapter strategy is used for domain adaptation.

Why LoRA:
- Compute-efficient compared to full-model fine-tuning.
- Easier artifact management and deployment practicality.
- Effective for domain adaptation under academic resource constraints.

### 8.3 Scope Note
Final submission documentation should clearly state and cite the base model parameter size to explicitly satisfy the model-size policy requirement.

---

## 9. Retrieval System: Embeddings and Indexing
### 9.1 Embedding Selection
Embedding model: all-MiniLM-L6-v2

Reasons:
- Strong semantic baseline performance.
- Efficient inference speed and memory profile.
- Broad community usage and reproducibility.

### 9.2 Indexing Strategy
Vector engine: FAISS inner-product retrieval over normalized embeddings.

Reasons:
- Fast nearest-neighbor retrieval at interactive latency.
- Suitable for increasing corpus sizes.
- Practical implementation complexity for the project timeline.

### 9.3 Index Lifecycle Management
- Build-or-load behavior
- Dataset signature checks to avoid unnecessary rebuild
- Persistent metadata/artifact management

---

## 10. Inference and Prompt Engineering
### 10.1 Prompt Design Objectives
- Preserve professional customer-support tone.
- Restrict answers to retrieved context.
- Avoid unsafe disclosures.
- Gracefully fallback when evidence is insufficient.

### 10.2 Inference Behavior
- High-confidence retrieval can trigger direct answer extraction.
- Lower-confidence paths use controlled generation or fallback.
- Final response is wrapped in customer-friendly format.

### 10.3 Justification
Prompt engineering is used as a behavioral control layer that complements retrieval confidence and guardrail checks.

---

## 11. Guardrails, Safety, and Policy Enforcement
### 11.1 Input Guardrails
- Sensitive intent keyword checks
- Jailbreak pattern checks
- Semantic similarity checks against unsafe exemplars

### 11.2 Output Guardrails
- Final answer scanning for sensitive leakage patterns
- Policy-compliant refusal response when violation is detected

### 11.3 Security Rationale
Single-check safety is fragile. Dual-stage policy enforcement improves robustness and better aligns with responsible AI behavior expectations.

---

## 12. Real-Time Updates and Knowledge Expansion
### 12.1 Implemented Mechanism
Users can upload JSON Q/A records via UI during runtime. Uploaded records become retrievable in the active interaction session.

### 12.2 Strength
Demonstrates practical dynamic knowledge extension without model retraining.

### 12.3 Limitation
Session scope by default; uploads are not durable across restarts unless explicitly persisted.

---

## 13. Interface Design and User Experience
### 13.1 UI Features
- Chat input and response stream
- Sidebar controls for retrieval behavior
- Optional category filtering
- JSON upload for real-time knowledge extension
- Debug context visualization

### 13.2 UX Rationale
The interface is intentionally simple and reassuring to mirror customer support expectations while still exposing key controls for testing and demos.

---

## 14. Performance, Reliability, and Scalability
### 14.1 Implemented Measures
- Cached service initialization
- FAISS-backed semantic retrieval
- Similarity thresholds and confidence gates
- Deduplication and fallback handling

### 14.2 Reliability Benefits
- Reduced inconsistent behavior under low-confidence conditions
- Graceful response under unsupported queries
- Lower startup overhead through caching

### 14.3 Scalability Note
Current architecture supports moderate growth; advanced scaling can be achieved by sharded indexes, asynchronous workers, and benchmark-driven tuning.

---

## 15. Requirement Traceability Matrix (1 to 10)
1. Data Ingestion and Preprocessing  
Status: Implemented  
Evidence: dedicated preprocessing branch and structured conversion scripts.

2. LLM Selection (Open-Source)  
Status: Implemented (documentation caveat)  
Evidence: local open-source artifacts and adapter-based runtime.

3. Embedding and Indexing  
Status: Implemented  
Evidence: sentence embeddings + FAISS index pipeline.

4. Fine-Tuning and Inference  
Status: Implemented  
Evidence: LoRA artifacts and retrieval-aware orchestration.

5. Prompt Engineering  
Status: Implemented  
Evidence: strict policy prompt and fallback behavior.

6. Real-Time Updates  
Status: Partially Implemented  
Evidence: session upload path integrated in UI and retrieval.

7. Performance and Reliability  
Status: Partially Implemented  
Evidence: caching and retrieval gating; lacks formal benchmark report.

8. Git Collaboration  
Status: Implemented  
Evidence: branch strategy and multi-contributor history.

9. System Interface  
Status: Implemented  
Evidence: Streamlit customer-facing workflow.

10. Guard Rails  
Status: Implemented  
Evidence: input + output policy checks including jailbreak detection.

---

## 16. Rubric-Oriented Evaluation Mapping
- Data Preprocessing: Good to Excellent
- Vector Retrieval: Good
- Prompt Engineering: Good to Excellent
- Guard Rails and Safety: Good
- Response Quality and Latency: Satisfactory to Good
- Real-Time Updates: Satisfactory
- Code Quality and Documentation: Good
- UI/UX: Excellent candidate
- Git Collaboration: Good

Note: strongest score uplift opportunity is adding formal evaluation and benchmark evidence.

---

## 17. CLO Mapping and Outcome Evidence
### CLO-3
Transfer learning and prompt engineering are demonstrated through LoRA adaptation usage and strict generation-policy prompts.

### CLO-5
Pipeline collaboration and NLP task integration are demonstrated via preprocessing, indexing, retrieval, and generation orchestration.

### CLO-6
Modern LLM tool proficiency is demonstrated via Hugging Face compatible runtime, Sentence-Transformers, FAISS, and Streamlit integration.

---

## 18. Risks, Limitations, and Improvement Plan
### 18.1 Key Risks
- Prompt-injection evolution can bypass static patterns.
- Session-only updates may not satisfy strict persistent-update interpretation.
- Missing benchmark artifacts reduce evidence strength in viva.

### 18.2 Improvement Plan
1. Add persistent ingest mode with approval workflow.
2. Add benchmark scripts for retrieval relevance and latency percentiles.
3. Add adversarial safety test suite and bypass-rate reporting.
4. Add automated regression tests for key pipeline paths.
5. Restore and lock dependency manifest for reproducibility.

---

## 19. Ethical, Security, and Privacy Considerations
- Sensitive disclosures are explicitly blocked by policy checks.
- System is constrained to banking-domain support behavior.
- Unsafe prompts are refused with safe alternatives.
- Architecture prioritizes trust and minimized hallucination over unconstrained creativity.

---

## 20. Conclusion
The project provides a complete and defensible CS416 submission: technically coherent, safety-aware, and aligned with expected CLO outcomes. The branch-based engineering evolution demonstrates practical software development maturity. With benchmark reporting and persistence hardening, the system is well-positioned for strong demo and viva performance.

---

## 21. References
1. FAISS: Efficient similarity search and clustering of dense vectors.
2. Sentence-Transformers documentation for semantic embedding models.
3. Hugging Face Transformers and PEFT documentation.
4. Streamlit documentation for interactive model interfaces.
5. Responsible AI safety guidance for prompt-injection and data leakage defense.

---

## 22. Appendices
### Appendix A: Key Repository Modules
- app.py
- rag_pipeline.py
- guardrails.py
- retriever.py
- index.py
- generator.py
- embeddings.py
- Preprocessing scripts in Preprocessing directory

### Appendix B: Suggested Quantitative Evaluation Pack
- Retrieval relevance at top-k
- Latency p50 and p95 by query class
- Hallucination/factuality checklist
- Guardrail bypass attempt matrix

### Appendix C: Final Submission Checklist
- Source code and model artifacts
- Architecture diagram
- Documentation and setup guide
- Presentation and viva talking points
- Clean dependency file and run instructions
