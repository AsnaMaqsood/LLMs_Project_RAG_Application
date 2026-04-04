# CS416 Project Executive Summary

## Project Title
Banking Domain Safety-Aware LLM Assistant (RAG + Guardrails)

## Group Members
- Asna Maqsood (426990)
- Muhammad Owais Khan (404262)

## Context
This project was developed for CS416 (BESE-13) to solve a realistic customer-support problem in the banking domain. The goal was to build an assistant that can answer domain questions accurately while maintaining strong safety and trust constraints. The system had to cover complete lifecycle requirements: preprocessing, model integration, embeddings and retrieval, prompt engineering, real-time updates, interface design, and guardrail enforcement.

## What Was Built
The final solution is a Retrieval-Augmented Generation assistant with layered safety controls and a user-facing Streamlit interface.

Core implementation includes:
- Local open-source LLM runtime with LoRA transfer-learning artifacts.
- Semantic retrieval using Sentence-Transformers embeddings.
- FAISS vector index for fast context lookup.
- Prompt-engineered response generation with strict behavior rules.
- Guardrails for sensitive content, jailbreak attempts, and output leakage.
- Session-based upload path for runtime knowledge extension.

## Why This Architecture Was Chosen
A pure generative chatbot can produce fluent but ungrounded answers, which is risky for banking. We therefore selected a retrieval-grounded architecture to ensure factual alignment with known bank data.

Design rationale:
- Retrieval first for factuality and reduced hallucination.
- Controlled generation for coherent conversational output.
- Two-layer guardrails for robust safety.
- Modular code organization for maintainability and team collaboration.

This approach gives a strong balance of correctness, safety, and usability.

## Engineering Process and Collaboration
Development followed an iterative branch-driven process:
1. main branch: baseline model inference and CLI foundation.
2. prepocessing branch: preprocessing and dataset structuring pipeline.
3. website_1.0 branch: full integration of UI, RAG orchestration, indexing, and guardrails.

This progression demonstrates practical software engineering discipline and clear contribution traceability. Repository history includes staged commits, multiple contributors, and feature evolution rather than one-time upload.

## Requirement Coverage Snapshot
1. Data ingestion and preprocessing: Implemented.
2. Open-source LLM usage: Implemented.
3. Embeddings and indexing: Implemented.
4. Fine-tuning/inference integration: Implemented.
5. Prompt engineering: Implemented.
6. Real-time updates: Partially implemented (session scope).
7. Performance and reliability: Partially implemented (architecture in place, benchmark report pending).
8. Git collaboration: Implemented.
9. System interface: Implemented.
10. Guard rails and safety: Implemented.

## Technical Strengths
- Strong modular decomposition across UI, retrieval, safety, and generation.
- Practical transfer-learning adoption via LoRA adapters.
- Efficient retrieval stack for low-latency interactive QA.
- Defensive pipeline with confidence gating and safe fallbacks.
- Explicit policy-aware behavior for disallowed requests.

## Rubric Positioning
Likely strengths:
- Data preprocessing
- Prompt engineering
- UI/UX
- Guardrails baseline
- Git collaboration

Likely improvement areas for maximum score:
- Publish quantitative benchmarks (latency and retrieval relevance).
- Add adversarial safety test report.
- Add durable persistence mode for uploaded documents.

## CLO Alignment
CLO-3 is addressed through transfer learning usage and prompt engineering controls.  
CLO-5 is addressed through collaborative pipeline integration across data, retrieval, and model components.  
CLO-6 is addressed through practical use of modern LLM tooling, vector search, and deployment interface technologies.

## Key Risks and Mitigations
Risk 1: Safety bypass attempts with evolving prompt attacks.  
Mitigation: Expand adversarial test suite and continuously update guardrail exemplars.

Risk 2: Session-only real-time updates.  
Mitigation: Add optional persistent ingest mode with validation workflow.

Risk 3: Limited measurable evidence for latency and retrieval quality.  
Mitigation: Add benchmark scripts and include p50/p95 and top-k relevance metrics in final appendix.

## Final Assessment
The project demonstrates a complete and credible banking-domain LLM assistant with strong architectural choices and practical safety engineering. It meets the majority of CS416 requirements with high quality and has a clear path to close remaining evidence and persistence gaps. For presentation and viva, the most defensible value proposition is the combination of retrieval grounding, transfer-learning practicality, and layered guardrail safety.
