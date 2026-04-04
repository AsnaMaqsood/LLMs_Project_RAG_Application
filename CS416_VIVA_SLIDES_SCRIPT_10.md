# CS416 Viva Deck Script (10 Slides)

## Slide 1: Title and Team
### Slide Content
- Banking Domain Safety-Aware LLM Assistant
- CS416 Large Language Models, BESE-13
- Team: Asna Maqsood (426990), Muhammad Owais Khan (404262)
- Instructors: Prof. Dr. Faisal Shafait, Dr. Momina Moetesum

### Speaker Notes
We designed a complete LLM pipeline for banking customer support, focusing on accuracy, safety, and usability. The system combines transfer learning, retrieval augmentation, prompt engineering, and guardrails in one integrated solution.

---

## Slide 2: Problem and Objectives
### Slide Content
- Need: trustworthy AI customer support for banking
- Challenges: hallucination, sensitive data, adversarial prompts
- Objectives: grounded answers, safe behavior, real-time updates

### Speaker Notes
Banking support requires reliable responses and strong privacy controls. Our objective was not just to answer questions, but to answer safely and contextually from trusted domain data.

---

## Slide 3: Development Journey (Branches)
### Slide Content
- main: baseline inference and CLI
- prepocessing: data parsing and dataset engineering
- website_1.0: integrated UI + RAG + guardrails

### Speaker Notes
We used iterative branch-based development. This reduced integration risk and made collaboration clear. Each branch delivered a subsystem milestone before final integration.

---

## Slide 4: High-Level Architecture
### Slide Content
- User Interface (Streamlit)
- Input Guardrails
- Retrieval (Embeddings + FAISS)
- Controlled Generation
- Output Guardrails

### Speaker Notes
Our architecture is layered and policy-aware. The query first passes safety checks, then retrieval, then controlled generation, and finally output filtering. This defense-in-depth design improves reliability.

---

## Slide 5: Data Ingestion and Preprocessing
### Slide Content
- Inputs: Excel, Markdown, JSON
- Steps: extract, normalize, deduplicate, structure
- Output: retrieval and fine-tune ready dataset

### Speaker Notes
Data quality directly controls RAG quality. We built preprocessing scripts to normalize and standardize heterogeneous banking content into machine-usable JSON.

---

## Slide 6: Model and Transfer Learning Choice
### Slide Content
- Open-source local model runtime
- LoRA adapter strategy
- Why: compute efficient domain adaptation

### Speaker Notes
We selected adapter-based transfer learning because it is practical for academic compute resources while still delivering domain adaptation benefits.

---

## Slide 7: Retrieval and Prompt Engineering
### Slide Content
- Embeddings: all-MiniLM-L6-v2
- Indexing: FAISS similarity search
- Prompt policy: context-only, polite tone, safe fallback

### Speaker Notes
Retrieval grounds the answer in known facts. Prompt engineering then controls style and behavior. This combination reduces hallucination compared to unconstrained generation.

---

## Slide 8: Guardrails and Safety
### Slide Content
- Input checks: sensitive intents + jailbreak patterns + semantic checks
- Output checks: leakage filtering
- Refusal messages for disallowed requests

### Speaker Notes
Safety is implemented at two stages. We block unsafe prompts early and also inspect final output to prevent accidental sensitive disclosure.

---

## Slide 9: Requirement and Rubric Coverage
### Slide Content
- Fully implemented: most core requirements
- Partial: durable real-time persistence, benchmark evidence
- Strong areas: architecture, safety, UI, collaboration

### Speaker Notes
Our solution satisfies the complete pipeline requirement set. Remaining improvements are mainly quantitative evidence and persistence hardening, not core functionality gaps.

---

## Slide 10: Conclusion and Future Work
### Slide Content
- Delivered: end-to-end safety-aware banking RAG assistant
- CLO mapping: transfer learning, pipeline integration, modern tools
- Next: benchmarks, persistent ingest mode, adversarial test suite

### Speaker Notes
The project is deployment-oriented and viva-defensible: technically coherent, modular, safe, and aligned with CS416 outcomes. With targeted final hardening, it can achieve top-tier scoring.

---

## Backup Q&A Prompts (Optional)
1. Why RAG instead of only fine-tuned generation?
2. Why LoRA rather than full fine-tuning?
3. How do you handle prompt injection attempts?
4. What happens when retrieval confidence is low?
5. How would you scale this for larger data?
