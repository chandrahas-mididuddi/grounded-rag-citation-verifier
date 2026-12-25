# Grounded RAG Citation Verifier

Hybrid retrieval + per-claim citation verification + abstention. Answers only when the documents actually support them.

**Live demo (synthetic data):** https://chandrahas-mididuddi.github.io/grounded-rag-citation-verifier/
**Author:** Chandrahas Mididuddi - personal project, synthetic data only, no company data.

## Why this exists
Most RAG demos always answer. Production RAG must prove each claim against its citation and abstain when evidence is weak - that is the failure mode that matters in regulated domains.

## Architecture
```
Question -> Chunking -> Hybrid retrieval (BM25 + TF cosine, dense leg in prod) -> Extractive answer + citations -> Claim-support verification -> Answer or abstain
```
![architecture](docs/architecture.svg)

## Quickstart (core: zero dependencies)
```bash
python3 src/verifier.py
python3 -m unittest discover -s tests -v
```
HTTP layer (optional): `pip install -r requirements.txt && uvicorn src.app:app --reload`
API: `POST /ask {question}  |  POST /verify {claim, citations}  |  GET /health, /eval`

## Results (synthetic, reproducible)
Golden set (5 synthetic questions): Recall@3 1.00, MRR 1.00, grounded-answer rate 1.00, abstention accuracy 1.00. 8 unit tests.

## Skills demonstrated
Python, FastAPI, hybrid retrieval (BM25 + dense), RAG evaluation (Recall@k, MRR, groundedness, abstention), guardrails

## Production notes
Swap points are deliberate: dense embeddings for the retrieval leg, a real
LLM call behind the same interfaces, Postgres/Redis checkpointing, and
audit-log tracing hooks in the audit log. The contracts
(citations, approval gate, schema) stay identical.
