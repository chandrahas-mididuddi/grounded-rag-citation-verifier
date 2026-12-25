"""Grounded RAG citation verifier.

Personal project, synthetic data only. Core has zero third-party
dependencies so it runs and tests anywhere; FastAPI is only the HTTP layer.

Pipeline: chunk -> hybrid retrieval (BM25 + TF cosine) -> extractive
answer with citations -> per-claim citation verification -> abstain when
evidence is weak instead of hallucinating.
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

STOP = set("the a an and or of to in is are for on with as by at from that this it be".split())
TOKEN = re.compile(r"[a-z0-9]+")


def tokens(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOP and len(t) > 1]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str
    tf: Counter = field(default_factory=Counter)

    def __post_init__(self):
        self.tf = Counter(tokens(self.text))


def chunk_document(doc_id: str, text: str, max_words: int = 60) -> list[Chunk]:
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    chunks, buf = [], []
    for s in sentences:
        if sum(len(x.split()) for x in buf) + len(s.split()) > max_words and buf:
            chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, " ".join(buf)))
            buf = []
        buf.append(s)
    if buf:
        chunks.append(Chunk(f"{doc_id}#{len(chunks)}", doc_id, " ".join(buf)))
    return chunks


class HybridIndex:
    """BM25 + TF-cosine hybrid. In production the cosine leg is a dense
    embedding index; here TF cosine keeps the demo dependency-free while
    preserving the fusion + rerank interface."""

    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.df = Counter()
        for c in chunks:
            self.df.update(set(c.tf))
        self.avg_len = (sum(sum(c.tf.values()) for c in chunks) / len(chunks)) if chunks else 0

    def _bm25(self, q: list[str], c: Chunk, k1=1.5, b=0.75) -> float:
        n, score, length = len(self.chunks), 0.0, sum(c.tf.values()) or 1
        for term in q:
            if term not in c.tf:
                continue
            idf = math.log(1 + (n - self.df[term] + 0.5) / (self.df[term] + 0.5))
            tf = c.tf[term]
            score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * length / (self.avg_len or 1)))
        return score

    @staticmethod
    def _cosine(q: list[str], c: Chunk) -> float:
        qtf = Counter(q)
        dot = sum(qtf[t] * c.tf.get(t, 0) for t in qtf)
        norm = math.sqrt(sum(v * v for v in qtf.values())) * math.sqrt(sum(v * v for v in c.tf.values()))
        return dot / norm if norm else 0.0

    def search(self, query: str, k: int = 3) -> list[tuple[Chunk, float]]:
        q = tokens(query)
        if not q or not self.chunks:
            return []
        raw = [(c, self._bm25(q, c), self._cosine(q, c)) for c in self.chunks]
        max_bm = max((r[1] for r in raw), default=0) or 1.0
        fused = [(c, 0.6 * (bm / max_bm) + 0.4 * cos) for c, bm, cos in raw]
        return sorted(fused, key=lambda x: -x[1])[:k]


def claim_support(claim: str, evidence: str) -> float:
    """Fraction of claim content-words present in the cited evidence."""
    ct, et = set(tokens(claim)), set(tokens(evidence))
    return len(ct & et) / len(ct) if ct else 0.0


@dataclass
class Answer:
    text: str
    citations: list[str]
    supported: bool
    support_score: float
    abstained: bool
    reason: str = ""


class GroundedRAG:
    def __init__(self, docs: dict[str, str], abstain_threshold: float = 0.18,
                 support_threshold: float = 0.5):
        self.chunks = [c for doc_id, text in docs.items() for c in chunk_document(doc_id, text)]
        self.index = HybridIndex(self.chunks)
        self.abstain_threshold = abstain_threshold
        self.support_threshold = support_threshold

    def ask(self, question: str, k: int = 3) -> Answer:
        hits = self.index.search(question, k=k)
        if not hits or hits[0][1] < self.abstain_threshold:
            return Answer("I don't have enough evidence in the provided documents to answer that.",
                          [], False, 0.0, True, "retrieval score below abstention threshold")
        top, score = hits[0]
        # Extractive answer: the sentence in the top chunk most relevant to the question.
        q = set(tokens(question))
        sentences = re.split(r"(?<=[.!?])\s+", top.text)
        best = max(sentences, key=lambda s: len(q & set(tokens(s))))
        support = claim_support(best, top.text)
        return Answer(best, [top.chunk_id], support >= self.support_threshold,
                      round(support, 3), False)

    def verify(self, claim: str, cited_chunk_ids: list[str]) -> dict:
        by_id = {c.chunk_id: c for c in self.chunks}
        missing = [cid for cid in cited_chunk_ids if cid not in by_id]
        evidence = " ".join(by_id[cid].text for cid in cited_chunk_ids if cid in by_id)
        support = claim_support(claim, evidence) if evidence else 0.0
        return {"claim": claim, "support_score": round(support, 3),
                "supported": support >= self.support_threshold and not missing,
                "missing_citations": missing,
                "verdict": "supported" if support >= self.support_threshold and not missing
                           else "unsupported - do not ship"}


def evaluate(rag: GroundedRAG, golden: list[dict], k: int = 3) -> dict:
    """Golden rows: {question, expected_doc (or None if should abstain)}."""
    recall_hits = mrr = answered = abstain_correct = abstain_total = 0
    for row in golden:
        hits = rag.index.search(row["question"], k=k)
        ans = rag.ask(row["question"], k=k)
        if row["expected_doc"] is None:
            abstain_total += 1
            abstain_correct += int(ans.abstained)
            continue
        docs = [c.doc_id for c, _ in hits]
        if row["expected_doc"] in docs:
            recall_hits += 1
            mrr += 1 / (docs.index(row["expected_doc"]) + 1)
        answered += int(not ans.abstained and ans.supported)
    n = sum(1 for r in golden if r["expected_doc"])
    return {"questions": len(golden),
            "recall_at_k": round(recall_hits / n, 3) if n else 0,
            "mrr": round(mrr / n, 3) if n else 0,
            "grounded_answer_rate": round(answered / n, 3) if n else 0,
            "abstention_accuracy": round(abstain_correct / abstain_total, 3) if abstain_total else None}


DEMO_DOCS = {
    "refund-policy": "Customers may request a full refund within 30 days of purchase. "
                     "Refunds are issued to the original payment method within 5 business days. "
                     "Digital downloads are refundable only if the file was never accessed.",
    "shipping-policy": "Standard shipping takes 3 to 5 business days within the continental US. "
                       "Express shipping arrives in 1 to 2 business days. "
                       "Orders over 75 dollars ship free with standard shipping.",
    "warranty": "Every device includes a 2 year limited warranty covering manufacturing defects. "
                "Accidental damage is covered only with the optional protection plan. "
                "Warranty claims require the original order number.",
}
GOLDEN = [
    {"question": "How long do I have to request a refund?", "expected_doc": "refund-policy"},
    {"question": "How fast is express shipping?", "expected_doc": "shipping-policy"},
    {"question": "What does the warranty cover?", "expected_doc": "warranty"},
    {"question": "Do you sell gift cards for weddings?", "expected_doc": None},
    {"question": "What is the CEO home address?", "expected_doc": None},
]

if __name__ == "__main__":
    rag = GroundedRAG(DEMO_DOCS)
    for q in ["How long do I have to request a refund?", "What is the CEO home address?"]:
        print(q, "->", rag.ask(q))
    print("eval:", evaluate(rag, GOLDEN))
