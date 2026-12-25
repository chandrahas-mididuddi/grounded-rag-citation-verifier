"""FastAPI layer. Run: uvicorn src.app:app --reload"""
from dataclasses import asdict
from fastapi import FastAPI
from pydantic import BaseModel
from .verifier import DEMO_DOCS, GOLDEN, GroundedRAG, evaluate

app = FastAPI(title="Grounded RAG Citation Verifier")
rag = GroundedRAG(DEMO_DOCS)

class Ask(BaseModel):
    question: str

class Verify(BaseModel):
    claim: str
    citations: list[str]

@app.get("/health")
def health(): return {"status": "ok", "chunks": len(rag.chunks)}

@app.post("/ask")
def ask(body: Ask): return asdict(rag.ask(body.question))

@app.post("/verify")
def verify(body: Verify): return rag.verify(body.claim, body.citations)

@app.get("/eval")
def eval_(): return evaluate(rag, GOLDEN)
