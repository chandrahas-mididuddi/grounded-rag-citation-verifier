import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from verifier import DEMO_DOCS, GOLDEN, GroundedRAG, chunk_document, evaluate

class TestGroundedRAG(unittest.TestCase):
    def setUp(self): self.rag = GroundedRAG(DEMO_DOCS)
    def test_refund_answer_cited_and_supported(self):
        a = self.rag.ask("How long do I have to request a refund?")
        self.assertFalse(a.abstained); self.assertTrue(a.supported)
        self.assertTrue(a.citations[0].startswith("refund-policy"))
        self.assertIn("30 days", a.text)
    def test_abstains_without_evidence(self):
        a = self.rag.ask("What is the CEO home address?")
        self.assertTrue(a.abstained); self.assertEqual(a.citations, [])
    def test_shipping_retrieval(self):
        hits = self.rag.index.search("express shipping days")
        self.assertEqual(hits[0][0].doc_id, "shipping-policy")
    def test_verify_supported_claim(self):
        v = self.rag.verify("Refunds within 30 days of purchase", ["refund-policy#0"])
        self.assertTrue(v["supported"])
    def test_verify_hallucinated_claim_rejected(self):
        v = self.rag.verify("Refunds are paid in gold coins instantly", ["refund-policy#0"])
        self.assertFalse(v["supported"])
    def test_verify_missing_citation(self):
        v = self.rag.verify("anything", ["nope#9"])
        self.assertFalse(v["supported"]); self.assertEqual(v["missing_citations"], ["nope#9"])
    def test_chunking_keeps_ids(self):
        chunks = chunk_document("d", "One sentence here. Two sentence here.", max_words=3)
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(chunks[0].chunk_id, "d#0")
    def test_golden_eval(self):
        m = evaluate(self.rag, GOLDEN)
        self.assertEqual(m["recall_at_k"], 1.0)
        self.assertEqual(m["abstention_accuracy"], 1.0)

if __name__ == "__main__": unittest.main()
