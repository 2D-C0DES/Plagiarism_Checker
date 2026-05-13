"""
API Tests — FastAPI Endpoints
------------------------------
Uses httpx.AsyncClient via FastAPI's TestClient for full route coverage.
"""

import pytest
from fastapi.testclient import TestClient

from src.api.app import app

client = TestClient(app)

# ---------------------------------------------------------------------------
# Fixtures / shared data
# ---------------------------------------------------------------------------

SHORT_TEXT = (
    "Artificial intelligence is transforming healthcare through machine learning. "
    "Diagnostic imaging and drug discovery are both being revolutionized by AI systems."
)

IDENTICAL_TEXT = SHORT_TEXT

UNRELATED_TEXT = (
    "Ancient Roman aqueducts carried water across vast distances using gravity. "
    "The Colosseum hosted thousands of spectators for gladiatorial contests."
)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

class TestHealth:
    def test_health_returns_ok(self):
        r = client.get("/health")
        assert r.status_code == 200
        data = r.json()
        assert data["status"] == "ok"
        assert "timestamp" in data


# ---------------------------------------------------------------------------
# POST /detect
# ---------------------------------------------------------------------------

class TestDetect:
    def test_identical_texts_high_score(self):
        r = client.post("/detect", json={
            "source_text": IDENTICAL_TEXT,
            "reference_text": IDENTICAL_TEXT,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["overall_score"] > 0.8
        assert data["verdict"] == "HIGH_SIMILARITY"
        assert data["is_plagiarized"] is True

    def test_unrelated_texts_low_score(self):
        r = client.post("/detect", json={
            "source_text": SHORT_TEXT,
            "reference_text": UNRELATED_TEXT,
        })
        assert r.status_code == 200
        data = r.json()
        assert data["overall_score"] < 0.5
        assert data["is_plagiarized"] is False

    def test_response_schema_complete(self):
        r = client.post("/detect", json={
            "source_text": SHORT_TEXT,
            "reference_text": SHORT_TEXT,
            "source_name": "TestSrc",
            "reference_name": "TestRef",
        })
        assert r.status_code == 200
        data = r.json()
        for key in ("overall_score", "overall_percentage", "verdict",
                    "is_plagiarized", "plagiarism_percentage", "match_count",
                    "source_words", "scores", "processing_time_s", "timestamp"):
            assert key in data, f"Missing key: {key}"

    def test_scores_breakdown_present(self):
        r = client.post("/detect", json={
            "source_text": SHORT_TEXT,
            "reference_text": SHORT_TEXT,
        })
        scores = r.json()["scores"]
        for k in ("fingerprint", "tfidf_cosine", "ngram", "semantic"):
            assert k in scores

    def test_matches_returned_when_requested(self):
        r = client.post("/detect", json={
            "source_text": SHORT_TEXT,
            "reference_text": SHORT_TEXT,
            "return_matches": True,
        })
        data = r.json()
        assert "matches" in data
        assert isinstance(data["matches"], list)

    def test_matches_omitted_when_not_requested(self):
        r = client.post("/detect", json={
            "source_text": SHORT_TEXT,
            "reference_text": SHORT_TEXT,
            "return_matches": False,
        })
        data = r.json()
        assert "matches" not in data

    def test_custom_document_names(self):
        r = client.post("/detect", json={
            "source_text": SHORT_TEXT,
            "reference_text": UNRELATED_TEXT,
            "source_name": "MyEssay",
            "reference_name": "Wikipedia",
        })
        data = r.json()
        assert data["source"] == "MyEssay"
        assert data["reference"] == "Wikipedia"

    def test_short_text_rejected(self):
        r = client.post("/detect", json={
            "source_text": "hi",
            "reference_text": SHORT_TEXT,
        })
        assert r.status_code == 422

    def test_missing_field_rejected(self):
        r = client.post("/detect", json={"source_text": SHORT_TEXT})
        assert r.status_code == 422

    def test_score_bounds(self):
        r = client.post("/detect", json={
            "source_text": SHORT_TEXT,
            "reference_text": UNRELATED_TEXT,
        })
        data = r.json()
        assert 0.0 <= data["overall_score"] <= 1.0
        assert 0.0 <= data["overall_percentage"] <= 100.0


# ---------------------------------------------------------------------------
# POST /detect/files
# ---------------------------------------------------------------------------

class TestDetectFiles:
    def _make_files(self, src_text=SHORT_TEXT, ref_text=IDENTICAL_TEXT):
        return {
            "source": ("source.txt", src_text.encode(), "text/plain"),
            "reference": ("reference.txt", ref_text.encode(), "text/plain"),
        }

    def test_file_upload_identical(self):
        r = client.post("/detect/files", files=self._make_files())
        assert r.status_code == 200
        data = r.json()
        assert data["overall_score"] > 0.8

    def test_file_upload_unrelated(self):
        r = client.post("/detect/files",
                        files=self._make_files(ref_text=UNRELATED_TEXT))
        assert r.status_code == 200
        assert r.json()["overall_score"] < 0.5

    def test_file_upload_returns_matches(self):
        r = client.post("/detect/files",
                        files=self._make_files(),
                        data={"return_matches": "true"})
        assert r.status_code == 200
        assert "matches" in r.json()

    def test_empty_file_rejected(self):
        files = {
            "source": ("source.txt", b"   ", "text/plain"),
            "reference": ("reference.txt", SHORT_TEXT.encode(), "text/plain"),
        }
        r = client.post("/detect/files", files=files)
        assert r.status_code == 422


# ---------------------------------------------------------------------------
# POST /detect/html
# ---------------------------------------------------------------------------

class TestDetectHtml:
    def test_returns_html_content(self):
        r = client.post("/detect/html", json={
            "source_text": SHORT_TEXT,
            "reference_text": SHORT_TEXT,
        })
        assert r.status_code == 200
        assert "text/html" in r.headers["content-type"]
        assert "<html" in r.text
        assert "Plagiarism" in r.text

    def test_html_contains_verdict(self):
        r = client.post("/detect/html", json={
            "source_text": SHORT_TEXT,
            "reference_text": SHORT_TEXT,
        })
        assert "HIGH_SIMILARITY" in r.text or "SIMILARITY" in r.text


# ---------------------------------------------------------------------------
# Corpus endpoints
# ---------------------------------------------------------------------------

class TestCorpus:
    def setup_method(self):
        """Clear corpus state before each test via the app's shared object."""
        from src.api.app import _corpus
        _corpus.clear()

    def test_add_document(self):
        r = client.post("/corpus/add", json={
            "text": SHORT_TEXT,
            "name": "doc1.txt",
        })
        assert r.status_code == 200
        data = r.json()
        assert "doc_id" in data
        assert data["name"] == "doc1.txt"
        assert data["word_count"] > 0
        assert data["corpus_size"] == 1

    def test_add_multiple_documents(self):
        client.post("/corpus/add", json={"text": SHORT_TEXT, "name": "d1"})
        client.post("/corpus/add", json={"text": UNRELATED_TEXT, "name": "d2"})
        r = client.get("/corpus/stats")
        assert r.json()["document_count"] == 2

    def test_corpus_stats(self):
        client.post("/corpus/add", json={"text": SHORT_TEXT, "name": "d1"})
        r = client.get("/corpus/stats")
        assert r.status_code == 200
        data = r.json()
        assert data["document_count"] == 1
        assert data["total_words"] > 0

    def test_remove_document(self):
        add_r = client.post("/corpus/add", json={"text": SHORT_TEXT, "name": "d1"})
        doc_id = add_r.json()["doc_id"]
        r = client.delete(f"/corpus/{doc_id}")
        assert r.status_code == 200
        assert r.json()["corpus_size"] == 0

    def test_remove_nonexistent_returns_404(self):
        r = client.delete("/corpus/doesnotexist")
        assert r.status_code == 404

    def test_deduplication(self):
        client.post("/corpus/add", json={"text": SHORT_TEXT, "name": "d1"})
        client.post("/corpus/add", json={"text": SHORT_TEXT, "name": "d2"})
        r = client.get("/corpus/stats")
        assert r.json()["document_count"] == 1  # same content → same hash

    def test_corpus_detect_empty_corpus_returns_400(self):
        r = client.post("/detect/corpus", json={
            "source_text": SHORT_TEXT,
            "source_name": "src",
            "top_k": 3,
        })
        assert r.status_code == 400

    def test_corpus_detect_returns_results(self):
        client.post("/corpus/add", json={"text": SHORT_TEXT, "name": "ref1"})
        client.post("/corpus/add", json={"text": UNRELATED_TEXT, "name": "ref2"})
        r = client.post("/detect/corpus", json={
            "source_text": SHORT_TEXT,
            "source_name": "src",
            "top_k": 5,
        })
        assert r.status_code == 200
        data = r.json()
        assert "results" in data
        assert len(data["results"]) <= 2
        # Top result should be the identical text
        assert data["results"][0]["overall_score"] > data["results"][-1]["overall_score"]

    def test_corpus_detect_respects_top_k(self):
        for i in range(5):
            client.post("/corpus/add", json={
                "text": SHORT_TEXT + f" unique suffix {i} blah blah blah",
                "name": f"doc{i}"
            })
        r = client.post("/detect/corpus", json={
            "source_text": SHORT_TEXT,
            "top_k": 2,
        })
        assert r.status_code == 200
        assert len(r.json()["results"]) <= 2
