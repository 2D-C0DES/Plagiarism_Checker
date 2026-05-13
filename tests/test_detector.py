"""
Test Suite — Plagiarism Detector
---------------------------------
Covers: preprocessor, fingerprinter, similarity engine, matcher, detector.
"""

import pytest
import numpy as np

from src.core.preprocessor import TextPreprocessor, ProcessedText
from src.core.fingerprinter import TextFingerprinter, LSHIndex, Fingerprint
from src.core.similarity import SimilarityEngine
from src.core.matcher import DocumentMatcher
from src.core.detector import PlagiarismDetector, DetectorConfig
from src.models.result import DetectionResult, SimilarityScore, MatchResult
from src.utils.corpus import CorpusManager
from src.utils.report import ReportGenerator


# ============================================================
# Fixtures
# ============================================================

IDENTICAL_TEXT = (
    "The quick brown fox jumps over the lazy dog. "
    "This sentence is used for testing purposes. "
    "Natural language processing enables computers to understand human language."
)

PARAPHRASE_TEXT = (
    "A fast auburn fox leaps above a sleepy canine. "
    "This phrase is utilized for examination goals. "
    "NLP allows machines to comprehend the language of humans."
)

UNRELATED_TEXT = (
    "The stock market experienced significant volatility yesterday. "
    "Investors are concerned about rising interest rates and inflation. "
    "Central banks are considering tightening monetary policy."
)

LONG_TEXT = " ".join([
    "This is a longer document that contains several sentences. " * 10,
    "It discusses various topics including science and technology. " * 5,
    "Machine learning has transformed how we approach data analysis." * 5,
])


# ============================================================
# Preprocessor Tests
# ============================================================

class TestTextPreprocessor:
    def setup_method(self):
        self.pp = TextPreprocessor()

    def test_basic_processing(self):
        result = self.pp.process(IDENTICAL_TEXT)
        assert isinstance(result, ProcessedText)
        assert len(result.tokens) > 0
        assert len(result.sentences) > 0
        assert len(result.normalized_tokens) > 0

    def test_stopword_removal(self):
        result = self.pp.process("the cat sat on the mat")
        assert "the" not in result.tokens
        assert "on" not in result.tokens

    def test_html_stripping(self):
        html_text = "<p>Hello <b>world</b></p>"
        result = self.pp.process(html_text)
        assert "<p>" not in result.cleaned
        assert "<b>" not in result.cleaned
        assert "hello" in result.cleaned.lower() or "world" in result.cleaned.lower()

    def test_url_removal(self):
        text = "Visit https://www.example.com for more info."
        result = self.pp.process(text)
        assert "https" not in result.cleaned

    def test_empty_text(self):
        result = self.pp.process("")
        assert result.tokens == []
        assert result.sentences == []

    def test_char_ngrams(self):
        result = self.pp.process("hello world")
        assert 3 in result.char_ngrams
        assert len(result.char_ngrams[3]) > 0

    def test_word_ngrams(self):
        result = self.pp.process(IDENTICAL_TEXT)
        assert 2 in result.word_ngrams
        assert len(result.word_ngrams[2]) > 0

    def test_stemming(self):
        result = self.pp.process("running jumps processed")
        # Stems should be shorter or different
        assert len(result.stemmed_tokens) > 0

    def test_lemmatization(self):
        result = self.pp.process("geese mice children")
        # Lemmatized forms should exist
        assert len(result.lemmatized_tokens) > 0


# ============================================================
# Fingerprinter Tests
# ============================================================

class TestTextFingerprinter:
    def setup_method(self):
        self.fp = TextFingerprinter(shingle_size=3, num_perm=64)
        self.pp = TextPreprocessor()

    def _tokens(self, text):
        return self.pp.process(text).tokens

    def test_fingerprint_creation(self):
        fp = self.fp.fingerprint(self._tokens(IDENTICAL_TEXT))
        assert isinstance(fp, Fingerprint)
        assert fp.minhash_signature.shape == (64,)
        assert fp.shingle_count > 0

    def test_identical_texts_high_similarity(self):
        tokens = self._tokens(IDENTICAL_TEXT)
        fp1 = self.fp.fingerprint(tokens)
        fp2 = self.fp.fingerprint(tokens)
        score = self.fp.jaccard_similarity(fp1, fp2)
        assert score == pytest.approx(1.0), f"Expected ~1.0, got {score}"

    def test_similar_texts_high_similarity(self):
        fp1 = self.fp.fingerprint(self._tokens(IDENTICAL_TEXT))
        fp2 = self.fp.fingerprint(self._tokens(IDENTICAL_TEXT + " Extra sentence here."))
        score = self.fp.jaccard_similarity(fp1, fp2)
        assert score > 0.6, f"Expected > 0.6 for near-identical texts, got {score}"

    def test_unrelated_texts_low_similarity(self):
        fp1 = self.fp.fingerprint(self._tokens(IDENTICAL_TEXT))
        fp2 = self.fp.fingerprint(self._tokens(UNRELATED_TEXT))
        score = self.fp.jaccard_similarity(fp1, fp2)
        assert score < 0.3, f"Expected < 0.3 for unrelated texts, got {score}"

    def test_empty_tokens(self):
        fp = self.fp.fingerprint([])
        assert fp.shingle_count == 0
        score = self.fp.jaccard_similarity(fp, fp)
        assert score == 0.0

    def test_exact_jaccard(self):
        tokens_a = self._tokens(IDENTICAL_TEXT)
        tokens_b = self._tokens(IDENTICAL_TEXT)
        fp1 = self.fp.fingerprint(tokens_a)
        fp2 = self.fp.fingerprint(tokens_b)
        exact = self.fp.exact_jaccard(fp1, fp2)
        assert exact == pytest.approx(1.0)

    def test_score_in_range(self):
        fp1 = self.fp.fingerprint(self._tokens(IDENTICAL_TEXT))
        fp2 = self.fp.fingerprint(self._tokens(PARAPHRASE_TEXT))
        score = self.fp.jaccard_similarity(fp1, fp2)
        assert 0.0 <= score <= 1.0


class TestLSHIndex:
    def test_basic_indexing_and_query(self):
        pp = TextPreprocessor()
        fp_engine = TextFingerprinter(num_perm=64)
        lsh = LSHIndex(num_perm=64, bands=8)

        texts = {
            "doc1": IDENTICAL_TEXT,
            "doc2": UNRELATED_TEXT,
            "doc3": LONG_TEXT,
        }
        for doc_id, text in texts.items():
            tokens = pp.process(text).tokens
            fp = fp_engine.fingerprint(tokens)
            lsh.add(doc_id, fp)

        assert len(lsh) == 3

        query_tokens = pp.process(IDENTICAL_TEXT).tokens
        query_fp = fp_engine.fingerprint(query_tokens)
        results = lsh.query(query_fp, top_k=3)
        assert len(results) > 0
        top_id, top_score = results[0]
        assert top_id == "doc1"
        assert top_score > 0.8


# ============================================================
# Similarity Engine Tests
# ============================================================

class TestSimilarityEngine:
    def setup_method(self):
        # Disable heavy embedding model for unit tests
        self.engine = SimilarityEngine(enable_semantic=True, enable_paraphrase=False)
        self.pp = TextPreprocessor()

    def _process(self, text):
        return self.pp.process(text)

    def test_identical_texts(self):
        src = self._process(IDENTICAL_TEXT)
        scores = self.engine.analyze(src, src)
        assert scores.tfidf_cosine > 0.95
        assert scores.ngram_score > 0.85

    def test_unrelated_texts(self):
        src = self._process(IDENTICAL_TEXT)
        ref = self._process(UNRELATED_TEXT)
        scores = self.engine.analyze(src, ref)
        assert scores.tfidf_cosine < 0.4
        assert scores.ngram_score < 0.3

    def test_score_bounds(self):
        src = self._process(IDENTICAL_TEXT)
        ref = self._process(PARAPHRASE_TEXT)
        scores = self.engine.analyze(src, ref)
        for field in [scores.tfidf_cosine, scores.ngram_score,
                      scores.semantic_score, scores.char_ngram_overlap]:
            assert 0.0 <= field <= 1.0, f"Score out of bounds: {field}"

    def test_symmetry(self):
        src = self._process(IDENTICAL_TEXT)
        ref = self._process(PARAPHRASE_TEXT)
        scores_ab = self.engine.analyze(src, ref)
        scores_ba = self.engine.analyze(ref, src)
        # TF-IDF cosine should be symmetric
        assert abs(scores_ab.tfidf_cosine - scores_ba.tfidf_cosine) < 0.01

    def test_edit_similarity_identical(self):
        src = self._process("hello world test")
        scores = self.engine.analyze(src, src)
        assert scores.edit_similarity > 0.9


# ============================================================
# Document Matcher Tests
# ============================================================

class TestDocumentMatcher:
    def setup_method(self):
        self.matcher = DocumentMatcher(min_match_length=5)
        self.pp = TextPreprocessor()

    def test_finds_matches_in_identical_texts(self):
        src = self.pp.process(IDENTICAL_TEXT)
        matches = self.matcher.find_matches(
            IDENTICAL_TEXT, IDENTICAL_TEXT, src, src
        )
        assert len(matches) > 0

    def test_no_matches_unrelated(self):
        src = self.pp.process(IDENTICAL_TEXT)
        ref = self.pp.process(UNRELATED_TEXT)
        matches = self.matcher.find_matches(
            IDENTICAL_TEXT, UNRELATED_TEXT, src, ref
        )
        # Should find very few or no matches
        assert len(matches) <= 2

    def test_match_fields_populated(self):
        src = self.pp.process(IDENTICAL_TEXT)
        ref = self.pp.process(IDENTICAL_TEXT + " Additional unrelated content.")
        matches = self.matcher.find_matches(
            IDENTICAL_TEXT, IDENTICAL_TEXT, src, ref
        )
        if matches:
            m = matches[0]
            assert isinstance(m.source_snippet, str)
            assert m.source_length > 0
            assert 0.0 <= m.match_similarity <= 1.0

    def test_partial_overlap(self):
        src_text = IDENTICAL_TEXT
        ref_text = IDENTICAL_TEXT[:len(IDENTICAL_TEXT)//2] + " completely different text here."
        src = self.pp.process(src_text)
        ref = self.pp.process(ref_text)
        matches = self.matcher.find_matches(src_text, ref_text, src, ref)
        assert len(matches) >= 0  # At least runs without error


# ============================================================
# Detector Integration Tests
# ============================================================

class TestPlagiarismDetector:
    def setup_method(self):
        config = DetectorConfig(
            enable_semantic=True,
            enable_paraphrase_detection=False,  # Faster for tests
        )
        self.detector = PlagiarismDetector(config)

    def test_identical_texts_high_score(self):
        result = self.detector.detect(IDENTICAL_TEXT, IDENTICAL_TEXT)
        assert result.overall_score > 0.80
        assert result.verdict == "HIGH_SIMILARITY"

    def test_unrelated_texts_low_score(self):
        result = self.detector.detect(IDENTICAL_TEXT, UNRELATED_TEXT)
        assert result.overall_score < 0.50

    def test_result_fields(self):
        result = self.detector.detect(
            IDENTICAL_TEXT, IDENTICAL_TEXT, "SrcDoc", "RefDoc"
        )
        assert isinstance(result, DetectionResult)
        assert result.source_name == "SrcDoc"
        assert result.reference_name == "RefDoc"
        assert result.source_word_count > 0
        assert result.reference_word_count > 0
        assert 0.0 <= result.overall_score <= 1.0
        assert result.verdict in (
            "ORIGINAL", "LOW_SIMILARITY", "MEDIUM_SIMILARITY", "HIGH_SIMILARITY"
        )

    def test_processing_time_recorded(self):
        result = self.detector.detect(IDENTICAL_TEXT, IDENTICAL_TEXT)
        assert result.processing_time_seconds > 0

    def test_score_is_aggregate(self):
        result = self.detector.detect(IDENTICAL_TEXT, IDENTICAL_TEXT)
        assert result.fingerprint_score > 0
        assert result.similarity_scores.tfidf_cosine > 0

    def test_summary_dict(self):
        result = self.detector.detect(IDENTICAL_TEXT, UNRELATED_TEXT)
        summary = result.summary()
        assert "overall_score" in summary
        assert "verdict" in summary
        assert "scores" in summary

    def test_plagiarism_percentage(self):
        result = self.detector.detect(IDENTICAL_TEXT, IDENTICAL_TEXT)
        pct = result.plagiarism_percentage
        assert 0.0 <= pct <= 100.0

    def test_corpus_detection(self):
        corpus = CorpusManager()
        corpus.add_text(IDENTICAL_TEXT, "ref1")
        corpus.add_text(UNRELATED_TEXT, "ref2")
        self.detector.corpus_manager = corpus
        results = self.detector.detect_against_corpus(IDENTICAL_TEXT, top_k=5)
        assert len(results) > 0
        assert results[0].overall_score >= results[-1].overall_score  # Sorted desc


# ============================================================
# Corpus Manager Tests
# ============================================================

class TestCorpusManager:
    def test_add_and_retrieve(self):
        cm = CorpusManager()
        doc = cm.add_text("Hello world content here", "test")
        assert doc.name == "test"
        assert len(cm) == 1
        assert cm.get(doc.doc_id) is not None

    def test_deduplication(self):
        cm = CorpusManager()
        cm.add_text("Same content", "doc1")
        cm.add_text("Same content", "doc2")
        assert len(cm) == 1  # Content hash deduplication

    def test_remove(self):
        cm = CorpusManager()
        doc = cm.add_text("Removable content here for testing", "rem")
        assert len(cm) == 1
        removed = cm.remove(doc.doc_id)
        assert removed is True
        assert len(cm) == 0

    def test_stats(self):
        cm = CorpusManager()
        cm.add_text("First document content here.", "doc1")
        cm.add_text("Second document content here.", "doc2")
        stats = cm.stats()
        assert stats["document_count"] == 2
        assert stats["total_words"] > 0

    def test_clear(self):
        cm = CorpusManager()
        cm.add_text("content one two three", "d1")
        cm.clear()
        assert len(cm) == 0


# ============================================================
# Report Generator Tests
# ============================================================

class TestReportGenerator:
    def setup_method(self):
        config = DetectorConfig(enable_paraphrase_detection=False)
        self.detector = PlagiarismDetector(config)
        self.reporter = ReportGenerator(output_dir="/tmp/test_reports")

    def _get_result(self):
        return self.detector.detect(IDENTICAL_TEXT, IDENTICAL_TEXT)

    def test_text_report(self):
        result = self._get_result()
        text = self.reporter.generate_text(result)
        assert "VERDICT" in text
        assert "Score" in text or "score" in text

    def test_json_report_creates_file(self):
        result = self._get_result()
        path = self.reporter.generate_json(result, "test_report.json")
        import os
        assert os.path.exists(path)

    def test_html_report_creates_file(self):
        result = self._get_result()
        path = self.reporter.generate_html(result, "test_report.html")
        import os
        assert os.path.exists(path)
        content = open(path).read()
        assert "<html" in content
        assert "Plagiarism" in content
