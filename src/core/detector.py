"""
Core Plagiarism Detection Engine
---------------------------------
Orchestrates multiple detection strategies and aggregates results.
"""

import time
import logging
from typing import Optional
from dataclasses import dataclass, field

from src.core.preprocessor import TextPreprocessor
from src.core.fingerprinter import TextFingerprinter
from src.core.similarity import SimilarityEngine
from src.core.matcher import DocumentMatcher
from src.models.result import DetectionResult, MatchResult, SimilarityScore
from src.utils.corpus import CorpusManager

logger = logging.getLogger(__name__)


@dataclass
class DetectorConfig:
    """Configuration for the plagiarism detector."""
    # Thresholds
    high_similarity_threshold: float = 0.80
    medium_similarity_threshold: float = 0.50
    low_similarity_threshold: float = 0.25

    # Fingerprinting
    shingle_size: int = 5          # words per shingle
    minhash_num_perm: int = 256    # MinHash permutations

    # Matching
    min_match_length: int = 8      # min words for a match segment
    overlap_window: int = 50       # words context window around match

    # Weights for combined score (must sum to 1.0)
    weight_fingerprint: float = 0.40
    weight_semantic: float = 0.35
    weight_ngram: float = 0.25

    # Features
    enable_semantic: bool = True
    enable_paraphrase_detection: bool = True
    enable_citation_check: bool = True


class PlagiarismDetector:
    """
    Main plagiarism detection engine.

    Detection Pipeline:
    1. Preprocess both texts (clean, tokenize, normalize)
    2. Fingerprint source text (shingling + MinHash)
    3. Run multi-strategy similarity analysis:
       a. Fingerprint-based (Jaccard via MinHash)
       b. Semantic similarity (TF-IDF cosine + optional sentence transformers)
       c. N-gram overlap (character and word level)
    4. Locate specific matching passages
    5. Aggregate weighted score + generate report
    """

    def __init__(self, config: Optional[DetectorConfig] = None):
        self.config = config or DetectorConfig()
        self.preprocessor = TextPreprocessor()
        self.fingerprinter = TextFingerprinter(
            shingle_size=self.config.shingle_size,
            num_perm=self.config.minhash_num_perm
        )
        self.similarity_engine = SimilarityEngine(
            enable_semantic=self.config.enable_semantic,
            enable_paraphrase=self.config.enable_paraphrase_detection
        )
        self.matcher = DocumentMatcher(
            min_match_length=self.config.min_match_length,
            context_window=self.config.overlap_window
        )
        self.corpus_manager = CorpusManager()
        logger.info("PlagiarismDetector initialized with config: %s", self.config)

    def detect(
        self,
        source_text: str,
        reference_text: str,
        source_name: str = "Source",
        reference_name: str = "Reference"
    ) -> DetectionResult:
        """
        Compare two texts and return a full detection result.

        Args:
            source_text: The text to check for plagiarism.
            reference_text: The text to compare against.
            source_name: Label for the source document.
            reference_name: Label for the reference document.

        Returns:
            DetectionResult with overall score, matches, and metadata.
        """
        start_time = time.perf_counter()
        logger.info("Starting detection: '%s' vs '%s'", source_name, reference_name)

        # --- Step 1: Preprocess ---
        src_processed = self.preprocessor.process(source_text)
        ref_processed = self.preprocessor.process(reference_text)

        # --- Step 2: Fingerprint ---
        src_fingerprint = self.fingerprinter.fingerprint(src_processed.tokens)
        ref_fingerprint = self.fingerprinter.fingerprint(ref_processed.tokens)
        fingerprint_score = self.fingerprinter.jaccard_similarity(
            src_fingerprint, ref_fingerprint
        )

        # --- Step 3: Similarity Analysis ---
        similarity_scores = self.similarity_engine.analyze(
            src_processed, ref_processed
        )

        # --- Step 4: Match Localization ---
        matches = self.matcher.find_matches(
            source_text, reference_text,
            src_processed, ref_processed
        )

        # --- Step 5: Aggregate Score ---
        overall_score = self._aggregate_score(fingerprint_score, similarity_scores)

        # --- Step 6: Determine Verdict ---
        verdict = self._get_verdict(overall_score)

        elapsed = time.perf_counter() - start_time

        result = DetectionResult(
            source_name=source_name,
            reference_name=reference_name,
            overall_score=overall_score,
            verdict=verdict,
            fingerprint_score=fingerprint_score,
            similarity_scores=similarity_scores,
            matches=matches,
            source_word_count=len(src_processed.tokens),
            reference_word_count=len(ref_processed.tokens),
            matched_word_count=sum(m.source_length for m in matches),
            processing_time_seconds=elapsed,
        )

        logger.info(
            "Detection complete in %.3fs. Score=%.2f Verdict=%s Matches=%d",
            elapsed, overall_score, verdict, len(matches)
        )
        return result

    def detect_against_corpus(
        self,
        source_text: str,
        source_name: str = "Source",
        top_k: int = 5
    ) -> list[DetectionResult]:
        """
        Check source text against all documents in the corpus.

        Returns top_k results sorted by similarity (highest first).
        """
        corpus_docs = self.corpus_manager.get_all()
        if not corpus_docs:
            logger.warning("Corpus is empty. Add documents via CorpusManager.")
            return []

        results = []
        for doc in corpus_docs:
            result = self.detect(source_text, doc.content, source_name, doc.name)
            results.append(result)

        results.sort(key=lambda r: r.overall_score, reverse=True)
        return results[:top_k]

    def _aggregate_score(
        self,
        fingerprint_score: float,
        similarity_scores: SimilarityScore
    ) -> float:
        """Weighted combination of all similarity signals."""
        combined = (
            self.config.weight_fingerprint * fingerprint_score
            + self.config.weight_semantic * similarity_scores.semantic_score
            + self.config.weight_ngram * similarity_scores.ngram_score
        )
        # Boost if any single signal is very high (catches targeted manipulation)
        max_signal = max(
            fingerprint_score,
            similarity_scores.semantic_score,
            similarity_scores.ngram_score
        )
        if max_signal > 0.9:
            combined = max(combined, max_signal * 0.85)

        return round(min(combined, 1.0), 4)

    def _get_verdict(self, score: float) -> str:
        if score >= self.config.high_similarity_threshold:
            return "HIGH_SIMILARITY"
        elif score >= self.config.medium_similarity_threshold:
            return "MEDIUM_SIMILARITY"
        elif score >= self.config.low_similarity_threshold:
            return "LOW_SIMILARITY"
        else:
            return "ORIGINAL"
