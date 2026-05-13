"""
Result Data Models
------------------
Dataclasses representing all output structures from the plagiarism detector.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


@dataclass
class SimilarityScore:
    """Breakdown of similarity scores from different algorithms."""
    tfidf_cosine: float        # TF-IDF cosine similarity [0, 1]
    char_ngram_overlap: float  # Character n-gram Dice coefficient [0, 1]
    word_ngram_overlap: float  # Word n-gram ROUGE-F1 [0, 1]
    ngram_score: float         # Combined n-gram score [0, 1]
    embedding_score: float     # Sentence transformer score [0, 1]
    semantic_score: float      # Combined semantic score [0, 1]
    edit_similarity: float     # Normalized Levenshtein similarity [0, 1]


@dataclass
class MatchResult:
    """A specific matching passage found between source and reference."""
    source_start_word: int       # Token index in source
    source_end_word: int
    reference_start_word: int    # Token index in reference
    reference_end_word: int
    source_length: int           # Number of matched words (source side)
    reference_length: int        # Number of matched words (reference side)
    source_snippet: str          # Matched text from source
    reference_snippet: str       # Matched text from reference
    source_context: str          # Surrounding context from source
    reference_context: str       # Surrounding context from reference
    match_similarity: float      # Local similarity for this match [0, 1]


@dataclass
class DetectionResult:
    """Complete plagiarism detection result between two documents."""
    source_name: str
    reference_name: str

    # Scores
    overall_score: float           # Weighted aggregate [0, 1]
    verdict: str                   # ORIGINAL / LOW / MEDIUM / HIGH_SIMILARITY

    fingerprint_score: float       # MinHash Jaccard estimate
    similarity_scores: SimilarityScore

    # Match details
    matches: list[MatchResult]

    # Document stats
    source_word_count: int
    reference_word_count: int
    matched_word_count: int

    # Metadata
    processing_time_seconds: float
    timestamp: datetime = field(default_factory=datetime.now)

    @property
    def plagiarism_percentage(self) -> float:
        """Percentage of source words found in matched passages."""
        if self.source_word_count == 0:
            return 0.0
        return round(
            min(self.matched_word_count / self.source_word_count * 100, 100.0), 2
        )

    @property
    def overall_percentage(self) -> float:
        return round(self.overall_score * 100, 2)

    @property
    def is_plagiarized(self) -> bool:
        return self.verdict in ("MEDIUM_SIMILARITY", "HIGH_SIMILARITY")

    def summary(self) -> dict:
        """Return a JSON-serializable summary dict."""
        return {
            "source": self.source_name,
            "reference": self.reference_name,
            "overall_score": self.overall_score,
            "overall_percentage": self.overall_percentage,
            "verdict": self.verdict,
            "is_plagiarized": self.is_plagiarized,
            "plagiarism_percentage": self.plagiarism_percentage,
            "match_count": len(self.matches),
            "source_words": self.source_word_count,
            "reference_words": self.reference_word_count,
            "matched_words": self.matched_word_count,
            "scores": {
                "fingerprint": self.fingerprint_score,
                "tfidf_cosine": self.similarity_scores.tfidf_cosine,
                "ngram": self.similarity_scores.ngram_score,
                "semantic": self.similarity_scores.semantic_score,
                "embedding": self.similarity_scores.embedding_score,
            },
            "processing_time_s": round(self.processing_time_seconds, 3),
            "timestamp": self.timestamp.isoformat(),
        }
