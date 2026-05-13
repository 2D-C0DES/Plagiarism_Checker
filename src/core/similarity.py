"""
Similarity Engine
-----------------
Computes multi-dimensional similarity scores between processed texts.

Strategies:
1. TF-IDF Cosine Similarity    — standard IR-based semantic similarity
2. N-gram Overlap (char+word)  — catches verbatim / near-verbatim copying
3. Sentence-level Similarity   — finds paraphrased sentences
4. Semantic Embeddings         — deep language model similarity (optional)
"""

import logging
import math
from collections import Counter
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.core.preprocessor import ProcessedText
from src.models.result import SimilarityScore

logger = logging.getLogger(__name__)


class SimilarityEngine:
    """
    Orchestrates multiple similarity measurement strategies.

    The semantic_score combines TF-IDF cosine and (optionally) sentence
    transformer embeddings. The ngram_score uses both character and word
    n-gram overlap with ROUGE-inspired metrics.
    """

    def __init__(
        self,
        enable_semantic: bool = True,
        enable_paraphrase: bool = True,
        embedding_model: str = "all-MiniLM-L6-v2"
    ):
        self.enable_semantic = enable_semantic
        self.enable_paraphrase = enable_paraphrase
        self.embedding_model = embedding_model
        self._vectorizer = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True
        )
        self._sentence_model = None  # Lazy loaded

        if enable_paraphrase:
            self._load_sentence_model()

    def _load_sentence_model(self):
        """Lazy-load sentence transformer model."""
        try:
            from sentence_transformers import SentenceTransformer
            self._sentence_model = SentenceTransformer(self.embedding_model)
            logger.info("Sentence transformer loaded: %s", self.embedding_model)
        except ImportError:
            logger.warning(
                "sentence-transformers not installed. "
                "Paraphrase detection disabled. Install with: "
                "pip install sentence-transformers"
            )
            self.enable_paraphrase = False
        except Exception as e:
            logger.warning("Could not load sentence model: %s", e)
            self.enable_paraphrase = False

    def analyze(
        self,
        src: ProcessedText,
        ref: ProcessedText
    ) -> SimilarityScore:
        """
        Run all similarity algorithms and return aggregated scores.
        """
        # TF-IDF Cosine
        tfidf_score = self._tfidf_cosine(src, ref)

        # N-gram Overlap
        char_ngram_score = self._char_ngram_overlap(src, ref)
        word_ngram_score = self._word_ngram_overlap(src, ref)
        ngram_score = 0.4 * char_ngram_score + 0.6 * word_ngram_score

        # Sentence-level embeddings
        embedding_score = 0.0
        if self.enable_paraphrase and self._sentence_model:
            embedding_score = self._sentence_embedding_similarity(src, ref)

        # Semantic = TF-IDF + embeddings (if available)
        if self.enable_paraphrase and embedding_score > 0:
            semantic_score = 0.5 * tfidf_score + 0.5 * embedding_score
        else:
            semantic_score = tfidf_score

        # Levenshtein-based edit similarity on short texts
        edit_score = self._edit_similarity(src.cleaned, ref.cleaned)

        return SimilarityScore(
            tfidf_cosine=round(tfidf_score, 4),
            char_ngram_overlap=round(char_ngram_score, 4),
            word_ngram_overlap=round(word_ngram_score, 4),
            ngram_score=round(ngram_score, 4),
            embedding_score=round(embedding_score, 4),
            semantic_score=round(semantic_score, 4),
            edit_similarity=round(edit_score, 4),
        )

    def _tfidf_cosine(self, src: ProcessedText, ref: ProcessedText) -> float:
        """TF-IDF cosine similarity between normalized token strings."""
        src_str = " ".join(src.normalized_tokens)
        ref_str = " ".join(ref.normalized_tokens)

        if not src_str.strip() or not ref_str.strip():
            return 0.0

        try:
            tfidf_matrix = self._vectorizer.fit_transform([src_str, ref_str])
            score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
            return float(score)
        except Exception as e:
            logger.debug("TF-IDF error: %s", e)
            return 0.0

    def _char_ngram_overlap(self, src: ProcessedText, ref: ProcessedText) -> float:
        """
        Character n-gram overlap using Dice coefficient.
        Dice(A, B) = 2 * |A ∩ B| / (|A| + |B|)
        """
        scores = []
        for n in src.char_ngrams:
            src_ngrams = Counter(src.char_ngrams[n])
            ref_ngrams = Counter(ref.char_ngrams[n])
            if not src_ngrams or not ref_ngrams:
                continue
            intersection = sum((src_ngrams & ref_ngrams).values())
            total = sum(src_ngrams.values()) + sum(ref_ngrams.values())
            dice = (2 * intersection) / total if total > 0 else 0.0
            scores.append(dice)
        return float(np.mean(scores)) if scores else 0.0

    def _word_ngram_overlap(self, src: ProcessedText, ref: ProcessedText) -> float:
        """
        ROUGE-inspired word n-gram overlap.
        Uses F1 of precision and recall over n-gram bags.
        """
        scores = []
        for n in src.word_ngrams:
            src_ngrams = Counter(src.word_ngrams[n])
            ref_ngrams = Counter(ref.word_ngrams[n])
            if not src_ngrams or not ref_ngrams:
                continue
            clipped = sum((src_ngrams & ref_ngrams).values())
            precision = clipped / sum(src_ngrams.values()) if src_ngrams else 0.0
            recall = clipped / sum(ref_ngrams.values()) if ref_ngrams else 0.0
            f1 = (2 * precision * recall / (precision + recall)
                  if (precision + recall) > 0 else 0.0)
            scores.append(f1)
        return float(np.mean(scores)) if scores else 0.0

    def _sentence_embedding_similarity(
        self,
        src: ProcessedText,
        ref: ProcessedText,
        top_k_pairs: int = 20
    ) -> float:
        """
        Sentence-level semantic similarity using transformer embeddings.

        Encodes all sentences from both documents, then computes pairwise
        cosine similarity. Returns the average of the top-k matched pairs
        (soft alignment — finds the best semantic matches regardless of order).
        """
        src_sents = [s for s in src.sentences if len(s.split()) > 4]
        ref_sents = [s for s in ref.sentences if len(s.split()) > 4]

        if not src_sents or not ref_sents:
            return 0.0

        try:
            # Cap at 100 sentences each for performance
            src_sents = src_sents[:100]
            ref_sents = ref_sents[:100]

            src_emb = self._sentence_model.encode(src_sents, convert_to_numpy=True)
            ref_emb = self._sentence_model.encode(ref_sents, convert_to_numpy=True)

            sim_matrix = cosine_similarity(src_emb, ref_emb)  # (S, R)

            # For each source sentence, find best matching ref sentence
            best_matches = sim_matrix.max(axis=1)             # (S,)

            # Weight by sentence length (longer sentences carry more signal)
            lengths = np.array([len(s.split()) for s in src_sents], dtype=float)
            weights = lengths / lengths.sum()
            weighted_score = float(np.dot(best_matches, weights))

            return min(weighted_score, 1.0)

        except Exception as e:
            logger.warning("Embedding similarity failed: %s", e)
            return 0.0

    def _edit_similarity(self, s1: str, s2: str, max_chars: int = 2000) -> float:
        """
        Normalized edit (Levenshtein) similarity for short texts.
        Truncated to max_chars for performance. Returns 0.0 for long texts.
        """
        s1 = s1[:max_chars]
        s2 = s2[:max_chars]

        if not s1 or not s2:
            return 0.0
        if len(s1) > 500 or len(s2) > 500:
            # Too expensive for long texts — skip
            return 0.0

        # DP Levenshtein
        m, n = len(s1), len(s2)
        dp = list(range(n + 1))
        for i in range(1, m + 1):
            prev = dp[:]
            dp[0] = i
            for j in range(1, n + 1):
                cost = 0 if s1[i-1] == s2[j-1] else 1
                dp[j] = min(dp[j] + 1, dp[j-1] + 1, prev[j-1] + cost)
        distance = dp[n]
        max_len = max(m, n)
        return 1.0 - distance / max_len if max_len > 0 else 1.0
