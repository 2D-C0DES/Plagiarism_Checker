"""
Document Matcher
----------------
Locates specific matching passages between source and reference texts.
Uses a sliding-window approach with multiple granularities.
"""

import logging
import re
from dataclasses import dataclass
from typing import Optional

from src.core.preprocessor import ProcessedText
from src.models.result import MatchResult

logger = logging.getLogger(__name__)


class DocumentMatcher:
    """
    Finds specific matching segments between two documents.

    Algorithm:
    1. Build a hash map of all reference n-grams → character positions
    2. Slide a window over source text
    3. Look up each source window in the reference hash map
    4. Extend matches greedily (longest common substring style)
    5. Merge overlapping/adjacent match regions
    6. Extract context windows for display
    """

    def __init__(
        self,
        min_match_length: int = 8,    # minimum words to qualify as a match
        context_window: int = 50,     # context words around each match
        merge_gap: int = 15           # merge matches within this word gap
    ):
        self.min_match_length = min_match_length
        self.context_window = context_window
        self.merge_gap = merge_gap

    def find_matches(
        self,
        source_text: str,
        reference_text: str,
        src_processed: ProcessedText,
        ref_processed: ProcessedText
    ) -> list[MatchResult]:
        """
        Find all matching passages between source and reference.

        Returns list of MatchResult objects, each representing a
        distinct matching region with position info and context.
        """
        if not src_processed.tokens or not ref_processed.tokens:
            return []

        src_tokens = src_processed.tokens_with_stops
        ref_tokens = ref_processed.tokens_with_stops

        if len(src_tokens) < self.min_match_length:
            return []

        # Build reference n-gram index
        ref_index = self._build_index(ref_tokens, ngram_size=self.min_match_length)

        # Find seed matches
        seeds = self._find_seed_matches(src_tokens, ref_index)

        # Extend seeds to longest matches
        extended = self._extend_matches(src_tokens, ref_tokens, seeds)

        # Merge overlapping matches
        merged = self._merge_matches(extended)

        # Convert to MatchResult objects with context
        results = []
        for src_start, src_end, ref_start, ref_end in merged:
            match = self._build_match_result(
                source_text, reference_text,
                src_tokens, ref_tokens,
                src_start, src_end,
                ref_start, ref_end
            )
            if match:
                results.append(match)

        # Sort by source position
        results.sort(key=lambda m: m.source_start_word)
        logger.debug("Found %d matching segments", len(results))
        return results

    def _build_index(
        self, tokens: list[str], ngram_size: int
    ) -> dict[tuple, list[int]]:
        """
        Build a hash map: ngram_tuple → list of starting positions.
        """
        index: dict[tuple, list[int]] = {}
        for i in range(len(tokens) - ngram_size + 1):
            ngram = tuple(tokens[i:i + ngram_size])
            index.setdefault(ngram, []).append(i)
        return index

    def _find_seed_matches(
        self,
        src_tokens: list[str],
        ref_index: dict[tuple, list[int]]
    ) -> list[tuple[int, int]]:
        """
        Find (src_pos, ref_pos) pairs where an ngram appears in both texts.
        """
        seeds = []
        n = self.min_match_length
        seen = set()
        for i in range(len(src_tokens) - n + 1):
            ngram = tuple(src_tokens[i:i + n])
            if ngram in ref_index:
                for ref_pos in ref_index[ngram]:
                    key = (i, ref_pos)
                    if key not in seen:
                        seeds.append(key)
                        seen.add(key)
        return seeds

    def _extend_matches(
        self,
        src_tokens: list[str],
        ref_tokens: list[str],
        seeds: list[tuple[int, int]]
    ) -> list[tuple[int, int, int, int]]:
        """
        Extend each seed match as far as possible in both directions.
        Returns (src_start, src_end, ref_start, ref_end) tuples.
        """
        extended = []
        n = self.min_match_length

        for src_seed, ref_seed in seeds:
            src_start = src_seed
            ref_start = ref_seed
            src_end = src_seed + n
            ref_end = ref_seed + n

            # Extend right
            while (src_end < len(src_tokens)
                   and ref_end < len(ref_tokens)
                   and src_tokens[src_end] == ref_tokens[ref_end]):
                src_end += 1
                ref_end += 1

            # Extend left
            while (src_start > 0
                   and ref_start > 0
                   and src_tokens[src_start - 1] == ref_tokens[ref_start - 1]):
                src_start -= 1
                ref_start -= 1

            length = src_end - src_start
            if length >= self.min_match_length:
                extended.append((src_start, src_end, ref_start, ref_end))

        return extended

    def _merge_matches(
        self, matches: list[tuple[int, int, int, int]]
    ) -> list[tuple[int, int, int, int]]:
        """
        Remove duplicates and merge overlapping/adjacent matches.
        """
        if not matches:
            return []

        # Deduplicate
        unique = list(set(matches))
        # Sort by source start
        unique.sort(key=lambda m: m[0])

        merged = [unique[0]]
        for curr in unique[1:]:
            prev = merged[-1]
            # Check overlap or near-adjacency in source
            if curr[0] <= prev[1] + self.merge_gap:
                # Merge: take union
                merged[-1] = (
                    min(prev[0], curr[0]),
                    max(prev[1], curr[1]),
                    min(prev[2], curr[2]),
                    max(prev[3], curr[3])
                )
            else:
                merged.append(curr)

        return merged

    def _build_match_result(
        self,
        source_text: str,
        reference_text: str,
        src_tokens: list[str],
        ref_tokens: list[str],
        src_start: int,
        src_end: int,
        ref_start: int,
        ref_end: int
    ) -> Optional[MatchResult]:
        """
        Build a MatchResult with character offsets and context snippets.
        """
        src_matched_tokens = src_tokens[src_start:src_end]
        ref_matched_tokens = ref_tokens[ref_start:ref_end]

        if not src_matched_tokens:
            return None

        # Get context tokens
        ctx_src_start = max(0, src_start - self.context_window)
        ctx_src_end = min(len(src_tokens), src_end + self.context_window)
        ctx_ref_start = max(0, ref_start - self.context_window)
        ctx_ref_end = min(len(ref_tokens), ref_end + self.context_window)

        src_context = " ".join(src_tokens[ctx_src_start:ctx_src_end])
        ref_context = " ".join(ref_tokens[ctx_ref_start:ctx_ref_end])

        # Matched text snippets (joined tokens)
        src_snippet = " ".join(src_matched_tokens)
        ref_snippet = " ".join(ref_matched_tokens)

        # Token-level similarity for this match
        match_similarity = self._token_overlap(src_matched_tokens, ref_matched_tokens)

        return MatchResult(
            source_start_word=src_start,
            source_end_word=src_end,
            reference_start_word=ref_start,
            reference_end_word=ref_end,
            source_length=src_end - src_start,
            reference_length=ref_end - ref_start,
            source_snippet=src_snippet,
            reference_snippet=ref_snippet,
            source_context=src_context,
            reference_context=ref_context,
            match_similarity=round(match_similarity, 4),
        )

    def _token_overlap(self, tokens_a: list[str], tokens_b: list[str]) -> float:
        """Simple token overlap (Jaccard) between two token lists."""
        set_a = set(tokens_a)
        set_b = set(tokens_b)
        if not set_a or not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)
