"""
Text Fingerprinter
------------------
Implements shingling + MinHash for fast approximate document similarity.
Uses Locality-Sensitive Hashing (LSH) for scalable corpus search.
"""

import hashlib
import logging
import struct
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

# Large prime for universal hashing
_LARGE_PRIME = (1 << 61) - 1
_MAX_HASH = (1 << 32) - 1


@dataclass
class Fingerprint:
    """MinHash fingerprint of a document."""
    minhash_signature: np.ndarray    # shape: (num_perm,)
    shingles: frozenset              # raw shingle set
    shingle_count: int
    num_permutations: int


class TextFingerprinter:
    """
    Shingling + MinHash fingerprinting for document similarity.

    Algorithm:
    1. Convert token list to k-shingles (overlapping k-word windows)
    2. Hash each shingle to a 32-bit integer
    3. Apply num_perm random hash functions: h(x) = (a*x + b) mod p
    4. MinHash signature = [min(h_i(shingle)) for each hash fn i]
    5. Jaccard similarity ≈ fraction of identical MinHash values

    This gives an unbiased estimator of Jaccard similarity with
    standard error ≈ 1/sqrt(num_perm).
    With num_perm=256: std_err ≈ 0.0625 (6.25% error margin)
    """

    def __init__(self, shingle_size: int = 5, num_perm: int = 256, seed: int = 42):
        self.shingle_size = shingle_size
        self.num_perm = num_perm
        self.seed = seed

        # Generate random hash function parameters
        rng = np.random.RandomState(seed)
        self._hash_a = rng.randint(1, _LARGE_PRIME - 1, num_perm, dtype=np.int64)
        self._hash_b = rng.randint(0, _LARGE_PRIME - 1, num_perm, dtype=np.int64)

        logger.debug(
            "Fingerprinter: shingle_size=%d, num_perm=%d, seed=%d",
            shingle_size, num_perm, seed
        )

    def fingerprint(self, tokens: list[str]) -> Fingerprint:
        """
        Create a MinHash fingerprint from a token list.

        Args:
            tokens: Preprocessed, cleaned tokens (no stopwords).

        Returns:
            Fingerprint object with MinHash signature and raw shingles.
        """
        shingles = self._build_shingles(tokens)

        if not shingles:
            return Fingerprint(
                minhash_signature=np.full(self.num_perm, _MAX_HASH, dtype=np.int64),
                shingles=frozenset(),
                shingle_count=0,
                num_permutations=self.num_perm
            )

        hashed = np.array([self._hash_shingle(s) for s in shingles], dtype=np.int64)
        signature = self._compute_minhash(hashed)

        return Fingerprint(
            minhash_signature=signature,
            shingles=frozenset(shingles),
            shingle_count=len(shingles),
            num_permutations=self.num_perm
        )

    def jaccard_similarity(self, fp1: Fingerprint, fp2: Fingerprint) -> float:
        """
        Estimate Jaccard similarity between two fingerprints.
        Returns value in [0.0, 1.0].
        """
        if fp1.shingle_count == 0 or fp2.shingle_count == 0:
            return 0.0
        matches = np.sum(fp1.minhash_signature == fp2.minhash_signature)
        return float(matches) / self.num_perm

    def exact_jaccard(self, fp1: Fingerprint, fp2: Fingerprint) -> float:
        """
        Exact Jaccard similarity using raw shingle sets.
        More accurate but slower — use for verification on small docs.
        """
        if not fp1.shingles or not fp2.shingles:
            return 0.0
        intersection = len(fp1.shingles & fp2.shingles)
        union = len(fp1.shingles | fp2.shingles)
        return intersection / union if union > 0 else 0.0

    def _build_shingles(self, tokens: list[str]) -> list[str]:
        """Create overlapping k-word shingles from token list."""
        k = self.shingle_size
        if len(tokens) < k:
            # Fall back to smaller shingles for short texts
            k = max(1, len(tokens) // 2)
        return [" ".join(tokens[i:i+k]) for i in range(len(tokens) - k + 1)]

    def _hash_shingle(self, shingle: str) -> int:
        """Hash a shingle string to a 32-bit unsigned integer."""
        h = hashlib.md5(shingle.encode("utf-8")).digest()
        return struct.unpack("<I", h[:4])[0]  # little-endian uint32

    def _compute_minhash(self, hashed_shingles: np.ndarray) -> np.ndarray:
        """
        Apply all hash functions and take the minimum for each.
        h_i(x) = (a_i * x + b_i) mod p  — universal hashing family.
        """
        # hashed_shingles: (S,)
        # _hash_a, _hash_b: (num_perm,)
        # We want: for each perm i, min over all shingles of h_i(shingle)
        # Vectorized: broadcast to (num_perm, S)
        s = hashed_shingles[np.newaxis, :]  # (1, S)
        a = self._hash_a[:, np.newaxis]     # (num_perm, 1)
        b = self._hash_b[:, np.newaxis]     # (num_perm, 1)

        hashed = (a * s + b) % _LARGE_PRIME  # (num_perm, S)
        return hashed.min(axis=1)             # (num_perm,)


class LSHIndex:
    """
    Locality-Sensitive Hashing index for fast corpus search.

    Bands the MinHash signature into b bands of r rows each.
    Two documents are candidate matches if they agree in ANY band.
    Probability of detection = 1 - (1 - s^r)^b where s = Jaccard sim.

    Tune bands/rows for desired precision/recall tradeoff:
    - More bands → higher recall (find more near-duplicates)
    - Fewer bands → higher precision (fewer false positives)
    """

    def __init__(self, num_perm: int = 256, bands: int = 32):
        assert num_perm % bands == 0, "num_perm must be divisible by bands"
        self.num_perm = num_perm
        self.bands = bands
        self.rows = num_perm // bands
        self._buckets: dict[tuple, list[str]] = {}
        self._fingerprints: dict[str, Fingerprint] = {}
        logger.info("LSHIndex: %d bands × %d rows (threshold ≈ %.2f)",
                    bands, self.rows, (1/bands)**(1/self.rows))

    def add(self, doc_id: str, fingerprint: Fingerprint) -> None:
        """Index a document fingerprint."""
        self._fingerprints[doc_id] = fingerprint
        for band_idx, band_hash in enumerate(self._band_hashes(fingerprint)):
            bucket_key = (band_idx, band_hash)
            self._buckets.setdefault(bucket_key, []).append(doc_id)

    def query(self, fingerprint: Fingerprint, top_k: int = 10) -> list[tuple[str, float]]:
        """
        Find candidate similar documents.
        Returns list of (doc_id, estimated_jaccard) sorted by similarity.
        """
        candidates: set[str] = set()
        for band_idx, band_hash in enumerate(self._band_hashes(fingerprint)):
            bucket_key = (band_idx, band_hash)
            for doc_id in self._buckets.get(bucket_key, []):
                candidates.add(doc_id)

        results = []
        fingerprinter = TextFingerprinter(num_perm=self.num_perm)
        for doc_id in candidates:
            ref_fp = self._fingerprints[doc_id]
            score = fingerprinter.jaccard_similarity(fingerprint, ref_fp)
            results.append((doc_id, score))

        results.sort(key=lambda x: x[1], reverse=True)
        return results[:top_k]

    def _band_hashes(self, fingerprint: Fingerprint) -> list[int]:
        """Split signature into bands and hash each band."""
        sig = fingerprint.minhash_signature
        hashes = []
        for i in range(self.bands):
            band = sig[i * self.rows:(i + 1) * self.rows]
            band_bytes = band.tobytes()
            h = hashlib.md5(band_bytes).hexdigest()
            hashes.append(h)
        return hashes

    def __len__(self) -> int:
        return len(self._fingerprints)
