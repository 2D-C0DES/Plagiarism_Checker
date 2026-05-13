"""
Text Preprocessor
-----------------
Handles cleaning, normalization, tokenization, and linguistic analysis
of input text before detection algorithms are applied.

NLTK-free implementation — uses only the Python standard library + regex.
Sentence splitting, stopword removal, and a lightweight suffix-stripping
stemmer are all built in. No network downloads required.
"""

import re
import unicodedata
import logging
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Built-in English stopwords (no external download needed)
# ---------------------------------------------------------------------------
_STOPWORDS = frozenset("""
a about above after again against all am an and any are aren't as at
be because been before being below between both but by can't cannot
could couldn't did didn't do does doesn't doing don't down during
each few for from further get got had hadn't has hasn't have haven't
having he he'd he'll he's her here here's hers herself him himself his
how how's i i'd i'll i'm i've if in into is isn't it it's its itself
let's me more most mustn't my myself no nor not of off on once only
or other ought our ours ourselves out over own same shan't she she'd
she'll she's should shouldn't so some such than that that's the their
theirs them themselves then there there's these they they'd they'll
they're they've this those through to too under until up very was
wasn't we we'd we'll we're we've were weren't what what's when when's
where where's which while who who's whom why why's will with won't
would wouldn't you you'd you'll you're you've your yours yourself
yourselves
""".split())

# ---------------------------------------------------------------------------
# Lightweight suffix stemmer (no NLTK needed)
# ---------------------------------------------------------------------------
class _SimpleStemmer:
    _suffixes = [
        ("ational", "ate"), ("tional", "tion"), ("encing", "ence"),
        ("ancing", "ance"), ("izing", "ize"), ("ising", "ise"),
        ("ized", "ize"), ("ised", "ise"), ("fulness", "ful"),
        ("ousness", "ous"), ("iveness", "ive"), ("ization", "ize"),
        ("isation", "ise"), ("nesses", ""), ("ments", ""), ("ment", ""),
        ("ings", ""), ("ing", ""), ("tions", "te"), ("tion", "te"),
        ("ness", ""), ("less", ""), ("ful", ""), ("ous", ""),
        ("ive", ""), ("ers", ""), ("est", ""), ("er", ""),
        ("ed", ""), ("es", ""), ("s", ""),
    ]
    def stem(self, word: str) -> str:
        if len(word) <= 3:
            return word
        for suffix, replacement in self._suffixes:
            if word.endswith(suffix) and len(word) - len(suffix) >= 3:
                return word[: len(word) - len(suffix)] + replacement
        return word

_stemmer = _SimpleStemmer()

# ---------------------------------------------------------------------------
# Regex patterns
# ---------------------------------------------------------------------------
_SENT_RE      = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')
_HTML_RE      = re.compile(r"<[^>]+>")
_URL_RE       = re.compile(r"https?://\S+|www\.\S+")
_EMAIL_RE     = re.compile(r"\S+@\S+\.\S+")
_CITE_RE      = re.compile(r"\[[\d,\s\-]+\]|\([\w\s,]+,\s*\d{4}\)")
_WS_RE        = re.compile(r"\s+")
_TOKEN_RE     = re.compile(r"[a-zA-Z]{2,}")


@dataclass
class ProcessedText:
    original: str
    cleaned: str
    tokens: list[str]
    tokens_with_stops: list[str]
    sentences: list[str]
    stemmed_tokens: list[str]
    lemmatized_tokens: list[str]
    normalized_tokens: list[str]
    char_ngrams: dict = field(default_factory=dict)
    word_ngrams: dict = field(default_factory=dict)


class TextPreprocessor:
    """Multi-stage text preprocessing pipeline (NLTK-free)."""

    def __init__(self, char_ngram_sizes=(3, 4, 5), word_ngram_sizes=(2, 3)):
        self.char_ngram_sizes = char_ngram_sizes
        self.word_ngram_sizes = word_ngram_sizes

    def process(self, text: str) -> ProcessedText:
        if not text or not text.strip():
            return self._empty(text)

        cleaned = self._clean(text)
        sentences = [s.strip() for s in _SENT_RE.split(cleaned) if s.strip()]
        if not sentences:
            sentences = [cleaned]

        raw_tokens = [t.lower() for t in _TOKEN_RE.findall(cleaned)]
        tokens_with_stops = raw_tokens
        tokens = [t for t in raw_tokens if t not in _STOPWORDS]
        stemmed = [_stemmer.stem(t) for t in tokens]
        normalized = [t for t in stemmed if t.isalpha() and len(t) > 1]

        char_ngrams = {n: self._char_ngrams(cleaned.lower(), n)
                       for n in self.char_ngram_sizes}
        word_ngrams = {n: self._word_ngrams(normalized, n)
                       for n in self.word_ngram_sizes}

        return ProcessedText(
            original=text, cleaned=cleaned,
            tokens=tokens, tokens_with_stops=tokens_with_stops,
            sentences=sentences, stemmed_tokens=stemmed,
            lemmatized_tokens=stemmed, normalized_tokens=normalized,
            char_ngrams=char_ngrams, word_ngrams=word_ngrams,
        )

    def _clean(self, text: str) -> str:
        text = unicodedata.normalize("NFC", text)
        text = _HTML_RE.sub(" ", text)
        text = _URL_RE.sub(" ", text)
        text = _EMAIL_RE.sub(" ", text)
        text = _CITE_RE.sub(" ", text)
        return _WS_RE.sub(" ", text).strip()

    def _char_ngrams(self, text: str, n: int) -> list:
        t = text.replace(" ", "")
        return [t[i:i+n] for i in range(len(t) - n + 1)]

    def _word_ngrams(self, tokens: list, n: int) -> list:
        return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

    def _empty(self, text: str) -> ProcessedText:
        return ProcessedText(
            original=text, cleaned="", tokens=[], tokens_with_stops=[],
            sentences=[], stemmed_tokens=[], lemmatized_tokens=[],
            normalized_tokens=[], char_ngrams={}, word_ngrams={}
        )

    def get_sentence_tokens(self, text: str) -> list:
        sentences = [s.strip() for s in _SENT_RE.split(text) if s.strip()]
        return [
            [t.lower() for t in _TOKEN_RE.findall(s)
             if t.lower() not in _STOPWORDS]
            for s in sentences
        ]
