# 🔍 Plagiarism Detector

A production-grade, multi-strategy plagiarism detection system built in Python. Combines **MinHash fingerprinting**, **TF-IDF cosine similarity**, **character/word n-gram overlap**, and optional **deep semantic embeddings** to deliver highly accurate detection of verbatim copying, near-verbatim paraphrasing, and structural plagiarism.

---

## 📋 Table of Contents

1. [Features](#-features)
2. [Architecture Overview](#-architecture-overview)
3. [Project Structure](#-project-structure)
4. [Detection Pipeline — Deep Dive](#-detection-pipeline--deep-dive)
   - [Stage 1: Text Preprocessing](#stage-1-text-preprocessing)
   - [Stage 2: Fingerprinting (MinHash + LSH)](#stage-2-fingerprinting-minhash--lsh)
   - [Stage 3: Similarity Analysis](#stage-3-similarity-analysis)
   - [Stage 4: Match Localization](#stage-4-match-localization)
   - [Stage 5: Score Aggregation](#stage-5-score-aggregation)
5. [Installation — Windows Step-by-Step](#-installation--windows-step-by-step)
6. [Usage](#-usage)
   - [Python API](#python-api)
   - [Command-Line Interface](#command-line-interface-cli)
   - [REST API Server](#rest-api-server)
7. [Running Tests](#-running-tests)
8. [Configuration Reference](#-configuration-reference)
9. [Output Formats](#-output-formats)
10. [Thresholds and Verdicts](#-thresholds-and-verdicts)
11. [Performance Notes](#-performance-notes)
12. [Troubleshooting](#-troubleshooting)

---

## ✨ Features

| Feature | Description |
|---|---|
| **MinHash Fingerprinting** | Fast approximate Jaccard similarity via shingling + MinHash |
| **LSH Index** | Locality-Sensitive Hashing for scalable corpus search |
| **TF-IDF Cosine** | Term-frequency weighted document similarity |
| **N-gram Overlap** | ROUGE-inspired character (3,4,5-gram) and word (2,3-gram) overlap |
| **Semantic Embeddings** | Sentence-transformer model for deep paraphrase detection (optional) |
| **Passage Localization** | Identifies exact matching passages with word-level positions |
| **Corpus Search** | Compare one document against hundreds of reference documents |
| **REST API** | FastAPI server with Swagger UI |
| **CLI** | Full-featured command-line tool |
| **HTML Reports** | Visual reports with highlighted matching passages |
| **JSON Reports** | Machine-readable output for integration |

---

## 🏗 Architecture Overview

```
┌─────────────────────────────────────────────────────────────────┐
│                     User Interface Layer                        │
│  ┌──────────────┐  ┌──────────────────┐  ┌──────────────────┐  │
│  │   Python API │  │   CLI (cli.py)   │  │  REST API        │  │
│  │  (detector)  │  │  compare /       │  │  FastAPI /docs   │  │
│  └──────┬───────┘  │  corpus-check /  │  │  POST /detect    │  │
│         │          │  serve           │  └────────┬─────────┘  │
│         └──────────┴──────────────────┴───────────┘            │
│                            │                                    │
│                            ▼                                    │
│         ┌──────────────────────────────────────┐               │
│         │         PlagiarismDetector            │               │
│         │         (src/core/detector.py)        │               │
│         │                                       │               │
│         │  config: DetectorConfig               │               │
│         │  detect(src, ref) → DetectionResult   │               │
│         │  detect_against_corpus() → [Results]  │               │
│         └──────────────┬────────────────────────┘               │
│                        │ orchestrates                           │
└────────────────────────┼───────────────────────────────────────┘
                         │
         ┌───────────────┼───────────────────────┐
         │               │                       │
         ▼               ▼                       ▼
┌────────────────┐ ┌──────────────────┐ ┌──────────────────────┐
│ TextPreprocessor│ │ TextFingerprinter│ │   SimilarityEngine   │
│ preprocessor.py│ │ fingerprinter.py │ │   similarity.py      │
│                │ │                  │ │                      │
│ • Unicode norm │ │ • k-shingling    │ │ • TF-IDF cosine      │
│ • HTML strip   │ │ • MinHash (256   │ │ • Char n-gram (Dice) │
│ • URL remove   │ │   permutations)  │ │ • Word n-gram ROUGE  │
│ • Tokenize     │ │ • LSHIndex       │ │ • Sentence embeddings│
│ • Stopwords    │ │ • Jaccard est.   │ │ • Edit similarity    │
│ • Stem/Lemma   │ │ • Exact Jaccard  │ │                      │
│ • Char n-grams │ │                  │ │ → SimilarityScore    │
│ • Word n-grams │ │ → Fingerprint    │ │                      │
└────────┬───────┘ └────────┬─────────┘ └──────────┬───────────┘
         │                  │                       │
         └──────────────────┼───────────────────────┘
                            │
                            ▼
               ┌─────────────────────────┐
               │    DocumentMatcher      │
               │    matcher.py           │
               │                         │
               │ • Build reference index │
               │ • Find seed matches     │
               │ • Extend greedily       │
               │ • Merge overlapping     │
               │ • Extract context       │
               │                         │
               │ → [MatchResult, ...]    │
               └───────────┬─────────────┘
                           │
                           ▼
              ┌────────────────────────────┐
              │      DetectionResult       │
              │      models/result.py      │
              │                            │
              │  overall_score: float      │
              │  verdict: str              │
              │  fingerprint_score: float  │
              │  similarity_scores: obj    │
              │  matches: [MatchResult]    │
              │  plagiarism_percentage     │
              │  processing_time           │
              └───────────┬────────────────┘
                          │
             ┌────────────┴────────────┐
             │                         │
             ▼                         ▼
  ┌──────────────────┐      ┌──────────────────────┐
  │  ReportGenerator │      │    CorpusManager      │
  │  utils/report.py │      │    utils/corpus.py    │
  │                  │      │                       │
  │  generate_text() │      │  add_text()           │
  │  generate_json() │      │  add_file()           │
  │  generate_html() │      │  load_directory()     │
  └──────────────────┘      │  export_json()        │
                            └──────────────────────┘
```

---

## 📁 Project Structure

```
plagiarism_detector/
│
├── cli.py                          # Command-line entry point
├── requirements.txt                # Full dependencies (with ML)
├── requirements-lite.txt           # Lightweight dependencies (no ML)
├── pytest.ini                      # Test configuration
├── .gitignore
│
├── src/                            # Main source package
│   ├── __init__.py
│   │
│   ├── core/                       # Core detection algorithms
│   │   ├── __init__.py
│   │   ├── detector.py             # Main orchestrator (PlagiarismDetector)
│   │   ├── preprocessor.py         # Text cleaning & tokenization
│   │   ├── fingerprinter.py        # MinHash + LSH fingerprinting
│   │   ├── similarity.py           # Multi-strategy similarity engine
│   │   └── matcher.py              # Passage localization
│   │
│   ├── models/                     # Data classes / result structures
│   │   ├── __init__.py
│   │   └── result.py               # DetectionResult, MatchResult, SimilarityScore
│   │
│   ├── utils/                      # Supporting utilities
│   │   ├── __init__.py
│   │   ├── corpus.py               # CorpusManager (document collection)
│   │   └── report.py               # HTML/JSON/text report generation
│   │
│   └── api/                        # FastAPI REST server
│       ├── __init__.py
│       └── app.py                  # API endpoints
│
├── tests/                          # Pytest test suite
│   ├── __init__.py
│   └── test_detector.py            # 30+ unit & integration tests
│
├── data/
│   ├── sample_documents/           # Example input files
│   │   ├── original_essay.txt
│   │   ├── plagiarized_essay.txt
│   │   └── unrelated_reference.txt
│   └── corpus/                     # Place your reference docs here
│
└── reports/                        # Generated reports (auto-created)
```

---

## 🔬 Detection Pipeline — Deep Dive

### Stage 1: Text Preprocessing

**File:** `src/core/preprocessor.py` → `TextPreprocessor`

The preprocessor converts raw text into multiple normalized representations. This is critical because different detection algorithms require different input formats.

**Sub-stages:**

1. **Unicode normalization (NFC)** — Converts characters to canonical form. Prevents trivial evasion via look-alike Unicode characters (e.g., Cyrillic 'а' vs Latin 'a').

2. **HTML stripping** — Removes `<tag>` markup using regex. Handles content pasted from web pages.

3. **URL & email removal** — URLs and emails carry no semantic content and can inflate similarity scores between unrelated documents.

4. **Citation removal** — Academic citations like `[1]`, `[2,3]`, `(Smith, 2020)` are stripped to prevent false negatives when both papers cite the same sources.

5. **Word tokenization** — Uses NLTK's `word_tokenize` (Penn Treebank tokenizer). Preserves contractions correctly (`don't` → `do`, `n't`).

6. **Stopword removal** — Removes 150+ English stopwords (`the`, `is`, `at`, etc.). These words appear in all documents and would inflate similarity scores.

7. **Stemming (Porter)** — Reduces inflected words to their stem (`running`, `runs`, `ran` → `run`). Improves recall for semantically similar passages.

8. **Lemmatization (WordNet)** — More linguistically accurate than stemming. `geese` → `goose`, `better` → `good`.

9. **N-gram extraction:**
   - **Character n-grams** (sizes 3, 4, 5): Overlap the character stream. Resistant to tokenization differences. Detects spelling variations and word-order changes.
   - **Word n-grams** (sizes 2, 3): Phrase-level patterns. A trigram like `machine learning algorithms` is distinctive and hard to paraphrase without detection.

**Output:** `ProcessedText` dataclass with all representations.

---

### Stage 2: Fingerprinting (MinHash + LSH)

**File:** `src/core/fingerprinter.py` → `TextFingerprinter`, `LSHIndex`

**Why fingerprinting?**
Computing exact similarity between all document pairs is O(n²). MinHash enables approximate Jaccard similarity computation in O(n) with controllable error bounds.

**Algorithm — MinHash:**

```
Given document D with tokens [t₁, t₂, ..., tₙ]:

1. Shingling:
   Form overlapping k-word windows:
   shingles = { "t₁ t₂ ... t_k",
                "t₂ t₃ ... t_{k+1}",
                ...,
                "t_{n-k+1} ... tₙ" }
   Default k=5. Each shingle is a small "fingerprint phrase".

2. Hashing shingles:
   Each shingle string → 32-bit integer via MD5[:4]

3. MinHash signature:
   Define num_perm (default=256) universal hash functions:
   h_i(x) = (a_i * x + b_i) mod p    (p = 2^61 - 1, Mersenne prime)
   
   For each hash function i:
   signature[i] = min{ h_i(hash(shingle)) : shingle ∈ shingles }

4. Jaccard estimation:
   Pr[ signature_A[i] == signature_B[i] ] = Jaccard(A, B)
   
   Therefore:
   Jaccard_estimate = count(matching_positions) / num_perm
   
   Standard error ≈ 1/√(num_perm) = 1/√256 ≈ 6.25%
```

**Locality-Sensitive Hashing (LSH) for corpus search:**

```
For b bands of r rows each (b * r = num_perm):

Band hash: hash(signature[i*r : (i+1)*r])  for each band i

Two documents are CANDIDATES if they agree on ≥ 1 band hash.

Probability of being candidates = 1 - (1 - s^r)^b
where s = true Jaccard similarity

Default: b=32 bands, r=8 rows
Threshold (≈50% detection probability) ≈ (1/b)^(1/r) ≈ 0.61

Tune:
  More bands  → lower threshold → find more similar pairs (higher recall)
  Fewer bands → higher threshold → fewer false positives (higher precision)
```

**Complexity:**
- Build fingerprint: O(|tokens| × num_perm) — fully vectorized with NumPy
- LSH query: O(bands) hash lookups — effectively O(1) per document

---

### Stage 3: Similarity Analysis

**File:** `src/core/similarity.py` → `SimilarityEngine`

Three independent algorithms produce scores that are later combined:

#### 3a. TF-IDF Cosine Similarity

Standard information retrieval approach. Builds a vector of TF-IDF (Term Frequency × Inverse Document Frequency) weights for each document, then computes the cosine of the angle between them.

```
TF(t, d) = log(1 + count(t, d))      (sublinear scaling)
IDF(t) = log(N / df(t))               (penalizes common terms)
TF-IDF(t, d) = TF × IDF

cosine_sim(A, B) = (A · B) / (|A| × |B|)
```

Uses 1-gram and 2-gram features (`ngram_range=(1,2)`). Particularly effective at catching near-verbatim copying where word order is preserved.

#### 3b. N-gram Overlap

**Character n-grams (Dice coefficient):**
```
Dice(A, B) = 2 × |ngrams(A) ∩ ngrams(B)| / (|ngrams(A)| + |ngrams(B)|)
```
Character n-grams are language-agnostic and catch morphological variants, typos, and minor reformulations. Computed for sizes 3, 4, and 5.

**Word n-grams (ROUGE-F1):**
```
Precision = clipped_matches / total_source_ngrams
Recall    = clipped_matches / total_reference_ngrams
F1 = 2 × P × R / (P + R)
```
Inspired by ROUGE-N (used for summarization evaluation). Detects phrase-level reuse. Computed for bigrams and trigrams, then averaged.

Combined n-gram score: `0.4 × char_score + 0.6 × word_score`

#### 3c. Sentence Embedding Similarity (Optional)

When `sentence-transformers` is installed, each sentence in both documents is encoded into a 384-dimensional dense vector using the `all-MiniLM-L6-v2` model.

```
For each source sentence sᵢ, find best matching reference sentence:
  best_match[i] = max{ cosine_sim(embed(sᵢ), embed(rⱼ)) : rⱼ ∈ reference }

Weighted average (by sentence length):
  score = Σᵢ ( best_match[i] × len(sᵢ) ) / Σᵢ len(sᵢ)
```

This "soft alignment" approach detects **paraphrased content** that would fool exact n-gram methods. A sentence rewritten in completely different words but with the same meaning will still show high embedding similarity.

---

### Stage 4: Match Localization

**File:** `src/core/matcher.py` → `DocumentMatcher`

Identifies the *specific words* that are plagiarized, not just an aggregate score.

**Algorithm:**

```
1. BUILD REFERENCE INDEX
   For each min_match_length-word window in reference:
     index[window_tuple] = [list of starting positions]

2. FIND SEED MATCHES
   For each window in source:
     If window_tuple ∈ reference_index:
       → Found seed match at (src_pos, ref_pos)

3. EXTEND SEEDS (Greedy Longest Common Substring)
   For each seed (src_start, ref_start):
     Extend RIGHT while tokens match
     Extend LEFT while tokens match
     Keep if length ≥ min_match_length (default=8 words)

4. MERGE OVERLAPPING MATCHES
   Sort by source position.
   Merge any pair with gap < merge_gap (default=15 words).
   This coalesces fragmented matches in dense plagiarism regions.

5. EXTRACT CONTEXT
   For each match: grab ±50 words of surrounding context.
   Provides readable snippets for human review.
```

**Output:** List of `MatchResult` objects with:
- Exact word positions in both documents
- Matched text snippets
- Surrounding context
- Local similarity score for the match

---

### Stage 5: Score Aggregation

**File:** `src/core/detector.py` → `PlagiarismDetector._aggregate_score()`

```
overall = (0.40 × fingerprint_score)
        + (0.35 × semantic_score)
        + (0.25 × ngram_score)

# Boost: if any single signal is very high, prevent underestimation
max_signal = max(fingerprint, semantic, ngram)
if max_signal > 0.90:
    overall = max(overall, max_signal × 0.85)

overall = clamp(overall, 0.0, 1.0)
```

**Why these weights?**
- Fingerprint (40%): Reliable for verbatim/near-verbatim. Can miss paraphrasing.
- Semantic (35%): Catches paraphrasing and structural similarity. Can have false positives on topically similar but original documents.
- N-gram (25%): Validates phrase-level copying. Reinforces both other signals.

The boost rule prevents a scenario where 90%+ fingerprint score is dragged down by lower semantic/ngram scores (can happen with very long documents where match density is high but coverage is sparse).

---

## 💻 Installation — Windows Step-by-Step

This section provides a complete, detailed walkthrough for setting up the project on **Windows 10 or Windows 11**.

### Prerequisites

#### Step 1 — Install Python

1. Open your web browser and go to: **https://www.python.org/downloads/**
2. Click **"Download Python 3.11.x"** (the large yellow button)
3. Run the downloaded `.exe` installer
4. **CRITICAL:** On the first screen, check the box that says **"Add Python to PATH"** ✅
5. Click **"Install Now"**
6. Wait for installation to complete, then click "Close"

**Verify the installation:**

Open **Command Prompt** (press `Win + R`, type `cmd`, press Enter):

```cmd
python --version
```

You should see something like: `Python 3.11.9`

Also verify pip:

```cmd
pip --version
```

Expected output: `pip 24.x.x from C:\Users\...\Python311\...`

> **Troubleshooting:** If you get `'python' is not recognized`, Python was not added to PATH. Re-run the installer, choose "Modify", and check "Add Python to environment variables".

---

#### Step 2 — Install Git (Optional but Recommended)

1. Go to: **https://git-scm.com/download/win**
2. Download and run the installer
3. Accept all defaults during installation
4. Verify: Open a new Command Prompt and run `git --version`

---

### Project Setup

#### Step 3 — Download the Project

**Option A — Using Git:**

Open Command Prompt and navigate to where you want the project:

```cmd
cd C:\Users\YourName\Documents
git clone https://github.com/yourusername/plagiarism_detector.git
cd plagiarism_detector
```

**Option B — Manual download:**

1. Download the project as a ZIP file
2. Extract to `C:\Users\YourName\Documents\plagiarism_detector\`
3. In Command Prompt:
   ```cmd
   cd C:\Users\YourName\Documents\plagiarism_detector
   ```

---

#### Step 4 — Create a Virtual Environment

A virtual environment keeps this project's dependencies isolated from other Python projects on your system.

```cmd
python -m venv venv
```

This creates a `venv\` folder inside your project directory.

**Activate the virtual environment:**

```cmd
venv\Scripts\activate
```

Your prompt will change to show `(venv)` at the beginning:

```
(venv) C:\Users\YourName\Documents\plagiarism_detector>
```

> **Important:** You must activate the virtual environment every time you open a new Command Prompt window to work on this project. If you see errors about missing modules, the venv is probably not activated.

---

#### Step 5 — Install Dependencies

You have two options depending on your needs:

**Option A — Lightweight install (faster, ~200MB, no GPU needed):**

Includes all features *except* deep paraphrase detection via sentence transformers.

```cmd
pip install -r requirements-lite.txt
```

**Option B — Full install (slower, ~2GB, includes deep learning):**

Enables semantic paraphrase detection using transformer models.

```cmd
pip install -r requirements.txt
```

> **Note for Full install:** PyTorch downloads approximately 800MB-2GB depending on your system. This may take 10-30 minutes on a slow connection. If you don't have a GPU, that's fine — the models run on CPU.

**Watch for errors during installation:**

- If you see `Microsoft Visual C++ 14.0 or greater is required`, you need to install Visual C++ Build Tools. Download from: https://visualstudio.microsoft.com/visual-cpp-build-tools/
- Install the **"Desktop development with C++"** workload

---

#### Step 6 — Download NLTK Data

The NLTK library requires several data packages. Run this once:

```cmd
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab'); nltk.download('stopwords'); nltk.download('wordnet'); nltk.download('averaged_perceptron_tagger')"
```

You should see output like:
```
[nltk_data] Downloading package punkt to C:\Users\...
[nltk_data]   Unzipping tokenizers\punkt.zip.
...
True
```

> The NLTK data is saved to `C:\Users\YourName\AppData\Roaming\nltk_data\` by default.

---

#### Step 7 — Verify the Installation

Run a quick test to confirm everything is working:

```cmd
python -c "from src.core.detector import PlagiarismDetector; d = PlagiarismDetector(); r = d.detect('Hello world test sentence example', 'Hello world test sentence example'); print('Score:', r.overall_score)"
```

Expected output:
```
Score: 0.95  (or similar high value)
```

If you see this, the installation is successful. ✅

---

## 🚀 Usage

### Python API

```python
from src.core.detector import PlagiarismDetector, DetectorConfig
from src.utils.report import ReportGenerator

# Basic comparison
detector = PlagiarismDetector()

result = detector.detect(
    source_text="Your document text here...",
    reference_text="The reference document text...",
    source_name="My Essay",
    reference_name="Wikipedia Article"
)

print(f"Score: {result.overall_percentage:.1f}%")
print(f"Verdict: {result.verdict}")
print(f"Matches: {len(result.matches)}")
for match in result.matches[:3]:
    print(f"  Source: {match.source_snippet[:80]}...")

# Generate reports
reporter = ReportGenerator()
print(reporter.generate_text(result))      # Print to console
reporter.generate_html(result)              # Save reports/report_TIMESTAMP.html
reporter.generate_json(result)              # Save reports/report_TIMESTAMP.json
```

**Compare against a corpus:**

```python
from src.utils.corpus import CorpusManager

corpus = CorpusManager()
corpus.load_directory("data/corpus/")       # Load all .txt/.md files

detector.corpus_manager = corpus
results = detector.detect_against_corpus(
    source_text="My document...",
    top_k=5                                 # Return top 5 most similar
)

for result in results:
    print(f"{result.reference_name}: {result.overall_percentage:.1f}%")
```

**Custom configuration:**

```python
config = DetectorConfig(
    high_similarity_threshold=0.75,         # Flag as plagiarized above 75%
    shingle_size=4,                         # Use 4-word shingles
    minhash_num_perm=128,                   # Faster, less accurate MinHash
    enable_paraphrase_detection=False,       # Disable for speed
    weight_fingerprint=0.50,                # Increase fingerprint weight
    weight_semantic=0.30,
    weight_ngram=0.20,
)
detector = PlagiarismDetector(config)
```

---

### Command-Line Interface

**Compare two files:**

```cmd
python cli.py compare --source data\sample_documents\plagiarized_essay.txt --reference data\sample_documents\original_essay.txt
```

**Compare two files and generate HTML report:**

```cmd
python cli.py compare --source data\sample_documents\plagiarized_essay.txt --reference data\sample_documents\original_essay.txt --html
```

**Compare inline text strings:**

```cmd
python cli.py compare --source-text "The quick brown fox" --reference-text "The quick brown fox jumps over"
```

**Save all report formats:**

```cmd
python cli.py compare --source essay.txt --reference ref.txt --save-all --output-dir my_reports
```

**Compare against a corpus directory:**

```cmd
python cli.py corpus-check --source data\sample_documents\plagiarized_essay.txt --corpus-dir data\sample_documents --top-k 3
```

**Disable paraphrase detection (faster):**

```cmd
python cli.py compare --source doc1.txt --reference doc2.txt --no-paraphrase
```

**Verbose logging:**

```cmd
python cli.py -v compare --source doc1.txt --reference doc2.txt
```

---

### REST API Server

**Start the server:**

```cmd
python cli.py serve
```

Or directly with uvicorn:

```cmd
uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
```

The server starts at: **http://127.0.0.1:8000**

Interactive Swagger docs: **http://127.0.0.1:8000/docs**

**API Endpoints:**

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Health check |
| POST | `/detect` | Compare two text strings |
| POST | `/detect/files` | Upload and compare two files |
| POST | `/detect/html` | Get HTML report |
| POST | `/corpus/add` | Add document to corpus |
| DELETE | `/corpus/{doc_id}` | Remove from corpus |
| GET | `/corpus/stats` | Corpus statistics |
| POST | `/detect/corpus` | Compare against corpus |

**Example — cURL (Windows):**

```cmd
curl -X POST "http://127.0.0.1:8000/detect" ^
  -H "Content-Type: application/json" ^
  -d "{\"source_text\": \"The quick brown fox jumps\", \"reference_text\": \"The quick brown fox jumps\"}"
```

**Example — Python requests:**

```python
import requests

response = requests.post("http://127.0.0.1:8000/detect", json={
    "source_text": "Your text here...",
    "reference_text": "Reference text here...",
    "source_name": "Essay",
    "reference_name": "Paper"
})

result = response.json()
print(f"Score: {result['overall_percentage']}%")
print(f"Verdict: {result['verdict']}")
```

**Example — Upload files via API:**

```python
import requests

with open("essay.txt", "rb") as src, open("reference.txt", "rb") as ref:
    response = requests.post(
        "http://127.0.0.1:8000/detect/files",
        files={
            "source": ("essay.txt", src, "text/plain"),
            "reference": ("reference.txt", ref, "text/plain"),
        }
    )

print(response.json())
```

---

## 🧪 Running Tests

Make sure your virtual environment is activated, then:

```cmd
python -m pytest
```

**Run with coverage report:**

```cmd
python -m pytest --cov=src --cov-report=term-missing
```

**Run specific test class:**

```cmd
python -m pytest tests/test_detector.py::TestPlagiarismDetector -v
```

**Run specific test:**

```cmd
python -m pytest tests/test_detector.py::TestTextFingerprinter::test_identical_texts_high_similarity -v
```

**Expected output (all tests pass):**

```
tests/test_detector.py::TestTextPreprocessor::test_basic_processing PASSED
tests/test_detector.py::TestTextPreprocessor::test_stopword_removal PASSED
...
tests/test_detector.py::TestPlagiarismDetector::test_identical_texts_high_score PASSED
tests/test_detector.py::TestPlagiarismDetector::test_unrelated_texts_low_score PASSED
...
========================= 30+ passed in 15.xx seconds =========================
```

---

## ⚙ Configuration Reference

All settings are in `DetectorConfig` (`src/core/detector.py`):

| Parameter | Type | Default | Description |
|---|---|---|---|
| `high_similarity_threshold` | float | 0.80 | Score above this → HIGH_SIMILARITY verdict |
| `medium_similarity_threshold` | float | 0.50 | Score above this → MEDIUM_SIMILARITY verdict |
| `low_similarity_threshold` | float | 0.25 | Score above this → LOW_SIMILARITY verdict |
| `shingle_size` | int | 5 | Words per MinHash shingle. Larger → more precise, slower |
| `minhash_num_perm` | int | 256 | MinHash permutations. More → less error, more memory |
| `min_match_length` | int | 8 | Minimum words for a passage to be flagged as a match |
| `overlap_window` | int | 50 | Context words shown around each match |
| `weight_fingerprint` | float | 0.40 | Weight of MinHash score in final aggregate |
| `weight_semantic` | float | 0.35 | Weight of semantic score in final aggregate |
| `weight_ngram` | float | 0.25 | Weight of n-gram score in final aggregate |
| `enable_semantic` | bool | True | Enable TF-IDF cosine analysis |
| `enable_paraphrase_detection` | bool | True | Enable sentence transformer embeddings |
| `enable_citation_check` | bool | True | Strip citations before analysis |

> **Note:** `weight_fingerprint + weight_semantic + weight_ngram` must equal 1.0

---

## 📊 Output Formats

### Text Report (Console)

```
======================================================================
  PLAGIARISM DETECTION REPORT
======================================================================
  Source    : plagiarized_essay.txt
  Reference : original_essay.txt
  Timestamp : 2024-01-15 14:32:07
----------------------------------------------------------------------
  VERDICT   : HIGH_SIMILARITY
  Overall Score        : 83.4%
  Plagiarism Coverage  : 71.2%
  Matching Passages    : 7
----------------------------------------------------------------------
  SCORE BREAKDOWN:
    Fingerprint (MinHash) : 87.1%
    TF-IDF Cosine         : 91.3%
    N-gram Overlap        : 68.2%
    Semantic (Embedding)  : 79.4%
    Combined Semantic     : 85.4%
----------------------------------------------------------------------
  MATCHING PASSAGES:
  Match #1 (43 words, similarity=94%)
  Source    : ...artificial intelligence is rapidly transforming...
  Reference : ...artificial intelligence is rapidly transforming...
...
```

### JSON Report

```json
{
  "source": "plagiarized_essay.txt",
  "reference": "original_essay.txt",
  "overall_score": 0.834,
  "overall_percentage": 83.4,
  "verdict": "HIGH_SIMILARITY",
  "is_plagiarized": true,
  "plagiarism_percentage": 71.2,
  "match_count": 7,
  "scores": {
    "fingerprint": 0.871,
    "tfidf_cosine": 0.913,
    "ngram": 0.682,
    "semantic": 0.854,
    "embedding": 0.794
  },
  "matches": [
    {
      "source_snippet": "artificial intelligence is rapidly transforming the healthcare industry",
      "reference_snippet": "artificial intelligence is rapidly transforming the healthcare industry",
      "source_length": 43,
      "match_similarity": 0.94
    }
  ]
}
```

### HTML Report

A styled web page with:
- Color-coded verdict badge (green/yellow/orange/red)
- Animated score bars for each algorithm
- Document statistics table
- Side-by-side comparison of matching passages with yellow highlighting
- Opens directly in any browser

---

## 🎯 Thresholds and Verdicts

| Score Range | Verdict | Meaning |
|---|---|---|
| ≥ 80% | `HIGH_SIMILARITY` | Strong evidence of plagiarism. Extensive verbatim or near-verbatim copying. |
| 50%–79% | `MEDIUM_SIMILARITY` | Significant overlap. May be heavy paraphrasing or partial copying. |
| 25%–49% | `LOW_SIMILARITY` | Some shared content. Could be common phrasing, shared sources, or minor copying. |
| < 25% | `ORIGINAL` | Texts are substantially different. Likely original work. |

> These thresholds are configurable via `DetectorConfig`. Academic institutions may want to lower thresholds for stricter detection.

---

## ⚡ Performance Notes

| Document Size | Lite Mode (no embeddings) | Full Mode (with embeddings) |
|---|---|---|
| 500 words | < 0.5s | 2–5s |
| 2,000 words | < 1s | 5–15s |
| 10,000 words | 2–5s | 30–60s |
| 50,000 words | 10–20s | 2–5 min |

**Optimization tips:**

- Set `enable_paraphrase_detection=False` if speed is critical — this removes the sentence transformer step (largest time cost).
- Reduce `minhash_num_perm` to 128 for 2× faster fingerprinting with ~9% error margin instead of 6%.
- Use `LSHIndex` for corpus search instead of comparing against every document individually.
- The sentence transformer model is loaded once and cached; subsequent calls in the same session are faster.

---

## 🔧 Troubleshooting

### `'python' is not recognized as an internal or external command`
Python is not on your PATH. Re-run the Python installer and check "Add Python to PATH".

### `ModuleNotFoundError: No module named 'nltk'`
Your virtual environment is not activated. Run:
```cmd
venv\Scripts\activate
```

### `LookupError: Resource punkt not found`
Run the NLTK download command from Step 6 again.

### `OSError: [Errno 2] No such file or directory: 'venv\Scripts\activate'`
The virtual environment was not created. Run `python -m venv venv` first.

### `ERROR: Could not install packages due to an OSError`
Try running Command Prompt as Administrator (right-click → Run as administrator).

### Sentence transformer download is stuck or fails
The model (~90MB) downloads from HuggingFace on first use. If behind a corporate proxy:
```cmd
set HTTPS_PROXY=http://your.proxy:port
pip install sentence-transformers
```
Or use `requirements-lite.txt` to skip sentence transformers entirely.

### Tests fail with `ImportError`
Make sure you're running pytest from the project root directory (where `cli.py` is), not from inside `src/` or `tests/`.

### API server `Address already in use`
Another process is using port 8000. Use a different port:
```cmd
python cli.py serve --port 8080
```

---

## 📄 License

MIT License. See `LICENSE` file for details.

---

*Built with Python 3.11+ · NLTK · scikit-learn · FastAPI · sentence-transformers*
