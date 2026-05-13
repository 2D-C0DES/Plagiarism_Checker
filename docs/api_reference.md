# API Reference

## Starting the Server

```bash
# via CLI
python cli.py serve

# via uvicorn directly
uvicorn src.api.app:app --host 127.0.0.1 --port 8000 --reload
```

Interactive docs available at: `http://127.0.0.1:8000/docs`

---

## Endpoints

### `GET /health`
Returns server status.

**Response**
```json
{ "status": "ok", "timestamp": 1716000000.0 }
```

---

### `POST /detect`
Compare two text strings.

**Request body**
```json
{
  "source_text": "string (min 10 chars)",
  "reference_text": "string (min 10 chars)",
  "source_name": "My Essay",
  "reference_name": "Wikipedia Article",
  "return_matches": true
}
```

**Response**
```json
{
  "source": "My Essay",
  "reference": "Wikipedia Article",
  "overall_score": 0.834,
  "overall_percentage": 83.4,
  "verdict": "HIGH_SIMILARITY",
  "is_plagiarized": true,
  "plagiarism_percentage": 71.2,
  "match_count": 7,
  "source_words": 420,
  "reference_words": 380,
  "matched_words": 299,
  "scores": {
    "fingerprint": 0.871,
    "tfidf_cosine": 0.913,
    "ngram": 0.682,
    "semantic": 0.854,
    "embedding": 0.0
  },
  "processing_time_s": 0.012,
  "timestamp": "2024-01-15T14:32:07",
  "matches": [
    {
      "source_snippet": "artificial intelligence is rapidly...",
      "reference_snippet": "artificial intelligence is rapidly...",
      "source_length": 43,
      "match_similarity": 0.94,
      "source_start_word": 0,
      "reference_start_word": 0
    }
  ]
}
```

**Verdict values**

| Verdict | Score Range |
|---|---|
| `ORIGINAL` | < 25% |
| `LOW_SIMILARITY` | 25% – 49% |
| `MEDIUM_SIMILARITY` | 50% – 79% |
| `HIGH_SIMILARITY` | ≥ 80% |

---

### `POST /detect/files`
Upload two text files (`.txt`, `.md`) for comparison.

**Form data**
- `source` — file upload
- `reference` — file upload
- `return_matches` — boolean (default `true`)

**cURL example**
```bash
curl -X POST http://127.0.0.1:8000/detect/files \
  -F "source=@essay.txt" \
  -F "reference=@reference.txt"
```

**Response** — same schema as `/detect`

---

### `POST /detect/html`
Same as `/detect` but returns a full HTML report instead of JSON.

**Response** — `text/html` content

---

### `POST /corpus/add`
Add a document to the in-memory reference corpus.

**Request body**
```json
{
  "text": "Document content...",
  "name": "paper_2024.txt",
  "metadata": { "author": "Smith", "year": 2024 }
}
```

**Response**
```json
{
  "doc_id": "a1b2c3d4e5f6g7h8",
  "name": "paper_2024.txt",
  "word_count": 512,
  "corpus_size": 1
}
```

---

### `DELETE /corpus/{doc_id}`
Remove a document from the corpus by its ID.

**Response**
```json
{ "removed": "a1b2c3d4e5f6g7h8", "corpus_size": 0 }
```

---

### `GET /corpus/stats`
Return corpus statistics.

**Response**
```json
{
  "document_count": 10,
  "total_words": 45230,
  "total_chars": 287400,
  "avg_words_per_doc": 4523.0,
  "corpus_size": 10
}
```

---

### `POST /detect/corpus`
Compare source text against all documents in the corpus.

**Request body**
```json
{
  "source_text": "Text to check...",
  "source_name": "My Essay",
  "top_k": 5
}
```

**Response**
```json
{
  "source": "My Essay",
  "corpus_size": 10,
  "results": [
    { "...": "DetectionResult summary for each top-k match" }
  ]
}
```

---

## Python Client Example

```python
import requests

BASE = "http://127.0.0.1:8000"

# Compare two texts
r = requests.post(f"{BASE}/detect", json={
    "source_text": "Your document text...",
    "reference_text": "Reference document text...",
})
data = r.json()
print(f"{data['overall_percentage']:.1f}% — {data['verdict']}")

# Build a corpus then check against it
for name, text in my_corpus.items():
    requests.post(f"{BASE}/corpus/add", json={"text": text, "name": name})

r = requests.post(f"{BASE}/detect/corpus", json={
    "source_text": "Document to check...",
    "top_k": 3,
})
for result in r.json()["results"]:
    print(result["reference"], result["overall_percentage"])
```

---

## Error Responses

All errors follow standard HTTP status codes:

| Code | Meaning |
|---|---|
| `400` | Bad request (e.g. empty corpus) |
| `422` | Validation error (missing/invalid fields) |
| `500` | Internal server error |

Error body: `{ "detail": "Human-readable error message" }`
