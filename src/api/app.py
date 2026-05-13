"""
REST API — Plagiarism Detector
-------------------------------
FastAPI application exposing the detector as an HTTP service.

Endpoints:
  POST /detect         — Compare two texts
  POST /detect/files   — Compare two uploaded files
  POST /corpus/add     — Add document to corpus
  POST /detect/corpus  — Compare text against full corpus
  GET  /corpus/stats   — Corpus statistics
  GET  /health         — Health check
"""

import io
import logging
import time
from typing import Annotated, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, HTMLResponse
from pydantic import BaseModel, Field

from src.core.detector import PlagiarismDetector, DetectorConfig
from src.utils.corpus import CorpusManager
from src.utils.report import ReportGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# --- App Setup ---
app = FastAPI(
    title="Plagiarism Detector API",
    description=(
        "Multi-strategy plagiarism detection using MinHash fingerprinting, "
        "TF-IDF cosine similarity, n-gram overlap, and semantic embeddings."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# --- Shared State ---
_config = DetectorConfig()
_detector = PlagiarismDetector(config=_config)
_corpus = CorpusManager()
_reporter = ReportGenerator()


# --- Request/Response Models ---

class DetectRequest(BaseModel):
    source_text: str = Field(..., min_length=10, description="Text to check")
    reference_text: str = Field(..., min_length=10, description="Reference text")
    source_name: str = Field("Source", description="Label for source document")
    reference_name: str = Field("Reference", description="Label for reference document")
    return_matches: bool = Field(True, description="Include matching passages in response")


class CorpusAddRequest(BaseModel):
    text: str = Field(..., min_length=10)
    name: str = Field(..., min_length=1)
    metadata: Optional[dict] = None


class CorpusDetectRequest(BaseModel):
    source_text: str = Field(..., min_length=10)
    source_name: str = Field("Source")
    top_k: int = Field(5, ge=1, le=50)


# --- Endpoints ---

@app.get("/health")
def health():
    return {"status": "ok", "timestamp": time.time()}


@app.post("/detect", summary="Compare two texts for plagiarism")
def detect(req: DetectRequest):
    """
    Compare source_text against reference_text.

    Returns an overall similarity score, verdict, individual algorithm scores,
    and (optionally) the specific matching passages found.
    """
    try:
        result = _detector.detect(
            req.source_text, req.reference_text,
            req.source_name, req.reference_name
        )
    except Exception as e:
        logger.exception("Detection failed")
        raise HTTPException(status_code=500, detail=str(e))

    summary = result.summary()
    if req.return_matches:
        summary["matches"] = [
            {
                "source_snippet": m.source_snippet[:300],
                "reference_snippet": m.reference_snippet[:300],
                "source_length": m.source_length,
                "match_similarity": m.match_similarity,
                "source_start_word": m.source_start_word,
                "reference_start_word": m.reference_start_word,
            }
            for m in result.matches
        ]
    return JSONResponse(content=summary)


@app.post("/detect/files", summary="Compare two uploaded text files")
async def detect_files(
    source: UploadFile = File(..., description="Source document (txt/md)"),
    reference: UploadFile = File(..., description="Reference document (txt/md)"),
    return_matches: bool = Form(True)
):
    """Upload two files and compare them for plagiarism."""
    try:
        src_bytes = await source.read()
        ref_bytes = await reference.read()
        src_text = src_bytes.decode("utf-8", errors="replace")
        ref_text = ref_bytes.decode("utf-8", errors="replace")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"File read error: {e}")

    if len(src_text.strip()) < 10:
        raise HTTPException(status_code=422, detail="Source file is too short.")
    if len(ref_text.strip()) < 10:
        raise HTTPException(status_code=422, detail="Reference file is too short.")

    try:
        result = _detector.detect(
            src_text, ref_text,
            source.filename or "Source",
            reference.filename or "Reference"
        )
    except Exception as e:
        logger.exception("File detection failed")
        raise HTTPException(status_code=500, detail=str(e))

    summary = result.summary()
    if return_matches:
        summary["matches"] = [
            {
                "source_snippet": m.source_snippet[:300],
                "reference_snippet": m.reference_snippet[:300],
                "source_length": m.source_length,
                "match_similarity": m.match_similarity,
            }
            for m in result.matches
        ]
    return JSONResponse(content=summary)


@app.post("/detect/html", summary="Get HTML report for two texts")
def detect_html(req: DetectRequest):
    """Returns a full HTML report instead of JSON."""
    try:
        result = _detector.detect(
            req.source_text, req.reference_text,
            req.source_name, req.reference_name
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

    html = _reporter._build_html(result)
    return HTMLResponse(content=html)


@app.post("/corpus/add", summary="Add a document to the reference corpus")
def corpus_add(req: CorpusAddRequest):
    """Add a text document to the reference corpus for bulk comparison."""
    doc = _corpus.add_text(req.text, req.name, req.metadata)
    return {
        "doc_id": doc.doc_id,
        "name": doc.name,
        "word_count": doc.word_count,
        "corpus_size": len(_corpus),
    }


@app.delete("/corpus/{doc_id}", summary="Remove a document from corpus")
def corpus_remove(doc_id: str):
    removed = _corpus.remove(doc_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"removed": doc_id, "corpus_size": len(_corpus)}


@app.get("/corpus/stats", summary="Corpus statistics")
def corpus_stats():
    return {**_corpus.stats(), "corpus_size": len(_corpus)}


@app.post("/detect/corpus", summary="Compare text against the full corpus")
def detect_corpus(req: CorpusDetectRequest):
    """
    Compare source text against all documents in the reference corpus.
    Returns top_k most similar documents.
    """
    if len(_corpus) == 0:
        raise HTTPException(
            status_code=400,
            detail="Corpus is empty. Add documents via POST /corpus/add first."
        )

    # Inject corpus docs into detector
    _detector.corpus_manager = _corpus

    try:
        results = _detector.detect_against_corpus(
            req.source_text, req.source_name, req.top_k
        )
    except Exception as e:
        logger.exception("Corpus detection failed")
        raise HTTPException(status_code=500, detail=str(e))

    return {
        "source": req.source_name,
        "corpus_size": len(_corpus),
        "results": [r.summary() for r in results],
    }
