"""
Corpus Manager
--------------
Manages a collection of reference documents for bulk comparison.
Supports loading from files, directories, and plain text.
"""

import json
import logging
import os
import hashlib
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".txt", ".md", ".rst", ".tex", ".html", ".htm"}


@dataclass
class CorpusDocument:
    """A document in the reference corpus."""
    doc_id: str
    name: str
    content: str
    source_path: Optional[str] = None
    word_count: int = 0
    char_count: int = 0
    added_at: datetime = field(default_factory=datetime.now)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self):
        words = self.content.split()
        self.word_count = len(words)
        self.char_count = len(self.content)


class CorpusManager:
    """
    Manages reference documents for plagiarism detection.

    Documents can be added individually or loaded from directories.
    Supports persistence via JSON export/import.
    """

    def __init__(self, corpus_dir: Optional[str] = None):
        self._documents: dict[str, CorpusDocument] = {}
        if corpus_dir:
            self.load_directory(corpus_dir)

    def add_text(
        self, content: str, name: str, metadata: Optional[dict] = None
    ) -> CorpusDocument:
        """Add a text string to the corpus."""
        doc_id = self._make_id(content)
        if doc_id in self._documents:
            logger.debug("Document '%s' already in corpus (same content).", name)
            return self._documents[doc_id]

        doc = CorpusDocument(
            doc_id=doc_id,
            name=name,
            content=content,
            metadata=metadata or {}
        )
        self._documents[doc_id] = doc
        logger.info("Added document '%s' (%d words) to corpus.", name, doc.word_count)
        return doc

    def add_file(self, file_path: str) -> Optional[CorpusDocument]:
        """Load a file and add it to the corpus."""
        path = Path(file_path)
        if not path.exists():
            logger.error("File not found: %s", file_path)
            return None
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            logger.warning("Unsupported file type: %s", path.suffix)
            return None

        try:
            content = path.read_text(encoding="utf-8", errors="replace")
            return self.add_text(content, path.name, {"file_path": str(path)})
        except Exception as e:
            logger.error("Failed to read file '%s': %s", file_path, e)
            return None

    def load_directory(self, directory: str, recursive: bool = True) -> int:
        """
        Load all supported text files from a directory.
        Returns count of successfully loaded documents.
        """
        dir_path = Path(directory)
        if not dir_path.is_dir():
            logger.error("Not a directory: %s", directory)
            return 0

        pattern = "**/*" if recursive else "*"
        loaded = 0
        for file_path in dir_path.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower() in SUPPORTED_EXTENSIONS:
                doc = self.add_file(str(file_path))
                if doc:
                    loaded += 1

        logger.info("Loaded %d documents from '%s'", loaded, directory)
        return loaded

    def remove(self, doc_id: str) -> bool:
        """Remove a document by ID."""
        if doc_id in self._documents:
            del self._documents[doc_id]
            return True
        return False

    def get(self, doc_id: str) -> Optional[CorpusDocument]:
        return self._documents.get(doc_id)

    def get_all(self) -> list[CorpusDocument]:
        return list(self._documents.values())

    def clear(self):
        self._documents.clear()
        logger.info("Corpus cleared.")

    def export_json(self, output_path: str) -> None:
        """Export corpus metadata to JSON (content excluded for space)."""
        data = {
            "document_count": len(self._documents),
            "exported_at": datetime.now().isoformat(),
            "documents": [
                {
                    "doc_id": doc.doc_id,
                    "name": doc.name,
                    "word_count": doc.word_count,
                    "char_count": doc.char_count,
                    "source_path": doc.source_path,
                    "added_at": doc.added_at.isoformat(),
                    "metadata": doc.metadata,
                }
                for doc in self._documents.values()
            ]
        }
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        logger.info("Exported corpus index to '%s'", output_path)

    def stats(self) -> dict:
        docs = self.get_all()
        total_words = sum(d.word_count for d in docs)
        return {
            "document_count": len(docs),
            "total_words": total_words,
            "total_chars": sum(d.char_count for d in docs),
            "avg_words_per_doc": round(total_words / len(docs), 1) if docs else 0,
        }

    def _make_id(self, content: str) -> str:
        """Create a stable ID from content hash."""
        return hashlib.sha256(content.encode("utf-8")).hexdigest()[:16]

    def __len__(self) -> int:
        return len(self._documents)

    def __repr__(self) -> str:
        return f"CorpusManager({len(self)} documents)"
