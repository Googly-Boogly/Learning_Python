import sqlite3
from contextlib import closing
from dataclasses import dataclass
from threading import Lock

import numpy as np

from config import EMBED_MODEL
from models import Document
from services.embeddings import ModelFailure


@dataclass(frozen=True)
class Chunk:
    document_id: int
    chunk_id: int
    text: str


class Index:
    """SQLite owns the data. One worker keeps a normalized matrix in RAM."""

    def __init__(self, path: str):
        self.path = path
        self.lock = Lock()
        with closing(sqlite3.connect(path)) as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS documents (
                    id INTEGER PRIMARY KEY, title TEXT, content TEXT, model TEXT,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP
                );
                CREATE TABLE IF NOT EXISTS chunks (
                    document_id INTEGER REFERENCES documents(id),
                    chunk_id INTEGER, text TEXT, vector BLOB,
                    PRIMARY KEY(document_id, chunk_id)
                );
            """)
            rows = db.execute("""
                SELECT document_id, chunk_id, text, vector FROM chunks
                JOIN documents ON documents.id = chunks.document_id
                WHERE model = ? ORDER BY document_id, chunk_id
            """, (EMBED_MODEL,)).fetchall()
        self.chunks = [Chunk(*row[:3]) for row in rows]
        self.matrix = np.array([np.frombuffer(row[3], dtype="<f4") for row in rows])

    def add(self, doc: Document, texts: list[str], vectors: np.ndarray) -> int:
        with self.lock, closing(sqlite3.connect(self.path)) as db:
            if self.chunks and vectors.shape[1] != self.matrix.shape[1]:
                raise ModelFailure()
            updated = np.vstack((self.matrix, vectors)) if self.chunks else vectors
            with db:
                doc_id = db.execute(
                    "INSERT INTO documents(title,content,model) VALUES(?,?,?)",
                    (doc.title, doc.content, EMBED_MODEL),
                ).lastrowid
                chunks = [Chunk(doc_id, i, text) for i, text in enumerate(texts)]
                db.executemany("INSERT INTO chunks VALUES(?,?,?,?)", [
                    (c.document_id, c.chunk_id, c.text, v.astype("<f4").tobytes())
                    for c, v in zip(chunks, vectors, strict=True)
                ])
            self.chunks.extend(chunks)
            self.matrix = updated
            return doc_id

    def search(self, query: np.ndarray, limit: int = 4) -> list[Chunk]:
        with self.lock:
            if not self.chunks:
                return []
            if query.shape != (self.matrix.shape[1],):
                raise ModelFailure()
            # Both inputs are unit vectors, so the dot product is cosine similarity.
            scores = self.matrix @ query
            return [self.chunks[i] for i in np.argsort(-scores, kind="stable")[:limit]
                    if scores[i] >= 0.20]
