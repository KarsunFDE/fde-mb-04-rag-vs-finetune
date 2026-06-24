"""GIVEN — local retrieval store + corpus/QA loaders. Working code; do not modify for the crux.

This is the retrieval substrate the RAG path stands on. It is deliberately simple — one
SQLite table, brute-force numpy cosine, a `tenant_id` column for pool-pattern isolation —
so the crux stays on *RAG vs fine-tune reasoning*, not infrastructure. (See
docs/adrs/0001-EXAMPLE-eval-metric-choice.md for the worked adjacent decision; the store
itself is not the thing you're defending here.)

The store assumes **unit-normalized** vectors (Titan `normalize:true` and the offline fake
both produce them), so cosine similarity is a plain dot product.

It also ships two small loaders the harness needs:
    iter_corpus(dir)  -> yields CorpusDoc(doc_id, text, source) for each file in data/sample
    load_qa_set(path) -> reads the labeled QA jsonl into a list[QAItem]

Schema (chunks table):
    id          TEXT PRIMARY KEY   -- globally unique chunk id
    tenant_id   TEXT NOT NULL      -- pool-pattern isolation key
    doc_id      TEXT NOT NULL
    chunk_index INTEGER NOT NULL
    text        TEXT NOT NULL
    metadata    TEXT NOT NULL      -- JSON blob of provenance + extras
    embedding   BLOB NOT NULL      -- float32 vector, length == dim
    dim         INTEGER NOT NULL
"""
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator

import numpy as np


# ----------------------------------------------------------------------------------
# Retrieval store
# ----------------------------------------------------------------------------------


@dataclass
class StoredHit:
    """A search result row returned by the store (the crux maps this to its own type)."""

    id: str
    doc_id: str
    chunk_index: int
    text: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class VectorStore:
    def __init__(self, path: str = ":memory:") -> None:
        """`path` may be a file path or ':memory:'. Tests use a temp file."""
        self._conn = sqlite3.connect(path)
        self._conn.row_factory = sqlite3.Row
        self._ensure_schema()

    def _ensure_schema(self) -> None:
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                id          TEXT PRIMARY KEY,
                tenant_id   TEXT NOT NULL,
                doc_id      TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                text        TEXT NOT NULL,
                metadata    TEXT NOT NULL,
                embedding   BLOB NOT NULL,
                dim         INTEGER NOT NULL
            )
            """
        )
        self._conn.execute("CREATE INDEX IF NOT EXISTS idx_tenant ON chunks(tenant_id)")
        self._conn.commit()

    def upsert(
        self,
        *,
        id: str,
        tenant_id: str,
        doc_id: str,
        chunk_index: int,
        text: str,
        metadata: dict[str, Any],
        embedding: list[float],
    ) -> None:
        """Insert/replace one embedded chunk. Vectors are stored as float32 bytes."""
        vec = np.asarray(embedding, dtype=np.float32)
        self._conn.execute(
            "INSERT OR REPLACE INTO chunks "
            "(id, tenant_id, doc_id, chunk_index, text, metadata, embedding, dim) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                id,
                tenant_id,
                doc_id,
                int(chunk_index),
                text,
                json.dumps(metadata, ensure_ascii=False),
                vec.tobytes(),
                int(vec.shape[0]),
            ),
        )
        self._conn.commit()

    def count(self, tenant_id: str | None = None) -> int:
        if tenant_id is None:
            cur = self._conn.execute("SELECT COUNT(*) FROM chunks")
        else:
            cur = self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE tenant_id = ?", (tenant_id,)
            )
        return int(cur.fetchone()[0])

    def search(
        self, query_vec: list[float], k: int, *, tenant_id: str
    ) -> list[StoredHit]:
        """Brute-force cosine (== dot product on normalized vectors) within a tenant.

        Tenant filter is applied FIRST (the pool-pattern isolation boundary), then we
        rank by similarity. O(n) per query — fine for a teaching corpus.
        """
        rows = self._conn.execute(
            "SELECT id, doc_id, chunk_index, text, metadata, embedding, dim "
            "FROM chunks WHERE tenant_id = ?",
            (tenant_id,),
        ).fetchall()
        if not rows:
            return []

        q = np.asarray(query_vec, dtype=np.float32)
        qn = np.linalg.norm(q) or 1.0
        q = q / qn

        scored: list[StoredHit] = []
        for row in rows:
            vec = np.frombuffer(row["embedding"], dtype=np.float32)
            if vec.shape[0] != q.shape[0]:
                continue
            score = float(np.dot(q, vec))
            scored.append(
                StoredHit(
                    id=row["id"],
                    doc_id=row["doc_id"],
                    chunk_index=row["chunk_index"],
                    text=row["text"],
                    score=score,
                    metadata=json.loads(row["metadata"]),
                )
            )
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def close(self) -> None:
        self._conn.close()


# ----------------------------------------------------------------------------------
# Corpus + QA-set loaders (given, so the crux is RAG-vs-FT, not file parsing)
# ----------------------------------------------------------------------------------


@dataclass
class CorpusDoc:
    """One source document from data/sample/corpus."""

    doc_id: str
    text: str
    source: str


@dataclass
class QAItem:
    """One labeled Q&A example.

    Fields (from data/sample/qa_set.jsonl):
        id            : stable id
        question      : the user question
        gold_answer   : the reference answer to score against
        supporting_doc: doc_id whose text grounds the gold answer (citation target)
        volatile      : True if the answer CHANGES over time (the knowledge-update axis).
                        Volatile items are where a stale fine-tuned snapshot goes wrong and
                        RAG (re-reading the current doc) stays right — surface this in eval.
    """

    id: str
    question: str
    gold_answer: str
    supporting_doc: str
    volatile: bool = False


_CORPUS_EXTS = {".md", ".txt"}


def iter_corpus(directory: str | Path) -> Iterator[CorpusDoc]:
    """Yield one CorpusDoc per .md/.txt file under `directory` (e.g. data/sample/corpus).

    doc_id is the filename stem (matches the `supporting_doc` ids in the QA set).
    """
    root = Path(directory)
    for path in sorted(root.glob("*")):
        if path.suffix.lower() not in _CORPUS_EXTS or not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if not text.strip():
            continue
        yield CorpusDoc(doc_id=path.stem, text=text, source=str(path))


def load_qa_set(path: str | Path) -> list[QAItem]:
    """Load the labeled QA set from a JSONL file into a list of QAItem.

    Each line is a JSON object with: id, question, gold_answer, supporting_doc, [volatile].
    """
    items: list[QAItem] = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        obj = json.loads(line)
        items.append(
            QAItem(
                id=obj["id"],
                question=obj["question"],
                gold_answer=obj["gold_answer"],
                supporting_doc=obj["supporting_doc"],
                volatile=bool(obj.get("volatile", False)),
            )
        )
    return items
