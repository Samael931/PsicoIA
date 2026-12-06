"""Persistencia SQLite: documentos, chunks con FTS5, conversaciones y auditoría."""

import array
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from .audit import compute_hash, verify_chain

GENESIS = "genesis"

# Memory tier configuration
MEMORY_TIERS = {
    "short": {"max_turns": 20, "enabled": True},
    "medium": {"max_conversations": 10, "enabled": True},
    "notebook": {"enabled": True, "auto_feed": True},
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, source_type TEXT NOT NULL,
    authority INTEGER NOT NULL, evidence_level TEXT, url TEXT,
    jurisdiction TEXT, year TEXT, created_at TEXT NOT NULL,
    content_hash TEXT NOT NULL DEFAULT '', retrieved_at TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL,
    text TEXT NOT NULL, vector BLOB NOT NULL, seq INTEGER NOT NULL
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts
    USING fts5(text, content='chunks', content_rowid='id');
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, title TEXT NOT NULL, pinned INTEGER NOT NULL DEFAULT 0,
    archived INTEGER NOT NULL DEFAULT 0, created_at TEXT NOT NULL, updated_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL, role TEXT NOT NULL,
    content TEXT NOT NULL, meta TEXT NOT NULL, created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
    seq INTEGER PRIMARY KEY AUTOINCREMENT, conversation_id TEXT NOT NULL,
    prev_hash TEXT NOT NULL, hash TEXT NOT NULL, payload TEXT NOT NULL,
    created_at TEXT NOT NULL
);
-- Open Notebook: facts/observations persistent across conversations
CREATE TABLE IF NOT EXISTS notebook (
    id TEXT PRIMARY KEY,
    text TEXT NOT NULL,
    source TEXT NOT NULL,                 -- conversation_id:turn_idx
    tags TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    vector BLOB,
    title TEXT NOT NULL DEFAULT '',
    format TEXT NOT NULL DEFAULT 'markdown',
    meta TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_notebook_tags ON notebook(tags);
CREATE TABLE IF NOT EXISTS conversation_summaries (
    conversation_id TEXT PRIMARY KEY,
    summary TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _encode(vector: tuple[float, ...]) -> bytes:
    return array.array("f", vector).tobytes()


def _decode(blob: bytes) -> tuple[float, ...]:
    values = array.array("f")
    values.frombytes(blob)
    return tuple(values)


def _lexical(bm25_score: float | None) -> float:
    if bm25_score is None:
        return 0.0
    return round(min(1.0, max(0.0, -float(bm25_score) / 8)), 6)


class Store:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)

    @contextmanager
    def _connection(self):
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
        finally:
            conn.close()

    def initialize(self) -> None:
        with self._connection() as conn:
            conn.executescript(SCHEMA)
            columns = {row["name"] for row in conn.execute("PRAGMA table_info(documents)")}
            for name in ("content_hash", "retrieved_at"):
                if name not in columns:
                    conn.execute(f"ALTER TABLE documents ADD COLUMN {name} TEXT NOT NULL DEFAULT ''")
            notebook_columns = {row["name"] for row in conn.execute("PRAGMA table_info(notebook)")}
            for name, ddl in (
                ("vector", "BLOB"),
                ("title", "TEXT NOT NULL DEFAULT ''"),
                ("format", "TEXT NOT NULL DEFAULT 'markdown'"),
                ("meta", "TEXT NOT NULL DEFAULT '{}'"),
            ):
                if name not in notebook_columns:
                    conn.execute(f"ALTER TABLE notebook ADD COLUMN {name} {ddl}")
            conn.commit()

    DOC_COLUMNS = ("id", "title", "source_type", "authority", "evidence_level",
                   "url", "jurisdiction", "year", "created_at", "content_hash", "retrieved_at")

    def _document_values(self, doc: dict) -> tuple:
        return tuple(doc.get(name, "") if name not in {"authority"} else doc[name]
                     for name in self.DOC_COLUMNS)

    def add_document(self, doc: dict, chunks: list[dict]) -> str:
        with self._connection() as conn:
            conn.execute(
                f"INSERT INTO documents ({','.join(self.DOC_COLUMNS)}) "
                f"VALUES ({','.join('?' for _ in self.DOC_COLUMNS)})",
                self._document_values({**doc, "created_at": doc.get("created_at", _now())}),
            )
            self._insert_chunks(conn, doc["id"], chunks)
            conn.commit()
        return doc["id"]

    def replace_document(self, doc: dict, chunks: list[dict]) -> str:
        """Reemplaza el documento y sus chunks en una sola transacción."""
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc_id = ?)",
                (doc["id"],),
            )
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc["id"],))
            conn.execute(
                f"INSERT OR REPLACE INTO documents ({','.join(self.DOC_COLUMNS)}) "
                f"VALUES ({','.join('?' for _ in self.DOC_COLUMNS)})",
                self._document_values({**doc, "created_at": _now()}),
            )
            self._insert_chunks(conn, doc["id"], chunks)
            conn.commit()
        return doc["id"]

    def _insert_chunks(self, conn, doc_id: str, chunks: list[dict]) -> None:
        for seq, chunk in enumerate(chunks):
            cursor = conn.execute(
                "INSERT INTO chunks(doc_id,text,vector,seq) VALUES (?,?,?,?)",
                (doc_id, chunk["text"], _encode(chunk["vector"]), seq),
            )
            conn.execute(
                "INSERT INTO chunks_fts(rowid,text) VALUES (?,?)",
                (cursor.lastrowid, chunk["text"]),
            )

    def get_document(self, document_id: str) -> dict | None:
        return self._get("documents", document_id)

    def _get(self, table: str, key: str) -> dict | None:
        with self._connection() as conn:
            row = conn.execute(
                f"SELECT * FROM {table} WHERE id = ?", (key,)
            ).fetchone()
            return dict(row) if row else None

    def candidates(self, terms: list[str], limit: int = 30,
                   source_types: list[str] | None = None) -> list[dict]:
        clause, params = self._type_filter(source_types)
        with self._connection() as conn:
            if terms:
                query = " OR ".join(f'"{term}"' for term in terms[:8])
                sql = (
                    "SELECT c.id, c.doc_id, c.text, c.vector, d.title, d.source_type, "
                    "d.authority, bm25(chunks_fts) AS bm FROM chunks_fts "
                    "JOIN chunks c ON c.id = chunks_fts.rowid "
                    "JOIN documents d ON d.id = c.doc_id "
                    f"WHERE chunks_fts MATCH ? {clause} ORDER BY bm25(chunks_fts) LIMIT ?"
                )
                rows = conn.execute(sql, [query, *params, limit]).fetchall()
                if rows:
                    return [self._candidate(row) for row in rows]
            return [self._candidate(row) for row in self._all_rows(conn, clause, params, limit)]

    def _type_filter(self, source_types: list[str] | None) -> tuple[str, list[str]]:
        if not source_types:
            return "", []
        marks = ",".join("?" for _ in source_types)
        return f" AND d.source_type IN ({marks})", list(source_types)

    def _all_rows(self, conn, clause: str, params: list[str], limit: int):
        return conn.execute(
            "SELECT c.id, c.doc_id, c.text, c.vector, d.title, d.source_type, "
            "d.authority FROM chunks c JOIN documents d ON d.id = c.doc_id "
            f"WHERE 1=1 {clause} LIMIT ?",
            [*params, limit],
        ).fetchall()

    def _candidate(self, row) -> dict:
        return {
            "id": row["id"], "doc_id": row["doc_id"], "text": row["text"],
            "vector": _decode(row["vector"]), "title": row["title"],
            "source_type": row["source_type"], "authority": row["authority"],
            "lexical": _lexical(row["bm"] if "bm" in row.keys() else None),
        }

    def list_documents(self) -> list[dict]:
        with self._connection() as conn:
            return [dict(row) for row in conn.execute(
                "SELECT id,title,source_type,authority,evidence_level,url FROM documents "
                "ORDER BY created_at DESC"
            ).fetchall()]

    def create_conversation(self, title: str = "Nueva conversación") -> dict:
        now = _now()
        conversation = {"id": f"c_{uuid.uuid4().hex[:12]}", "title": title,
                        "pinned": 0, "archived": 0, "created_at": now, "updated_at": now}
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO conversations VALUES (?,?,?,?,?,?)",
                (conversation["id"], title, 0, 0, now, now),
            )
            conn.commit()
        return conversation

    def list_conversations(self, include_archived: bool = True) -> list[dict]:
        sql = "SELECT * FROM conversations"
        if not include_archived:
            sql += " WHERE archived = 0"
        sql += " ORDER BY pinned DESC, updated_at DESC"
        with self._connection() as conn:
            return [dict(row) for row in conn.execute(sql).fetchall()]

    def update_conversation(self, conversation_id: str, **fields) -> dict:
        allowed = {k: v for k, v in fields.items() if k in {"title", "pinned", "archived"}}
        if allowed:
            assignments = ",".join(f"{key} = ?" for key in allowed)
            with self._connection() as conn:
                conn.execute(
                    f"UPDATE conversations SET {assignments}, updated_at = ? WHERE id = ?",
                    [*allowed.values(), _now(), conversation_id],
                )
                conn.commit()
        return self.get_conversation(conversation_id)

    def get_conversation(self, conversation_id: str) -> dict | None:
        return self._get("conversations", conversation_id)

    def delete_conversation(self, conversation_id: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM messages WHERE conversation_id = ?", (conversation_id,))
            conn.execute("DELETE FROM conversations WHERE id = ?", (conversation_id,))
            conn.commit()

    def add_message(self, conversation_id: str, role: str, content: str, meta: dict) -> str:
        message_id = f"m_{uuid.uuid4().hex[:12]}"
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO messages VALUES (?,?,?,?,?,?)",
                (message_id, conversation_id, role, content, json.dumps(meta), _now()),
            )
            conn.execute(
                "UPDATE conversations SET updated_at = ? WHERE id = ?", (_now(), conversation_id)
            )
            conn.commit()
        return message_id

    def list_messages(self, conversation_id: str) -> list[dict]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT id,role,content,meta,created_at FROM messages "
                "WHERE conversation_id = ? ORDER BY created_at, rowid", (conversation_id,)
            ).fetchall()
        return [{**dict(row), "meta": json.loads(row["meta"])} for row in rows]

    def append_audit(self, conversation_id: str, payload: dict) -> str:
        with self._connection() as conn:
            row = conn.execute("SELECT hash FROM audit ORDER BY seq DESC LIMIT 1").fetchone()
            previous = row["hash"] if row else GENESIS
            digest = compute_hash(previous, payload)
            conn.execute(
                "INSERT INTO audit(conversation_id,prev_hash,hash,payload,created_at) "
                "VALUES (?,?,?,?,?)",
                (conversation_id, previous, digest, json.dumps(payload), _now()),
            )
            conn.commit()
        return digest

    def audit_entries(self, conversation_id: str) -> list[dict]:
        with self._connection() as conn:
            return [dict(row) for row in conn.execute(
                "SELECT seq,conversation_id,prev_hash,hash,payload,created_at FROM audit "
                "WHERE conversation_id = ? ORDER BY seq", (conversation_id,)
            ).fetchall()]

    def verify_audit(self) -> bool:
        with self._connection() as conn:
            rows = conn.execute("SELECT prev_hash,hash,payload FROM audit ORDER BY seq").fetchall()
        return verify_chain([dict(row) for row in rows])

    def save_summary(self, conversation_id: str, summary: str) -> None:
        with self._connection() as conn:
            conn.execute(
                "INSERT INTO conversation_summaries(conversation_id,summary,updated_at) "
                "VALUES (?,?,?) ON CONFLICT(conversation_id) DO UPDATE SET "
                "summary=excluded.summary, updated_at=excluded.updated_at",
                (conversation_id, summary, _now()),
            )
            conn.commit()

    def summary_count(self) -> int:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT COUNT(*) AS n FROM conversation_summaries "
                "WHERE length(trim(summary)) > 0"
            ).fetchone()
            return int(row["n"])

    def get_summary(self, conversation_id: str) -> str:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT summary FROM conversation_summaries WHERE conversation_id = ?",
                (conversation_id,),
            ).fetchone()
            return row["summary"] if row else ""

    def document_preview(self, doc_id: str, chars: int = 400) -> str:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT text FROM chunks WHERE doc_id = ? ORDER BY seq LIMIT 1",
                (doc_id,),
            ).fetchone()
            return row["text"][:chars] if row else ""

    def chunk_dimensions(self) -> set[int]:
        with self._connection() as conn:
            rows = conn.execute("SELECT vector FROM chunks WHERE vector IS NOT NULL").fetchall()
        return {len(array.array("f", row["vector"])) for row in rows}

    def reembed_document(self, doc_id: str, embedder) -> int:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT id,text FROM chunks WHERE doc_id = ? ORDER BY seq", (doc_id,)
            ).fetchall()
            if not rows:
                return 0
            vectors = embedder.embed_batch([row["text"] for row in rows])
            conn.executemany(
                "UPDATE chunks SET vector = ? WHERE id = ?",
                [
                    (_encode(vector), row["id"])
                    for row, vector in zip(rows, vectors)
                ]
            )
            conn.commit()
            return len(rows)

    def reembed_all(self, embedder) -> int:
        total = 0
        for document in self.list_documents():
            total += self.reembed_document(document["id"], embedder)
        return total

    def stats(self) -> dict:
        with self._connection() as conn:
            counts = {}
            for table in ("documents", "chunks", "conversations", "messages", "audit"):
                counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
        return counts
