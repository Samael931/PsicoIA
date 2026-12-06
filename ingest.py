"""Ingesta verificable: URL o archivo local, HTML o PDF, con hash de contenido."""

import hashlib
import html as html_lib
import re
from datetime import datetime, timezone
from pathlib import Path

import httpx

from .domain import SOURCE_AUTHORITY
from .text import chunk_text, clean_source_text


def extract_html(source: str) -> str:
    text = re.sub(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>", " ", source)
    text = re.sub(r"(?i)<br\s*/?>|</p>|</div>|</li>|</h[1-6]>", "\n", text)
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"[ \t]+", " ", html_lib.unescape(text))
    return re.sub(r"\n\s*\n+", "\n\n", text).strip()


def extract_pdf(data: bytes) -> str:
    import pymupdf

    with pymupdf.open(stream=data, filetype="pdf") as document:
        return "\n\n".join(page.get_text() for page in document)


def content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fetch_text(entry: dict, base_dir: Path, timeout: float = 30.0) -> str:
    """Descarga una URL o lee un archivo local y devuelve texto plano."""
    url = entry.get("url", "")
    if url.startswith(("http://", "https://")):
        response = httpx.get(url, timeout=timeout, follow_redirects=True)
        response.raise_for_status()
        data = response.content
        content_type = response.headers.get("content-type", "")
    else:
        path = base_dir / entry["file"]
        data = path.read_bytes()
        content_type = "application/pdf" if path.suffix.lower() == ".pdf" else "text/plain"
    if "pdf" in content_type.lower() or data[:4] == b"%PDF":
        return extract_pdf(data)
    return extract_html(data.decode("utf-8", errors="replace"))


def upsert_document(store, doc: dict, text: str, embedder) -> dict:
    """Inserta o reemplaza solo si el contenido cambió; nunca duplica chunks."""
    digest = content_hash(text)
    existing = store.get_document(doc["id"])
    if existing and existing.get("content_hash") == digest:
        return {"action": "unchanged", "doc_id": doc["id"], "chunks": 0}
    parts = chunk_text(clean_source_text(text))
    if not parts:
        raise ValueError("documento vacío")
    vectors = embedder.embed_batch(parts)
    chunks = [{"text": part, "vector": vector} for part, vector in zip(parts, vectors)]
    document = {
        **doc,
        "authority": doc.get("authority", SOURCE_AUTHORITY.get(doc["source_type"], 1)),
        "content_hash": digest,
        "retrieved_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    store.replace_document(document, chunks)
    return {
        "action": "updated" if existing else "added",
        "doc_id": doc["id"], "chunks": len(chunks),
    }
