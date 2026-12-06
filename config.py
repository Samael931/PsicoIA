"""Configuración centralizada: una sola decisión por variable."""

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    base_dir: Path
    db_path: Path
    corpus_dir: Path
    catalog_path: Path
    lenses_path: Path
    llama_url: str
    model: str
    deep_url: str
    deep_model: str
    quality_url: str
    quality_model: str
    embedding_mode: str
    port: int
    top_k: int
    notebook_enabled: bool = True
    short_term_turns: int = 20
    medium_term_conversations: int = 10
    history_turns: int = 6
    summary_chars: int = 900
    notebook_context_entries: int = 2
    embed_url: str = ""
    embed_model: str = ""
    host: str = "127.0.0.1"
    api_token: str = ""
    cors_origins: tuple[str, ...] = ()
    ssl_certfile: str = ""
    ssl_keyfile: str = ""
    max_upload_bytes: int = 25 * 1024 * 1024

    @classmethod
    def load(cls, base: str | None = None) -> "Settings":
        root = Path(base or os.getenv("PSICOIA_HOME", str(ROOT))).resolve()
        return cls(
            base_dir=root,
            db_path=Path(os.getenv("PSICOIA_DB", str(root / "data" / "psicoia.db"))),
            corpus_dir=Path(os.getenv("PSICOIA_CORPUS", str(root / "data" / "corpus"))),
            catalog_path=ROOT / "config" / "risk_catalog.json",
            lenses_path=ROOT / "config" / "topic_lenses.json",
            llama_url=os.getenv("PSICOIA_LLAMA_URL", "http://127.0.0.1:8090"),
            model=os.getenv("PSICOIA_MODEL", "qwen3-4b"),
            deep_url=os.getenv("PSICOIA_DEEP_URL", "http://127.0.0.1:8092"),
            deep_model=os.getenv("PSICOIA_DEEP_MODEL", "qwen3-4b-thinking"),
            quality_url=os.getenv("PSICOIA_QUALITY_URL", "http://127.0.0.1:8093"),
            quality_model=os.getenv("PSICOIA_QUALITY_MODEL", "qwen3-8b"),
            embedding_mode=os.getenv("PSICOIA_EMBEDDINGS", "hash"),
            port=int(os.getenv("PSICOIA_PORT", "8091")),
            top_k=int(os.getenv("PSICOIA_TOP_K", "5")),
            notebook_enabled=os.getenv("PSICOIA_NOTEBOOK_ENABLED", "true").lower() in ("true", "1", "yes"),
            short_term_turns=int(os.getenv("PSICOIA_SHORT_TURN", "20")),
            medium_term_conversations=int(os.getenv("PSICOIA_MEDIUM_TURN", "10")),
            history_turns=int(os.getenv("PSICOIA_HISTORY_TURNS", "6")),
            summary_chars=int(os.getenv("PSICOIA_SUMMARY_CHARS", "900")),
            notebook_context_entries=int(os.getenv("PSICOIA_NOTEBOOK_CONTEXT", "2")),
            embed_url=os.getenv("PSICOIA_EMBED_URL", ""),
            embed_model=os.getenv("PSICOIA_EMBED_MODEL", ""),
            host=os.getenv("PSICOIA_HOST", "127.0.0.1").strip() or "127.0.0.1",
            api_token=os.getenv("PSICOIA_API_TOKEN", "").strip(),
            cors_origins=tuple(
                item.strip()
                for item in os.getenv("PSICOIA_CORS_ORIGINS", "").split(",")
                if item.strip()
            ),
            ssl_certfile=os.getenv("PSICOIA_SSL_CERTFILE", "").strip(),
            ssl_keyfile=os.getenv("PSICOIA_SSL_KEYFILE", "").strip(),
            max_upload_bytes=max(
                1,
                int(os.getenv("PSICOIA_MAX_UPLOAD_MB", "25")),
            ) * 1024 * 1024,
        )

    @classmethod
    def for_test(cls, tmp: str | Path) -> "Settings":
        root = Path(tmp).resolve()
        return cls(root, root / "psicoia.db", root / "corpus",
                   ROOT / "config" / "risk_catalog.json",
                   ROOT / "config" / "topic_lenses.json",
                   "http://127.0.0.1:8090", "qwen3-4b",
                   "http://127.0.0.1:8092", "qwen3-4b-thinking",
                   "http://127.0.0.1:8093", "qwen3-8b",
                   "hash", 8091, 5, False, 20, 10, 6, 900, 2)