"""Orquestación: seguridad -> recuperación -> generación -> verificación -> auditoría."""

import hashlib
import json
import re
import uuid
from pathlib import Path

from .agents import GenerationAgent, RetrievalAgent, SafetyAgent, SupervisorAgent
from .context import compose_memory
from .agent import AgentCoordinator
from .config import Settings
from .domain import DISCLAIMERS, MODES, SOURCE_AUTHORITY
from .embeddings import HashEmbedder, LlamaEmbedder
from .ingest import fetch_text, upsert_document
from .llm import EvidenceGenerator, LlamaGenerator
from .memory import ShortTermMemory, MediumTermMemory, PersistentNotebook
from .safety import RiskCatalog
from .store import Store
from .text import chunk_text, classify_intent, clean_source_text, fold


class PsicoIA:
    def __init__(self, settings=None, store=None, embedder=None, generator=None,
                 deep_generator=None, quality_generator=None, catalog=None) -> None:
        self.settings = settings or Settings.load()
        self.store = store or Store(self.settings.db_path)
        self.store.initialize()
        self.embedder = embedder or self._make_embedder()
        self.generator = generator if generator is not None else LlamaGenerator(
            self.settings.llama_url, self.settings.model
        )
        self.deep_generator = deep_generator if deep_generator is not None else LlamaGenerator(
            self.settings.deep_url, self.settings.deep_model, timeout=180.0, max_tokens=1400
        )
        self.quality_generator = quality_generator if quality_generator is not None else LlamaGenerator(
            self.settings.quality_url, self.settings.quality_model, timeout=180.0, max_tokens=1600
        )
        self.catalog = catalog or RiskCatalog.from_file(self.settings.catalog_path)
        self.evidence = EvidenceGenerator()
        self.safety_agent = SafetyAgent(self.catalog)
        self.retrieval_agent = RetrievalAgent(self.embedder, self.store)
        self.generation_agent = GenerationAgent(
            self.generator, self.evidence, self.settings.model,
            self.deep_generator, self.settings.deep_model,
            self.quality_generator, self.settings.quality_model,
        )
        self.supervisor = SupervisorAgent(self.safety_agent, self.retrieval_agent, self.generation_agent)
        self.agent = AgentCoordinator(self)
        self.lenses = self._load_lenses()
        
        # Initialize memory tiers
        self.short_term = ShortTermMemory(max_turns=self.settings.short_term_turns or 20)
        self.medium_term = MediumTermMemory(max_conversations=self.settings.medium_term_conversations or 10)
        self.notebook = PersistentNotebook(self.store, self.embedder) if self.settings.notebook_enabled else None
        
        # If notebook is enabled, ensure table exists and auto-feed from corpus
        if self.notebook:
            self._auto_feed_notebook()

    def _load_lenses(self) -> list[dict]:
        path = self.settings.lenses_path
        if not path.exists():
            return []
        return json.loads(path.read_text(encoding="utf-8")).get("lenses", [])

    def _lens(self, message: str) -> dict | None:
        for lens in self.lenses:
            if re.search(lens["patterns"], fold(message), re.I):
                return lens
        return None

    def _make_embedder(self):
        if self.settings.embedding_mode == "llama":
            if self.settings.embed_url:
                return LlamaEmbedder(self.settings.embed_url, self.settings.embed_model)
            return LlamaEmbedder(self.settings.llama_url, self.settings.model)
        return HashEmbedder()

    def _auto_feed_notebook(self) -> None:
        """Auto-feed initial facts from corpus documents into the notebook on startup."""
        if not self.notebook:
            return
        try:
            docs = self.store.list_documents()
            for doc in docs:
                source = f"doc:{doc['id']}"
                if self.notebook.has_source(source):
                    continue
                self.notebook.add(
                    f"{doc['title']}\n{self.store.document_preview(doc['id'])}", source,
                    tags=[doc["source_type"], "auto-fed"],
                    title=doc["title"], format="documento",
                    meta={"doc_id": doc["id"]},
                )
        except Exception:
            pass  # Best-effort auto-feed; not failing startup

    def _get_notebook_context(self, message: str, top_k: int = 3) -> str:
        """Fetch relevant notebook entries for the given message."""
        if not self.notebook:
            return ""
        return self.notebook.get_context(message, top_k=top_k)

    def ask(self, conversation_id, message, mode="profesional", deep=False, profile="") -> dict:
        self.short_term.add("user", message)
        summary = self.store.get_summary(conversation_id)
        notebook = self.notebook.search(
            message, top_k=self.settings.notebook_context_entries
        ) if self.notebook else []
        history = [
            {"role": row["role"], "content": row["content"]}
            for row in self.store.list_messages(conversation_id)[-self.settings.history_turns:]
            if row["role"] in {"user", "assistant"}
        ]
        memory = compose_memory(summary=summary, notebook=notebook, history=history)

        turn = self.agent.run(
            message, mode, conversation_id, memory=memory, deep=deep, profile=profile,
        )
        report = turn["risk"]
        trace = list(turn["trace"])
        sources = turn["sources"]
        lens = self._lens(message)
        if lens and sources:
            focused = [row for row in sources
                       if row["type"] in lens["source_types"]
                       and row["authority"] >= lens["min_authority"]
                       ]
            if focused:
                sources = focused
                for number, row in enumerate(sources, start=1):
                    row["n"] = number
        answer = turn["answer"]
        evidence_only = turn["evidence_only"]
        model = turn["model"]
        issues = list(turn.get("issues") or [])
        if issues and not evidence_only:
            trace.append({"step": "safety.post", "status": "blocked", "detail": "; ".join(issues)})
            answer = self.evidence.generate(message, sources, mode, memory)
            evidence_only, model = True, "evidence-only"
        else:
            trace.append({"step": "safety.post", "status": "ok", "detail": "invariantes verificadas"})
        result = self._finish(
            conversation_id, message, answer,
            self.generation_agent.hypotheses(sources), sources, report, trace,
            evidence_only, model, mode,
        )
        result["lens"] = {"id": lens["id"], "label": lens["label"]} if lens else None
        self._remember(conversation_id, message, answer, evidence_only)
        self.short_term.add("assistant", answer)
        return result

    def _remember(self, conversation_id: str, message: str, answer: str,
                  evidence_only: bool) -> None:
        """Resumen persistente (medio/largo plazo) y nota del cuaderno."""
        if classify_intent(message) in {
            "greeting", "thanks", "farewell", "identity", "capabilities",
            "followup", "smalltalk",
        }:
            return
        previous = self.store.get_summary(conversation_id)
        summary = f"{previous} Usuario: {message} Asistente: {answer[:400]}".strip()
        summary = summary[-self.settings.summary_chars:]
        self.store.save_summary(conversation_id, summary)
        if self.notebook:
            keep = max(200, min(800, self.settings.summary_chars))
            self.notebook.replace(summary[-keep:], f"conv:{conversation_id}:summary",
                                  tags=["resumen", "auto"])

    def _finish(self, conversation_id, message, answer, hypotheses, sources,
                report, trace, evidence_only, model, mode=""):
        message_sha = hashlib.sha256(message.encode("utf-8")).hexdigest()[:16]
        chain_hash = self.store.append_audit(conversation_id, {
            "event": "ask", "conversation_id": conversation_id, "message_sha": message_sha,
            "sources": [s["id"] for s in sources], "risk": report.level,
            "evidence_only": evidence_only,
        })
        trace.append({"step": "audit", "status": "ok", "detail": chain_hash[:16]})
        source_ids = [s["id"] for s in sources]
        self.store.add_message(conversation_id, "user", message, {"risk": report.level})
        message_id = self.store.add_message(conversation_id, "assistant", answer,
                                            {"sources": source_ids, "audit_hash": chain_hash})
        # El resumen persistente se mantiene una sola vez por conversación en
        # _remember(); no se duplica una entrada por respuesta.

        return {
            "message_id": message_id, "answer": answer, "hypotheses": hypotheses,
            "sources": sources, "trace": trace,
            "risk": {"level": report.level, "signals": list(report.signals),
                     "action": report.action, "message": report.message,
                     "resources": report.resources},
            "disclaimers": list(DISCLAIMERS), "audit_hash": chain_hash,
            "evidence_only": evidence_only, "model": model,
        }

    def ingest(self, path, source_type, title, url="", evidence_level="",
               jurisdiction="", year="", doc_id=None) -> dict:
        if source_type not in SOURCE_AUTHORITY:
            raise ValueError(f"tipo de fuente desconocido: {source_type}")
        text = clean_source_text(Path(path).read_text(encoding="utf-8", errors="replace"))
        parts = chunk_text(text)
        if not parts:
            raise ValueError("documento vacío")
        vectors = self.embedder.embed_batch(parts)
        doc = {
            "id": doc_id or f"doc_{uuid.uuid4().hex[:12]}", "title": title,
            "source_type": source_type, "authority": SOURCE_AUTHORITY[source_type],
            "evidence_level": evidence_level, "url": url,
            "jurisdiction": jurisdiction, "year": year,
        }
        self.store.add_document(doc, [
            {"text": part, "vector": vector} for part, vector in zip(parts, vectors)
        ])
        if self.notebook and not self.notebook.has_source(f"doc:{doc['id']}"):
            self.notebook.add(
                f"{title}\n{text[:400]}", f"doc:{doc['id']}",
                tags=[source_type, "auto-fed"], title=title, format="documento",
                meta={"doc_id": doc["id"]},
            )
        return {"ok": True, "doc_id": doc["id"], "chunks": len(parts)}

    def bootstrap_corpus(self) -> int:
        manifest_path = self.settings.corpus_dir / "manifest.json"
        if not manifest_path.exists():
            return 0
        entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        known = {d["id"] for d in self.store.list_documents()}
        count = 0
        for entry in entries:
            if entry.get("id") in known:
                continue
            path = self.settings.corpus_dir / entry["file"]
            if not path.exists():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            doc = {key: entry[key] for key in (
                "id", "title", "source_type", "url", "evidence_level",
                "jurisdiction", "year") if key in entry}
            result = upsert_document(self.store, doc, text, self.embedder)
            if result["action"] == "added":
                count += 1
                # Auto-add to notebook
                if self.notebook:
                    self.notebook.add(
                        entry.get("title", ""), f"doc:{entry.get('id', '')}",
                        tags=[entry.get('source_type', 'unknown'), 'corpus'],
                        title=entry.get("title", ""), format="documento",
                        meta={"doc_id": entry.get("id", "")},
                    )
        self.ensure_embeddings()
        return count

    def ensure_embeddings(self) -> bool:
        """Re-embeds all chunks when the vector dimension no longer matches."""
        dimension = len(self.embedder.embed("probing dimension"))
        if self.store.chunk_dimensions() == {dimension}:
            return False
        self.store.reembed_all(self.embedder)
        return True

    def _fetch_entry(self, entry: dict) -> str:
        url = entry.get("url", "")
        if entry.get("local_only") or not url.startswith(("http://", "https://")):
            return fetch_text({**entry, "url": ""}, self.settings.corpus_dir)
        return fetch_text(entry, self.settings.corpus_dir)

    def refresh_corpus(self, only: list[str] | None = None) -> dict:
        """Re-fetch y re-inserta solo fuentes cuyo contenido cambió."""
        manifest_path = self.settings.corpus_dir / "manifest.json"
        report = {"added": 0, "updated": 0, "unchanged": 0, "failed": []}
        if not manifest_path.exists():
            return report
        for entry in json.loads(manifest_path.read_text(encoding="utf-8")):
            if only and entry.get("id") not in only:
                continue
            try:
                text = self._fetch_entry(entry)
                doc = {key: entry[key] for key in (
                    "id", "title", "source_type", "url", "evidence_level",
                    "jurisdiction", "year") if key in entry}
                result = upsert_document(self.store, doc, text, self.embedder)
                report[result["action"]] += 1
                # Auto-add to notebook if added/updated
                if result["action"] in ("added", "updated") and self.notebook:
                    self.notebook.add(entry.get("title", ""), f"doc:{entry.get('id', '')}",
                                     tags=[entry.get('source_type', 'unknown'), 'corpus'])
            except Exception as error:
                report["failed"].append({"id": entry.get("id"), "error": str(error)})
        return report

    def config_payload(self) -> dict:
        return {
            "modes": [{"id": key, "label": value} for key, value in MODES.items()],
            "source_types": [{"id": key, "authority": value}
                             for key, value in SOURCE_AUTHORITY.items()],
            "profiles": self.profiles_payload(),
            "disclaimers": list(DISCLAIMERS),
            "lenses": [{"id": lens["id"], "label": lens["label"]} for lens in self.lenses],
            # Memory tier settings
            "memory": {
                "short_term_turns": self.settings.short_term_turns or 20,
                "medium_term_conversations": self.settings.medium_term_conversations or 10,
                "history_turns": self.settings.history_turns,
                "summary_chars": self.settings.summary_chars,
                "notebook_context_entries": self.settings.notebook_context_entries,
                "notebook_enabled": self.settings.notebook_enabled,
            }
        }

    def profiles_payload(self) -> list[dict]:
        return [
            {"id": "base", "label": "Rápido", "model": self.settings.model,
             "available": self.generator.available()},
            {"id": "thinking", "label": "Profundo", "model": self.settings.deep_model,
             "available": self.deep_generator.available()},
            {"id": "quality", "label": "Máxima calidad", "model": self.settings.quality_model,
             "available": self.quality_generator.available()},
        ]