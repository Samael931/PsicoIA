"""API REST: FastAPI, mismo proceso que sirve el frontend."""

import secrets
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from . import __version__
from .domain import MODES
from .notebook_artifacts import (
    has_hierarchy,
    render_view_html,
    title_from_markdown,
    tree_from_markdown,
)
from .service import PsicoIA


class ChatRequest(BaseModel):
    conversation_id: str
    message: str
    mode: str = "profesional"
    deep: bool = False
    profile: str = ""


PROFILES = {"", "base", "thinking", "quality"}


class ConversationPatch(BaseModel):
    title: str | None = None
    pinned: bool | None = None
    archived: bool | None = None


class NotebookGenerateRequest(BaseModel):
    kind: str = "mapa"
    prompt: str = ""
    save: bool = True


_NOTEBOOK_TITLES = {
    "mapa": "Mapa",
    "mapa_mental": "Mapa mental",
    "resumen": "Resumen",
    "documento": "Documento",
}


def _first_line(entry: dict) -> str:
    """Tema legible de una nota: primera línea con contenido, sin metadatos."""
    text = str(entry.get("text") or "").strip()
    for line in text.splitlines():
        line = line.strip().lstrip("#-*").strip()
        if line:
            return line[:300]
    return "Eje sin contenido"


def _notebook_fallback(kind: str, entries: list[dict]) -> str:
    if not entries:
        return "El cuaderno no tiene notas para generar este contenido. Conserva una conversación o agrega una nota."
    title = _NOTEBOOK_TITLES.get(kind, "Contenido")
    lines = [f"# {title} desde el cuaderno", ""]
    if kind in {"mapa", "mapa_mental"}:
        lines.extend(["## Ejes", ""])
        for index, entry in enumerate(entries[:8], start=1):
            lines.append(f"{index}. {_first_line(entry)}")
        lines.extend([
            "",
            "_Estructura local a partir de las notas. Amplía el prompt o usa el "
            "modelo para profundizar sin inventar fuentes._",
        ])
    elif kind == "resumen":
        lines.extend(["## Puntos clave", ""])
        for index, entry in enumerate(entries[:8], start=1):
            lines.append(f"{index}. {_first_line(entry)}")
        lines.extend([
            "",
            "_Resumen local: puntos de referencia, no sustituye la síntesis del modelo._",
        ])
    else:
        lines.extend(["## Contenido", ""])
        for index, entry in enumerate(entries[:8], start=1):
            lines.extend([f"### Nota {index}", str(entry.get("text") or "")[:1200], ""])
    return "\n".join(lines)


def _notebook_context(entries: list[dict]) -> str:
    return "\n\n".join(
        f"[{index}] ({entry.get('source', '')}) {entry.get('text', '')[:900]}"
        for index, entry in enumerate(entries, start=1)
    ) or "(sin notas)"


def _generator_available(generator) -> bool:
    if generator is None:
        return False
    value = getattr(generator, "available", True)
    return bool(value() if callable(value) else value)


def _no_cache_middleware(app: FastAPI) -> None:
    @app.middleware("http")
    async def no_cache(request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
        return response


def _upload_limit_middleware(app: FastAPI, settings) -> None:
    """Rechaza subidas declaradas por encima del límite antes de leer el cuerpo.

    El route de ingesta vuelve a comprobar el tamaño real; este guardia evita
    cargar en memoria un archivo enorme cuando el cliente anuncia su tamaño.
    """
    limit = int(settings.max_upload_bytes)
    # margen para cabeceras y campos del multipart
    declared_limit = limit + 64 * 1024

    @app.middleware("http")
    async def limit_upload(request, call_next):
        if request.url.path == "/api/documents/ingest":
            length = request.headers.get("content-length", "").strip()
            if length.isdigit() and int(length) > declared_limit:
                return JSONResponse(
                    {"detail": f"archivo demasiado grande (máximo {limit} bytes)"},
                    status_code=413,
                )
        return await call_next(request)


def _api_token_middleware(app: FastAPI, settings) -> None:
    """Protege /api/* cuando PSICOIA_API_TOKEN está definido.

    Acepta `Authorization: Bearer`, `X-API-Token` o `?token=` (este último para
    enlaces directos del cuaderno y descargas). Sin token configurado no cambia
    el comportamiento local.
    """
    expected = (settings.api_token or "").strip()
    if not expected:
        return

    @app.middleware("http")
    async def require_api_token(request, call_next):
        if request.method == "OPTIONS" or not request.url.path.startswith("/api/"):
            return await call_next(request)
        authorization = request.headers.get("authorization", "")
        supplied = ""
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        supplied = (
            supplied
            or request.headers.get("x-api-token", "").strip()
            or request.query_params.get("token", "").strip()
        )
        if not secrets.compare_digest(supplied, expected):
            return JSONResponse(
                {"detail": "token de API requerido"},
                status_code=401,
                headers={"WWW-Authenticate": "Bearer"},
            )
        return await call_next(request)


def _cors_settings(settings) -> dict:
    origins = list(settings.cors_origins)
    if "*" in origins:
        return {"allow_origins": ["*"], "allow_origin_regex": None}
    if origins:
        return {"allow_origins": origins, "allow_origin_regex": None}
    # Por defecto solo el equipo local. Un despliegue remoto debe declarar
    # explícitamente PSICOIA_CORS_ORIGINS.
    return {
        "allow_origins": [],
        "allow_origin_regex": r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
    }


def register_catalog_routes(app: FastAPI, service: PsicoIA) -> None:
    @app.get("/health")
    def health():
        counts = service.store.stats()
        return {
            "status": "ok", "version": __version__,
            "corpus": {"documents": counts["documents"], "chunks": counts["chunks"]},
            "model": {"available": service.generator.available(), "mode": service.settings.model},
            "embeddings": {
                "mode": service.settings.embedding_mode,
                "url": service.settings.embed_url,
                "model": service.settings.embed_model,
            },
            "memory": {
                "notebook_enabled": bool(service.notebook),
                "notebook_entries": service.notebook.count() if service.notebook else 0,
                "short_term_turns": len(getattr(service.short_term, "turns", [])),
                "short_term_limit": service.settings.short_term_turns,
                "medium_term_summaries": service.store.summary_count(),
            },
            "audit": {"chain_valid": service.store.verify_audit(), "events": counts["audit"]},
        }

    @app.get("/api/config")
    def config():
        return service.config_payload()

    @app.get("/api/sources")
    def sources():
        return service.store.list_documents()

    @app.post("/api/corpus/refresh")
    def refresh(payload: dict | None = None):
        return service.refresh_corpus((payload or {}).get("only"))

    @app.post("/api/corpus/reembed")
    def reembed():
        return {"ok": True, "chunks": service.store.reembed_all(service.embedder)}

    @app.post("/api/documents/ingest")
    async def ingest(file: UploadFile = File(...), source_type: str = Form(...),
                     title: str = Form(...), url: str = Form(""),
                     evidence_level: str = Form("")):
        contenido = await file.read()
        if len(contenido) > service.settings.max_upload_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"archivo demasiado grande (máximo {service.settings.max_upload_bytes} bytes)",
            )
        target_dir = service.settings.base_dir / "data" / "uploads"
        target_dir.mkdir(parents=True, exist_ok=True)
        target = target_dir / Path(file.filename or "documento.txt").name
        target.write_bytes(contenido)
        try:
            return service.ingest(target, source_type, title, url, evidence_level)
        except ValueError as error:
            raise HTTPException(status_code=400, detail=str(error)) from error

    @app.get("/api/conversations")
    def conversations(include_archived: bool = True):
        return service.store.list_conversations(include_archived)

    @app.post("/api/conversations")
    def create_conversation(payload: dict | None = None):
        title = (payload or {}).get("title") or "Nueva conversación"
        return service.store.create_conversation(title)

    @app.patch("/api/conversations/{conversation_id}")
    def patch_conversation(conversation_id: str, payload: ConversationPatch):
        fields = payload.model_dump(exclude_none=True)
        updated = service.store.update_conversation(conversation_id, **fields)
        if updated is None:
            raise HTTPException(status_code=404, detail="conversación no encontrada")
        return updated

    @app.delete("/api/conversations/{conversation_id}")
    def delete_conversation(conversation_id: str):
        service.store.delete_conversation(conversation_id)
        return {"ok": True}

    @app.get("/api/conversations/{conversation_id}/messages")
    def messages(conversation_id: str):
        return service.store.list_messages(conversation_id)

    @app.post("/api/chat")
    def chat(payload: ChatRequest):
        # Validate conversation exists
        if service.store.get_conversation(payload.conversation_id) is None:
            raise HTTPException(status_code=404, detail="conversación no encontrada")
        if payload.mode not in MODES:
            raise HTTPException(status_code=400, detail="modo desconocido")
        if payload.profile not in PROFILES:
            raise HTTPException(status_code=400, detail="perfil de modelo desconocido")
        return service.ask(payload.conversation_id, payload.message, payload.mode,
                           payload.deep, payload.profile)

    @app.get("/api/audit/{conversation_id}")
    def audit(conversation_id: str):
        return service.store.audit_entries(conversation_id)

    @app.get("/api/stats")
    def stats():
        counts = service.store.stats()
        aggregate = dict(counts) if counts["messages"] >= 5 else {"suprimido": "k < 5"}
        return {"totals": counts, "aggregate": aggregate}

    @app.get("/api/notebook")
    def notebook(query: str = "", limit: int = 100):
        if not service.notebook:
            return {"enabled": False, "entries": 0, "results": []}
        limpio = query.strip()
        if limpio:
            results = service.notebook.search(
                limpio, top_k=max(1, min(100, limit))
            )
        else:
            results = service.notebook.list(limit=max(1, min(500, limit)))
        return {
            "enabled": True,
            "entries": service.notebook.count(),
            "results": results,
            "query": limpio,
        }

    @app.get("/api/notebook/export")
    def notebook_export_download():
        if not service.notebook:
            texto = "# Cuaderno PsicoIA\n\nEl cuaderno está deshabilitado.\n"
            return Response(
                texto,
                media_type="text/markdown; charset=utf-8",
                headers={"Content-Disposition": 'attachment; filename="psicoia-cuaderno.md"'},
            )
        return Response(
            service.notebook.export_single(),
            media_type="text/markdown; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="psicoia-cuaderno.md"'},
        )

    @app.get("/api/notebook/{entry_id}")
    def notebook_entry(entry_id: str):
        if not service.notebook:
            raise HTTPException(status_code=404, detail="cuaderno no disponible")
        entry = service.notebook.get(entry_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="entrada no encontrada")
        return entry

    @app.get("/api/notebook/{entry_id}/mindmap.json")
    def notebook_mindmap(entry_id: str):
        if not service.notebook:
            raise HTTPException(status_code=404, detail="cuaderno no disponible")
        entry = service.notebook.get(entry_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="entrada no encontrada")
        title = entry.get("title") or title_from_markdown(entry["text"], "Cuaderno")
        return {
            "id": entry["id"],
            "title": title,
            "format": entry.get("format") or "markdown",
            "tree": tree_from_markdown(entry["text"], title),
        }

    @app.get("/api/notebook/{entry_id}/view")
    def notebook_view(entry_id: str):
        if not service.notebook:
            raise HTTPException(status_code=404, detail="cuaderno no disponible")
        entry = service.notebook.get(entry_id)
        if entry is None:
            raise HTTPException(status_code=404, detail="entrada no encontrada")
        return Response(
            render_view_html(entry),
            media_type="text/html; charset=utf-8",
            headers={
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "Content-Security-Policy": (
                    "default-src 'none'; style-src 'unsafe-inline'; "
                    "script-src 'unsafe-inline'; img-src data: blob:"
                ),
            },
        )

    @app.post("/api/notebook/generate")
    def notebook_generate(payload: NotebookGenerateRequest):
        if not service.notebook:
            raise HTTPException(status_code=409, detail="cuaderno no disponible")
        kind = payload.kind.strip().lower()
        if kind not in {"mapa", "mapa_mental", "resumen", "documento"}:
            raise HTTPException(status_code=400, detail="tipo no soportado")

        query = payload.prompt.strip() or kind
        entries = service.notebook.search(query, top_k=8, min_score=0.2)
        if kind in {"mapa", "mapa_mental"}:
            # Un mapa necesita material temático estable: preferimos documentos
            # del corpus antes que resúmenes de conversación o mapas ya generados.
            corpus_entries = [
                entry for entry in entries
                if str(entry.get("source", "")).startswith("doc:")
                and not str(entry.get("source", "")).startswith("doc:generacion:")
            ]
            entries = corpus_entries or [
                {
                    "id": f"doc:{doc['id']}",
                    "text": f"{doc.get('title', '')}\n{service.store.document_preview(doc['id'])}",
                    "source": f"doc:{doc['id']}",
                    "tags": doc.get("source_type", ""),
                }
                for doc in service.store.list_documents()
            ]
        if not entries:
            entries = service.notebook.list(8)

        answer = ""
        evidence_only = True
        generator = service.generator
        if kind in {"mapa", "mapa_mental"}:
            system_prompt = (
                "Redacta en español, en Markdown, a partir solo de las notas del cuaderno. "
                "Produce un mapa jerárquico: título raíz con '#', ramas con '##' y "
                "sub-ramas con '###'. Agrupa ideas afines y evita repetir fragmentos "
                "crudos. No inventes datos ni cites fuentes externas; si las notas no "
                "alcanzan, añade una sección de limitaciones."
            )
        else:
            system_prompt = (
                "Redacta en español, en Markdown, a partir solo de las notas del cuaderno. "
                "No inventes datos ni cites fuentes externas. Si las notas no alcanzan, "
                "dilo en una sección de limitaciones. Usa encabezados, listas y tablas "
                "cuando aporten claridad."
            )
        if _generator_available(generator) and hasattr(generator, "complete"):
            try:
                content, calls = generator.complete(
                    [
                        {
                            "role": "system",
                            "content": system_prompt,
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Tipo: {kind}\nSolicitud: {payload.prompt.strip() or 'usa las notas del cuaderno'}\n\n"
                                f"Notas del cuaderno:\n{_notebook_context(entries)}"
                            ),
                        },
                    ],
                    tools=None,
                    max_tokens=1800,
                )
                if isinstance(content, str) and content.strip() and not calls:
                    answer = content.strip()
                    evidence_only = False
            except Exception:
                answer = ""
        if not answer:
            answer = _notebook_fallback(kind, entries)
        elif kind in {"mapa", "mapa_mental"} and not has_hierarchy(answer):
            # El modelo pudo devolver prosa; un mapa necesita jerarquía.
            answer = _notebook_fallback(kind, entries)
            evidence_only = True

        title = title_from_markdown(answer, _NOTEBOOK_TITLES.get(kind, "Contenido"))
        tree = tree_from_markdown(answer, title)
        source_list = [
            {"id": item.get("id"), "source": item.get("source")}
            for item in entries[:6]
        ]

        entry = None
        if payload.save:
            source = f"doc:generacion:{datetime.now(timezone.utc).isoformat(timespec='microseconds')}"
            entry_id = service.notebook.add(
                answer,
                source,
                tags=[kind, "generado"],
                title=title,
                format=kind,
                meta={"kind": kind, "sources": source_list, "evidence_only": evidence_only},
            )
            entry = service.notebook.get(entry_id)

        return {
            "answer": answer,
            "kind": kind,
            "title": title,
            "format": kind,
            "tree": tree,
            "evidence_only": evidence_only,
            "entry": entry,
            "sources": source_list,
        }

    @app.post("/api/notebook/export")
    def notebook_export(payload: dict | None = None):
        if not service.notebook:
            return {"ok": False, "enabled": False, "files": 0}
        target = (service.settings.base_dir / "data" / "notebook" / "open_notebook")
        files = service.notebook.export_markdown(target)
        return {"ok": True, "enabled": True, "files": files, "dir": str(target)}


def create_app(service: PsicoIA) -> FastAPI:
    app = FastAPI(title="PsicoIA", version=__version__)
    app.add_middleware(
        CORSMiddleware,
        allow_methods=["GET", "POST", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-API-Token"],
        **_cors_settings(service.settings),
    )
    _no_cache_middleware(app)
    _upload_limit_middleware(app, service.settings)
    _api_token_middleware(app, service.settings)
    register_catalog_routes(app, service)

    frontend = service.settings.base_dir / "frontend"
    if frontend.is_dir():
        app.mount("/", StaticFiles(directory=str(frontend), html=True), name="frontend")
    return app