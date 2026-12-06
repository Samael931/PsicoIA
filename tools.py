"""Herramientas que el modelo puede invocar (tool calling) y su ejecutor local."""

import json

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "function": {
            "name": "search_corpus",
            "description": (
                "Busca fragmentos en el corpus psicológico y normativo. "
                "Usa esta herramienta antes de afirmar un dato, una norma o una guía."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Consulta de búsqueda"},
                    "top_k": {"type": "integer", "minimum": 1, "maximum": 8, "default": 4},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_sources",
            "description": "Lista los documentos disponibles en el corpus con autoridad y tipo.",
            "parameters": {"type": "object", "properties": {}},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "recall_memory",
            "description": (
                "Recupera notas persistentes de conversaciones anteriores que puedan "
                "ser relevantes para el usuario. No sustituye fuentes del corpus."
            ),
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string", "description": "Tema o nombre"}},
                "required": ["query"],
            },
        },
    },
]


class ToolExecutor:
    """Ejecuta herramientas locales de forma segura y serializable."""

    def __init__(self, service) -> None:
        self.service = service

    def run(self, name: str, arguments: dict) -> dict:
        try:
            if name == "search_corpus":
                query = str(arguments.get("query", ""))[:400]
                if not query.strip():
                    return {"ok": False, "error": "query vacía"}
                retrieval = getattr(self.service, "retrieval", None) or self.service.retrieval_agent
                top_k = max(1, min(8, int(arguments.get("top_k") or 4)))
                rows = retrieval.search(query, top_k=top_k)
                return {
                    "ok": True,
                    "results": [
                        {
                            "n": index,
                            "doc_id": row.get("doc_id"),
                            "title": row.get("title"),
                            "type": row.get("source_type"),
                            "authority": row.get("authority"),
                            "snippet": row.get("text", "")[:500],
                        }
                        for index, row in enumerate(rows, start=1)
                    ],
                }
            if name == "list_sources":
                return {
                    "ok": True,
                    "sources": [
                        {
                            "id": row.get("id"),
                            "title": row.get("title"),
                            "type": row.get("source_type"),
                            "authority": row.get("authority"),
                        }
                        for row in self.service.store.list_documents()
                    ],
                }
            if name == "recall_memory":
                if not self.service.notebook:
                    return {"ok": True, "results": []}
                query = str(arguments.get("query", ""))[:300]
                return {
                    "ok": True,
                    "results": [
                        {"text": entry.get("text", "")[:500], "source": entry.get("source")}
                        for entry in self.service.notebook.search(query, top_k=3)
                    ],
                }
            return {"ok": False, "error": f"herramienta desconocida: {name}"}
        except Exception as error:  # nunca romper la respuesta por una herramienta
            return {"ok": False, "error": str(error)}

    @staticmethod
    def encode(arguments) -> str:
        return json.dumps(arguments or {}, ensure_ascii=False)