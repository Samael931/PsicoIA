"""Subagentes del copiloto PsicoIA: seguridad, recuperación, generación e hipótesis.

Cada subagente encapsula una etapa del flujo clínico y devuelve resultados
serializables. El `SupervisorAgent` coordina el orden: seguridad -> recuperación ->
generación -> validación.
"""

import inspect

from .domain import DISCLAIMERS, CRISIS_MESSAGE
from .llm import EvidenceGenerator, build_hypotheses
from .retrieval import prepare, rank_candidates
from .safety import (RiskCatalog, RiskReport, ensure_citations, ensure_disclaimer,
                     sanitize_answer, validate_output)
from .text import tokens


class SafetyAgent:
    """Evalúa señales de riesgo y valida salidas. No genera contenido clínico."""

    def __init__(self, catalog: RiskCatalog) -> None:
        self.catalog = catalog

    def assess(self, message: str) -> RiskReport:
        return self.catalog.scan(message)

    def validate(self, answer: str, available_ids: set[int], risk_level: str,
                 sources: list[dict] | None = None) -> list[str]:
        return validate_output(answer, available_ids, risk_level, sources)

    def crisis_answer(self, report: RiskReport) -> str:
        return f"{CRISIS_MESSAGE} {DISCLAIMERS[0]}"


class RetrievalAgent:
    """Recuperación híbrida: semántico + léxico + autoridad, con citas numeradas."""

    def __init__(self, embedder, store) -> None:
        self.embedder = embedder
        self.store = store

    def search(self, message: str, top_k: int = 5) -> list[dict]:
        vector = self.embedder.embed(message)
        candidates = self.store.candidates(tokens(message), limit=30)
        return rank_candidates(prepare(candidates, vector), top_k)


def _generate_with_memory(generator, question, sources, mode, memory: str) -> str:
    """Pasa memoria solo si el generador la soporta (compatibilidad con tests)."""
    try:
        parameters = inspect.signature(generator.generate).parameters
    except (TypeError, ValueError):
        parameters = {}
    if "memory" in parameters:
        return generator.generate(question, sources, mode, memory=memory)
    return generator.generate(question, sources, mode)


TOOL_DEFINITION = {
    "type": "function",
    "function": {
        "name": "search_corpus",
        "description": (
            "Busca evidencia en el corpus de PsicoIA (normas, guías clínicas y "
            "material psicoeducativo). Devuelve fragmentos numerados que el modelo "
            "puede citar con [n]."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Consulta de búsqueda en español."},
                "top_k": {"type": "integer", "description": "Fragmentos a devolver (1-5).", "default": 3},
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


class SourceBank:
    """Deduplica fuentes entre varias llamadas y les asigna número de cita estable."""

    def __init__(self) -> None:
        self._items: dict[str, dict] = {}
        self._order: list[str] = []

    def add(self, rows: list[dict]) -> list[dict]:
        assigned = []
        for row in rows:
            doc_id = row.get("doc_id") or row.get("id")
            if not doc_id or doc_id in self._items:
                continue
            item = {
                **row,
                "id": doc_id,
                "type": row.get("type") or row.get("source_type"),
                "n": len(self._order) + 1,
            }
            item.setdefault("snippet", (row.get("text") or "")[:320])
            self._items[doc_id] = item
            self._order.append(doc_id)
            assigned.append(item)
        return assigned

    def rows(self) -> list[dict]:
        return [self._items[doc_id] for doc_id in self._order]


class ToolRunner:
    """Ejecuta la herramienta de recuperación y registra las fuentes usadas."""

    def __init__(self, retrieval, bank: SourceBank, max_results: int = 3) -> None:
        self.retrieval = retrieval
        self.bank = bank
        self.max_results = max_results

    def run(self, name: str, arguments: dict) -> tuple[str, list[dict]]:
        if name != "search_corpus":
            return "Herramienta desconocida.", []
        query = str((arguments or {}).get("query") or "").strip()
        if not query:
            return "La consulta de búsqueda está vacía.", []
        try:
            top_k = max(1, min(int((arguments or {}).get("top_k") or 3), 5))
        except (TypeError, ValueError):
            top_k = 3
        rows = self.retrieval.search(query, top_k)
        if not rows:
            return "No se encontró evidencia para esa consulta.", []
        assigned = self.bank.add(rows[: self.max_results])
        blocks = [
            f"[{row['n']}] {row['title']} ({row['source_type']}, autoridad {row['authority']}): "
            f"{row['text'][:700]}"
            for row in assigned
        ]
        return "Evidencia recuperada:\n\n" + "\n\n".join(blocks), assigned


class GenerationAgent:
    """Genera la respuesta (LLM propio o modo evidencia) y las hipótesis para estudio."""

    def __init__(self, generator, evidence, model: str,
                 deep_generator=None, deep_model: str = "",
                 quality_generator=None, quality_model: str = "") -> None:
        self.generator = generator
        self.evidence = evidence
        self.model = model
        self.deep_generator = deep_generator
        self.deep_model = deep_model
        self.quality_generator = quality_generator
        self.quality_model = quality_model

    def answer(self, question: str, sources: list[dict], mode: str,
               deep: bool = False, profile: str = "", memory: str = "",
               tools: list[dict] | None = None, tool_runner=None,
               fallback_sources: list[dict] | None = None):
        deep = profile in {"thinking", "quality"} if profile else deep
        for generator, model_name in self._chain(deep, profile):
            if generator is not None and generator.available():
                if tools and tool_runner and hasattr(generator, "generate_with_tools"):
                    answer = generator.generate_with_tools(
                        question, mode, memory, tools, tool_runner
                    )
                    if answer.strip():
                        return answer, False, model_name
                    continue
                return _generate_with_memory(generator, question, sources, mode, memory), False, model_name
        return (
            _generate_with_memory(
                self.evidence, question, fallback_sources or sources, mode, memory
            ),
            True,
            "evidence-only",
        )

    def supports_tooling(self) -> bool:
        return hasattr(self.generator, "generate_with_tools")

    def _chain(self, deep: bool, profile: str) -> list[tuple]:
        if profile == "quality":
            return [(self.quality_generator, f"{self.quality_model}:deep"),
                    (self.generator, f"{self.model}:deep")]
        if deep:
            return [(self.deep_generator, f"{self.deep_model}:deep"),
                    (self.generator, f"{self.model}:deep")]
        return [(self.generator, self.model)]

    def hypotheses(self, sources: list[dict]) -> list[dict]:
        return build_hypotheses(sources)


class SupervisorAgent:
    """Orquesta un turno: seguridad -> recuperación -> generación -> validación."""

    def __init__(self, safety: SafetyAgent, retrieval: RetrievalAgent,
                 generation: GenerationAgent) -> None:
        self.safety, self.retrieval, self.generation = safety, retrieval, generation

    def run(self, message: str, mode: str = "profesional", deep: bool = False,
            top_k: int = 5, profile: str = "", memory: str = "") -> dict:
        report = self.safety.assess(message)
        if report.rank >= 3:
            return {
                "risk": report, "sources": [], "hypotheses": [],
                "answer": self.safety.crisis_answer(report), "evidence_only": True,
                "model": "evidence-only", "escalated": True, "issues": [],
                "trace": [
                    {"step": "safety.pre", "status": "ok", "detail": f"riesgo={report.level}"},
                    {"step": "safety.escalate", "status": "ok", "detail": report.action},
                ],
            }
        ranked = self.retrieval.search(message, top_k)
        pre_sources = [{
            "n": row["n"], "id": row["doc_id"], "title": row["title"],
            "type": row["source_type"], "authority": row["authority"],
            "snippet": row["text"][:320],
        } for row in ranked]
        substantive = len(message) >= 25 and len(tokens(message)) >= 4
        if self.generation.supports_tooling() and substantive:
            bank = SourceBank()
            runner = ToolRunner(self.retrieval, bank)
            answer, evidence_only, model = self.generation.answer(
                message, [], mode, deep, profile, memory,
                tools=[TOOL_DEFINITION], tool_runner=runner.run,
                fallback_sources=pre_sources,
            )
            sources = bank.rows()
            if not sources and answer.strip():
                # El modelo respondió sin recuperar: se vuelve a pedir con evidencia previa.
                answer, evidence_only, model = self.generation.answer(
                    message, pre_sources, mode, deep, profile, memory
                )
                sources = pre_sources
        else:
            answer, evidence_only, model = self.generation.answer(
                message, pre_sources, mode, deep, profile, memory
            )
            sources = pre_sources
        if not answer.strip():
            # Sin contenido real del LLM no se inventa respuesta: degradación a evidencia.
            answer = self.generation.evidence.generate(message, sources, mode, memory)
            evidence_only, model = True, "evidence-only"
        answer = sanitize_answer(answer)
        answer = ensure_citations(answer, sources)
        answer = ensure_disclaimer(answer)
        issues = self.safety.validate(answer, {s["n"] for s in sources}, report.level, sources)
        return {
            "risk": report, "sources": sources, "hypotheses": self.generation.hypotheses(sources),
            "answer": answer, "evidence_only": evidence_only, "model": model, "escalated": False,
            "issues": issues,
            "trace": [
                {"step": "safety.pre", "status": "ok", "detail": f"riesgo={report.level}"},
            ],
        }
