"""Coordinador: el modelo decide tools; sin modelo, ruta determinista segura."""

import json
import re
from collections import Counter

from .llm import build_messages
from .safety import ensure_disclaimer, sanitize_answer
from .text import classify_intent
from .tools import TOOL_DEFINITIONS, ToolExecutor

GREETING_REPLY = (
    "¡Hola! Soy PsicoIA. Te puedo orientar sobre estrés, sueño, regulación emocional, "
    "relaciones o cómo buscar ayuda. ¿Qué te gustaría revisar hoy?"
)

# Respuestas conversacionales: no usan corpus ni citas. Se eligen antes de tocar
# el RAG para que un "gracias", una despedida o una aclaración corta no terminen
# en una lista de evidencia sin relación con lo que pidió la persona.
CONVERSATIONAL_REPLIES = {
    "greeting": GREETING_REPLY,
    "thanks": (
        "Con gusto. Si quieres, podemos seguir con otra situación o duda que tengas. "
        "¿Hay algo más que te gustaría revisar?"
    ),
    "farewell": (
        "Hasta luego. Cuídate y recuerda que, si lo necesitas, puedes buscar apoyo "
        "profesional. Estoy aquí cuando quieras retomar."
    ),
    "identity": (
        "Soy PsicoIA, un sistema de apoyo en psicología y salud mental. Ofrezco "
        "orientación general, material psicoeducativo y rutas de ayuda; no hago "
        "diagnósticos ni sustituyo a un profesional."
    ),
    "capabilities": (
        "Puedo ayudarte a entender temas de psicología y bienestar, ordenar lo que "
        "sientes, encontrar estrategias de afrontamiento, revisar el corpus disponible "
        "y orientarte sobre cuándo buscar ayuda profesional. No diagnostico ni receto. "
        "¿Qué te gustaría revisar?"
    ),
    "followup": (
        "Claro. ¿A qué parte te refieres: a lo que acabo de explicarte o a cómo "
        "aplicarlo en tu caso? Con un poco más de contexto te respondo mejor."
    ),
    "clarify": (
        "Gracias por contármelo. Para orientarte mejor, ¿puedes contarme un poco más "
        "sobre lo que te pasa, desde cuándo ocurre y cómo afecta tu día a día? Si hay "
        "riesgo inmediato, busca ayuda urgente (155, 123 o urgencias)."
    ),
    "smalltalk": (
        "Entiendo. Si quieres, cuéntame un poco más de lo que estás viviendo y te "
        "oriento con calma, sin diagnosticarte."
    ),
}


def _is_repetitive(text: str, min_repeat: int = 4, size: int = 6) -> bool:
    """Detecta bucles de lenguaje del modelo; no se entrega una respuesta degradada."""
    words = re.findall(r"\S+", (text or "").lower())
    if len(words) < size * 3:
        return False
    grams = [" ".join(words[i:i + size]) for i in range(len(words) - size + 1)]
    return bool(grams) and Counter(grams).most_common(1)[0][1] >= min_repeat


_LIMITS = {"profesional": 3000, "organizacional": 2000, "estudiante": 2000}


def _too_long(text: str, mode: str) -> bool:
    return len(text) > _LIMITS.get(mode, 1600)


class AgentCoordinator:
    """Bucle corto de tool calling con límite de pasos y degradación segura."""

    def __init__(self, service, max_steps: int = 3) -> None:
        self.service = service
        self.executor = ToolExecutor(service)
        self.max_steps = max_steps

    def run(self, message: str, mode: str = "profesional", conversation_id: str = "",
            memory: str = "", deep: bool = False, profile: str = "") -> dict:
        report = self.service.safety_agent.assess(message)
        if report.rank >= 3:
            return self._result(
                report, [], [], self.service.safety_agent.crisis_answer(report),
                True, "evidence-only", ["safety.pre", "safety.escalate"], escalated=True,
            )
        intent = classify_intent(message)
        if intent in CONVERSATIONAL_REPLIES:
            model = "greeting" if intent == "greeting" else "conversational"
            return self._result(
                report, [], [], CONVERSATIONAL_REPLIES[intent], False, model,
                [{"step": f"route.{intent}", "status": "ok",
                  "detail": "respuesta conversacional sin RAG"}],
            )
        if not hasattr(self.service.generator, "complete"):
            # Generadores de tests/fakes sin tool calling: ruta determinista.
            return self._evidence(message, mode, conversation_id, memory, deep, profile)
        if not self.service.generator.available():
            return self._evidence(message, mode, conversation_id, memory, deep, profile)
        return self._agentic(message, mode, conversation_id, memory, deep, profile)

    def _evidence(self, message, mode, conversation_id, memory, deep, profile) -> dict:
        turn = self.service.supervisor.run(
            message, mode, deep, self.service.settings.top_k, profile, memory,
        )
        return {
            "risk": turn["risk"],
            "sources": turn["sources"],
            "hypotheses": turn["hypotheses"],
            "answer": turn["answer"],
            "evidence_only": turn["evidence_only"],
            "model": turn["model"],
            "escalated": False,
            "issues": turn["issues"],
            "trace": turn["trace"] + [{"step": "memory.context", "status": "included",
                                     "detail": "corto/medio/large" if memory else "omitido"}],
        }

    def _agentic(self, message, mode, conversation_id, memory, deep, profile) -> dict:
        report = self.service.safety_agent.assess(message)
        messages = build_messages(message, [], mode, memory)
        trace = [{"step": "route", "status": "ok", "detail": "modelo + tools"}]
        last_sources: list[dict] = []
        content = ""
        first_pass = True
        for _ in range(self.max_steps):
            content, calls = self.service.generator.complete(
                messages,
                tools=[TOOL_DEFINITIONS[0]] if first_pass else TOOL_DEFINITIONS,
                tool_choice="required" if first_pass else "auto",
            )
            if not calls:
                break
            first_pass = False
            messages.append({
                "role": "assistant",
                "content": content or "",
                "tool_calls": [
                    {
                        "id": call["id"],
                        "type": "function",
                        "function": {
                            "name": call["name"],
                            "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                        },
                    }
                    for call in calls
                ],
            })
            for call in calls:
                result = self.executor.run(call["name"], call["arguments"])
                if call["name"] == "search_corpus" and result.get("ok"):
                    last_sources = [
                        {
                            "n": item["n"],
                            "id": item["doc_id"],
                            "title": item["title"],
                            "type": item["type"],
                            "authority": item["authority"],
                            "snippet": item["snippet"],
                        }
                        for item in result.get("results", [])
                    ]
                messages.append({
                    "role": "tool",
                    "tool_call_id": call["id"],
                    "content": json.dumps(result, ensure_ascii=False),
                })
            trace.append({"step": f"tool.{call['name']}", "status": "ok",
                          "detail": str(len(result.get("results", result)))[:120]})
        else:
            content = ""

        raw = (content or "").strip()
        if raw and (_is_repetitive(raw) or _too_long(raw, mode)):
            # Evita entregar listas bucles o respuestas abiertas del modelo.
            raw = ""

        if not last_sources:
            ranked = self.service.retrieval_agent.search(message, self.service.settings.top_k)
            last_sources = [
                {
                    "n": index,
                    "id": row.get("doc_id"),
                    "title": row.get("title"),
                    "type": row.get("source_type"),
                    "authority": row.get("authority"),
                    "snippet": row.get("text", "")[:500],
                }
                for index, row in enumerate(ranked, start=1)
            ]

        if not raw:
            answer = self.service.evidence.generate(message, last_sources, mode, memory)
            evidence_only, model = True, "evidence-only"
            issues: list[str] = []
        else:
            candidate = sanitize_answer(raw)
            candidate = ensure_disclaimer(candidate)
            issues = self.service.safety_agent.validate(
                candidate, {item["n"] for item in last_sources}, report.level, last_sources,
            )
            if issues:
                answer = self.service.evidence.generate(message, last_sources, mode, memory)
                evidence_only, model = True, "evidence-only"
                issues = []
            else:
                answer = candidate
                evidence_only, model = False, self.service.settings.model

        return {
            "risk": report,
            "sources": last_sources,
            "hypotheses": self.service.generation_agent.hypotheses(last_sources),
            "answer": answer,
            "evidence_only": evidence_only,
            "model": model,
            "escalated": False,
            "issues": issues,
            "trace": trace + [
                {"step": "safety.post", "status": "blocked" if issues else "ok",
                 "detail": "; ".join(issues) or "invariantes verificadas"},
                {"step": "audit", "status": "pending"},
            ],
        }

    def _result(self, report, sources, hypotheses, answer, evidence_only, model,
                trace, escalated=False) -> dict:
        return {
            "risk": report,
            "sources": sources,
            "hypotheses": hypotheses,
            "answer": answer,
            "evidence_only": evidence_only,
            "model": model,
            "escalated": escalated,
            "issues": [],
            "trace": trace,
        }