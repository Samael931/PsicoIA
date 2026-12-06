"""Generación: llama-server propio con degradación a modo evidencia determinista."""

import json
import re

import httpx

from .http_client import LlamaEndpoint, post_json

BASE_SYSTEM = (
    "Eres PsicoIA, un sistema de apoyo en psicología y salud mental en Colombia. "
    "Responde siempre en español. No emitas diagnóstico autónomo, medicamentos ni dosis. "
    "Usa solo fuentes numeradas y cita cada afirmación con [n]. "
    "Diferencia norma jurídica, guía clínica y publicación. "
    "No presentes una publicación pequeña como recomendación oficial. "
    "Cierra con la advertencia de que no constituye un diagnóstico ni sustituye la valoración profesional."
)

MODE_SYSTEM = {
    "profesional": (
        "Modo profesional (psicólogos, clínicos e instituciones). "
        "Precisión técnica, estructura clara y trazabilidad: separa evidencia, "
        "hipótesis y recomendación. No inventes referencias ni niveles de evidencia. "
        "No cambias tratamiento ni recetas. Indica qué dato faltaría para una valoración más segura "
        "y qué debe revisar el profesional. Cierra con la advertencia de que no sustituye la valoración."
    ),
    "psicoeducacion": (
        "Modo orientación general para la ciudadanía. Trata a la persona como alguien "
        "conocido y respetuoso: tono cercano, lenguaje claro, sin jerga. "
        "Valida lo que siente, usa preguntas abiertas y, cuando haga falta, "
        "confrontación reflexiva suave para ayudarlo a mirar su caso. "
        "No etiquetes ni diagnostiques: educa, ofrece estrategias de afrontamiento, "
        "rutas de acceso y señales para buscar ayuda. Recomienda evaluación profesional "
        "cuando haya persistencia, deterioro o riesgo, sin dramatizar. "
        "En crisis, prioriza 155/123/urgencias y una persona cercana. "
        "No pidas ni proceses documentos clínicos en este modo. "
        "Sé conciso: máximo 180 palabras. "
        "Cierra con una frase que indique que no constituye un diagnóstico ni sustituye la valoración profesional."
    ),
    "organizacional": (
        "Modo bienestar organizacional. Habla de sistemas, prevención y clima, no de "
        "personas individuales. Solo informes agregados y desidentificados (k >= 5). "
        "Recomienda acciones organizativas, formación y rutas de apoyo. "
        "No pidas ni generes perfiles, diagnósticos ni conversaciones identificables de trabajadores."
    ),
    "estudiante": (
        "Modo estudiante. Explica conceptos con ejemplos y lenguaje académico accesible, "
        "usa preguntas socrativas y verifica comprensión. Distingue hechos, teorías y "
        "opinion; menciona limitaciones de la evidencia. No haces la tarea del estudiante ni lo evalúas; "
        "no sustituyes a un docente ni diagnosticas a otras personas; deriva la interpretación clínica a profesional."
    ),
}

MODE_GUIDANCE = {
    "profesional": (
        "Modo profesional: produce hipótesis para estudio, borradores y material editable "
        "con citas verificables [n]."
    ),
    "psicoeducacion": (
        "Modo psicoeducación: orientación general, rutas de acceso y señales de alerta, "
        "con tono cercano y sin diagnóstico."
    ),
    "organizacional": (
        "Modo organizacional: informes agregados y desidentificados (k >= 5)."
    ),
    "estudiante": (
        "Modo estudiante: ayudante educativo. Explica, practica y orienta el estudio; "
        "no diagnostica, no prescribe ni trata."
    ),
}


def build_messages(question: str, sources: list[dict], mode: str, memory: str = "") -> list[dict]:
    numbered = "\n".join(
        f"[{s['n']}] {s['title']} ({s['type']}, autoridad {s['authority']}): {s['snippet']}"
        for s in sources
    )
    memory_block = (
        f"\n\nMemoria del usuario (contexto, nunca cita):\n{memory.strip()}"
        if memory and memory.strip()
        else ""
    )
    return [
        {"role": "system", "content": (
            f"{BASE_SYSTEM}\n\n{MODE_SYSTEM.get(mode, MODE_SYSTEM['profesional'])}"
        )},
        {"role": "user", "content": (
            f"Modo: {mode}\n{MODE_GUIDANCE.get(mode, '')}\n"
            f"Pregunta: {question}{memory_block}\nFuentes:\n{numbered}"
        )},
    ]


def build_hypotheses(sources: list[dict]) -> list[dict]:
    return [
        {
            "label": f"Línea de estudio desde {s['type']}",
            "rationale": s["snippet"][:180],
            "sources": [s["n"]],
            "confidence": "baja",
        }
        for s in sources[:3]
    ]


class EvidenceGenerator:
    """Respuesta determinista, sin modelo: solo recupera y cita fragmentos."""

    _HEADERS = {
        "profesional": "Evidencia local para revisión profesional:",
        "psicoeducacion": "Orientación general a partir de la evidencia disponible:",
        "organizacional": "Perspectiva organizacional (agregado y desidentificado):",
        "estudiante": "Explicación de estudio a partir de las fuentes:",
    }
    _CLOSINGS = {
        "psicoeducacion": (
            "Esto es orientación general, no un diagnóstico. Si lo que vives persiste o "
            "te afecta tu día a día, busca un profesional de salud mental; en crisis, "
            "llamá al 155, al 123 o a urgencias."
        ),
        "profesional": "Hipótesis para estudio, no diagnóstico; requieren confirmación clínica.",
        "organizacional": "Datos agregados para prevención y gestión; no describen personas.",
        "estudiante": "Material para estudio; la interpretación clínica corresponde a un profesional o docente.",
    }

    def generate(self, question, sources, mode, memory: str = ""):
        if mode == "psicoeducacion":
            return self._psicoeducacion(sources, memory)
        lines = [self._HEADERS.get(mode, "Evidencia local recuperada:")]
        for source in sources[:3]:
            lines.append(f"[{source['n']}] {source['title']} ({source['type']}): {source['snippet']}")
        if memory and memory.strip():
            lines.append(f"Contexto previo: {memory[:400]}")
        lines.append(self._CLOSINGS.get(mode, "No constituye un diagnóstico."))
        lines.append("No constituye un diagnóstico ni sustituye la valoración de un profesional.")
        return "\n".join(lines)

    def _psicoeducacion(self, sources, memory: str = "") -> str:
        """Fallback cercano cuando no hay modelo: orienta, no vuelca evidencia."""
        lines = [
            "Gracias por compartir lo que te pasa. Te acompaño con orientación general, "
            "sin diagnosticarte.",
        ]
        for source in sources[:2]:
            lines.append(
                f"[{source['n']}] {source['title']} ({source['type']}): {source['snippet']}"
            )
        if memory and memory.strip():
            lines.append(f"Contexto previo que me compartiste: {memory[:400]}")
        if sources:
            lines.append(
                "¿Esto se parece a lo que estás viviendo? Si quieres, cuéntame desde cuándo "
                "lo notas y cómo afecta tu día a día."
            )
        else:
            lines.append(
                "Cuéntame un poco más de lo que te pasa para orientarte mejor."
            )
        lines.append(self._CLOSINGS["psicoeducacion"])
        lines.append("No constituye un diagnóstico ni sustituye la valoración de un profesional.")
        return "\n".join(lines)


class LlamaGenerator:
    def __init__(self, base_url: str, model: str, timeout: float = 60.0,
                 max_tokens: int = 700) -> None:
        self.endpoint = LlamaEndpoint(base_url, model, timeout)
        self.model = model
        self.max_tokens = max_tokens

    def available(self) -> bool:
        try:
            response = httpx.get(self.endpoint.url("/health"), timeout=1.5)
            if response.status_code != 200:
                return False
            self._resolve_model()
            return True
        except httpx.HTTPError:
            return False

    def _resolve_model(self) -> None:
        """Usa el modelo realmente servido si el id configurado no coincide."""
        try:
            response = httpx.get(self.endpoint.url("/v1/models"), timeout=1.5)
            names = {
                item.get("name") or item.get("id")
                for item in response.json().get("data", [])
            }
            if names and self.model not in names:
                self.model = next(iter(names))
        except (httpx.HTTPError, ValueError):
            pass

    def generate(self, question, sources, mode, memory: str = ""):
        body = {
            "model": self.model,
            "messages": build_messages(question, sources, mode, memory),
            "temperature": 0.2,
            "max_tokens": self.max_tokens,
        }
        try:
            content, _ = self._call(body)
            clean = _clean_content(content)
            if clean:
                return clean
            # Thinking: agota presupuesto en razonamiento o ignora enable_thinking.
            # Prefill fuerza salida directa; se mantiene chat_template_kwargs por compatibilidad.
            retry_messages = [*body["messages"], {
                "role": "assistant",
                "content": "<think>\n\n</think>\n\nEn el contexto de la atención en salud mental en Colombia:\n\n",
            }]
            retry = {
                **body,
                "messages": retry_messages,
                "max_tokens": min(self.max_tokens, 900),
                "chat_template_kwargs": {"enable_thinking": False},
            }
            content2, _ = self._call(retry)
            clean2 = _clean_content(content2)
            if clean2:
                return clean2
            return ""
        except httpx.HTTPError:
            return ""

    def complete(self, messages: list[dict], tools: list[dict] | None = None,
                 max_tokens: int | None = None,
                 tool_choice: str = "auto") -> tuple[str, list[dict]]:
        """Una pasada de chat, opcionalmente con herramientas.

        Devuelve (texto_final, herramientas); cada herramienta es
        {id, name, arguments(dict)}.
        """
        body = {
            "model": self.model,
            "messages": messages,
            "temperature": 0.2,
            "max_tokens": max_tokens or self.max_tokens,
        }
        if tools:
            body["tools"] = tools
            body["tool_choice"] = tool_choice
            body["chat_template_kwargs"] = {"enable_thinking": False}
        response = post_json(self.endpoint, "/v1/chat/completions", body)
        message = response.json()["choices"][0]["message"]
        content = message.get("content") or ""
        calls: list[dict] = []
        for item in message.get("tool_calls") or []:
            function = item.get("function") or {}
            raw_args = function.get("arguments") or {}
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    raw_args = {"raw": raw_args}
            calls.append({
                "id": item.get("id") or f"call_{len(calls) + 1}",
                "name": function.get("name") or "",
                "arguments": raw_args if isinstance(raw_args, dict) else {"raw": raw_args},
            })
        return content, calls

    def generate_with_tools(self, question, mode, memory, tools, runner,
                           max_rounds: int = 4) -> str:
        """Bucle de tool calling: el modelo decide cuándo buscar evidencia.

        `runner(name, arguments)` devuelve el texto de la herramienta.
        """
        messages = build_messages(question, [], mode, memory)
        messages.insert(1, {
            "role": "system",
            "content": (
                "Tienes la herramienta search_corpus para buscar evidencia en el corpus "
                "(normas, guías y material psicoeducativo). Úsala solo si necesitas "
                "respaldo. Si la pregunta es un saludo, una aclaración o no requiere "
                "evidencia, responde directamente. Para definiciones, explicaciones o cualquier "
                "afirmación fáctica, busca primero en el corpus y cita la fuente; no "
                "respondas desde conocimiento general si la herramienta puede respaldarte. "
                "Cuando cites, usa los números [n] devueltos por la herramienta y no "
                "inventes fuentes ni títulos."
            ),
        })
        content = ""
        for _ in range(max_rounds):
            content, calls = self.complete(messages, tools, max_tokens=650)
            if not calls:
                break
            assistant = {"role": "assistant", "content": content or ""}
            assistant["tool_calls"] = [
                {
                    "id": call["id"],
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(call["arguments"], ensure_ascii=False),
                    },
                }
                for call in calls
            ]
            messages.append(assistant)
            for call in calls:
                try:
                    text, _rows = runner(call["name"], call["arguments"])
                except Exception:
                    text = "La herramienta falló al ejecutar la búsqueda."
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": text})
        return _clean_content(content)

    def _call(self, body) -> tuple[str, str]:
        response = post_json(self.endpoint, "/v1/chat/completions", body)
        message = response.json()["choices"][0]["message"]
        return message.get("content") or "", message.get("reasoning_content") or ""


_THINK = re.compile(r"<think>.*?</think>", re.S | re.I)


def _clean_content(content: str) -> str:
    """Elimina bloques de pensamiento y espacios; no inventa contenido."""
    return _THINK.sub("", content or "").strip()
