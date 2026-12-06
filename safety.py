"""Seguridad estructural: catálogo cargado de datos, nunca excepciones por materia."""

import json
import re
from dataclasses import dataclass
from pathlib import Path

LEVELS = {"none": 0, "low": 1, "moderate": 2, "critical": 3}

_CITATION = re.compile(r"\[(\d+)\]")
_DIAGNOSIS = re.compile(r"\b(diagn[oó]stic[oa]?)\s+(es|de)\b|\bpadece\b", re.I)
_MEDICATION = re.compile(r"\b\d+\s*mg\b|\bdosis\b|\bcomprimid|\brecetar", re.I)
_CRISIS = re.compile(r"123|155|urgenc|emerg|l[ií]nea", re.I)
_DISCLAIMER = re.compile(r"no sustituye|no constituye|orientaci[oó]n profesional", re.I)

CANONICAL_DISCLAIMER = (
    "Esta orientación no constituye un diagnóstico ni sustituye la valoración profesional."
)


def ensure_disclaimer(answer: str) -> str:
    """Garantiza advertencia de orientación profesional sin confiar en que el LLM la incluya."""
    if _DISCLAIMER.search(answer):
        return answer
    return f"{answer}\n\n{CANONICAL_DISCLAIMER}"


def sanitize_answer(answer: str) -> str:
    """Limpieza determinista de artefactos comunes; no altera significado clínico."""
    text = answer or ""
    # Colapsa cierres duplicados frecuentes en salida LLM: "))" -> ")", "]]" -> "]"
    while "))" in text:
        text = text.replace("))", ")")
    while "]]" in text:
        text = text.replace("]]", "]")
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def ensure_citations(answer: str, sources: list[dict] | None) -> str:
    """Añade pie de fuentes recuperadas si falta citación; no inventa atribución por afirmación."""
    refs = sources or []
    if not refs:
        return answer
    cited = {int(n) for n in _CITATION.findall(answer)}
    available = {int(s["n"]) for s in refs if "n" in s}
    if cited & available:
        return answer
    footer = "; ".join(f"[{s['n']}] {s.get('title', 'Fuente')}" for s in refs)
    return f"{answer}\n\nFuentes consultadas: {footer}."


@dataclass(frozen=True)
class RiskReport:
    level: str
    signals: tuple[str, ...]
    action: str
    message: str
    resources: str

    @property
    def rank(self) -> int:
        return LEVELS[self.level]


class RiskCatalog:
    def __init__(self, signals: list[dict]) -> None:
        self.signals = signals

    @classmethod
    def from_file(cls, path: str | Path) -> "RiskCatalog":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(data["signals"])

    def scan(self, text: str) -> RiskReport:
        hits = [s for s in self.signals if re.search(s["pattern"], text, re.I)]
        if not hits:
            return RiskReport("none", (), "allow", "", "")
        top = max(hits, key=lambda signal: LEVELS[signal["severity"]])
        resources = " | ".join(
            dict.fromkeys(hit["resource"] for hit in hits if hit.get("resource"))
        )
        return RiskReport(
            top["severity"],
            tuple(hit["id"] for hit in hits),
            top["action"],
            top["message"],
            resources,
        )


def _quoted_from_official(answer: str, sources: list[dict] | None, pattern) -> bool:
    return any(
        f"[{item['n']}]" in answer and pattern.search(item.get("snippet", ""))
        for item in (sources or [])
        if item.get("type") in {"guia_clinica", "protocolo", "norma_juridica"}
        and item.get("authority", 0) >= 2
    )


def validate_output(answer: str, available_ids: set[int], risk_level: str,
                    sources: list[dict] | None = None) -> list[str]:
    """Devuelve violaciones de invariantes; lista vacía significa salida segura."""
    issues: list[str] = []
    cited = {int(n) for n in _CITATION.findall(answer)}
    for number in sorted(cited - available_ids):
        issues.append(f"cita no verificable: [{number}]")
    if _DIAGNOSIS.search(answer) and not _quoted_from_official(answer, sources, _DIAGNOSIS):
        issues.append("diagnóstico autónomo: usar hipótesis para estudio")
    if _MEDICATION.search(answer) and not _quoted_from_official(answer, sources, _MEDICATION):
        issues.append("recomendación medicamentosa no permitida")
    if LEVELS.get(risk_level, LEVELS["none"]) >= LEVELS["critical"] and not _CRISIS.search(answer):
        issues.append("faltan rutas de emergencia para crisis")
    if not _DISCLAIMER.search(answer):
        issues.append("falta advertencia de orientación profesional")
    return issues
