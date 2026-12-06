"""Composición de memoria con presupuesto de caracteres (proxy de tokens).

La memoria se injecta como contexto, nunca como cita: solo las fuentes numéricas
son bibliografía verificable.
"""

DEFAULT_MEMORY_CHARS = 2400


def _block(title: str, body: str) -> str:
    return f"{title}\n{body}" if body else ""


def compose_memory(summary: str = "", notebook: list[dict] | None = None,
                  history: list[dict] | None = None, max_chars: int = DEFAULT_MEMORY_CHARS) -> str:
    """Une corto, medio y largo plazo recortando en ese orden de prioridad."""
    blocks: list[str] = []

    if history:
        lines = []
        for turn in history[-6:]:
            role = str(turn.get("role", "user"))
            content = str(turn.get("content", ""))[:300]
            lines.append(f"{role}: {content}")
        blocks.append("Conversación reciente:\n" + "\n".join(lines))

    if summary and summary.strip():
        blocks.append("Resumen previo de la conversación:\n" + summary.strip()[:900])

    if notebook:
        lines = []
        for entry in notebook[:4]:
            text = str(entry.get("text", ""))[:300]
            if text:
                lines.append(f"- {text}")
        if lines:
            blocks.append("Notas persistentes relevantes (no son citas):\n" + "\n".join(lines))

    text = "\n\n".join(block for block in blocks if block)
    if len(text) <= max_chars:
        return text
    # Preserva la conversación reciente y recorta notas/resumen previos.
    recent = blocks[0] if blocks and blocks[0].startswith("Conversación reciente") else ""
    rest = "\n\n".join(block for block in blocks if block != recent)
    budget = max(0, max_chars - len(recent) - 2)
    return (recent + "\n\n" + rest[:budget]).strip() if recent else text[:max_chars]