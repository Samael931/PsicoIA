"""Fusión híbrida de recuperación: semántica + léxica + autoridad de la fuente."""

from .embeddings import cosine

W_SEMANTIC = 0.55
W_LEXICAL = 0.30
W_AUTHORITY = 0.15


def fuse(semantic: float, lexical: float, authority: int) -> float:
    return W_SEMANTIC * semantic + W_LEXICAL * lexical + W_AUTHORITY * min(authority, 4) / 4


def prepare(candidates: list[dict], query_vector: tuple[float, ...]) -> list[dict]:
    """Añade similitud semántica a cada candidato; no muta la entrada."""
    prepared = []
    for candidate in candidates:
        row = dict(candidate)
        row["semantic"] = round(cosine(query_vector, row["vector"]), 6)
        prepared.append(row)
    return prepared


def rank_candidates(candidates: list[dict], top_k: int = 5) -> list[dict]:
    ranked = [
        {**row, "score": round(fuse(row.get("semantic", 0.0), row.get("lexical", 0.0),
                                    row.get("authority", 1)), 6)}
        for row in candidates
    ]
    ranked.sort(key=lambda row: row["score"], reverse=True)
    selected = ranked[:top_k]
    for number, row in enumerate(selected, start=1):
        row["n"] = number
    return selected
