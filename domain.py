"""Glosario y decisiones únicas del dominio."""

SOURCE_AUTHORITY = {
    "norma_juridica": 4,
    "politica_publica": 3,
    "guia_clinica": 3,
    "protocolo": 2,
    "publicacion": 1,
    "psicoeducacion": 1,
    "analisis": 1,
}

MODES = {
    "profesional": "Copiloto para psicólogos y equipos clínicos",
    "psicoeducacion": "Orientación general para la población",
    "organizacional": "Bienestar y prevención con informes agregados",
    "estudiante": "Ayudante educativo para estudiantes de psicología",
}

DISCLAIMERS = (
    "PsicoIA orienta y organiza evidencia; no sustituye la valoración de un profesional.",
    "Las hipótesis son para estudio y requieren confirmación clínica presencial.",
)

CRISIS_MESSAGE = (
    "No tienes que estar solo ahora. Anda a urgencias o llama a la Línea 155 (24 h), "
    "al 123 o al 5887630 en Bogotá. Esto no se resuelve en un chat; necesitas una "
    "persona cerca de ti."
)
