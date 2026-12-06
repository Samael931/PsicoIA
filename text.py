"""Utilidades de texto puras: sin IO, sin estado, deterministas."""

import re
import unicodedata

_WORD = re.compile(r"[^\W_]+", re.UNICODE)
_STOP = frozenset(
    "la el los las un una unos unas de del al y o en a por para con sin que "
    "se su sus mi mis tu tus es son era fue ser ha he han no si lo al como "
    "me te nos les quien cuando donde".split()
)


def fold(text: str) -> str:
    """Minúsculas sin diacríticos: 'Psicología' -> 'psicologia'."""
    return "".join(
        c for c in unicodedata.normalize("NFKD", text.lower())
        if not unicodedata.combining(c)
    )


def tokens(text: str) -> list[str]:
    """Tokens de word-boundary con al menos dos caracteres alfanuméricos."""
    return [w for w in _WORD.findall(fold(text)) if len(w) >= 2 and w.isalnum() and w not in _STOP]


_HEADER = re.compile(
    r"^(#{1,6}\s|Fuente( oficial)? consultada:|Fuente:|Diario Oficial|"
    r"ESTADO DEL DOCUMENTO:|TIPO:|Anexo técnico pendiente:)"
)


def clean_source_text(text: str) -> str:
    """Quita encabezados editoriales: la metadata ya vive en la base de datos."""
    lines = [line for line in text.splitlines() if not _HEADER.match(line.strip())]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


def chunk_text(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    """Divide por párrafos, conservando solape para no romper el contexto."""
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    pieces: list[str] = []
    for paragraph in paragraphs:
        pieces.extend(_split_long(paragraph, size) if len(paragraph) > size else [paragraph])
    return _pack(pieces, size, overlap)


def _split_long(text: str, size: int) -> list[str]:
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return _pack(sentences, size, 0)


def _pack(pieces: list[str], size: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) + 2 + len(piece) <= size:
            current = f"{current}\n\n{piece}"
        else:
            chunks.append(current)
            tail = current[-overlap:] if overlap > 0 else ""
            current = f"{tail}\n\n{piece}".strip() if tail else piece
    if current:
        chunks.append(current)
    return chunks


_GREETING = re.compile(
    r"^\s*(hola|buenas|buenos dias|buenas tardes|buenas noches|que tal|como estas|"
    r"que haces|hello|hi|hey|saludos|good morning|good afternoon)[!.\s]*$",
    re.I,
)

# Conversational intents: no requieren corpus ni citas. Se clasifican por
# vocabulario para que un saludo con cortesía ("Hola, ¿cómo estás?") no termine
# en una lista de evidencia sin relación.
_GREETING_WORDS = frozenset(
    "hola buenas buenos dias tardes noches que tal como estas esta te va haces "
    "hello hi hey saludos good morning afternoon psicoia".split()
)
_THANKS_WORDS = frozenset(
    "gracias muchas mil te agradezco agradecido agradecida".split()
)
_FAREWELL_WORDS = frozenset(
    "adios chao bye hasta luego nos vemos".split()
)
_SMALLTALK_WORDS = frozenset(
    "si no ok okay vale listo claro entiendo entendido ya aja jaja jeje bien "
    "genial perfecto bueno pues".split()
)
_IDENTITY_PHRASES = (
    "quien eres", "quien es psicoia", "que es psicoia", "como te llamas",
    "eres un bot", "eres una ia", "eres humano", "que eres",
)
_CAPABILITY_PHRASES = (
    "que puedes hacer", "para que sirves", "en que me puedes ayudar",
    "que ofreces", "cuales son tus funciones", "que sabes hacer",
    "como me puedes ayudar", "en que puedes ayudarme",
)
_VAGUE = re.compile(
    r"^(?:(?:hola|buenas|buenos dias|buenas tardes|buenas noches)"
    r"[\s,;.!¡¿?]*)?"
    r"(?:ayuda|necesito ayuda|me ayudas|puedes ayudarme|tengo un problema|"
    r"no se|no se que hacer|que hago|estoy mal|no estoy bien)"
    r"[\s,;.!¡¿?]*$"
)
_FOLLOWUP = re.compile(
    r"^[\s¿?¡!.,;]*(?:y eso|y entonces|entonces|por que|porque|como|como asi|"
    r"que|que mas|cual|cuales|quien|donde|cuando|cuanto|cuantos|"
    r"que quieres decir|a que te refieres|y ahora|y luego|no entiendo|no entendi|"
    r"me puedes explicar|explicame|explicame mejor)[\s¿?¡!.,;]*$"
)


def is_greeting(text: str) -> bool:
    """Saludo seco: no requiere recuperación ni citas."""
    return bool(_GREETING.match((text or "").strip()))


def classify_intent(text: str) -> str:
    """Clasifica el turno antes de tocar el RAG.

    Devuelve ``greeting``, ``thanks``, ``identity``, ``capabilities``,
    ``farewell``, ``followup``, ``clarify``, ``smalltalk`` o ``substantive``.
    Los ocho primeros se responden conversacionalmente, sin evidencia inventada
    ni citas forzadas.
    """
    clean = fold(text or "").strip()
    if not clean:
        return "empty"
    words = re.findall(r"[a-z]+", clean)
    # Un interrogativo suelto ("¿qué?", "¿por qué?") es un seguimiento, no un
    # saludo, aunque comparta palabras con "¿qué tal?".
    if _FOLLOWUP.match(clean):
        return "followup"
    if words and all(word in _GREETING_WORDS for word in words):
        return "greeting"
    if words and all(word in _THANKS_WORDS for word in words):
        return "thanks"
    if any(phrase in clean for phrase in _IDENTITY_PHRASES):
        return "identity"
    if any(phrase in clean for phrase in _CAPABILITY_PHRASES):
        return "capabilities"
    if words and all(word in _FAREWELL_WORDS for word in words):
        return "farewell"
    if _VAGUE.match(clean):
        return "clarify"
    if words and all(word in _SMALLTALK_WORDS for word in words):
        return "smalltalk"
    return "substantive"
