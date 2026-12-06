"""Embeddings intercambiables: determinista offline y llama-server OpenAI-compatible."""

import hashlib
import math
from typing import Iterable

import httpx

from .http_client import LlamaEndpoint, post_json
from .text import tokens


def normalize(vector: list[float]) -> tuple[float, ...]:
    norm = math.sqrt(sum(x * x for x in vector))
    if norm == 0:
        return tuple(vector)
    return tuple(x / norm for x in vector)


def cosine(left: tuple[float, ...], right: tuple[float, ...]) -> float:
    return sum(a * b for a, b in zip(left, right))


class HashEmbedder:
    """Proyección determinista de tokens y trigramas. Sin descargas, sin GPU."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim

    def embed(self, text: str) -> tuple[float, ...]:
        vector = [0.0] * self.dim
        for feature in self._features(text):
            digest = hashlib.blake2b(feature.encode("utf-8"), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vector[index] += sign
        return normalize(vector)

    def embed_batch(self, texts: Iterable[str]) -> list[tuple[float, ...]]:
        return [self.embed(text) for text in texts]

    def _features(self, text: str) -> list[str]:
        words = tokens(text)
        joined = "".join(words)
        trigrams = [joined[i:i + 3] for i in range(max(0, len(joined) - 2))]
        return words + trigrams


class LlamaEmbedder:
    """Cliente de /v1/embeddings del llama-server propio de PsicoIA."""

    def __init__(self, base_url: str, model: str, timeout: float = 10.0) -> None:
        base = base_url.rstrip("/")
        if base.endswith("/v1"):
            base = base[: -3]
        self.endpoint = LlamaEndpoint(base, model, timeout)

    def embed(self, text: str) -> tuple[float, ...]:
        return self.embed_batch([text])[0]

    def embed_batch(self, texts: Iterable[str]) -> list[tuple[float, ...]]:
        items = list(texts)
        results: list[tuple[float, ...]] = []
        # Llama-server puede rechazar lotes grandes; se procesan en bloques pequeños.
        for start in range(0, len(items), 4):
            batch = items[start:start + 4]
            try:
                response = post_json(
                    self.endpoint, "/v1/embeddings",
                    {"model": self.endpoint.model, "input": batch},
                )
                data = response.json()["data"]
                results.extend(
                    normalize(item["embedding"])
                    for item in sorted(data, key=lambda d: d["index"])
                )
            except httpx.HTTPError:
                # Fallback: un ítem por vez, para no perder el lote por un texto largo.
                for text in batch:
                    response = post_json(
                        self.endpoint, "/v1/embeddings",
                        {"model": self.endpoint.model, "input": [text]},
                    )
                    data = response.json()["data"]
                    results.append(normalize(data[0]["embedding"]))
        return results
