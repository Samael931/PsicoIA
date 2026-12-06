"""Único punto de salida HTTP hacia llama-server."""

from dataclasses import dataclass

import httpx


@dataclass(frozen=True)
class LlamaEndpoint:
    base_url: str
    model: str
    timeout: float

    def url(self, path: str) -> str:
        return f"{self.base_url.rstrip('/')}{path}"


def post_json(endpoint: LlamaEndpoint, path: str, payload: dict):
    response = httpx.post(endpoint.url(path), json=payload, timeout=endpoint.timeout)
    response.raise_for_status()
    return response
