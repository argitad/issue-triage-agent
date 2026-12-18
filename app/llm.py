"""Thin clients for any OpenAI-compatible API (Ollama, OpenAI, Groq, OpenRouter, ...)."""
from __future__ import annotations

from typing import Any

import httpx
import numpy as np


class LLMError(RuntimeError):
    pass


def _headers(api_key: str) -> dict[str, str]:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


class ChatModel:
    def __init__(self, base_url: str, api_key: str, model: str, timeout: float = 180.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0}

    def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.1,
        json_mode: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        try:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                json=payload,
                headers=_headers(self.api_key),
                timeout=self.timeout,
            )
        except httpx.HTTPError as e:
            raise LLMError(f"Could not reach {self.base_url}: {e}") from e
        if r.status_code >= 400:
            raise LLMError(f"Model API returned {r.status_code}: {r.text[:500]}")
        data = r.json()
        usage = data.get("usage") or {}
        self.usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
        self.usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        return data["choices"][0]["message"]


class Embedder:
    def __init__(self, base_url: str, api_key: str, model: str, batch_size: int = 32, timeout: float = 120.0):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.batch_size = batch_size
        self.timeout = timeout

    def embed(self, texts: list[str]) -> np.ndarray:
        """Return L2-normalised embeddings, shape (len(texts), dim)."""
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = texts[i : i + self.batch_size]
            try:
                r = httpx.post(
                    f"{self.base_url}/embeddings",
                    json={"model": self.model, "input": batch},
                    headers=_headers(self.api_key),
                    timeout=self.timeout,
                )
            except httpx.HTTPError as e:
                raise LLMError(f"Could not reach {self.base_url}: {e}") from e
            if r.status_code >= 400:
                raise LLMError(f"Embeddings API returned {r.status_code}: {r.text[:500]}")
            items = sorted(r.json()["data"], key=lambda d: d["index"])
            vectors.extend(item["embedding"] for item in items)
        arr = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return arr / norms
