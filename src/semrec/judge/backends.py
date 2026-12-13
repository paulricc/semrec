"""Text-completion backends for the LLM judge: Anthropic API, local Ollama, or a test fake."""

from __future__ import annotations

import os
from typing import Protocol

import httpx


class Backend(Protocol):
    """Minimal completion interface."""

    name: str

    def complete(self, system: str, user: str) -> str: ...


class AnthropicBackend:
    """Claude via the Anthropic SDK. Needs ``ANTHROPIC_API_KEY``; never used in tests."""

    def __init__(self, model: str, temperature: float = 0.0, max_tokens: int = 300) -> None:
        import anthropic

        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("ANTHROPIC_API_KEY is not set")
        self.client = anthropic.Anthropic()
        self.model, self.temperature, self.max_tokens = model, temperature, max_tokens
        self.name = f"anthropic:{model}"

    def complete(self, system: str, user: str) -> str:
        """One chat completion; returns the text of the first content block."""
        resp = self.client.messages.create(
            model=self.model, max_tokens=self.max_tokens, temperature=self.temperature,
            system=system, messages=[{"role": "user", "content": user}],
        )  # fmt: skip
        return "".join(getattr(b, "text", "") for b in resp.content)


class OllamaBackend:
    """Local open-weights judge served by Ollama (JSON-constrained output)."""

    def __init__(
        self,
        model: str,
        url: str = "http://localhost:11434",
        temperature: float = 0.0,
        timeout: float = 600.0,
    ) -> None:
        self.model, self.url, self.temperature, self.timeout = (
            model,
            url.rstrip("/"),
            temperature,
            timeout,
        )
        self.name = f"ollama:{model}"

    def complete(self, system: str, user: str) -> str:
        """One chat completion with ``format=json`` and a small output budget."""
        r = httpx.post(
            f"{self.url}/api/chat",
            json={
                "model": self.model, "stream": False, "format": "json",
                "options": {"temperature": self.temperature, "num_predict": 160, "seed": 0},
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            },
            timeout=self.timeout,
        )  # fmt: skip
        r.raise_for_status()
        return str(r.json()["message"]["content"])
