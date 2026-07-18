"""Small OpenRouter chat-completions client used by parser and verifier.

The adapter intentionally lives behind one class so provider-specific HTTP,
authentication, response parsing, and errors do not leak into retrieval logic.
"""

from __future__ import annotations

import time
from typing import Any

import httpx

import config


class OpenRouterError(RuntimeError):
    """Raised when OpenRouter cannot return a usable completion."""


class OpenRouterClient:
    _RETRYABLE_STATUS_CODES = {408, 429, 500, 502, 503, 504}

    def __init__(
        self,
        api_key: str | None = None,
        timeout_seconds: float = 90.0,
        max_retries: int = 2,
        backoff_seconds: float = 0.5,
        http_client: httpx.Client | None = None,
    ):
        self.api_key = api_key or config.OPENROUTER_API_KEY
        if not self.api_key:
            raise ValueError("OPENROUTER_API_KEY is not configured")
        self.timeout_seconds = timeout_seconds
        self.max_retries = max(0, max_retries)
        self.backoff_seconds = max(0.0, backoff_seconds)
        self._owns_http_client = http_client is None
        self._http_client = http_client or httpx.Client(timeout=timeout_seconds)

    def close(self) -> None:
        if self._owns_http_client:
            self._http_client.close()

    def __enter__(self) -> "OpenRouterClient":
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()

    def _retry_delay(self, response: httpx.Response | None, retry_number: int) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After")
            if retry_after:
                try:
                    return min(max(float(retry_after), 0.0), 8.0)
                except ValueError:
                    pass
        return min(self.backoff_seconds * (2 ** retry_number), 8.0)

    def _post(self, payload: dict[str, Any]) -> httpx.Response:
        url = f"{config.OPENROUTER_BASE_URL.rstrip('/')}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            "X-OpenRouter-Title": "Fashion Multimodal Retrieval",
        }

        for attempt in range(self.max_retries + 1):
            response: httpx.Response | None = None
            try:
                response = self._http_client.post(url, headers=headers, json=payload)
                response.raise_for_status()
                return response
            except httpx.HTTPStatusError as exc:
                retryable = exc.response.status_code in self._RETRYABLE_STATUS_CODES
                if not retryable or attempt >= self.max_retries:
                    raise OpenRouterError(
                        f"OpenRouter completion failed with HTTP {exc.response.status_code}"
                    ) from exc
                response = exc.response
            except httpx.TransportError as exc:
                if attempt >= self.max_retries:
                    raise OpenRouterError(
                        f"OpenRouter completion failed after {attempt + 1} attempts: {exc}"
                    ) from exc

            time.sleep(self._retry_delay(response, attempt))

        raise OpenRouterError("OpenRouter completion failed after retries")

    def chat_completion(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        max_tokens: int,
        temperature: float = 0.0,
        response_format: dict[str, Any] | None = None,
    ) -> str:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if response_format is not None:
            payload["response_format"] = response_format
            # OpenRouter can route a model through multiple providers. Requiring
            # parameter support prevents it from selecting one that silently
            # ignores the JSON-schema constraint.
            payload["provider"] = {"require_parameters": True}

        try:
            response = self._post(payload)
            data = response.json()
            content = data["choices"][0]["message"]["content"]
        except OpenRouterError:
            raise
        except (httpx.HTTPError, ValueError, KeyError, IndexError, TypeError) as exc:
            raise OpenRouterError(f"OpenRouter completion failed: {exc}") from exc

        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            text_parts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "text"
            ]
            joined = "".join(text_parts).strip()
            if joined:
                return joined
        raise OpenRouterError("OpenRouter returned an empty or unsupported content payload")
