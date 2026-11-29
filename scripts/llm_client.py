"""Minimal OpenAI-compatible chat client used by the experiment runner.

Only the two endpoints we need are implemented (`/models` and
`/chat/completions`).  Transport failures are raised as `ApiError` so the
runner can classify them as infrastructure failures instead of silently
turning them into empty model outputs.
"""
from __future__ import annotations

import json
import threading
import time
from typing import Any

import requests

RETRIABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}


class ApiError(RuntimeError):
    """A request that did not produce a usable model response."""

    def __init__(self, message: str, *, status: int | None = None, retriable: bool = False):
        super().__init__(message)
        self.status = status
        self.retriable = retriable


class ChatClient:
    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "EMPTY",
        timeout_s: float = 600,
        max_retries: int = 1,
        retry_delay_s: float = 3.0,
    ) -> None:
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key or "EMPTY"
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.retry_delay_s = retry_delay_s
        self._local = threading.local()

    @property
    def _session(self) -> requests.Session:
        session = getattr(self._local, "session", None)
        if session is None:
            session = requests.Session()
            session.headers.update(
                {
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {self.api_key}",
                }
            )
            self._local.session = session
        return session

    def _request(self, method: str, path: str, payload: dict | None = None) -> dict:
        url = f"{self.base_url}{path}"
        last_error: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                response = self._session.request(
                    method, url, json=payload, timeout=(15, self.timeout_s)
                )
            except (requests.ConnectionError, requests.Timeout) as exc:
                last_error = exc
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay_s * (attempt + 1))
                    continue
                raise ApiError(f"transport failure: {exc!r}", retriable=True) from exc

            if response.status_code in RETRIABLE_STATUS:
                body = response.text[:500]
                if attempt < self.max_retries:
                    time.sleep(self.retry_delay_s * (attempt + 1))
                    continue
                raise ApiError(
                    f"HTTP {response.status_code} from {url}: {body}",
                    status=response.status_code,
                    retriable=True,
                )

            if response.status_code >= 400:
                raise ApiError(
                    f"HTTP {response.status_code} from {url}: {response.text[:2000]}",
                    status=response.status_code,
                    retriable=False,
                )

            try:
                return response.json()
            except ValueError as exc:
                raise ApiError(
                    f"non-JSON response from {url}: {response.text[:500]}",
                    status=response.status_code,
                    retriable=False,
                ) from exc

        raise ApiError(f"request failed: {last_error!r}", retriable=True)

    def list_models(self) -> list[str]:
        data = self._request("GET", "/models")
        return [str(entry.get("id")) for entry in data.get("data", [])]

    def chat(
        self,
        messages: list[dict],
        *,
        tools: list[dict] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.0,
        top_p: float = 1.0,
        seed: int = 0,
        extra_body: dict | None = None,
    ) -> dict:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "seed": seed,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"
        if extra_body:
            payload.update(extra_body)

        started = time.perf_counter()
        data = self._request("POST", "/chat/completions", payload)
        latency = time.perf_counter() - started

        choices = data.get("choices") or []
        if not choices:
            raise ApiError(f"response has no choices: {json.dumps(data)[:1000]}")
        choice = choices[0]
        message = choice.get("message") or {}
        usage = data.get("usage") or {}
        return {
            "message": message,
            "content": message.get("content"),
            "tool_calls": message.get("tool_calls") or [],
            "finish_reason": choice.get("finish_reason"),
            "reasoning_content": message.get("reasoning_content"),
            "usage": {
                "prompt_tokens": int(usage.get("prompt_tokens") or usage.get("input_tokens") or 0),
                "completion_tokens": int(
                    usage.get("completion_tokens") or usage.get("output_tokens") or 0
                ),
            },
            "latency": latency,
            "response_id": data.get("id"),
        }
