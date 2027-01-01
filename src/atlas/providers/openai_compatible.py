"""OpenAI-compatible chat providers for local and hosted models."""

from __future__ import annotations

import json
import logging
import os
import time
from abc import abstractmethod
from typing import Any

import requests

from atlas.exceptions import ConfigError, ProviderError, ProviderTimeoutError, ProviderUnavailableError
from atlas.models import ModelConfig, ToolDefinition
from atlas.providers.base import BaseProvider, ChatResponse

logger = logging.getLogger(__name__)


class OpenAICompatibleProvider(BaseProvider):
    name = "openai-compatible"

    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 timeout: int = 120, extra_headers: dict[str, str] | None = None) -> None:
        self.base_url = (base_url or os.environ.get("OPENAI_BASE_URL") or "https://api.openai.com/v1").rstrip("/")
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY") or os.environ.get("OPENROUTER_API_KEY") or ""
        self.timeout = timeout
        self.extra_headers = extra_headers or {}

    def list_models(self) -> list:
        headers = self._headers()
        try:
            resp = requests.get(f"{self.base_url}/models", headers=headers, timeout=self.timeout)
            resp.raise_for_status()
            return resp.json().get("data", [])
        except requests.exceptions.Timeout as e:
            raise ProviderTimeoutError(f"list_models timed out: {e}") from e
        except requests.ConnectionError as e:
            raise ProviderUnavailableError(f"Cannot reach {self.base_url}: {e}") from e
        except requests.HTTPError as e:
            raise ProviderError(f"list_models HTTP error: {e}") from e

    def _headers(self) -> dict[str, str]:
        h = {"Content-Type": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        h.update(self.extra_headers)
        return h

    def chat(self, model: ModelConfig, input: str, tools: list[ToolDefinition] | None = None,
             stream: bool = False) -> ChatResponse:
        messages = [{"role": "user", "content": input}]
        return self.chat_messages(model, messages, tools=tools)

    def _post_chat(self, payload: dict, timeout: int) -> requests.Response:
        return requests.post(f"{self.base_url}/chat/completions", json=payload,
                             headers=self._headers(), timeout=timeout)

    def chat_messages(self, model: ModelConfig, messages: list[dict],
                      tools: list[ToolDefinition] | None = None) -> ChatResponse:
        payload: dict[str, Any] = {
            "model": model.id,
            "messages": messages,
            "temperature": model.temperature,
            "max_tokens": model.max_tokens,
        }
        if tools:
            payload["tools"] = [
                {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools
            ]
        t0 = time.monotonic()
        try:
            resp = self._post_chat(payload, model.timeout)
            resp.raise_for_status()
            data = resp.json()
        except requests.exceptions.Timeout as e:
            raise ProviderTimeoutError(f"chat timed out after {model.timeout}s") from e
        except requests.ConnectionError as e:
            raise ProviderUnavailableError(f"Cannot reach {self.base_url}: {e}") from e
        except requests.HTTPError as e:
            raise ProviderError(f"HTTP error for model={model.id}: {e}") from e
        except ValueError as e:
            raise ProviderError(f"invalid JSON: {e}") from e
        latency_ms = (time.monotonic() - t0) * 1000
        return self._normalize(data, latency_ms)

    @staticmethod
    def _coerce(args: Any) -> tuple[Any, str | None]:
        if args is None:
            return {}, None
        if isinstance(args, dict):
            return args, None
        if isinstance(args, str):
            try:
                decoded = json.loads(args)
            except ValueError as e:
                return args, f"arguments are not valid JSON: {e}"
            if isinstance(decoded, dict):
                return decoded, None
            return args, f"arguments JSON is {type(decoded).__name__}, expected object"
        return args, f"arguments should be object, got {type(args).__name__}"

    @staticmethod
    def _normalize(data: dict, latency_ms: float | None) -> ChatResponse:
        choices = data.get("choices", []) if isinstance(data, dict) else []
        msg = choices[0].get("message", {}) if choices else {}
        text = msg.get("content") or ""
        tool_calls: list[dict] = []
        for call in msg.get("tool_calls") or []:
            func = call.get("function", {}) if isinstance(call, dict) else {}
            args = func.get("arguments")
            args, err = OpenAICompatibleProvider._coerce(args)
            tool_calls.append({"name": func.get("name") or call.get("name"), "arguments": args, "raw": call, "parse_error": err})
        usage = data.get("usage", {}) if isinstance(data, dict) else {}
        return ChatResponse(raw=data, tool_calls=tool_calls, text=text, latency_ms=latency_ms,
                            prompt_tokens=usage.get("prompt_tokens"), completion_tokens=usage.get("completion_tokens"),
                            total_tokens=usage.get("total_tokens"))


class OpenAIProvider(OpenAICompatibleProvider):
    name = "openai"
    def __init__(self, api_key: str | None = None, timeout: int = 120) -> None:
        super().__init__(base_url="https://api.openai.com/v1", api_key=api_key or os.environ.get("OPENAI_API_KEY"), timeout=timeout)


class OpenRouterProvider(OpenAICompatibleProvider):
    name = "openrouter"
    def __init__(self, api_key: str | None = None, timeout: int = 120) -> None:
        super().__init__(base_url="https://openrouter.ai/api/v1", api_key=api_key or os.environ.get("OPENROUTER_API_KEY"), timeout=timeout,
                         extra_headers={"HTTP-Referer": "https://github.com/atlas", "X-Title": "Atlas"})


class _ToolGateway(OpenAICompatibleProvider):
    """Hosted benchmarks with a fixed endpoint and a provider-specific key."""

    endpoint: str
    key_env: str
    model_filters: dict[str, str] | None = None
    chat_headers: dict[str, str] | None = None

    def __init__(self, api_key: str | None = None, timeout: int = 120) -> None:
        # Reject missing credentials before the generic adapter can fall back
        # to an unrelated OpenAI or OpenRouter key.
        key = (api_key if api_key is not None else os.getenv(self.key_env, "")).strip()
        if not key or not key.isascii() or not key.isprintable() or " " in key:
            raise ConfigError(f"Set {self.key_env} or pass --api-key for {self.name}")
        super().__init__(base_url=self.endpoint, api_key=key, timeout=timeout)

    def _authenticate(self, request: requests.PreparedRequest) -> requests.PreparedRequest:
        # Explicit auth takes precedence over .netrc while retaining proxy and CA settings.
        request.headers.update(self._headers())
        return request

    def _send(self, method: str, path: str, **kwargs: Any) -> requests.Response:
        response = requests.request(method, self.endpoint + path, auth=self._authenticate,
                                    allow_redirects=False, **kwargs)
        if not 200 <= response.status_code < 300:
            raise ProviderError(f"{self.name} returned HTTP {response.status_code}")
        return response

    def _post_chat(self, payload: dict, timeout: int) -> requests.Response:
        return self._send("POST", "/chat/completions", headers=self.chat_headers,
                          json=payload, timeout=timeout)

    @staticmethod
    def _normalize(data: dict, latency_ms: float | None) -> ChatResponse:
        # A gateway error must never score as a successful abstention.
        choices = data.get("choices") if isinstance(data, dict) else None
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ProviderError("Missing chat completion")
        choice = choices[0]
        message = choice.get("message")
        if (data.get("error") is not None or choice.get("error") is not None
                or choice.get("finish_reason") == "error" or not isinstance(message, dict)):
            raise ProviderError("Invalid chat completion")
        text, calls = message.get("content"), message.get("tool_calls")
        if text is not None and not isinstance(text, str):
            raise ProviderError("Invalid message content")
        if calls is not None and not isinstance(calls, list):
            raise ProviderError("Invalid tool calls")
        if not (text or "").strip() and not calls:
            text = message.get("refusal")
            if not isinstance(text, str) or not text.strip():
                raise ProviderError("Empty chat completion")
        for call in calls or []:
            function = call.get("function") if isinstance(call, dict) else None
            name = function.get("name") if isinstance(function, dict) else None
            if not isinstance(name, str) or not name.strip():
                raise ProviderError("Invalid tool call")
        if data.get("usage") is None:
            data = {**data, "usage": {}}
        elif not isinstance(data["usage"], dict):
            raise ProviderError("Invalid token usage")
        for field in ("prompt_tokens", "completion_tokens", "total_tokens"):
            count = data["usage"].get(field)
            if count is not None and (type(count) is not int or count < 0):
                raise ProviderError(f"Invalid token count for {field}")
        response = OpenAICompatibleProvider._normalize(data, latency_ms)
        response.text = text or ""
        return response

    @abstractmethod
    def _supports_tools(self, model: dict) -> bool:
        """Select catalog entries appropriate for native tool benchmarks."""

    def list_models(self) -> list[str]:
        """Return the IDs accepted by --model rather than display labels."""
        try:
            resp = self._send("GET", "/models", params=self.model_filters, timeout=self.timeout)
            data = resp.json()
        except (requests.RequestException, ValueError) as exc:
            raise ProviderError(f"Could not list {self.name} models") from exc
        if not isinstance(data, dict) or not isinstance(data.get("data"), list):
            raise ProviderError(f"Invalid {self.name} model list")
        return [
            m["id"] for m in data["data"]
            if isinstance(m, dict) and isinstance(m.get("id"), str) and m["id"]
            and m["id"].isprintable() and self.api_key not in m["id"] and self._supports_tools(m)
        ]


class CheaperInferenceProvider(_ToolGateway):
    name = "cheaper-inference"
    endpoint = "https://api.cheaperinference.com/v1"
    key_env = "CHEAPER_INFERENCE_API_KEY"
    model_filters = {"type": "text", "feature": "tool-use"}
    chat_headers = {"x-ci-model-lock": "1", "x-ci-techniques": "off"}

    def _supports_tools(self, model: dict) -> bool:
        endpoints = model.get("supported_endpoints")
        return isinstance(endpoints, list) and "/v1/chat/completions" in endpoints


class FreeAIProvider(_ToolGateway):
    name = "freeai"
    endpoint = "https://www.freeai.com/api/v1"
    key_env = "FREEAI_API_KEY"

    def _supports_tools(self, model: dict) -> bool:
        return model["id"] in {"auto/coding:free", "auto/chat:free", "auto/reasoning:free"}


class LMStudioProvider(OpenAICompatibleProvider):
    name = "lmstudio"
    def __init__(self, base_url: str = "http://localhost:1234/v1", timeout: int = 120) -> None:
        super().__init__(base_url=base_url, timeout=timeout)


class VLLMProvider(OpenAICompatibleProvider):
    name = "vllm"
    def __init__(self, base_url: str = "http://localhost:8000/v1", timeout: int = 120) -> None:
        super().__init__(base_url=base_url, timeout=timeout)


class LlamaCppProvider(OpenAICompatibleProvider):
    name = "llama-cpp"
    def __init__(self, base_url: str = "http://localhost:8080/v1", timeout: int = 120) -> None:
        super().__init__(base_url=base_url, timeout=timeout)
