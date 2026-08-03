"""Model abstraction and a small OpenAI-compatible HTTP implementation."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from typing import Any, Protocol, Sequence
from urllib import error, request

from .conversation import Conversation, ToolCall


@dataclass(frozen=True, slots=True)
class ModelResponse:
    """Provider-neutral part of a model response needed by AgentLoop."""

    content: str | None
    tool_calls: tuple[ToolCall, ...] = ()


class ModelClient(Protocol):
    """Structural interface implemented by real and test model clients.

    A Protocol avoids forcing clients to inherit a base class.  Any object with
    a compatible `complete` method can drive AgentLoop.
    """

    def complete(
        self,
        conversation: Conversation,
        tools: Sequence[dict[str, Any]],
    ) -> ModelResponse:
        """Return the model's next text response or requested tool calls."""
        ...


class ModelClientError(RuntimeError):
    """Raised when the remote model endpoint cannot produce a valid response."""


class OpenAICompatibleClient:
    """Dependency-free client for OpenAI-compatible Chat Completions APIs.

    Configuration may be passed explicitly or read from `OPENAI_API_KEY`,
    `OPENAI_MODEL`, and `OPENAI_BASE_URL`.  Explicit values are helpful in tests
    and multi-provider applications; environment variables are convenient for
    the command-line example.
    """

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 60.0,
    ) -> None:
        self.model = model or os.getenv("OPENAI_MODEL", "")
        self.api_key = api_key or os.getenv("OPENAI_API_KEY", "")
        self.base_url = (base_url or os.getenv("OPENAI_BASE_URL") or
                         "https://api.openai.com/v1").rstrip("/")
        self.timeout = timeout

        if not self.model:
            raise ValueError("Set OPENAI_MODEL or pass model explicitly.")
        if not self.api_key:
            raise ValueError("Set OPENAI_API_KEY or pass api_key explicitly.")

    def complete(
        self,
        conversation: Conversation,
        tools: Sequence[dict[str, Any]],
    ) -> ModelResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": conversation.as_openai_messages(),
        }
        if tools:
            # `auto` lets the model decide whether it needs a tool.  Omitting
            # both fields when no tools exist supports stricter providers.
            payload["tools"] = list(tools)
            payload["tool_choice"] = "auto"

        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        http_request = request.Request(
            f"{self.base_url}/chat/completions",
            data=body,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )

        try:
            with request.urlopen(http_request, timeout=self.timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
        except error.HTTPError as exc:
            # Include the response body because compatible providers usually put
            # their actionable validation error there.  Never include the key.
            detail = exc.read().decode("utf-8", errors="replace")
            raise ModelClientError(
                f"Model API returned HTTP {exc.code}: {detail}"
            ) from exc
        except (error.URLError, TimeoutError) as exc:
            raise ModelClientError(f"Could not reach model API: {exc}") from exc
        except json.JSONDecodeError as exc:
            raise ModelClientError("Model API returned invalid JSON.") from exc

        return self._parse_response(data)

    @staticmethod
    def _parse_response(data: Any) -> ModelResponse:
        """Parse a Chat Completions response and preserve useful diagnostics.

        Some compatible gateways return an error object with HTTP status 200.
        Treating that object as a malformed assistant message hides the actual
        cause, so error envelopes are detected before parsing `choices`.
        """
        if not isinstance(data, dict):
            raise ModelClientError(
                "Model API returned JSON with an unexpected top-level type: "
                f"{type(data).__name__}."
            )

        if "error" in data:
            raise ModelClientError(
                "Model API returned an error: "
                f"{OpenAICompatibleClient._format_api_error(data['error'])}"
            )

        try:
            choices = data["choices"]
            # The official Chat Completions shape uses a list.  A few otherwise
            # compatible gateways collapse a single choice into an object, so
            # accept that common variation as well.
            choice = choices[0] if isinstance(choices, list) else choices
            message = choice["message"]
            calls = tuple(
                ToolCall(
                    id=item["id"],
                    name=item["function"]["name"],
                    arguments=item["function"]["arguments"],
                )
                # Some gateways emit `tool_calls: null` instead of omitting the
                # field or returning an empty list.  All three mean that the
                # assistant did not request a tool.
                for item in (message.get("tool_calls") or [])
            )
            return ModelResponse(content=message.get("content"), tool_calls=calls)
        except (KeyError, IndexError, TypeError) as exc:
            keys = ", ".join(sorted(str(key) for key in data)) or "<none>"
            preview = json.dumps(data, ensure_ascii=False, default=str)
            if len(preview) > 800:
                preview = f"{preview[:800]}..."
            raise ModelClientError(
                "Model API response is not compatible with Chat Completions "
                f"(`choices[0].message` is missing). Top-level fields: {keys}. "
                f"Response preview: {preview}"
            ) from exc

    @staticmethod
    def _format_api_error(value: Any) -> str:
        """Render common provider error fields without dumping a huge response."""
        if isinstance(value, dict):
            parts = [
                f"{key}={value[key]}"
                for key in ("message", "type", "code")
                if value.get(key) is not None
            ]
            if parts:
                return "; ".join(parts)
        text = json.dumps(value, ensure_ascii=False, default=str)
        return text if len(text) <= 800 else f"{text[:800]}..."
