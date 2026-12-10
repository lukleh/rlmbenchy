"""A stand-in for the HTTP transport of DSPy's native engine.

DSPy's native engine (lm15) sends its requests over its own HTTP client,
built on the standard library, and DSPy exports no test double for it. This
module is the one place the tests reach into DSPy's vendored copy of lm15 to
replace it. Everything above the transport runs for real: `build_lm`, DSPy's
request building, routing and the provider's wire format, in both directions.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from typing import Any

import pytest
from dspy._vendor.lm15.testing import FakeResponse
from dspy._vendor.lm15.transports import StdlibTransport

CHAT_ANSWER = (
    "[[ ## reasoning ## ]]\nInspect first.\n\n"
    "[[ ## code ## ]]\n```python\nprint(1)\n```\n\n"
    "[[ ## completed ## ]]"
)
JSON_ANSWER = json.dumps(
    {"reasoning": "Inspect first.", "code": "```python\nprint(1)\n```"}
)
PROVIDER_REASONING = "Provider-side thoughts."


def system_text(body: dict[str, Any]) -> str:
    """The system prompt of a chat request."""

    parts: list[str] = []
    for message in body.get("messages", []):
        if message["role"] not in ("system", "developer"):
            continue
        content = message["content"]
        if isinstance(content, str):
            parts.append(content)
        else:
            parts.extend(part.get("text", "") for part in content)
    return "".join(parts)


def answer_for(instructions: str, plain: str = "ok") -> str:
    """An answer the adapter that wrote ``instructions`` can parse."""

    if "Outputs will be a JSON object" in instructions:
        return JSON_ANSWER
    if "[[ ## " in instructions:
        return CHAT_ANSWER
    return plain


class NativeWire:
    """What reached the transport, and what the provider answers."""

    def __init__(self) -> None:
        self.urls: list[str] = []
        self.bodies: list[dict[str, Any]] = []
        self.headers: list[dict[str, str]] = []
        # An HTTP status other than 200 makes every request fail with it.
        self.status = 200
        # The token counts a chat completion reports.
        self.usage: dict[str, Any] = {
            "prompt_tokens": 5,
            "completion_tokens": 3,
            "total_tokens": 8,
        }
        # The provider's own reasoning, returned next to the answer.
        self.reasoning: str | None = PROVIDER_REASONING
        self.answer: Callable[[dict[str, Any]], str] = lambda body: answer_for(
            system_text(body)
        )

    def options(self, index: int = -1) -> dict[str, Any]:
        """A request body without the prompt."""

        return {
            key: value for key, value in self.bodies[index].items() if key != "messages"
        }

    def respond(self, request: Any) -> FakeResponse:
        body = json.loads(request.body) if request.body else {}
        self.urls.append(request.url)
        self.bodies.append(body)
        self.headers.append({name.lower(): value for name, value in request.headers})
        if self.status != 200:
            error = {"error": {"message": "refused", "code": self.status}}
            return FakeResponse(self.status, json.dumps(error).encode(), reason="ERR")
        message: dict[str, Any] = {"role": "assistant", "content": self.answer(body)}
        if self.reasoning:
            message["reasoning"] = self.reasoning
        completion = {
            "id": "chatcmpl_1",
            "object": "chat.completion",
            "created": 1,
            "model": body.get("model"),
            "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
            "usage": self.usage,
        }
        return FakeResponse(200, json.dumps(completion).encode())


def install_native_wire(monkeypatch: pytest.MonkeyPatch) -> NativeWire:
    """Answer every request of DSPy's native engine from a `NativeWire`."""

    wire = NativeWire()
    monkeypatch.setattr(
        StdlibTransport, "stream", lambda self, request: wire.respond(request)
    )
    return wire
