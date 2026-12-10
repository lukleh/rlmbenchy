"""A stand-in for the HTTP transport of DSPy's native engine.

DSPy's native engine (lm15) sends its requests over its own HTTP client,
built on the standard library, and DSPy exports no test double for it. This
module is the one place the tests reach into DSPy's vendored copy of lm15 to
replace it. Everything above the transport runs for real: `build_lm`, DSPy's
request building, routing and the provider's wire format, in both directions.
"""

from __future__ import annotations

import base64
import json
import time
from collections.abc import Callable
from pathlib import Path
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
    """The system prompt of a chat request, or of a Responses request."""

    if "messages" not in body:
        return str(body.get("instructions") or "")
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


CODEX_ACCOUNT_ID = "acct_test"


def _unsigned_jwt(claims: dict[str, Any]) -> str:
    def _segment(value: dict[str, Any]) -> str:
        raw = json.dumps(value).encode()
        return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()

    return f"{_segment({'alg': 'none'})}.{_segment(claims)}.signature"


def write_codex_login(
    home: Path, *, expires_in_s: int = 3600, account_id: str = CODEX_ACCOUNT_ID
) -> Path:
    """A made-up Codex login under ``home``, in the file DSPy reads."""

    token = _unsigned_jwt(
        {
            "https://api.openai.com/auth": {"chatgpt_account_id": account_id},
            "exp": int(time.time()) + expires_in_s,
        }
    )
    path = home / ".codex" / "auth.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    login = {
        "auth_mode": "chatgpt",
        "tokens": {
            "id_token": token,
            "access_token": token,
            "refresh_token": "made-up-refresh-token",
            "account_id": account_id,
        },
    }
    path.write_text(json.dumps(login), encoding="utf-8")
    path.chmod(0o600)
    return path


_RESPONSE = {"id": "resp_1", "object": "response", "created_at": 1}
RESPONSES_USAGE = {
    "input_tokens": 11,
    "input_tokens_details": {"cached_tokens": 4},
    "output_tokens": 7,
    "output_tokens_details": {"reasoning_tokens": 3},
    "total_tokens": 18,
}


def responses_created(model: str) -> dict[str, Any]:
    return {
        "type": "response.created",
        "response": {**_RESPONSE, "model": model, "status": "in_progress"},
    }


def responses_text(text: str) -> list[dict[str, Any]]:
    """The stream events of one answer, without the event that ends it."""

    return [
        {
            "type": "response.output_item.added",
            "output_index": 0,
            "item": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "status": "in_progress",
                "content": [],
            },
        },
        {
            "type": "response.output_text.delta",
            "output_index": 0,
            "item_id": "msg_1",
            "content_index": 0,
            "delta": text,
        },
        {
            "type": "response.output_item.done",
            "output_index": 0,
            "item": responses_message(text),
        },
    ]


def responses_message(text: str) -> dict[str, Any]:
    return {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "status": "completed",
        "content": [{"type": "output_text", "text": text, "annotations": []}],
    }


def responses_completed(model: str, text: str) -> dict[str, Any]:
    return {
        "type": "response.completed",
        "response": {
            **_RESPONSE,
            "model": model,
            "status": "completed",
            "output": [responses_message(text)],
            "usage": RESPONSES_USAGE,
        },
    }


def responses_failed(model: str, *, code: str = "server_error") -> dict[str, Any]:
    """The event the ChatGPT backend ends a failed response with."""

    return {
        "type": "response.failed",
        "response": {
            **_RESPONSE,
            "model": model,
            "status": "failed",
            "output": [],
            "error": {"code": code, "message": "The model failed."},
        },
    }


def _event_stream(events: list[dict[str, Any]]) -> bytes:
    lines = [f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events]
    return ("".join(lines) + "data: [DONE]\n\n").encode()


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
        # The events a Responses stream carries in place of a completed
        # answer, given the model.
        self.stream_events: Callable[[str], list[dict[str, Any]]] | None = None

    def options(self, index: int = -1) -> dict[str, Any]:
        """A request body without the prompt."""

        return {
            key: value
            for key, value in self.bodies[index].items()
            if key not in ("messages", "input", "instructions")
        }

    def respond(self, request: Any) -> FakeResponse:
        body = json.loads(request.body) if request.body else {}
        self.urls.append(request.url)
        self.bodies.append(body)
        self.headers.append({name.lower(): value for name, value in request.headers})
        if self.status != 200:
            error = {"error": {"message": "refused", "code": self.status}}
            return FakeResponse(self.status, json.dumps(error).encode(), reason="ERR")
        if request.url.endswith("/responses"):
            return self._respond_with_stream(body)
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

    def _respond_with_stream(self, body: dict[str, Any]) -> FakeResponse:
        model = str(body.get("model"))
        if self.stream_events is not None:
            events = self.stream_events(model)
        else:
            text = self.answer(body)
            events = [
                responses_created(model),
                *responses_text(text),
                responses_completed(model, text),
            ]
        data = _event_stream(events)
        return FakeResponse(
            200, data, headers=[("content-type", "text/event-stream")], chunks=[data]
        )


def install_native_wire(monkeypatch: pytest.MonkeyPatch) -> NativeWire:
    """Answer every request of DSPy's native engine from a `NativeWire`."""

    wire = NativeWire()
    monkeypatch.setattr(
        StdlibTransport, "stream", lambda self, request: wire.respond(request)
    )
    return wire
