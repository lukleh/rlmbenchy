from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass

import pytest
from pydantic import BaseModel

from rlmbenchy.litellm_responses import (
    drain_litellm_responses_stream,
    register_chatgpt_litellm_models,
)


@dataclass
class _EnumLike:
    value: str


@dataclass
class _Event:
    type: _EnumLike
    output_index: int | None = None
    item: object | None = None


@dataclass
class _Item:
    type: str
    content: list[object]


@dataclass
class _Response:
    output: list[object]


class _PydanticResponse(BaseModel):
    output: list[object]
    usage: dict[str, object] = {}
    model: str = "test-model"


@dataclass
class _Completed:
    response: _Response


class _Stream:
    def __init__(self, events: list[object], response: _Response) -> None:
        self._events = list(events)
        self.completed_response = _Completed(response=response)

    def __iter__(self):
        return iter(self._events)


def test_drain_litellm_responses_stream_hydrates_output_from_done_events() -> None:
    message = _Item(type="message", content=[{"type": "output_text", "text": "hello"}])
    stream = _Stream(
        events=[
            _Event(
                type=_EnumLike("response.output_item.added"),
                output_index=0,
                item=_Item(type="message", content=[]),
            ),
            _Event(
                type=_EnumLike("response.output_item.done"),
                output_index=0,
                item=message,
            ),
        ],
        response=_Response(output=[]),
    )

    response = drain_litellm_responses_stream(stream)

    assert response["output"] == [
        {
            "type": "message",
            "content": [{"type": "output_text", "text": "hello"}],
        }
    ]


def test_drain_litellm_responses_stream_keeps_existing_output() -> None:
    existing = _Item(type="message", content=[{"type": "output_text", "text": "kept"}])
    stream = _Stream(
        events=[],
        response=_Response(output=[existing]),
    )

    response = drain_litellm_responses_stream(stream)

    assert response["output"] == [
        {
            "type": "message",
            "content": [{"type": "output_text", "text": "kept"}],
        }
    ]


def test_drain_litellm_responses_stream_merges_done_and_fallback_items() -> None:
    finalized = _Item(
        type="message", content=[{"type": "output_text", "text": "hello"}]
    )
    fallback_only = _Item(
        type="message", content=[{"type": "output_text", "text": "partial"}]
    )
    stream = _Stream(
        events=[
            _Event(
                type=_EnumLike("response.output_item.done"),
                output_index=0,
                item=finalized,
            ),
            _Event(
                type=_EnumLike("response.output_item.added"),
                output_index=1,
                item=fallback_only,
            ),
        ],
        response=_Response(output=[]),
    )

    response = drain_litellm_responses_stream(stream)

    assert response["output"] == [
        {
            "type": "message",
            "content": [{"type": "output_text", "text": "hello"}],
        },
        {
            "type": "message",
            "content": [{"type": "output_text", "text": "partial"}],
        },
    ]


def test_drain_litellm_responses_stream_hydrates_dict_completed_response() -> None:
    stream = _Stream(
        events=[
            _Event(
                type=_EnumLike("response.output_item.done"),
                output_index=0,
                item={
                    "type": "message",
                    "content": [{"type": "output_text", "text": "hello"}],
                },
            ),
        ],
        response={"output": [], "usage": {"input_tokens": 3}, "model": "test-model"},
    )

    response = drain_litellm_responses_stream(stream)

    assert response == {
        "output": [
            {
                "type": "message",
                "content": [{"type": "output_text", "text": "hello"}],
            }
        ],
        "usage": {"input_tokens": 3},
        "model": "test-model",
    }


def test_drain_litellm_responses_stream_normalizes_pydantic_completed_response() -> (
    None
):
    message = _Item(type="message", content=[{"type": "output_text", "text": "hello"}])
    stream = _Stream(
        events=[
            _Event(
                type=_EnumLike("response.output_item.done"),
                output_index=0,
                item=message,
            ),
        ],
        response=_PydanticResponse(output=[]),
    )

    response = drain_litellm_responses_stream(stream)

    assert response["output"][0]["content"][0]["text"] == "hello"
    assert response["model"] == "test-model"


@pytest.mark.parametrize("model", ["gpt-5.5", "gpt-6.2-sol"])
def test_chatgpt_models_are_registered_in_litellm_model_map(model: str) -> None:
    """The ChatGPT transport adds the models LiteLLM's pinned data predates."""
    register_chatgpt_litellm_models()

    import litellm
    from litellm.utils import supports_native_streaming, supports_reasoning

    assert model in litellm.model_cost
    assert litellm.model_cost[model]["litellm_provider"] == "openai"
    assert supports_native_streaming(model, None) is True
    assert supports_reasoning(model, None) is True


def test_registering_chatgpt_models_prints_no_litellm_provider_warnings() -> None:
    script = (
        "from rlmbenchy.litellm_responses import register_chatgpt_litellm_models\n"
        "register_chatgpt_litellm_models()\n"
        "print('ok')\n"
    )

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=True,
        text=True,
    )

    assert result.stdout.strip() == "ok"
    assert "could not pre-load" not in result.stderr
