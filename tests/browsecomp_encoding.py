"""Encode made-up BrowseComp-Plus rows the way the dataset stores real ones."""

from __future__ import annotations

import base64
import hashlib
from typing import Any

from rlmbenchy.datahub.workloads.browsecomp_plus.source import CANARY


def encode(value: Any) -> Any:
    if isinstance(value, str):
        key = hashlib.sha256(CANARY.encode()).digest()
        data = value.encode()
        return base64.b64encode(
            bytes(byte ^ key[index % len(key)] for index, byte in enumerate(data))
        ).decode()
    if isinstance(value, list):
        return [encode(item) for item in value]
    if isinstance(value, dict):
        return {name: encode(item) for name, item in value.items()}
    return value


def decode(text: str) -> str:
    """Undo `encode` for one text, byte by byte and apart from the loader."""
    key = hashlib.sha256(CANARY.encode()).digest()
    data = base64.b64decode(text)
    return bytes(
        byte ^ key[index % len(key)] for index, byte in enumerate(data)
    ).decode()


def encode_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        name: value if name == "query_id" else encode(value)
        for name, value in row.items()
    }
