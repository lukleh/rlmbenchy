from __future__ import annotations

import socket
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from tests.lm_wire import NativeWire, install_native_wire, write_codex_login

_PYTEST_CONFIG: pytest.Config | None = None


def pytest_configure(config: pytest.Config) -> None:
    global _PYTEST_CONFIG
    _PYTEST_CONFIG = config


def _write_live_line(
    message: str,
    *,
    config: pytest.Config | None = None,
    leading_newline: bool = False,
) -> None:
    prefix = "\n" if leading_newline else ""
    capture_manager = (
        (config or _PYTEST_CONFIG).pluginmanager.get_plugin("capturemanager")
        if (config or _PYTEST_CONFIG) is not None
        else None
    )
    if capture_manager is None:
        sys.__stdout__.write(f"{prefix}{message}\n")
        sys.__stdout__.flush()
        return

    capture_manager.suspend_global_capture(in_=False)
    try:
        sys.__stdout__.write(f"{prefix}{message}\n")
        sys.__stdout__.flush()
    finally:
        capture_manager.resume_global_capture()


def pytest_runtest_setup(item: pytest.Item) -> None:
    if item.get_closest_marker("live_llm") is None:
        return

    _write_live_line(
        f"[live_llm] starting {item.nodeid}",
        config=item.config,
        leading_newline=True,
    )


def pytest_runtest_logreport(report: pytest.TestReport) -> None:
    if report.when != "call" or "live_llm" not in report.keywords:
        return

    _write_live_line(
        f"[live_llm] {report.outcome} {report.nodeid} ({report.duration:.1f}s)",
        leading_newline=True,
    )


_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "::1", "localhost"})
# Where the published datasets are, for the tests marked `live_data`.
_DATASET_DOMAINS = ("huggingface.co", "hf.co", "object.pouta.csc.fi")


def _is_dataset_host(name: str) -> bool:
    return any(
        name == domain or name.endswith(f".{domain}") for domain in _DATASET_DOMAINS
    )


@pytest.fixture(autouse=True)
def _block_external_network(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
) -> Iterator[list[str]]:
    """Fail offline tests that open a connection to a remote host.

    An LM fake that stops intercepting the call does not fail on its own: the
    request reaches the real provider and the test only sees an auth error.
    The refused connection is an error inside the test, and client libraries
    retry or swallow such errors, so the test also fails when it ends.

    A `live_data` test may connect to the hosts of the datasets and no others.

    Yields the refused hosts.
    """
    refused: list[str] = []
    if request.node.get_closest_marker("live_llm") is not None:
        yield refused
        return

    allowed = set(_LOOPBACK_HOSTS)
    if request.node.get_closest_marker("live_data") is not None:
        real_getaddrinfo = socket.getaddrinfo

        # Connections are made to addresses, so note those of the known names.
        def _noting_getaddrinfo(host: Any, *args: Any, **kwargs: Any) -> Any:
            found = real_getaddrinfo(host, *args, **kwargs)
            name = host.decode() if isinstance(host, bytes) else str(host)
            if _is_dataset_host(name):
                allowed.update(str(entry[4][0]) for entry in found)
            return found

        monkeypatch.setattr(socket, "getaddrinfo", _noting_getaddrinfo)

    real_connect = socket.socket.connect
    real_connect_ex = socket.socket.connect_ex

    def _refuse_remote(address: Any) -> None:
        host = address[0] if isinstance(address, tuple) and address else None
        if isinstance(host, str) and host not in allowed:
            refused.append(host)
            raise RuntimeError(
                f"Offline test tried to connect to {host!r}. Mark the test "
                "`live_llm` or replace the remote call with a fake."
            )

    def _guarded_connect(self: socket.socket, address: Any) -> Any:
        _refuse_remote(address)
        return real_connect(self, address)

    def _guarded_connect_ex(self: socket.socket, address: Any) -> Any:
        _refuse_remote(address)
        return real_connect_ex(self, address)

    monkeypatch.setattr(socket.socket, "connect", _guarded_connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _guarded_connect_ex)
    yield refused
    if refused:
        pytest.fail(
            f"Offline test tried to connect to {sorted(set(refused))}. Mark the "
            "test `live_llm` or replace the remote call with a fake."
        )


@pytest.fixture
def native_wire(monkeypatch: pytest.MonkeyPatch) -> NativeWire:
    """The requests DSPy's native engine sends; none leaves the process."""

    return install_native_wire(monkeypatch)


# DSPy works out where the Codex login is when it is imported, so a changed
# HOME alone does not move it.
_CODEX_LOGIN_PATH = "dspy._vendor.lm15.auth.CODEX_CLI_AUTH_PATH"


@pytest.fixture(autouse=True)
def _no_real_codex_login(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """Keep offline tests away from the Codex login of whoever runs them.

    DSPy reads `~/.codex/auth.json` itself for an `openai-codex` model, and
    rewrites it when the token is about to expire. A test that builds such an
    LM without the `codex_home` fixture finds no login at all.
    """
    if request.node.get_closest_marker("live_llm") is not None:
        return
    missing = tmp_path_factory.mktemp("no-codex-login") / ".codex" / "auth.json"
    monkeypatch.setattr(_CODEX_LOGIN_PATH, missing)


@pytest.fixture
def codex_home(
    _no_real_codex_login: None, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> Path:
    """A temporary HOME that holds a made-up Codex login.

    Every test that builds an `openai-codex` LM uses it. DSPy's credential
    lock lands under this HOME too.
    """
    home = tmp_path / "home"
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.delenv("CODEX_HOME", raising=False)
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    monkeypatch.delenv("LM15_LOCK_DIR", raising=False)
    monkeypatch.setattr(_CODEX_LOGIN_PATH, write_codex_login(home))
    return home
