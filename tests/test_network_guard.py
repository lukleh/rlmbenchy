"""The guard in ``tests/conftest.py`` that keeps offline tests off the network."""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
# TEST-NET-1: reserved for documentation, never routed.
_REMOTE = ("192.0.2.1", 443)


@pytest.mark.parametrize("method", ["connect", "connect_ex"])
def test_guard_refuses_remote_connection(
    method: str, _block_external_network: list[str]
) -> None:
    with (
        socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock,
        pytest.raises(RuntimeError, match="Offline test tried to connect"),
    ):
        getattr(sock, method)(_REMOTE)

    assert _block_external_network == ["192.0.2.1"]
    # The attempt was the point of this test, so it must not fail it.
    _block_external_network.clear()


def test_guard_allows_loopback_connection(_block_external_network: list[str]) -> None:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        with socket.create_connection(server.getsockname(), timeout=5):
            pass

    assert _block_external_network == []


def _run_probe(tmp_path: Path, body: str) -> subprocess.CompletedProcess[str]:
    """Run one test function under the guard, in a pytest of its own."""
    probe = tmp_path / "test_probe.py"
    probe.write_text(textwrap.dedent(body), encoding="utf-8")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "-p",
            "tests.conftest",
            "-c",
            os.devnull,
            "--rootdir",
            str(tmp_path),
            str(probe),
        ],
        capture_output=True,
        check=False,
        cwd=_REPO_ROOT,
        text=True,
    )


def test_test_that_swallows_the_refusal_still_fails(tmp_path: Path) -> None:
    """Client libraries retry and wrap connection errors, so the test body
    often never sees the guard's own exception."""
    result = _run_probe(
        tmp_path,
        """
        import socket


        def test_swallows_the_error():
            try:
                socket.create_connection(("192.0.2.1", 443), timeout=1)
            except Exception:
                pass
        """,
    )

    assert result.returncode != 0
    assert "Offline test tried to connect to ['192.0.2.1']" in result.stdout


def test_live_test_is_not_guarded(tmp_path: Path) -> None:
    result = _run_probe(
        tmp_path,
        """
        import socket

        import pytest


        @pytest.mark.live_llm
        def test_connect_is_untouched():
            assert socket.socket.connect.__name__ == "connect"
        """,
    )

    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize(
    ("name", "reached"),
    [
        ("huggingface.co", True),
        ("cdn.hf.co", True),
        ("api.openai.com", False),
        ("nothuggingface.co", False),
        ("huggingface.co.example.com", False),
    ],
)
def test_live_data_test_reaches_only_the_dataset_hosts(
    tmp_path: Path, name: str, reached: bool
) -> None:
    # The probe answers every name with this address of its own machine, which
    # the guard does not know as loopback. No request leaves it.
    result = _run_probe(
        tmp_path,
        f"""
        import socket

        import pytest


        @pytest.fixture(scope="module", autouse=True)
        def names():
            with pytest.MonkeyPatch.context() as patch:
                patch.setattr(
                    socket,
                    "getaddrinfo",
                    lambda host, port, *_args, **_kwargs: [
                        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("0.0.0.0", port))
                    ],
                )
                yield


        @pytest.mark.live_data
        def test_connects():
            with socket.socket() as server:
                server.bind(("127.0.0.1", 0))
                server.listen(1)
                port = server.getsockname()[1]
                socket.create_connection(({name!r}, port), timeout=5).close()
        """,
    )

    assert (result.returncode == 0) is reached, result.stdout
    assert ("Offline test tried to connect" in result.stdout) is not reached
