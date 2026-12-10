"""Pin where DSPy's model metadata comes from.

``rlmbenchy/_model_metadata.py`` and the repo-root ``conftest.py`` set
``LITELLM_LOCAL_MODEL_COST_MAP`` before DSPy is imported, so DSPy reads the
metadata snapshot bundled in its wheel and never fetches the current file
from GitHub. If an assertion here fails, the variable is no longer set early
enough in the import chain.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import textwrap


def test_local_model_metadata_is_enabled() -> None:
    assert os.environ.get("LITELLM_LOCAL_MODEL_COST_MAP", "").lower() == "true"


def test_importing_rlmbenchy_pins_model_metadata_without_network_access() -> None:
    """A fresh process, with the variable unset and every socket refused:
    importing the package sets the variable, and DSPy then answers a question
    about a model from its bundled snapshot."""
    script = textwrap.dedent(
        """
        import os
        import socket


        def refuse(*args, **kwargs):
            raise RuntimeError("network access")


        socket.socket.connect = refuse
        socket.socket.connect_ex = refuse
        socket.create_connection = refuse
        socket.getaddrinfo = refuse

        import rlmbenchy

        print(os.environ["LITELLM_LOCAL_MODEL_COST_MAP"])

        from rlmbenchy.rlm.lm import build_lm

        lm = build_lm(
            api_base="https://openrouter.ai/api/v1",
            model="openrouter/openai/gpt-oss-20b",
            api_key="test-key",
        )
        print(lm.supports_reasoning, lm.supports_response_schema)
        """
    )
    env = {
        name: value
        for name, value in os.environ.items()
        if name != "LITELLM_LOCAL_MODEL_COST_MAP"
    }

    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        check=True,
        text=True,
        env=env,
    )

    assert result.stdout.split() == ["True", "False", "False"]


def test_litellm_and_the_openai_sdk_are_not_installed() -> None:
    """The LM layer runs on DSPy's native engine alone. A dependency that
    brings either package back changes which engine DSPy may pick elsewhere
    and what gets installed, so it should be a deliberate decision."""
    assert importlib.util.find_spec("litellm") is None
    assert importlib.util.find_spec("openai") is None
