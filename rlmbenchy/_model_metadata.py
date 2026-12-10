"""Pin DSPy's model metadata to the snapshot bundled in its wheel.

DSPy reads what a model supports and what it costs from a metadata file. It
would fetch the current one from GitHub ``main`` on first use, so an answer
could change without any package version bump. With
``LITELLM_LOCAL_MODEL_COST_MAP=True`` DSPy uses the copy in its installed
wheel and fetches nothing, so ``uv.lock`` is the single source of truth.
LiteLLM, which the ChatGPT transport still calls, reads the same variable for
its own copy.

This module must be imported **before** any ``import dspy`` in the process,
because the variable is read when the metadata is first loaded.
"""

from __future__ import annotations

import os

os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")
