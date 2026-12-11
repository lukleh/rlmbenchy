"""Pytest-wide bootstrap.

Pins DSPy to its bundled model metadata so test behavior depends on the
installed wheels and no test fetches the current file from GitHub. See
``rlmbenchy/_model_metadata.py`` for the rationale.

Must execute before any ``import dspy``; pytest loads repo-root
``conftest.py`` before test modules, so this is the right hook.
"""

from __future__ import annotations

from rlmbenchy import _model_metadata  # noqa: F401
