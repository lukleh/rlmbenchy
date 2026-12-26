# Contributing

Contributions are welcome. This is an experimental source-first project, so
changes should keep the runtime behavior, tests, and documentation aligned.

## Setup

Install Python 3.12 or 3.13 and `uv`, then run:

```bash
uv sync --frozen --dev
```

The web viewer additionally requires a current Node.js release:

```bash
npm --prefix rlmbenchy/visualizers/web ci
```

## Checks

Run these before submitting a pull request:

```bash
uv run ruff check .
uv run ruff format --check .
uv run ty check
uv run pytest -q
npm --prefix rlmbenchy/visualizers/web run typecheck
npm --prefix rlmbenchy/visualizers/web run build
```

Tests marked `live_llm` use real model providers and may cost money. They are
excluded from the default test command and should not be required for ordinary
pull requests.

Tests marked `live_data` read the published benchmark datasets. They check that
every OOLONG and BrowseComp-Plus gold answer can be scored, and that the other
public datasets still load. They need no credentials, call no model and can
connect only to the hosts of the datasets. CI runs them weekly; run them
yourself when you change a dataset loader or the scoring:

```bash
uv run pytest -q -m live_data
```

Start Docker before you run the suite; the Docker REPL tests need it.

Never edit `rlmbenchy/visualizers/web/static/app.js`: the build generates it from
`rlmbenchy/visualizers/web/src/app.ts`. Rebuild and commit it with every change
there.

## Pull requests

Keep changes focused, add tests for behavior changes, update relevant docs, and
include the validation commands you ran. Never commit credentials, private
datasets, generated run outputs, or sensitive log files.

## Releasing

1. Set a new version in `pyproject.toml`.
2. Run the checks above and `./scripts/check-wheel.sh`, which installs the wheel
   away from the checkout and tries the CLI and the bundled files.
3. Run `uv build`, look through the files in `dist/`, upload them to TestPyPI,
   and try that installation.
4. Publish the same files to PyPI.

Release notes keep the ChatGPT subscription profiles marked as experimental and
repeat the warnings about `~/.codex/auth.json` from the README.
