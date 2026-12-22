# Security Policy

## Supported version

Security updates are applied to the latest revision of `main`. This project is
experimental and does not currently maintain older release branches.

## Reporting a vulnerability

Please use GitHub's private vulnerability reporting for this repository. Do
not include credentials, sensitive prompts, private datasets, or complete run
logs in a public issue. If private reporting is unavailable, open a public
issue containing only enough non-sensitive information to request a private
contact channel.

## Security model

- `LocalProcessReplRuntime` executes model-generated Python with the current
  user's permissions. It is intended only for trusted models and inputs.
- Runtime JSONL logs intentionally preserve detailed inputs, configuration,
  generated code, and provider responses for reproducibility.
- The web log viewer is unauthenticated and is intended to remain bound to
  `127.0.0.1` unless protected by external access controls.
- Remote datasets and model providers have their own security and data-handling
  terms.

## Known dependency advisories

### diskcache

DSPy 3.5.0 depends on `diskcache` 5.6.3, which is affected by
[`PYSEC-2026-2447`](https://github.com/pypa/advisory-database/blob/main/vulns/diskcache/PYSEC-2026-2447.yaml).
The advisory concerns unsafe deserialization when an attacker can write to a
cache directory that a victim later reads. No fixed `diskcache` release was
listed when this repository was audited on 2026-07-15.

DSPy 3.5 restricts what it deserializes from its disk cache by default, and
the runtime builds its LMs with DSPy response caching turned off. Neither is a
fix for the advisory.

Until the dependency path provides a fix, keep Python and DSPy cache directories
writable only by the current trusted user. Do not reuse cache directories from
untrusted users, archives, containers, or CI artifacts. CI ignores this one
advisory explicitly so that any additional vulnerability still fails the audit.

### orjson

DSPy 3.5.0 depends on `orjson`, which is affected by three advisories
published in December 2026:

- [`PYSEC-2026-4403`](https://osv.dev/vulnerability/PYSEC-2026-4403): hash
  collisions in `orjson.loads()` can substitute one JSON object key for
  another.
- [`PYSEC-2026-4405`](https://osv.dev/vulnerability/PYSEC-2026-4405):
  use-after-free in `orjson.loads()` when it is given a released
  `memoryview`.
- [`PYSEC-2026-4406`](https://osv.dev/vulnerability/PYSEC-2026-4406): heap
  buffer overflow in `orjson.dumps()` when it serializes nested arrays.

Every release up to 3.13.0, the latest when this repository was audited on
2026-12-11, is listed as affected, so no version of the dependency clears
the audit.

This project does not import `orjson`. In DSPy the code a run can reach
that calls it is the response cache, which serializes each request to
compute its key. The runtime builds every LM with that cache turned off,
and a profile cannot turn it on: `cache` under `[lm.request]` is refused.
DSPy also uses `orjson` to save and load programs, to write fine-tuning
data and to stream responses; this project uses none of those. That is a
statement about this project's own runs, not a fix: code that imports
rlmbenchy and uses those DSPy features does reach `orjson`. So does a
`dspy.LM` you build yourself and pass as `sub_lm`, unless you build it with
`cache=False`: DSPy turns its cache on by default.

CI ignores these three advisories explicitly so that any additional
vulnerability still fails the audit. Remove the ignores when a fixed
`orjson` release is in the lock file.
