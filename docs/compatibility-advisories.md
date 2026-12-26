# Compatibility advisories

Record an upper bound here when a real incompatibility prevents an upgrade. The [dependency policy](../CONTRIBUTING.md#dependency-policy) explains when to constrain an application dependency and when to limit just the development environment.

For each active bound, give the package and range, the section of `pyproject.toml` that sets it, a way to observe the problem, a link to the upstream issue, and a date to reconsider it. When removing a bound, move the entry to the resolved section and record the date and pull request or commit.

## Active advisories

None. The Python runtime, extras, and development groups in [`pyproject.toml`](../pyproject.toml) have no upper bounds. The separate limit on `uv-build` under `[build-system]` controls the tool that builds the distributions.

## Resolved advisories

<a name="starlette--10-devci-only--resolved-2026-07-05-lifted-by-pr-40"></a>

### Starlette below 1.0 in the test environment

[PR #40](https://github.com/standard-voice/standard_asr/pull/40) proposed lifting `starlette<1.0` on July 5, 2026. The change reached `main` on August 8, 2026, in [`99a6088`](https://github.com/standard-voice/standard_asr/commit/99a60880f52e6a5ce29c48fb874acaafb3f9cc00). The constraint applied only to the development and CI resolution under `[tool.uv] constraint-dependencies`. It never appeared in the package requirements.

#### Why the tests needed a change

Starlette [added support for `httpx2`](https://github.com/Kludex/starlette/pull/3291) in 1.2.0. The server tests still used `httpx`. The original advisory reported `ModuleNotFoundError: httpx2`. The correction dated July 15, 2026, explained that `TestClient` in Starlette 1.2 fell back to `httpx` and issued a deprecation warning. Import failed only if neither client was installed.

The tests switched from `httpx>=0.28` to `httpx2>=2.0` and updated response annotations from `httpx.Response` to `httpx2.Response`. The change removed the upper bound and two warning filters.

#### Why the server needs Starlette 1.3.1 or later

No release in the 0.x series fixed the five advisories below. When the constraint was removed, the lock file resolved to 1.3.1, the first release with all five fixes.

| Advisory | Severity at the time | First fixed version |
| --- | --- | --- |
| [GHSA-86qp-5c8j-p5mr](https://github.com/advisories/GHSA-86qp-5c8j-p5mr) | Medium | 1.0.1 |
| [GHSA-wqp7-x3pw-xc5r](https://github.com/advisories/GHSA-wqp7-x3pw-xc5r) | High | 1.1.0 |
| [GHSA-x746-7m8f-x49c](https://github.com/advisories/GHSA-x746-7m8f-x49c) | Medium | 1.1.0 |
| [GHSA-jp82-jpqv-5vv3](https://github.com/advisories/GHSA-jp82-jpqv-5vv3) | Low | 1.3.0 |
| [GHSA-82w8-qh3p-5jfq](https://github.com/advisories/GHSA-82w8-qh3p-5jfq) | High | 1.3.1 |

The `server` extra began requiring `starlette>=1.3.1` directly. FastAPI 0.132 still required Starlette below 1.0. FastAPI 0.133 removed that limit, so the change also raised the FastAPI minimum to 0.133.
