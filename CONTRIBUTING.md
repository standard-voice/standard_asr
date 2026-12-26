# Contributing to Standard ASR

If you want to add a recognizer, [build a plugin](https://standard-voice.github.io/standard_asr/docs/engine-authors/adapt-an-asr-system/) in its own package. It can work with applications, the CLI, and the reference server without a change to this repository.

For a change to the shared interface or tools, start with [AGENTS.md](AGENTS.md). Describe the problem from the point of view of an application developer, an engine author, or someone using the application. A short example of the request and the result often explains more than a proposed implementation.

## Setup

Install [uv](https://docs.astral.sh/uv/). From the repository root, set up the development environment with the locked dependencies, optional features, and test tools.

```sh
uv sync --locked --all-extras --all-groups
```

[`.python-version`](.python-version) selects the development interpreter. [`pyproject.toml`](pyproject.toml) specifies the minimum uv version. If the lock is out of date after a dependency change, [update it with the change](#dependency-policy).

To skip mechanical changes when looking up the history of a line, run this optional command once per checkout. GitHub already reads [the list of revisions](.git-blame-ignore-revs).

```sh
git config blame.ignoreRevsFile .git-blame-ignore-revs
```

## Git hooks (prek)

Install [prek](https://github.com/j178/prek) once, then run `prek install` in each checkout. On Windows, run the hooks from Git Bash so the writing check can use Bash.

```sh
uv tool install prek
prek install
```

Before submitting a change, run both commands.

```sh
prek run --all-files
uv run pytest
```

The first runs the commit checks. Ruff can fix and reformat files. Review the diff and rerun the checks after any fixes. The test suite runs at push time, so the first command alone misses it.

[The hook configuration](.pre-commit-config.yaml) installs both stages. On commit and again on push, the applicable hooks check file hygiene, run Ruff and Pyright through uv, audit GitHub Actions with zizmor, and run the Vale writing checks. Only pytest is exclusive to the push stage.

### Prepare a pull request

Keep one logical change per commit. Use a short imperative subject such as `docs(plugins): explain how to test a wheel`. Describe the defect and cite the file and line that settle the behavior. For a design decision, explain why it helps the reader or caller and update the source that defines the rule.

Include a test that would catch the problem when possible. Say which commands you ran and what you observed. Leave the package version to the [release process](#releasing).

## Running the checks manually

Run the check you need from the repository root. The Ruff hook processes Python files. CI checks the full tree, including the formatting of Python examples inside Markdown.

```sh
uv lock --check
uv run ruff format --check
uv run ruff check
uv run pyright
uv run pytest
```

Pyright checks `src/standard_asr`, `tests`, `docs/site/scripts`, and `scripts` in strict mode. Running it through uv gives it the project interpreter. Pytest measures line and branch coverage in `standard_asr`. The coverage job requires 100%.

For a failure with installed engines, use `uv run standard-asr doctor` to [compare NumPy requirements](https://standard-voice.github.io/standard_asr/docs/installation/#conflicts). An empty plugin list is normal in a checkout with only the development dependencies.

For a workflow change, install [actionlint](https://github.com/rhysd/actionlint) separately or use the binary and checksum in the [CI workflow](.github/workflows/ci.yml). To match the CI scanner version, use the zizmor pin in that workflow. The local hook has its own pin.

```sh
actionlint .github/workflows/*.yml
uvx zizmor@1.28.0 .github/workflows/
```

## Writing prose and docs

Read [STYLE.md](STYLE.md) and [TERMINOLOGY.md](TERMINOLOGY.md). Ruff checks docstring structure with pydocstyle. The structure rules exempt tests and documentation examples. The writing standard still applies to their English prose.

Use the [Vale wrapper](scripts/vale.sh) from the repository root. Run `scripts/vale.sh` to see alerts, or `scripts/vale.sh --gate` to fail on any alert. If you change the rules or which files they cover, also run `scripts/vale.sh --selfcheck`.

The wrapper downloads the [pinned Vale binary](scripts/fetch_vale.py) on first use, verifies its SHA-256 digest, and caches it under `.tools/vale/`. For an offline machine, set `VALE` to the path of a local executable. See [the rule sources](.vale/styles/README.md) before changing the baseline.

### Adding documentation

Every Markdown page under [`docs/content/`](docs/content/) ships. Put internal notes in [`docs/internal/`](docs/internal/). Give each public page a frontmatter `title`, use explicit relative links such as `./other-page.md`, and list the page in its directory's `meta.json`. Raw HTML fails the build.

Edit Python API descriptions in the docstrings. If you move a page, a section, or a public symbol, keep old links working. Follow the [site guide](docs/site/README.md) to add a module, check redirects, and test the generated pages.

For a local preview after the Python setup, use Node.js 24 and the pnpm version in [`docs/site/package.json`](docs/site/package.json).

```sh
cd docs/site
pnpm install --frozen-lockfile
pnpm dev
```

## Dependency policy

A package installer reads the requirements in [`pyproject.toml`](pyproject.toml). Contributors and CI also use [`uv.lock`](uv.lock) to reproduce the development environment. The wheel does not include that lock file. An application can therefore install versions we have never used in a locked run.

### Adding or changing a dependency

First check whether the standard library or an existing dependency can do the job. Review a proposed package's license, maintenance, and supply chain. Include the reason for adding it and evidence for the lowest version you support.

- Put a core requirement in `[project.dependencies]` and an optional feature in `[project.optional-dependencies]`. Give each direct dependency a verified lower bound. Raise it only for a feature the code uses or a security requirement.
- Put development tools in the appropriate group under `[dependency-groups]`. Keep the `test` group usable with the core alone. Tools needed only for server tests belong in `test-server`.
- Add an upper bound only for a confirmed incompatibility. Record the affected versions, upstream issue, and review date in [Compatibility advisories](docs/compatibility-advisories.md). For a problem confined to development or CI, prefer `[tool.uv] constraint-dependencies`. That restricts this repository's resolution without narrowing what an application can install.

Run `uv lock` and commit `uv.lock` with the change. All three [lower-bound checks](#ci-channels) must still pass. Leave routine upgrades to [Dependabot](.github/dependabot.yml). Its uv configuration updates the lock file without changing the declared ranges.

### CI channels

The [CI workflow](.github/workflows/ci.yml) tests the locked environment and three other resolutions. All four contribute to `checks-complete`.

| Job | What it exercises |
| --- | --- |
| `test` | The lock file on Python 3.10 through 3.14 on Linux, plus Python 3.13 on macOS and Windows. |
| `lower-bounds` | Python 3.10 with all extras and groups. uv chooses the lowest compatible direct dependencies and the newest indirect dependencies those ranges allow. |
| `core-floor` | Python 3.10 with the core and its test tools. CI checks that both core libraries installed at their declared minimums. FastAPI would otherwise raise the Pydantic minimum. |
| `numpy-floor` | Python 3.13 with NumPy at the minimum for that interpreter and the other locked packages. CI checks the resulting dependencies before testing. |

The daily [canary workflow](.github/workflows/canary.yml) tries the latest stable releases and a separate resolution that allows pre-releases. It runs outside the pull request checks. Only a scheduled failure of the stable job opens or updates the tracking issue.

### When a dependency change breaks CI

Start with the versions in the failing job. A lower-bound run can fail even if you never touched the lock file. A new indirect dependency may have changed the resolution. If a check of the installed minimum fails, look for a missing wheel or another requirement that raised the minimum. If the package installed but the tests fail, fix the code or raise the affected minimum to the first version that works.

For a canary failure, inspect the `lock-drift-latest` or `lock-drift-prerelease` artifact. Try adapting the code before changing a requirement. Record the decision on the tracking issue when there is one. Dependabot pull requests go through the usual checks.

Pytest treats warnings as errors. Fix warnings triggered by our calls. If every allowed version of a dependency triggers a warning inside that dependency, use the narrowest filter possible. Record the reason and removal condition next to `filterwarnings` in `pyproject.toml`.

## CI

For pull requests targeting `main`, `checks-complete` combines the test jobs above with lock freshness, Ruff, Pyright, coverage, package builds, actionlint, zizmor, Vale, and the documentation build and link checks. The build job compares two independent builds and checks the files inside the wheel. Keep actions pinned to commit IDs and grant each job only the permissions it needs.

[Dependency review](.github/workflows/dependency-review.yml) checks licenses and vulnerabilities in a separate workflow. Review its findings even when `checks-complete` passes.

## Releasing

Only [release pull requests](RELEASING.md) prepare a release version and its changelog section. A maintainer starts the release workflow from `main` and approves publication to PyPI after the TestPyPI checks. The workflow creates the GitHub release and opens a pull request for the next development version.

## Contribution licensing

By submitting a pull request to the Standard ASR project, you agree to license your contribution under the project's Apache 2.0 License. You certify that you have the right to submit this contribution and that it does not violate any third-party rights. Your contribution is attributed to you in the git history, and you become part of "The Standard ASR Authors".
