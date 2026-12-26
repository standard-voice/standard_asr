# Standard ASR

Standard ASR defines and enforces a Python interface for automatic speech recognition. An application can discover installed models, check what each engine supports, send audio, and read a transcript through that interface. An engine author can adapt a recognizer once and distribute it as a plugin.

This repository contains the library and tools. Recognition code, weights, and training belong elsewhere. Each plugin, such as `std-faster-whisper` or `std-mlx-audio`, is a separate Python distribution.

Start with [README.md](README.md) for today's behavior. Under `src/standard_asr/`, the package docstrings explain how the pieces fit together.

- `contract` defines shared data types. `runtime` runs requests. `audio` prepares inputs. `plugins` discovers models through installed entry points.
- `toolchain` provides the CLI, the `doctor` dependency checks, and the FastAPI reference server for HTTP and WebSocket. `compliance.py` provides the checks engine authors run.

The project is in pre-release. Choose the best long-term design even when it breaks backward compatibility.

## Stakeholders — consider all three in every decision

1. Application developers need stable calls across engines, automatic discovery, and a clear way to check each model's requirements. Give them priority when needs conflict.
2. Engine authors need a straightforward way to implement the interface and use the shared CLI, server, and compliance tests without writing code for individual applications.
3. End users need to choose a recognizer for their language, work, and hardware. An application that supports the required features should be able to offer a compatible plugin when it discovers it.

## Principles

[The mission](docs/content/mission.md) is the authority for the project's philosophy. Change a shared principle there first and update this file in the same change.

### Keep one source of truth

- The pages under `docs/content/specification/` define the protocol, wire API, CLI, and download policy.
- A type signature and its docstring define the Python API's promise. The implementation shows how the library keeps it.
- [TERMINOLOGY.md](TERMINOLOGY.md) defines the project's terms and points to the code that owns each controlled vocabulary.
- Define a number or default once, where it belongs. Use a named constant for a shared value. Keep a field's default on the field.

Repeat a fact where a reader needs it. Include only the part they need, point to the authority, and check the copy against it. If two sources disagree, first work out which problem each solves and what the design requires. Say when the design itself missed a case.

### Design for the application

Keep discovery automatic and make choices and consequences clear. Include common operations such as audio loading and SRT and WebVTT rendering. Keep heavy dependencies optional through extras such as `audio` and `server`.

### Prefer explicit behavior

Never hide errors, losses, data transfers, or degraded results. Never report a failed operation as successful. When a useful result is possible, disclose any assumption or loss in a structured diagnostic. A warning should explain what can go wrong and what to do, in proportion to the risk. When no useful result is possible, fail with a clear error. A silent wrong transcript is the worst outcome.

### Make the API predictable

Apply the same care you expect of the standard library. Choose names deliberately. Someone should be able to use the API correctly from the documentation and signature alone.

### Design for the long term

Consider all three groups over the next ten years. The effort to implement a better design is easy to misjudge. Do not use that estimate to justify a worse one. Ongoing complexity counts. Justify a larger design against a smaller one that solves the problem. Make changes in small, reviewable steps.

### Reason from first principles

Start with the problem a decision solves. Ask why an existing design works and challenge the answer, including during review. Resolve unclear premises. If a rule in this file conflicts with the reason for having it, explain the conflict and fix the rule.

### Trust model

The application, the library, and installed plugins run as one trusted party. Guard against mistakes. The library cannot stop a malicious plugin. Treat user input and every request to the reference server as untrusted.

The deployment handles authentication and rate limits. The operator is trusted, but never read a safety setting such as `allow_private_urls` from an environment variable. Before adding a defense, identify whom it protects against and whose responsibility it is. `src/standard_asr/runtime/redaction.py` owns the rules and limits for handling secrets.

## Conventions

- Keep hardware and platform features optional. The core runs everywhere. Provide a graceful fallback or a clear error when a feature is unavailable. CI covers macOS, Windows, and Linux.
- Run both `prek run --all-files` and `uv run pytest` before calling a change done. The suite runs at push time, so a normal `prek run` omits it. See [Git hooks](CONTRIBUTING.md#git-hooks-prek).
- Prefer the standard library and existing dependencies. Check a new dependency's license, maintenance, and supply chain against the [dependency policy](CONTRIBUTING.md#dependency-policy).
- Treat the CLI's output as an interface. `toolchain/cli.py` prints results to stdout and errors to stderr. Keep every log line off stdout.

### Documentation

Every Markdown page under `docs/content/` ships. Give it a frontmatter `title` and link to other pages with explicit relative paths such as `./other-page.md`. Raw HTML fails the build. Keep unpublished material in `docs/internal/`.

Read [docs/site/README.md](docs/site/README.md) before changing the site itself. It is a separate TypeScript program with its own Node and pnpm checks. The prose standard applies to its visible English, including the home page and samples. Review those by hand because Vale cannot read TypeScript.

The site builds the API reference from docstrings. Changing a function or docstring needs no site edit. For a new module that belongs in the reference, add it to `MODULE_PAGES` in `docs/site/scripts/dump_api.py` and name it in a page's `api_module` under `docs/content/reference/`. The build checks the two lists against each other.

## Writing

Write for someone who knows software and has never seen this project. Use plain words in every language, including the Chinese specifications and working notes. Draw project terms from [TERMINOLOGY.md](TERMINOLOGY.md) or the code. Explain unfamiliar terms at first use.

Check every technical claim against the code. When an authority settles a change, name the defect in the commit message and cite that authority by path and line. Otherwise, state the design decision and why you made it, and update the authority itself.

Write code, comments, and logs in English. Give each commit one logical change and a concise, imperative subject. Let the editor wrap Markdown prose.

Read the relevant sections of [STYLE.md](STYLE.md) before writing and review the result with its checklist. Its scope includes docstrings, comments, runtime strings, Markdown, and GitHub writing, including commit messages. Keep Chinese documents in Chinese. The English style rules do not apply to them. The other requirements here still do.
