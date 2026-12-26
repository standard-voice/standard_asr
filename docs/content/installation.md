---
title: Installation
description: Choose a compatible core and plugin, add audio or server support, and check which Python environment runs the CLI.
---

# Install Standard ASR {#installation}

For your [first transcription](./quickstart.md), install the plugin in that guide. It installs the core and the command line for you. If you use an existing app, first check [where the app runs the engine](./choose-a-plugin.md#install-it-where-the-engine-runs).

## Choose a version {#core-package}

These pages describe the development version on `main`. It accepts engines that implement [protocol `0.2.x`](./specification/protocol-version.md). A plugin with a package version of `0.1.0` can implement protocol `0.2.0`.

Check which core package the plugin requires. Two plugins can speak the same protocol but import different versions of the Python API. For example, [the Apple Neural Engine plugin at revision `b7e3906`](https://github.com/standard-voice/std_qwen3asr_ane/blob/b7e39069e59e29745dfe97471ff0d035b276b8c6/pyproject.toml#L16) pins the core to `97bfdb2`. Upgrading just the core to `main` would break the plugin's [import of `DeclaredCapabilities`](https://github.com/standard-voice/std_qwen3asr_ane/blob/b7e39069e59e29745dfe97471ff0d035b276b8c6/std_qwen3asr_ane/src/std_qwen3asr_ane/plugin.py#L33). Follow the plugin's install instructions and [check whether it loads](#verify).

The core requires Python 3.10 or later, NumPy, and Pydantic. An engine can have narrower requirements. Use a virtual environment for each application. Installing two plugins in one environment means they share a Python interpreter and dependencies.

## Install from GitHub {#install-from-source}

With Git on your path, you can install the current development version of the core. It provides the Python API, the `standard-asr` command, and plugin discovery. You still need an engine to recognize speech.

```bash
python -m pip install "standard-asr @ git+https://github.com/standard-voice/standard_asr.git@main"
```

For a published release, use `python -m pip install standard-asr`. Check which commands that version provides with `standard-asr --help`. Release `0.1.1` lacks the `status` and `pull` commands used in the quickstart. If your application already uses that release, [check what changes on upgrade](./upgrade.md).

Either installation gives you a snapshot. To edit the source and run the tests, follow [Contributing](https://github.com/standard-voice/standard_asr/blob/main/CONTRIBUTING.md).

## Install a plugin {#install-an-engine-plugin}

A plugin registers model keys in the Python environment where you install it. Install only plugins you trust. Each runs with the same permissions as your application.

For example, [std-faster-whisper](https://github.com/standard-voice/std-faster-whisper) includes the Git version of the core in its dependencies. Install both with one command.

```bash
python -m pip install "std-faster-whisper @ git+https://github.com/standard-voice/std-faster-whisper.git"
```

In an existing [uv project](https://docs.astral.sh/uv/), add the dependency to the project and run commands through uv.

```bash
uv add "std-faster-whisper @ git+https://github.com/standard-voice/std-faster-whisper.git"
uv run standard-asr list
```

A branch can change on the next install. Record the resolved revisions in a lock file such as `uv.lock` when you need to reproduce an environment. If adding a plugin fails, [compare its dependencies with the other plugins and the core](#conflicts).

## Add optional features {#optional-extras}

Choose extras when you need them. To add both to the development version, run the following in the same environment.

```bash
python -m pip install "standard-asr[audio,server] @ git+https://github.com/standard-voice/standard_asr.git@main"
```

For one extra, use `[audio]` or `[server]`. With a published version, the corresponding package names are `standard-asr[audio]` and `standard-asr[server]`.

### Audio decoding and resampling {#audio-extra}

If the engine accepts your file directly, it handles decoding. When Standard ASR needs a waveform, it can read basic 8-bit or 16-bit PCM WAV files from local paths with Python's `wave` module. WAV data in memory takes a different path.

The `audio` extra adds `soundfile` for decoding files and in-memory bytes, and SciPy for resampling. The formats available through `soundfile` depend on its audio library. Without SciPy, Standard ASR uses NumPy to resample.

If the built-in reader and `soundfile` cannot decode a recording, Standard ASR can try FFmpeg. Install `ffmpeg` and `ffprobe` separately and put both on your path. Installing the `audio` extra does not install these commands.

### Reference server {#server-extra}

The `server` extra adds FastAPI, Starlette, `python-multipart`, Uvicorn, and `websockets`. It supplies the dependencies for [`standard-asr serve`](./specification/cli.md#standard-asr-serve). Engines that require waveforms for uploaded files may also need the `audio` extra.

## Check the active environment {#verify}

```bash
standard-asr list
standard-asr compliance entrypoints
standard-asr doctor
```

`list` shows registered model keys. `compliance entrypoints` loads the declarations and tries to construct engines. `doctor` compares NumPy requirements. If it reports an incomplete analysis, [check the note at the end of the report](#conflicts). A new environment may lack the optional `packaging` library. To check model files, use [`status`](./specification/cli.md#standard-asr-status-enginemodel).

If `python -m venv .venv` fails because `ensurepip` is missing, install your system's virtual environment package for that Python version (for example, `python3-venv` on Debian), then create the environment again.

If `standard-asr` is missing or the list is empty, check which interpreter, command, and packages your shell sees.

```bash
python -c "import sys, shutil; print(sys.executable); print(shutil.which('standard-asr'))"
python -m pip show standard-asr std-faster-whisper
```

Both paths should point into the same virtual environment. Replace `std-faster-whisper` with your plugin's distribution name. If you installed it elsewhere, activate that environment or install the plugin alongside your application. Restart a running application or server so it can discover the new model keys.

## Two plugins need different versions {#conflicts}

If installation failed, start with the package names and version ranges in the installer's error. `standard-asr doctor` can only see installed plugins. For those, run both checks.

```bash
python -m pip check
standard-asr doctor
```

`pip check` asks whether the installed packages meet their declared requirements. `doctor` asks whether the core and plugins could share a version of NumPy on this interpreter. It reads the direct requirements. If it prints `numpy None` for a plugin, it found no applicable NumPy declaration for that package.

### Can a different NumPy version help? {#compare-requirements}

Consider two example plugins on Python 3.12. Here are the relevant lines from a `doctor` report.

```text
  - news/small [std-news] numpy >=2
  - studio/small [std-studio] numpy <2
  core: [standard-asr] numpy >=1.26
```

Each plugin shares a range with the core. No NumPy version satisfies both plugins. Look for compatible plugin releases or run them in separate environments and processes. One option is to [start a server](./tools/http.md#start) for each environment on a different port. Your application chooses the server for each model.

With just `std-studio` on Python 3.12, `doctor` can report no conflict while `pip check` rejects an installed NumPy 2.x. A version such as 1.26.4 satisfies both declarations. Let your installer resolve the full set of packages together in a clean environment.

On Python 3.13 the core needs NumPy 2.1 or later. Even alone, `std-studio` conflicts with the core. Use a plugin version that supports NumPy 2 or an older interpreter that both packages support.

If `doctor` exits 1, read the notes. An [incomplete analysis](./specification/cli.md#standard-asr-doctor) also gives 1. If `packaging` is missing, run `python -m pip install "packaging>=26.1"` in the active environment and try again. For other limits, including indirect dependencies and binary compatibility, see [DEP.5](./specification/dependencies.md#dep-5).
