---
title: First transcription
description: Install a plugin, download a small model, and transcribe a local recording from the terminal or Python.
---

# Transcribe a recording {#quickstart}

The [faster-whisper plugin](https://github.com/standard-voice/std-faster-whisper) can transcribe a file on your CPU. The recording stays on your machine. You need internet access to install the software and download the model files. To try a recognizer that comes with its model files, follow [Try two engines](./two-engines.md).

Save a short recording as `speech.wav` in your working directory. You can use [this English sample from PocketSphinx](https://raw.githubusercontent.com/cmusphinx/pocketsphinx/v5.1.1/test/data/cards/005.wav). If your browser plays it, right-click the link and choose **Save link as**.

## Install the plugin {#install}

Use Git and Python 3.12 or 3.13 for this example. Create a virtual environment in your working directory. Use `python3` in place of `python` if your system requires it.

```bash
python -m venv .venv
```

If Python reports that `ensurepip` is missing, [install the virtual environment package](./installation.md#verify) for your Python version and try again.

On macOS or Linux, activate it in your shell.

```bash
source .venv/bin/activate
```

On Windows, activate the environment in PowerShell.

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the plugin in the active environment. It brings in the version of Standard ASR it needs from GitHub. These are development versions. See [installation](./installation.md) for other setups.

```bash
python -m pip install "std-faster-whisper @ git+https://github.com/standard-voice/std-faster-whisper.git"
```

## Find a model {#discover-installed-engines}

```bash
standard-asr list
```

Look for `faster-whisper/tiny`. This is a **model key**. The part before the slash names the engine. The rest selects a preset. The plugin registers several presets, so you only need to install it once.

If the key is missing, [check the installation](./installation.md#verify) before continuing.

## Download the files {#check-what-the-model-needs-on-disk}

The plugin contains the code to run the recognizer. The `tiny` model needs [weights, configuration, a vocabulary, and a tokenizer](https://github.com/standard-voice/std-faster-whisper/blob/e54f0d58d6cff91ac12e8bd4bcf296b855f3671c/src/std_faster_whisper/_artifacts.py#L55-L82). Check whether the model is available.

```bash
standard-asr status faster-whisper/tiny
```

On a new machine, expect `unavailable` and a required item marked `missing`. Run `pull` to fetch the files from Hugging Face. If the status is already `ready`, skip this step. The example uses the plugin's default settings and asks for no API key.

```bash
standard-asr pull faster-whisper/tiny
```

If the download fails, check that the machine can reach Hugging Face and that your [download policy](./specification/download-policy.md#1-environment-toggle) allows transfers. A model with restricted access can also require a [Hugging Face token](./app-developers/settings.md#example). If you cannot reach Hugging Face, [try PocketSphinx](./two-engines.md#english) in a separate environment.

After a successful download, run `standard-asr status faster-whisper/tiny` again. Continue when it says `ready`.

## Transcribe the recording {#transcribe}

Choose either the command line or Python. Both examples ask this engine to use the CPU. The first call loads the weights into memory.

```bash
standard-asr transcribe faster-whisper/tiny speech.wav --set device=cpu
```

The command prints the recognized text. In the sample, the speaker says “Eight of spades, four of clubs, seven of hearts.” Compare the transcript with what you hear. The recognizer may use digits or miss a word.

To use the result in your application, save the following as `transcribe.py` next to `speech.wav`.

```python
from standard_asr import discover_models

registry = discover_models()
engine = registry.create("faster-whisper/tiny", device="cpu")
result = engine.transcribe("speech.wav")

print(result.text)
for diagnostic in result.diagnostics:
    print(diagnostic.code, diagnostic.message)
```

Run `python transcribe.py` from the same directory. The engine returns a `TranscriptionResult`. Its `text` field holds the transcript. A diagnostic can tell you that the engine ignored an option or that the standard layer converted the audio. A successful call can have no diagnostics.

If you see no text, play the file and check that it contains audible speech. An empty transcript is a valid result. For a failure, start with [troubleshooting](./app-developers/errors.md).

## Next steps {#next-steps}

- [Install a second plugin](./two-engines.md) and [check the features of each model](./app-developers/discover-and-use.md).
- [Read the artifact report](./app-developers/model-files.md) before deploying to a machine without network access.
- [Display live captions](./app-developers/streaming.md) while audio is arriving.
