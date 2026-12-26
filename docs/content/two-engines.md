---
title: Try two engines
description: Install an English recognizer, run a small model picker, then add faster-whisper without editing the application.
---

# One application, two engines {#two-engines}

Suppose you ship a recorder with a small English recognizer. Someone wants to use it for interviews in Spanish. Can they add a multilingual engine without waiting for you to release a new version?

Transcribe a short clip with PocketSphinx, then add faster-whisper. You can check what changes in the application before you download a second model. Both recognizers run locally.

## Install the English example {#english}

Use an empty directory, Git, and CPython 3.13. You need internet access for installation. The [PocketSphinx 5.1.1 wheel](https://pypi.org/project/pocketsphinx/5.1.1/#files) includes its American English model. Check for a wheel for your platform first. These steps work on Linux x86-64. If you have no matching wheel, [try faster-whisper on its own](./quickstart.md).

Create a virtual environment. Replace `python` with `python3.13` or `py -3.13` if necessary.

```bash
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on macOS or Linux, or `.\.venv\Scripts\Activate.ps1` in Windows PowerShell. If `venv` or `ensurepip` is missing, [check your Python installation](./installation.md#verify).

Stay in the same directory for the rest of the tutorial. The two paths below install the core and the [example plugin](https://github.com/standard-voice/standard_asr/tree/main/docs/examples/pocketsphinx) from the same checkout. If you already have a copy of the project, skip the clone and replace both occurrences of `./standard_asr` with its path.

```bash
git clone https://github.com/standard-voice/standard_asr.git
python -m pip install --only-binary=pocketsphinx ./standard_asr ./standard_asr/docs/examples/pocketsphinx
standard-asr list
```

Look for `my-engine/english` and `my-engine/live`. These are two presets of one plugin. Both accept recordings. Only the second can accept microphone input a little at a time. The example handles one short utterance per session.

## Try a recording {#sample}

Use a short English recording in mono 16-bit PCM at 16 kHz. Save it as `speech.wav`. If you need a sample, [download this recording from PocketSphinx](https://raw.githubusercontent.com/cmusphinx/pocketsphinx/v5.1.1/test/data/cards/005.wav) of someone naming three playing cards.

You can also download the sample from the terminal with curl. In Windows PowerShell, use `curl.exe`. Skip this command if you already have `speech.wav`.

```bash
curl -fL https://raw.githubusercontent.com/cmusphinx/pocketsphinx/v5.1.1/test/data/cards/005.wav -o speech.wav
```

Run the recognizer in the directory containing the file.

```bash
standard-asr transcribe my-engine/english speech.wav
```

For the test recording, look for `eight of spades four of clubs seven of hearts`. You may also see `audio_conversion`. The plugin expects an array of samples, so the library decoded the WAV file for it. No account or separate model download is needed.

## Give the user a choice {#picker}

Save this as `pick.py`. With no arguments it lists the installed model keys. Give it a key to inspect that model. Add a filename to transcribe a recording. The optional `--language` flag lets you pick a language for one recording.

```python
import sys
from argparse import ArgumentParser

from standard_asr import (
    ArtifactAcquisitionError,
    ArtifactUnavailableError,
    RuntimeParams,
    discover_models,
)

parser = ArgumentParser()
parser.add_argument("key", nargs="?")
parser.add_argument("file", nargs="?")
parser.add_argument("--language")
args = parser.parse_args()
if args.language is not None and args.file is None:
    parser.error("--language needs a recording.")

registry = discover_models(strict=True)
keys = registry.names()
if args.key is None:
    if not keys:
        raise SystemExit("Install a plugin in this Python environment.")
    print(*keys, sep="\n")
    raise SystemExit()

if args.key not in keys:
    raise SystemExit("Run python pick.py to see the available model keys.")

engine = registry.create(args.key)
live = engine.supports("streaming_input") and engine.supports("streaming_output")
choose_language = engine.supports("batch.language.runtime_override")
languages = engine.properties.selectable_languages if choose_language else []
print("Live captions:", live)
print("Offer Spanish:", "es" in languages)

if args.file is not None:
    if not engine.supports("batch"):
        raise SystemExit("Choose a model that accepts recordings.")
    if args.language is not None and args.language not in languages:
        raise SystemExit(f"{args.key} does not offer {args.language} as a per-recording choice.")
    options = RuntimeParams(language=args.language)
    try:
        result = engine.transcribe(args.file, options)
    except (ArtifactUnavailableError, ArtifactAcquisitionError) as error:
        check = f"standard-asr status {args.key}"
        raise SystemExit(f"Model files: {error.reason}. Run {check} for details.") from error
    print(result.text)
    for diagnostic in result.diagnostics:
        print(diagnostic.code, diagnostic.message, file=sys.stderr)
```

Run the program three ways.

```bash
python pick.py
python pick.py my-engine/english speech.wav
python pick.py my-engine/live
```

For `my-engine/english` both answers are `False` and you should get the same transcript as in the terminal. For `my-engine/live` the first answer changes to `True`. A recorder could enable its [live captions](./app-developers/streaming.md) button for this preset. Both still recognize only English.

Try `python pick.py my-engine/english speech.wav --language es`. The recorder rejects the choice before it sends any audio. Even `--language en` would request a setting this preset cannot change. Leave the flag out for a fixed-language model.

If no models appear, [check which Python environment runs the program](./installation.md#verify). Strict discovery also stops on invalid registrations or [conflicting plugins](./engine-authors/plugin-entry-points.md#naming-rules).

## Install a second plugin {#second-plugin}

Leave `pick.py` alone. Install [std-faster-whisper](https://github.com/standard-voice/std-faster-whisper) in the same environment. It uses the development version of Standard ASR.

```bash
python -m pip install "std-faster-whisper @ git+https://github.com/standard-voice/std-faster-whisper.git"
python pick.py
python pick.py faster-whisper/tiny
```

The original two entries are still there. New keys start with `faster-whisper/`. For `faster-whisper/tiny` the two answers are `True`. It allows a language choice on each recording and lists `es` as a choice.

If you also see `faster-whisper/distil-large-v3`, try it without a filename. It accepts a language option but leaves Spanish out of its list. That is why the picker checks both the capability and the list. Neither check requires the weights. This picker offers only the exact choices on the list. The [protocol](./specification/language-selection.md#lang-r4) also allows more specific language tags.

To compare the two transcripts, [download the tiny model](./quickstart.md#check-what-the-model-needs-on-disk) from Hugging Face, then run the same program with the new key.

```bash
python pick.py faster-whisper/tiny speech.wav
```

If you see `downloads_disabled` or `missing`, [check the model files](./app-developers/model-files.md#terminal). You can keep using `my-engine/english` while the other model is unavailable.

## Request Spanish {#spanish}

If you have a Spanish interview, save a short excerpt as `interview.wav`. Run `python pick.py faster-whisper/tiny interview.wav --language es`. The picker passes [`RuntimeParams(language="es")`](./app-developers/request-options.md#language) for that recording. Omitting the flag uses the model's default again. The option tells the recognizer which language to listen for. It cannot translate the English sample into Spanish.

The application still passes the same file and reads the same fields. It has no imports from either plugin. The recognition, supported languages, and available settings depend on which model you select.

## Use this in your own application {#next}

These two plugins can start with default settings and accept a local file. A different plugin may need credentials or send audio to a service. [Build a settings form](./app-developers/settings.md) before you create the engine. Explain where the recording goes before you send it. [Refresh the registry](./app-developers/discover-and-use.md#1-discover-installed-engines) after installing a plugin in a running application.

To make your recognizer appear in this picker, [register a preset and test it](./engine-authors/adapt-an-asr-system.md). To use a plugin from another language, run the [reference server](./tools/http.md).
