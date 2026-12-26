---
title: Transcribe from the terminal
description: Pick an installed model, check its files, and use the CLI in a script that handles failures.
---

# Transcribe a file from the terminal {#terminal}

With the [plugin and model files installed](../quickstart.md), run this command in the directory containing your recording.

```bash
standard-asr transcribe faster-whisper/tiny speech.wav --set device=cpu
```

The transcript goes to standard output. Messages about the conversion or the engine go to standard error. An empty line can be a successful transcription of silence. Check the exit code to tell whether the command succeeded.

## Choose a model {#choose}

```bash
standard-asr list
standard-asr show faster-whisper/tiny
standard-asr status faster-whisper/tiny --set device=cpu
```

Use a key from `list`. With `show` you can see the plugin's capabilities, what it may need to download, and which settings it accepts. Use `status` to inspect the actual files on this machine. For a different model, replace the key in each command and check whether the model accepts `device`.

If a required file is missing and you want to download it, run `standard-asr pull faster-whisper/tiny --set device=cpu`. If the plugin asks you to accept terms or sign in, follow the [instructions in its report](../app-developers/model-files.md#failures).

### Check the files in a script {#require-ready}

Plain `status` can exit 0 with a report that says `unavailable`. In Bash, use `--require-ready` and `&&` to run the second command only if the first exits 0.

```bash
standard-asr status faster-whisper/tiny --set device=cpu --require-ready &&
  standard-asr transcribe faster-whisper/tiny speech.wav --set device=cpu
```

The check passes for `ready` and `not_applicable`. A hosted recognizer can have no files to manage and still [need an API key](../app-developers/model-files.md#terminal). Test a short recording to check the whole setup. To prevent downloads during inference, also set [the download policy](../specification/download-policy.md#1-environment-toggle).

## Pass settings and request options {#options}

In a Bash shell, you can request segment times and get the complete result as JSON.

```bash
standard-asr transcribe faster-whisper/tiny speech.wav \
  --set device=cpu \
  --options '{"word_timestamps":"segment"}' \
  --json
```

`--set` supplies one engine setting as a string. For several settings you can repeat it or pass a JSON object with `--config`. Settings apply to the instance this command creates. The next command starts a new process.

`--options` describes this transcription. Check that `batch.word_timestamps` lists `"segment"` under `granularities`. To request word times, check for `"word"` and use that value instead. A boolean such as `true` is invalid. See [request options](../app-developers/request-options.md) for languages, prompts, and speaker labels.

Keep credentials out of command arguments and shell history. Use the plugin's documented environment variables for them.

## Read a result in a script {#scripts}

The CLI prints the result directly with `--json`. This script runs the command, leaves standard error visible, and only reads the JSON on success.

```python
import json
import subprocess

command = [
    "standard-asr",
    "transcribe",
    "faster-whisper/tiny",
    "speech.wav",
    "--set",
    "device=cpu",
    "--json",
]
process = subprocess.run(command, stdout=subprocess.PIPE, encoding="utf-8")
if process.returncode != 0:
    raise SystemExit(process.returncode)

result = json.loads(process.stdout)
print(result["text"])
for notice in result["diagnostics"]:
    print(notice["level"], notice["code"])
```

For `transcribe`, exit 2 usually means you can fix the key, input, settings, or request. Exit 1 can mean the engine failed. Check the error message before retrying. Other commands have their own [exit codes](../specification/cli.md#exit-codes).

If `list` shows no models, check the [active environment](../installation.md#verify). If the model is listed but fails to load, try [troubleshooting](../app-developers/errors.md). For a service that accepts uploads, [start the local server](./http.md).
