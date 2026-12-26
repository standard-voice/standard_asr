---
title: Use a plugin with your app
description: Choose a recognizer for your language and device, find where to install it, and check whether your app can use it.
---

# Use a plugin with your app

If your app supports Standard ASR, you may be able to change how it recognizes speech without changing the app itself. Start with the app's instructions for adding an engine. If you just want to transcribe a file from a terminal, follow [First transcription](./quickstart.md).

## Decide what matters for your recordings

Suppose you need captions for a meeting in Spanish. A recognizer that transcribes Spanish recordings may still need the entire recording before it can start. For captions during the meeting, check that both the app and the engine support live audio and show updates before you finish speaking.

For a private meeting, check who receives the audio. A plugin can run a recognizer on your device or send audio to a service. A local engine may still download files the first time you use it. [Turning off model downloads](./specification/download-policy.md) does not prevent a remote engine from sending audio.

Read the plugin's requirements before installing it. Check your operating system, the processor or graphics hardware it needs, available memory and disk space, and any account, license, or usage charges. Only install plugins you trust. A plugin can access the same data as the app.

## Install it where the engine runs

- **An app with a plugin manager.** Use the app's installer or settings. A separate installation of Python on your computer may have no effect on the app.
- **An app you installed with Python.** Activate the same environment and follow the [plugin installation instructions](./installation.md#install-an-engine-plugin). Restart the app so it can look for new models.
- **An app connected to a server.** The server operator installs the plugin and supplies its settings. Ask which models are available on that server.

Look for the model in the app's settings. One plugin can add several choices. For example, `std-faster-whisper` is a package you install. `faster-whisper/tiny` is one of the model keys you can select.

## Check the choice

If you have terminal access to the same Python environment, list the keys and inspect one of them. These commands use the plugin from the first transcription.

```bash
standard-asr list
standard-asr show faster-whisper/tiny
standard-asr status faster-whisper/tiny
```

If `list` does not include the model, [check the installation](./installation.md#verify). If the key appears only in the terminal, confirm that the app uses that environment. The app may also filter out models that cannot do the job you selected.

If `status` reports missing files, [check how to get them](./app-developers/model-files.md#terminal). A `ready` report covers the files. You still need to try the engine.

Use a short, non-sensitive recording in your language. Listen for the names and numbers that matter to you and compare them with the transcript. For live captions, also try a pause and a correction. Check how long it takes to see the first words and whether the saved text includes what you said last.

If the app fails, keep the model key and the error message for [troubleshooting](./app-developers/errors.md). Remove credentials, private paths, and transcript text before sharing a report.
