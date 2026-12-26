---
title: Use a plugin with your app
description: Check whether your app can change recognizers, where to install a plugin, and who gets your recordings.
---

# Use a plugin with your app

Start with your app's help or speech settings. Look for instructions on changing the recognizer or adding a Standard ASR plugin. A plugin gives the app a way to use a particular recognizer. One plugin can add several models to the menu.

The app decides which models you can select. If it has a fixed list or you cannot find setup instructions, ask the app's developer whether you can add a model yourself. Installing a package elsewhere on your computer may have no effect.

To transcribe a file directly from the terminal, use [First transcription](./quickstart.md).

## Decide what matters for your recordings

Suppose you need captions for a meeting in Spanish. A recognizer that transcribes Spanish recordings may need the whole recording before it can start. For captions during the meeting, check that the app and the model both support live audio. If you want to see words as you speak, ask whether they show interim results.

### Does my recording leave this device? {#where-audio-goes}

Check where the recognizer runs. If your app uses a server, the recording has to reach that server. The plugin there may send it to another service. If the recognizer runs on your laptop, check what the app does with the recording and transcript afterward. It can still sync them to the cloud.

For a private meeting, ask the app provider which services receive the audio, who keeps a copy, and how to delete it. [Turning off model downloads](./specification/download-policy.md) only controls transfers of files the recognizer needs. It cannot keep a recording on your device.

### Do I need an account? {#accounts}

Standard ASR has no account system. Your app may have its own sign-in. A model publisher may ask you to accept terms or sign in to download files. A recognition service can also require an API key and charge for use. If a team runs the service for you, ask the operator who supplies the key.

The first use of a model can start a download. Before relying on it offline, check the app's model settings for a download option, then test with a short recording while disconnected. A successful test tells you the model can work offline. It cannot tell you what the app sends when you reconnect.

### What you might need to install {#examples}

Only install plugins you trust. A plugin can access the same data as the app. Check which versions the app supports and read the plugin author's requirements first.

- [faster-whisper](https://github.com/standard-voice/std-faster-whisper) can recognize speech on your CPU. The `tiny` model needs files from Hugging Face, including the model weights and tokenizer. You can [download them before recording](./quickstart.md#check-what-the-model-needs-on-disk). The plugin accepts a token for models with restricted access. See the [software and model licenses](https://github.com/standard-voice/std-faster-whisper/blob/main/LICENSE-THIRD-PARTY.md).
- [MLX Audio](https://github.com/standard-voice/std-mlx-audio) runs on a Mac with Apple silicon and Metal. Check the memory requirements and [license for the particular model](https://github.com/standard-voice/std-mlx-audio/blob/main/LICENSE-THIRD-PARTY.md) you want.
- [Qwen3-ASR](https://github.com/standard-voice/std-qwen3-asr) sends audio to a server. By default, the `flash` model calls DashScope, a hosted service that requires an API key. Check the service's prices and data policy. The `0.6b` and `1.7b` presets normally connect to a server you or your organization run. The [plugin license](https://github.com/standard-voice/std-qwen3-asr/blob/main/LICENSE) covers the client software. Check model and service terms separately.

## Install it where the engine runs

If the app has a plugin manager, use its installer or settings. If it connects to a server, the server operator installs the plugin and supplies its settings. Ask the operator which models are available and whether you need an account.

If you installed the app with Python, activate the same environment and follow the [plugin installation instructions](./installation.md#install-an-engine-plugin).

Restart the app and look for the model in its speech settings. The name in the menu can differ from the package name. For example, `std-faster-whisper` is a package you install. `faster-whisper/tiny` is one of the model keys you can select.

## Check the choice

Try a short, non-sensitive recording in your language. Compare the names and numbers you hear with the transcript. For live captions, also try a pause and a correction. Check how long it takes to see the first words and whether the saved text includes what you said last.

If the model is missing, check whether you selected a task it supports. An app may hide a model that only accepts recordings when you open the microphone. If you need help, save the model name and the error message for the app's support team. Remove credentials, private paths, and transcript text before sharing a report.

### If you have terminal access {#terminal}

Run these commands in the same environment as the app. They use the plugin from the first transcription.

```bash
standard-asr list
standard-asr show faster-whisper/tiny
standard-asr status faster-whisper/tiny
```

If `list` does not include the model, [check the installation](./installation.md#verify). If `show` fails, [check whether the plugin loads](./app-developers/errors.md#when-each-exception-fires). If `status` reports missing files, [check how to get them](./app-developers/model-files.md#terminal).

A `ready` report covers the files. For [`qwen3-asr/flash`](./app-developers/model-files.md#terminal), you can see `not_applicable` because the service manages the model files. The first transcription still fails if the API key is missing.
