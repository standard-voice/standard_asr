---
title: Overview
description: Try the same app with two engines, add a recognizer to an existing app, or bring your own model to Standard ASR.
---

# Standard ASR {#standard-asr}

Standard ASR connects applications to speech recognizers. A plugin makes a recognizer available to Python programs, the command line, and the HTTP and WebSocket server. Applications can list installed models, check what each can do, and handle transcripts in a common format.

## Where to start {#start-here}

- **Evaluating the library?** [Try two engines in one application](./two-engines.md). Download a sample recording, add a multilingual recognizer to an English recorder, and see which settings change.
- **Have a recording?** [Transcribe it on your CPU](./quickstart.md) from the terminal or Python. You need internet access to install the plugin and download the model.
- **Already use an app?** [Choose a plugin](./choose-a-plugin.md). Find out where to install it and whether your audio leaves your device.
- **Have a working recognizer?** [Build a plugin](./engine-authors/adapt-an-asr-system.md) in two files, then connect [a batch](./engine-authors/batch.md) or [streaming](./engine-authors/streaming.md) recognizer and [run the compliance checks](./engine-authors/compliance.md).

These pages describe the development version. The API can change before 1.0. If you installed a release from PyPI, [check the version and available commands](./installation.md#core-package).

## Build an application {#who-is-this-for}

In Python, [list the installed models](./app-developers/discover-and-use.md). A plugin can tell you [which settings to ask for](./app-developers/settings.md) and [which files it needs](./app-developers/model-files.md) before you send any audio.

For a recording, [pass a file, URL, or array of samples](./app-developers/audio.md) and [read the result or export subtitles](./app-developers/results.md). For live captions, [open a session](./app-developers/streaming.md) and [handle corrections](./app-developers/caption-updates.md). Even a segment marked `final` can be replaced.

From another language, [upload a recording over HTTP](./tools/http.md) or [stream audio over WebSocket](./tools/websocket.md). [Try both from JavaScript](./tools/javascript.md). The server operator installs the plugins and configures credentials.

If a model is missing, an option is rejected, or part of the transcript disappears, start with [troubleshooting](./app-developers/errors.md). You can [reproduce a problem in the terminal](./tools/command-line.md) without running your application.

## Look up a specific behavior

The [Python API](./reference/index.md) lists signatures, defaults, and exceptions. For example, [`RuntimeParams.language`](./reference/params.md#RuntimeParams.language) describes a language choice for one request.

The [engine protocol](./specification/protocol.md) is in Chinese. When searching for a rule, include its topic code, then select the numbered heading in the results. For example, [LANG R3](./specification/language-selection.md#lang-r3) covers candidate languages, while [RT R3](./specification/runtime-parameters.md#rt-r3) covers engine-specific parameters.

The [CLI](./specification/cli.md), [HTTP](./specification/server-api.md), [WebSocket](./specification/websocket.md), and [download policy](./specification/download-policy.md) specifications are in English.
