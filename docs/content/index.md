---
title: Overview
description: Learn how Standard ASR connects your application to a recognizer and where to start with recordings, live captions, and plugins.
---

# Standard ASR {#standard-asr}

Standard ASR lets a Python application use different speech recognizers through one interface. The application sends audio and reads a transcript. An installed plugin supplies the engine that runs the recognizer or calls a service.

[Transcribe your first recording](./quickstart.md) with a small model on your CPU. You can use the terminal or Python. You need a recording and internet access for the initial setup.

Already using an app with Standard ASR? [Choose a plugin for your device](./choose-a-plugin.md). To make your own recognizer available to apps, [build your first plugin](./engine-authors/adapt-an-asr-system.md).

These pages cover the development version. The API can change before 1.0. If you installed a release from PyPI, [check the version and available commands](./installation.md#core-package).

## Choose an engine for an application {#who-is-this-for}

Suppose you are building a meeting recorder. One person needs a local recognizer to keep audio on their laptop. Another needs a service that supports their language. You can [offer a choice of installed models](./app-developers/discover-and-use.md) and call `engine.transcribe(path)` for either one if both support recordings.

A service may require an API key and send audio off the device. A local engine may need [files on disk](./app-developers/model-files.md). Speaker labels, word times, and live captions are optional. Check [what the selected engine supports](./app-developers/discover-and-use.md#5-check-capabilities-before-relying-on-a-feature) before offering those features.

## Use a recognizer {#start-here}

- For a recording, [run the CLI](./tools/command-line.md) or [send audio from Python](./app-developers/audio.md). Then [read the result or export subtitles](./app-developers/results.md).
- For live audio, [open a session](./app-developers/streaming.md) and [handle corrections to captions](./app-developers/caption-updates.md).
- For a client in another language, send a recording over [HTTP](./tools/http.md) or stream audio over [WebSocket](./tools/websocket.md).

If something failed, start with [troubleshooting](./app-developers/errors.md). It covers missing plugins, rejected options, audio errors, and incomplete transcripts.

## Bring your own recognizer

[Build an installable plugin](./engine-authors/adapt-an-asr-system.md) in two files. Verify that an application can find your preset before you connect [a batch recognizer](./engine-authors/batch.md) or [a streaming recognizer](./engine-authors/streaming.md). Then [test the installed package](./engine-authors/compliance.md) and check what it returns for a real recording.

## Look up a specific behavior

The [Python API](./reference/index.md) lists signatures, defaults, and exceptions. For example, [`RuntimeParams.language`](./reference/params.md#RuntimeParams.language) describes a language choice for one request.

The [engine protocol](./specification/protocol.md) is in Chinese. When searching for a rule, include its topic code, then select the numbered heading in the results. For example, [LANG R3](./specification/language-selection.md#lang-r3) covers candidate languages, while [RT R3](./specification/runtime-parameters.md#rt-r3) covers engine-specific parameters.

The [CLI](./specification/cli.md), [HTTP](./specification/server-api.md), [WebSocket](./specification/websocket.md), and [download policy](./specification/download-policy.md) specifications are in English.
