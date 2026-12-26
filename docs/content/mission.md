---
title: Mission
description: Why Standard ASR separates applications from recognizers and how we decide what belongs in the shared interface.
---

# Why Standard ASR exists {#mission--philosophy}

We want Standard ASR to become the common interface for speech recognition. People should be able to choose a recognizer that fits their language, work, and device without having to change applications.

## The problem with adding one more recognizer {#why-standard-asr}

Imagine a captioning app that supports two recognizers. A third one handles a language the app has never supported. Its users have to wait for the app's developers to learn another API, convert the microphone input, and work out when a caption can change. The author of a second app has to solve the same problems.

## A common interface for speech recognition {#mission}

An engine author can do that work once. The author packages the integration as a plugin and describes what the engine needs and what it can do. An application that uses the protocol can discover the new model, ask for the settings it needs, and use the same calls and result types it already knows.

There are limits to what the interface can promise. A recognizer that needs a complete recording cannot produce captions during a call. A cloud service may be unsuitable for a private meeting. Applications need enough information to decide whether to offer each model and to explain the choice.

### Why live captions need a common language {#streaming-semantics-are-the-core-value-proposition}

One engine may send “fifteen” and change it to “fifty” when it hears the next word. Another might wait until it has heard the whole sentence. A third can change where two sentences meet after it works out who spoke.

Consider a translator that starts work when a phrase appears. Starting too early wastes work on guesses. Waiting for the whole meeting defeats the purpose of live translation.

This is where we think a shared protocol matters most. An engine can tell the translator which words have settled, when an earlier translation needs to be withdrawn, and when the transcript is complete. The translator can make those decisions the same way across engines. [Replay a correction](./app-developers/caption-updates.md) or read the [streaming rules](./specification/streaming.md).

### Python and other languages {#two-layers-kept-in-sync}

A Python application can run a plugin in its own process. Other clients can send recordings over [HTTP](./tools/http.md) or live audio over [WebSocket](./tools/websocket.md). A client should interpret a speaker label or a caption update the same way in either case. The [wire API](./specification/server-api.md) specifies which inputs and settings can cross the network.

## Who uses the protocol {#stakeholders}

Application developers need to offer a choice of engines without maintaining a different transcription path for each one. Engine authors need a practical way to reach those applications. The people using the applications need to know whether a particular engine meets their needs, what it costs to run, and where their recordings go.

## How we make decisions {#philosophy}

### Start with the application {#application-developer-first}

We consider all three groups. When their needs conflict, we give priority to the application developer. Discovery should require no plugin-specific code. If an engine needs settings, the application should be able to ask for them before it tries to recognize speech.

The core includes common tasks such as reading simple WAV files and rendering subtitles. Heavier audio libraries and server dependencies stay optional.

### Let authors focus on recognition {#engine-author-friendly}

An engine author should be able to [wrap an existing recognizer](./engine-authors/adapt-an-asr-system.md) without changing it. Common work such as checking request options belongs in the library. The same plugin should work with the CLI, the reference server, and the compliance suite.

### Make losses and guesses visible {#explicit-over-implicit}

If the library changes the audio or drops a requested option, the application needs to know what happened. Report a loss or assumption in a diagnostic. Explain its effect and what the caller can do. If the request cannot produce a useful result, return an error. Never conceal a failure, a data transfer, or a change to the transcript that could mislead the reader.

### Make the contract precise {#standard-library-rigor}

Use the care you would expect from the standard library. A developer should be able to use a Python method from its name, type annotations, and documentation alone. Describe the inputs, the result, and the ways the operation can fail. The [specifications](./specification/protocol.md) define what independent implementations owe one another. Keep each rule in one place and test the examples that rely on it.

### Plan for years of use {#long-term-optimum}

Choose the design that serves all three groups over the next ten years, even if it takes more work today. Before the first stable release we can break compatibility to correct a poor design. We still have to maintain every bit of complexity we add. Start with the problem, justify the extra complexity, and make changes small enough to review.

### Know whom to trust {#trust-model}

An installed plugin runs with the application's permissions. We trust the application, the operator, and the plugins. The library can help them avoid mistakes. It cannot contain a malicious plugin.

Treat audio, URLs, and other data from users as untrusted. The same goes for every request to the reference server. Operators are responsible for [authentication and rate limits](./specification/server-safety.md#access). Safety settings such as `allow_private_urls` must be explicit. An environment variable cannot turn off that protection.

The [project goals](./goals.md) show where these principles lead and what remains to be done.
