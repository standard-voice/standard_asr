# Superseded (era-0) specifications

The project archived these eight drafts on June 10, 2026 (`2b4ed1c`). They preserve the interfaces considered for the prototype. Some names survived, including the `/v1` prefix and a `0.2.0` string in a sample declaration. Neither establishes compatibility with a deployed server or plugin.

For implementation work, start with the [current specification](../../content/specification/protocol.md). If you are tracing an older design, follow the subject below.

| Archived draft | Where the decision lives now |
| --- | --- |
| [Core interface](./protocol.md) | [Engine interface](../../content/reference/interface.md) and [audio negotiation](../../content/specification/audio-input.md). The input a model accepts depends on its declaration. |
| [Properties](./properties.md) | [Preset properties](../../content/reference/properties.md) and [language selection](../../content/specification/language-selection.md). Engines distinguish selectable and detectable languages. |
| [Declaring properties in a plugin](./for_asr_dev-properties.md) | [Build a plugin](../../content/engine-authors/adapt-an-asr-system.md) and [register its keys](../../content/engine-authors/plugin-entry-points.md). |
| [Feature flags](./features.md) | [The capability tree](../../content/specification/capabilities.md) distinguishes request options from traits. |
| [Options](./options.md) | [Request parameters](../../content/specification/runtime-parameters.md) include `provider_params` for engine-specific options. |
| [Results](./results.md) | [Result fields](../../content/specification/transcription-result.md) include nullable segment times. Use `extra` for engine-specific data. |
| [Streaming](./streaming.md) | [Session and event rules](../../content/specification/streaming.md) explain what can change after a final and how replacements work. |
| [Server](./api.md) | [HTTP](../../content/specification/server-api.md), [WebSocket](../../content/specification/websocket.md), and [deployment limits](../../content/specification/server-safety.md) define requests, responses, and failures. |

[Other internal records](../README.md) include the research and design discussions that led to these changes.
