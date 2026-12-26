---
title: 流式接口与能力
description: 如何开启会话、选择音频格式、收发数据，以及检查流式引擎的声明。
lang: zh-Hans
---

# 流式接口与能力 — NORMATIVE {#streaming}

## 1. 先选输入方式 {#st-1}

麦克风一边录音一边送出音频，要求 `streaming_input`。文件已经录好，想在整份转写完成前陆续看到结果，要求 `streaming_output`。两种情况都用 `start_transcription` 开启会话。要在录音时实时显示字幕，就需要同时考虑两项能力。

本页说明如何调用接口、阅读[示例](#st-7)和检查[流式能力](#st-9)。同一协议另有三节。

- [§4 事件与稳定文本](./streaming-events.md)说明每次更新会带来什么信息。
- [§5 分段与替换](./streaming-segments.md)说明如何按阅读顺序更新字幕和撤回旧段。
- [§6 会话与错误处理](./streaming-sessions.md)说明何时停止发送、如何处理超时和重连，以及怎样从同步代码调用。

## 2. 会话、段和事件 {#st-2}

一次流式转写对应一个 `TranscriptionSession`。引擎把转写分成段，每段用稳定的字符串 `segment_id` 标识。先后到达的事件可能更新同一段，也可能替换几段。

`partial` 给出该段目前的完整文本，覆盖上一个版本。`final` 表示引擎不会再因为新的音频改变这一段的文字。`supersede` 明确撤回旧段，把新段放在原来的位置。每个合规应用都 MUST 处理 `supersede`，即使开发时用的引擎从不发送它。

`stable_text` 是当前文本中已稳定的前缀，尚未稳定时为 `""`。同一段的后续 `partial` 和普通 `final` 保留此前稳定的文字，稳定范围只能增长。`supersede` 撤回整个段，也撤回这项承诺。带 `finality="closed"` 的 `final` 事件 MAY 在段关闭时做一次呈现形式的修订，例如补标点、改大小写或把“twenty twenty”写成“2020”。关闭后该段不可再改。

`audio_processed_until` 表示引擎已经处理到哪一时刻，单位是秒，原点为会话的第一个音频采样。它不表示这些音频的文字已经定稿。

## 3. 接口与能力 {#st-3}

### 3.1 开启会话 {#st-3-1}

批量入口 `transcribe(audio, params)` 返回 `TranscriptionResult`，其异步形式 `transcribe_async` 得到同一类型的结果。流式入口同步返回会话。可移植调用 MUST 按关键字传入参数。

```python
def start_transcription(
    self,
    *,
    audio_format: AudioFormat | None = None,
    params: RuntimeParams | None = None,
    audio: AudioInputLike | None = None,
    deadlines: StreamDeadlines | None = None,
) -> TranscriptionSession: ...
```

| 传入的音频参数 | 需要的能力 | 调用方接下来做什么 |
| --- | --- | --- |
| `audio_format` | `streaming_input` | 按声明的格式发送裸音频帧，同时读取事件 |
| `audio` | `streaming_output` | 读取事件，无须再发送音频或结束输入 |
| 两者都省略 | `streaming_input` | 按适配器自己管理的格式发送音频，同时读取事件 |

同时给出 `audio_format` 和 `audio` 时 MUST 报错，Python 抛出 `ValueError`。两者都省略是合法的增量输入请求。标准层 MUST 做与显式指定 `audio_format` 相同的输入能力检查。只支持 `streaming_output` 的引擎即使实现了流式钩子，无参调用也 MUST 抛出 `UnsupportedFeatureError`。

`audio` 遵守[批量音频的转换规则](./audio-input.md)。`coerce_audio_input` 把裸字符串解释为本地路径，`bytes` 解释为编码后的音频，`ndarray` 或 `(ndarray, sample_rate)` 解释为波形。整段 MP3 或 WAV 通过这个参数传入。不要把文件头和压缩数据当成 PCM 帧发送。

`params` 按[流式模式检查并锁定](./runtime-parameters.md#rt-r5)。`deadlines` 可逐项覆盖 `done_timeout`、`max_idle` 和 `max_session_seconds`。优先级 MUST 是应用显式给出的值、适配器构造会话时选的值、标准默认值。标准层在适配器构造会话之后应用覆盖值，未指定的字段保持原设置。具体计时方式见 [§6.1](./streaming-sessions.md#st-6-1)。

#### 增量输入的格式 {#recommended-format}

每个合规引擎 MUST 提供 `recommended_wire_format() -> AudioFormat | None`。先用 `engine.supports("streaming_input")` 确认能开启增量会话。即使引擎只支持批量转写，这个方法也可能返回一个格式。它只回答哪种格式符合引擎的输入声明。

返回值 MUST 只从 `properties` 推导，并能通过会话建立时的格式检查。

- `sample_rate` 优先用 `required_input_sample_rate`。未设置或为 0 时用 `native_sample_rate`。如果无法取得正采样率，返回 `None`。正常构造的 Python `BaseProperties` 已要求采样率为正，不接受 0。
- `encoding` 用 `wire_encodings` 的第一项。没有声明编码限制时用 `pcm_s16le`。声明了编码列表时，应用指定的编码应在列表中。
- `channels` MUST 为 1。声明其他声道数时，会话 MUST 在建立时拒绝。输入有多个声道时，调用方 MUST 先混成单声道。

标准层直接转交增量帧，不解码、混音或重采样。实际采样率要满足 `accepted_sample_rates`，还要符合引擎的硬性采样率要求。选择推荐格式不会转换麦克风的输出，也不会验证每一块字节的实际编码。

`EngineBase` 提供上述推导，直接实现 `StandardASR` 的引擎自行实现。CLI 的同步会话检查和合规探测用这个方法选择格式。合规套件检查方法是否存在，并用 `ensure_wire_format_supported(properties, audio_format)` 检查非空返回值。`EngineBase.ensure_stream_format_supported` 也调用这个函数。检查能发现引擎拒绝自己推荐的格式，不能证明它严格遵循了推导顺序。

### 3.2 输入、输出与中间结果 {#st-3-2}

`streaming_input` 和 `streaming_output` 是两个独立的根节点。前者表示引擎能逐块接收音频并用于识别，后者表示引擎能在整次转写完成之前陆续返回结果。

例如，服务可以先接收整个文件，再通过服务器发送事件（Server-Sent Events，SSE）逐步返回文字。这种接口只需要流式输出。实时语音接口则可以同时支持两者。即使有流式输出，也要另查 `streaming.emits_partials`。按静音切段、每次识别一整段的引擎可以只发 `final`，不发 `partial`。

Python 的 `EngineBase` 还用 `streaming_output` 判断是否允许传入整段 `audio`。它没有另一项能力专门表示能否用整段音频开启会话。接入只收增量音频却能实时返回结果的服务时，适配器作者要特别检查整段输入路径，例如在适配器内把准备好的音频分块送给上游。

### 3.3 同时发送音频和接收事件 {#st-3-3}

会话支持全双工。发送方可以在接收方等待事件时继续送入音频。队列有上限，可能发生[背压](./streaming-sessions.md#st-6-4)。进入 `async with` 后，用一个 `async for` 消费事件，增量音频选择下列一种发送方式。

- 托管输入。调用 `session.feed(source)`，不加 `await`。会话在后台读取音频源并在耗尽时结束输入。
- 手动输入。在独立的异步任务里逐块 `await session.send_audio(chunk)`，发送完毕后 `await session.end_audio()`。同时消费事件，避免双方都在等待空闲缓冲空间。

在 `feed` 之后手动调用 `send_audio` 或 `end_audio`，MUST 抛出 `InvalidSessionUseError`。手动输入之后调用 `feed` 也 MUST 抛出同一错误。第二次调用 `feed` 时 MUST 抛出该错误。它同时属于 `StandardASRError` 和 `ValueError`。手动输入已结束或会话已终止之后继续发送，则属于 `StreamClosedError`，见 [§6.1](./streaming-sessions.md#st-6-1)。

`feed` 接受 `Iterable[bytes]`、`AsyncIterable[bytes]` 或单个 `bytes`、`bytearray` 块。传入 `str` 时 MUST 在调用处抛出 `TypeError`，提示整段文件应使用 `start_transcription(audio=...)`，增量输入需要裸音频字节。只实现 `__aiter__` 的异步可迭代对象也 MUST 通过 `aiter()` 转为异步迭代器后消费。同步迭代器不要长时间阻塞事件循环。

引擎作者实现异步会话，标准层提供[同步接口](./streaming-sessions.md#st-6-5)。

### 3.4 如何生成 `segment_id` {#st-3-4}

原协议提供段 ID 时，适配器 MUST 使用它。没有原生 ID 时，MUST 按确定性规则生成，例如 `seg-0`、`seg-1`。同一引擎多次处理相同音频，应产生相同的 ID 序列。

旧段被替换时，新段 MUST 使用从未出现过的 ID。如果上游仍然使用旧 ID，适配器可以从它派生确定的新 ID，例如 `seg-3#1`。不同段互相独立，前一段发出 `final` 或 `closed` 后，新段仍可从 `partial` 开始。

## 7. 示例 {#st-7}

### 7.1 显示实时字幕 {#st-7-1}

下面的 `chunks` 已经按推荐格式编码。`display` 每次替换整个显示区的文字。`notify` 接收需要处理的错误事件，包含可恢复的 `content_lost`。最后一次显示以实际定稿的段为准。

```python
from collections.abc import AsyncIterable, Callable, Iterable

from standard_asr import StandardASR, TranscriptionEvent, bind_session_capabilities
from standard_asr.runtime.streaming import reduce_event


async def captions(
    engine: StandardASR,
    chunks: Iterable[bytes] | AsyncIterable[bytes],
    display: Callable[[str], None],
    notify: Callable[[TranscriptionEvent], None],
):
    if not engine.supports("streaming_input"):
        raise ValueError("Choose an engine that accepts live audio.")
    fmt = engine.recommended_wire_format()
    if fmt is None:
        raise ValueError("Check the plugin's audio format requirements.")

    order: list[str] = []
    texts: dict[str, str] = {}
    session = engine.start_transcription(audio_format=fmt)
    bind_session_capabilities(session, engine)
    async with session:
        session.feed(chunks)
        async for event in session:
            if event.is_content:
                reduce_event(order, texts, event)
                display("".join(texts.get(key, "") for key in order))
            elif event.type == "error":
                notify(event)
                if not event.recoverable:
                    raise RuntimeError(event.code)
            elif event.type == "done":
                result = session.result()
                display(result.text)
                return result, session.diagnostics()
    raise RuntimeError("The session ended without a terminal event.")
```

`reduce_event` 在原位置处理替换，见 [§5.2](./streaming-segments.md#st-5-2)。`result.diagnostics` 和 `session.diagnostics()` 各有用途。前者可能说明哪些定稿段没有完整时间，后者报告请求参数和事件处理中的问题。错误事件也要单独处理，尤其是提示音频丢失的可恢复错误。

### 7.2 用稳定文本提前工作 {#st-7-2}

语音助手可以在句子尚未结束时准备候选答案。为每个会话准备一个空字典 `acted`，按段记录已经处理的前缀。每次调用 `update_work` 时传入事件和两个回调。`start` 接收段 ID 和新增的稳定文字，`cancel` 撤销对该段所做的工作。

```python
from collections.abc import Callable

from standard_asr import TranscriptionEvent


def update_work(
    acted: dict[str, str],
    event: TranscriptionEvent,
    start: Callable[[str, str], None],
    cancel: Callable[[str], None],
) -> None:
    if event.type == "supersede":
        for key in event.old_ids:
            if key in acted:
                cancel(key)
                del acted[key]
        return
    if event.type not in ("partial", "final"):
        return

    key = event.segment_id
    stable = event.stable_text
    assert key is not None and stable is not None
    previous = acted.get(key, "")
    if not stable.startswith(previous):
        cancel(key)
        previous = ""
        acted.pop(key, None)
    if stable != previous:
        start(key, stable[len(previous) :])
        acted[key] = stable
```

`closed` 只重复相同文字时不用重做。改写了已处理的前缀时，先撤销旧工作，即使新文字为空也要清除记录。`supersede` 把旧段全部撤回，不能把已处理的前缀长度沿用到新段。工作依赖说话人时，还要单独处理标签修正。

没有稳定文本时，`partial` 上的说话人标签是临时的。应用 MUST NOT 依据这种标签执行不可逆的路由或鉴权操作。有稳定文本且已接受非空段标签后，该标签受到[§4.2](./streaming-events.md#st-4-2)的保护。它和 `final`、`closed` 的标签可以用来分派工作，但普通 `final` 仍可能被撤回，`closed` 仍可做最后一次修正。说话人标签本身也不能证明身份。

需要完整字符的应用还要考虑[字素簇边界](./streaming-events.md#st-4-2)。标准层查不出所有切在字符中间的情况。直接把新增的字符串交给翻译器或语音合成器，可能只送出了半个字符。

### 7.3 对完整文件逐步返回结果 {#st-7-3}

选择能接收[完整文件](#st-3-2)的引擎。传入本地路径，不另调用 `feed`。下面的函数把每个事件交给 `on_event`，正常结束时返回结果与会话诊断。只保存最终结果，就不会把已经撤回的 `final` 写入逐字稿。

```python
from collections.abc import Callable

from standard_asr import StandardASR, TranscriptionEvent, bind_session_capabilities


async def transcribe_file(
    engine: StandardASR, path: str, on_event: Callable[[TranscriptionEvent], None]
):
    if not engine.supports("streaming_output"):
        raise ValueError("Choose an engine that streams results for a file.")
    session = engine.start_transcription(audio=path)
    bind_session_capabilities(session, engine)
    async with session:
        async for event in session:
            on_event(event)
            if event.type == "error" and not event.recoverable:
                raise RuntimeError(event.code)
            if event.type == "done":
                return session.result(), session.diagnostics()
    raise RuntimeError("The session ended without a terminal event.")
```

## 8. 为什么事件带完整文本 {#st-8}

只发新增的字能节省带宽，但许多引擎会改写刚送出的词。每次发送该段的完整版本，应用总能替换旧文字。需要增量的应用可以比较前后两个版本。只用字典记最新文字仍然不够。旧段被替换时，字典的插入顺序会把新段移到末尾，所以还要维护阅读顺序。

稳定部分也用字符串表示。以 `𠮷` 为例，它在 Python 里占一个码位，在 JavaScript、Java 和 C# 中占两个 UTF-16 码元，在 UTF-8 中占四个字节。Swift 的字符计数还会把某些多码位序列算作一个字。直接传稳定前缀，各语言的客户端都能与原文比较，不必交换有歧义的偏移量。

适配器负责完整的字素簇边界。完整实现 [Unicode UAX #29](https://www.unicode.org/reports/tr29/) 需要随版本更新的数据，Python 标准库只提供其中一部分。标准层检查组合字符和连接符等可判定的情况。以后加强检查不会改变已有义务。撤回旧段时，协议没有逐字对应关系，比较新旧字符串也无法证明哪些字来自哪一段。因此稳定性只在同一段内保证。

## 9. 流式能力与事件检查 {#st-9}

### 声明位置 {#streaming-paths}

[§3.2](#st-3-2) 的 `streaming_input` 和 `streaming_output` 在能力树根部。下列路径都位于 `streaming` 下，查询时要加上这个前缀，例如 `engine.supports("streaming.re_segments")`。

| 相对路径 | 声明的含义 |
| --- | --- |
| `emits_partials` | 可能发出 `partial` |
| `re_segments` | 可能发出 `supersede` |
| `partial_stability` | `partial` 可以带非空 `stable_text`。`final` 总是整段稳定 |
| `diarization` | 支持说话人分离。还有 `always_on.supported` 和 `constraints.max_speakers`，见 [TR.5](./transcription-result.md#tr-5) |
| `word_timestamps` | 支持哪些时间戳粒度，见 [TR.3](./transcription-result.md#tr-3) |
| `reconnect` | `mode` 为 `seamless`、`lossy` 或 `unsupported`，见 [§6.3](./streaming-sessions.md#st-6-3) |
| `finality_level` | `mode="final"` 不保证也不禁止关闭段。`closed` 保证正常结束前关闭所有未撤回的定稿段 |
| `timestamps` | `mode` 标明时间戳来源，取值为 `native_frame_aligned`、`post_align` 或 `none` |
| `guidance` | 提示能力和限制，见 [RT §3.3](./runtime-parameters.md#rt-3-3) |
| `language` | 语言覆盖和候选语言，见 [LANG §3](./language-selection.md#lang-3) |

引导、语言、说话人和时间戳可以与批量声明不同。前三个标志查 `supported`。枚举的具体值读节点的 `mode` 字段，例如 `caps.node_at("streaming.reconnect").mode`，前提是该节点存在。完整节点类型见[能力树](./capabilities.md#c-3-2)。

### 哪些事件违反声明 {#streaming-violations}

| 收到的事件或结束状态 | 与声明的冲突 | 诊断码 |
| --- | --- | --- |
| `partial` | 不支持 `emits_partials` | `stream_exceeds_emits_partials` |
| `partial` 带非空 `stable_text` | 不支持 `partial_stability` | `stream_exceeds_partial_stability` |
| `supersede` | 不支持 `re_segments` | `stream_exceeds_re_segments` |
| 事件带 `audio_processed_until` | `timestamps.mode` 为 `none` | `stream_exceeds_timestamps` |
| 事件带非空 `words` | 不支持 `word_timestamps` | `stream_exceeds_word_timestamps` |
| 事件或其中的词带说话人标签 | 不支持 `diarization` | `stream_exceeds_diarization` |
| `done` 时还有未关闭且未撤回的普通 `final` 段 | `finality_level.mode` 为 `closed` | `finality_level_not_reached` |

只检查通过段生命周期检查的事件。检查依据是原事件。例如，标准层把 `partial` 上切在字符中间的稳定前缀缩短为空，原事件仍算带有稳定文本。

默认情况下，标准层 MUST 继续投递事件并记录 `warning`，同一会话内每种诊断码只报告一次。最后一项仍投递 `done`。标准层 MUST NOT 因为能力违规删去字段，也 MUST NOT 因此丢掉事件。丢弃 `supersede` 会让新旧段同时留在画面上。若会话启用 `strict_lifecycle=True`，第一次违规就停止投递该事件，改以 `code="engine_error"` 的终态 `error` 结束。这个选项与控制请求参数的 `BaseConfig.strict` 分开。

### 会话从哪里取得声明 {#streaming-binding}

`EngineBase.start_transcription` 把实例生效的流式能力交给会话。其他实现可使用 `bind_session_capabilities(session, engine)`。它优先读取 `effective_capabilities`，没有可用的能力树时用 `declared_capabilities`。对 `EngineBase` 调用该函数不重复绑定。参考服务器对每个新会话调用它。未绑定的会话不检查能力，例如直接构造而没有提供能力的测试会话。

`check_event_sequence` 收到能力树时用同一套检查，每种情况只报告一个同码错误。树中没有 `streaming` 域时使用默认域。默认不支持表中前六项，`finality_level.mode` 为 `final`。

## 10. 当前范围与后续设计 {#st-10}

当前协议有六种事件、稳定的段 ID、两级定稿、音频时间游标、结束输入、重连时的缺口通知、会话托管输入和同步接口。`stable_text` MUST 结束在字素簇边界，即使标准层暂时只能检查其中一部分。

协议暂不提供运行时调整 `target_latency`、会话中调用 `update_guidance()`、逐项编辑差异、有状态本地模型的无缝重连、多声道增量输入或完整的 UAX #29 检查。流式节奏的设计选择记录在仓库的 `docs/internal/feat_plan/streaming-cadence-and-tuning.md`（D1–D7）。现有的 `mutable_mid_stream` 标志不保证存在更新方法。
