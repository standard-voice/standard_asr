---
title: 会话与错误处理
description: 何时停止发送音频，如何区分超时、重连与内容丢失，以及怎样使用同步会话。
lang: zh-Hans
---

# 会话与错误处理 — NORMATIVE {#streaming-sessions}

## 6. 一次会话怎样结束 {#st-6}

结束输入后继续读事件。`end_audio()` 只告诉引擎不再有音频。引擎可能还要定稿、撤回或修正几段文字。收到 `done` 才表示正常结束，收到不可恢复的 `error` 表示会话失败。先前已经定稿的内容仍可通过 `session.result()` 取得，不能把失败时的部分结果当成完整转写。

### 6.1 输入、迭代与超时 {#st-6-1}

#### 调用顺序 {#session-calls}

按[§3.3](./streaming.md#st-3-3)选择托管或手动输入。异步会话中 `feed` 直接调用，`send_audio` 和 `end_audio` 需要 `await`。

| 调用 | 规定的行为 |
| --- | --- |
| 手动结束输入后再发 `send_audio` | MUST 抛出 `StreamClosedError` |
| 会话已收到终态事件，手动继续 `send_audio` | MUST 抛出 `StreamClosedError` |
| `feed` 后手动调用 `send_audio` 或 `end_audio` | MUST 抛出 `InvalidSessionUseError` |
| 手动输入后调用 `feed` | MUST 抛出 `InvalidSessionUseError` |
| 再次调用 `feed` | MUST 抛出 `InvalidSessionUseError` |
| `feed` 收到字符串 | MUST 当场抛出 `TypeError`。文件路径应传入 `start_transcription(audio=...)` |
| 手动模式重复调用 `end_audio` | 不报错，不重复发送结束信号 |
| 托管输入已耗尽，再手动调用 `end_audio` | 仍属混用，MUST 抛出 `InvalidSessionUseError` |
| 重复或并发迭代同一个异步会话 | MUST 抛出 `InvalidSessionUseError` |

每个会话只有一个事件流和一个消费者。第二次调用 `__aiter__` 时，异步会话 MUST 立即拒绝。两个迭代器从同一缓冲区取事件，各自只能看到部分更新。需要多个订阅者时，由唯一的读取者分发事件。

#### 三个计时器 {#stream-deadlines}

默认设置 MUST NOT 中断仍在持续消费静音的直播会话。同时，处理完全停顿时，标准层 MUST 在有限时间内给出终态。三种计时器独立运行，按秒指定。超过某项时，标准层合成不可恢复的错误事件。

| 参数 | 标准默认值 | 从何时开始计算 | 错误码 |
| --- | --- | --- | --- |
| `done_timeout` | 300 秒 | 最近一次收到事件或适配器消费音频，两者中较晚的时刻 | `done_timeout` |
| `max_idle` | 禁用 | 最近一次收到 `partial`、`final` 或 `supersede` | `stream_stalled` |
| `max_session_seconds` | 禁用 | 进入会话 | `session_timeout` |

- `done_timeout` 的默认值 MUST 有限。超过该时长仍无活动时，标准层 MUST 发出 `error(code="done_timeout")`。适配器通过 `audio_chunks()` 取出静音块也会重置计时，应用只把块放进队列则不算。整段输入没有增量音频消费信号，计算时间长的适配器 SHOULD 定期发送真实的[进度事件](./streaming-events.md#st-4-4)。应用 MAY 显式传 `None` 关闭这项限制。
- `max_idle` 检测没有内容的时间。心跳、可恢复错误和音频消费都不会重置它。因为用户可以长时间沉默，这项限制 MUST NOT 默认启用。
- `max_session_seconds` 的起点 MUST 是进入 `async with` 时的 `__aenter__`，包括开始迭代前的时间。停止或恢复读取 MUST NOT 重置计时。它是唯一覆盖整个会话的绝对上限。

应用通过 `StreamDeadlines` 只覆盖显式给出的字段。例如，下面的设置限制整个会话为一小时，不因为暂停说话而停止，保留适配器对 `done_timeout` 的选择。

```python
from standard_asr import StreamDeadlines

limits = StreamDeadlines(max_idle=None, max_session_seconds=3600)
assert "done_timeout" not in limits.model_fields_set
```

把 `limits` 作为 `start_transcription(deadlines=limits, ...)` 的参数传入。超时时间应选有限正数，传 `None` 表示关闭对应限制。

#### 结束输入后的时间界限 {#deadline-scope}

结束输入并耗尽队列后，引擎应在 `done_timeout` 窗口内完成剩余处理并交付 `done`。协议同时规定任何事件都会重置不活动计时。若仍有事件到达，这两项规定无法共同给出固定的结束时间。

当前 Python 实现用活动时间判断是否超时。前两项从开始读取事件时计起，读取后继续更新。即使输入已结束，后来的 `progress` 仍会重置 `done_timeout`。需要整场时限时用 `max_session_seconds`。需要单独限制结束输入后的等待时间时，应用可单独为这段等待设置超时。

会话迭代器在取事件时检查时间。达到上限时会请求取消生产和输入任务，先交付已经缓存的事件。若其中已有终态，就不再合成第二个终态。绝对时限包括进入会话时打开资源所花的时间，但异步迭代器无法打断一个尚未返回的 `_open()`，也不能使阻塞的事件循环恢复运行。

#### 连接故障 {#transport-failure}

运行中的适配器遇到传输层或 SDK 报告的断连、握手失败、原生超时或服务端关闭码，MUST 及时转成 `error` 事件，MUST NOT 静默忽略。可以重连时标记为可恢复，无法恢复时结束会话。上游若会因没有音频而断开连接，适配器 SHOULD 按原协议维持连接，例如发送保活消息或持续转交静音帧。标准层的超时检查不能替代传输层的故障检测。

### 6.2 错误事件 {#st-6-2}

运行中的引擎通过事件流报告故障。应用要继续读取事件，不能只捕获 `send_audio` 的异常。`code` 是错误码字符串。`recoverable=true` 表示当前会话可能继续，随后可以出现 `progress` 或内容事件。`recoverable=false` 表示终态。可选的 `retriable_after` 是再次尝试前建议等待的秒数。

应用 SHOULD 识别下面九种标准错误码。引擎可以扩展错误码，MUST NOT 用标准名称表示其他含义。

| `code` | 发生了什么 | 当前会话能否继续 |
| --- | --- | --- |
| `done_timeout` | 没有事件，也没有音频消费 | 否 |
| `stream_stalled` | 超过 `max_idle` 仍无内容事件 | 否 |
| `session_timeout` | 达到 `max_session_seconds` | 否 |
| `backpressure` | 消费者来不及读取，事件缓冲区溢出 | 否 |
| `input_source_error` | `feed` 管理的音频源抛出异常 | 否 |
| `engine_error` | 引擎生产事件时有未分类的异常，或严格检查发现违规 | 否 |
| `artifact_unavailable` | 缺少必需的推理工件 | 否 |
| `artifact_acquisition_failed` | 允许的隐式工件获取失败 | 否 |
| `content_lost` | 重连后仍有一段音频无法恢复 | 是 |

Python 把托管输入源的失败标记放入音频队列。适配器从 `audio_chunks()` 读到该标记后，异常传出 `_produce` 才会变成 `input_source_error`。若引擎提前结束且不再读输入，应用可能只看到先到达的终态。

#### 工件错误发生在哪一步 {#stream-artifact-errors}

打开会话时（包括 `_open`）还没有可用的事件流。`ArtifactUnavailableError` 和 `ArtifactAcquisitionError` 按 [AR.8](./artifact-lifecycle.md#ar-8) 原样传播。参考服务器在握手阶段统一报告 `service_unavailable`。

开始生产事件后，标准层把这两个异常分别映射到表中的两个 `artifact_*` 终态码。详情使用固定的安全文字，MUST NOT 包含报告、本地路径或操作链接。获取失败时还 MAY 从异常复制 `retriable_after`。这只建议何时再开一个新会话，不会使本次错误变为可恢复。网络上的错误详情另受[§4.1](./streaming-events.md#event-extra)限制。

### 6.3 重连与音频缺口 {#st-6-3}

上游的连接可能有时长限制。支持重连的引擎应在同一会话内恢复连接。具体的断开检测、重新连接和重放由适配器完成。Python 会话提供缓冲和通知方法，不会替适配器连接上游。

`streaming.reconnect.mode` 有三种值。`unsupported` 表示不支持。`seamless` 表示无损，仅无状态引擎或由服务端保留状态的引擎可声明。`lossy` 表示可能出现缺口。依赖本地解码状态、断开后不能无损恢复的模型（例如 DSM）重连时 MUST 声明 `lossy`。

重连前后的 `segment_id`、时间戳、检测语言和说话人标签含义 MUST 连续。时间仍以本次会话的第一个音频采样为原点。跨越可能丢失音频的缺口时，MUST 发出 `progress`，带 `reconnect=true`、`gap_start` 和 `gap_end`。

#### 重放与丢失通知 {#replay-buffer}

对于能重放的来源，适配器可在重连后重放尚未处理的音频。Python 的 `feed` 将单个 `bytes` 或 `bytearray`、列表和元组视为可重放，保留完整来源。`session.replayable` 为真，`replay_buffer()` 可以返回全部块。大文件分块后装进列表仍会占用整份音频的内存。

Python 实现会立即为重放保存一份列表内容，后台却从原列表读取音频。调用 `feed` 之后不要再修改原列表。例如，追加的音频可能会送给引擎，却无法通过 `replay_buffer()` 重放。

手动输入、生成器和异步来源只保留有界的滚动历史。`replay_buffer()` 返回最近经 `audio_chunks()` 取出的块，默认最多 256 块。实时麦克风无法重新录制。仅仅有旧块离开缓冲区不代表内容丢失，引擎可能已经处理完了那些音频。

适配器判断重放是否覆盖了缺口。调用 `note_reconnect(gap_start, gap_end, content_lost=True)` 表明确有音频未能恢复。此时标准层 MUST 在重连 `progress` 后紧接着发 `error(code="content_lost", recoverable=True)`。两条事件共用缺口的时间范围。会话继续，应用应标明这次转写有缺口。能恢复全部音频时不要报告丢失。

#### 重连后的说话人 {#speaker-reset}

同一会话内，一个说话人标签只能指同一个人。上游重新聚类后，最先出现的 `speaker_0` 可能已经是另一个人。适配器 MUST NOT 在没有身份证据时沿用原标签，MUST 为重连后无法对应的新分组分配新标签，并发出 `speaker_labels_reset` 诊断。这样可能多算说话人数，但不会把两人的话归在同一人名下。如果能用已登记的声音或声纹匹配证明是同一人，适配器 MAY 复用旧标签，无须报告重置。参见 [TR.5](./transcription-result.md#speaker-scope)。

### 6.4 消费者来不及读取时 {#st-6-4}

#### 合并同一段的中间结果 {#partial-coalescing}

一个段有多个等待交付的 `partial` 时，只保留最新版本，位置不变，保留最大的 `audio_processed_until`。另一个段的 `partial` 在自己的位置合并。

1. 同一段被 `final`、`closed` 或 `supersede` 定稿或撤回时，等待交付的 `partial` MUST 失效。
2. 如果消费者已经收到声明这个段的事件，标准层 MUST 丢弃失效的 `partial`。已经交付的 `supersede.new_ids` 也能声明新段。
3. 若这个 `partial` 是消费者唯一能在正确位置首次看到该 ID 的事件，标准层 MUST 保留它，在使它失效的事件之前交付。否则消费者可能先看到别的段，或收到撤回未知 ID 的替换，读到不同的词序。

例如，队列里依次是 `partial(a)`、`final(b)` 和 `final(a)`，消费者还没看到 `a`。保留第一项，消费者才能知道 `a` 排在 `b` 前面。无论哪种情况，都不能在 `final(a)` 后再交付 `partial(a)`。

#### 合并时保留的字段 {#partial-fields}

同一段的新 `partial` 没有重述 `speaker` 或 `detected_language` 时，标准层 MUST 把等待中的旧 `partial` 上对应的非 `None` 值带到保留的事件中。新值非 `None` 时总是使用新值。

段标签已经锁定时，撤回标签的事件会在合并之前被[§4.2](./streaming-events.md#speaker-lock)抑制。尚无稳定文字时，标签仍可能改变。合并可能使一个已经过时的临时标签再次出现。应用 MUST NOT 据此采取不可逆的行动。适配器 SHOULD 在每次 `partial` 中重述说话人。若随后文字稳定，会话锁定此前最后接受的非空标签。

实现差异：当前 Python 缓冲区只沿用上述两个字段。后来的 `partial` 省略游标时，合并可能丢掉先前的游标。原位更新还可能使消费者收到倒退的值。例如，慢速消费者遇到 `a=1`、`b=2`、`a=3` 三次更新，可能依次读到 3 和 2 秒。会话的单调性检查发生在合并之前。进度显示可记录已见的最大游标，同时报告回退。这样做无法找回没有收到的值。

#### 终态上的语言 {#terminal-language}

会话保留最近的非空 `detected_language`。合并后，客户端看到的语言更新顺序可能与会话内的处理顺序不同。标准层 MUST 在终态事件没有检测语言时，补入会话已归约的语言。这包括 `done`、引擎报告的终态 `error`，以及背压或超时生成的终态。引擎已给出的终态语言不被覆盖。消费方按最后一个非空值更新，就能在终态时得到与 `session.result().detected_language` 一致的语言。

Python 归约器使用合并时保留下来的事件。例如，`a` 报 `en`，`b` 报 `fr`，随后 `a` 不再报告语言。若第一个 `a` 仍在排队，新的 `a` 会沿用 `en`，归约器也会再次收到 `en`。因此会话结果与终态语言虽然一致，仍可能不同于引擎原始事件中最后一次明确给出的语言。

#### 缓冲容量与错误 {#event-capacity}

事件缓冲区设有上限，溢出时报告 `backpressure`。`final`、`supersede`、`done`、`error` 永不丢弃，彼此的顺序不变。同步接口沿用相同的队列规则。

Python 默认的事件容量是 1024。普通 `progress` 或需要新位置的 `partial` 在容量用尽时触发溢出。被拒绝的事件不交付也不归约，之前已经接纳的事件仍会交付。不能丢弃的事件占用容量，但允许超过上限。由 `note_reconnect` 发出的通知也不会因为容量不足而丢失。

因此 `event_buffer_capacity` 不能用作内存硬上限。若持续产生新段的 `final` 或可恢复错误，队列仍可能增长。调用方应及时取出事件，避免在读取循环里执行耗时任务。输入音频另有队列，默认最多等待 256 块，满时发送方等待可用位置。

#### 诊断数量 {#session-diagnostics}

`session.diagnostics()` 先列出建立会话时的参数、语言和音频处理诊断，再列出会话检查和引擎主动报告的诊断。后面这部分 MUST 有数量上限。达到上限时 MUST NOT 继续逐条保留，标准层 MUST 在末尾用一条 `diagnostics_truncated` 按码汇总。

Python 的 `DEFAULT_MAX_GUARD_DIAGNOSTICS` 默认为 1000，包括汇总占用的一个位置。上限设为 3 时，最先两条单独保留，从第三条开始更新汇总。初始诊断不占这三个位置。`session.result().diagnostics` 另列归约结果的问题，例如段缺少完整的时间区间。

Python 按诊断码识别汇总。如果引擎自己发出的最后一条诊断也叫 `diagnostics_truncated`，首次溢出就可能覆盖它。引擎应避开这个名称，对同一类问题复用同一个码。数量上限只限制列表里的条目数。每用一个新码，汇总就要多记一项。

### 6.5 同步调用异步会话 {#st-6-5}

Python 的 `SyncSession` 在自己的后台线程运行事件循环。构造时就会启动线程，直接在 `with` 中使用。离开上下文时尝试停止线程并关闭事件循环，没有单独的公开 `close()` 方法。进入时只向异步会话取得一个迭代器。同步包装器不会拒绝第二次调用 `iter()`，两个读取者可能各自只收到部分事件。应用应只用一个读取者。

```python
from collections.abc import Callable, Iterable

from standard_asr import SyncSession, TranscriptionEvent, TranscriptionSession


def run_session(
    session: TranscriptionSession,
    chunks: Iterable[bytes],
    on_event: Callable[[TranscriptionEvent], None],
):
    with SyncSession(session) as sync:
        sync.feed(chunks)
        for event in sync:
            on_event(event)
            if event.type == "error" and not event.recoverable:
                raise RuntimeError(event.code)
            if event.type == "done":
                return sync.result(), sync.diagnostics()
    raise RuntimeError("The session ended without a terminal event.")
```

这里的 `session` 是尚未进入的增量输入会话。`chunks` 是字节块或同步可迭代对象。同步 `feed`、`send_audio` 和 `end_audio` 都无须 `await`。需要边发送边处理结果时，优先用 `feed`。

`submit_timeout` 默认是 30 秒，限制同步接口等待打开、提交输入和关闭等调用的时间。显式给 `None` 关闭这项限制。等待下一个事件用会话自己的三个计时器，同步接口还会检测后台线程是否死亡或失去响应。如果提交超时，同步接口会尝试取消任务并拆除线程，抛出 `TimeoutError`。若 `with` 内已经有异常，退出时的提交超时会写入警告，让原来的异常继续传播。阻塞的第三方代码仍可能持有资源。

适配器 MUST 遵守同步调用的线程约束。所有依赖活动事件循环的资源（例如 WebSocket）MUST 在进入异步上下文时创建，使用 `TranscriptionSession` 时放在 `_open` 中。适配器 MUST NOT 借用调用线程的环境事件循环，例如在构造时调用 `asyncio.get_event_loop()`。跨线程生产和消费应使用标准层提供的线程安全操作。

`check_sync_bridge` 从外部线程驱动全新的会话，不送音频就结束输入，检查是否按时收到终态和拆除线程。命令行用 `compliance run --include-bridge` 启用。检查可以发现超时和线程泄漏，不能仅据超时判断死锁。真实的握手或关闭需要较长时间时，可提高 `--bridge-timeout` 再检查。
