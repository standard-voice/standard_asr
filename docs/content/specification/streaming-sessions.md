---
title: 会话与错误处理
description: 发送与结束、超时、错误、重连、背压和同步接口。
lang: zh-Hans
---

# 会话与错误处理 — NORMATIVE {#streaming-sessions}

## 6. 生命周期与健壮性 {#st-6}

### 6.1 方法调用规则 {#st-6-1}

| 调用 | 条件 | 行为 |
|---|---|---|
| `send_audio(chunk)` 在 `end_audio()` 之后 | — | MUST raise `StreamClosedError`（生命周期关闭） |
| `send_audio(chunk)` 在终态事件之后 | — | MUST raise `StreamClosedError`（生命周期关闭） |
| `send_audio` / `end_audio` 在 `feed()` 之后 | feed 模式已声明 | MUST raise `InvalidSessionUseError`（混用） |
| `feed()` 在手动输入之后 | 手动模式已声明 | MUST raise `InvalidSessionUseError`（混用） |
| `feed()` 重复调用 | — | MUST raise `InvalidSessionUseError`（至多一个托管源） |
| `feed(str)` | — | MUST raise `TypeError`（见 §3.3：文件路径请用 `start_transcription(audio=...)`） |
| `end_audio()` 重复调用 | 手动模式 | 幂等（不报错，不重发） |
| `end_audio()` 重复调用 | `feed()` 模式 | MUST raise `InvalidSessionUseError`（`feed` 自己管 `end_audio`，手动调是混用） |
| 第二次迭代会话（再次 `__aiter__` / 并发 `async for`） | — | MUST raise `InvalidSessionUseError`（单消费者契约，见下） |
| `done` 不到达 | 管线不活动超过 `done_timeout` | MUST 发 `error(code="done_timeout")`（活性兜底，定义见下） |

**单消费者契约（single-consumer）**。一个会话有**唯一的事件流、唯一的消费者**：事件存活于一个共享的有界缓冲区，第二个并发迭代器会与第一个**竞争**取事件，把事件流静默地拆分到两者之间（各自只见到任意子集，谁的 `result` 都不再等于完整事件流，破坏 stream == result 不变量），并重置按迭代计时的 deadline 锚点。这两者都是对仍然存活会话的用法错误，故第二次 `__aiter__` MUST **大声报错**（`InvalidSessionUseError`，与混用 / 重复 feed 同类，而非 `StreamClosedError`）而非交回一个竞争迭代器。sync 桥（`SyncSession`）内部只取一次迭代器，天然单消费者，不受影响。

**活性与终止保证（liveness）**。会话有三道相互独立、各管一事的 deadline。设计原则：**默认配置 MUST NOT 误杀合法的静音直播会话**（用户停顿 30 秒、会议冷场几分钟期间，VAD 型引擎在接收侧通常什么都不发——这是合法行为，不是故障），同时**挂死的管线 MUST 在有限时间内合成终态**（迭代器不会在应用无能为力的情况下永挂）。

- **`done_timeout`（默认 300s）——管线不活动兜底。** 计时锚点是**最近一次管线活动** = max(最近收到的任意事件, 适配器最近一次经 `audio_chunks` 消费喂入的音频块)。超过 `done_timeout` 无任何活动 → 标准层合成 `error(code="done_timeout")` 终态。三个推论：
  - **静音存活**：直播会话中应用持续喂入（静音也是音频；业界引擎本就要求持续送音频否则服务端先断——Deepgram 10s / AWS 15s，docs/internal/research/5），适配器持续消费即持续重置锚点——引擎接收侧静默任意久都不会被误杀，且无需适配器做任何事。
  - **`done` 必达**：`end_audio()` 之后无音频可消费，锚点冻结，本 deadline 退化为对引擎「冲刷并送达 `done`」窗口的硬界限——这是该 deadline 名字的由来。
  - **整段输入会话**（`audio=...`）没有增量消费信号，锚点只有事件；长静默计算的适配器因此 SHOULD 周期性发 `progress`（§4.4）。
  - 应用 MAY 经 `deadlines` 显式设为 `None` 关闭（显式 opt-out）；默认 MUST 为有限值。本 deadline 是**防挂死兜底，不是引擎活性检测**——传输层失败的及时上报是适配器义务（见下），不靠这里。
- **`max_idle`（默认禁用）——内容停滞检测，opt-in。** 超过该时长没有**内容事件**（`partial` / `final` / `supersede`；心跳与音频消费**不**重置）→ 合成 `error(code="stream_stalled")`。静音是直播会话的正常状态，故 MUST NOT 默认启用；适用于「持续有语音」可被预期的场景，或检测「持续消费音频却永不产出内容」的病态引擎。
- **`max_session_seconds`（默认禁用）——绝对墙钟上限，opt-in。** 到达即合成 `error(code="session_timeout")`。计时原点 MUST 是**会话建立时刻**（`async with` 进入 / `__aenter__`），而非首次迭代（首个 `__anext__`）——会话建立到开始迭代之间的时间**计入**上限；中断迭代后重新迭代 MUST NOT 重置该原点（否则上限可被无意地无限续期，成本/资源控制承诺落空）。**这是三道 deadline 中唯一的会话级（绝对）上限**：`done_timeout` / `max_idle` 是活动相对的，按迭代重新计时是正确语义；`max_session_seconds` 则锚定会话本身（实现：`TranscriptionSession.__aenter__` 记录原点，`_iterate` 共享）。

**适配器活性义务**：传输层 / 引擎 SDK 报告的连接失败（断连、握手失败、原生超时、服务端关闭码）MUST 及时翻译为 `error` 事件投递进会话——可恢复的标 `recoverable=true`（配合 §6.3 重连），不可恢复的即终态；MUST NOT 静默吞掉。引擎活性检测的正确位置是传输层（WS ping/pong 等）+ 适配器的诚实上报，业界全部官方 SDK 均如此分层，无一在接收侧跑「无结果即判死」的定时器（docs/internal/research/5）。原生协议有「无音频即断连」策略的引擎（Deepgram 10s、AWS 15s、ElevenLabs 等），适配器 SHOULD 负责原生 keepalive（或按该引擎惯例持续转发静音帧），使应用合法的喂入节奏不被引擎侧闲置策略误杀。

### 6.2 错误事件 {#st-6-2}

`error` 事件通过事件流投递（不是从 `send_audio` 抛出的异常）：

| 字段 | 类型 | 说明 |
|---|---|---|
| `code` | `str` | 错误码（标准码集 + 引擎可扩展） |
| `recoverable` | `bool` | `true` = 引擎可能恢复、会话可继续；`false` = 终态 |
| `retriable_after` | `float \| None` | 若可重试，建议等待多少秒 |

`progress` 事件在任何非终态下合法——包括 `recoverable=true` 的错误之后（用于通知恢复进度）。

**标准错误码集（标准层自身会合成的码，应用 SHOULD 识别）**：

| code | 含义 | recoverable |
|---|---|---|
| `done_timeout` | 管线不活动（无事件且无音频消费）超过 `done_timeout`（默认 300s），标准层合成终态（§6.1 活性兜底） | `false` |
| `stream_stalled` | 超过 `max_idle` 未收到内容事件（心跳与音频消费不算；默认禁用，opt-in），标准层合成终态 | `false` |
| `session_timeout` | 超过 `max_session_seconds` 绝对墙钟上限（默认禁用，opt-in），标准层合成终态 | `false` |
| `backpressure` | 发送侧有界缓冲区溢出（消费太慢），标准层合成终态（§6.4） | `false` |
| `input_source_error` | `feed()` 的音频源自身抛错 | `false` |
| `engine_error` | 适配器 `_produce` 逃逸的未分类异常 | `false` |
| `artifact_unavailable` | producer 运行期间发现必需推理工件不可用（[§推理工件生命周期](./artifact-lifecycle.md)）；事件仅携带固定安全 detail，MUST NOT 携带 report、本地路径或 action URL。会话建立期（`_open`）的同类错误没有事件通道，按 AR.8 原样传播 | `false` |
| `artifact_acquisition_failed` | producer 运行期间允许的隐式工件获取失败；MAY 从源异常投影 `retriable_after`（对**新**会话的建议延迟——当前会话不可恢复），除此之外同样只携带固定安全 detail；`_open` 的同类错误同上 | `false` |
| `content_lost` | 重连缝隙真实丢失音频的保真度警告（§6.3）；**非终态** | `true` |

引擎可扩展自有错误码；与标准码冲突的语义 MUST NOT 复用上表名字。

两个 `artifact_*` 码由标准层在 producer 边界从 `ArtifactUnavailableError` / `ArtifactAcquisitionError` 合成（**不是** `engine_error` catch-all；[§Runtime 参数 R7 工件错误豁免](./runtime-parameters.md)）。**会话建立期**的工件失败不用这两个码：它走既有的 `service_unavailable` 握手错误（server-api.md §4.2 的粗粒度映射——区分码只存在于已建立会话的终态）。

### 6.3 重连（透明、但诚实） {#st-6-3}

许多引擎有会话时间上限（Google STT ≈ 5 分钟、ElevenLabs 有 `session_time_limit_exceeded`）。标准层应**在底层自动重连**，让应用无需关心这些限制。但重连**不保证无损**——标准的承诺是**「会话存活」而非「应用完全感知不到」**。

具体规则：

- **`segment_id`、时间戳、检测到的语言、speaker 标签语义** 在重连前后 MUST 保持连续（speaker 的「连续」含义见下方专条——它是映射连续性，不是标签集不变）。
- 跨 lossy 缝隙 MUST 发一条 `progress` 事件，携带 `reconnect=true`、`gap_start`、`gap_end`。
- session 拥有一个**有界的滚动音频缓冲区**（用于重连后向引擎重喂最近音频）。

**speaker 标签连续性（normative，安全预设 = 铸新标签）**：对 speaker，「连续」意味着**标签→人的映射不被静默打破**（result 内一致性，TR.5），而非重连后标签集不变。盲聚类引擎重连后从零聚类，新旧 cluster 无法对应是**常态而非例外**（两边都没有身份信息）。故安全预设：重连后适配器 MUST NOT 在没有身份证据（如 enrolled voices / 说话人嵌入匹配）的情况下把重连前的标签复用给新 cluster；MUST 为重连后的 cluster **铸造新标签**（`speaker_2`、`speaker_3`…）并发一条 diagnostic（`code="speaker_labels_reset"`，与 `content_lost` 同类的保真度警告——诚实报告保真度损失，会话继续）。**过数说话人是安全方向；把不同的人静默合并到同一标签不是。** 有身份证据能证明同一人时，适配器 MAY 复用旧标签（此时无需该 diagnostic）。

**按音频源分类**（live mic 不可回放）：

| 音频源类型 | 行为 |
|---|---|
| **可回放**（文件/数组/服务端有缓冲的引擎） | 重连后从缓冲区重喂，缝隙在内部弥合；对应用几乎透明。 |
| **不可回放**（live mic 等实时源） | 重连期间到达的音频如果超出了缓冲区容量，**会真丢**。**丢失由适配器判定**——与 `segment_id`/时间戳/语言连续性同理（见上，皆为适配器责任），由适配器据其 gap 窗口与 replay 覆盖情况决定本次重连是否真丢（实现：`note_reconnect(..., content_lost=True)`）。**结构化事件由标准发出**：当适配器判定真丢时，标准 MUST 在 `progress` 事件后**紧跟一条** `error(code="content_lost", recoverable=true)` 事件；这是非终态 fidelity warning：会话继续存活，gap 被诚实报告，后续事件继续流动直到正常 `done` 或真正的终态 `error`。不可回放源的缓冲区只覆盖"已捕获但尚未确认处理"的窗口。 |

`reconnect` capability：引擎声明 `seamless`（无损，仅 stateless / 服务端有状态引擎可声明）或 `lossy`（可能有缝隙，DSM 等有状态本地模型 MUST 声明 `lossy`）或 `unsupported`。

### 6.4 背压 {#st-6-4}

当事件消费方处理速度慢于产生速度时：

- **`partial` 事件**：按 `segment_id` 合并——只保留该段最新的 partial（保留最大 `audio_processed_until`）。**合并 MUST 被同 segment 的 `final`/`closed`/`supersede` 作废**——若该段已有任一内容事件投递给消费方（该段的阅读顺序宣告已抵达），被作废的 pending partial MUST 丢弃（投递在段终态事件之后会复活已替换的段）。**唯一提及例外（normative）**：若该 pending partial 是消费方对该段的**唯一**提及——该段从未有任何内容事件投递——它就是该段在 delivered 流中的**阅读顺序宣告**，标准层 MUST 保留它并在作废事件**之前**投递（它在队列中本就先于作废事件，不构成复活——no-revival 约束的是顺序，不是存在）。丢弃宣告曾产生两种静默漂移：无时间戳流（§5：列表顺序即阅读顺序）中该段的首次提及被移到作废事件的队尾位置，delivered 流的归约与 `session.result()` **词序不同**（cardinal sin）；以及退休从未投递段的 `supersede` 以 never-declared `old_ids` 抵达消费方归约——那里被抑制、会话内却已 splice，两侧文本直接分叉。保留的 stale partial 只占用它已占用的缓冲槽位，不引入新的增长向量。**语义字段 carry-forward（normative）**：合并替换时，若存活的较新 partial 的 `speaker` 或 `detected_language` 为 `None` 而被替换的 pending partial 携带非 `None` 值，标准层 MUST 把该值 carry-forward 进存活事件——盲整体替换会静默丢弃已交付的语义（引擎未在每个 partial 重申 speaker/语言时，被合并掉的那次赋值就消失了）。较新的**非 `None`** 值总是胜出（不复活旧值）；carry-forward 天然限于同一 `segment_id`（合并本就按段）。其安全性分两种情况诚实论证：**已有稳定文本的段**——§4.2 禁止 X→None 撤回，且标准层 `_LifecycleGuard` 会在该转移到达合并缓冲之前就**抑制**它（发 `locked_speaker_rewritten` diagnostic），故此处存活方的 `None` 只可能是「未重申」，不可能是「刻意撤回」；**没有稳定文本的段**——§4.2 明确**允许** X→None（刻意撤回），故 carry-forward **可能**把一个已过时的临时 speaker 重新呈现出来。这仍然安全，不是因为撤回不可能，而是因为没有稳定文本的段上 partial 的 speaker 本就**不可据以行动**（§7.2：应用 MUST NOT 对这样的 partial speaker 采取不可逆行动）；且它自洽——若该段随后有了稳定文本，守卫会锁定其**最后被接受的**非 `None` speaker（§4.2），恰是被 carry-forward 的那个值。适配器最佳实践仍 SHOULD 在每个 partial 重复 speaker；carry-forward 是标准层兜底。
- **`final`、`supersede`、`done`、`error` 事件**：**永不丢弃、永不重排**。
- **终态语言盖章（normative）**：sticky 语言语义（最后一个非 `None` 胜出）是**顺序敏感**的，而合并不是——原位合并可把较新的语言赋值移到较早的投递槽位、作废可淘汰唯一携带语言的 partial，故任何逐事件 carry-forward 都无法在所有交错下让 delivered 流的 running language 收敛到会话值（被 carry 的旧值甚至可能落在更新的已投递值之后并把它回退）。终态事件是唯一**必然投递、必然最后、永不丢弃**的事件，故标准层 MUST 在终态事件（`done` 或终态 `error`，含标准层合成的 backpressure/deadline 终态）缺失 `detected_language` 时盖上会话已归约的 sticky 语言；引擎自带的终态语言从不被覆写（它本身就是最新赋值，归约两侧同样收敛于它）。由此 `reduce(delivered events).detected_language == session.result().detected_language` 按构造成立。
- 发送侧有界缓冲区，溢出发 `error`。
- sync 桥的事件队列（§6.5）也遵守同样的背压规则。
- **诊断通道同样有界。** 标准层 `_LifecycleGuard` 的 lifecycle-suppression 诊断（抑制的非法转移、钳制的 `stable_text` / 音频游标）经 `session.diagnostics()` 暴露——一个每事件都触发钳制的轻微越界引擎（如游标持续抖动）在数小时直播会话中会无界累积诊断，这与会话其余资源（事件缓冲、音频队列、滚动音频缓冲区均有界）的哲学相悖。故诊断列表 MUST 有上限：达到上限后，标准层 MUST NOT 再保留逐条诊断，而是聚合为单条尾部 `diagnostics_truncated` 汇总（按 code 计数）——上限被命中这一事实 MUST 被诚实上报，绝不静默丢弃（实现：`_LifecycleGuard`，默认上限 `DEFAULT_MAX_GUARD_DIAGNOSTICS`）。

### 6.5 sync 桥 {#st-6-5}

标准统一提供 sync→async 桥（一个后台线程跑事件循环，session 拥有、在 `__exit__`/`close()` 拆除），ASR 引擎开发者**只需实现 async 版**。

**适配器契约**（MUST 遵守，否则 sync 桥会死锁或泄漏）：
- 所有绑定到事件循环的资源（WebSocket 连接等）MUST 在 `__aenter__` 中创建。
- MUST NOT 触碰当前线程的 ambient event loop（不调 `asyncio.get_event_loop()`）。
- 生产/消费使用标准提供的线程安全原语。

合规测试包含：从外部线程驱动 async adapter，验证不死锁、不泄漏。
