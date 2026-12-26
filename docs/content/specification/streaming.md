---
title: 流式接口与能力
description: 流式输入和输出、会话入口、能力声明及示例。
lang: zh-Hans
---

# 流式接口与能力 — NORMATIVE {#streaming}

> **本节定义**：Standard ASR 引擎如何提供实时（流式）转写——应用如何开启流式会话、如何喂入和接收音频与结果、结果事件的格式与修订规则、以及连接中断时如何恢复。
> **另见**：[§能力系统](./capabilities.md)（Capabilities 树结构）、[§结果模型](./transcription-result.md)（Segment/Word 定义）、[§音频输入](./audio-input.md)（输入类型）。
> **组织**：概述 → 术语 → 接口与能力 → 事件模型 → 段生命周期 → 生命周期与健壮性 → 示例 → 附注与理由 → 能力清单 → 当前世代 ship vs defer。
> **取代**：idea_docs `spec/streaming.md`。

## 1. 概述（流式转写是什么、为什么复杂） {#st-1}

"流式"指**应用在说话的同时就能看到转写结果**——不用等整段录完。这在实时字幕、语音助手、电话客服等场景下是刚需。

但不同引擎的流式做法差别极大（调查覆盖了 30+ 引擎），标准要用一套接口同时覆盖它们。主要分歧：

- **输入方式**：有的引擎能在说话的同时**逐块接收音频**（如 ElevenLabs、Qwen3-ASR）；有的要求**先把整段音频上传完**，再流式返回结果（如 OpenAI Audio API `stream=true`）。
- **结果修订**：有的引擎吐出的中间结果**可能被推翻**（Google/AWS/ElevenLabs）；有的**一旦吐出就不改**（Kyutai STT、Voxtral Realtime）。
- **分段边界**：有的引擎按语句端点自动切段；有的会**事后调整已经送出的段**——例如说话人分离的结果晚于文字到达时，把已送出的段重新切开、合并或改派说话人。

本节把这些统一为一套**事件模型 + 段生命周期 + 能力声明**。

## 2. 术语 {#st-2}

| 术语 | 含义 |
|---|---|
| `TranscriptionSession` | 一次流式转写会话。通过 `start_transcription(...)` 开启；应用在会话上喂入音频和接收事件。 |
| `segment` / `segment_id` | 一段连贯的转写文本（通常对应一句话或一段发言）。每段由引擎或适配器分配一个**稳定 id**（字符串），用于在事件流中追踪、更新和最终锁定该段。 |
| `partial` 事件 | 引擎对某段的**当前最佳猜测**。partial 的文本可能随着更多音频到来而变化（下一个 partial 会携带该段的完整当前文本，覆盖之前的）。 |
| `final` 事件 | 引擎**不再因新音频改变**该段文本。表示一个语句/段落的转写已确定。 |
| `supersede` 事件 | 引擎用一组新段**替换**一组旧段（用于事后重新切段等场景，详见 §5）。是**核心事件**，每个 compliant 应用都 MUST 处理。 |
| `stable_text` | 一个字符串，是 `text` 开头已经稳定的那一段（`text` 一定以它开头）；没有稳定文本时是空字符串。同一段后来的 `partial` 和非 `closed` 的 `final` 都保留这段文字，稳定范围只增不减。`supersede` 撤回旧段，连同它的稳定文本（§5.2）。段的终态事件 `closed` MAY 对同一段做一次只改变呈现形式的重述：补标点、改大小写、做 ITN（逆文本规范化，即把「twenty twenty」写成「2020」这类数字与格式转换）。简单应用可以不管它；语音助手用它判断哪些字已经可以先处理。边界规则和各阶段还允许什么变化见 §4.2：稳定文本要结束在两个字素簇（读者眼里的一个「字符」）之间，而标准层只能查出一部分违规。文字稳定了，不等于可以拿它做**不可撤销**的动作（写库、发消息、触发工具）；应用按之后还可能发生的变化和自己的用途选择行动时机，见 §4.2「应用怎么用」。 |
| `audio_processed_until` | 浮点数，表示引擎已处理到的音频时间点（秒），原点 = 本次会话的第一个音频采样。 |

## 3. 接口与能力 {#st-3}

### 3.1 接口方法（两个转写入口 + 派生协议成员） {#st-3-1}

标准有两个**转写入口**，**返回类型恒定、不会因某个 flag 变形**（此外协议表面还含 `supports()`（[§能力系统 R5](./capabilities.md)）、`transcribe_async` 与下文的 `recommended_wire_format()`——它们是查询/派生成员，不是转写入口）：

| 方法 | 何时使用 | 返回 |
|---|---|---|
| `transcribe(audio, params)` | 整段音频、等全部转写完 | `TranscriptionResult` |
| `start_transcription(…)` | 任何需要"流式输出"的场景 | `TranscriptionSession` |

`start_transcription` 的签名（修复验证 C-1：增量输入与整段输入共存）：

```python
start_transcription(
    *,                                         # 全部 keyword-only：三个同型可选参数防位置混淆
    audio_format: AudioFormat | None = None,   # 增量喂入时：编码 + 采样率 + 声道，会话锁定
    params: RuntimeParams | None = None,
    audio: AudioInputLike | None = None,       # 整段输入时（如 OpenAI SSE）：直接传完整音频
    deadlines: StreamDeadlines | None = None,  # 应用侧 deadline 覆盖（§6.1），逐字段可选
) -> TranscriptionSession
```

- **keyword-only（`*`）**：`audio_format` / `params` / `audio` 三个可选参数同型易位置混淆，故签名全部 keyword-only——跨实现的可移植代码 MUST 用关键字实参调用。
- **`audio` 接受 coercion**：`audio` 的类型是 `AudioInputLike`，与 `transcribe` 的 `audio` 同规则接受裸值强制转换（裸 `str` = 本地路径、`bytes` = 编码字节、`ndarray` / `(ndarray, sample_rate)` = 波形），由标准层 `coerce_audio_input` 归一为 `AudioInput`。

- **增量喂入**（ElevenLabs realtime、Qwen3 streaming）：传 `audio_format`，之后用 `send_audio(chunk)` 逐块喂裸 PCM 帧。
- **`recommended_wire_format()`（协议成员，normative）**：每个 compliant 引擎 MUST 暴露 `recommended_wire_format() -> AudioFormat | None`——返回一个该引擎的会话建立守卫必然接受的最小裸帧 wire 格式（无可用正采样率时返回 `None`）。它是流式旅程文档化的第一步（README / quickstart / streaming 指南均以它开场），也是 CLI sync-bridge runner 与合规门控探针赖以打开会话的唯一来源，故属 `StandardASR` 协议表面而非 `EngineBase` 的私有便利。值 MUST 纯粹派生自 Properties：`sample_rate` = `required_input_sample_rate`（若设，`0` 视为未设）否则 `native_sample_rate`；`encoding` = `wire_encodings` 首项，未声明（unconstrained）时用 canonical `pcm_s16le`；`channels` = `1`。`EngineBase` 免费提供该派生；structural（非 `EngineBase`）引擎须自行实现同一派生。合规套件将其列入无条件必需方法，并校验其返回值能通过标准会话建立规则（实现：纯函数 `ensure_wire_format_supported(properties, audio_format)`，`EngineBase.ensure_stream_format_supported` 即该规则的委托——合规校验经由纯函数而非基类方法，故对 structural 引擎同样成立；自洽往返）。
- **`deadlines`**：应用对会话终止 deadline（`done_timeout` / `max_idle` / `max_session_seconds`，语义见 §6.1）的逐字段覆盖。优先级 MUST 为：应用显式设置 > 适配器构造时选择 > 标准默认；由标准层模板在适配器构造会话**之后**统一施加（不依赖适配器转发，杜绝静默丢失）。未显式设置的字段不受影响。
- **整段输入 + 流式输出**（OpenAI Audio SSE）：传 `audio`（一个完整的 `AudioInput`，如文件路径或编码字节），引擎一次收完后流式返回结果。
- `audio_format` 与 `audio` **互斥**；同时传 MUST 报错。**两者皆缺是合法的**：引擎可在适配器内部自管 wire 格式（如固定协议格式的引擎），此时 `start_transcription()` 不带任何参数即开启增量会话——标准层只在两者**同时出现**时报错。**无参调用的能力门控**：无参开启的是增量（自管 wire 格式）会话，语义上即 §3.2 的 `streaming_input` 能力，故标准层 MUST 对无参调用施加与 `audio_format` 路径**相同**的 `streaming_input` 门控——仅声明 `streaming_output` 的引擎即使实现了流式钩子，无参调用也 MUST fail-closed 抛 `UnsupportedFeatureError`（缺失即不支持，[§能力系统 R1](./capabilities.md)），而非交回一个无法喂入的增量会话（实现：`EngineBase.start_transcription`）。
- **增量 wire 输入当前仅支持单声道（mono-only）**：`audio_format.channels` MUST = `1`。与批量 `transcribe` 路径不同，标准层**不处理**增量 wire 帧（它们被直接转发给流式引擎），因此**无法**像批量那样对多声道做降混；声明 `channels != 1` 的会话 MUST 在建立时 fail-closed 报错（实现：`EngineBase.ensure_stream_format_supported`）。如需多声道，调用方 MUST 自行在客户端降混到 mono 再喂入。多声道 wire 输入是未来能力（与 §AI R7 的"标准层流式重采样"同属 deferred 路径）。

### 3.2 两个正交能力轴 {#st-3-2}

流式能力由两个**互相独立**的布尔 capability 描述：

| Capability | 含义 | 示例 |
|---|---|---|
| `streaming_input` | 引擎能否在说话的同时**逐块接收**音频、并据此影响转写 | ElevenLabs realtime ✓、Qwen3 vLLM ✓、OpenAI Audio API ✗ |
| `streaming_output` | 引擎能否在**转写完成之前**就开始逐步返回结果（partial 或 final），与输入是否已全部到达无关 | 上述三个都 ✓ |

**注意一个容易搞混的点**：OpenAI Audio API 的 `stream=true` 需要先上传完整文件（`streaming_input=false`），但它**会**在转写完成前就开始返回 delta 事件（`streaming_output=true`）。

另一个重要的子能力：**`emits_partials`**——引擎是否会发出 `partial` 事件。`streaming_output=true` 且 `emits_partials=false` 的引擎只在每段结束时发一个 `final`，不发中间结果。这覆盖了"流式 VAD 切段 + 离线识别每段"的模式（如 FireRedASR2S + SenseVoice）。

### 3.3 全双工与喂入方式 {#st-3-3}

会话是**全双工**的——喂入音频和接收结果可以**同时进行、互不阻塞**：

```python
async with engine.start_transcription(audio_format=mic_format) as session:
    # 方式 A：托管喂入——session 自己管喂入的生命周期和异常
    session.feed(microphone_source)

    # 然后独立地接收事件
    async for event in session:
        if event.type == "partial":
            show_live(event.segment_id, event.text)
        elif event.type == "final":
            commit_segment(event.segment_id, event.text)
```

也可以手动喂入（`send_audio(chunk)` / `end_audio()`），但**二者不可混用**：

- 使用 `session.feed(source)` 后，任何手动调用 `send_audio` 或 `end_audio` MUST 引发 `InvalidSessionUseError`。（`feed` 在 source 耗尽时自动调 `end_audio`。）
- 使用手动方式后，`feed` 同样 MUST 引发 `InvalidSessionUseError`。
- `feed()` 重复调用 MUST 引发 `InvalidSessionUseError`（一个会话至多拥有一个托管源）。

**异常类型语义**：上述混用 / 重复 feed 都是对**仍然存活**的会话的用法错误，故抛 `InvalidSessionUseError`（`StandardASRError` + `ValueError` 混入，与 `ConfigError` 同型），**而非** `StreamClosedError`——后者专指真正的生命周期关闭（`send_audio` 在 `end_audio()` 之后、或终态事件之后，见 §6.1）。调用者据此可区分「我的代码用错了会话」与「会话已结束」。

**`feed()` 的输入类型**：`feed` 接受**字节块的可迭代对象**（`Iterable[bytes]` 或 `AsyncIterable[bytes]`）或单个 `bytes` / `bytearray` 块。

- **拒绝 `str`**：`str` 满足 `Iterable[str]`，把**文件路径**误传给 `feed` 是高概率笔误；标准 MUST 在调用点抛 `TypeError`（而非逐字符消费或在适配器深处化为费解的 `engine_error`），提示「整段文件走 `start_transcription(audio=...)`（§3.1），增量输入是裸 PCM 字节块」。
- **接受 `AsyncIterable`（非仅 `AsyncIterator`）**：只实现 `__aiter__` 的自定义异步音频源（最 Pythonic 的形态）MUST 被接受并经 `aiter()` 归一为异步迭代器消费，而非落入同步分支以 `input_source_error` 失败。

标准优先使用 **async**；sync 版由标准统一封装（§6.5），ASR 引擎开发者**只需实现 async 版**。

### 3.4 `segment_id` 的生成规则 {#st-3-4}

- 引擎的原始协议如果自带 id（如 AWS `ResultId`、OpenAI diarized 的 `segment_id`），适配器 MUST 使用它。
- 如果引擎不提供 id（如 OpenAI 非 diarized 的 SSE 只有一个连续文本流），适配器 MUST 按确定性规则合成（如 `"seg-0"`、`"seg-1"`…），保证**同一引擎的不同运行、给同样音频，产生相同的 id 序列**。
- 一个带原生 id 的段被 `supersede` 替换后，新段 MUST 用新的 id：`new_ids` 不得复用任何已经出现过的 id（§5.2）。如果引擎给替换后的段的原生 id 没有变，适配器就从原生 id 派生一个确定的新 id，例如 `<原生 id>#<修订序号>`。
- **段之间独立**：一个新的 `segment_id` 可以在前一个段的 `final` 或 `closed` **之后**开始发 `partial`——这是云 WebSocket 引擎的标准模式（interim→commit→新段）。

## 7. 示例 {#st-7}

### 7.1 最简场景：显示实时字幕 {#st-7-1}

```python
async with engine.start_transcription(audio_format=mic_format) as session:
    session.feed(microphone)

    async for event in session:
        if event.type == "partial":
            update_caption(event.segment_id, event.text)
        elif event.type == "final":
            finalize_caption(event.segment_id, event.text)
        elif event.type == "supersede":
            for old_id in event.old_ids:
                remove_caption(old_id)
```

### 7.2 语音助手：利用稳定文本 {#st-7-2}

```python
acted: dict[str, str] = {}  # segment_id -> 已经处理过的稳定文本

async for event in session:
    if event.type in ("partial", "final"):
        done = acted.get(event.segment_id, "")
        if not event.stable_text.startswith(done):
            # 只有 closed 重述会改写已经稳定的文字：之前为这段做的工作作废，重来
            cancel_processing(event.segment_id)
            done = ""
        new_text = event.stable_text[len(done) :]  # 只增不减，所以多出来的就是新文字
        if new_text:
            start_processing(event.segment_id, new_text)
            acted[event.segment_id] = event.stable_text
    elif event.type == "supersede":
        for old_id in event.old_ids:  # 这些段被撤回，为它们做的工作作废
            cancel_processing(old_id)
            acted.pop(old_id, None)
```

`supersede` 撤回的段，连同为它们做的工作一起丢掉；替换它们的新段从头开始计。`closed` 重述如果只是重复同样的文字，这里什么都不做。如果它改写了已经处理过的文字（补标点、改数字写法），这里把这一段的工作作废，再按新文字重做。这段处理适合可以取消或重做的工作；不可撤销的动作见 §4.2「应用怎么用」。`start_processing` 每次拿到的新文字可能以半个字符开头或结尾；如果它把这段文字当作完整文本（例如交给翻译或语音合成），见 §4.2「边界规则」里标准层查不出的切法和应用能做什么。

> **speaker 路由警告（normative）**：partial 事件的 `speaker` 在该段有稳定文本之前是**临时的**（引擎聚类可能重排）。语音助手 MUST NOT 对这样的 partial speaker 采取不可逆行动（路由、鉴权决策）；可以作为路由键的是：受 §4.2 speaker 保护的段级 speaker（该段已有稳定文本且已接受非 `None` speaker——此后除 `closed` 终态定稿外不可再变），以及 `final` / `closed` 事件的 speaker。这里的 speaker 保护只在该段存续期间有效，并保留 `closed` 的终态修正豁免。`supersede` 会撤回整个段及其 speaker；稳定文本或普通 `final` 不足以保证这个 speaker 此后不会被修正或撤回。

### 7.3 OpenAI Audio SSE（整段输入 + 流式输出） {#st-7-3}

```python
async with engine.start_transcription(audio=AudioPath("meeting.mp3")) as session:
    async for event in session:  # partial 事件在转写完成前就会到达
        if event.type == "partial":
            show_progress(event.text)
        elif event.type == "final":
            save_transcript(event.text)
```

## 8. 附注与理由 {#st-8}

- **为什么 `supersede` 是核心事件而非可选？** 如果 `supersede` 只是可选的高级功能、简单应用可以忽略它，那么当简单应用切换到一个会发 `supersede` 的引擎时，它的 reduce 就是错的（旧段没被删、新段凭空出现 → 文本重复/矛盾）。把 `supersede` 设为核心意味着每个应用的 reduce 都天然能处理段替换，无论引擎是否实际使用。代价 = 应用代码约 10 行（阅读顺序列表 + 文本映射的原位 splice，见 §5.2 核心 reduce——曾经的 3 行 dict 版本在无时间戳流上会静默改变词序，是被撤回的错误设计）；收益 = 切引擎永远安全。
- **为什么要用累积/replace 而不是 delta？** delta 更小，但只有在引擎永不修改已发文本时才有效。很多引擎（Google/AWS/ElevenLabs/Qwen3/WeNet）会修改已发文本。选累积 = 适用于所有引擎；delta 的应用可以用两次累积文本做差得到。
- **为什么 `stable_text` 是字符串，而不是一个长度？** 长度需要单位，而各语言的字符串单位不同：Python 按 Unicode 码位计，JavaScript、Java、C# 按 UTF-16 码元计，Rust 和 Go 按字节计，Swift 按字素簇计。如果跨语言传一个数字，JavaScript、Java、C# 客户端会在 U+FFFF 以上的字符（多数 emoji、「𠮷」这样的汉字）之后切错位置，而且没有任何报错；Go 客户端会在任何非 ASCII 字符之后切错；Rust 切到字符中间时会直接 panic。前两种都是悄无声息的错误结果，也就是本项目最不能接受的那类错误（cardinal sin）。字符串没有单位：前缀比较在每种语言里都有定义。业界调查覆盖了 60 余个流式 ASR 接口，其中没有一个用字符偏移量标记稳定范围。用字符串而不是位置来区分两部分的有 Alibaba Qwen-ASR-Realtime（同一条消息里的 `text` 和 `stash`）、Azure MAI-Transcribe-2-Streaming（已经确定的 `delta` 增量，加上整段替换的 `intermediate`）等。代价是 `stable_text` 重复了 `text` 的开头，需要一条构造期不变量（`text` 以它开头）来保证两者一致。
- **为什么标准层只检查组合字符序列和零宽连接符，而字素簇边界留给适配器？** 完整的字素簇切分（UAX #29）需要一张随 Unicode 版本更新的数据表，Python 标准库不提供；核心只依赖 pydantic 与 numpy（[§依赖与兼容 DEP.1](./dependencies.md)）。组合字符序列和紧接在零宽连接符之后的切点用标准库就能判定，能查出重音符号和多数元音符号被切开的情况。它查不出泰文、老挝文的 AM、印度系文字的合体辅音、国旗和带肤色的 emoji 等切法；完整清单、对应用的影响和各方的对策见 §4.2「边界规则」。边界落在哪里只有适配器知道（它来自引擎的词或 token），所以完整的义务在适配器，标准层的检查只是必要条件。以后加上完整的检查，只会查出更多违反同一条规则的情况，不会给引擎增加义务。这与标准不做音频解码（交给 `[audio]`）、不做 URL fetch（交给引擎）是同一个思路：标准定义语义，不承担不必要的实现。
- **为什么 `supersede` 可以撤回稳定文本，而不是保护它？** 见 §5.2「`supersede` 是整段撤回」：协议没有旧文字到新文字的映射，跨段保护只能靠字符串比较去近似，会拒绝正确的替换，也会放行错误的替换。把 `supersede` 定为明确的撤回，稳定文本的规则就只在一个段之内，可以准确检查。会事后重新切段或改派说话人的引擎（做说话人分离的引擎常常如此）也能同时提供稳定文本。代价是：稳定文本的承诺以段的存续为界，做不可撤销动作的应用要多等一步（§4.2）。
- **整段输入为何需要 `start_transcription` 的 `audio` 参数（验证 C-1）？** OpenAI Audio SSE 需要一次上传完整文件然后流式收结果。如果只有 `audio_format` + `send_audio(chunk)`，应用就得把 mp3 文件假装成 PCM 帧来喂——但 mp3 不是 PCM（§AI.1 明确禁止混淆编码容器与裸 PCM 帧）。增加 `audio` 参数让整段输入走正确的 `AudioInput` 路径。

## 9. 能力清单（流式 Capabilities） {#st-9}

以下 capability 节点住在 `capabilities.streaming.*`（参见 [§能力系统](./capabilities.md)）：

| Capability 路径 | 节点类型 | 含义 |
|---|---|---|
| `streaming_input` | flag `{supported}` | 引擎全局；能否增量喂入 |
| `streaming_output` | flag `{supported}` | 引擎全局；能否增量返回结果 |
| `streaming.emits_partials` | flag `{supported}` | 是否发 partial 事件（false = 只发段末 final） |
| `streaming.re_segments` | flag `{supported}` | 是否可能发 supersede |
| `streaming.partial_stability` | flag `{supported}` | `partial` 事件是否可能携带非空 `stable_text`（`final` 不受此能力约束：它在每个引擎上都是整段稳定） |
| `streaming.diarization` | bounded `{supported, always_on: {supported}, constraints: {max_speakers?}}` | 流式说话人分离（与 batch 分别声明；`always_on` 语义见 [§能力系统 3.2](./capabilities.md)，结果/事件语义见 [§结果模型 TR.5](./transcription-result.md) 与 §4.1/§4.2） |
| `streaming.reconnect` | enum `{mode: seamless\|lossy\|unsupported}` | 重连能力 |
| `streaming.finality_level` | enum `{mode: final\|closed}` | 能保证到哪级终态。`final`：不保证每个段都会收到 `closed`，也不禁止 `closed`；`closed`：每个到达 `final` 且没有被 `supersede` 撤回的段，都在会话以 `done` 结束之前到达 `closed`（§4.2「各阶段还允许什么变化」） |
| `streaming.timestamps` | enum `{mode: native_frame_aligned\|post_align\|none}` | 流式时间戳来源 |
| `streaming.guidance.*` | 同 §R.4 | 流式引导（约束可与 batch 不同） |
| `streaming.language.*` | 同 §LANG.3 | 流式语言能力（可与 batch 不同） |

**事件流超出能力声明时（normative）**：下面七种情况，表示事件流用到了引擎不支持的能力，或者没有做到引擎声明的终态级别。会话按引擎的生效能力判断，合规套件按传给它的能力声明判断。括号里是对应的 code：

- 引擎发了 `partial`，而 `streaming.emits_partials` 不支持（`stream_exceeds_emits_partials`）；
- `partial` 带着非空 `stable_text`，而 `streaming.partial_stability` 不支持（`stream_exceeds_partial_stability`）；
- 引擎发了 `supersede`，而 `streaming.re_segments` 不支持（`stream_exceeds_re_segments`）；
- 事件带着 `audio_processed_until`，而 `streaming.timestamps` 的 `mode` 是 `none`（`stream_exceeds_timestamps`）；
- 事件带着非空的 `words` 列表，而 `streaming.word_timestamps` 不支持（`stream_exceeds_word_timestamps`）；
- 事件本身或其中某个词带着 speaker，而 `streaming.diarization` 不支持（`stream_exceeds_diarization`）；
- `streaming.finality_level` 的 `mode` 是 `closed`，会话以 `done` 结束时，却还有段停在 `final`：它既没有到达 `closed`，也没有被 `supersede` 撤回（`finality_level_not_reached`，见 §4.2「各阶段还允许什么变化」）。

标准层在会话里拿引擎的生效能力（`effective_capabilities`；引擎没有这个属性时用 `declared_capabilities`）检查它转发的每个事件。它按引擎发来的样子判断事件，不按修补以后的样子：边界修补把一个 `partial` 的稳定文本清空了，这个 `partial` 仍然算带着非空 `stable_text`。标准层因为别的原因抑制的事件，不做这项检查。遇到上面的情况，标准层 MUST 照常投递这个事件（第七种情况投递的是 `done`），并记一条 warning 级 diagnostic。标准层 MUST NOT 因为这项检查删掉事件里的字段，也 MUST NOT 因为这项检查丢掉事件。原因是：丢掉 `supersede` 会让被撤回的段留在结果里，替换它们的新段又带来一遍文字，造成重复；删掉字段则会把引擎的错误藏起来。同一种情况在一个会话里只记一条 diagnostic。strict 模式（`strict_lifecycle=True`）例外：第一次出现这种情况时，会话不投递这个事件，而是以 code 为 `engine_error` 的终态 `error` 事件结束。

经 `EngineBase.start_transcription` 打开的会话总会拿到引擎的生效能力。引擎实现了协议、却不是从 `EngineBase` 派生的，就不会把能力交给会话。参考服务器对它打开的每个会话调用 `bind_session_capabilities(session, engine)`，把能力交给会话；其他调用方也可以这样做。经这样的引擎打开、又没有拿到能力的会话不做这项检查；直接构造的会话（例如测试里的会话）也一样。合规套件的 `check_event_sequence` 在拿到能力声明时用同一段代码检查，把每种情况报告为一个 error，code 与上面相同，每种只报告一次。传给合规套件的能力树没有 `streaming` 域时，它按默认的域检查：在默认的域里，`emits_partials`、`partial_stability`、`re_segments`、`timestamps`、`word_timestamps`、`diarization` 这六项都不支持，`finality_level` 的 `mode` 是 `final`。

## 10. 当前世代 ship vs defer {#st-10}

**当前世代包含**：`partial`/`final`/`supersede`/`progress`/`done`/`error` + 稳定 `segment_id` + 保守 `stable_text`（字符串；MUST 结束在字素簇边界；标准层只检查其中组合字符序列和零宽连接符这一部分，查不出的切法见 §4.2） + `end_audio` + 两级终态标志 + 正交 input/output 能力 + `reconnect(lossy,gap)` + session 拥有 pump + 标准 sync 桥 + 音频时间游标。验证可驱动三个基准（OpenAI SSE / ElevenLabs realtime / Qwen3 vLLM）。

**defer（additive-later）**：运行时 `target_latency` 调整（当前仅构造期固定；流式节奏与延迟调优已有已定案设计——见 `docs/internal/feat_plan/streaming-cadence-and-tuning.md` D1–D7，实现落地时将其规范文本与 rationale 并入本 spec）；`update_guidance()` 中途改引导（当前保留 `mutable_mid_stream` 能力标志但不承诺方法）；revision 的 edit-ops/diff；标准层对 `stable_text` 的完整字素簇边界检查（UAX #29，§4.2）；无缝 DSM 重连（当前声明 lossy）；多通道流式展开。
