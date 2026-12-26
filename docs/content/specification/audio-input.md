---
title: 音频输入与采样率
description: 输入类型、转换顺序、远程地址的安全检查和重采样责任。
lang: zh-Hans
---

# 音频输入与采样率 — NORMATIVE {#audio-input}

> **本节定义**：应用如何向引擎传递音频、标准层如何在应用提供的音频形态与引擎接受的形态之间进行协商与转换、以及采样率的声明与重采样责任。本节取代 idea_docs 中「所有引擎只吃 np.float32」的旧契约。
> **另见**：[§能力系统](./capabilities.md)（Capabilities 树结构与 Properties 边界规则）、[§流式协议](./streaming.md)（流式音频输入的 `audio_format` 与裸 PCM 帧）、[§Init Config](./init-config.md)（初始化配置）。
> **组织**：概述 → 术语 → 声明与参数 → 行为（规范）→ 示例 → 附注与理由。

## 1. 概述（为什么需要这套机制） {#ai-1}

不同 ASR 引擎对音频输入的要求差别很大。有的引擎（如 OpenAI）只接受文件上传；有的（如 Faster Whisper、Sherpa-ONNX）直接消费内存中的 NumPy 数组；有的云服务（如 ElevenLabs、AWS）要求应用提供一个可公开访问的 URL，由服务端自行拉取音频。采样率同样复杂：大多数模型原生运行在 16 kHz，但 OpenAI Realtime 硬性要求 24 kHz，电话场景的专用模型运行在 8 kHz。

本节定义了一套统一的音频输入类型体系、一个确定性的协商与转换矩阵、以及围绕采样率的声明与重采样规则，使应用代码在任何引擎上都能以相同的方式传递音频。

## 2. 术语 {#ai-2}

| 术语 | 含义 |
|---|---|
| `AudioInput` | 标准定义的**判别联合 (discriminated union)**，是应用传给 `transcribe(audio, …)` 的音频参数类型。包含六种变体。判别依据是显式的类型标签，**不是**对字符串内容的嗅探。 |
| `InputKind` | 引擎在 Properties 中声明自己接受哪些音频形态的封闭枚举：`"array"` / `"encoded_bytes"` / `"encoded_file"` / `"fetchable_url"` / `"storage_uri"`。 |
| `AudioStorageUri` | provider 云存储 URI（`s3://`、`gs://`、`oss://`、`abfs://` 等）。语义="引擎用自己的云 SDK 凭证解析此对象"。与 `AudioUrl` 区分：它**不是** HTTPS 可公开拉取的 URL，**不经过**标准的 SSRF 校验器（标准既不拉取也不能在无引擎凭证下访问云存储）。 |
| 协商 (negotiation) | 标准层在应用提供的形态与引擎接受的形态之间寻找匹配或最小成本转换路径的过程。 |
| 透传 (passthrough) | 应用提供的形态恰好是引擎接受的形态之一，标准层不做任何变换。 |
| diagnostic | 标准层在执行有损转换、假定参数等非理想路径时，返回给应用的结构化通知。 |
| canonical 格式 | 标准规定的基准音频表示：数组 = `float32` 单声道 `[-1, 1]`；wire/流式 = 16-bit signed LE PCM；默认 16 kHz。 |
| `[audio]` extra | `pip install standard-asr[audio]` 安装的可选依赖组，提供压缩格式解码和高质量重采样器。 |
| SSRF | Server-Side Request Forgery——攻击者利用服务端 URL 拉取访问内网资源。本节对 `AudioUrl` 的安全策略正是防范此风险。 |

## 3. 声明与参数 {#ai-3}

### 3.1 音频输入类型 `AudioInput` {#ai-3-1}

| 变体 | 构造参数 | 含义 | 自描述采样率 |
|---|---|---|---|
| `AudioPath(value: str \| PathLike)` | 本地文件路径 | 磁盘上的音频文件 | 是（文件头） |
| `AudioBytes(data: bytes, container: str \| None = None)` | 编码音频字节 | 内存中的编码音频，`container` 为可选格式提示 | 是（文件头） |
| `AudioArray(samples: NDArray, sample_rate: int \| None = None)` | 波形数组 | 已解码的原始波形 | 否（除非给 `sample_rate`） |
| `AudioUrl(value: str)` | 远程 URL | 语义="服务端可拉取"；安全约束见 R5 | 是（远端头） |
| `AudioBase64(value: str)` | base64 / data-URI | 编码为 base64 的音频 | 是 |
| `AudioStorageUri(value: str)` | provider 云存储 URI | 引擎用自己的云 SDK 凭证解析（`s3://`/`gs://`/`oss://`/`abfs://` 等，scheme 白名单校验）；构造期校验 scheme，**不**经 SSRF 校验（见 R5.2） | 是（远端/服务端） |

**便利强制转换 (coercion)**：

| 裸类型 | 转换目标 | 说明 |
|---|---|---|
| `str` | `AudioPath` | **永远**视为本地路径。URL/base64/storage-URI 须显式用 `AudioUrl`/`AudioBase64`/`AudioStorageUri`。 |
| `bytes` | `AudioBytes` | — |
| `(ndarray, int)` | `AudioArray(samples, sample_rate)` | 元组第二元素为采样率 |
| `ndarray` | `AudioArray(samples, sample_rate=None)` | 未提供采样率，由 R6 的 strict/best_effort 决定 |

**流式音频是另一套表示**：流式通过 `start_transcription(audio_format=…)` 声明格式，`send_audio(chunk)` 喂裸 PCM 帧。batch 的 `AudioInput` 不用于流式逐块。唯一交叠：「整段输入+流式输出」（OpenAI SSE）中 `start_transcription` 的初始整段参数仍是 `AudioInput`（见 [§流式协议](./streaming.md)）。

### 3.2 引擎声明 —— Properties {#ai-3-2}

| Property | 类型 | 必填 | 含义 |
|---|---|---|---|
| `accepted_input` | `set[InputKind]` | 是 | 引擎接受的音频形态集合 |
| `native_sample_rate` | `int` | 是 | 模型原生采样率（通常 16000 或 8000） |
| `accepted_sample_rates` | `list[int] \| SampleRateRange \| "any"` | 是 | 引擎接受的采样率：离散列表、连续区间 `{min,max}`、或 `"any"` |
| `required_input_sample_rate` | `int \| None` | 否 | 线路协议硬性要求的采样率（如 OpenAI Realtime 24000） |
| `max_file_size` | `int \| None` | 否 | 最大文件/数据大小（字节，如 OpenAI 25 MB） |
| `max_audio_duration` | `float \| None` | 否 | 最大音频时长（秒） |
| `wire_encodings` | `list[str] \| None` | 否 | 流式 `audio_format` 会话允许的 wire 编码白名单（如 `["pcm_s16le", "mulaw"]`）。缺席语义见下。 |
| `description` | `str \| None` | 否 | 仅**展示性**的人类可读描述。MUST NOT 承载影响协商/门控的机器可读数据。 |

仅 `self_resamples: bool` 这项引擎特性放 Capabilities（见 [§能力系统 R7](./capabilities.md)）。引擎身份字段（`engine_id`/`model_name`/`protocol_version`）同属 Properties，但 normative 定义各有归属，不在本表：`engine_id` 的路由身份、entrypoint 派生与碰撞处理见 [§Init Config IC.2](./init-config.md)；`protocol_version` 的语法与版本语义见 [§推理工件生命周期 AR.1](./artifact-lifecycle.md)；`model_name` 是 entrypoint 名 `<engine_id>/<model_name>` 的第二段，表面语法由 contract 层校验（`validate_model_name`）。生命周期与运营性静态事实（如推理工件声明）不入 Properties，归第四个声明表面 `declared_metadata`（[§推理工件生命周期](./artifact-lifecycle.md)）。

**无 blanket metadata（normative）。** Properties **不含**自由 `extra: dict` 元数据口袋——与 §C 对能力树「砍掉 blanket `metadata`」（无已知用例、鼓励非结构化信息、破坏机器可读性）的决策对称。引擎需表达的机器可读信息 MUST 走结构化通道：标准字段（additive-minor 提案）或能力树的 `x_<vendor>_*` 实验命名空间；纯展示文本走 `description`。这避免在 wire 层形成无 schema、不可移植的私有并行声明通道。

**`accepted_sample_rates` 三种形态（normative）。** 引擎按其真实 I/O 边界三选一声明：
- **离散列表** `list[int]`：穷举接受的采样率（本地引擎常见）。
- **连续区间** `SampleRateRange { min, max }`：接受 `[min, max]` 闭区间内**任意**采样率（如 AWS Transcribe 的 `8000–48000`，研究 4）。`min`/`max` MUST > 0 且 `min ≤ max`；wire 序列化为 `{"min":8000,"max":48000}`。区间型引擎 MUST 用此形态而非退化为 `"any"`（过宽，丧失调用前判定）或穷举几个点（过窄，区间内合法率被无谓重采样有损）。
- **`"any"`**：接受任意采样率（如自行重采样的引擎）。

**声明卫生（normative）。** 列表形态：**重复**采样率是声明错误，MUST 在 Properties 声明期拒绝（与 `wire_encodings`、语言列表的重复拒绝同款契约）；列表为空 MUST 拒绝（无意义；如需"接受任意"用 `"any"`）；每个值 MUST > 0。

**采样率隶属判定（normative）。** 「输入采样率 ∈ `accepted_sample_rates`」对三形态的统一判定：`"any"`→恒真；列表→`rate ∈ list`；区间→`min ≤ rate ≤ max`（闭区间）。R7 的重采样决策、可达性不变量、流式会话率校验**均**用此统一判定（实现 `sample_rate_accepted`），任一调用点不得各行其是。重采样目标选择：列表取最近成员（偏好不升采样）；区间取输入**钳制进** `[min, max]`（最近可达点）。

**`wire_encodings` 缺席语义（normative）。** 当引擎声明 `wire_encodings` 为具体列表时，会话建立 MUST fail-closed 拒绝列表外的 `audio_format.encoding`（实现：`EngineBase.ensure_stream_format_supported`）——一个引擎从未声明的编码 MUST NOT 被当作 PCM 误帧而静默错误转写。当 `wire_encodings` 为 `None` 时语义为「**unconstrained**」：标准层无法校验编码，遂跳过编码检查并信任引擎接受任意编码（典型为自管 wire 格式的适配器，仅经无参 `start_transcription()` 开会话、从不收 `audio_format`）。此处对编码是 **fail-open**——是对自管格式引擎的有意让步，而非能力系统 fail-closed 默认的例外（采样率与声道仍无条件 fail-closed）。补偿：合规套件对**声明了 `streaming_input` 却未声明 `wire_encodings`** 的引擎发 **warning**（漏声明会在 `audio_format` 会话上打开静默误帧窗口；自管格式引擎可忽略此 warning）。`pcm_s16le` 是 canonical wire 编码（[§AI 术语](#audio-input)：16-bit signed LE PCM）。

## 4. 行为（规范） {#ai-4}

### AI R1 类型判别 {#ai-r1}

`AudioInput` 的判别 MUST 基于显式类型标签，MUST NOT 基于字符串内容嗅探。

### AI R2 引擎声明 {#ai-r2}

每个引擎 MUST 在 Properties 中声明 `accepted_input`。

### AI R3 协商与转换矩阵 {#ai-r3}

有直接匹配时透传；无匹配走最低成本转换；无路径抛 `IncompatibleAudioInputError(provided, accepted, hint)`。

| 应用提供 ↓ ╲ 引擎接受 → | `array` | `encoded_file/bytes` | `fetchable_url` | `storage_uri` |
|---|---|---|---|---|
| `AudioPath` | decode→array（需 `[audio]`） | 读文件→bytes，透传 | **FAIL** | **FAIL** |
| `AudioBytes` | decode→array（需 `[audio]`） | 透传 | **FAIL** | **FAIL** |
| `AudioArray` | 透传（+ 采样率 R6–R8） | encode→WAV bytes（R4） | **FAIL** | **FAIL** |
| `AudioUrl` | **当前: FAIL**（R5）；未来修订: fetch→decode | **当前: FAIL**（R5）；未来修订: fetch→bytes | 透传 | **FAIL** |
| `AudioBase64` | b64decode→decode→array | b64decode→bytes | **FAIL** | **FAIL** |
| `AudioStorageUri` | **FAIL**（R5.2） | **FAIL**（R5.2） | **FAIL**（R5.2） | 透传（零转换） |

- 有损单元格 MUST 发 `audio_conversion` diagnostic（统一 `Diagnostic` 形状：`level`/`code`/`message`/`param?`/`provided?`/`effective?`——from/to/lossy 等细节进 `message` 与 `provided`/`effective`，不是独立字段）。
- 协商 MUST 支持调用前判定：`can_accept(provided, accepted) -> bool` / `negotiate(provided, accepted) -> ConversionPlan | NoViablePath`，并体现在引擎 card / 文档。
- **死角**（本地数据 + 只接受 `fetchable_url`，或 storage-URI + 不接受 `storage_uri`）：MUST fail-explicit。标准 MUST NOT 做 upload-broker，且 MUST NOT 在无引擎凭证下拉取云存储。
- **内存源 → 只接受 `encoded_file`（不接受 `encoded_bytes`）的引擎**：实现选择 **FAIL** 而非落临时文件——数组 encode 输出 `BytesIO`、bytes/base64 解码为内存字节，标准 MUST NOT 为投递而写临时文件（临时文件有泄漏/只读 FS/TOCTOU 风险，见 R4 理由）。此处行为以**代码为准**：上表 `AudioBytes`/`AudioBase64` × `encoded_file/bytes` 写作"透传"是针对接受 `encoded_bytes` 的引擎；当引擎**仅**接受 `encoded_file` 时，协商返回 `NoViablePath`（fail-explicit），比字面矩阵更严。

### AI R4 数组→编码文件 encoder {#ai-r4}

当 `AudioArray` 遇到只接受文件的引擎时：输出 MUST 为内存 `BytesIO`（MUST NOT 落磁盘）；canonical 编码 = WAV/16-bit PCM LE/mono；多声道 MUST 降混+diagnostic；float32→int16 有损 MUST 发 diagnostic；编码后 MUST 预检 `max_file_size`，超限抛清晰本地错误。

> **canonical 量化约定（normative，钉死跨语言一致性）**：float32→int16 的量化 MUST 为：先 clip 到 `[-1.0, 1.0]`，再 `round_half(sample × 32767)`（四舍五入到最近整数，**MUST NOT** 向零截断——截断使量化误差上界从 0.5 LSB 翻倍到 1 LSB 并引入向零偏置），写为 little-endian int16。非有限样本（NaN/±Inf）在 cast 前 MUST 被消毒为 `0`/`±1`（int16 无法表示 NaN，cast 是未定义行为），且该消毒 MUST 发 `non_finite_audio` diagnostic（与数组直达路径同 code，使编码路径与数组路径对该输入的可观测性一致）。解码侧的反向缩放为 `÷32768`；编解码往返因此有一个 `32767/32768`（≈ −0.00027 dB）的有意衰减，可接受。钉死此约定是为了让 wire 协议的其他语言实现产生逐字节一致的 PCM，避免一致性测试出现 ±1 LSB 噪声。

### AI R5 `AudioUrl` 安全策略 {#ai-r5}
- **引擎/云自取**：转发前 MUST 校验 HTTPS-only + 默认拒绝私网/环回/link-local IP 段（RFC1918、127/8、169.254/16、::1、fc00::/7；可显式 opt-in）+ 重定向上限+每跳重校验。**opt-in 入口**：私网拒绝的显式放宽是 **Init Config 级**部署开关 `allow_private_urls: bool`（`BaseConfig`，默认 `False`），由标准转写管线（`EngineBase._prepare_audio`）透传给校验器；HTTPS 要求**不**可放宽。它属部署属性而非请求属性，故归 Init Config 而非 `RuntimeParams`（不随请求漂移），且与 `strict` 同列 `_ENV_EXCLUDED_FIELDS`——环境变量 MUST NOT 静默放宽该安全策略。
- **标准自取**：**当前世代 MUST NOT 实现**（SSRF 高危）。`AudioUrl` 当前仅作透传。
- 未来修订若开放：MUST 额外 DNS pin + 流式读取硬上限 + 超时。
- **当前校验边界（明示，非静默缺口）**：标准层**只校验调用方给出的那个初始 URL**——解析其 host、核验 HTTPS 与所有解析到的 IP 非私网（实现：`validate_fetchable_url`），随后把**字面 URL**透传给引擎；标准层**自身不拉取、不发起任何请求、因此也不存在需要逐跳重校验的重定向链**。上文第一条里的"重定向上限+每跳重校验"是**引擎/云端 fetcher**的责任（它在 fetch 时会独立地再次解析域名——故 resolve-time IP 检查对 DNS rebinding 仅是 advisory，不是硬保证）。也就是说：**跟随并逐跳重校验重定向当前是引擎侧的义务，不是标准层的**；待未来修订开放标准自取时，per-hop 重校验才落到标准层（连同上一条的 DNS pin / 读取上限 / 超时）。

### AI R5.2 `AudioStorageUri` 安全模型（独立于 R5） {#ai-r5-2}

provider 云存储 URI（`s3://`/`gs://`/`oss://`/`abfs://` 等）由**引擎**用自己的云 SDK 凭证解析，标准既不拉取也不能在无凭证下访问，因此：
- 构造期 MUST 校验 scheme 落在 provider 存储 scheme 白名单内（小且 extensible-by-constant，无运行时注册表）；MUST 拒绝 `file://`、`http(s)://`、空值、未知 scheme，报清晰错误。
- MUST NOT 经过 R5 的 HTTPS / public-IP SSRF 校验器（storage URI 不是 HTTPS-fetchable，标准无 SSRF 攻击面）。
- 协商：仅当引擎接受 `storage_uri` 时透传（零转换）；其余一律 **FAIL**（标准不是 upload-broker）。

### AI R6 采样率 {#ai-r6}

canonical = 16 kHz mono。裸数组无采样率时：strict MUST 抛错（"pass AudioArray(samples, sample_rate)"）；best_effort MAY 假定 16k 但 MUST 每次发 `assumed_sample_rate` diagnostic。**绝不静默假定。** `sample_rate`：batch 选填；bare-PCM streaming 必填（会话锁定）；header-bearing buffered 输入（OpenAI SSE）自描述豁免。

### AI R7 重采样责任 {#ai-r7}

`accepted_sample_rates` **始终权威**，不论 `self_resamples`：输入 ∉ accepted 且 ≠ `required_input_sample_rate` → 标准 MUST 重采样；无可达目标 = 定义错误，MUST NOT 静默透传。8 kHz 电话 = 独立原生模型，MUST 经 entrypoint preset 选择，MUST NOT 升采样原生率输入。24 kHz realtime = `required_input_sample_rate`，标准重采样；流式缺 `[audio]` 时 MUST 在会话建立时报错。**可达性不变量**：`required_input_sample_rate`（若设）MUST 被 `accepted_sample_rates` 接受（当后者为具体列表**或区间**时，即非 `"any"`；按上文统一隶属判定）——重采样目标必须可达；同理 `native_sample_rate` MUST 被 `accepted_sample_rates` 接受（非 `"any"` 时）——否则引擎自身的原生率输入会被静默重采样（如 8 kHz 电话模型被升采样到 16k），而 8 kHz 是独立原生模型而非低采样率变体。两条不变量均在 Properties **声明期**即校验（`BaseProperties`），而非延迟到会话建立。

### AI R7.1 `required_input_sample_rate` 对 batch 路径绝对权威（normative） {#ai-r7-1}

对 batch 的数组与编码（array / encoded）路径：当 `required_input_sample_rate` 已设且**输入采样率 ≠ required** 时，标准 **MUST** 重采样到 `required`，**不论** `accepted_sample_rates` 为 `"any"` 抑或其具体列表已含输入采样率。即「输入 ∈ accepted 但 ≠ required」这一可构造组合（如 `accepted_sample_rates=[16000, 24000]` + `required_input_sample_rate=24000` + 输入 16000）下，**MUST** 重采样到 24000 而 **MUST NOT** 透传 16000——硬性线路要求（如 OpenAI Realtime「Always 24000」）必须被精确满足。此条把参考实现既有行为升格为 normative，消除 R7 字面只覆盖「∉ accepted 且 ≠ required」时其它实现可能透传的歧义；流式侧 `ensure_stream_format_supported` 的 required 绝对优先与此同构（见下方当前实现说明 ①）。

### AI R7.2 重采样目标率的选择顺序（normative） {#ai-r7-2}

当 R7 判定必须重采样时，标准 **MUST** 按以下顺序选择目标采样率（首个适用者胜）：① `required_input_sample_rate`（若设）；② 否则 `native_sample_rate`。R7 的两条可达性不变量保证：经引擎管线（`accepted_sample_rates` 为具体列表或区间时 required 与 native 均被 accepted 接受）①②**必然可达**，故无需第三级。仅当调用者**绕过 Properties 不变量直接调用** `execute_plan`（声明不满足不变量）时，实现 MAY 退到一个防御性兜底：在 accepted 中选与源采样率**绝对距离最近**者，并在等距时**偏好不升采样**（`≤ source`）的目标（区间则把源钳入 `[min, max]`；源采样率未知时选 `min(accepted)` / 区间下界以最小化无谓升采样）。此兜底是实现细节而非 normative 要求，独立实现可自选等价的 fail-loud 策略。把目标选择写入规范，避免其它实现选 `accepted[0]` 或 `max(accepted)` 导致同一输入跨实现得到不同质量的重采样结果。

> **当前实现说明**：标准层当前不重采样**流式裸帧**（流式引擎自行处理 wire 帧），因此上文"流式缺 `[audio]` 时会话建立报错"针对的是**未来**标准层流式重采样落地后的路径。当前的会话建立校验（`EngineBase.ensure_stream_format_supported`）做**三项** fail-closed：①**wire 采样率可达性**——`required_input_sample_rate`（若设）MUST 强等（**含 `accepted_sample_rates="any"` + `required` 的可构造组合**），否则 wire rate MUST 被 `accepted_sample_rates` 接受（非 `"any"` 时，按统一隶属判定——列表成员或区间内）；②**mono-only**——`audio_format.channels` MUST = `1`（与 [§ST 3.1](./streaming.md):"增量 wire 输入当前仅支持单声道"一致）；③**wire 编码**——当引擎声明 `wire_encodings`（具体列表）时拒绝列表外编码（`wire_encodings=None` 为 unconstrained，编码 fail-open，缺席语义见 [§AI 3.2](#audio-input)）。采样率拒绝是「标准层流式重采样」deferred 路径落地前的当前替代行为（届时该拒绝转为重采样）。批量 `transcribe` 路径的重采样与 `[audio]` 行为按本条全量生效。

### AI R8 重采样质量与许可证 {#ai-r8}

fallback MUST 抗混叠（FFT-based，MUST NOT 裸线性/抽取）；用了 fallback MUST 发 `resampled_with=fallback` diagnostic。许可证：SHOULD clean-room FFT；MUST NOT vendoring SoX/soxr(LGPL/GPL) 或 2016 前 libsamplerate；soxr 仅作 `[audio]` 依赖。

### AI R9 内存与大媒体 {#ai-r9}

`AudioBytes`/`AudioArray` = 装得下内存的形态；大媒体 SHOULD 用 `AudioPath`/`AudioUrl`；标准读文件/URL 给文件型引擎时 SHOULD 流式不全缓冲。

### AI R10 新增 Properties {#ai-r10}

`accepted_input`/`max_file_size`/`max_audio_duration`/`native_sample_rate`/`accepted_sample_rates`/`required_input_sample_rate`/`wire_encodings` MUST 落在 §C 的层级化模型内。关于 `supported_input_formats`（容器格式协商）：当前由 `accepted_input` + encoder 容器选择间接覆盖，后续可 additive 补充。`max_audio_duration` **强制点**：标准仅在输入**已解码为数组**（时长可测）时校验并 fail-loud；编码透传（file/bytes passthrough）MUST NOT 为测时长而强制全解码（见 R9），改由 `max_file_size` 作本地护栏 + 引擎自行兜底。

## 5. 示例 {#ai-5}

### 示例 A：本地数组 → OpenAI（只接受文件上传） {#ai-example-a}

引擎：`accepted_input={"encoded_file","encoded_bytes"}`，`max_file_size=26214400`（25 MB）。应用传入 `AudioArray(samples=my_array, sample_rate=16000)`。

1. 协商：矩阵 `AudioArray` × `encoded_file/bytes` → R4 encode。
2. 执行：`BytesIO`；float32→16-bit PCM LE（有损，发 diagnostic）；mono。
3. 预检：12 MB < 25 MB，通过。
4. 结果：WAV bytes 传给 OpenAI + `audio_conversion` diagnostic。

### 示例 B：本地文件 → Faster Whisper（只接受数组） {#ai-example-b}

引擎：`accepted_input={"array"}`，`self_resamples=true`，`accepted_sample_rates="any"`。应用传入 `AudioPath("/data/interview.mp3")`。

1. 协商：矩阵 `AudioPath` × `array` → decode（需 `[audio]`）。
2. 执行：解码 mp3→float32 数组，文件头读出 44100 Hz。
3. 重采样：`self_resamples=true` 且 `"any"` → 透传。引擎自行降至 16k。
4. 结果：float32 数组传给引擎 + decode diagnostic。

### 示例 C：AudioUrl → 只接受数组的引擎（当前 FAIL） {#ai-example-c}

引擎：`accepted_input={"array"}`。应用传入 `AudioUrl("https://example.com/audio.wav")`。

1. 协商：矩阵 `AudioUrl` × `array` → 当前: FAIL。
2. 结果：抛 `IncompatibleAudioInputError`，hint="请用 AudioPath 提供本地文件"。

### 示例 D：AudioUrl → ElevenLabs（接受 URL） {#ai-example-d}

引擎：`accepted_input={"encoded_file","encoded_bytes","fetchable_url"}`。应用传入 `AudioUrl("https://storage.example.com/audio.flac")`。

1. 协商：透传。R5.1 校验 HTTPS + 非私网 IP，通过。
2. 结果：URL 直接传给 ElevenLabs，零转换。

### 示例 E：24 kHz realtime 重采样 {#ai-example-e}

引擎：`required_input_sample_rate=24000`，`accepted_sample_rates=[24000]`，`self_resamples=false`。流式会话 `audio_format.sample_rate=16000`。

1. 16000 ∉ `[24000]` → 标准 MUST 重采样 16k→24k（R7）。
2. 检查 `[audio]` 已装；若未装，会话建立时报错（R7）。
3. 结果：24 kHz PCM 帧传给引擎 + `resampled_with` diagnostic。

> 当前实现：标准层尚未落地流式重采样（见 R7 之后的「当前实现说明」），这个会话今天在建立时被拒绝；以上步骤描述 R7 的 normative 目标行为，deferred 路径落地后生效。

## 6. 附注与理由 {#ai-6}

- **为何用判别联合而非字符串嗅探**：一个名为 `https%3A//...` 的本地文件、一个 base64 恰好以 `/` 开头的字符串，都会导致嗅探误判。显式类型标签消除所有歧义，对 IDE 类型提示也更友好。
- **为何裸 `str` 只映射 `AudioPath`**：最常见且最安全的语义是文件路径。如果允许裸 str 被推断为 URL，恶意输入可能触发 SSRF。URL/base64 强制显式类型是一道安全防线。
- **为何当前禁止标准自取 URL**：SSRF 是现阶段最不值得冒的风险。"接受 URL 就透传；不接受就报错"比安全实现一个 URL fetcher 简单得多。
- **为何用独立的 `AudioStorageUri` 变体而非放宽 `AudioUrl`**：两者安全模型根本不同。`AudioUrl` 是 HTTPS 可公开拉取的 URL，标准的 SSRF 校验器（HTTPS-only + 拒私网 IP）正是为它而设。provider 云存储 URI（`s3://`/`gs://`/…）则由**引擎用自己的云 SDK 凭证**解析——标准无法、也不应在无凭证下拉取它，对它跑 public-IP SSRF 校验既无意义又会硬拒掉整类合法云引擎（AWS Transcribe batch 强绑 S3 URI、Google STT v2 仅接受 `gs://`）。把它放进 `AudioUrl` 会迫使一个变体承载两套互斥的安全语义；独立变体让"标准侧无 SSRF 面、引擎侧凭证解析"这一事实在类型与协商矩阵中显式可见，且 scheme 白名单在构造期即 fail-loud。
- **为何 encoder 输出到 BytesIO**：临时文件有泄漏风险、在只读 FS 上失败、有 TOCTOU 竞态。BytesIO 在进程内完成全部操作。
- **为何 canonical = WAV/16-bit PCM LE**：最简单的无压缩容器 + 行业标准量化深度 + 主流 CPU 字节序 = 最大兼容性。
- **为何采样率放 Properties**：采样率是引擎的静态 I/O 边界，不随功能/模式改变。唯一例外 `self_resamples`（引擎特性）归 Capabilities。
- **为何 8 kHz 走 preset**：8 kHz 模型是完全不同的模型（训练数据、声学特征不同），不是"同一模型的低采样率版"。阿里/Google 均明确警告升采样掉精度。
- **重采样许可证**：soxr (LGPL) 不能 vendoring 进 Apache-2.0 核心。内置 FFT 实现（算法不可版权化）确保许可证干净。
- **为何 HTTP server 不预解码**：工具链 server 收到上传后 MUST 以 `AudioBytes`（multipart）/`AudioBase64`（JSON）形态喂入引擎自身的标准协商，MUST NOT 自行预解码/归一到 16 kHz。否则会破坏按引擎的采样率要求（R7，如 8 kHz 电话被静默升采样、24 kHz realtime 无法协商），也会让只接受 encoded/url 的云引擎无法被 server 暴露（违背 G.2.2"封装任何引擎"）。base64 仅作传输编码，由协商层解码。
