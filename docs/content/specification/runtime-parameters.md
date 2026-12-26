---
title: 请求参数
description: 标准选项和引擎专用参数的校验、降级与失败方式。
lang: zh-Hans
---

# 请求参数 — NORMATIVE {#runtime-parameters}

> **本节定义**：应用在每次转写请求中可以传入哪些参数（可移植标准集 + 引擎特有逃生舱）、引擎如何校验和响应这些参数、以及 `guidance` 引导家族的共享契约与扩展机制。
> **另见**：[§能力系统](./capabilities.md)（`engine.supports()` 点查）、[§语言选择](./language-selection.md)（`language`/`candidate_languages` 解析）、[§流式协议](./streaming.md)（流式参数冻结）、[§Init Config](./init-config.md)（init/runtime 边界）。
> **组织**：概述 → 术语 → 声明与参数 → 行为（规范）→ 示例 → 附注与理由。
> **取代**：idea_docs `spec/options.md` 的子类化方案。

## 1. 概述（可移植性与灵活性的张力） {#rt-1}

"Runtime 参数"是应用在调用 `transcribe` 或 `start_transcription` 时、随每次请求传入的设置——比如语言、是否需要词级时间戳、或一段引导识别的提示文本。

不同引擎暴露的旋钮千差万别。如果标准允许引擎自由添加字段（旧方案：子类化 `BaseTranscribeOptions`），可移植性从根上被打破。但如果只暴露固定字段，又会扼杀高级功能。

Standard ASR 的解法是**双层设计**：封闭的**可移植标准集**（跨引擎验证过的标准字段，由 capability 门控）+ 受控的 **`provider_params`**（引擎特有的 typed 逃生舱，显式标注为锁定特定引擎）。在此之上，`guidance` 引导家族用**扁平字段 + 共享契约**统一不同引擎的引导能力。

## 2. 术语 {#rt-2}

| 术语 | 含义 |
|---|---|
| `RuntimeParams` | 每次请求的参数容器。**封闭的** pydantic 模型（`extra="forbid"`, `frozen=True`）。ASR 作者不得新增顶层字段。 |
| `provider_params` | `RuntimeParams` 中唯一的引擎特有槽位。typed pydantic 模型（`extra="forbid"`），承载不可移植旋钮。使用即锁定该引擎。 |
| `guidance` 家族 | 可移植标准集中"引导识别"的一组扁平字段。当前含 `prompt` 和 `phrase_hints`，共享一套行为契约。 |
| channel | `guidance` 家族中的单个字段。每个在能力树有节点 `capabilities.<mode>.guidance.<channel>`。 |
| strict / best_effort | 全局处理策略。strict：不支持的标准集参数抛 `UnsupportedFeatureError`。best_effort：忽略+返回结构化 diagnostic（哪个参数被忽略/为什么/最终值）。 |

## 3. 声明与参数 {#rt-3}

### 3.1 可移植标准集（当前世代） {#rt-3-1}

| 字段 | 类型 | 默认 | Capability 路径 | 含义 |
|---|---|---|---|---|
| `language` | `str \| None` | `None` | `<mode>.language.runtime_override` | 本次语言（BCP-47 / `"auto"`），覆盖 `default_language`。解析见 [§语言选择 R2](./language-selection.md)。 |
| `candidate_languages` | `list[str] \| None` | `None` | `<mode>.language.candidate_languages` | 候选语言列表（仅 `auto` 下有意义）。解析见 [§语言选择 R3](./language-selection.md)。 |
| `word_timestamps` | `WordTimestampGranularity \| None` | `None` | `<mode>.word_timestamps` | 词级时间戳。**枚举**（`word \| segment \| char`），非 bool。 |
| `diarization` | `DiarizationRequest \| None` | `None` | `<mode>.diarization` | 说话人分离（"谁说了什么"）。**presence = enable**：`DiarizationRequest` 是当前世代的**空 frozen marker**（`extra="forbid"`、无字段）；便利常量 `DIARIZE = DiarizationRequest()`。语义与 wire 映射见 §3.4；结果语义见 [§结果模型 TR.5](./transcription-result.md)。 |
| `prompt` | `str \| None` | `None` | `<mode>.guidance.prompt` | 自由文本软提示（§3.3）。 |
| `phrase_hints` | `list[str] \| None` | `None` | `<mode>.guidance.phrase_hints` | 词条 boost 集（§3.3）。 |
| `on_unsupported` | `Literal["fail", "degrade_to_prompt"]` | `"fail"` | （无——策略指令） | `guidance` 降级策略（§3.3 opt-in 降级）。**无 capability 路径**：它是控制*遇到不支持的 guidance channel 时是否降级*的策略字段，不被能力门控。`"fail"` = **不降级**（按 strict/best_effort 走标准门控：strict 抛错、best_effort 丢弃+diagnostic）——它**不**强制本次请求整体失败，最终行为由全局 strict/best_effort 决定；`"degrade_to_prompt"` = 单向降级 rich→prompt。它是 `RuntimeParams` 顶层字段且**随 wire 可移植集传输**（`WireRuntimeParams`）。 |

### 3.2 `provider_params` 逃生舱 {#rt-3-2}

| 字段 | 类型 | 说明 |
|---|---|---|
| `provider_params` | `<EngineParams> \| None` | 引擎发布的 typed pydantic 模型（`extra="forbid"`）。传错引擎的 params 模型 = 校验错误（swap 安全）。 |

**类型匹配是精确的（normative）**：swap 安全用**精确类型**核对（`type(provided) is <EngineParams>`），**不是** `isinstance`。`isinstance` 会静默接受 `<EngineParams>` 的**子类**——而同 vendor 引擎家族用继承复用参数模型是自然写法（`EngineBParams(EngineAParams)`），于是把 B 的 params 传给引擎 A 会通过，B 独有的旋钮被静默忽略（正是头号大罪）。因此**每个引擎 MUST 发布独立的终端 params 类型**；继承不是声明跨引擎兼容的通道。引擎 MUST NOT 把裸基类 `ProviderParams` 声明为其 `provider_params` 类型（裸基类无字段、对任何 params 都放行，使 swap 安全归零——合规套件 SHOULD 对此报 error）；调用方传裸基类实例（或被强转成裸基类的 mapping）在构造期即被 `RuntimeParams` 拒绝。

要点：错误**始终抛异常**（独立于 best_effort——代码契约，非能力协商）；schema MUST 作 **JSON Schema** 暴露（`GET .../params-schema`，可移植契约是 JSON Schema 非 Python 类）；auto-UI MUST 隔离标注"engine-specific：用了锁定 {engine}"并默认折叠；治理：≥N 独立引擎语义等价 → minor 版本提升为标准集（单向）。

### 3.3 `guidance` 引导家族 {#rt-3-3}

**扁平字段**直接在 `RuntimeParams` 上（`params.prompt`/`params.phrase_hints`），不嵌套子对象。对应 capability 在 `capabilities.<mode>.guidance.<channel>` 下。

**当前 channels:**

| Channel | 类型 | Capability 约束 | 映射 |
|---|---|---|---|
| `prompt` | `str \| None` | `{supported, max_tokens?}` | OpenAI `prompt` / Whisper `initial_prompt` / Qwen `context` / 火山 `context` |
| `phrase_hints` | `list[str] \| None` | `{supported, max_terms, max_chars_per_term, max_words_per_term}`（**per-mode**，batch/streaming 的约束可不同） | ElevenLabs `keyterms` / faster-whisper `hotwords` / Tencent/FunASR hotwords |

**共享契约**：每 channel = optional · best-effort · 非绑定 · **正极性** · capability 协商 · **永不静默降级**。

**`prompt.max_tokens` 计数（normative）**：标准层无引擎 tokenizer，故对 `max_tokens` 的强制用一个**保守的、脚本感知的近似**——空白分词数 **加上** 每个**无空格脚本**（CJK / 假名 / 谚文 / 泰文 …）码点各计 1——**不是**引擎的精确 token 数。纯空白词数会把无空格长提示（如下 §5.3 Qwen3 `context`→`prompt`）坍缩成 ~1 token，从而漏过它实际超出的 `max_tokens`；CJK 项消除该漏判。**「无空格脚本」按 Unicode Script 属性界定**（normative）：凡 Script 为 CJK 表意文字、假名（Hiragana/Katakana，**含**半角片假名 U+FF66–FF9F、片假名音标扩展、Kana Supplement/Extended）、谚文（Hangul，**含** NFD 分解出的组合 Jamo U+1100–11FF 与兼容 Jamo）、泰文/老挝文/高棉文/缅甸文、彝文的码点均计入——逐 block 取主干子集是不允许的（半角片假名、NFD 谚文等是真实书写形态而非长尾）。**保证的诚实范围**：该近似相对「空白分词 + 无空格脚本逐码点」的计数永不少计；但相对引擎真实的 **subword（BPE）tokenizer**，长拉丁词 / URL / 长数字串（我们计 1，BPE 可能计 6–17）**可能少计**，超预算的此类 prompt 可能溜过门控。因此作者声明 `max_tokens` 时 SHOULD 在引擎硬上限之下预留余量（headroom），而非贴线声明；标准对声明值 MUST NOT 超出（strict 抛错，best_effort 截断+diagnostic）。

**null 语义**：`None`=未请求；`[]`=请求但空（显式"无 hints"）；capability `supported=true`=引擎能 honor。

**`prompt` 截断契约（normative）**：当 best_effort 因超 `max_tokens` 而截断 `prompt` 时，结果 MUST 是原文的一个**前缀**（"丢弃尾部"），**保留原文空白**——不得把保留部分的换行/连续空白重排为单空格（多行提示保留其换行；降级路径用 `\n` 连接原 prompt 与框定 hints 的结构同样保留）。截断点 MUST NOT 落在**组合字符序列**（基码点 + 其后续组合标记，如泰文基辅音 U+0E01 与元音符 U+0E31）内部，以免留下基字符被切去标记的半成品字位（判定用 Unicode general category `M*`，而非 canonical combining class——后者对许多组合标记为 0）。

**`phrase_hints` 词条（normative）**：每个词条 MUST 非空且非纯空白（空/纯空白词条无 boost 语义，且会击穿降级存活判定——`"" ∈ 任意串` 恒真——使标准层误报降级成功）；`RuntimeParams` / wire 在构造期拒绝含空白词条的列表（用 `[]` 表达"无 hints"）。

**空哨兵的门控行为（normative）**：list channel 的 `[]`（请求但空）**MUST NOT 参与能力门控**——它不计为一次请求，不被门控、不降级、不报 unsupported diagnostic，标准层原样透传（引擎即便不支持该 channel 也只会收到 `[]`，等同未请求）。这是为了让"用户清空了一个多选框"与"用户没碰它"在不支持的引擎上行为一致（最小惊讶）。与之相对，str channel 的空串 `""`（`prompt=""`）**是一个真实值**，按非空 prompt 一样门控（不支持 channel：strict 抛错、best_effort 丢弃+diagnostic；支持则计入 `max_tokens`）——str 没有独立的"请求但空"哨兵，`""` 即"请求了一个空提示"，显式优于隐式。独立实现 MUST 遵循此归属，否则同一请求跨实现行为分叉。

**未知 channel 不对称**：引擎收到未声明 channel = fail-closed（strict raise / best_effort diagnostic）；app 收到未知 capability 键 = 容忍忽略。

**opt-in 降级**：`on_unsupported="degrade_to_prompt"` 启用单向降级（rich→prompt，框定文本）；默认 fail-closed（直接序列化短语进 prompt 掉精度，禁自动）；每次降级 MUST 发 diagnostic。

**明确不进 `guidance`**：verbatim/disfluency/标点/ITN → 标准三态 flag reserve（§4 R6）；profanity-mask/entity-redaction/格式化 → 结果/格式模型；系统指令 → 出 ASR 范围；domain → preset；`bias_resource`(注册词表) → Init Config。

**扩展**：新 channel = additive-minor；`x_<vendor>_<channel>` 实验 + 提升去前缀（RFC 6648）；无 per-channel version；channel 名不复用。

**流式**：guidance MAY 进 `capabilities.streaming.guidance.*`；中途可变性由 flag 节点 `capabilities.streaming.guidance.mutable_mid_stream`（`{ supported }`，§C 3.3）声明，经 `engine.supports("streaming.guidance.mutable_mid_stream")` 查询。该 flag **流式专有**（batch guidance 无此节点，单 shot 谈不上中途可变）。默认 `supported=false`=会话锁定（与 fail-closed 一致）；当前**保留**该声明位但不承诺 `update_guidance()` 方法——合规套件不要求任何运行时行为，`covers()` 的集合包含自动拒绝 `declared=false→effective=true` 放宽。

### 3.4 `diarization` 说话人分离请求（空 enable marker） {#rt-3-4}

`diarization: DiarizationRequest | None` 是可移植标准集字段，**presence = enable**：任何 `DiarizationRequest` 实例 = 请求说话人分离；`None` = 未请求。

- **当前空 frozen marker（normative）**：`DiarizationRequest` 是 `frozen=True`、`extra="forbid"` 的**无字段**模型——它的存在本身即请求。`num_speakers`（说话人数提示）与归属粒度声明**有意 defer**：hint 语义在引擎间不统一（exact / max / hint），且其能力宣告不可验证；将来以 additive 字段毕业进该模型（现有 `DiarizationRequest()` 与 wire `{}` 不受影响）。过渡期各引擎的 count hint 走 `provider_params`。便利常量 **`DIARIZE = DiarizationRequest()`**（平行于语言的保留字 `auto`），常见写法 `RuntimeParams(diarization=DIARIZE)`。
- **无 `[]`-analogue（与 `phrase_hints` 的三态不同）**：`None` = 未请求；任何实例（wire 上 `{}`）= 请求；**不存在**「请求但空」态。
- **门控**：feature 级，能力路径 `<mode>.diarization`（marker 无字段，故无子门控）。不支持时按 R2 走标准 strict/best_effort：strict 抛 `UnsupportedFeatureError`；best_effort 丢弃（置 `None`）+ `unsupported_parameter_ignored` diagnostic。**`on_unsupported` 不适用**：它只治理 `guidance` 家族的降级路径；diarization 没有降级目标（支持或不支持，无 rich→prompt 类比）。
- **三路 wire 映射（normative）**。`WireRuntimeParams` 随可移植集携带该字段：

| Wire JSON | Python 值 | 含义 |
|---|---|---|
| `"diarization": {}` | `DiarizationRequest()` | 请求说话人分离 |
| `"diarization": null` | `None` | 未请求 |
| 键缺席 | `None`（字段默认） | 未请求 |

对象内的未知键（如 `{"diarization": {"unknown": true}}`）→ 校验错误（`extra="forbid"`；server 映射 422）——marker 毕业出新字段前，wire 不接受任何内部键。WS 开启（config/handshake 帧，形如 server 规范 §4.1.1 的扁平首帧——无 `type`/`start` 信封，marker 位于 `options` 下）：`{"audio_format": {"encoding": "pcm_s16le", "sample_rate": 16000}, "options": {"diarization": {}}}`；事件随 [§流式协议 4.1](./streaming.md) 携带 `speaker`：`{"type": "final", "segment_id": "seg-3", "text": "I agree.", "speaker": "speaker_1", "start": 12.4, "end": 13.8}`。

## 4. 行为（规范） {#rt-4}

### RT R1 请求类型封闭 {#rt-r1}

`RuntimeParams` 是封闭类型（`extra="forbid"`）。ASR 作者 MUST NOT 新增顶层字段。合规测试强制。

### RT R2 strict / best_effort {#rt-r2}

不支持的标准集参数：strict 抛 `UnsupportedFeatureError`；best_effort 忽略+结构化 diagnostic。`provider_params` 错误不走此策略（R3）。

### RT R3 `provider_params` 错误模型 {#rt-r3}

未知键/类型错/越界 MUST 始终抛 `InvalidProviderParamError`，独立于 strict/best_effort。校验顺序：先 `provider_params`（快失败），再标准集门控；二者 MUST NOT 互相吞掉。

### RT R4 `guidance` 共享契约 {#rt-r4}

每 channel MUST 遵守：optional / best-effort / 非绑定 / 正极性 / capability 协商 / 永不静默降级。未知 channel 不对称（引擎 fail-closed / app 容忍）。降级 opt-in+单向+diagnostic。

### RT R5 流式参数冻结 {#rt-r5}

流式会话中 `RuntimeParams` 在 `start_transcription` 时锁定，MUST NOT 中途修改（`mutable_mid_stream` 除外，见 §3.3）。

### RT R6 识别行为三态 flag（当前占位） {#rt-r6}

verbatim/disfluency/punctuation/ITN/profanity-filter 未来作标准三态（`unset | on | off`，capability 门控），不进 `guidance`。当前先走 `provider_params`。

### RT R7 批量运行时失败错误契约 {#rt-r7}

`transcribe` / `transcribe_async` 在引擎执行期（模型推理、网络调用、SDK）发生失败时 MUST 抛 `TranscriptionError`，并以 `raise TranscriptionError(...) from exc` 保留原始异常为 `__cause__`——使应用得以**跨引擎**用单一类型捕获运行时失败，而非各引擎各抛其原生异常（`RuntimeError` / SDK 异常 / `requests.HTTPError`…）。这是流式 [§6.2](./streaming.md) `error` 事件 `engine_error` 码的批量对应物：流式把引擎逃逸异常包装为 `engine_error` 事件，批量把它包装为 `TranscriptionError`。它表示**引擎/运行时故障**，与调用方可修的错误（`ConfigError` / `UnsupportedFeatureError` / `InvalidProviderParamError` / `AudioProcessingError`）属不同故障域，server MUST 映射为 5xx（而非 4xx）。约束作用于引擎模板钩子 `_transcribe`（`EngineBase` 为批量管线提供包装位点）；合规套件无法静态核验引擎是否包装，故本契约由规范 + 模板 + 文档约束，不进运行时强制门控。

**工件错误豁免（normative）。** `ArtifactUnavailableError` 与 `ArtifactAcquisitionError` 是 R7 包装的**显式例外**：它们描述识别前的可用性状态（必需推理工件不可用 / 允许的隐式获取失败），即便从 `_transcribe` 内的原生加载器抛出也 MUST 原样传播、MUST NOT 包成 `TranscriptionError`——应用得以把「pull 或完成外部动作可修」与一般引擎故障区分开。其余引擎执行期失败保持 R7 映射。流式侧同构：两者映射为专用终态码 `artifact_unavailable` / `artifact_acquisition_failed`（[§流式 6.2](./streaming.md)）而非 `engine_error`；server 对两者映射 scrubbed 503（server-api.md §3.7）。契约细节见 [§推理工件生命周期 AR.8](./artifact-lifecycle.md)。

### 5.1 OpenAI：prompt + temperature {#rt-5-1}

```python
result = engine.transcribe(
    audio,
    params=RuntimeParams(
        language="en",
        prompt="This is a meeting about the Q3 budget review.",
        provider_params=OpenAIParams(temperature=0.0),  # 引擎特有
    ),
)
```

`prompt` → 标准集（可移植）；`temperature` → `provider_params`（不可移植，换引擎会被捕获）。

### 5.2 ElevenLabs：keyterms → phrase_hints {#rt-5-2}

```python
result = engine.transcribe(
    audio,
    params=RuntimeParams(
        phrase_hints=["Anthropic", "Claude", "Standard ASR"],
    ),
)
# 适配器内部：phrase_hints → ElevenLabs keyterms
```

### 5.3 Qwen3：context → prompt {#rt-5-3}

```python
result = engine.transcribe(
    audio,
    params=RuntimeParams(
        prompt="前文提到了量子计算和超导材料的最新进展。",
    ),
)
# 适配器内部：prompt → Qwen3 context
```

### 5.4 provider_params swap 安全 {#rt-5-4}

```python
# 从引擎 A 切到 B，忘了改 provider_params：
result = engine_b.transcribe(
    audio,
    params=RuntimeParams(
        provider_params=EngineAParams(beam_size=5),  # 类型错！
    ),
)
# → 立即抛 InvalidProviderParamError，不静默忽略
# （精确类型核对：即便 EngineAParams 恰是 EngineBParams 的父/子类，也照样抛——
#   继承不豁免 swap 安全，否则 A 独有旋钮会被引擎 B 静默忽略。）
```

合规套件提供 swap 安全探针 `check_provider_params_swap_safety`：以一个**外来** `provider_params` 子类（私有于套件、永不与引擎声明类型重合）调 `transcribe`，断言无论 strict / best_effort 都抛 `InvalidProviderParamError`。因 R3 规定 `provider_params` 先于音频解码校验（快失败），对合规引擎，该探针在触达模型前即返回，**无计费副作用**；它抓的正是绕过 `EngineBase` 模板又忘了校验的引擎，而那样的引擎可能在探针上真的跑起模型或发出收费调用（见 cli.md「Probe honesty」）。

## 6. 附注与理由 {#rt-6}

- **为何拆 prompt 为 prompt + phrase_hints**：Whisper `initial_prompt`(free-text) ≠ ElevenLabs `keyterms`(phrase boost)。单一 `prompt` 字段让同样的值在不同引擎上做不同的事——假可移植。拆开后语义精确，capability 和 constraints 分别门控。
- **为何 provider_params always-raise**：best_effort 为能力协商设计；`provider_params` 错误是代码 bug（如忘了改 params 就换引擎）。对 bug 快失败，不静默继续。
- **为何扁平字段而非子对象**：子对象增嵌套无新信息；typed-item list 有 oneof null 歧义+丢可发现性。扁平最简——IDE 补全即可发现 channel。
- **路由出 guidance 的理由**：识别行为开关有确定可检验效果（开/关），不是建议性引导；格式化/脱敏是输出后处理；系统指令会让 namespace 退化为指令垃圾桶。
- **reserve 候选**：`context` 独立 channel（当前并入 prompt）；`phrase_hints` 权重（先 provider_params）；`pronunciation_hints`；`negative_phrases`（须先加 polarity 轴）；音频载荷类（音频示例/few-shot → 独立家族）。
