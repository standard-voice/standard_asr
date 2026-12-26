---
title: 请求参数
description: 如何选择每次转写的选项，以及引擎何时拒绝、忽略、截短或转换请求。
lang: zh-Hans
---

# 请求参数 — NORMATIVE {#runtime-parameters}

## 1. 哪些设置随请求传入 {#rt-1}

应用调用 `transcribe`、`transcribe_async` 或 `start_transcription` 时，用 `RuntimeParams` 选择本次转写的语言、时间戳、说话人分离和识别提示。一次请求可以同时使用标准字段和引擎专用参数。换引擎时，标准字段的含义不变，但新引擎未必支持。专用参数则需要换成新引擎发布的类型。

凭据、默认语言和处理不支持参数的全局策略属于[初始化配置](./init-config.md)。流式请求在[开启会话](./streaming.md#st-3)时提供参数，不能让后续音频块单独携带一份新参数。

## 2. 术语 {#rt-2}

`RuntimeParams` 是封闭的 Pydantic 模型（`extra="forbid"`、`frozen=True`）。引擎专用参数只能放入 `provider_params`。

`guidance` 指帮助引擎识别特定内容的提示。每种提示占用一个独立的字段（channel）。例如，`prompt` 提供上下文，`phrase_hints` 列出可能出现的词条。引擎是否支持某种提示由[能力树](./capabilities.md#requestable-paths)声明。支持表示引擎能使用提示，不保证输出含有指定的词。

`strict` 和 `best_effort` 是两种检查策略。前者通常拒绝不支持的请求，后者尽可能继续并报告哪些参数改变了。Python 的 `BaseConfig.strict` 默认为 `True`，设为 `False` 才使用 `best_effort`。具体规则和例外见 [RT R2](#rt-r2)。

## 3. 字段与能力 {#rt-3}

### 3.1 可移植的标准字段 {#rt-3-1}

下表前六项均可省略，默认值为 `None`。查询能力时在路径前加 `batch.` 或 `streaming.`，例如 `engine.supports("batch.guidance.prompt")`。

| 字段 | 非空值 | 对应能力 |
| --- | --- | --- |
| `language` | BCP-47 标签或 `"auto"`，见 [LANG R2](./language-selection.md#lang-r2) | `language.runtime_override` |
| `candidate_languages` | `list[str]`，只在自动检测时生效，见 [LANG R3](./language-selection.md#lang-r3) | `language.candidate_languages` |
| `word_timestamps` | `WordTimestampGranularity` 枚举，取值为 `word`、`segment` 或 `char`，见 [TR.3](./transcription-result.md#tr-3) | `word_timestamps` |
| `diarization` | `DiarizationRequest`，可直接传 `DIARIZE` | `diarization` |
| `prompt` | `str`，提供上下文 | `guidance.prompt` |
| `phrase_hints` | `list[str]`，提高词条被识别的可能性 | `guidance.phrase_hints` |
| `on_unsupported` | `"fail"`（默认）或 `"degrade_to_prompt"` | 引导策略，无对应能力 |

最后一项决定是否尝试把不支持的词条转换为提示文本。`"fail"` 表示不尝试转换。此时 `best_effort` 仍会丢弃不支持的选项并继续。具体过程见[提示转换](#guidance-fallback)。

`WireRuntimeParams` 在 HTTP 和 WebSocket 中传输这七个字段。时间戳用枚举值字符串表示，传布尔值会导致校验失败。

### 3.2 引擎专用参数 `provider_params` {#rt-3-2}

Python 中的 `provider_params` 默认为 `None`。要提供专用参数，应用传入该引擎发布的 Pydantic 模型实例（`extra="forbid"`）。类型匹配条件是 `type(provided) is engine.provider_params_type`。假设 B 的参数类型继承自 A，且多一个 `beam_size`。如果 A 接受 B 的实例，应用就无法知道 A 忽略了这个字段。[RT R3](#rt-r3) 要求这种错误立即可见。

提供专用参数的每个引擎 MUST 发布各自的具体类型。即使通过继承共享字段，也不能据此声明参数可通用。引擎 MUST NOT 把基类 `ProviderParams` 声明为参数类型，合规套件 SHOULD 将该声明报告为错误。`RuntimeParams` 在构造时拒绝基类实例和被转换成基类的映射。

专用参数的结构 MUST 通过 JSON Schema 发布，供其他语言的客户端读取。参考服务器通过 `GET /v1/params-schema/{model}` 提供该 schema，没有专用参数时返回 `{}`。当前服务器只供查询，转写请求不能携带 `provider_params`。自动生成的界面 MUST 将这些参数单独分组，默认折叠，并明确标注使用后将依赖哪个引擎。

当至少 N 个独立引擎提供语义等价的参数时，可通过次版本将其提升为标准字段。这个过程是单向的。当前协议没有给出 N 的数值。

### 3.3 识别提示 `guidance` {#rt-3-3}

请求直接使用 `params.prompt` 和 `params.phrase_hints`。能力树在 `<mode>.guidance.<channel>` 下分别声明 `supported` 和 `constraints`。批量和流式的限制可以不同。

例如，适配器可以把 Whisper 的 `initial_prompt`、OpenAI 的 `prompt` 或 Qwen 和火山的 `context` 对应到 `prompt`。ElevenLabs 的 `keyterms`、faster-whisper 的 `hotwords` 和腾讯或 FunASR 的热词对应到 `phrase_hints`。这些是字段含义的例子。某个适配器实际接受什么，以当前模式的能力声明为准。

#### 空值与空列表 {#guidance-empty}

`None` 表示没有请求该项。应用传 `phrase_hints=[]` 表示明确清空列表。空列表 MUST NOT 参与能力检查，标准层原样传递，不转换，也不报告不支持。即使引擎不支持词条，也可以收到 `[]`，效果等同未请求。

`prompt=""` 则请求使用空字符串。独立实现 MUST 像检查其他字符串一样检查它。支持时仍要检查 `max_tokens`，不支持时按 RT R2 处理。

#### 提示文本的长度 {#prompt-length}

标准层没有引擎的分词器。检查 `constraints.max_tokens` 时，先按空白分词，再为每个无空格书写系统的码点加一。例如，`人工智能` 含一个连续的非空白串和四个汉字，估算值为 5。`Q3 budget` 的估算值为 2。

额外计数的范围由 Unicode 的 Script 属性界定。包括汉字、平假名、片假名、谚文、泰文、老挝文、高棉文、缅甸文和彝文。必须覆盖这些文字的全部书写形式，包括半角片假名 U+FF66–FF9F、片假名音标扩展、Kana Supplement 和 Extended、NFD 分解后的谚文组合 Jamo U+1100–11FF 以及兼容 Jamo。只覆盖常用区块会漏计。

估算值不能低于上述计数。对于长拉丁词、网址或连续数字，标准层可能只计一个词，引擎的子词分词器却会产生多个 token。因此引擎作者声明 `max_tokens` 时 SHOULD 在实际硬上限以下预留余量。标准层交给引擎的提示按估算值计算，MUST NOT 超过声明上限。超出时 `strict` 抛出 `UnsupportedFeatureError`，`best_effort` 截短并报告。

截短后的 `prompt` MUST 是原文前缀，保留其中的换行、连续空格和转换时加入的换行。截断点 MUST NOT 落在基字符与其后组合标记组成的序列内部。判断标记用 Unicode 通用类别 `M*`，因为部分组合标记的规范组合类为 0。例如，泰文 U+0E01 后接 U+0E31 时要一起保留或一起去掉。

实现差异：Python 的 `runtime/gating.py` 用区间表估算，某些标点也会计数。按 Unicode 17.0 比对，该表漏掉缅甸文 U+116D0–116E3 和汉字范围 U+16FF2–16FF6、U+323B0–33479。使用这些字符且有硬上限的引擎应另行检查实际长度。

#### 词条限制 {#phrase-limits}

每个词条 MUST 至少含一个非空白字符。`RuntimeParams` 和 `WireRuntimeParams` 在构造时就拒绝 `[""]` 或 `["  "]`。这也避免把任意字符串都包含的空串误判为成功保留的词条。

`constraints.max_terms` 限制总条数，`max_chars_per_term` 和 `max_words_per_term` 限制每条的字符数和词数。Python 按码点计字符，按空白分词。超限时 `strict` 抛错。`best_effort` 在有相应限制时依次保留前几条、每条的前几个词和前几个字符，发出 `phrase_hints_truncated`。按词截短时会用单个空格连接保留的词。

实现差异：仅按字符截短可能留下纯空白。例如，`" x"` 限制为一个字符时，当前 Python 实现会交给引擎一个空格。应用可先去掉词条两端的空白，再检查长度。

#### 提示转换 {#guidance-fallback}

只有应用选择 `on_unsupported="degrade_to_prompt"`、引擎不支持非空 `phrase_hints` 且支持 `prompt`，才把词条写成一段带说明的文本。转换是单向的，每次转换 MUST 发出诊断。引擎支持词条但列表超限时，仍按词条限制处理。

Python 运行时将 `["Acme", "Q3"]` 写作 `Relevant terms: Acme, Q3.`。如果原来有非空提示，就另起一行追加。合并后仍检查提示长度，即使调用方只传了词条。若发生截短，`prompt_truncated` 会给出最终文本。追加的词条内容中仍含任一完整词条时，运行时报告 `guidance_degraded_to_prompt`。没有完整词条留下时，报告 `guidance_degrade_phrase_hints_dropped`。原提示里恰好出现相同的词不算保留下来的词条。

#### 扩展与流式支持 {#guidance-extension}

新提示字段通过向后兼容的次版本加入。实验名使用 `x_<vendor>_<channel>`，提升为标准字段时去掉前缀，参见 [RFC 6648](https://www.rfc-editor.org/rfc/rfc6648)。各字段没有独立版本号，名称不再复用。

引擎 MAY 在 `streaming.guidance` 下声明提示能力。`engine.supports("streaming.guidance.mutable_mid_stream")` 查询流式专有的标志节点，默认为 `supported=false`，表示会话期间锁定。`covers()` 会拒绝类声明为假、实例改为真的情况。当前协议只保留这个声明位置，没有规定 `update_guidance()` 方法，合规套件也不要求修改提示的运行时行为。

### 3.4 请求说话人分离 {#rt-3-4}

传入任一 `DiarizationRequest` 实例就请求说话人分离。该模型目前没有字段，使用 `frozen=True` 和 `extra="forbid"`。`DIARIZE = DiarizationRequest()` 是方便调用的常量。`RuntimeParams(diarization=DIARIZE)` 对应 `"diarization": {}`。省略键或传 `null` 都对应 `None`，表示未请求。这里没有类似 `phrase_hints=[]` 的第三种状态。

只检查 `<mode>.diarization`。不支持时，`strict` 抛出 `UnsupportedFeatureError`，`best_effort` 将字段置为 `None` 并报告 `unsupported_parameter_ignored`。`on_unsupported` 对说话人分离没有作用。未请求时仍可能收到说话人信息，见 [TR.5](./transcription-result.md#tr-5)。

目前引擎对说话人数的解释不一致，可能是确切人数、上限或提示。人数提示暂时放入 `provider_params`。将来可为请求模型增加可选字段，保留 `DiarizationRequest()` 和 `{}` 的含义。当前也未规定如何声明说话人归属的粒度。对象中出现 `num_speakers` 等未知键会导致校验失败，HTTP 返回 422。

WebSocket 的第一帧直接带 `audio_format` 和 `options`，没有 `type` 或 `start` 外层对象。

```json
{
  "audio_format": {"encoding": "pcm_s16le", "sample_rate": 16000},
  "options": {"diarization": {}}
}
```

返回的[转写事件](./streaming-events.md#st-4-1)可以带 `speaker`。以下为一个事件的主要字段。

```json
{
  "type": "final", "segment_id": "seg-3", "text": "I agree.",
  "speaker": "speaker_1", "start": 12.4, "end": 13.8
}
```

## 4. 处理规则 {#rt-4}

### RT R1 请求类型封闭 {#rt-r1}

`RuntimeParams` 拒绝未知字段（`extra="forbid"`）。引擎作者 MUST NOT 增加顶层字段。合规套件检查标准请求类型是否封闭。

### RT R2 不支持的标准字段 {#rt-r2}

对于当前模式不支持的标准字段，`strict` 抛出 `UnsupportedFeatureError`。`best_effort` 忽略该字段并给出结构化诊断，说明字段、原因和最终值。不支持某项时间戳粒度时，也不能擅自选另一种粒度。

候选语言有单独的[检查顺序与例外](./language-selection.md#lang-r3)。提示的长度限制和应用主动选择的转换见 [§3.3](#rt-3-3)。引擎专用参数的错误按 RT R3 处理。

### RT R3 引擎专用参数的错误 {#rt-r3}

`provider_params` 出现未知键、类型错误或越界值时，无论 `strict` 还是 `best_effort`，都 MUST 抛出 `InvalidProviderParamError`。先检查专用参数，再检查标准字段的能力，之后才解码音频。两类检查 MUST NOT 相互掩盖错误。

Python 调用方还需要区分构造和调用。构造专用模型或 `RuntimeParams` 时，Pydantic 可先抛出 `ValidationError`。此时请求尚未交给引擎。`EngineBase` 在参数检查时验证实例的确切类型，不会重新校验模型内每个值。用 `model_construct()` 或未经校验的复制绕过构造检查，就不能依赖调用时再发现越界值。协议版本或初始化配置错误也可能在请求参数检查前发生。

### RT R4 所有识别提示共用的规则 {#rt-r4}

每种提示 MUST 可选，只表达希望识别出的内容，由引擎尽力采用，不保证命中。每种提示都按能力协商，不得静默降级。只有调用方明确启用时才允许向 `prompt` 单向转换，且要报告诊断。

引擎收到未声明支持的提示时，按 RT R2 拒绝或报告忽略。应用读到不认识的能力键时可以忽略它。后者不意味着可以把未知字段传入封闭的请求模型。

### RT R5 流式参数的有效期 {#rt-r5}

`start_transcription` 锁定会话的 `RuntimeParams`，会话期间 MUST NOT 修改。保留的 `mutable_mid_stream` 例外见 [§3.3](#guidance-extension)。Python 模型的 `frozen=True` 禁止重新赋值，但并不冻结列表内容。调用方也不能在会话中向原列表追加元素。

### RT R6 预留的识别开关 {#rt-r6}

逐字转写、保留停顿或重复、标点、逆文本规范化（ITN）和粗话过滤计划用三态字段（`unset`、`on`、`off`）表示，并由能力控制。它们不属于 `guidance`，当前只能通过引擎专用参数提供。

### RT R7 批量转写的执行错误 {#rt-r7}

在 `transcribe` 或 `transcribe_async` 执行模型推理、网络调用或 SDK 操作时，发生引擎故障 MUST 抛出 `TranscriptionError`。用 `raise TranscriptionError(...) from exc` 把原始异常保存在 `__cause__`。服务器 MUST 映射到 5xx。流式转写用 [`engine_error` 事件](./streaming-sessions.md#st-6-2)报告相应故障。

`ConfigError`、`UnsupportedFeatureError`、`InvalidProviderParamError` 和 `AudioProcessingError` 用于调用方可修复的问题。另有两个明确的例外。缺少必需工件时的 `ArtifactUnavailableError` 和隐式获取失败时的 `ArtifactAcquisitionError`，即使由 `_transcribe` 内的加载器抛出，也 MUST 原样传播，MUST NOT 包装成 `TranscriptionError`。它们分别对应 `artifact_unavailable`、`artifact_acquisition_failed` 终态码，服务器返回已去除敏感信息的 503。详见 [AR.8](./artifact-lifecycle.md#ar-8)。

实现分工：使用 `EngineBase` 时，引擎作者负责在 `_transcribe` 中包装执行错误。模板把从这个钩子传出的 Pydantic `ValidationError` 转成 `TranscriptionError`，一般的 SDK 异常则可能直接传出。合规套件无法静态证明每个失败分支都已包装。

## 5. 示例 {#rt-5}

### 5.1 同时传入上下文和专用参数 {#rt-5-1}

下面假设引擎发布了 `MeetingParams`。换引擎时可以保留 `language` 和 `prompt`，专用的 `temperature` 要按新引擎的声明处理。

```python
from standard_asr import RuntimeParams
from standard_asr.engine import ProviderParams


class MeetingParams(ProviderParams):
    temperature: float = 0.0


request = RuntimeParams(
    language="en",
    prompt="The meeting covers the Q3 budget.",
    provider_params=MeetingParams(temperature=0.0),
)
```

### 5.2 传入词条 {#rt-5-2}

如果适配器把 `phrase_hints` 映射到 `keyterms`，它会分别收到两个词条。默认策略不会把它们合并为一段提示。

```python
from standard_asr import RuntimeParams

request = RuntimeParams(phrase_hints=["Acme", "Standard ASR"])
assert request.on_unsupported == "fail"
```

### 5.3 传入前文 {#rt-5-3}

提供一段连续的上文时使用 `prompt`。即使这句话不含空格，也不能按一个 token 计算。

```python
from standard_asr import RuntimeParams

request = RuntimeParams(prompt="前文提到了量子计算和超导材料的最新进展。")
```

### 5.4 切换引擎后误用旧类型 {#rt-5-4}

用运行时的参数检查函数可以单独验证 RT R3。新引擎只接受 `BasicParams`，旧引擎多一个参数。即便新引擎允许忽略不支持的标准字段，专用参数类型仍要精确匹配。

```python
from standard_asr import InvalidProviderParamError, RuntimeParams
from standard_asr.engine import Capabilities, ProviderParams
from standard_asr.runtime.gating import gate_params


class BasicParams(ProviderParams):
    temperature: float = 0.0


class ExtendedParams(BasicParams):
    beam_size: int = 5


request = RuntimeParams(provider_params=ExtendedParams())
try:
    gate_params(
        request,
        Capabilities(),
        "batch",
        strict=False,
        expected_provider_type=BasicParams,
    )
except InvalidProviderParamError:
    print("Pass BasicParams to this engine.")
```

合规检查 `check_provider_params_swap_safety` 用一个外部参数类型调用 `transcribe`，验证当前策略下是否拒绝它。合规引擎会在解码音频或调用模型前拒绝请求。未执行参数检查的引擎可能真的发起收费调用。运行探测前请阅读[命令行规范](./cli.md)。

## 6. 设计范围 {#rt-6}

早期设计让引擎继承 `BaseTranscribeOptions` 追加字段。当前协议改用固定的顶层字段，使开发者能从编辑器补全中看到所有标准选项，并能在切换引擎时发现专用参数用错。提示文本和词条的用途和限制不同，所以各有一个字段。

结果格式、粗话遮盖和实体脱敏属于输出处理。领域选择属于预设，已注册的词表资源 `bias_resource` 属于初始化配置。系统指令超出转写的范围。

目前上下文由 `prompt` 承载，词条权重由需要它的引擎通过 `provider_params` 提供。独立的 `context`、发音提示 `pronunciation_hints` 和负向词条 `negative_phrases` 尚未标准化。负向词条还需要先定义正负方向。音频样例若要纳入协议，应另行定义音频输入规则。
