---
title: 转写结果
description: 如何保留段间空白、解释空值、合并多个声道、归属说话人和渲染字幕。
lang: zh-Hans
---

# 转写结果 — NORMATIVE {#transcription-result}

应用只需要完整转写时，读 `result.text`。要按时间显示内容，用 `segments`。要区分物理声道和说话人，分别看 [TR.4](#tr-4) 和 [TR.5](#tr-5)。输出字幕前先检查[哪些段有可用的时间区间](#tr-6)。

## TR.1 完整文本与分段 {#tr-1}

批量转写和流式会话的 `result()` 都返回 `TranscriptionResult`。即使分了声道，顶层仍是一个结果。请求参数不能用 `response_format` 把返回类型改成字符串。

### 字段与空值 {#result-fields}

| 字段 | 类型与含义 |
| --- | --- |
| `text` | 必填字符串。所有声道的完整转写，可以是空串 |
| `detected_language` | 检测出的 BCP-47 语言标签。`auto` 是请求指令，不能作为检测结果 |
| `language_confidence` | 语言检测的置信度，范围为 0 到 1 |
| `duration` | 音频时长，单位为秒，非负 |
| `segments` | 按阅读顺序排列的 `Segment` 列表 |
| `words` | 按段排列的全部 `Word` 记录，见 [TR.4](#result-words) |
| `channels` | 按声道分开的 `ChannelResult` 列表 |
| `diagnostics` | `Diagnostic` 列表，默认为 `[]`。记录转换、降级和其他非致命问题 |
| `extra` | 引擎专用或实验数据，默认为 `{}` |

除必填项和表中另有说明的字段外，默认值都是 `None`，在 JSON 中为 `null`。可选结果列表的 `None` 表示未请求或不适用。`[]` 表示做过这项处理但没有内容，例如静音时没有词。流式归约器无法从空事件序列判断调用方是否请求了词，见 [TR.2](#stream-result)。判断引擎是否支持某项功能，查[能力声明](./capabilities.md)，不能从空值推断。

`Diagnostic` 有机器可读的 `code`、解释问题的 `message` 和 `level`（默认 `info`，也可以是 `warning`）。`param`、`provided` 和 `effective` 可说明哪个参数从什么值变成了什么值。诊断里可能含有请求内容。

### 段与段之间的空白 {#segment-join}

只要 `segments` 是列表，引擎 MUST 使下面的等式成立。它分别适用于顶层和每个声道。

```python
result.text == "".join(segment.text for segment in result.segments)
```

`segments=[]` 时，引擎 MUST 返回 `text=""`。有文字但没有分段信息时用 `segments=None`，此时 `text` 独立成立。

每段的 `text` 要包含它对完整文本贡献的每个字符。标准层和应用都按列表顺序直接串接，不加分隔符，不裁剪空白，不合并连续空格。空字符串不增加字符，只有空白的段照样计入。渲染字幕时另有[显示规则](#cue-whitespace)。

| 各段的 `text` | 串接结果 |
| --- | --- |
| `"Hello"`、`" world."` 或 `"Hello "`、`"world."` | `"Hello world."` |
| `"今天"`、`"天气"`、`"很好。"` | `"今天天气很好。"` |
| `"오늘은"`、`" 날씨가"`、`" 좋아요."` | `"오늘은 날씨가 좋아요."` |
| `"使用"`、`"OpenAI"`、`"模型。"` | `"使用OpenAI模型。"` |
| `"使用"`、`" OpenAI"`、`" 模型。"` | `"使用 OpenAI 模型。"` |
| `"Hello"`、`","`、`" world"`、`"!"` | `"Hello, world!"` |
| `"trans"`、`"cription"` | `"transcription"` |

同一个空格只能出现一次。它可以在前一段末尾、后一段开头，或独占一段。原识别器给出了边界空白，就照原样保留。第一段开头的空白也计入完整文本。如果适配器要去掉前导空格，应在构造第一段时处理。

只拿到没有空白的词或句子时，适配器依据识别器的完整文本或排版规则构造各段。流式引擎可以等看到下一个词时才在它前面加空格，遇到逗号则不加。还无法判断时，可推迟发送 `final` 或一次发送更大的一段。仅凭文字系统推断空格会误判混排文本、韩文或泰文中的边界。

这个等式不适用于 `words`。计时单位的写法可能不同于显示文字，例如把“一二三”显示为“123”。即使等式成立也不能证明空格正确。引擎送出 `"Hello"` 和 `"world"` 并返回 `"Helloworld"`，检查无法发现缺少的空格。

### 文本与分段不一致时 {#text-mismatch}

构造 `TranscriptionResult` 和 `ChannelResult` 时不检查等式。交付时保留两份原文，每个不相等的视图各附一条 `warning` 级的 `text_segments_mismatch`。这里一个视图指顶层结果或单个声道结果。

诊断说明视图、两种文本的码位长度和第一个不同的码位下标（从 0 开始），不引用转写原文。若 `segments=[]` 却有文本，消息会特别说明无分段信息时应使用 `segments=null`。同一结果在多层引擎间传递时，已存在的相同诊断不再添加。相同要求类相同、每个字段值相同，包括 `level`，与构造时有没有显式给出默认值无关。由 JSON 还原的同类诊断可以相等，子类实例与基类实例不相等。

Python 的 `finalize_result(result)` 会检查等式并处理[缺失的词列表](#missing-words)。应使用它的返回值。`EngineBase.transcribe()` 在 `_transcribe` 返回后调用它，默认的 `transcribe_async()` 在线程中执行同一流程。直接实现协议的引擎可能没有做这项检查。`POST /v1/transcribe`、`POST /v1/transcribe:json` 和 `standard-asr transcribe` 都对结果调用该函数。应用也可以再次调用，已完成的检查不会重复报告。

合规套件的 `check_transcription_result` 对每个违反等式的视图报告一个 `result_invariant:text_segments_mismatch` 错误。应用仍能拿到转写，引擎作者则能在测试中发现问题。

### 可以传输的值 {#result-json}

每个能通过网络发送的值 MUST 在类型上限定为 JSON 可以表达的值。`extra`、`Diagnostic.provided`、`Diagnostic.effective` 和 `x_*` 扩展都受此限制。`JsonValue` 可以是 `null`、布尔值、整数、有限浮点数、字符串、这些值的列表或以字符串为键的对象。嵌套的每一层都遵守同样规则。`NaN`、无穷大、NumPy 数组、套接字和任意 Python 对象不能直接传入。只在进程内用到的对象应由引擎或会话自己保存。

所有对象的键 MUST 在构造时就是确切的 `str`，不能接受子类或把其他类型转换为字符串。例如，`{"x": 1, b"x": 2}` 经宽松转换会丢失一个值。覆写相等或哈希行为的 `str` 子类也可能让两个最终拼写相同的键共存。Python 在校验前用 `require_json_string_keys` 递归检查。

这样可以在构造阶段指出不能发送的字段。若使用 `model_construct` 或在构造后修改字典，仍可能绕过检查。参考服务器在返回 HTTP 转写和元数据前编码响应，在发送 WebSocket 初始诊断时也检查能否编码。失败时返回已移除敏感信息的 500 或错误帧。结果中不设自由填写的 `metadata` 字典。以后要标准化的元信息以具名可选字段加入。

## TR.2 段、词与音频时间 {#tr-2}

### 字段 {#segment-fields}

`Segment` 和 `Word` 都要求提供 `start`、`end` 和 `text`。两者还可以带 `speaker`、非负的 `channel` 索引以及引擎专用的 `extra`。段可带 `words`、`avg_logprob`、`no_speech_prob`、`temperature` 和 `compression_ratio`。词可带 `probability`（0 到 1）和 `logprob`。对数概率单独存放，不能当成概率。

时间 MUST 用浮点秒数表示。原点是所提交音频的第一个采样，包括流式会话。适配器负责转换毫秒、时钟计数或其他时长类型。时间非负，终点不能早于起点。词的起止时间都要有值。

段的起止字段可以显式传 `None`。`Segment.timestamp_status` 是从两者推导的只读属性，不另存储。

| `start` | `end` | `timestamp_status` |
| --- | --- | --- |
| 已测量 | 已测量 | `measured`，包括起止相等 |
| 已测量 | `None` | `start_only`，没有完整区间 |
| `None` | `None` | `unavailable` |

只有终点而没有起点的段无法构造，`partial` 和 `final` 事件也拒绝这种组合。消费者包括字幕渲染器 MUST 读实际值判断时间是否可用，MUST NOT 把 `0.0` 当成缺测或依赖 `extra` 中的标记。历史上的 `timestamp_placeholder` 已删除，标准不占用 `Segment.extra` 的键。

### 段的阅读顺序 {#segment-order}

同一声道内有测量值的段按时间单调排列。不同声道可以重叠。顶层列表中有起点的段按 `(start, channel, speaker)` 稳定排序。先按起点，起点相同时按声道，再按说话人。`None` 排在有值的项前面。完全相同时保留原顺序。没有起点的段没有可比较的时间位置，列表仍须反映阅读顺序。

排序和声道内的单调性由引擎保证。构造模型和合规检查都不重排或拒绝乱序段。流式引擎要按正确顺序声明段，归约器保留声明和替换给出的顺序。只有字幕渲染器在输出各条字幕前按上述排序键重新排列。

### 从事件得到结果 {#stream-result}

流式和批量 MUST 使用相同的 `Segment` 和 `Word` 模型。Python 的 `TranscriptionEvent` 直接携带段的 `text`、`start`、`end`、`speaker` 和 `words`，没有 `event.segment` 属性。`StreamReducer` 归约器用这些字段构造 `Segment`。`stable_text` 等流式信息留在事件上，事件的 `extra` 也不会自动成为段的 `extra`。

`session.result()` 只包含仍有效的定稿段，后到的 `closed` 可以更新排版。按[替换后的阅读顺序](./streaming-segments.md#st-5-2)串接段文本和各段的词。只要有一段提供了词列表，即使是 `[]`，结果也有词列表。所有段的 `words` 都为 `None` 或没有段时，结果的 `words` 为 `None`。归约器看不到请求，所以无法区分没有请求和请求后没有词的静音会话。

归约器总是返回 `segments` 列表。静音或所有段都已删除时是 `[]`。它保留引擎报告的时间，不用零补齐。只要保留的段中有一个不是 `measured`，结果就带一条汇总诊断 `segment_timestamps_unavailable`。

## TR.3 时间戳粒度 {#tr-3}

`word_timestamps` 的值为 `word`、`segment` 或 `char`。`char` 是为字符级时间戳保留的枚举值，当前没有另行定义字符结果模型。

引擎 MUST 在 `<mode>.word_timestamps.granularities` 中声明每一种能交付的粒度。即使上游没有单独的开关，只要每次都能给出段的起止时间，引擎就 MUST 声明 `segment`。漏掉它会使能满足的请求被拒绝或忽略。

适配器 MUST 按请求粒度调用模型。只有 `word` 请求触发词级对齐。请求 `segment` 时 MUST NOT 填充未请求的词级数据，此时 `words=None`。对未请求的数据，只有 [TR.5 的常开说话人分离](#always-on-labels)有明确例外。

## TR.4 多声道结果与词列表 {#tr-4}

### 顶层与各声道的对应关系 {#channel-views}

顶层 `text`、`segments`、`words` 是所有声道按时间合并的完整转写。只读顶层也能取得全部内容。没有按声道分离时 `channels=None`。分离时，每个声道有一条 `ChannelResult`，其中 `channel` 和 `text` 必填，`segments` 和 `words` 可选。`duration` 与 `detected_language` 只在顶层出现。

每个声道的段是顶层段列表中属于该声道的子序列，值相同、顺序不变。每个顶层段恰好属于一个声道。词也遵守相同规则。段或词带有 `channel` 时，值是声道的非负索引，可能与它在 `channels` 中的位置不同。顶层段和词的 `channel` 目前可省略。是否要求多声道的每个顶层段都注明声道，留给路线图 #27 第 29 项。

各段按顶层的相邻关系放置空格，还要保证每个声道单独串接时也能阅读。例如，按时间顺序收到下面三段。

```python
from standard_asr import ChannelResult, Segment, TranscriptionResult

a = Segment(channel=0, start=0.0, end=0.6, text="Hello")
b = Segment(channel=1, start=0.5, end=1.0, text=" Yes.")
c = Segment(channel=0, start=0.9, end=1.4, text=" world.")
result = TranscriptionResult(
    text="Hello Yes. world.",
    segments=[a, b, c],
    channels=[
        ChannelResult(channel=0, text="Hello world.", segments=[a, c]),
        ChannelResult(channel=1, text=" Yes.", segments=[b]),
    ],
)
```

声道 1 的开头空格是顶层边界的一部分。声道文本也可能以空格结尾，引擎和标准层都保留它。如果把两个空格都放到 `" Yes. "` 上，顶层文本不变，声道 0 却会读成 `"Helloworld."`。TR.1 的等式检查也找不到这个问题。

多人插话时，顶层的标点可能紧挨着另一个声道的词。要分开阅读，用 `channels`。没有分段信息时，顶层仍要包含所有声道的内容，协议不规定如何由各声道的 `text` 拼出顶层文本。

### 词的归属与排列 {#result-words}

顶层 `words` 列出引擎给出的每条 `Word` 记录。没有分段信息时沿用引擎提供的阅读顺序，标准层不据词的时间生成段。存在分段时，先列第一段的词，再列第二段的词，依此类推。即使不同声道的段在时间上重叠，也不把词按时间交错排列。

词属于哪一段由引擎决定。词可以跨过段的测量边界，段也可以没有时间。不能可靠对应时，只提供顶层词列表。能对应时，段里的词与顶层中属于该段的词值相同、顺序一致。每段都有词列表时，顶层列表就是顺序串接的结果。只要有一段给出 `words`，即使是 `[]`，引擎就 MUST 填写顶层 `words`。每个 `ChannelResult` 内部同理。

词列表可能只覆盖部分转写。词级说话人的继承规则不会改写词记录，见 [TR.5](#tr-5)。

### 构造时拒绝哪些结果 {#result-construction}

在两个视图之间，下列形状 MUST 在模型构造时拒绝。

- 某个声道的 `segments` 是列表，但顶层的 `segments` 为 `None`。对 `words` 也一样。空列表也算列表。
- 两个 `ChannelResult` 使用相同的 `channel` 索引。

这两种形状都不可能由合规引擎产生，标准层也无法无歧义地恢复。若在 `_transcribe` 中构造这样的对象，`EngineBase` 会将 Pydantic 校验错误转成 `TranscriptionError`，不会等到交付时再补词。

### 交付时怎样处理缺少的词 {#missing-words}

若结果仍然有用，交付时保留它并报告问题，合规套件则报告错误。这个判据决定已规定的检查在哪里进行，并不要求检查所有可能的不一致。除了 [TR.1 的文本等式](#text-mismatch)，`finalize_result` 和 `EngineBase.transcribe()` 在每个视图还检查一次词列表。

1. 视图自己的 `words` 已是列表时，原样保留。即使它是 `[]` 或与各段的词不符，也不比较或改写。
2. 视图自己的 `words` 为 `None`，且至少有一段提供词列表时，按段顺序复制这些词。跳过 `words=None` 的段。若所有提供的列表都为空，补成 `[]`。同时附一条 `warning` 级的 `flat_words_missing` 诊断。没有段或没有任何段提供列表时，无须处理。
3. 先处理顶层，再处理各声道。每个视图只用自己的段。若顶层 `words` 仍为 `None`，就不能为声道补列表，以免构成上节的非法形状。保留该声道的原值，附上 `missing_words_diagnostics()` 给出的诊断，不声称已补齐。出现这种情况说明两边段的内容已不一致。

这项补充只检查列表是否存在，不校验复制的词。流式归约器从事件生成词列表时原本就负责汇总，因此不会产生 `flat_words_missing` 诊断。

`check_transcription_result` 把结果中每条 `flat_words_missing` 诊断报告为 `result_invariant:flat_words_missing` 错误。即使数据已补齐，也能发现引擎的遗漏。它再用 `missing_words_diagnostics()` 查找仍然缺少列表的视图，报告尚未记录的问题。相同诊断只报告一次。文本不一致时两份原文仍在，只需重新比较。

构造、交付和合规检查都不比较不同视图的值，也不核对段内词与整个列表中的词是否相同。这些对应关系由引擎保证。流式事件违反能力声明时也采用[交付并报告的办法](./streaming.md#st-9)，其他违规可能导致修正或抑制事件。

## TR.5 说话人分离 {#tr-5}

`channel` 标识麦克风或线路，`speaker` 标识本次转写中说话的人。两者 MAY 同时出现。如果特定引擎对多声道输入无法分离说话人，适配器在收到该请求时处理。`strict` 抛出 `UnsupportedFeatureError`，`best_effort` 丢弃说话人分离请求并报告。输入声道数随请求变化，不能用实例级的 `effective_capabilities` 表达这个限制。

### 段与词的说话人 {#speaker-inheritance}

应用通过 [`diarization`](./runtime-parameters.md#rt-3-4) 请求说话人分离。请求生效后，凡能判定的段，`Segment.speaker` 都 MUST 填写。词列表只在请求并提供了词级数据时出现。`Word.speaker` 有值时覆盖段标签，为 `None` 时继承段标签。继承只影响解释，不把段标签写回词，也不另列顶层 `speakers` 名册。

判断是否支持或执行了说话人分离，应用 MUST 查当前模式的能力，结合请求是否生效和常开声明，MUST NOT 由字段是否为空推断。分离生效时，经过继承仍没有标签表示引擎无法判断。分离未启用时，空标签表示不适用。

适配器 MAY 直接给出段标签。没有段标签而段内的词带有标签时，标准层按以下规则推算。

1. 每个带标签的词投一票，没有标签的词不投票。
2. 取票数最多的标签。平票时取并列者中最早出现的标签，按词列表下标判断。
3. 无票时保留 `None`。段已有标签时不更改。

例如，词标签依次为 `B`、`None`、`A`、`A`、`B`，平票后选 `B`。相同引擎和音频经不同路径得到的 `Segment.speaker` MUST 一致。批量路径由 `EngineBase.transcribe()` 对顶层和各声道的段分别执行，流式路径由归约器执行。即使未请求分离也使用同一规则。单独调用 `finalize_result` 不执行这一步。

### 标签的有效范围 {#speaker-scope}

除 `None` 外，`speaker` 标签 MUST 至少含一个非空白字符，首尾不能有空白。`Segment`、`Word` 和 `TranscriptionEvent` 在构造时拒绝不合格的标签，不自动裁剪。格式不限，可以用 `"A"`、`"speaker_0"` 或已知姓名。

同一份结果的所有段、词和声道中，同一标签指同一人，不同的人使用不同标签。若引擎逐声道独立编号，适配器 MUST 在合并前统一编号。例如，两个声道都用 `"0"` 表示各自遇到的第一人，不能据此把两人当成一个人。标签不保证跨会话稳定，不能据此确认身份或跨引擎比较。流式重连后的处理见 [§6.3](./streaming-sessions.md#st-6-3)。

### 未请求时出现标签 {#always-on-labels}

通常引擎 MUST NOT 返回未请求的数据。对架构上无法关闭说话人分离的模型，[`diarization.always_on`](./capabilities.md#diarization-always-on) 是明确例外。声明支持这个特性的引擎 MAY 在未请求时返回标签，也 MAY 附加一条 `info` 级的 `unrequested_speaker_labels` 诊断。能关闭的引擎 MUST 在未请求时关闭。应用若有隐私要求，使用常开引擎时要自行移除各层标签，标准协议没有关闭它的参数。

### 合规检查能发现什么 {#speaker-compliance}

批量的 `check_transcription_result` 在未声明支持却返回标签时报告 `result_exceeds_diarization`。它会检查顶层和各声道的段、段内词和独立词列表。这是它对照批量能力做的唯一检查。流式会话和 `check_event_sequence` 对应的诊断为 `stream_exceeds_diarization`。

这些检查不能判定标签是否指对了人、跨声道是否一致、人数提示是否被采用。渲染器也不会修正标签。

## TR.6 渲染 SRT 和 WebVTT 字幕 {#tr-6}

`to_srt(result)` 和 `to_vtt(result)` 把转写结果渲染为字符串。两者都按段生成字幕条目（cue）。可移植请求中没有 `response_format` 或 `additional_formats`。引擎自己渲染的格式只能作为专用数据传递，例如 `result.extra["provider_formats"]["srt"]`。

### 哪些段能显示 {#renderable-segments}

跳过文本为空或只有空白的段，即使它带有说话人标签。其余段只有在起止时间都已测量，且转成毫秒后终点严格晚于起点时才能显示。Python 对两个时间分别用 `int(round(seconds * 1000))` 转换。`timestamp_status="measured"` 的段也可能在毫秒精度下变成零长度。播放器可能直接跳过它。渲染器 MUST NOT 擅自把区间延长一毫秒来弥补。

只要有一个带可见文字的段无法显示，关键字参数 `on_unrenderable` 就决定整个输出的处理方式。

| 值 | 行为 |
| --- | --- |
| `"error"`（默认） | 抛出 `SubtitleRenderingError`。`unrenderable` 是不能显示的段数，`total` 是有可见文字的段数 |
| `"omit"` | 只输出可显示的段，其他段的文字不会出现在文件中 |
| `"collapse"` | 输出一条全文字幕，舍弃分段时间和各段的说话人标记 |

未知策略一律拒绝，Python 抛出 `ValueError`。如果所有带可见文字的段都能显示，三种策略都按段输出。

### 没有分段时间时 {#whole-text-cue}

- `segments=None` 且 `text` 含可见文字时，生成一条全文字幕。没有可见文字时不生成条目。
- `segments=[]` 时生成零条，即使 `text` 有内容也不生成全文字幕。此时引擎已违反 TR.1。
- 有段但全部为空或只有空白时，也不生成条目。

全文字幕从 0 开始。只有 `duration` 量化为正毫秒数时才用它作为终点。否则用 3 秒，包括未知时长、零时长和 `0.0005` 秒量化为零的情况。全文字幕的时长 MUST 为正。其他语言的 SDK 也 MUST 采用同样的回退规则。

### 空白和全文字幕的内容 {#cue-whitespace}

字幕是显示格式，渲染器 MAY 裁剪每条字幕首尾的空白。合并多段时先直接串接，再裁剪。标准渲染器通常每段一条，裁剪首尾空白。

`"collapse"` 生效时，只要 `text` 含可见文字就用它。符合 TR.1 时它包含所有段的文字，违反等式时则可能少字，渲染器不比较两者。如果 `text` 为空或只有空白，就按原列表顺序直接串接每段的文本，包括只有空白的段。这时结果也已违反 TR.1。

### 正文与说话人标记 {#cue-escaping}

渲染器 MUST 防止正文伪造或破坏字幕结构，也不能让播放器把正文当成标记而丢字。先把 `\r\n` 和单独的 `\r` 统一成 `\n`，再折叠内部空行，防止 `\r\r` 提前结束条目。

WebVTT 正文 MUST 先把 `&` 转成 `&amp;`，再把 `<` 和 `>` 转成 `&lt;` 和 `&gt;`。这样 `<unk>` 等原文不会被当成标签吞掉，`-->` 也不会被读作时间分隔符。SRT 没有同样的字符引用机制，MUST NOT 做上述转义。下游播放器若会解释 SRT 中的标签，应用应在渲染前处理。

关键字参数 `include_speakers: bool = False` 默认省略说话人，避免修改字幕正文。启用后，只有带 `speaker` 的段才加标记。说话人标记 MUST 在处理正文之后插入。标签自身 MUST 按所在格式处理，内部换行改为空格。WebVTT 的标签也按上述顺序转义 `&`、`<`、`>`，防止标签中的 `>` 提前结束标记。

SRT 在正文前加 `[<label>]: `，冒号后留一个空格。WebVTT 在正文前加 `<v <label>>`，作用到这一条结束。多行正文共用一个语音标签，无须另加闭合标签。

```python
from standard_asr import Segment, TranscriptionResult, to_srt, to_vtt

part = Segment(start=1.4, end=3.125, text=" A < B", speaker="Lee")
result = TranscriptionResult(text=part.text, segments=[part])

assert "[Lee]: A < B" in to_srt(result, include_speakers=True)
assert "<v Lee>A &lt; B" in to_vtt(result, include_speakers=True)
```

## TR.7 演进规则 {#tr-7}

新增的结果字段 MUST 可选，默认值为 `None` 或空值。本条规定同一主版本内现有字段的名称和类型固定。[AR.1](./protocol-version.md#version-match) 允许主版本为 0 时在不同次版本间引入不兼容变化。当前两条没有说明这种例外能否用于更改已有结果字段。使用现有字段时不要假设不同的 `0.MINOR` 系列能够互通。将 `extra` 中的内容提升为标准字段时，以兼容的新增字段发布。实体识别、脱敏（GAP-27）等专门用途的数据放在扩展命名空间中，MUST NOT 直接加入顶层。顶层只放普遍适用的转写信息。
