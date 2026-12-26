---
title: 转写结果
description: 文本、分段、词、时间戳、声道、说话人和字幕的关系。
lang: zh-Hans
---

# 转写结果 — NORMATIVE {#transcription-result}

> **本节定义**：`transcribe` 和流式会话返回的转写结果的统一数据结构——顶层 `TranscriptionResult`、其子模型 `Segment` / `Word`、多通道与说话人分离的表示方式、以及格式渲染（SRT/VTT）的职责归属。
> **另见**：[§能力系统](./capabilities.md)（capability 决定 optional 字段是否被填充）、[§流式协议](./streaming.md)（`TranscriptionEvent` 与事件流中的 Segment/Word 共享）、[§Runtime 参数](./runtime-parameters.md)（`word_timestamps` 等参数如何影响结果）。
> **组织**：概述 → 术语 → 声明与参数 → 行为（规范）→ 示例 → 附注与理由。
> **取代**：idea_docs `spec/results.md`。

## TR.1 `TranscriptionResult`（恒定 schema） {#tr-1}
```
TranscriptionResult:
  text: str                              # 必填；完整转写
  detected_language: str | None          # BCP-47；auto 模式回传
  language_confidence: float | None      # 0-1
  duration: float | None                 # 秒
  segments: list[Segment] | None
  words: list[Word] | None               # 扁平词级（也可嵌 segment 内）
  channels: list[ChannelResult] | None   # 多通道分离（TR.4）
  diagnostics: list[Diagnostic]          # best_effort / 转换 / 降级 诊断
  extra: dict[str, JsonValue]            # 引擎特定/实验（含 provider 渲染格式）
```
- **返回类型恒定**：`response_format` 不把返回变字符串；多通道不把顶层换成 `transcripts[]`。
- **无 blanket `metadata`（与 Properties / Capabilities 同款决策）**：结果模型**不含**自由 `metadata: dict` 口袋——「标准化元信息」若无一个已定义的标准键，就只是又一条无 schema 的非结构化通道（§AI 3.2 / §C 3.3 砍掉 blanket metadata 的同一理由）。未来真正标准化的结果元信息按 additive-minor 以**具名字段**加入；引擎特定数据走 `extra`。
- **每个 wire 可见槽位 MUST 声明为 JSON 值空间**（`JsonValue`：null/bool/int/有限 float/str/其递归的 list 与 str-keyed dict）——`extra`、`Diagnostic.provided`/`effective`、以及任何 `x_*` 扩展值。声明为 `Any` 与 G5.2 的两层同构直接冲突：它准入**根本没有 JSON 表示**的 Python 对象（socket、numpy 数组、裸 `object()`），而 server 规范同时承诺 diagnostics 与非 error 的 `extra` **原样转发**——两条承诺不可能同时成立：这类值构造时一切正常，直到 wire 投影时失败，而那时**响应已经提交**。声明收紧后，失败落在引擎作者能处理的地方：构造期、点名字段。非有限 float （`NaN`/`Infinity`）**同样排除**：它们是 Python float 但不是 JSON，`json.dumps` 只在非标准模式下输出、符合规范的解析器会拒绝整份文档——准入它们就是把本类型要消灭的「构造得了、发不出去」重新引回来。真正需要任意进程内对象的引擎，把它留在自己的 session/engine 状态里；标准协议对象的全部契约就是两层都能表达它。（类型层不可达的残余——`model_construct`、构造后改写 `extra` dict——由传输层的**及早投影**兜底：REST 与 metadata 响应在返回前完成编码、WS 首帧 diagnostics 在自己的边界内投影，使失败落进 scrubbed 500 / scrubbed error frame 而非 ASGI 崩溃。）
- **对象键的键域在两层同构（normative）**：JSON object key **只能是 string**，故每个 wire 可见 JSON 槽位（`extra`、`Diagnostic.provided`/`effective`、递归至任意深度的嵌套 object）的键 MUST 在构造期就要求是**精确 `str`**，**任何**非字符串键 fail-loud，绝不 coerce。pydantic 的宽松 `dict[str, …]` 会把 `bytes` 键**静默转成 `str`**（且逐层递归），于是 Python 调用方能构造 `extra={b"x": 1}`——一个任何 JSON 文档都表达不了、只在 Python 层被准入的键；更严重的是 `{"x": 1, b"x": 2}` 会**塌缩**成单个 `"x"`（后者胜出），两个不同的 Python 键静默合一——正是 wire 可见槽位绝不能产生的 silent wrong result，也是「Python-only 键改写 wire 可见内容」对 G5.2 两层同构的直接违反。要求精确 `str`（连 `str` 子类也拒——恶意子类可覆写 `__eq__`/`__hash__` 使两个都序列化成 `"x"` 的键在输入映射里保持相异，从而在序列化时重新引入该冲突）。来自真实 wire 文档的 object 键恒为字符串，故该规则只会为「越过 wire 键域的 Python 调用方」触发（参考实现 `contract.results.require_json_string_keys`，经 `mode="before"` 校验器统一挂在每个 wire JSON 槽位上）。
- **null 规则（消歧）**：capability 声明「是否支持」；字段 `None`=**未请求/不适用**；`[]`=**请求但空**（如静音）。app 判「不支持」看 **capability**，不看字段 null。
- **段文本的拼接规则（normative）**：段的 `text` 带着这一段给转写增加的**每一个字符**，包括把它和前后两段连起来的空格与标点。构造 `text`、归约流式结果、显示文本时，标准层和每个应用都按列表顺序**直接串接**段文本：不加分隔符，不裁剪空白，也不合并连续的空白（字幕 cue 是显示格式，另见 TR.6）。
  - **相等式**：`segments` 是列表时，引擎 MUST 让 `text` 等于 `"".join(segment.text for segment in segments)`。
    - **`null` 与 `[]`**：`segments` 是 `null` 时，`text` 单独成立，不做检查。`segments` 是 `[]` 时，段文本串起来是 `""`，所以引擎 MUST 让 `text` 也是 `""`。有文字、没有分段的引擎用 `segments=null`。
    - **什么时候检查**：创建 `TranscriptionResult` 或 `ChannelResult` 对象时，pydantic 的校验器不检查这一点，不相等的对象照样能创建（理由见 TR.4「创建对象时拒绝，还是交付时披露」）。引擎的 `_transcribe` 返回结果后，`EngineBase.transcribe()` 先检查，再把结果交给应用；`transcribe_async()` 在线程里调用 `transcribe()`，所以同样检查。结果的顶层是一个视图，每个 `ChannelResult` 也各算一个视图（TR.4 说「两个视图」时，把全部通道合起来算一个），每个视图分别检查。
    - **不相等时交付什么**：`text` 和每段的 `text` 都照引擎返回的样子交付。交付时，标准层不在两者之间选择，也不改写其中任何一个。每有一个不相等的视图，结果的 `diagnostics` 里就多一条 `warning` 级 diagnostic，code 是 `text_segments_mismatch`。结果的 `diagnostics` 里已经有一条与它相等的 diagnostic 时，不再加第二条。一个引擎把请求转给另一个引擎、再原样交出那个引擎的结果时，就是这种情况：例如一个引擎按语言挑选另一个引擎，在自己的 `_transcribe` 里调用它的 `transcribe()`；那次调用已经附上 diagnostic，之后这个引擎自己的 `transcribe()`、参考服务器或 `standard-asr transcribe` 再检查时，都不会再加一条。相等指两条 diagnostic 属于同一个类，每个字段的值都相同，包括 `level`。创建时哪些字段是显式给出的，不影响相等，所以从参考服务器返回的 JSON 重新创建的 diagnostic 与原来的相等；`Diagnostic` 子类的实例，即使每个字段的值都相同，也不等于 `Diagnostic` 的实例。
    - **消息里有什么**：消息写明是哪个视图、`text` 和段文本串接结果第一个不同的码位下标（从 0 数起），以及两者的长度。消息不引用任何转写文字，因为转写可能很长，也可能是私密的。`segments == []` 而 `text` 不为空时，消息单独写，指出补救办法是 `segments=null`。
    - **不从 `EngineBase` 派生的引擎**：引擎实现了协议、却不是从 `EngineBase` 派生的，标准层不会自动替它做这项检查，所以它返回的结果可能带着这些 diagnostic，也可能没有：例如它交出的是某个 `EngineBase` 引擎的 `transcribe()` 返回的结果，或者它自己调用过下面这个函数，结果就已经带着。`finalize_result(result)` 对任何结果做同样的检查，只附上结果里还没有的 diagnostic，所以它返回的结果一定带着该有的 `text_segments_mismatch` diagnostic。它还在能补的时候补上引擎漏填的 `words`，并附上相应的 diagnostic（TR.4「交付时披露」）。`EngineBase.transcribe()` 自己也调用它，所以对 `transcribe()` 返回的结果再调用一次，什么也不改变。参考服务器的两个批量端点（`POST /v1/transcribe` 和 `POST /v1/transcribe:json`）和 `standard-asr transcribe` 命令对每个结果都调用它；其他调用方也可以这样做。
    - **合规套件**：`check_transcription_result` 把每个不相等的视图报成一个 error，code 是 `result_invariant:text_segments_mismatch`。所以同一个结果，应用拿到时只是多了 diagnostic（每个不相等的视图一条 warning），引擎作者在自己的测试里用它检查时，测试会失败。
  - **空格放在哪里由引擎决定**：空格可以放在前一段的末尾、后一段的开头，或者单独成为一段，但同一个空格只能出现一次。空字符串不增加任何字符；只含空白的段文本照原样计入。
  - **例子**（引号里是引擎送出的原文，空格照实写出）：

    | 情况 | 段文本 | `text` |
    | --- | --- | --- |
    | 英文 | `"Hello"`、`" world."` | `"Hello world."` |
    | 英文，空格在前一段 | `"Hello "`、`"world."` | `"Hello world."` |
    | 中文 | `"今天"`、`"天气"`、`"很好。"` | `"今天天气很好。"` |
    | 韩文 | `"오늘은"`、`" 날씨가"`、`" 좋아요."` | `"오늘은 날씨가 좋아요."` |
    | 中英混排，原文没有空格 | `"使用"`、`"OpenAI"`、`"模型。"` | `"使用OpenAI模型。"` |
    | 中英混排，原文有空格 | `"使用"`、`" OpenAI"`、`" 模型。"` | `"使用 OpenAI 模型。"` |
    | 标点 | `"Hello"`、`","`、`" world"`、`"!"` | `"Hello, world!"` |
    | 同一个词的几块 | `"trans"`、`"cription"` | `"transcription"` |

  - **为什么由引擎负责（理由）**：两段之间要不要空格，只有识别器知道。标准层手上只有两个字符串，没有这项信息。按文字系统去猜，会在中英混排、标点边界、韩文（词之间用空格）和泰文（词之间不用空格，短语之间用）上猜错，而且每一种编程语言的客户端都得带着同一张表。所以标准层不猜，也不改动引擎送来的任何字符。引擎先送 `"Hello"`、再送 `"world"`，每个应用都会显示 `"Helloworld"`：这是引擎的缺陷，标准层从这两个字符串看不出来。
  - **开头的空格照样保留**：Whisper 系列在英文等以空格分词的文字里，每段文本都以空格开头（中文、日文的段不带），所以 `text` 也以空格开头。标准层不去掉它；不想要这个空格的引擎，自己去掉第一段开头的空格。
  - **引擎要做什么**：被包装的识别器或 API 给出了段之间的空白，引擎就原样保留。它只给出不带空白的词或句子时，引擎按它的完整文字或排版规则构造段文本。最省事的做法是把空格放在**后一段的开头**：引擎看到下一块时再决定，词前面加空格，逗号前面不加，前一段不必等待。引擎决定不了某个边界时，就推迟这一段的 `final`，或者送出更大的一段。
  - **`words` 不在相等式之内**：把 `words` 拼起来不必等于 `text`。`Word` 是识别或计时的单位，有的系统的词形和显示文字不同，例如显示文字做过逆文本规范化（ITN，把 `"一二三"` 写成 `"123"`）。
  - **检查范围（诚实声明）**：相等式的检查只比较 `text` 和段文本的串接。没有任何检查能证明引擎没有漏掉空格，合规报告也不这样声称。
  - **多通道**：相等式分别适用于顶层和每个通道（见上面「什么时候检查」）。段的边界空白按**顶层列表的顺序**写：一段的前后邻居，是顶层列表里挨着它的段，不论来自哪个通道。每个通道的 `segments` 是顶层 `segments` 的子序列，值相同（TR.4），所以同一批段同时满足两条相等式。于是在以空格分词的文字里，通道的 `text` 可能以空格开头或结尾：空格放在后一段开头时，一个通道的第一段如果不是顶层的第一段，就以空格开头；空格放在前一段末尾时，一个通道的最后一段如果不是顶层的最后一段，就以空格结尾。这个空格是顶层转写里的边界，标准层和引擎都不去掉它。例子：通道 0 的说话人说 `"Hello"`、`" world."`，通道 1 的说话人在两者之间说 `" Yes."`；顶层 `text` 是 `"Hello Yes. world."`，通道 0 的是 `"Hello world."`，通道 1 的是 `" Yes."`。理由：顶层 `text` 和每个通道的 `text` 都是有人读的转写，不看 `channels` 的应用只读顶层 `text`（TR.4）。两种 `text` 用的是同一批段，所以空格放在哪一段，同时决定顶层的 `text` 和这一段所在通道的 `text`。边界若只按本通道写、空格放在后一段开头，在以空格分词的文字里，一个通道的第一段只要跟在别的通道的段后面，顶层 `text` 就会把两个词粘在一起。反过来，同一通道两段之间的空格若放在夹在它们中间的别的通道的段上，这个通道的 `text` 就会把两个词粘在一起。例如引擎把两个空格都放在通道 1 的段上，送出 `"Hello"`、`" Yes. "`、`"world."`：顶层 `text` 仍是 `"Hello Yes. world."`，通道 0 的 `text` 却是 `"Helloworld."`；顶层和每个通道的 `text` 都等于各自段文本的串接，所以标准层看不出这个缺陷，就像看不出漏掉的空格（见上面「检查范围」）。通道在一句话中间交错时，顶层 `text` 是按时间合并的原文，标点可能紧贴另一个通道的词；要分人阅读的应用读 `channels`。

## TR.2 `Segment` / `Word`（流批共享子模型） {#tr-2}
```
Segment: start:float|null  end:float|null  text:str
         words:list[Word]|None  speaker:str|None  channel:int|None
         avg_logprob/no_speech_prob/…:float|None  extra:dict
Word:    start:float  end:float  text:str
         probability:float|None  speaker:str|None  channel:int|None  extra:dict
```
- **时间单位 MUST = float 秒，原点 = 提交音频的第一个采样（音频时间 t=0）**，与 §ST 同一原点。**每通道内**（有测量值的段间）跨段单调；多通道时不同通道的段 `[start, end]` **允许重叠**（双声道同时说话），顶层**带 `start` 的** segments 按 `start` 稳定排序、`start` 相同时按 `channel` 排、仍相同时按 `speaker` 排（**最终 tie-break**；`None` 排在真实标签之前——单通道多说话人重叠段因此有确定顺序）；`start=null` 的段无时间位置，列表保持**阅读顺序**（列表顺序即阅读顺序，`text` 是段文本按列表顺序的直接串接，见 TR.1）。适配器把 ms / protobuf-duration / ticks 转入。
  > **排序是引擎义务，非构造期强制、合规套件亦不校验（明示，与 TR.4 不对称）**：该 `(start, channel, speaker)` 排序与每通道单调性是**引擎/适配器的义务**——既**不**在 `TranscriptionResult` 构造期强制，合规套件也**不**校验：`StreamReducer` 保留引擎宣告各段的顺序，从不按时间重排（流式引擎履行这项排序义务的方式，就是按时间顺序宣告各段）；引擎一旦不按时间顺序宣告，严格的 `(start, channel, speaker)` 校验（无论在构造期还是套件对 `session.result()` 输出）就会拒绝这个合法的归约结果。与 TR.4 的构造期强制（见下）不对称是有意的：TR.4 拒绝的是**不可表示的歧义形状**（无合法生产者），而违反 TR.2 排序的乱序 segments 是合法可表示的中间产物。渲染器在自身边界以同一 `(start, channel, speaker)` 键防御性重排——这是标准层唯一的安全网。
- `probability ∈ [0,1]`；若引擎给 logprob，**另立字段**，不与 probability 混。
- **`Segment` 时间可空（normative）**：`start`/`end` 为 **`float | null`**，`null` = 引擎**未测量**该时间——是数据，不是缺字段；合法形状仅三种：`(float, float)`（**measured**，`end >= start`）、`(float, null)`（**start_only**，有真实起点但无可用区间）、`(null, null)`（**unavailable**）；`(null, float)`（有终点无起点）**不可表示**，构造期拒绝。衍生只读属性 `Segment.timestamp_status ∈ {"measured","start_only","unavailable"}` 由值派生（**不存储**，因此永不与值矛盾）。流式归约器把引擎的测量**原样存入**（绝不伪造 `0.0`），任一保留段非 measured 时结果级另发 `segment_timestamps_unavailable` diagnostic 作聚合披露；**逐段真相就是可空值本身**——消费者（含标准 SRT/VTT 渲染器）MUST 读值判定，MUST NOT 嗅探 `0.0` 或依赖任何 `extra` 标记（历史上的保留键 `timestamp_placeholder` 已删除；`Segment.extra` 完全归引擎所有，标准不保留任何键）。`TranscriptionEvent` 的 `partial`/`final` 同样拒绝 `(null, float)` 形状（两层同一不变量）。标准渲染器的策略针对**不可渲染（unrenderable）段**、由调用者显式选择：一个段不可渲染，当且仅当其无 measured span，**或** measured span 在输出毫秒格上量化为零（`_to_millis(end) <= _to_millis(start)`——`T --> T` cue 被播放器静默丢弃，渲染成功字符串却无人看见文本）。`to_srt`/`to_vtt` 的 `on_unrenderable ∈ {"error", "omit", "collapse"}`（`"error"` 为默认，抛 `SubtitleRenderingError`（携 `.unrenderable`/`.total` 计数）；`"omit"` 仅渲染可渲染段；`"collapse"` 整文单 cue；未知值响亮拒绝——Literal 不在运行时强制）。渲染器 MUST NOT 自行加宽 span（如捏造 1 ms）——那是未经授权的时间伪造；可渲染性是**渲染器属性**（取决于输出量化格），与模型的 `timestamp_status`（报告测量了什么）语义分离——无声丢字、无声隐藏与无声伪造时间皆为 cardinal sin，默认必须响亮。
- **流批共享**：`TranscriptionEvent.segment/.words`（D10）MUST 用**同一** `Segment`/`Word`；流式专属字段（`stable_text` 等）加在**事件包装层**，不污染共享子模型。
- **`session.result() -> TranscriptionResult`**：流式会话可归约为最终结果（反映 `final`；late `closed` 重格式化可更新它）。结果的 `segments` 是已定稿的段，按 §5.2 的阅读顺序排列，`text` 按 TR.1 把它们直接串接。`words` 是各段 `words` 按同一顺序串接（TR.4）；每一段的 `words` 都是 `None` 时（包括一段也没有），`words` 才是 `None`。归约器看不到请求，所以这个 `None` 分不出「未请求」和「请求了但没有词」（如请求了词级时间戳的静音会话）。

## TR.3 时间戳粒度 {#tr-3}
`word_timestamps` 枚举 `word|segment|char`；char 级 reserve（additive）。

**声明语义（normative）**：`capabilities.<mode>.word_timestamps.granularities` 声明的是引擎**能诚实交付**哪些粒度的时间戳，**不是**上游 API 是否有同名开关。引擎 MUST 声明它能服务的**每一个**粒度——包括零成本恒真的那些。多数模型每次转写都恒带 per-segment `start`/`end`：此种引擎 MUST 声明 `segment`，即便上游没有独立的 "segment 模式" 参数；否则标准层会把最便宜、恒可满足的 `segment` 请求当作"不支持"硬拒（strict）或丢弃（best_effort），制造**假不兼容**。声明后映射 MUST 按粒度精确：仅 `word` 触发词级（forced-alignment）计算，`segment` 请求 MUST NOT 回填未请求的词级数据（`words=None`=未请求，§TR.1 null 规则）。（「不回填未请求数据」立场的唯一具名豁免是 always-on diarization，见 TR.5。）

## TR.4 多通道（恒定 shape，非顶层 `transcripts[]`） {#tr-4}
- 顶层 `text`/`segments`/`words` **始终是全通道、说话人/通道无关的完整转写**——多通道时是**按时间合并所有通道**（不是 channel-0-only；使「无视 channels」安全无损）。
- `channels: list[ChannelResult] | None`：`None`=未做通道分离（常态）；present=每 `ChannelResult{channel:int, text, segments, words}`，**每通道一条**。
- 顶层 `Segment/Word.channel` 可选，给单遍 app 看 provenance（纳入 Google `channelTag` / EL `channel_index`）。
- **不变量**：`channels` 不为 `None` 时，两个视图装的是同一批段。每个通道的 `segments` 是顶层 `segments` 的子序列：顶层里属于该通道的段，值相同、顺序不变；顶层每一段恰好属于一个通道。`words` 同理。顶层的顺序是 TR.2 的阅读顺序，段的边界空白也按这个顺序写，所以通道的 `text` 可能以空格开头或结尾（TR.1「多通道」）。这种对应是引擎义务（见本节末尾的「检查范围」）。**构造期强制**（不可表示的非法形状 MUST 在模型构造时被拒绝）：
  - `channels` 中任一通道携带 `segments`/`words` 而顶层对应字段为 `None` ——否则"无视 channels 安全无损"的承诺被静默打破（渲染器会把仅 channels 的结果坍缩成单条无时间 cue）。
  - `channels` 中 `channel` 索引**重复**——TR.4 语义是「每通道一条」，重复使顶层合并歧义、且按 channel 建字典的消费方静默丢一半数据。
- **创建对象时拒绝，还是交付时披露（判据）**：标准层在两个时候检查结果和事件。第一个时候是创建 `TranscriptionResult` 这类数据模型对象、pydantic 的校验器运行的那一刻：检查不通过，对象就创建不了。第二个时候是标准层把结果或事件交给应用之前，例如在 `EngineBase.transcribe()` 里，或者在流式会话转发事件时。每项检查放在哪个时候，按下面的判据决定，以后新增的检查也一样。
  - **创建对象时拒绝**：只拒绝同时满足两个条件的形状：遵守规范的引擎产不出它，而且标准层对它做不了任何有用的事。上面列出的两种形状属于这一类：某个通道带 `segments` 或 `words` 而顶层对应字段为 `None`；`channel` 索引重复。下一条说的补 `words` 管不到这两种形状：引擎在 `_transcribe` 里创建这样的结果对象时，pydantic 的校验器就报错，`EngineBase.transcribe()` 把这个错误转成 `TranscriptionError`。
  - **交付时披露**：对象能创建、结果仍然可用的不一致，在交给应用之前检查。结果照常交付，附一条 diagnostic 说明问题；合规套件把它报成失败。`EngineBase.transcribe()` 和 `finalize_result(result)`（TR.1「不从 `EngineBase` 派生的引擎」）在每个视图里分别处理下面两项。
    - **TR.1 的相等式**：`text` 和段文本都照引擎返回的样子交付，diagnostic 的 code 是 `text_segments_mismatch`（TR.1「不相等时交付什么」）。
    - **视图自己的 `words` 缺了**：视图自己的 `words` 指 `TranscriptionResult` 或 `ChannelResult` 本身的 `words` 字段，不是段里的 `words`。它是 `None`，这个视图却至少有一段的 `words` 是列表（`[]` 也算：它表示做过词级时间戳，只是没有词）。这时只读这个 `words` 的应用会漏掉段里的词，还会按 TR.1 的 null 规则把 `None` 当成没有请求词级时间戳。标准层能用段里的词补上，所以不在创建对象时拒绝这种结果。交付之前，标准层把这个视图各段的 `words` 按段的顺序串接起来，填进视图自己的 `words`（通道的例外见下），再附一条 `warning` 级 diagnostic，code 是 `flat_words_missing`。`words` 为 `None` 的段不贡献词，所以段里带的列表都是 `[]` 时，填进去的是 `[]`。每个视图只用自己的段来填。`segments` 是 `None` 或 `[]` 时没有可填的，也不附 diagnostic。
      - **只看在不在，不比较值**：视图自己的 `words` 已经是列表时（哪怕是 `[]`），照引擎给的样子交付，即使它和段里的词对不上。补的时候，标准层原样复制段里的词，不对这些词做任何检查。
      - **通道的例外**：顶层 `words` 是 `None` 时，通道不能带 `words`，这是「创建对象时拒绝」的第一种形状。所以只有顶层的 `words` 是列表（引擎给的，或者刚补上的）时，标准层才补通道的 `words`。顶层的 `words` 一直是 `None` 时，通道照引擎给的样子交付，也附一条 code 为 `flat_words_missing` 的 diagnostic，内容和纯检测函数 `missing_words_diagnostics()` 给出的那条相同，不写补过。这种情况只在引擎已经违反本节「不变量」时出现：通道的段如果就是顶层的段、值相同，顶层的段也会带着这些词，顶层就能补上。
      - **流式**：`session.result()` 用同一条规则填 `words`（TR.2），但不附 diagnostic：这个结果是归约器自己从事件拼出来的，`words` 本来就由它来填，引擎没有漏填什么。
      - **合规套件**：`check_transcription_result` 把这个问题报成 error，code 是 `result_invariant:flat_words_missing`。补过以后，数据里已经看不出 `words` 缺过，所以它把结果带着的每条 `flat_words_missing` diagnostic 报成一个 error，再用 `missing_words_diagnostics()` 检查数据，把数据里仍然缺 `words`、而结果没有带相应 diagnostic 的每个视图也报成一个 error（例如引擎作者直接记录了 `_transcribe` 返回的结果）。相同的两条 diagnostic 只报一次。TR.1 的相等式不需要这一步：`text` 和段文本照原样交付，数据里一直看得出不相等。
  - **判据不决定要不要检查**：它只决定一项检查放在哪个时候。TR.2 的排序和上面的视图对应都不检查。
  - **理由**：创建对象时就拒绝，应用拿不到结果，错误落在修不了引擎的应用开发者身上。diagnostic 随结果一起交付：应用照样能用这个结果；能修引擎的引擎作者，在自己的测试里和 `check_transcription_result` 的报告里都看得到这条 diagnostic。
  - **先例**：流式会话已经这样处理引擎的违规。事件流超出能力声明时，会话照常投递事件，并记一条 warning 级 diagnostic（流式 [§9](./streaming.md)）；其他违规默认抑制或修正，也记 diagnostic。`check_event_sequence` 重放录下的事件时，把这些违规报成 error。
- **通道的 `text`**：通道带 `segments` 时，它的 `text` 和顶层 `text` 的关系由 TR.1 的相等式和上面的子序列推出：通道的 `text` 就是顶层段文本中属于该通道的那些，按顺序串接起来。通道不带 `segments` 时，标准只承诺本节第一条：顶层 `text` 是所有通道的完整转写；通道的 `text` 怎样组成顶层 `text`，标准不规定。
- **嵌套项的 `channel`**：`channels` 某一项里的段或词带 `channel` 时，值是这一项的 `channel`，不是这一项在列表里的位置（本节只要求通道索引不重复）。多通道结果的顶层段是否都必须带 `channel`，留给路线图（#27）第 29 项。
- **顶层 `words` 与段里的 `words`**：顶层 `words` 列出引擎给出的每一个 `Word`，按段的顺序排列：先是第一段的词，然后是第二段的词，依此类推。`segments` 为 `None` 时没有段可以依照，`words` 的顺序就是引擎给出的阅读顺序；标准层不根据词的时间戳造出段，也不重排这些词。本节第一条说的「按时间合并」，对 `words` 来说以段为单位：两个通道的段在时间上重叠时，词仍按段分组，不按各自的时间交错（TR.2 给段排序，词跟着所在的段）。段里的 `words` 仍然可以不给（TR.1）。一段给了 `words`，它就是顶层 `words` 中属于这一段的词，值相同、顺序不变；所以每一段都给了 `words` 时，顶层 `words` 就是各段的 `words` 按段的顺序串接起来。只要有一段给了 `words`（`[]` 也算），引擎就 MUST 填顶层 `words`。引擎没填时，标准层在交付前附一条 diagnostic，能补的时候用段里的词补上（本节「交付时披露」）；它只看 `words` 是不是 `None`，不比较任何值。词属于哪一段由引擎决定，不靠时间戳判断：一个词可以跨过段的测量边界，段也可以没有时间。词的计时和段对不上的引擎只给顶层 `words`，段里不给。每个 `ChannelResult` 内部同理。「每一个 `Word`」指引擎给出的每一条 `Word` 记录，并不保证词级数据覆盖整个转写。
- **词的说话人**：同一个 `Word` 在各个视图里的值相同。`speaker` 为 `None` 的词按 TR.5 继承所在段的说话人，但顶层 `words` 不把继承来的值写进词里：标准层只从词合成段的说话人，不反过来给词填值。
- **检查范围（诚实声明）**：本节说的对应都是引擎义务，没有任何检查比较两个视图里的值。创建结果对象时，pydantic 的校验器在视图之间只检查「创建对象时拒绝」列出的两种形状，不比较值。交付之前，`EngineBase.transcribe()` 和 `finalize_result` 在每个视图里分别做两件事（「交付时披露」）：检查 TR.1 的相等式，不相等就附一条 diagnostic；视图自己的 `words` 缺了，就附一条 diagnostic，能补的时候用这个视图的段里的词补上。这两件事都不比较不同视图里的值。补 `words` 只看它是不是 `None`，所以视图自己的 `words` 和段里的 `words` 是否对应，没有任何检查。合规套件的 `check_transcription_result` 把这两种问题都报成 error；除此之外，它只对照能力声明检查一件事：能力声明不支持 diarization 时，结果里不能有 speaker 标签。`duration` 和 `detected_language` 只在顶层出现，`ChannelResult` 里没有，所以谈不上对应。把 `words` 拼起来也不必等于 `text`（TR.1）。

## TR.5 说话人（Speaker Diarization） {#tr-5}
说话人分离（"谁说了什么"）经 [§Runtime 参数 3.4](./runtime-parameters.md) 的 `diarization` marker 请求，能力声明于 `capabilities.<mode>.diarization`（[§能力系统 3.2](./capabilities.md)）。结果语义（normative）：

- **`Segment.speaker`（权威）+ `Word.speaker`（可选细化）。继承规则**：`Word.speaker` 为 `None` 时继承所在段的 `Segment.speaker`；非 `None` 时在词级**覆盖**段级值（混合说话人段的词级细化）。**不**加顶层 `speakers[]` roster（YAGNI，需要时 additive）。
- **`None` 语义（TR.1 重申）**：diarization **激活**时 `speaker=None` = "引擎无法判定该段/词的说话人"（显式的「不知道」）；未请求时 = 不适用。应用判「引擎是否支持/做了 diarization」MUST 看 capability，MUST NOT 看字段 null（TR.1 null 规则；always-on 豁免见下，使字段 null 判定更加不可靠）。
- **段级 speaker 合成（标准层，单一钉死规则）**：当 `Segment.speaker is None` 而其 `words` 携带非 `None` speaker 时，标准层合成段级 speaker。规则**唯一且钉死**：**按词数多数决；平手取并列 speaker 中最早出现（最低下标）的词的 speaker；`speaker=None` 的词不投票；无携带 speaker 的词则保持 `None`**。该合成以同一实现跑在两条路径上：batch 在 `EngineBase.transcribe` 的结果后处理（作用于顶层 `segments[]` **与**每个 `channels[i].segments`——TR.4 两视图必须一致），streaming 在标准归约器（`session.result()`）。适配器 MAY 自行预填 `Segment.speaker`（原生段级引擎如此）；标准层仅在段级为 `None` 时合成，且不论 diarization 是否被请求（always-on 数据同样受益）。钉死单一规则的理由：同一引擎+同一音频 MUST 经任何路径/实现得到相同的 `Segment.speaker`——两条相近规则（majority vs first）会静默分叉，破坏这项合成要保证的可移植性。
- **标签有效性（构造期强制）**：`speaker` 标签 MUST 非空、非纯空白、且无首尾空白——`Segment` / `Word` / `TranscriptionEvent` 构造期拒绝（`""` 是既非 `None` 又非真实标签的第三种未定义状态；`"A "` 与 `"A"` 是两个不同字串 = 两个不同说话人，一个适配器 off-by-one 即静默打破一致性；**拒绝而非归一化**，与 `phrase_hints` 词条的 fail-loud 立场同款）。`None` 合法。标准**不**规定标签格式（`"speaker_0"`、`"A"`、known-speaker 场景的真实姓名皆可）。
- **result 内一致性（适配器义务）**：同一结果内同一字串 = 同一说话人、不同说话人 = 不同字串。一致性范围横跨**所有**标签载体——顶层 `segments[]`、`words[]`、以及 `channels[]` 子结果：逐通道独立 diarize 的引擎（两个通道都把各自第一个说话人标 `"0"`）MUST 由适配器在组装前重标进同一个 result 级命名空间，否则同一字串静默指代两个人。非空性之外的一致性无法构造期强制，合规套件亦**不**校验——套件只提供下方「合规范围」条的负向 presence 交叉检查（`stream_exceeds_diarization` / `result_exceeds_diarization`：只比对「是否携带 speaker」与声明能力，**绝不**比对标签字串一致性）；一致性在无多说话人 fixtures 时不可验证，标准层不假装强制。与 TR.2 排序（同为引擎义务、构造期不强制、套件不校验，但渲染器在自身边界防御性重排兜底）不同，此项是**纯适配器义务**——连渲染器都不代为修复，没有任何标准层安全网。
- 标签跨会话**不**稳定、**不**关联身份、**不**跨引擎可比。
- **always-on 引擎的具名豁免（normative）**：声明 `always_on` 为 supported 的引擎 MAY 在 diarization **未被请求**时填充 `speaker`，这**不是**违规——它是对「未请求的数据 MUST NOT 回填」立场（TR.3 对 word timestamps 的禁令）的**有意、具名**豁免：架构上不可关闭的 joint 模型无法不产出 speaker，强制剥离 = 主动丢弃高价值数据 + 在静默方向（漏剥没人知道）留 bug 窗口。此类引擎 MAY 额外发一条 `info` diagnostic（`code="unrequested_speaker_labels"`）。想要无 speaker 标签的应用（隐私场景）在 always-on 引擎上无标准关闭手段，自行在客户端剥除。可关闭的引擎不享受此豁免（能关 MUST 关，[§能力系统 3.2](./capabilities.md)）。
- **channel vs speaker 正交**：`channel` 是**物理来源**（哪个麦克风/线路），`speaker` 是**逻辑身份**（谁在说话）；两者 MAY 同时存在。引擎特有的 diarization×多通道互斥是**请求时适配器门控**（strict 抛 `UnsupportedFeatureError`；best_effort 丢弃 diarization + diagnostic），**不是** `effective_capabilities` 收窄——effective 能力是实例级/配置期收窄，通道数是随音频到达的请求级属性，实例级机制表达不了「这条请求是立体声，所以 diarization 不可用」。
- **与 `word_timestamps` 的交互**：diarization 被请求时，`Segment.speaker` MUST 在可判定处填充（它是权威形状）；`Word.speaker` 仅当 `words` 本身被请求/填充时才可能出现（TR.3：`words=None`=未请求）。
- **合规范围（诚实声明）**：diarization 的**正向**行为（标签质量、真实归属、hint 是否被用）在没有多说话人 fixtures 时不可验证；合规套件只强制**负向**交叉检查——声明不支持却发出 speaker（streaming：`stream_exceeds_diarization`，会话运行时也用同一段代码检查，见流式 [§9](./streaming.md)；batch：`result_exceeds_diarization`，扫 `segments[]`/`words[]`/`channels[]` 全部载体，只有合规套件检查）。

## TR.6 SRT/VTT 等格式（核心渲染，非返回类型） {#tr-6}
- 禁 `response_format`→字符串。核心库提供 **`to_srt(result) -> str` / `to_vtt(result) -> str`**（基于恒定 `segments`），每个 compliant 引擎一键可得（**强于现状**：现状只有部分引擎给）。
- **cue 文本消毒（格式正确性，normative）**：渲染器 MUST 保证 cue payload 既不能伪造/破坏 cue 结构，也不能被静默丢弃。
  - **行终止符归一**：先把 `\r\n` 与裸 `\r` 归一为 `\n`，再折叠空行——裸 `\r` 在 WebVTT 与多数 SRT 解析器中均是行终止符，不归一则 `\r\r` 可绕过空行折叠伪造 cue。
  - **WebVTT 实体转义**：`to_vtt` MUST 按 W3C WebVTT cue-text 文法转义 `&`→`&amp;`、`<`→`&lt;`、`>`→`&gt;`（先 `&` 后 `<`/`>`，避免二次转义）。裸 `<` 会开启 cue-span tag、被浏览器 tokenizer 消费至下一个 `>`，使尖括号内文本（如引擎泄漏的 `<unk>`/`<|...|>` token、口述数学）在字幕中**静默消失**——正中「静默错误结果是头号大罪」。转义 `>` 同时使 payload 中的 `-->` 不再可能被读作 cue timing。
  - **SRT 不转义**：SRT 无字符引用机制，`to_srt` MUST NOT 套用实体转义（否则把字面 `&amp;`/`&lt;` 显示给用户）；`&` 与尖括号原样透传，下游若需中和标签应在渲染前对转写文本处理。
- **`segments` 缺失时的回退（normative，消除跨实现未定义行为）**：基于 §TR.1 null 规则——`segments is None`（未请求/不适用）且 `text` 非空 → 合成一条覆盖全文的 cue：`[0, duration]`。判据是**输出毫秒网格上的可见性**，不是「已知/未知」：仅当 `duration` 在该网格上量化为**正值**时才用它，否则（未知如手工构造的结果、`0`、或模型合法但亚毫秒的 `0.0005`——它作为 float 为正却格式化成 `00:00:00,000`）一律用固定 `[0, 3s]`。播放器静默丢零时长 cue，故回退 cue MUST 非零时长。`segments == []`（请求但空，如静音）→ 零 cue，绝不杜撰。标准归约器（`StreamReducer`/`session.result()`）产出的 `segments` **恒为列表**——空会话（静音、纯删除后无存活段）为 `[]` 而非 `null`：归约器执行了段生命周期，空是「已执行但为空」，`null` 的「未请求/不适用」语义与全文回退 cue 都不适用于它。其他语言 SDK MUST 采用同一回退以保「同结果同渲染」。
- **说话人渲染（opt-in，normative）**：`to_srt` / `to_vtt` 提供 keyword-only 参数 `include_speakers: bool = False`。默认 `False` 的理由是**文本纯净**（渲染器是结果的投影而非结果本身，调用方仍持有完整数据，`False` 不构成静默丢失；SRT 没有标准 speaker 语法，前缀会改变 cue 文本自身、污染下游文本处理）——**不是**向后兼容。`True` 时对 `speaker` 非 `None` 的段：
  - **SRT**：cue 文本加前缀 `"[<label>]: "`（字符串含尾随空格）。
  - **VTT**：把**整个**（可能多行的）已消毒 cue 正文包进 `<v <label>>` voice tag——per W3C WebVTT，无闭合标签的 `<v>` span 合法地延伸到 cue payload 结尾，故整体包裹对多行 cue 无歧义。
  - **注入顺序（normative）**：speaker 标记 MUST 在上文 cue 文本消毒（行终止符归一/实体转义）**之后**注入，否则 voice tag 自身会被转义。**标签自身 MUST 针对其注入上下文消毒**：内部换行折叠为空格（模型验证器拒绝首尾空白但**不**拒绝内部换行——标签不得伪造 cue 结构）；VTT 的 voice-tag annotation 上下文额外转义 `&`→`&amp;`、`<`→`&lt;`、`>`→`&gt;`（先 `&`；裸 `>` 会提前终止 tag，字符引用在 annotation 中合法）。
  - `speaker` 为 `None` 的段不加前缀/tag；空文本段即便带 speaker 仍被跳过（无 payload 即无 cue）。
- **cue 边缘的空白**：段文本带着边界空白（TR.1），而 cue 是显示格式，所以渲染器 MAY 裁剪每条 cue 首尾的空白。把几段放进同一条 cue 的渲染器，先把段文本直接串接，再裁剪。标准渲染器每段一条 cue，并裁剪首尾空白。有可见文字（空白以外的字符）的段里有不可渲染的段（TR.2），而调用方选了 `"collapse"` 时，渲染器改出一条整文 cue。cue 里放什么文字，只看 `text` 有没有可见文字，不拿它和段文本比较。分三种情况：
  - **`text` 有可见文字，等于段文本的串接**：结果遵守 TR.1。cue 用 `text`，里面有每一段的文字。
  - **`text` 有可见文字，不等于段文本的串接**：结果违反 TR.1 的相等式。cue 照原样用 `text`，可能缺少某些段的文字。
  - **`text` 为空或只含空白**：段里有可见文字，所以结果违反 TR.1 的相等式。cue 改用各段的文本，按列表顺序直接串接，不加分隔符；只含空白的段也算在内。
- provider 渲染的高保真格式仅作 **`result.extra["provider_formats"]["srt"]`** 透传，显式非可移植、非推荐路径。
- 据此 `response_format`/`additional_formats` 退出可移植 runtime 集（渲染是事后，非参数）。

## TR.7 演进规则 {#tr-7}
新结果字段 MUST optional + `None`/空默认；现有字段类型/名在 major 内冻结；`extra → 一等` 提升 additive。**实体/脱敏（GAP-27）等 niche 家族走扩展命名空间，MUST NOT 进顶层**——顶层只放普适字段（text/language/duration/segments/words + 可选 channel/speaker）。
