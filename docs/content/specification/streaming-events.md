---
title: 事件与稳定文本
description: 每次更新替换哪些文字，何时可以提前处理，以及如何检查字符边界和音频进度。
lang: zh-Hans
---

# 事件与稳定文本 — NORMATIVE {#streaming-events}

## 4. 事件模型 {#st-4}

实时字幕可以只维护每段的最新文本和[阅读顺序](./streaming-segments.md#replace-in-place)。需要提前翻译或处理指令时，再读本页的[稳定文本](#st-4-2)。音频已经处理到哪里，另看[时间游标](#st-4-4)。

### 4.1 事件类型 {#st-4-1}

会话依次交付 `TranscriptionEvent`。先读 `type`，再按类型解释其他字段。

| `type` | 发生了什么 |
| --- | --- |
| `partial` | 用当前完整文本更新一段。尚未稳定的部分可以改写 |
| `final` | 该段不再随新音频改变。仍要看 `finality` 和引擎的重分段能力 |
| `supersede` | 撤回 `old_ids`，让 `new_ids` 原位接替。新文字随后到达 |
| `progress` | 报告处理进度、心跳或重连，不修改段文本 |
| `done` | 会话正常结束，之后没有事件 |
| `error` | 出错。只有 `recoverable=true` 时才可能继续 |

前三种是内容事件（`is_content`）。`done` 和不可恢复的 `error` 是会话终态事件（`is_terminal`）。Python 的这两个属性不在事件的 JSON 字段中。参考服务器还会发送其他类型的[控制帧](./websocket.md)，它们不属于引擎的事件类型。

#### 字段 {#event-fields}

下表省略了共同的 `type` 字段。没有值的可选字段通常为 `None`（JSON `null`）。两个 ID 列表默认为 `[]`，`extra` 默认为 `{}`。

| 字段 | 值与适用范围 |
| --- | --- |
| `segment_id` | 字符串。`partial` 和 `final` 必填。没有对应段时可以为空 |
| `text` | 当前段的完整字符串。`partial` 和 `final` 必填，含[边界空白](./transcription-result.md#segment-join) |
| `stable_text` | 位于 `text` 开头的稳定文字，规则见 [§4.2](#st-4-2) |
| `finality` | `"final"`（默认）或 `"closed"`。只在 `final` 上有意义 |
| `words` | `Word` 列表，与[批量结果](./transcription-result.md#tr-2)共用词模型 |
| `speaker` | 段级说话人标签。词级标签有值时覆盖段标签。校验和继承见 [TR.5](./transcription-result.md#tr-5) |
| `start`、`end` | 段的起止时间，单位为秒。允许两者都未测量或只有起点 |
| `audio_processed_until` | 引擎已处理到的音频时间，单位为秒 |
| `old_ids`、`new_ids` | 字符串列表。用于 `supersede`，见 [§5.2](./streaming-segments.md#st-5-2) |
| `detected_language` | 检测到的 BCP-47 标签，不接受 `auto` |
| `code`、`recoverable`、`retriable_after` | 错误码字符串、是否可恢复的布尔值、建议重试前等待的秒数，见 [§6.2](./streaming-sessions.md#st-6-2) |
| `reconnect`、`gap_start`、`gap_end` | `progress` 是否报告重连，以及音频缺口的起止秒数，见 [§6.3](./streaming-sessions.md#st-6-3) |
| `extra` | 可传输的引擎专用数据，类型为 `dict[str, JsonValue]` |

`closed` 是 `finality="closed"` 的简写。它可以是该段第一次定稿，也可以是普通 `final` 后的最后一次重述。关闭的段 MUST NOT 再被替换。应用不要等待 `type="closed"`。

`detected_language` 的语义 MUST 在重连前后保持连续。会话保留最近一个非空值，终态事件没带语言时用这个值补上，见[§6.4](./streaming-sessions.md#st-6-4)。单独一次没有报告语言不会抹掉此前的检测结果。

Python 实现说明：用 `TranscriptionEvent.make_error("engine_error")` 创建的错误默认不可恢复。用 `model_validate` 验证普通字典也会把省略的 `recoverable` 补成 `False`。若直接传入 `collections.UserDict` 这类映射，当前实现可能留下 `None`，导致会话继续。适配器应使用构造方法或明确提供布尔值。

#### 哪些内容会发送给客户端 {#event-extra}

`extra` 遵守 [TR.1 的 JSON 值与键规则](./transcription-result.md#result-json)。各层对象的键都要是确切的字符串，数值必须有限。引擎可在其中附带原生信息，例如逐个 token 的置信度。可移植应用 MUST NOT 依赖其中的键。

非 `error` 事件的 `extra` MUST 原样传输。对所有 `error` 事件，参考服务器 MUST 在发送前把 `extra` 清空为 `{}`，包括引擎自行构造的错误。它保留 `code`、`recoverable`、`retriable_after`、`segment_id` 等结构化字段。只有 `extra` 受到这项保护，不能把秘密放在其他字段或诊断中。

标准层会把错误详情放在 `extra["detail"]`。从引擎异常生成 `engine_error` 时，生产事件的任务在仍能查看异常链时调用 `safe_exception_summary`，避免回显校验输入。摘要仍可能含有文件路径或上游主机名。服务器无法从字符串恢复异常链，不会重新分析内容。它只在操作日志记录确切的字符串或 `None`，用转义形式显示换行，其他类型的详情不输出。引擎作者要保证自定义详情适合写入日志。

### 4.2 稳定文本 `stable_text` {#st-4-2}

例如，同一段先后出现 `"I need tea"` 和 `"I need two"`，第一次的 `stable_text` 可以是 `"I need "`。第二次保留了包括尾部空格在内的整个前缀。要显示还可能变化的部分，只去掉这个前缀。

```python
from standard_asr import TranscriptionEvent

event = TranscriptionEvent.partial("a", "I need two", stable_text="I need ")
assert event.text is not None and event.stable_text is not None
assert event.text[len(event.stable_text) :] == "two"
```

Python 用一个 `TranscriptionEvent` 类型表示六种事件，所以两个字段的类型都是 `str | None`。只有 `partial` 和 `final` 保证这两个值都是字符串。处理任意事件时先检查 `type`。

#### 前缀的含义 {#stable-prefix}

`text` MUST 逐个 Unicode 码位以 `stable_text` 开头。不折叠大小写，不裁剪空白，也不做 Unicode 规范化。预组合的 `é` 和 `e` 加 U+0301 看起来相同，码位却不同。

- `partial` 默认给 `""`，表示没有任何前缀已经稳定。给出非空值需声明 `streaming.partial_stability`。
- `final` 的稳定文本总是整段文字，包含首尾空白，两种 `finality` 都一样。省略时默认为整段，显式给出不同的值会导致构造失败。
- 其他事件的 `stable_text` MUST 为 `null`。当前 Python 模型没有强制这条限制，适配器要自己保证。

构造 `partial` 和 `final` 时可以省略 `stable_text`，但不能显式传 `None`。经校验的事件和服务器发送的这两种事件都带着已计算好的字符串。

把文本拆成两部分时，客户端 MUST 恰好去掉稳定前缀的全部码位，保留其后的所有文字。也可以对两个字符串使用相同编码的码元或字节切片。客户端 MUST NOT 只数字素簇来决定切分位置。若引擎给出的前缀恰好在一个字素簇中间结束，按整簇数会多切或少切。Swift 可使用 `unicodeScalars`，不要直接用 `text.dropFirst(stable_text.count)`。

同一段后来的 `partial` 和普通 `final` 的 `text` MUST 仍以此前的稳定文本开头，`stable_text` MUST 只增不减。只有两种事件改变这项承诺。`supersede` 把旧段连同它的稳定文字一起撤回。`closed` MAY 对同一段的呈现形式做一次最终修订。

#### 适配器如何选择稳定范围 {#mark-stable}

适配器 MUST 保守地标记稳定文本。只有能保证不会改变的部分才能标为稳定。MUST NOT 把上游估计的稳定概率直接当成承诺。

无法保证当前 `partial` 的任何非空前缀时，适配器 MUST 给出 `stable_text=""`。如果所有 `partial` 都无法提供这种保证，引擎 MUST 声明不支持 `streaming.partial_stability`。某次更新没有稳定文字，并不影响其他更新提供稳定文字。

此前 `partial` 已经承诺的文字及其合法边界，下一次 `partial` 或普通 `final` MUST 保留。即使引擎在修改后半段时重做整段识别，稳定范围也 MUST 只增不减。

#### 字素簇边界 {#grapheme-boundaries}

读者眼中的一个字符可能由多个码位组成。例如，字母和重音符号、辅音和元音符号、由多个码位组成的表情符号，都可能形成一个扩展字素簇。边界由 [Unicode UAX #29](https://www.unicode.org/reports/tr29/) 定义。适配器 MUST 选取完整的字素簇，`stable_text` 的终点 MUST 是字素簇边界。按词确定边界通常就能做到。按模型 token 切分时，应先对整段文字分簇，必要时退到前一个边界。

标准层只检查组合字符序列和零宽连接符的一部分边界。空前缀通过检查。非空前缀要满足三项条件。

1. 下一个码位若存在，其 Unicode 通用类别不能是 `Mn`、`Mc` 或 `Me`，即不能是组合标记。
2. 下一个码位不能是 U+200C（零宽非连接符）或 U+200D（零宽连接符）。
3. 前缀自身不能以 U+200D 结尾。即使下一码位是普通字符，连接符也可能把两边连成一个字形。

前两项保护基字符及其后续组合标记和连接符组成的序列（Unicode 定义 D56）。第三项还检查刚好落在零宽连接符之后的切点。字符类别取自运行环境的 `unicodedata`。例如，Python 3.13 使用 Unicode 15.1，更新的组合标记可能尚未收录。

标准层 SHOULD 提供 `validate_stable_text(text, stable_text) -> bool` 检查前缀关系和上述边界条件。Python 的同名函数位于 `standard_asr.runtime.streaming`。会话检查每个 `partial` 自己的边界，以及先前稳定文本在后续 `partial` 和普通 `final` 中的边界。合规套件 MUST 在重放时执行这两项检查。`final` 自己的稳定文字填满整段，运行时不另查它的末尾。

此前的稳定前缀在新 `text` 中 MUST 仍以合法边界结束。例如，先把 `e` 标为稳定，再在它后面追加 U+0301，就改变了读者看见的字符。若下一个码位还可能属于这个字，应延后承诺。

#### 哪些违规不能自动发现 {#grapheme-gaps}

即使函数返回 `True`、会话没有 `stable_text_clamped`、`check_event_sequence` 和 `assert_stable_text_invariant` 都通过，适配器仍然 MUST 遵守完整的字素簇规则。下表的切点都位于一个字素簇内部，标准层却无法发现。

| 例子 | 会漏过的切点 | 下一个码位 |
| --- | --- | --- |
| 泰文 `ทำ`、`น้ำ` | SARA AM 之前 | U+0E33，字母 `Lo` |
| 老挝文 `ນຳ` | AM 之前 | U+0EB3，`Lo` |
| 天城文 `क्ष` | U+094D（virama）之后 | U+0937，`Lo` |
| 孟加拉文 `ক্ষ`、古吉拉特文 `ક્ષ`、奥里亚文 `କ୍ଷ`、泰卢固文 `క్ష`、马拉雅拉姆文 `ക്ഷ` | virama 之后 | 辅音，`Lo` |
| 高棉文 `ខ្ម`、缅甸文 `က္က`（ICU 78） | 叠写符号之后 | 辅音，`Lo` |
| 分解形式的韩文 `한`，即 U+1112 U+1161 U+11AB | 任意两个 jamo 之间 | 字母，`Lo` |
| 日本国旗 U+1F1EF U+1F1F5 | 两个区域指示符之间 | 符号，`So` |
| 带肤色的表情 U+1F44D U+1F3FD | 肤色修饰符之前 | 修饰符，`Sk` |
| 苏格兰旗等标签序列 | U+1F3F4 和 U+E0067 等标签字符之间 | 格式字符，`Cf` |
| 半角片假名 `ｶﾞ` | 浊音符 U+FF9E 之前 | 修饰字母，`Lm` |
| CR LF | U+000D 和 U+000A 之间 | 控制字符，`Cc` |

`น้ำ` 的声调符号 U+0E49 之前、天城文 virama 之前的切点则能查出。不能把一种文字的分簇规则直接用于另一种。例如，按 ICU 78 的切分，泰米尔文和卡纳达文对应合体写法的 virama 后面可以是字素簇边界。预组合的韩文音节 U+D55C 只有一个码位，本身无法再切开。

跨事件也有同样的限制。先给出稳定的 `ท`，下一次给出 `ทำ`，标准层会接受这次更新，尽管读者看到的稳定字符变了。泰语、老挝语和使用上述合体辅音的语言都可能在日常用词中遇到这类问题，例如泰语的 `ทำ`（做）、`น้ำ`（水）和 `คำ`（词）。使用天城文的印地语、马拉地语和尼泊尔语也受影响。韩语的分解字母和日语的半角浊音符则与引擎选用的写法有关。

只按段显示完整 `text` 的应用不受这个切点影响。同一段里，先追加 `ท` 再追加 `ำ` 也能得到 `ทำ`。若把稳定和未稳定两部分分开排版，字符可能破碎。语音合成、翻译、命令解析、搜索、逐段规范化或计算宽度时也可能拿到半个字符。

需要完整字符的客户端可先对 `text` 分簇。若前缀落在簇内，只把该簇之前的文字当作稳定。可使用 JavaScript 的 `Intl.Segmenter`、Swift 的 `Character`、Java 或 C++ 的 ICU `BreakIterator`、Rust 的 `unicode-segmentation` 或 Python 第三方 `regex` 的 `\X`。即使边界正确，最后一个词也可能还没说完。将来标准层加强字素簇检查，无须改变事件字段或引擎的义务。

#### 改写、回退与未定稿 {#stability-diagnostics}

会话先检查[段的状态](./streaming-segments.md#st-5-1)，再检查此前稳定的文字和已锁定的说话人。事件通过这些检查后，才会修正本次报告的稳定前缀。以下是默认行为。启用 `strict_lifecycle=True` 时，违规会使会话改以 `code="engine_error"` 的终态错误结束。

- `stable_text_rewritten`。同一段的 `partial` 或普通 `final` 不再保留此前的稳定前缀，或该前缀在新文字里没有通过标准层的边界检查时，标准层 MUST 抑制整个事件并报告。先稳定 `e` 再发 `e` 加 U+0301 就属于这种情况，即使第二次把 `stable_text` 设为空也一样。
- `stable_text_clamped`。完整文本仍符合承诺，只有 `partial` 自己的稳定范围缩短时，标准层 MUST 改用之前的稳定前缀投递，并报告修正。若新前缀切在不合法的位置，则退到最近一个通过检查的切点，不能短于此前已稳定的部分。这两种修正都保留当前 `text`。
- `stable_text_abandoned`。带稳定文本且未撤回的段 MUST 在 `done` 前到达 `final`，可直接以 `closed` 定稿。若仍未定稿，标准层不会替引擎生成 `final`。它在 `done` 时附一条 `warning`，列出这些段。合规套件判错。以终态 `error` 结束时不做这项检查。

使用 `model_copy(update=...)` 等方式绕过构造校验，还可能产生另外两种修正。`partial` 的稳定文本并非当前文本的前缀时，恢复此前的稳定前缀。`final` 的稳定文本并非整段文字时，改用整段，即使 `finality="closed"` 也一样。两者都报告 `stable_text_clamped`。

普通 `final` 被抑制后，段仍处于进行中。若没有后续合法的 `final` 或 `closed`，也没有 `supersede`，该段不会出现在 `session.result()` 中。正常结束时还会报告其中被遗弃的稳定文字。

#### 何时能改写定稿 {#finality-changes}

进入 `closed` 时，适配器 MAY 对稳定文字做一次后处理。应用 MUST 用新文本替换原文。关闭事件不与此前稳定的文字或说话人比较，合规检查 MUST NOT 因为合法的修订判错。适配器 MUST NOT 借此删换用户说过的词或根据指令改写内容。标准层无法判断修订是否改变了原意。

- 普通 `final` 之后，MUST NOT 再为同一段发 `partial` 或普通 `final`。随后的 `closed` MAY 修订标点、大小写、边界空白和数字写法，也可以修正说话人，但 MUST NOT 改变识别内容。逆文本规范化可以使文字更短，例如 `"twenty twenty"` 变成 `"2020"`。
- 声明不支持 `streaming.re_segments` 的引擎 MUST NOT 发送 `supersede`。此时普通 `final` 的文字只可能再被 `closed` 修订一次。
- 关闭后，MUST NOT 再为同一段发送 `partial` 或 `final`，也 MUST NOT 用 `supersede` 撤回它。这项保证不影响其他段。
- 如果 `streaming.finality_level.mode="closed"`，引擎 MUST 在 `done` 之前关闭所有已定稿且未撤回的段。直接从 `open` 到 `closed` 也满足要求。`mode="final"` 允许关闭，但不作保证。只有实际收到关闭事件，段才已关闭。

违反重分段或关闭声明时，会话默认继续投递 `supersede` 或 `done`，分别报告 `stream_exceeds_re_segments` 或 `finality_level_not_reached`。严格模式会改发终态 `engine_error`。合规重放中的检查见[§9](./streaming.md#streaming-violations)。

#### 哪些说话人标签会锁定 {#speaker-lock}

还没有稳定文本时，`partial` 的段级 `speaker` 是临时的。若先前的事件中已经有非空稳定文字，并且会话已接受过该段的非 `None` 标签，最后一个这样的标签就被锁定。之后同一段的 `partial` 和普通 `final` MUST NOT 把它改成另一标签，也 MUST NOT 退回到 `None`。

首次从 `None` 变成某个标签是允许的，即使文字已经稳定。上游会重新分配说话人时，适配器 SHOULD 在 `partial` 中先传 `speaker=None`，等归属确定再给出标签，通常可以等到 `final`。会话只跟踪事件的段级标签，词级归属由适配器保证。

如果改写或撤回了已锁定的标签，标准层 MUST 抑制整个事件并报告 `locked_speaker_rewritten`。直接填回旧标签可能继续显示错误的说话人。抑制 `partial` 后还可以用下一次更新显示文字，抑制普通 `final` 则可能使整个段从结果中消失。

为使段能定稿，适配器 MUST 选择合规的做法。可以在普通 `final` 中重述已锁定的标签，从一开始就推迟到定稿才首次赋值，或通过允许最终修正的 `closed` 事件一次定稿。撤回旧段时，标签随之失效。

#### 应用何时可以采取行动 {#stable-actions}

只做实时显示，可以忽略 `stable_text`，始终用当前完整文字刷新各段。需要提前处理时，按段记录已用过的前缀。引擎不支持中间稳定文字时，等到 `final` 就能一次得到整段。收到替换或关闭修订时，取消或重做相关工作，见[§7.2](./streaming.md#st-7-2)。

不同段可以同时进行，后面的段也可能先稳定。显示全文的应用 MUST 保持[§5.2 的阅读顺序](./streaming-segments.md#replace-in-place)，包括原位替换。只能追加的输出还要等待前面的段达到所需的确定程度。

如果不能容忍某段的任何变化，等 `closed`。引擎不保证关闭每一段时，可能要等到会话结束。若引擎承诺不重分段，应用也能接受最后一次格式或说话人修正，就可以在普通 `final` 后行动。需要整个会话的结果时，等 `done` 后读 `session.result()`。它只包含仍然保留的定稿段，`done` 不会把剩余 `partial` 自动定稿。

除[禁止依据临时说话人做不可逆操作](./streaming.md#st-7-2)外，协议不规定应用何时写入数据库、发送消息或调用工具。提早行动时要能处理结果后来改变的情况。稳定文字本身不能证明用户已说完或意图已确定。

### 4.3 更新时发送整段文本 {#st-4-3}

每个 `partial` 和 `final` 的 `text` 都 MUST 是这一段当前的完整文本。上游只提供新增内容时，适配器 MUST 先在内部累积，再送出完整版本。例如，同一段先收到 `"Good"`、再收到 `" morning"`，适配器依次发 `"Good"` 和 `"Good morning"`。若上游改写了较早的词，应用也只需用新版本覆盖旧版本。

### 4.4 音频时间游标与心跳 {#st-4-4}

每种事件都可以携带 `audio_processed_until`，表示实际处理到的音频时间。使用非负、有限的浮点秒数，原点和 [`Segment.start`](./transcription-result.md#segment-fields) 相同。游标 MUST 单调不减，重连窗口内保持原值。Python 会话发现回退时，默认报告 `audio_cursor_decreased` 并恢复此前的值。一个被抑制的事件不能推进游标。

`progress` 可以只报告进度，也可以作为心跳或重连通知。适配器 MAY 发心跳。只要仍在消费输入，静音也会保持管线活动，默认的 [`done_timeout`](./streaming-sessions.md#st-6-1) 无须靠心跳重置。

以下两种情况适配器 SHOULD 用 `progress` 说明引擎还在工作。

1. 上游本来就有活动信号时，SHOULD 转发进度并带上可用的真实游标。例如，收到确认、空识别结果或未匹配通知。
2. 仍在工作却长时间没有事件时，SHOULD 定期报告真实活动。例如，处理整段文件时进行长时间计算、输入暂停期间主动维持上游连接，或等待重连。

心跳 MUST NOT 携带虚构的 `audio_processed_until`。没有可靠游标就省略。标准层 MUST NOT 替适配器生成心跳。
