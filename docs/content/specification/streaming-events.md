---
title: 事件与稳定文本
description: 事件字段、稳定文本的边界、心跳及音频时间。
lang: zh-Hans
---

# 事件与稳定文本 — NORMATIVE {#streaming-events}

## 4. 事件模型 {#st-4}

### 4.1 事件类型 {#st-4-1}

每个事件是一个 `TranscriptionEvent`，包含以下字段：

| 字段 | 类型 | 说明 |
|---|---|---|
| `type` | `"partial" \| "final" \| "supersede" \| "progress" \| "done" \| "error"` | 事件类型 |
| `segment_id` | `str \| None` | 所属段的稳定 id（`done` 和部分 `error`/`progress` 可为 `None`） |
| `text` | `str \| None` | 该段的当前完整文本，包括把它和前后段连起来的空格与标点（[§TR.1](./transcription-result.md) 拼接规则）（`partial`/`final` 必有） |
| `stable_text` | `str \| None` | `text` 开头已经稳定的部分（§4.2）。在 `partial` 和 `final` 上总是字符串。在其他事件类型上 MUST 为 `null`：这是适配器的义务，标准层目前不检查 |
| `words` | `list[Word] \| None` | 词级细节（可选，与 [§结果模型](./transcription-result.md) 共享同一 `Word` 定义） |
| `speaker` | `str \| None` | 段级说话人标签。继承规则与 `Segment.speaker` 相同（TR.5）：`event.words[i].speaker` 非 `None` 时在词级覆盖；标签有效性规则同 TR.5（构造期拒绝空/纯空白/带首尾空白）。有稳定文本的段的 speaker 保护见 §4.2 |
| `start` / `end` | `float \| None` | 段的起止时间（秒，原点 = 会话第一个音频采样）|
| `audio_processed_until` | `float \| None` | 引擎已处理到的音频时间点（§4.4） |
| `old_ids` / `new_ids` | `list[str]` | 仅 `supersede` 事件使用（§5） |
| `detected_language` | `str \| None` | 引擎检测到的语言（BCP-47，非 `auto`；与结果模型同规则校验）。是 §6.3 重连连续性承诺的载体——重连前后 MUST 保持一致。终态事件缺失该值时由标准层盖上会话已归约的 sticky 语言（§6.4 终态语言盖章） |
| `finality` | `"final" \| "closed"`（默认 `"final"`） | 仅 `final` 事件有意义：`"closed"` 标记该 `segment_id` 进入终态（§5.3）。`closed` **不是**独立的 `type`——它是同一 id 上再发一次的 `final`，携带此标记（文本可能因后处理定稿而变化）；终态段 MUST NOT 再被 supersede |
| `code` / `recoverable` / `retriable_after` | | 仅 `error` 事件使用（§6.2） |
| `reconnect` / `gap_start` / `gap_end` | | 仅 `progress` 的重连通知使用（§6.3） |
| `extra` | `dict[str, JsonValue]` | 引擎特定/实验数据槽位（默认 `{}`）。**同受 [§TR.1](./transcription-result.md) 的 JSON 值空间与 str 键域规则约束**（递归至任意深度，非字符串键与非有限 float 构造期 fail-loud）——`error` 事件的 `extra` 由 server 出栈前清空（§7.2），其余事件的 `extra` 原样转发上线，故它与结果模型的 `extra` 是同一个 wire 可见槽位、不可声明为 `Any`。语义与 [结果模型](./transcription-result.md) 的 `extra` 一致：**引擎特定、不可移植**，可移植应用代码 MUST NOT 依赖其中的键。提供给适配器透传原生协议的额外信息（如 token 级置信度、自定义元数据），而无需扩展封闭的标准字段集 |

**`extra` 的 wire 转发/剥离规则**（两层同构，G.5.2）：

- **非 `error` 事件**：`extra` MUST 原样透传上 wire——`extra` 是引擎扩展槽位（与 `Segment`/`Word` 的 `extra` 惯例一致），其他语言的客户端按本表即可解释收到的键。
- **`error` 事件**：server MUST 在出栈前清空 `extra`（置为 `{}`）后再发给客户端。标准层把人类可读的诊断字符串存于 `extra["detail"]`——`engine_error` catch-all 下即**已在 producer 捕获点做过 input-echo-free 摘要**的文本（`safe_exception_summary`；届时异常链尚在，redaction 不可能推迟到日志层）；摘要文本仍可含文件路径 / 上游主机名（有意的 operator 内容），故不得转发给（未认证的）客户端。引擎自建 `error` 事件的 `extra` 属 plugin-authored 数据、标准层无从审查，因此清空规则对**所有** `error` 事件一体适用（引擎作者自行负责其 server 端日志内容的安全）。安全的结构化字段（`code` / `recoverable` / `retriable_after` / `segment_id` 及 gap/reconnect 字段）保留。被剥离的 detail 由 server 以**收到的不透明字符串原样**记入操作日志——链已不存在，server 不会（也无法）重新分析（详见 [server-api.md §4.2](./server-api.md)）。

每种事件的含义：

- **`partial`**：引擎对该段的**当前最佳猜测**。`text` = 该段的完整当前文本（不是增量/delta——追加式引擎如 OpenAI 由适配器在内部累积 delta，对外总是发完整文本）。下一个 partial 会覆盖上一个。
- **`final`**：该段的转写**不再因新音频而改变**，所以整段都是稳定的，`stable_text` 等于 `text`。之后它仍可能被 `supersede` 整段替换（§5.2），或被 `closed` 事件更新一次（后处理补标点、做 ITN）。
- **`supersede`**：用一组新段替换一组旧段。详见 §5。
- **`progress`**：时间推进 / 心跳 / 重连通知，不改变任何段的文本。
- **`done`**：整个会话结束，不再有任何事件。
- **`error`**：出错。

### 4.2 稳定文本（`stable_text`） {#st-4-2}

这是流式模型最核心的概念之一，但**简单应用可以完全忽略它**。

**直觉**：引擎边听边写时，**前面的字越来越确定，最后面几个字还不稳定**。`stable_text` 就是前面已经确定、不会再变的那一段文字。

**定义**：`stable_text` 是一个字符串，是 `text` 开头的一段，也就是 `text` 的前缀。这个前缀关系按 **Unicode 码位**逐个定义，不做大小写折叠、空白裁剪或 Unicode 规范化。`text` MUST 以 `stable_text` 开头。没有稳定文本时，`stable_text` 是空字符串 `""`。`text` 去掉这段开头以后剩下的文字，就是还可能变的部分。段开头或末尾的空格（[§TR.1](./transcription-result.md) 拼接规则）是普通文字，和其他字符一样适用稳定文本的规则：`final` 的稳定文本是包括边界空白在内的整段文字，`closed` 的那一次重述也可以改动边界空白。

消费端如果把 `text` 拆成稳定部分和剩余部分，MUST 恰好去掉 `stable_text` 包含的那串码位，保留其后的全部文字。协议不传递任何长度或位置，所以不需要约定按什么单位计数：消费端可以按 Unicode 码位操作，也可以在两个字符串上按同一种编码的码元或字节操作。在 Python、JavaScript、Java、C#、Go、Rust 里，这就是字符串自带的比较与切片。消费端 MUST NOT 只靠数 `stable_text` 里有几个字素簇（读者眼里的一个「字符」，见下文「边界规则」）来确定 `text` 的切分位置：`stable_text` 没有结束在字素簇边界上时，这样数会多切或少切。

例如，在 Swift 里用 `unicodeScalars` 视图，不要用 `text.dropFirst(stable_text.count)`。引擎有义务把稳定文本的结尾放在字素簇边界上，但标准层只能查出一部分违规；检查通过，不代表这个切分位置一定是字素簇边界。需要完整字素簇的应用可以另做下文「边界规则」里的检查，把自己使用的稳定范围缩短到完整的字素簇为止。

**承诺（normative）**：一段文字一旦出现在某段的 `stable_text` 里，**只要这个段还在**，它就不再改变：

- 同一段后来的 `partial` 和 `final`，其 `text` MUST 仍以此前的 `stable_text` 开头；`stable_text` MUST 只增不减。
- 只有两件事能结束这个承诺。两件都是应用看得见的事件，不会悄悄发生：
  - **`supersede`**：把这个段整段撤回，稳定文本一起撤回（§5.2）。应用丢掉从被撤回的段得到的东西，改从替换它的新段开始。
  - **`closed`**：段的终态重述，MAY 改写一次呈现形式（见下文「规则」）。
- 引擎声明 `streaming.re_segments` 不支持时，就是承诺不发 `supersede`，第一种情况不会发生。

**各事件上的取值（normative）**：

| 事件 | `stable_text` |
|---|---|
| `partial` | 默认 `""`。非空表示这个段的开头已经稳定；引擎要先声明 `streaming.partial_stability` 能力（§9）。 |
| `final`（两种 `finality`） | 总是整段 `text`，这也是默认值。`final` 的文本不再因新音频改变，所以整段稳定。其他值在构造时被拒绝。 |
| 其他事件 | 不适用（`null`）。 |

- **默认值只是构造时的便利**：经过校验的 `partial` 和 `final` 事件上，`stable_text` 总是已经算好的字符串，wire 上也总是带着这个字符串（[server-api.md §4.1](./server-api.md)）。其他语言的客户端直接读这个字段，不需要知道默认规则。

**边界规则**：

- **适配器的义务（MUST）**：`stable_text` MUST 结束在两个**字素簇**之间。字素簇（extended grapheme cluster，定义见 Unicode 标准附件 UAX #29）就是读者眼里的一个「字符」，例如一个字母加上它的重音符号、一个辅音加上它的元音符号、一个由几个码位拼成的 emoji。把一个字符拆成稳定的一半和还会变的一半，应用拿到的就是半个字符。
- **标准层检查什么**：标准层只检查这条规则的一部分，而且只用 Python 标准库 `unicodedata`。它检查 `stable_text` 没有在一个 Unicode **组合字符序列**中间结束，也没有紧接在零宽连接符（U+200D）之后结束。组合字符序列（combining character sequence，Unicode 定义 D56）是一个基字符加上跟在它后面的组合标记、零宽连接符和零宽非连接符，例如字母 `e` 加上重音符号 U+0301。紧接在零宽连接符之后切开，并没有切开组合字符序列；但零宽连接符会把它后面的字符和前面的字符连成读者眼里的同一个字符，例如由几个码位拼成的 emoji，所以这项检查也报告这种切法。把 `text` 里紧跟在 `stable_text` 后面的那个字符叫做「下一个字符」，检查的是三件事：
  - 下一个字符不是组合标记，即它的 Unicode 通用类别（General_Category）不是 `Mn`、`Mc` 或 `Me`；
  - 下一个字符不是 U+200C（零宽非连接符）或 U+200D（零宽连接符）；
  - `stable_text` 本身不以 U+200D 结尾。

  标准 SHOULD 提供 `validate_stable_text(text, stable_text) -> bool`，用来检查本节规定的前缀关系和标准层边界条件。本库的公开函数 `validate_stable_text` 就做这两项检查。标准层（`_LifecycleGuard`）在两个地方做同样的检查。一是每个 `partial` 自己的 `stable_text`。二是每个 `partial` 和非 `closed` 的 `final`：此前的稳定文本在新的 `text` 里是否仍然通过本节规定的标准层边界检查（见下一条）。`final` 自己的 `stable_text` 不检查：它就是整段文字，里面没有边界。字符类别取自运行中的 Python 自带的 Unicode 数据，所以结果跟着 Python 版本走（例如 Python 3.13 带的是 Unicode 15.1）。比这个版本新的组合标记在那里还没有类别，会通过检查。合规套件在检查事件序列时 MUST 校验本节规定的标准层边界条件：`partial` 自己的稳定文本的边界，以及此前的稳定文本在后来的 `partial` 和非 `closed` 的 `final` 里的边界。这项检查不等于完整的 UAX #29 字素簇边界检查。
- **跨事件同样适用**：此前的 `stable_text` 在新的 `text` 里也 MUST 仍然结束在合法边界上。在一个已经稳定的字符后面追加组合标记，会改变读者已经看到的那个字符。例如稳定文本是 `e`，下一个事件的 `text` 变成 `e` + U+0301（`é`）。标准层把这当作改写，抑制这个事件（`stable_text_rewritten`，见下文「规则」）。如果引擎的 `final` 也带着这个标记，`final` 同样被抑制，这个段仍在进行中。之后如果既没有一个被接受的 `final` 让它结束（普通 `final` 要保留此前的稳定文本，`closed` 不受这条限制），也没有 `supersede` 撤回它，会话以 `done` 结束时这个段就会被报告为 `stable_text_abandoned`；会话以终态 `error` 结束时不做这项检查。所以，一个字符后面如果还可能来属于它的组合标记，适配器就不能把稳定文本标到这个字符为止（这是下文「保守」规则的一种情况）。
- **这项检查是必要条件，不是充分条件**：检查通过只表示「没有发现违规」，不证明边界落在两个字素簇之间。下面四种结果都只有这个意思：`validate_stable_text` 返回 `True`；会话里没有 `stable_text_clamped` diagnostic；合规套件的 `check_event_sequence` 通过；`assert_stable_text_invariant` 通过。下表是检查漏掉的切法。每一处都切在一个字素簇里面，都违反上面的 MUST：

  | 情形 | 例子（码位） | 漏掉的切点 | 为什么漏掉 |
  |---|---|---|---|
  | 泰文 SARA AM | `ทำ`（U+0E17 U+0E33，「做」）；`น้ำ`（U+0E19 U+0E49 U+0E33，「水」） | U+0E33 之前 | U+0E33 的类别是 `Lo`（字母），不是组合标记。声调符号 U+0E49 之前的切点能查出 |
  | 老挝文 AM | `ນຳ`（U+0E99 U+0EB3） | U+0EB3 之前 | U+0EB3 的类别是 `Lo` |
  | 合体辅音，天城文 | `क्ष`（U+0915 U+094D U+0937） | virama（U+094D）之后 | 下一个字符是辅音，类别 `Lo`。virama 之前的切点能查出 |
  | 合体辅音，其他文字 | 孟加拉文 `ক্ষ`、古吉拉特文 `ક્ષ`、奥里亚文 `କ୍ଷ`、泰卢固文 `క్ష`、马拉雅拉姆文 `ക്ഷ`；按 ICU 78 的切分，还有高棉文和缅甸文的叠写辅音 | virama 或叠写符号之后 | 同上 |
  | 分开书写的韩文字母（jamo） | U+1112 U+1161 U+11AB（分解形式的 `한`） | 任意两个字母之间 | jamo 的类别是 `Lo`。预组合的音节（如 U+D55C）是一个码位，切不开 |
  | 国旗 | U+1F1EF U+1F1F5（日本国旗） | 两个区域指示符之间 | 类别 `So` |
  | 带肤色的 emoji | U+1F44D U+1F3FD | 肤色修饰符之前 | 类别 `Sk` |
  | emoji 标签序列（例如苏格兰旗） | U+1F3F4 U+E0067 … | 标签字符之前 | 类别 `Cf` |
  | 半角片假名加浊音符 | `ｶﾞ`（U+FF76 U+FF9E） | U+FF9E 之前 | 类别 `Lm` |
  | CR LF | U+000D U+000A | 两者之间 | 两个都不是组合标记 |

  泰米尔文和卡纳达文不在表里：它们的 virama 之后是真正的字素簇边界。

  跨事件的检查有同样的漏洞。一个段先给出稳定文本 `ท`，下一个事件的 `text` 是 `ทำ`，稳定文本不变。标准层接受这个事件，不发任何 diagnostic，虽然读者看到的最后一个稳定字符已经从 `ท` 变成了 `ทำ`。换成组合标记（先 `e`，再 `e` + U+0301），同样的事件会被抑制（`stable_text_rewritten`）。
- **漏掉的切法到了应用那里会怎样**：
  - **不会错的**：转写结果不会错。`text` 总是整段文字，`session.result()` 由 `text` 构建。稳定文本里的码位也不会错，错的只是边界的位置。
  - **不受影响的应用**：不读 `stable_text` 的应用。只把每次新增的稳定文字按顺序追加到同一个地方的应用也不受影响：先追加 `ท`、再追加 `ำ`，最后得到的仍是 `ทำ`。
  - **受影响的应用**：把稳定文本、或每次新增的稳定文字，当作本身完整的文字来用的应用。
    - 把稳定部分和其余部分分成两段、用不同样式绘制：文字排版通常不跨过样式的分界，所以分界处会显示一个破损的字符。读者可能看到一个画在虚线圈上的符号（`ท` 后面跟着 `◌ำ`），可能看到本该合成一个字形的两个辅音分开显示（`क्` 和 `ष`，而不是 `क्ष`），也可能看到国旗变成方框里的两个字母。稳定文本越过这个字素簇之后，显示会自己恢复。
    - 把每次新增的稳定文字交给一个把它当作完整文本的程序，例如语音合成、翻译、命令解析、搜索查询、逐段做 Unicode 规范化、量长度或宽度：前一段以半个字符结尾，后一段以另外半个开头。
    - 根据最后一个稳定字符做了事的应用：这个字符在读者眼里可能变成另一个字（`ท` 变成 `ทำ`，见上一条）。

    协议从不承诺稳定文本结束在词的边界上，在任何语言里都是这样，所以逐段处理的应用本来就要能处理半个词。半个字符是同一类问题，只是低了一层，而且还会破坏显示。
  - **涉及的语言**：泰语和老挝语；印地语、马拉地语、尼泊尔语（天城文），孟加拉语、古吉拉特语、奥里亚语、泰卢固语、马拉雅拉姆语。在这些语言里，表中的写法出现在日常用词和大多数句子里，不是罕见情况（例如泰语的 `ทำ`「做」、`น้ำ`「水」、`คำ`「词」）。韩语只在引擎输出分开的字母（jamo）时受影响，日语只在半角片假名加浊音符时受影响，emoji 只在引擎输出 emoji 时受影响。对拉丁、西里尔、希腊、阿拉伯、希伯来字母，越南语，中文，常用写法的日文，以及预组合音节的韩文，这项检查在实际使用中是完整的。
  - **什么样的引擎会产生这种切法**：引擎声明了 `streaming.partial_stability`，在 `partial` 上给出非空 `stable_text`，并且把边界放在词以下，例如放在模型的 token 处。按词标记稳定的引擎不会切进一个字符。
- **适配器要做什么**：这条义务属于适配器，因为只有适配器知道边界从哪里来。把边界放在词与词之间；或者先用字素簇切分器切分 `text`，在送出之前把边界退回到最近的字素簇边界。干净的合规报告不证明引擎遵守了这条规则。
- **应用能做什么**：应用如果分样式绘制两部分，或逐段处理新增的稳定文字，又服务于上面列出的语言，可以自己补上这项检查。用平台的字素簇切分器切分 `text`：JavaScript 的 `Intl.Segmenter`，Swift 的 `Character`，Java 与 C++ 的 ICU `BreakIterator`，Rust 的 `unicode-segmentation` crate，Python 第三方 `regex` 模块的 `\X`。稳定文本的结尾不是字素簇边界时，把边界退回到它所在的那个字素簇的开头。这样做总是安全的：它只是把更少的文字当作稳定。
- **以后更完整的检查**：完整的 UAX #29 检查留作未来修订的 additive 扩展（如有需求）。它会查出更多违反同一条规则的情况，并把更多边界往回退，这是安全的方向。它不给引擎增加义务，也不改变任何字段。

> 按词给出的稳定边界天然满足以上规则。按 token（子词）给出的边界不一定：一个 token 可能在一个字符中间结束，把组合标记、泰文的 SARA AM 或合体辅音的后半切到下一个 token。标准层保留组合字符序列这项检查，就是为了查出其中最常见的一类。

**规则**：

- **改写 → 抑制**：同一段的 `partial` 或非 `closed` 的 `final` 出现以下任一情况时，标准层（`_LifecycleGuard`）MUST 抑制整个事件，并发 `stable_text_rewritten` diagnostic：它的 `text` 不再以该段此前的 `stable_text` 开头；或者此前的 `stable_text` 在新的 `text` 中未通过本节规定的标准层边界检查。
- **回退 → 钳制**：这一条只用在没有被抑制的事件上。标准层先按 §5.1 的状态机规则、上面「改写」一条和下文的 speaker 保护检查事件；事件被其中任何一条抑制，就不会投递，也不会被钳制。例如该段此前的稳定文本是 `e`，新的 `partial` 的 `text` 是 `e` 加上 U+0301，`stable_text` 是 `""`：`text` 仍以 `e` 开头，但 U+0301 紧跟在此前的稳定文本之后，所以标准层按「改写」一条抑制整个事件，发 `stable_text_rewritten`，不钳制。`partial` 的 `stable_text` 比该段此前的短，而 `text` 仍以此前的稳定文本开头时，标准层 MUST 改用此前的 `stable_text` 投递这个事件，并发 `stable_text_clamped` diagnostic。此前的承诺仍然有效，事件的 `text` 也与它一致，所以只需要纠正这一个字段。`partial` 的 `stable_text` 未通过本节规定的标准层边界检查（结束在组合字符序列中间，或紧接在零宽连接符之后）时，标准层同样钳制：把边界往回退到最近一个通过这项检查的位置，但不短于此前的稳定文本。另有两种情况只会出现在绕过构造期校验建出的事件上（例如在 Python 里用 `model_copy(update=...)` 建出的事件），标准层同样钳制并发 `stable_text_clamped`：`partial` 的 `stable_text` 不是 `text` 的开头时，改用此前的稳定文本；`final`（包括 `closed`）的 `stable_text` 不是整段 `text` 时，改用整段 `text`。
- **`closed` 终态重述的豁免（见 §5.3 / §5.4）**：稳定的承诺约束的是**识别**。段进入终态时的 `closed` 事件 MAY 对稳定文本做一次后处理改写：补标点、做 ITN、改大小写。这不是识别结果回退，而是终态定稿。改写后的文本可以更短，例如 ITN 把 "twenty twenty" 写成 "2020"。应用收到 `closed` 时 MUST 用新文本**替换**显示，不是追加。标准层不拿 `closed` 和该段此前的稳定文本比较：上面「改写」一条和「回退」一条里对照此前稳定文本的检查都不用在它身上，下文的 speaker 保护也不用在它身上。但 `final`（包括 `closed`）的 `stable_text` 总是整段 `text` 这条规则不在豁免之内：一个绕过构造期校验建出的 `closed` 如果带着别的值，标准层照样按「回退」一条改用整段 `text` 并发 `stable_text_clamped`。合规套件 MUST NOT 因为合法的 `closed` 改写判错。这项豁免只覆盖**呈现形式**的改变。适配器 MUST NOT 用 `closed` 传递识别内容的改动，例如删掉或换掉用户说的词、按指令改写内容：那不是同一段话的定稿。标准层查不出这一点，这是适配器的责任。
- **有稳定文本的段不能在 `done` 时仍未结束**：一个段有了稳定文本，又没有被 `supersede` 撤回，就 MUST 在会话以 `done` 结束之前到达 `final`。原因是结果（`session.result()`）只包含到达 `final` 的段。如果会话以 `done` 结束时，一个有稳定文本的段仍在进行中，应用被告知「不会再变」的文字就从结果里消失了。被 `supersede` 撤回的段不欠任何东西：它的稳定文本已经随撤回作废。标准层不能替引擎补一个 `final`，所以它在 `done` 时发 `stable_text_abandoned` diagnostic（warning 级），列出这些段。在 strict 模式下（`strict_lifecycle=True`），会话不发 `done`，而是以 code 为 `engine_error` 的终态 `error` 事件结束。合规套件把它判为错误。以终态 `error` 结束的会话不做这项检查：失败本身已经是明确的信号。
- 适配器 MUST **保守地**给 `stable_text`：宁可偏短（少给几个字），不可偏长（把可能再变的文字说成稳定）。只有在适配器有依据保证这段文字不再改变时，才给非空值。如果引擎提供的只是「稳定度估计」（一个概率分数），MUST NOT 把它当成承诺。
- 适配器无法保证当前 `partial` 的任何非空前缀满足稳定承诺时，MUST 给出 `stable_text=""`。如果引擎不能为任何 `partial` 提供这种保证，MUST 声明 `streaming.partial_stability` 不支持。某一次 `partial` 没有稳定文本，不要求引擎把这项能力声明为不支持。

**各阶段还允许什么变化（normative）**：

- **`partial` 之后**：同一段后来的 `partial` 和非 `closed` 的 `final` MUST 保留此前的稳定文本及其合法边界，稳定范围 MUST 只增不减；稳定文本之后的文字仍然可以改写。`streaming.partial_stability` 只决定引擎能不能在 `partial` 上给出非空的稳定文本，不改变 `final` 的保证。
- **普通 `final` 之后**：引擎 MUST NOT 再为同一段发送 `partial` 或普通 `final`。整段文字已经稳定，但这个段仍可能被 `supersede` 撤回，或者由一次 `finality="closed"` 的 `final` 重述。这次重述 MAY 改变标点、大小写、数字写法等呈现形式，MUST NOT 改变识别内容。它也可以修正这个段的 `speaker`：下文的 speaker 保护对 `closed` 豁免。
- **`streaming.re_segments`**：引擎声明它不支持时，MUST NOT 发送 `supersede`。所以这样的引擎在普通 `final` 之后，文字唯一还可能有的变化，是一次 `closed` 重述带来的呈现形式改变（这次重述还可能修正 `speaker`）。标准层在会话运行时检查这项承诺，合规套件在拿到能力声明时用同一段代码检查（`stream_exceeds_re_segments`）。会话照原样投递这个 `supersede`，并记一条 diagnostic；在 strict 模式下（`strict_lifecycle=True`），会话以 code 为 `engine_error` 的终态 `error` 事件结束（§9）。
- **`closed` 之后**：引擎 MUST NOT 再为同一段发送 `partial` 或 `final`，也 MUST NOT 用 `supersede` 撤回这个段。这个保证只针对这一个段，不表示其他段或整个会话已经结束。
- **`streaming.finality_level`**：`mode` 声明引擎保证到哪一级终态。`mode="final"` 不保证每个段都会收到 `closed`，也不禁止合法的 `closed` 重述。`mode="closed"` 时，引擎 MUST 在会话以 `done` 结束之前，让每个已经到达 `final`、又没有被 `supersede` 撤回的段到达 `closed`；不经过普通 `final`、直接从 `open` 到达 `closed` 的段也满足这条要求。标准层在会话运行时检查这一点，合规套件在拿到能力声明时用同一段代码检查（`finality_level_not_reached`）。会话照常投递 `done`，并记一条 diagnostic；在 strict 模式下，会话不发 `done`，而是以 code 为 `engine_error` 的终态 `error` 事件结束（§9）。能力声明本身不让任何段进入终态：一个段处在哪个状态，以已经收到的事件为准。
- **`done` 之后**：会话以 `done` 正常结束后，不再有任何事件。应用此时得到的最终文本，来自仍然保留、已经到达 `final` 或 `closed` 的段；`done` 不会把还没有定稿的 `partial` 变成结果。

**应用怎么用**：

- **简单应用**：可以不管 `stable_text`，只用 `partial` 显示、`final` 提交。想把稳定部分用不同样式显示的应用，先看上文「边界规则」：标准层查不出的切法会在分界处显示破损的字符。
- **想提前开始处理的应用**（语音助手先算意图、实时翻译）：对每个段记住已经处理过的 `stable_text`；新事件里多出来的那部分，就是可以先处理的新文字。收到 `supersede` 时，丢掉为 `old_ids` 做的工作（示例见 §7.2）。这条规则对每个引擎都成立，不需要先查能力：不提供 partial 稳定性的引擎在 `final` 时一次给出整段，提供的引擎提前给出。新增的文字可能以半个字符开头或结尾，哪些语言会遇到、怎么处理，见上文「边界规则」。
- **做不可撤销动作的应用**（把文字打进另一个程序、写库、发消息、触发工具）：协议规定的是引擎之后还能改变什么（见上文「各阶段还允许什么变化」），不统一规定应用什么时候做这些动作；唯一的例外是 §7.2 的 speaker 路由警告，它禁止语音助手根据还没有稳定文本的段上 `partial` 的 speaker 采取不可逆行动。需要某段文字此后完全不变时，等这个段的 `closed`；需要整个会话的最终结果时，等 `done` 之后使用归约结果。`streaming.finality_level` 为 `mode="final"` 时不保证每段都有 `closed`，所以等它可能要一直等到会话结束。

  引擎声明 `streaming.re_segments` 不支持时，能接受一次可能发生的 `closed` 重述（改变呈现形式，也可能修正 `speaker`）的应用，可以在普通 `final` 时行动。需要准确保留最终拼写、标点或数字格式的应用，不应把普通 `final` 当作已经 `closed`。应用如果更早行动，或者在可能发 `supersede` 的引擎上按 `final` 行动，就要准备处理已经做了的动作和后来的结果不一致的情况。

  提前处理稳定文本，适合可以取消或重做的工作：收到 `supersede` 时，撤销为旧段做的工作，从新段重新开始。稳定文本也不表示一个词或一句话已经完整：文字不再改写，不等于说话人的完整意图已经确定。
- **稳定文本按段计，不是一条可以直接追加的全文**：不同的段可以同时进行（例如两位说话人的话重叠），后面一个段的文字可能先稳定。按阅读顺序呈现全文的应用 MUST 保留 §5.2 定义的段顺序（§5.2 的核心 reduce），并在收到 `supersede` 时原位替换旧段。对于只能追加、不能撤回或替换的输出，应用还要等前面的段达到这种输出需要的确定程度；普通 `final` 仍可能被撤回或重述，具体保证见上文「各阶段还允许什么变化」。

**有稳定文本的段的 speaker 保护（normative）**：稳定承诺延伸到**段级** `event.speaker`（词级 speaker 的追踪当前明确不做，留作适配器义务）。规则：

- 一旦某段在**先前事件**中已有稳定文本（`stable_text` 非空）**且**该段已被接受过非 `None` 的 speaker，其**最后被接受的**非 `None` speaker 即被锁定：后续 `partial` / `final` MUST NOT 改变它（X→Y）也 MUST NOT 撤回它（X→None——撤回即改写：应用已依稳定文本行动）。
- **`None→X` 合法**（有稳定文本之后首次赋 speaker）——这正是推荐的适配器策略「**延迟 speaker 到 final**」：引擎聚类未稳定时 partial 报 `speaker=None`，稳定后（通常 `final`）再给。聚类会漂移的引擎（流式重分配 speaker 的云引擎）SHOULD 采用此策略而非盲转发。
- **`closed` 终态豁免**（与文字的 `closed` 后处理豁免对称——终态定稿不是识别回退）。
- 违规时标准层 MUST **抑制整个事件**并发 `locked_speaker_rewritten` diagnostic（`stable_text_rewritten` 的镜像）——**绝不钳制**：钳制（保留事件、还原旧 speaker）会把过时的归属继续呈现给应用，正是另一个方向的静默错误结果。抑制的代价按事件类型分两档：抑制进行中的 `partial` 只是 ephemeral 损失（下一个 partial 会重新呈现该段）；但抑制违规的普通 `final` **不是**——标准归约器只提交 final（§TR.2：`session.result()` 反映 `final`），被抑制的 final **不提交**该段（留下 `locked_speaker_rewritten` warning diagnostic）。除非之后同一段有一个被接受的 `final` 或 `closed` 提交它，这个段的文字就不在 `session.result()` 里；会话以 `done` 结束时如果这个段仍在进行中，还会有 `stable_text_abandoned`。要让 final 落地，适配器 MUST 走以下任一合规路径：(1) 在 final 上**复述已锁定的 speaker**；(2) 采用「延迟 speaker 到 final」策略（partial 报 `speaker=None`，final 上一次性给出——经 `None→X` 合法）；(3) 把修正后的 speaker 放到豁免的 `closed` 终态事件上定稿（`open→closed` 是 §5.1 合法的一步终态化，`closed` 不受本守卫约束，照常提交）。抑制只伤害不合规适配器：盲转发原生 partial speaker 重分配的适配器会连续掉 partial；若其 final 也携带改写后的 speaker，该段文本会整段缺失，除非之后有一个被接受的 `final` 或 `closed` 提交它。
- 还没有稳定文本的段上，partial 的 speaker 保持**临时性**、可自由变化（§7.2 的路由警告）。

### 4.3 累积/replace 归一化 {#st-4-3}

所有 `partial` 和 `final` 事件的 `text` 字段 MUST 是**该段的完整当前文本**（累积/replace 语义），而不是 delta/增量。

这是一条**对适配器的硬性要求**。有些引擎（如 OpenAI Audio SSE）原始协议发的是追加式的 text delta——适配器 MUST 在内部累积这些 delta，然后对外发累积后的完整文本。原因：所有引擎都可以从完整文本无损地推出 delta（做差即可），但反过来——从 delta 推出完整文本——在有些引擎（那些会回退/修改旧文本的引擎）上做不到。选择更通用的表示，确保应用代码在所有引擎上都能一致工作。

### 4.4 音频时间游标与心跳 {#st-4-4}

每个事件可以携带 `audio_processed_until`（浮点秒数），表示引擎**已经处理到**的音频时间点。

- 原点 = 本次会话的**第一个音频采样**的时刻（音频时间 t=0），与 [§结果模型](./transcription-result.md) 中 `Segment.start/end` 的原点相同。
- MUST **单调递增**（不回退）；跨重连窗口期保持旧值（见 §6.3）。
- **`progress` 事件**可以只携带 `audio_processed_until` 而不改变任何段的文本——用于心跳、表示"引擎在等更多证据"（DSM 架构的 padding token 场景）、或通知重连。
- **心跳是 MAY，不是义务**。标准层的活性兜底不依赖心跳——`done_timeout` 由「事件**或**音频消费」共同重置（§6.1），纯静音期的会话存活不需要适配器做任何事。业界（Deepgram / AWS / Google 等）一致将流活性锚定在**音频流**而非转写事件流上，没有任何原生协议或官方 SDK 要求接收侧心跳节拍（docs/internal/research/5）。
- 在两种情形下适配器 **SHOULD** 发 `progress`：
  - 原生协议在接收侧本来就有活动信号（Deepgram 的空 Results、Azure 的 NoMatch、Speechmatics 的 ack 等）时，SHOULD 将其镜像为携带真实游标的 `progress`——免费的活性信息不应被适配器吞掉；
  - 适配器处于**长时间无事件的真实工作期**——整段输入会话的长静默计算（无增量消费信号可作锚点，见 §6.1）、feed 暂停期间适配器主动向引擎发原生 keepalive、重连尝试耗时较长（§6.3）——时，SHOULD 周期性发 `progress` 反映该真实活动。
- `progress` 心跳 MUST NOT 携带捏造的 `audio_processed_until`（引擎并未实际处理到的时间点）；没有可靠游标就不携带该字段。标准层 MUST NOT 替引擎合成心跳——事件流上的每个事件都来自适配器对引擎真实行为的翻译，这是协议诚实性的底线。
