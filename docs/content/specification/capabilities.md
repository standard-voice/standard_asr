---
title: 能力系统
description: 能力树、节点用途、查询方法和实例可收窄的范围。
lang: zh-Hans
---

# 能力系统 — NORMATIVE {#capabilities}

> **本节定义**：引擎如何声明自身支持的功能集合（能力）、应用如何查询这些能力、以及标准如何保证能力系统在版本演进中的向前兼容性。本节将已定稿的统一层级化能力模型以完整的规范格式重述，取代此前三套并存系统（`supports_*` 布尔字段、`FeatureFlag` 枚举、`feat_flag` 字典）的旧设计。
> **另见**：[§语言选择](./language-selection.md)（能力系统在语言功能上的具体应用）、[§Runtime 参数](./runtime-parameters.md)（参数如何受能力门控）、`../design-notes/6 核心设计决策 2026-06-06.md` D5（设计背景与决策记录）。
> **组织**：概述 → 术语 → 声明与参数 → 行为（规范）→ 示例 → 附注与理由。

## 1. 概述（为什么需要能力系统） {#c-1}

不同的 ASR 引擎支持的功能差异巨大：有的引擎能在 batch 模式下提供词级时间戳，却在 streaming 模式下不支持；有的支持候选语言列表，另一些完全不支持；有的能发射 partial 结果，有的只给 final。应用开发者需要一种统一的方式来**发现**引擎到底支持什么、**查询**某项具体功能是否可用、并在功能不可用时获得**一致的行为**（拒绝或降级）。

能力系统解决的核心问题是：**让引擎以结构化、机器可读的方式声明自身功能，让应用以统一的 API 查询这些功能，并让标准层据此进行一致的参数门控。**

## 2. 术语 {#c-2}

| 术语 | 含义 |
|---|---|
| Capabilities（能力） | 引擎支持的功能集合。以层级化树结构表达，按 mode 域分组，树的类是 `Capabilities`。树中陈述一项功能的节点叫能力节点，每个能力节点带 `supported` 或 `mode`，告知应用该功能是否可用；只给节点分组的键（如 `language`）叫容器（详见 §3.3）。 |
| mode 域 (mode domain) | 能力树的顶层分区。当前标准定义两个封闭的 mode 域：`batch`（对应 `transcribe`）和 `streaming`（对应 `start_transcription`）。`job` 保留待 major 版本扩展。引擎不支持某 mode 时，省略该域。 |
| declared_capabilities（声明能力） | 引擎在**类级别 (ClassVar)** 静态声明的能力全集，是引擎类上的一个 `Capabilities` 实例。无需实例化引擎、无需鉴权即可发现。`standard-asr show`、注册表、UI 生成、REST `GET .../capabilities` 均读取此值。 |
| effective_capabilities（生效能力） | 引擎**实例化后**，根据实际配置可能**收窄**的能力子集，同样是一个 `Capabilities` 实例。例如，引擎声明支持 `word_timestamps`，但用户未配 `forced_aligner`，则运行时不可用。**不变量 `effective ⊆ declared`**（只能关、不能凭空开）。合规测试强制校验此子集关系。 |
| 引擎全局能力 | 不绑定在任何 mode 域内的正交能力。放在能力树顶层，如 `streaming_input`、`streaming_output`。 |
| 节点形态 | 能力节点的结构，固定为三种之一：flag、bounded、enum/mode（详见 §3.3）。形态和用途是给节点分类的两个独立维度：形态说明节点由哪些字段组成、`supported` 怎么得出；用途（下一行）说明节点陈述的是哪一类事实。同为 flag 形态，`language.runtime_override` 的用途是 `requestable`，`streaming.emits_partials` 的用途是 `trait`。 |
| 节点用途 (role) | 一个节点陈述的是哪一类事实，写在节点的 `role` 字段里，取三个值之一。`requestable`（可请求）：应用可以在请求里要求的功能；标准节点通过 `RuntimeParams`（一次转写请求携带的标准参数，[§Runtime 参数 3.1](./runtime-parameters.md)）的一个字段要求，如 `diarization`、`word_timestamps`。`trait`（特性）：引擎的一项特性、行为或承诺，任何标准 `RuntimeParams` 字段都不请求它，如 `streaming_input`（接受增量音频）、`emits_partials`（会发中途结果）、`finality_level`（对 `final` 事件的承诺）、`diarization.always_on`（每个请求都做说话人分离）。`constraints`（约束）：一个可请求功能的约束。约束是放在功能节点的 `constraints` 对象里、机器可以检查的上限，标准定义的约束字段是 `language.candidate_languages.constraints.max`（一次请求最多列几个候选语言）、`guidance.prompt.constraints.max_tokens`（prompt 最多几个 token，按估算）、`guidance.phrase_hints.constraints` 的 `max_terms`、`max_chars_per_term`、`max_words_per_term`（词条数、每条字符数、每条词数的上限），以及 `diarization.constraints.max_speakers`（最多几个说话人）。每个标准能力节点和每个 `constraints` 子模型都带 `role` 字段，容器不带；`x_*` 节点只在声明写了 `role` 时才带（详见 §3.3、§4 R4）。 |
| 点路径 (dot-path) | 用于点路径查询（`supports()`、`can_request()`、`role_at()`，§4 R5）的字符串，以 `.` 分隔层级。从 mode 域或顶层正交能力起始，**不带** `capabilities.` 前缀。如 `"batch.word_timestamps"`、`"streaming.guidance.phrase_hints"`。 |
| fail-closed | 能力系统的默认安全策略：任何未声明的能力键一律视为不支持，而非报错或假定支持。 |
| `x_*` 命名空间 | 实验性能力的保留前缀，格式 `x_<vendor>_<feature>`。显式标记为非标准。`x_*` 节点遵守与标准节点相同的查询与收窄规则（缺失即不支持，effective 只能收窄 declared）；对它的请求走 `provider_params`，标准层不对它做参数门控。 |

## 3. 声明与参数 {#c-3}

### 3.1 两层能力模型：Declared / Effective {#c-3-1}

| 层 | 类型 | 生命周期 | 作用 | 要求 |
|---|---|---|---|---|
| declared：引擎类的 `declared_capabilities` | `Capabilities` 实例，ClassVar（类级别静态量） | 免实例化、免鉴权即可读取 | 发现与展示 | MUST 是 class-level 静态；MUST NOT 依赖运行时配置 |
| effective：实例的 `effective_capabilities` | `Capabilities` 实例，实例属性（可选） | `__init__(config)` 后产生 | 运行时门控 | `effective ⊆ declared`（只能关闭已声明的能力）|

`--no-instantiate` 发现路径（CLI `show`、注册表查询）只读引擎类的 `declared_capabilities`。

### 3.2 层级结构与 mode 域 {#c-3-2}

能力树的顶层是**封闭的 mode 域**（`batch` / `streaming`），引擎不支持某 mode 即省略（§4 R1 fail-closed：省略 = 不支持）。mode 内按功能分组；不绑定 mode 的引擎全局能力放顶层。**mode 域与引擎全局能力 MUST 显式区分。**

```yaml
capabilities:

  # ── batch mode ──
  batch:
    language:
      runtime_override:     { role: requestable, supported }
      candidate_languages:  { role: requestable, supported, constraints: { role: constraints, max } }
    word_timestamps:        { role: requestable, supported, granularities: [word, segment, char] }
    guidance:
      prompt:               { role: requestable, supported, constraints: { role: constraints, max_tokens? } }
      phrase_hints:         { role: requestable, supported, constraints: { role: constraints, max_terms, max_chars_per_term, max_words_per_term } }
    diarization:            { role: requestable, supported, always_on: { role: trait, supported }, constraints: { role: constraints, max_speakers? } }

  # ── streaming mode ──
  streaming:
    language:               { ... }                         # MAY 与 batch 不同
    word_timestamps:        { role: requestable, supported, granularities: [word, segment, char] }
    guidance:                                               # MAY 与 batch 不同（约束/可变性）
      prompt:               { role: requestable, supported, constraints: { role: constraints, max_tokens? } }
      phrase_hints:         { role: requestable, supported, constraints: { role: constraints, max_terms, max_chars_per_term, max_words_per_term } }
      mutable_mid_stream:   { role: trait, supported }   # 中途可变 guidance（§RT 3.3；流式专有；默认 false=会话锁定）
    diarization:            { role: requestable, supported, always_on: { role: trait, supported }, constraints: { role: constraints, max_speakers? } }
    emits_partials:         { role: trait, supported }
    re_segments:            { role: trait, supported }   # 是否可能发 supersede 事件
    partial_stability:      { role: trait, supported }   # partial 事件是否可能携带非空 stable_text
    reconnect:              { role: trait, mode: seamless | lossy | unsupported }
    finality_level:         { role: trait, mode: final | closed }
    timestamps:             { role: trait, mode: native_frame_aligned | post_align | none }

  # ── 引擎全局正交能力 ──
  streaming_input:          { role: trait, supported }
  streaming_output:         { role: trait, supported }
  self_resamples:           { role: trait, supported }   # 引擎特性之一（§AI 3.2）；仅信息性，R7 仍以 accepted_sample_rates 为权威
```

同一功能（如 `language`、`guidance`）在 `batch` 和 `streaming` 下**分别声明**——同一引擎在不同模式下的能力可以不同。

清单中每个节点的 `role` 由该节点所属的类固定（§3.3），不是引擎可以选择的值：引擎声明标准节点时不必写 `role`，能力 JSON 文档照样把它写出来。能力 JSON 文档指 `Capabilities.to_protocol_dict()` 返回的字典，REST `GET .../capabilities` 回传的正是它：根对象之下，每个能力节点、每个存在的容器与 mode 域都带算好的 `supported`，缺席的 mode 域是 `null`（完整结构见 §4 R6）。它不是为了比对或计算哈希而规范化的 JSON。容器（`language`、`guidance` 这类只给节点分组的键）与 mode 域没有 `role`。

**`diarization.always_on`（特性 flag 节点，normative）。** `always_on` 是 `DiarizationCapability` 上的一个**特性 flag 节点**（`TraitFlagCapability`，`role` 为 `trait`），与 `self_resamples`（以及流式的特性 flag `emits_partials`/`re_segments`/`partial_stability`）同族——它描述引擎**做什么**（架构上不可关闭 diarization，未请求时也可能出现 speaker 标签），不授予应用可请求的任何东西。它**不进** `constraints`（§3.3：`constraints` 专用于机器可校验的约束，而 `always_on` 陈述的是引擎的一项特性）。

但它是一个**普通的可查询 flag 节点**，与 `self_resamples` 一致：`supports("<mode>.diarization.always_on")` 是有效查询路径；声明 supported 时它出现在 `iter_supported_paths()` 中；能力 JSON 文档统一为它注入 `supported` 布尔值；`covers()` 通过标准集合包含把「declared 未声明 → effective 声明」的变化当作漂移（declaration drift）拒绝。矛盾态 `supported=false ∧ always_on 声明 supported` 仍**不可表示**（建立 `DiarizationCapability` 对象时，校验器就拒绝它）。

`always_on` 与父节点 `diarization` 陈述的是两类事实，`role` 字段直接写明这一区别（§3.3），不需要特例：`diarization` 是 `requestable`，`supported=true` 表示应用可以请求说话人分离；`always_on` 是 `trait`，`supported=true` 表示引擎对每个请求都做说话人分离，所以应用没有请求时，结果里也可能出现 speaker 标签。结果模型规定未请求的数据不得填进结果，`always_on` 引擎在这条规则上被点名豁免，见 [§结果模型 TR.5](./transcription-result.md) 的具名豁免。豁免适用于架构上不可关闭的 joint 模型（如 joint ASR+diarization 解码器，speaker token 与文本 token 交织在同一输出序列）。**能关就必须关（normative）**：能够关闭 diarization 的引擎（原生 skip/disable 开关）MUST 在未请求时关闭；`always_on` 保留给架构上不可关的模型，MUST NOT 为省适配器工夫而声明（不可运行时验证，属声明诚实性义务，与 TR.3 的粒度声明诚实同类）。

### 3.3 节点形态 {#c-3-3}

每个能力节点采用三种固定形态之一。所有形态都可派生出统一的 `.supported` 布尔值，使 strict/best_effort 门控对所有节点一致：

| 形态 | 结构 | `.supported` 派生 | 适用场景 |
|---|---|---|---|
| **flag** | `{ supported: bool }` | 直接取值 | 简单支持/不支持，如 `emits_partials` |
| **bounded** | `{ supported: bool, constraints: { ... } }` | 直接取值 | 支持且有标准层机器可校验的约束，如 `candidate_languages` |
| **enum/mode** | `{ mode: Literal[...] }` | `supported := mode not in {"none", "unsupported"}` | 多种互斥实现级别，如 `reconnect` |

`constraints` 专用于标准层**机器可校验**的约束。自由描述性信息 MUST NOT 塞入节点；标准**无 blanket `metadata`**（已废弃）。

**空枚举语义（normative）。** bounded 节点上列举可选值的**枚举型**字段（如 `word_timestamps.granularities`）取空列表时语义为「**未列举 = 不约束（全部）**」，而非「不提供任何值」。但对标准 typed 节点这是**不可表示**态：典型如 `WordTimestampsCapability` 的校验器强制 `supported=true` 时 `granularities` MUST 非空（消除「supported 却未列举」的歧义——静默兑现一个未列举的粒度是 cardinal sin）。因此「空 = 全部」仅对 JSON 来源的 raw `x_*`/dict 节点（无 typed 校验器）可达，并仅用于收窄比较（`covers()`）：从「空（全部）」收窄到任意具体子集均合法。运行时参数门控**不**依赖此语义——支持的 `word_timestamps` 总是列举其 granularities，故请求值 MUST ∈ 已列举集合。

**enum/mode 强度序与 token 唯一性（normative）。** enum/mode 节点的合法收窄由**强度序**定义（如 `reconnect`：`seamless` > `lossy` > `unsupported`；`timestamps`：`native_frame_aligned` > `post_align` > `none`；`finality_level`：`closed` > `final`）——`effective` 的 mode MUST 是 `declared` 的同级或更弱级别，否则即放宽（违反 `effective ⊆ declared`）。该强度序按**裸 token 全局键控**（实现 `_MODE_REDUCTIONS`），故**不变量**：同一 major 内**新增**的标准 enum/mode 节点 MUST NOT 复用既有 token 而赋予**不同**的强度序（当前三族 token 互不相交）。未登记于强度序表的 token（含 `x_*` 实验节点的自定 token、未来未知 token）在收窄比较中 **fail-closed**（任何变化一律视为放宽拒绝）。

**节点用途 `role`（normative）。** 形态说明 `supported` 怎么得出，`role` 说明节点陈述的是哪一类事实。本节说到三类位置。**能力节点**陈述一项功能，带 `supported` 或 `mode`；它下面仍可以挂子节点，如 `diarization` 下的 `always_on` 与 `constraints`。**`constraints` 子模型**存放一个功能的约束，它不是能力节点：没有 `supported`，`supports()` 对它的路径返回 `False`。**容器**只给节点分组，如 `language`、`guidance`；mode 域与根对象也只分组。存在的容器与 mode 域在 `supports()` 下返回 `True`，在能力 JSON 文档里带 `supported: true`（§4 R6），这只表示它们存在。每个标准能力节点带 `role` 字段，取 `requestable` 或 `trait`；每个 `constraints` 子模型带 `role: "constraints"`；容器、mode 域与根对象不带 `role`，它们只给节点分组，不陈述事实。`x_*` 节点只在声明写了 `role` 时才带（§4 R4）。三个取值（实现：`CapabilityRole`）：

| `role` | 含义 | 标准节点 |
|---|---|---|
| `requestable`（可请求） | 应用可以在请求里要求的功能；`supported=true` 表示可以要求。标准节点通过一个 `RuntimeParams` 字段要求，如 `diarization`、`word_timestamps`；每个节点对应哪个字段，见 [§Runtime 参数 3.1](./runtime-parameters.md) 表。 | 各 mode 的 `language.runtime_override`、`language.candidate_languages`、`word_timestamps`、`guidance.prompt`、`guidance.phrase_hints`、`diarization` |
| `trait`（特性） | 引擎的一项特性、行为或承诺，任何标准 `RuntimeParams` 字段都不请求它，如 `streaming_input`（接受增量音频）、`emits_partials`（会发中途结果）、`finality_level`（对 `final` 事件的承诺）、`diarization.always_on`（每个请求都做说话人分离）。被支持的 `trait` 节点告知一项事实，不授予任何可请求的东西。 | 其余全部能力节点：引擎全局的 `streaming_input`、`streaming_output`、`self_resamples`；各 mode 的 `diarization.always_on`；流式的 `guidance.mutable_mid_stream`、`emits_partials`、`re_segments`、`partial_stability`、`reconnect`、`finality_level`、`timestamps` |
| `constraints`（约束） | 一个可请求功能的约束，即放在该功能节点 `constraints` 对象里、机器可以检查的上限：`language.candidate_languages.constraints.max`（一次请求最多列几个候选语言）、`guidance.prompt.constraints.max_tokens`（prompt 最多几个 token，按估算）、`guidance.phrase_hints.constraints` 的 `max_terms`、`max_chars_per_term`、`max_words_per_term`（词条数、每条字符数、每条词数的上限）、`diarization.constraints.max_speakers`（最多几个说话人）。 | 每个 `constraints` 子模型（实现：各 `*Constraints` 类） |

每个节点类固定一个用途，与形态无关：同为 flag 形态，`TraitFlagCapability` 固定为 `trait`，`LanguageOverrideCapability` 固定为 `requestable`。所以 `language.runtime_override` 有自己的节点类 `LanguageOverrideCapability`：这个字段的类型就是它，放一个 `TraitFlagCapability` 进去无法通过校验。引擎声明标准节点时不必填写 `role`；填了与节点类不符的值，建立这个节点对象时，pydantic 的校验就拒绝它。容器带 `role` 同样被拒绝，分两种情形：声明输入给容器写了 `role` 键，这个键是未知键，建立容器对象时校验失败；有人定义容器子类、把 `role` 声明为字段，定义这个类时就抛 `TypeError`，带默认值也一样。所以容器在 Python 里和 wire 上（即能力 JSON 文档里，§4 R6）都不陈述用途。引擎 MUST 让 declared 与 effective 两层同一路径的 `role` 相同。`covers()` 是检查 `effective ⊆ declared`（§3.1）的方法；两层同一路径的 `role` 不同时，不论节点是否被支持、不论从哪个用途改成哪个用途，`covers()` 都拒绝：改变用途就改变了 `role_at()` 与 `can_request()` 的回答，任何方向都不算收窄。

**`requestable` 与参数门控一一对应（normative）。** 门控指标准层在请求到达引擎之前，按生效能力检查请求里的参数，不支持的参数按 strict/best_effort 策略抛错或丢弃并附 diagnostic（[§Runtime 参数](./runtime-parameters.md) R2）。[§Runtime 参数 3.1](./runtime-parameters.md) 表中「Capability 路径」一列列出的节点，正是全部 `requestable` 标准节点：该列的每个节点门控一个可移植请求字段（`RuntimeParams` 中跨引擎通用的标准字段），且是 `requestable`；每个 `requestable` 标准节点也都在该列。其中 `language.candidate_languages` 由 [§语言选择](./language-selection.md) R3 门控：不支持时，请求的候选语言列表归为 `None` 并附一条 diagnostic，从不抛错。其余由 [§Runtime 参数](./runtime-parameters.md) R2 门控。合规套件双向检查这一对应：

- 正向：对引擎声明的每个 mode，如果某个门控字段对应的节点不是 `requestable`，报错 `gate_target_not_requestable`。
- 反向：能力树里 `x_*` 子树之外的每个节点，包括根对象下的节点，只要 `role_at()` 返回 `requestable`，又不是某个已声明 mode 下该列的节点，就报错 `requestable_node_ungated`，不论它是否被支持。该列的路径都在 mode 之下，所以根对象下的 `requestable` 节点总会报错。反向检查与 `role_at()`、`can_request()` 认同一批节点，所以以字典声明的节点陈述的 `role` 也算。在 `x_*` 之外，这样的节点只会出现在引擎改动了标准树的时候，例如用子类或 `model_construct()` 让某个字段存放普通字典。

只查正向会留下漏洞，情形有两种，反向检查都能发现：

- 标准将来新增一个 `requestable` 节点和对应的 `RuntimeParams` 字段，却忘了在门控表里加一行。这时 `can_request()` 回答 `True`，而这个字段的值不经标准层检查就送到引擎；不支持这个功能的引擎可能静默忽略它。
- 某个引擎在 `x_*` 之外的标准路径上自己加了一个 `requestable` 节点。没有任何标准请求字段能要求它，所以 `can_request()` 对一个谁也请求不到的功能回答 `True`，照这个答案生成的 UI 会画出一个没有作用的控件。合规套件的错误信息要求作者把这个节点移到 `x_<vendor>_<feature>` 之下，并通过 `provider_params` 接受对它的请求。

`role` 只有这三个取值，没有 `observation`（观测：随宿主机器或环境变化的度量）。能力声明是静态的，来自引擎类；观测在两台机器上给出不同答案，两者生命周期不同。所以硬件事实与模型卡（介绍模型本身的说明文档）事实不进能力树，由能力树之外的声明表面承载，即引擎类上的其他静态声明，如 Properties 与 `declared_metadata`（[§推理工件生命周期](./artifact-lifecycle.md)）。节点上出现 `observation` 即为缺陷（决策记录：`capability-kinds`，docs/internal/feat_plan/）。

**可请求功能与特性分为两个节点（normative）。** 有的功能既能由应用请求，又可能被某些引擎无条件施加，如 punctuation（加标点）与 ITN（逆文本规范化，例如把「二零二六」写成「2026」），二者在 [§Runtime 参数 R6](./runtime-parameters.md) 中预留。为这样的功能定义标准节点时，标准 MUST 用两个节点表达，不把两种意思压进一个节点：一个 `requestable` 的功能节点，加一个 `trait` 子节点，模式同 `diarization` 与 `diarization.always_on`（§3.2）。这条要求针对的是规范将来新增的节点。`trait` 子节点只能在父节点被支持时被支持，由建立父节点对象时的校验保证（同 `DiarizationCapability`）；否则引擎可以声明自己总在施加一个它并不支持的功能。

## 4. 行为（规范） {#c-4}

### C R1 缺失即不支持 (fail-closed) {#c-r1}

应用 MUST 将能力树中**缺失的键**视为**不支持**。省略整个 `streaming` 域 = 不支持 streaming。

### C R2 容忍解析未知键 {#c-r2}

能力容器 MUST 宽容解析未知键（忽略并继续，不报错）。这使新版引擎能被旧版应用安全解析。**容忍的是键的集合，值的空间 MUST 闭合**：任何未知键（未来标准字段或 `x_*` 扩展——后文 R4）的**值** MUST 处于 JSON 值空间（嵌套对象/数组/字符串/数/布尔/null，且**非有限**数非法）——能力树是 Python/wire 同一协议的两次呈现（G.5.2），构造期接受一个 JSON 文档无法承载的值（任意对象、NaN/Inf）会让两层模型在 wire 投影时才**响亮失约**（参考实现：构造期 before-validator 按 `dict[str, JsonValue]` 校验并存入规范化后的值；非 JSON 值**构造期 fail-loud**，绝不把投影失败留给响应路径）。**键域同受 §TR.1 键域规则约束**：容忍的未知键 MUST 是**精确 `str`**（递归至任意深度），**任何**非字符串键构造期 fail-loud，绝不 coerce——宽松 `dict[str, …]` 校验会把 `bytes` 键**解码成其 `str` 拼写**，归并时该洗白后的键会**覆写同名声明字段**（`{b"supported": True}` 静默改写 `supported=False`——正是能力门控绝不能产生的 silent wrong result）或凭空铸出输入从未拼写的 `x_*` 扩展键（参考实现：与 results 层 wire 槽位共用 `contract.results.require_json_string_keys`，先于值 adapter 执行）。

> R1 和 R2 是一对**不对称规则**：缺失键 → 安全假定不支持；多出的未知键 → 安全忽略。共同保证向前兼容。

### C R3 additive-within-major {#c-r3}

同一 major 版本内，能力键只能**新增**，不能修改语义或删除（改/删 ⇒ major 升级）。**无 per-feature `version`**——兼容由协议大版本号统管。

### C R4 实验能力 `x_*` {#c-r4}

保留 `x_<vendor>_<feature>` 命名空间供实验性能力。`x_*` 节点在能力树里遵守与标准节点相同的查询与收窄规则：缺失即不支持（R1），effective 只能收窄 declared（§3.1）；对 `x_*` 功能的请求则走 `provider_params`，标准层不对它做参数门控。提升为标准能力时 MUST 去掉 `x_` 前缀（遵循 RFC 6648）。`x_*` 节点可以用 `role` 键陈述用途（§3.3），这是引擎需要自己写 `role` 的唯一场合。只有带 `supported` 或 `mode` 的 `x_*` 字典才是节点；只用来分组的 `x_*` 字典不陈述用途，它即使写了 `role` 键也被忽略，不报错。节点上的 `role` 只认三个取值的精确拼写，缺失或其他值都视为不陈述用途：`role_at()` 返回 `None`，`can_request()` 返回 `False`（fail-closed）。可请求的 `x_*` 功能通过 `provider_params`（引擎自己的逃生舱参数，[§Runtime 参数 3.2](./runtime-parameters.md)）请求，没有对应的 `RuntimeParams` 字段，所以 §3.3 的门控对应检查跳过 `x_*` 子树。

### C R5 点路径查询：`supports()`、`can_request()`、`role_at()` {#c-r5}

应用通过这三个点路径查询读取能力，MUST NOT 手动遍历能力树或捕获缺键异常。三者是能力树对象的方法。declared 与 effective 两层都是 `Capabilities` 类的实例，向哪一层查询就按哪一层作答：declared 层（引擎类的 `declared_capabilities`）回答引擎类声明了什么，用于发现与 UI 生成；effective 层（实例的 `effective_capabilities`，§3.1 中为可选的实例属性）回答已构造的实例在当前配置下支持什么。引擎实例本身只提供 `engine.supports(path)`，它按生效能力作答；`can_request()` 与 `role_at()` 要在能力树上调用。

- `supports(path)` 是唯一的「是否支持」查询。缺失路径返回 `False`（R1 的体现）。
- `can_request(path)` 是唯一的「能否请求」查询：仅当节点被支持**且** `role` 为 `requestable` 时返回 `True`；被支持的 `trait` 节点、`constraints` 子模型、容器、缺失路径一律返回 `False`（fail-closed）。`supports()` 为 `True` 不表示可以请求：`supports("streaming.re_segments")` 只说明引擎可能发 `supersede` 事件，没有参数能要求它。
- `role_at(path)` 返回节点的 `role`（§3.3）：能力节点返回 `requestable` 或 `trait`，`constraints` 子模型返回 `constraints`；容器、mode 域、缺失路径，以及没有可识别 `role` 的 `x_*` 节点返回 `None`。用途与是否支持无关：不被支持的节点照样有用途。所以 `role_at()` 不能代替 `supports()`：一个功能显式声明为不支持时有用途，被省略时返回 `None`，两者对应用都表示不支持（R1）。

### C R6 能力 JSON 文档 {#c-r6}

`capabilities` 在 Python 侧是 typed pydantic 树；REST `GET .../capabilities` 暴露能力 JSON 文档（能力树对外的 JSON 形式，跨语言客户端读的就是它），每个节点（能力节点 + **存在的容器/mode 域**）带（派生的）`supported` 字段。enum/mode 节点本身只有 `mode`，服务端在能力 JSON 文档里替它算出 `supported` 并写入，这样任何语言的客户端都能在每个节点上读同一个 `supported` 字段判断是否支持，而不必知道哪些 `mode` 取值表示不支持；实现见 `Capabilities.to_protocol_dict()`。结构契约（跨语言客户端 MUST 可依赖）：**根对象本身不带 `supported`**（它是所有 mode 的容器，非能力）；**缺席的 mode 域序列化为 `null`**（fail-closed，等价于不支持）；`constraints` 等约束子模型非能力节点，**不注入** `supported`（只保留其约束字段与 `role`）；**每个标准能力节点带 `role`**（`requestable` 或 `trait`），**每个 `constraints` 子模型带 `role: "constraints"`**，容器、mode 域与根对象**不带 `role`**（带 `role` 的容器一律被拒，见 §3.3）——客户端看到一个对象没有 `role`，就把它读作「这个路径只给节点分组，不陈述事实」。`x_*` 节点只在声明写了 `role` 时才带，客户端按 R4 读它。

`role` 是 wire 上的数据，不只是 Python 方法的返回值。wire 指跨进程、跨语言传输的那一侧，这里就是能力 JSON 文档：非 Python 客户端调用不到 `can_request()`，它读能力 JSON 文档里的 `role` 与 `supported`。用 pydantic 从 `Capabilities` 生成 JSON Schema 时，serialization 模式（`model_json_schema(mode="serialization")`）描述输出的 JSON。这份 schema 中，每个节点类的定义都把 `role` 列为 required 属性，其 `const`（JSON Schema 中「只能取这一个值」的关键字）是该类固定的那一个值。原因是能力 JSON 文档写出每个字段（含默认值），所以这份 schema 把各个类的每个字段都列为 required；描述输入的 validation 模式 schema 不把带默认值的 `role` 列为 required。这份 schema 只描述类的字段：能力 JSON 文档给每个存在的容器与 mode 域、每个 enum/mode 节点注入的派生 `supported` 由生成 JSON 的代码另外写出，不是任何类的字段，所以 schema 里没有它（例如 `FinalityCapability` 的定义只有 `role` 与 `mode`）。因此这份 schema 不是能力端点完整的 wire schema。能力端点完整的 wire schema，即足以用来生成客户端的那一份，留给路线图（#27）第 29 项（wire 形式化）。

### C R7 Capabilities 与 Properties 边界（定死一处家） {#c-r7}

| 判定标准 | 归属 | 示例 |
|---|---|---|
| 只有当功能 X 被支持时才有意义的约束 | X 的能力节点 `constraints` | `batch.language.candidate_languages.constraints.max` |
| 引擎固有 I/O 边界值 | Properties | `accepted_sample_rates`、`max_file_size` |
| 转写请求之外的静态生命周期/运营事实（不 gate 任何 runtime 参数） | `declared_metadata`（[§推理工件生命周期](./artifact-lifecycle.md)） | `declared_metadata.artifacts.supports_explicit_acquisition` |

据此 **`max_candidate_languages` 已从 Properties 移入** `capabilities.<mode>.language.candidate_languages.constraints.max`。

第三行的裁决标准是**消费场景**而非「是否被 gate」——能力树本就含仅信息性的 `trait` 节点（`self_resamples` 等）。工件声明被排除出能力树，是因为它描述转写请求之外的**管理操作**：放入能力树会让 `supports()` 覆盖非推理操作（决策记录：`engine-metadata-surface`，docs/internal/feat_plan/）。

## 5. 示例 {#c-5}

**查询 streaming 模式是否支持 phrase_hints 引导：**

假设引擎声明中 `streaming.guidance` 下没有 `phrase_hints` 键：

```python
engine.supports("streaming.guidance.phrase_hints")  # → False（R1 fail-closed）
engine.supports("batch.guidance.phrase_hints")  # → True
engine.supports("streaming_input")  # → True（顶层正交能力）
```

如果应用在 streaming 下传入 `phrase_hints`，strict 抛 `UnsupportedFeatureError`；best_effort 忽略并返回 diagnostic。

**effective 能力收窄：** 引擎声明 `batch.word_timestamps.supported=true`，但用户未配 `forced_aligner` → `effective_capabilities` 中该项为 `false`。引擎类的 `declared_capabilities` 不变（CLI/注册表仍显示"支持"），运行时门控拒绝该请求。子集不变量保持。

## 6. 附注与理由 {#c-6}

- **废弃三套旧系统**：`supports_*`（无分域、无约束）、`FeatureFlag`（无法表达 batch/streaming 差异）、`feat_flag`（per-feature version 无用——协议兼容是大版本全有或全无）。统一层级树是三者的超集。
- **fail-closed 而非 fail-open**：声明不完整的引擎不会被误认为支持所有功能。应用可放心依据 `engine.supports()` 做决策。
- **边界规则（R7）**：消除「同一约束两个真相源」的歧义——约束与它所限制的功能始终同住。
- **砍掉 blanket `metadata`**：无已知用例、鼓励非结构化信息、破坏机器可读性。需要时可通过 additive-minor 以结构化字段添加。
