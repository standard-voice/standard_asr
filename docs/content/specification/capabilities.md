---
title: 能力声明与查询
description: 引擎支持什么、应用可以请求什么，以及实例如何按配置收窄能力。
lang: zh-Hans
---

# 能力声明与查询 — NORMATIVE {#capabilities}

## 1. 应用该查什么 {#c-1}

在字幕界面上，应用需要决定能否显示中间结果，以及要不要让用户勾选词级时间戳。前者取决于引擎会发什么事件，后者取决于应用能否请求某个功能。

- `supports("streaming.emits_partials")` 告诉应用引擎是否会发 `partial`。
- `can_request("streaming.word_timestamps")` 告诉应用能否请求时间戳。若要请求具体粒度，还要检查 `granularities`。
- `role_at("streaming.word_timestamps")` 告诉应用这个节点的用途。即使该引擎不支持时间戳，这个已存在的标准节点仍然表示一个可请求的功能。

三种查询都在 `Capabilities` 对象上执行。[R5](#c-r5) 说明如何选取查询对象和解释返回值。

## 2. 能力树、节点与路径 {#c-2}

能力树按转写模式分组。`batch` 对应 `transcribe` 和 `transcribe_async`，`streaming` 对应 `start_transcription`。同一个功能可能只在某种模式下可用。覆盖整个引擎的特性放在根对象下，与模式并列。

点路径（dot path）从模式或全局特性开始，用点分隔各层，不加 `capabilities.` 前缀。例如，`batch.language.runtime_override` 表示本次批量转写能否覆盖默认语言。

`language` 这样的容器只给节点分组。能力节点描述具体功能，带 `supported` 或 `mode`。它还可以有子节点，例如 `diarization.always_on`。约束子模型（`constraints`）给出某个功能的限制。三者的查询结果不同。

## 3. 如何声明能力 {#c-3}

### 3.1 类声明和实例的生效能力 {#c-3-1}

`declared_capabilities: ClassVar[Capabilities]` MUST 是类上的静态声明，MUST NOT 依赖运行时配置。无需构造引擎或提供鉴权信息即可读取。注册表解析出引擎类后，应用可以用这份声明展示可选功能。`standard-asr show` 与 `GET /v1/capabilities/{model}` 同样读取类声明。

实例可以提供同类型的 `effective_capabilities`。它只允许收窄类声明，即 `effective ⊆ declared`。例如，对齐器未配置时，实例可以关闭声明中的词级时间戳。类声明保持不变。实际请求根据实例的生效能力检查。

Python 的 `EngineBase` 默认返回声明能力，插件可以覆盖 `effective_capabilities` 属性。直接实现 `StandardASR` 的引擎不必提供此属性，但要提供反映实例能力的 `supports(path)`。合规检查会对提供生效能力的实例检查 `declared_capabilities.covers(effective_capabilities)`。

### 3.2 完整的标准路径 {#c-3-2}

模式和全局特性 MUST 明确区分。当前只有 `batch` 和 `streaming` 两个标准模式。不支持的模式省略。`job` 保留到以后主版本扩展。以下路径中的 `<mode>` 分别代入 `batch` 和 `streaming`。

#### 应用可以请求的功能 {#requestable-paths}

以下六个节点的 `role` 都是 `requestable`。语言选项在两种模式下 MAY 不同。引导内容和限制也 MAY 不同。传入参数及其校验见 [RT §3.1](./runtime-parameters.md#rt-3-1)。

| 相对 `<mode>` 的路径 | 能请求什么 | 可选值或数量限制 |
| --- | --- | --- |
| `language.runtime_override` | 用 `language` 覆盖默认语言 | 可选语言见 [LANG R4](./language-selection.md#lang-r4) |
| `language.candidate_languages` | 限定自动检测范围 | `constraints.max` 个候选项 |
| `word_timestamps` | 时间戳 | `granularities` 列举 `word`、`segment`、`char` 中可用的值 |
| `guidance.prompt` | 自由文本提示 | `constraints.max_tokens` 个估算的词元 |
| `guidance.phrase_hints` | 提示词条 | `constraints` 下的 `max_terms`、`max_chars_per_term`、`max_words_per_term` |
| `diarization` | 说话人分离 | `constraints.max_speakers` 个说话人 |

这些数量上限如果存在都取正整数。候选语言的 `constraints` 可以省略，给出时 `max` 必填。其他约束中的上限可各自省略。`max_speakers` 描述引擎上限，当前请求不指定人数。

#### 引擎的特性和承诺 {#trait-paths}

以下节点的 `role` 都是 `trait`。它们没有对应的标准请求字段。

- 根对象下有 `streaming_input`（接受增量音频）、`streaming_output`（转写完成前逐步返回结果）和 `self_resamples`（内部重采样）。声明任一流式能力可用时，都要提供 `streaming` 域。两项流式能力还决定[能否用某个入口](./streaming.md#st-3-2)。`self_resamples` 不能放宽[采样率要求](./audio-input.md#ai-r7)。
- 两种模式都有 `diarization.always_on`，表示是否始终进行说话人分离。
- 仅 `streaming` 下有 `guidance.mutable_mid_stream`、`emits_partials`、`re_segments`、`partial_stability`、`reconnect`、`finality_level` 和 `timestamps`。它们分别说明引导能否中途改变、是否发中间结果、能否替换分段、能否给出稳定前缀、如何重连、最终结果的保证和时间戳来源。见 [ST §9](./streaming.md#st-9)。

#### 始终进行说话人分离 {#diarization-always-on}

`diarization` 表示应用能否请求说话人分离。`diarization.always_on` 表示引擎即使没有收到请求也会执行。两者可以同时成立，例如说话人标记和文本在同一次解码中产生，模型无法单独关闭标记。这类引擎可以返回未请求的说话人标签，见 [TR.5](./transcription-result.md#tr-5)。

有关闭选项的引擎 MUST 在未请求时关闭说话人分离，MUST NOT 为了简化适配就声明 `always_on`。标准层无法在运行时判断原生模型是否真的无法关闭。`DiarizationCapability` 校验器拒绝父节点不支持而 `always_on.supported=True` 的声明。

`always_on` 是 `TraitFlagCapability`。和 `self_resamples` 一样，它能通过 `supports()` 查询，支持时列入 `iter_supported_paths()`。JSON 文档给出 `supported`，`covers()` 拒绝实例擅自开启它。它没有放在 `constraints` 中，因为它不限制某个请求值。

### 3.3 节点的形态和用途 {#c-3-3}

#### 如何得到 `supported` {#capability-shapes}

- 开关（flag）直接使用布尔值 `supported`，例如 `emits_partials`。
- 有约束的节点（bounded）也直接使用 `supported`，另给出限制或枚举值，例如候选语言和时间戳粒度。
- 枚举模式（enum/mode）由 `mode` 推导。值为 `none` 或 `unsupported` 表示不支持，其他合法值表示支持。

`constraints` 只放机器可以检查的限制。自由描述 MUST NOT 塞入节点。标准没有通用的 `metadata` 字典。

#### 如何解释 `role` {#capability-roles}

`role` 表明用途，与形态无关。能力节点用 `requestable` 表示可以请求的功能，用 `trait` 表示引擎行为。约束子模型的 `role` 为 `constraints`。根对象、模式和其他标准容器没有 `role`。随机器而变的观测值不属于这棵树，没有 `observation` 这一用途。

每个标准节点类固定一个用途，作者可以省略 `role`，写错则校验失败。例如，同为开关，`LanguageOverrideCapability` 固定为 `requestable`，不能用 `TraitFlagCapability` 填入 `language.runtime_override`。给容器传入 `role` 会导致校验失败。容器子类即使把 `role` 声明成带默认值的字段，也会在定义类时抛 `TypeError`。实验节点见 [R4](#c-r4)。

#### 怎样才算收窄 {#capability-narrowing}

实例可以关闭功能，不能启用声明以外的功能。对两层都有的路径，引擎 MUST 保持 `role` 相同。即使节点不受支持，改变用途也会改变 `role_at()` 的答案。

对于两层都支持的节点，生效上限不能高于声明上限，不能删除已有的有限上限。生效粒度只能取声明粒度的子集。声明支持时间戳时，`WordTimestampsCapability.granularities` MUST 非空且不能重复。请求的粒度 MUST 属于列举的集合。

没有类型校验器的扩展字典在比较范围时可以用空枚举表示不设限。因此可以从空列表收窄到任一明确的子集。这个约定只用于比较，不用于检查标准时间戳请求。Python 的 `covers()` 会把声明端的空列表当作不设限，但当前也会放过扩展节点从具体列表变到空列表的情况。插件不能依赖这项遗漏扩大能力。

生效的枚举模式 MUST 与声明同级或更弱。以下各行按从强到弱排列。

| 节点 | 允许收窄的方向 |
| --- | --- |
| `streaming.reconnect` | `seamless` → `lossy` → `unsupported` |
| `streaming.timestamps` | `native_frame_aligned` → `post_align` → `none` |
| `streaming.finality_level` | `closed` → `final` |

强度顺序按模式值全局查找（`_MODE_REDUCTIONS`），同一主版本内新增的标准节点 MUST NOT 复用已有的值却赋予不同顺序。三组值目前没有交集。未登记的模式值（包括实验值）不能在收窄时更换，因为无法证明新值更弱。实现只对仍受支持的路径比较模式。

#### 请求字段与能力的对应关系 {#capability-gates}

[RT §3.1](./runtime-parameters.md#rt-3-1) 中受能力控制的标准请求字段与全部标准 `requestable` 节点一一对应。候选语言由 [LANG R3](./language-selection.md#lang-r3) 单独处理，不支持时对非空候选列表给出诊断。其他参数按 [RT R2](./runtime-parameters.md#rt-r2) 处理。

合规检查从两个方向核对这种对应关系。

1. 对每个声明的模式，参数检查指向的节点都要是 `requestable`，否则报 `gate_target_not_requestable`。
2. 遍历整棵树，包括根对象下的路径、字典节点和不支持的节点。跳过 `x_*` 子树。若 `role_at()` 返回 `requestable`，却没有对应的标准请求字段，报 `requestable_node_ungated`。例如，所有标准请求路径都属于某个模式，在根对象下新增 `requestable` 节点就会触发这个错误。

这样既能发现未经检查就送到引擎的参数，也能发现界面允许用户选择、却没有参数能提交的选项。

将来若新增的功能既可请求又可能始终启用，标准 MUST 分成一个 `requestable` 父节点和一个 `trait` 子节点。子节点只有在父节点受支持时才能受支持，由父节点校验。预留的标点和逆文本规范化（如把「二零二六」写作「2026」）适用这条规则，见 [RT R6](./runtime-parameters.md#rt-r6)。

## 4. 查询和兼容性规则 {#c-4}

### C R1 缺失即不支持 {#c-r1}

应用 MUST 把能力树中缺失的路径视为不支持。省略整个 `streaming` 域表示不支持流式转写。反过来，即使该域存在，也要分别查询 `streaming_input` 和 `streaming_output` 来选择入口。

### C R2 读取未知键 {#c-r2}

能力容器 MUST 接受未知键，继续读取已知部分。Python 会保留额外的 JSON 数据。未知键如果没有 `x_` 前缀，旧版本的查询接口不会把它当作能力。这样，新引擎加入的字段可以随文档传递，旧应用也不会启用自己无法解释的功能。

允许的值 MUST 限于 JSON。未来标准字段和实验扩展的值 MUST 是对象、数组、字符串、有限数、布尔值或 `null`。在任意嵌套深度，对象的键 MUST 是类型恰为 `str` 的字符串，不能自动转换。具体键规则同 [TR.1](./transcription-result.md#tr-1)。

在构造时先检查键，再校验并保存 JSON 值。这样既能拒绝 NaN、无穷大和任意 Python 对象，也能防止 `b"supported"` 被转换成字符串后覆盖现有的 `supported` 字段。容器的保留键和点路径分隔符限制仍然适用。

### C R3 版本演进 {#c-r3}

同一主版本内能力键只能新增。删除键或改变已有语义需要新主版本。各功能不在能力树上单独声明 `version`。稳定前各 `0.MINOR` 系列的兼容边界及功能最低版本由 [AR.1](./protocol-version.md) 规定。

### C R4 实验能力 `x_*` {#c-r4}

插件用 `x_<vendor>_<feature>` 表示实验能力。缺失即不支持，实例只能收窄类声明。对实验功能的请求通过 [`provider_params`](./runtime-parameters.md#rt-3-2) 传入，不受标准请求字段的能力检查。提升为标准能力时 MUST 去掉 `x_` 前缀，见 [RFC 6648](https://www.rfc-editor.org/rfc/rfc6648)。

扩展字典只有带 `supported` 或 `mode` 时才是能力节点。若有 `supported`，只有布尔值 `true` 表示支持，`mode` 不会覆盖显式的 `false`。只有 `mode` 时，字符串值除 `none` 和 `unsupported` 外都表示支持。只有分组作用的扩展字典本身不表示支持，其中的子节点仍可查询。

作者可以在扩展节点上写 `role`，只识别 §3.3 的三个精确值。缺失、拼写不符，或只给分组字典写 `role` 时，不因此报错，`role_at()` 返回 `None`，`can_request()` 返回 `False`。

可查询的扩展键名不能含点。这条限制从 `x_*` 键开始，覆盖其下连续嵌套的所有字典键。列表元素内部的数据和不可查询的未知字段可以保留形如 `"v1.2"` 的键。

### C R5 点路径查询 {#c-r5}

应用使用下列接口判断能力，MUST NOT 自行遍历树或捕获缺键异常。查类声明得到预设能提供的功能，查生效能力得到当前实例的答案。

| 接口 | 返回值 |
| --- | --- |
| `supports(path)` | 节点受支持时为 `True`。标准容器和模式存在时也为 `True`，只表示分组存在。约束、标量和缺失路径为 `False`。 |
| `can_request(path)` | 仅当节点受支持且用途为 `requestable` 时为 `True`。仍须遵守该节点的限制。 |
| `role_at(path)` | 返回节点用途，和是否支持无关。容器、模式、缺失路径及未声明可识别用途的扩展节点返回 `None`。 |

引擎实例提供 `engine.supports(path)`，按生效能力作答。另两个查询要在能力树对象上调用。`supports("streaming.re_segments")` 为真时，引擎可能发 `supersede`，并没有一个请求字段可以要求它这样做。

判断用途时要考虑 Python 的默认值。声明 `batch` 域后，即使作者没有给出 `word_timestamps`，模型也会补上 `supported=False` 的标准节点。该路径的用途仍是 `requestable`。若连 `batch` 域也不存在，同一路径的用途就是 `None`。两种情况下都不能请求时间戳。

需要查看类型化节点的详细限制时可以用 `node_at(path)`。容器、约束子模型和原始扩展字典不会由此返回。`iter_queryable_paths()` 枚举可查询的对象路径，包括不支持的节点。`iter_supported_paths()` 枚举受支持的路径和存在的标准容器，跳过未启用的标准节点的子树，但会进入扩展分组字典。

### C R6 能力 JSON 文档 {#c-r6}

`Capabilities.to_protocol_dict()` 生成 `GET /v1/capabilities/{model}` 返回的 JSON 文档。标准层 MUST 提供以下结构，使其他语言的客户端能直接读出 `supported` 与 `role`。

- 根对象不带 `supported` 或 `role`。缺席的标准模式为 `null`。
- 存在的标准容器与模式带 `supported: true`，没有 `role`。
- 每个标准能力节点都带 `supported` 和 `role`。枚举模式同时保留 `mode` 并算出 `supported`。
- 约束子模型保留各项限制和 `role: "constraints"`，不增加 `supported`。
- 扩展字典按 R4 解读。只有作者写了 `role` 才有这个键，不能根据是否有 `role` 来判定扩展是分组还是能力。

实现限制：请勿向根对象或约束子模型额外传入 `supported`。Python 目前会保留这个键，但不会用它判断支持与否。例如，传入 `{"supported": true}` 后，根对象仍会带着这个键输出。给已知的分组或枚举模式传入同名键时，输出则以计算结果为准。

这是供客户端读取的文档，不保证有适合逐字节比较或计算哈希的固定编码。

Python 的 `Capabilities.model_json_schema(mode="serialization")` 描述声明类的输出字段，包含默认值，所以这些字段都列在 `required` 中。节点的 `role` 还有 `const` 指明唯一合法值。输入校验用的 schema 则允许省略带默认值的 `role`。

不能把这个 schema 当成完整的端点说明。它不列出容器和枚举模式在输出时额外得到的 `supported`。例如，`FinalityCapability` 的定义只有 `role` 和 `mode`。Python 的流式引导字段也按基类 `GuidanceCapabilities` 描述，而实际文档还会给出 `mutable_mid_stream`。用于生成客户端的完整端点 schema 属于路线图 #27 第 29 项。

### C R7 信息放在哪里 {#c-r7}

- 只有启用某项功能才有意义的限制放在该节点的 `constraints`。例如，旧的 `max_candidate_languages` 已移到 `<mode>.language.candidate_languages.constraints.max`。
- 固定的输入输出边界放在 `properties`，如 `accepted_sample_rates` 和 `max_file_size`。
- 转写之外的管理操作放在 `declared_metadata`，如 [`artifacts.supports_explicit_acquisition`](./artifact-lifecycle.md#ar-section-3-2)。

判断依据是这条信息描述的操作。即使没有请求字段，`self_resamples` 仍然描述转写行为，所以属于能力树。硬件信息和模型卡放到能力树之外，随环境变化的观测值也不写入静态能力声明。

## 5. 示例：只在批量模式下支持提示词条 {#c-5}

```python
from standard_asr.engine import Capabilities

caps = Capabilities.model_validate(
    {
        "batch": {"guidance": {"phrase_hints": {"supported": True}}},
        "streaming": {"emits_partials": {"supported": True}},
        "streaming_input": {"supported": True},
        "streaming_output": {"supported": True},
    }
)

assert caps.can_request("batch.guidance.phrase_hints")
assert caps.supports("streaming.guidance")
assert not caps.supports("streaming.guidance.phrase_hints")
assert caps.supports("streaming_input")
assert caps.role_at("streaming.emits_partials") == "trait"
assert not caps.can_request("streaming.emits_partials")
```

引擎接受增量音频，也会发出中间结果。流式的 `guidance` 分组存在，但没有启用提示词条。按默认引导策略，在流式请求中提供 `phrase_hints`，`strict` 会抛 `UnsupportedFeatureError`，`best_effort` 会丢弃该选项并返回诊断。主动选择降级时的规则见 [RT R4](./runtime-parameters.md#rt-r4)。

## 6. 早期设计中的名称 {#c-6}

早期原型分别使用 `supports_*` 布尔字段、`FeatureFlag` 枚举和 `feat_flag` 字典。当前协议统一使用上述能力树。应用可按模式查询同一功能，只需在一个节点读取支持情况、用途和限制。
