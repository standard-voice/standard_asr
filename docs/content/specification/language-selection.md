---
title: 语言选择
description: 默认语言、单次请求的覆盖值、自动检测和候选语言的优先级。
lang: zh-Hans
---

# 语言选择 — NORMATIVE {#language-selection}

## 1. 引擎用哪种语言转写 {#lang-1}

配置决定引擎的默认语言。引擎可以允许应用在每次转写时另选语言，也可以在初始化后固定语言。选择 `auto` 表示让引擎从音频中识别语言。这时才能用候选语言列表限制识别范围。

判断一项请求能否生效，先查引擎声明的语言列表，再查当前模式下实例的[生效能力](./capabilities.md#c-3-1)。同一引擎在批量和流式模式下可以接受不同的选项。

## 2. 可选、可检测与候选语言 {#lang-2}

`selectable_languages` 是应用可以指定的值。界面可以用它生成语言菜单。列表为空表示引擎没有语言设置。`detectable_languages` 列出引擎在自动检测时可能识别出的语言。例如，只允许自动检测的引擎可以声明 `selectable_languages=["auto"]`，同时在 `detectable_languages` 中列出 `"en"` 和 `"ja"`。

语言使用 BCP 47 标签。`auto` 是协议保留的指令，只能用于选择语言，包括 `default_language` 和请求的 `language`。它不能作为可检测语言、候选语言或 `detected_language` 返回值。

候选语言（candidate languages）是有序的允许列表。引擎在列表内选择语言，并尽量优先考虑排在前面的语言。

## 3. 声明与参数 {#lang-3}

引擎通过 `BaseProperties` 声明两个列表。两者在 Python 中都是 `list[str]`，默认为空。`selectable_languages` 的元素是 BCP 47 标签或 `"auto"`。只要允许选择 `auto`，就要提供非空的 `detectable_languages`。

声明时，两个列表中的标签 MUST 先统一大小写与分隔符，再判断是否为保留字。`"AUTO"`、`"Auto"` 等写法 MUST 识别为 `auto`。归一化后若有重复项，声明校验 MUST 拒绝并报告冲突的原始写法。例如，`"en-US"` 和 `"EN-US"` 不能同时出现。合法列表保留声明顺序。

在 `<mode>` 处分别代入 `batch` 或 `streaming`。两项能力有不同的作用。

- `<mode>.language.runtime_override.supported` 决定请求的 `language` 能否覆盖配置中的 `default_language`。
- `<mode>.language.candidate_languages.supported` 决定能否限定检测范围。可选的 `constraints` 在设置时必须给出正整数 `max`，表示候选数量上限。没有全局默认上限。旧设计中的 `max_candidate_languages` 已移到这里，见 [C R7](./capabilities.md#c-r7)。

配置中，`default_language` 取一个可选值，必填条件见 R1。`default_candidate_languages` 是可选的标签列表，默认 `None`。请求中，`RuntimeParams.language` 和 `RuntimeParams.candidate_languages` 也都默认 `None`。未传值时沿用配置。传空列表会清除默认候选列表对本次请求的限制。

## 4. 解析规则 {#lang-4}

### LANG R1 默认语言 {#lang-r1}

只要 `selectable_languages` 非空，配置 MUST 提供 `default_language`，其值 MUST 属于 `selectable_languages`。即使只有一种语言或只有 `["auto"]`，也要给出这个值，确保 R2 总能得到默认语言。没有语言设置的引擎不受此要求约束。

在 Python 的 `EngineBase` 中，缺少规定的默认值会触发 `EngineContractError`。已提供的配置值格式错误或不在列表中会触发 `ConfigError`。见 [IC.6](./init-config.md#ic-6)。

### LANG R2 生效语言 `effective_language` {#lang-r2}

每次转写按以下顺序选择语言。

1. 如果引擎有语言设置、当前模式允许覆盖并且请求提供了 `language`，使用请求值，按 R4 判断它是否可选。
2. 否则，引擎有语言设置时使用 `default_language`。
3. 没有语言设置时，生效语言为 `None`。

如果请求提供了 `language`，但当前模式不允许覆盖，[RT R2](./runtime-parameters.md#rt-r2) 的参数检查在选择语言之前执行。`strict` 直接抛出 `UnsupportedFeatureError`。`best_effort` 丢弃请求值并产生 `unsupported_parameter_ignored`，其中 `effective=None` 表示覆盖值已丢弃。

当实际使用了默认语言，标准层 SHOULD 再发出 `language_fell_back`。其中 `provided` 为被丢弃的请求语言，`effective` 为实际采用的默认语言。

实现说明：如果 `selectable_languages` 为空，Python 的 `EngineBase` 跳过语言解析，直接把参数检查后留下的值传给引擎。这条路径不会清空候选列表。引擎不应据此推断候选限制已经生效。

### LANG R3 生效候选列表 `effective_candidate_languages` {#lang-r3}

1. 如果生效语言不是 `auto`，没有生效的候选列表，返回 `None`。
2. 如果请求的 `candidate_languages` 不是 `None`，取请求列表，否则取 `default_candidate_languages`。取到 `None` 或 `[]` 时，返回 `None`，不发诊断。
3. 如果列表非空但当前模式不支持候选语言，返回 `None` 并发出一条 `candidate_languages_ignored` 诊断。`provided` 保留被忽略的列表，`effective=None`。即使在 `strict` 下也不抛错。这是 [RT R2](./runtime-parameters.md#rt-r2) 的例外。
4. 如果支持候选语言，归一化后去重，保留第一次出现的顺序。列表不能包含 `auto`。每一项 MUST 属于 `detectable_languages`。声明了数量上限时，列表长度 MUST 不超过 `constraints.max`。

格式错误的标签（如 `"english"`）或候选中的 `auto` 属于非法输入。一旦校验到这样的值，无论策略如何，MUST 抛出 `ValueError`。Python 构造 `RuntimeParams` 和 `WireRuntimeParams` 时就检查每一项，验证失败会得到 Pydantic 的 `ValidationError`（`ValueError` 的子类）。单独调用 `effective_candidate_languages` 时，前三步可能提早返回，只有进入第 4 步才检查各项。

格式正确但引擎无法检测的语言，以及超过上限的列表，按策略处理。

- `strict` 抛出 `UnsupportedFeatureError`，其中 `param="candidate_languages"`。参考服务器将此类请求错误映射到 HTTP 422。
- `best_effort` 先删除无法检测的项，每项记录一次 `candidate_language_dropped`。再按上限保留列表开头的项，若有截断则记录 `candidate_languages_truncated`。没有剩余项时返回 `None`。

### LANG R4 运行时语言标签的匹配 {#lang-r4}

除 `auto` 外，运行时的 `language` MUST 按 [RFC 4647 §3.4 Lookup](https://www.rfc-editor.org/rfc/rfc4647#section-3.4) 查找。先检查归一化后的完整标签，再逐个去掉末尾子标签，直到命中 `selectable_languages` 或耗尽。截尾后若末尾留下单字符子标签（singleton），MUST 在同一步去掉它。例如，`zh-x-foo` 直接退到 `zh`，不会尝试 `zh-x`。

命中较短的标签时，标准层仍把完整的请求标签交给引擎。引擎 MUST 自行转换到能处理的粒度。标准层 SHOULD 发出级别为 `info` 的 `language_refinement_accepted` 诊断，`provided` 和 `effective` 都是完整标签。

如果查找失败，`strict` 抛出 `UnsupportedFeatureError`。`best_effort` 使用默认语言并发出 `language_not_selectable`。`auto` 只有在可选列表中明确声明才可选。

另外两处采用精确匹配。归一化后，`default_language` MUST 是 `selectable_languages` 的成员，候选语言 MUST 是 `detectable_languages` 的成员。两者都不逐级截尾。

## 5. 示例 {#lang-5}

假设批量模式允许覆盖语言，也支持最多 3 个候选项。引擎可选 `["auto", "en"]`，可检测 `["en", "zh-Hans", "ja", "ko"]`，默认语言为 `"auto"`。

- 传 `language="auto"` 和 `candidate_languages=["ja", "en", "ja"]`，引擎按 `["ja", "en"]` 的顺序考虑候选语言。
- 传 `language="en-US"`，R4 命中 `en`。引擎收到 `en-US`，R3 不启用候选列表。
- 只传 `candidate_languages=["en-US"]`，默认语言为 `auto`。可检测列表没有 `en-US`，不能用 `en` 代替它。`strict` 拒绝，`best_effort` 删除该项并报告，检测范围随之不再受限。

## 6. 匹配规则的边界 {#lang-6}

运行时标签可以比引擎的声明更具体，例如用户界面给出 `zh-Hant` 而引擎只接受 `zh`。反方向不成立。只声明 `zh-Hant` 的引擎不会因收到 `zh` 就自动选定繁体。精确匹配默认值和候选列表可以防止引擎使用未声明的选项。
