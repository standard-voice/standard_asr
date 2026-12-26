---
title: 语言选择
description: 指定语言、自动检测和候选语言列表的解析顺序。
lang: zh-Hans
---

# 语言选择 — NORMATIVE {#language-selection}

> **本节定义**：应用如何指定转写语言、引擎如何声明所支持的语言、以及未指定时如何解析出最终生效的语言。本节将已定稿的语言系统以本规范的 Capabilities 结构完整重述，并修正了若干边界情形。
> **另见**：[§能力系统](./capabilities.md)（Capabilities 树结构）、[§Runtime 参数](./runtime-parameters.md)（参数如何传入 `transcribe`）、`../design-notes/1 language code 设计.md`（设计背景与决策记录）。
> **组织**：概述 → 术语 → 声明与参数 → 行为（规范）→ 示例 → 附注与理由。

## 1. 概述（为什么需要这套机制） {#lang-1}

不同 ASR 引擎处理语言的方式差别很大，标准需要用一套接口同时覆盖所有情形：有的引擎**初始化即锁定**一种语言；有的**每次转写都可切换**；有的能**自动识别**（业界称 LID——只需传入 `auto`，引擎自行判断音频所属语言）；有的在自动识别的基础上还能用**候选语言列表 (candidate languages)** 缩小识别范围、提高准确率（例如"这段音频只可能是中文或英文"）。以下按"术语 → 声明 → 行为"逐步说明。

## 2. 术语 {#lang-2}

| 术语 | 含义 |
|---|---|
| `auto` | 标准保留字（**不是** BCP-47 标签），意为"让引擎自行识别语言"。可出现在 `selectable_languages` 与 `default_language` 中；**不得**出现在候选语言列表里——候选的语义是"在这些语言中选择"，而 `auto` 的语义是"自行识别"，二者互斥（normative 要求见 R3 步 4）。 |
| `selectable_languages` | 应用**可显式指定**的语言集合（BCP-47 标签 + 可选的 `auto`）。UI 的语言下拉框应据此生成。属 Properties（静态身份）。 |
| `detectable_languages` | `auto` 模式下引擎**可能识别出**的语言集合。可与 `selectable_languages` 不同——有的引擎能识别多种语言，但不接受显式指定，只能通过 `auto` 自动识别。属 Properties；用于 UI 展示、文档生成及候选语言校验。 |
| `default_language` | 初始化时设定的默认语言。有两个作用：① 对于不支持运行时切换语言的引擎，这就是其固定语言；② 对于支持的引擎，这是"请求未指定语言时"的回退值。何时必填见 §4 R1。 |
| 候选语言<br>(candidate languages) | 一个**有序列表**，仅当 `effective_language` = `auto` 且引擎支持该功能时生效。语义为**偏好顺序 + 允许集合 (allowlist)**：引擎将识别范围限制在此列表内，并尽量优先列表中靠前的语言。 |

## 3. 声明与参数 {#lang-3}

**引擎声明 —— Properties（静态身份）：**

| Property | 类型 | 必填 | 说明 |
|---|---|---|---|
| `selectable_languages` | `list[BCP-47 \| "auto"]` | 是 | 应用可指定的语言集合 |
| `detectable_languages` | `list[BCP-47]` | 支持 `auto` 时必填 | `auto` 模式下可能识别的语言；候选语言的校验依据 |

**声明卫生（normative）。** 两个语言列表均在 Properties **声明期**规范化并校验（`BaseProperties`）：每个 BCP-47 标签 MUST 先**归一化**（大小写/分隔符），归一化后才与保留字 `auto` 比较——`"AUTO"`/`"Auto"` 等大小写写法 MUST 被识别为保留字 `auto`，**不得**被当作合法 BCP-47 标签放行（否则会绕过"`auto` 不得出现在 `detectable_languages`"这条 §2 约束）。两个列表均为**集合**语义：归一化后**重复**（含 `"en-US"`/`"EN-US"` 这类仅大小写不同的写法）是声明错误，MUST 拒绝（与 `wire_encodings`、`accepted_sample_rates` 的重复拒绝同款契约），报出冲突的原始写法。顺序保留（驱动 UI 下拉框）。

**引擎声明 —— Capabilities**（按 `<mode>` = `batch` / `streaming` **分别**声明；两种模式的能力可以不同，例如 batch 支持候选语言而 streaming 不支持）：

| 能力路径 | 节点类型 | 含义 |
|---|---|---|
| `capabilities.<mode>.language.runtime_override` | flag `{supported}` | 是否允许单次请求通过 `language` 参数覆盖 `default_language`（`false` = 初始化后锁定） |
| `capabilities.<mode>.language.candidate_languages` | bounded `{supported, constraints:{max}}` | 是否支持候选语言；`max` = 数量上限（一般 ≤ 4--5）。**原 Properties 中的 `max_candidate_languages` 已移至此处**（见 [§能力系统 R7](./capabilities.md)） |

**应用传入的参数：**

| 参数 | 位置 | 类型 | 默认 | 依赖能力 | 说明 |
|---|---|---|---|---|---|
| `default_language` | Init Config | `BCP-47 \| "auto"` | 见 §4 R1 | — | 默认语言 |
| `default_candidate_languages` | Init Config | `list[BCP-47] \| None` | `None` | `candidate_languages` | 默认候选语言列表 |
| `language` | Runtime | `BCP-47 \| "auto" \| None` | `None` | `runtime_override` | 覆盖本次请求的语言 |
| `candidate_languages` | Runtime | `list[BCP-47] \| None` | `None` | `candidate_languages` | 覆盖本次请求的候选语言列表 |

传入**不被支持**的参数时，按全局 **strict / best_effort** 策略处理：strict 模式抛出 `UnsupportedFeatureError`；best_effort 模式忽略该参数并返回结构化 diagnostic（包含哪个参数被忽略、原因、以及最终生效的值）。

## 4. 行为（规范） {#lang-4}

### LANG R1 `default_language` 必填规则 {#lang-r1}

只要引擎暴露语言轴（即 `selectable_languages` 有定义，哪怕只含一种语言或仅含 `["auto"]`），Init Config 就 **MUST** 提供 `default_language`（值可以是该唯一语言或 `auto`），且其值 MUST ∈ `selectable_languages`。完全没有语言概念的引擎（不暴露 `selectable_languages`）不受此要求约束，其 `effective_language` 按 R2 步 3 短路为 `None`。

### LANG R2 `effective_language` 解析 {#lang-r2}

（每次转写时执行）：
1. 若 `<mode>.language.runtime_override.supported` 为真 **且** 本次请求传入了 `language` → 使用该 `language`。
2. 否则，若引擎有语言轴 → 使用 `default_language`（R1 保证其存在）。
3. 否则 → `None`。

> **回退最终值诊断（best_effort）**：当本次请求传入了 `language` 但引擎不支持 `runtime_override`（即走步 2 回退到 `default_language`）时，§Runtime 参数 R2 的门控会先把该 `language` 当作"不支持的标准集参数"丢弃（strict 抛错；best_effort 丢弃 + `unsupported_parameter_ignored`，其 `effective=None`）。但引擎**实际**用 `default_language` 转写——为兑现 best_effort 诊断"必须报告最终值"的契约（门控层无从得知 `default_language`），标准层 SHOULD 在此回退发生时**补发**一条诊断（`code="language_fell_back"`，`provided`=被丢弃的请求语言、`effective`=实际生效的 `default_language`）。strict 模式不到达此处（门控已先抛错）。

### LANG R3 `effective_candidate_languages` 解析 {#lang-r3}
1. 若 `effective_language` ≠ `auto` → `None`（候选语言仅在自动识别模式下有意义）。
2. 否则，确定**生效列表**：优先使用本次请求的 `candidate_languages`；若未提供，则使用 `default_candidate_languages`。两者皆未提供（无可约束的列表）→ `None`，**不发任何 diagnostic**（无候选传入即无物可忽略）。
3. 否则（确有生效列表），若 `<mode>.language.candidate_languages.supported` 为假 → `None` + 一条 diagnostic（"候选语言被忽略：当前引擎/当前模式不支持此功能"，`provided` = 被忽略的列表、`effective` = `None`）。该 diagnostic **仅在步 2 确实拿到非空列表时发出**——这样「`default_language=auto` 且不支持候选语言」这一常见引擎形态（多数本地 Whisper 系）在普通请求上不会被注入一条虚假 warning。
4. 否则（支持且有生效列表），对结果列表执行校验：**去重但保序**；**禁止包含 `auto`**；每个值 MUST ∈ `detectable_languages`；长度 MUST ≤ `…candidate_languages.constraints.max`（超出时：strict 模式抛错；best_effort 模式截断 + diagnostic）。

> **strict / best_effort 边界（与 [§Runtime 参数 R3](./runtime-parameters.md) 的"不支持即报错"张力的澄清）**：这里三类情况分属两套错误模型，**不要混淆**：
> - **功能不支持**（步 3，`candidate_languages.supported=false` 且确有候选列表）：这是一个**不支持的标准集参数**，但 R3 步 3 明确把它降为 `None` + diagnostic——**永不抛错**，**独立于 strict/best_effort**。它是 Runtime §R2"不支持参数 strict 抛错"的一个**显式 carve-out**：候选语言不支持时静默忽略并诚实诊断，比为一个纯优化项硬失败更合理。**前提**：确有候选语言被传入（步 2 拿到非空列表）；什么都没传时步 2 直接短路为 `None`，不发 diagnostic。
> - **值非法**（步 4 的"malformed BCP-47 标签"或包含保留字 `auto`）：这是**调用方的代码 bug**（如把 `"english"`/`"auto"` 当候选传入），MUST **始终抛 `ValueError`**，**独立于 strict/best_effort**——与 §Runtime R3 的 `provider_params` 错误"始终抛、不被 strict/best_effort 吞掉"同源。
> - **值合法但不可达**（步 4 的"non-detectable"或"超 `constraints.max`"）：这才走 §R2 的 strict/best_effort 策略——strict 抛 `UnsupportedFeatureError`（`param="candidate_languages"`，与其它 strict 门控拒绝同型，server 映射为 422），best_effort 丢弃/截断 + diagnostic。
>
> 实现：`standard_asr.contract.language.effective_candidate_languages`（其 `Raises` 文档逐条对应上述三类）。

### LANG R4 运行时 `language` 的可选性判定用 RFC 4647 lookup（细化标签接受 + 引擎归约义务） {#lang-r4}

运行时 `language`（即 R2 解析出的 `effective_language`，`auto` 除外）对 `selectable_languages` 的成员判定 MUST 采用 [RFC 4647 §3.4 的 "Lookup"](https://www.rfc-editor.org/rfc/rfc4647#section-3.4) 回退算法：请求标签**或其逐级去尾得到的任一前缀**命中 `selectable_languages` 即视为可选。去尾时 singleton（单字符）子标签 MUST 与其前一子标签一并去除（如 `zh-x-foo` 直接退到 `zh`）。这让引擎只声明主语言子标签（`en`）即可接受其地区/脚本细化（`en-US`、`zh-Hant`）。**引擎归约义务**：当请求以细化标签命中时，标准层把**完整的请求标签**原样交给引擎，引擎 MUST 自行归约到它能处理的粒度（实现见 std-faster-whisper 插件：`normalize_bcp47(resolved).split("-")[0]`）。标准层 SHOULD 在以细化命中（前缀匹配而非精确匹配）时发一条 informational diagnostic（`code="language_refinement_accepted"`），使调用方可见该标签是经归约接受而非精确成员；不改变任何值。

> **与 `default_language` / `candidate_languages` 的不对称（明示，非缺陷）**：`default_language`（R1：MUST ∈ `selectable_languages`）与候选语言（R3 步 4：每个值 MUST ∈ `detectable_languages`）仍采用**精确成员**判定，**不**走 RFC 4647 lookup。理由：二者是**引擎作者对自己声明集的一致性自检**（声明期/配置期校验，故障域是「引擎声明是否自洽」），而运行时 `language` 是**应用的请求**（故障域是「用户请求能否被服务」）——放宽请求侧的匹配以提升 DX、同时保持声明侧的严格自检，是有意的设计，不要求三处同则。实现：`_selectable_match`（`runtime/interface.py` 的模块级函数，运行时 lookup）vs `_validate_language_config`（`default_language` 精确）vs `contract.language.effective_candidate_languages`（候选精确）。

## 5. 示例 {#lang-5}

引擎 `batch` 模式声明：`runtime_override.supported=true`、`candidate_languages.supported=true`、`constraints.max=3`、`detectable_languages=[en, zh-Hans, ja, ko]`。初始化配置：`default_language="auto"`。某次请求传入：`language="auto"`、`candidate_languages=["ja","en","ja"]`。

- **`effective_language`**：R2 步 1——`runtime_override.supported` 为真且传入了 `language="auto"` → 结果为 `auto`。
- **`effective_candidate_languages`**：R3 步 1——`effective_language` 为 `auto`，通过 → 步 2——`candidate_languages.supported` 为真，通过 → 步 3——本次请求提供了 `candidate_languages`，使用请求列表 → 步 4——去重保序得 `["ja","en"]`，两者均 ∈ `detectable_languages`，长度 2 ≤ 3 → 最终结果为 **`["ja","en"]`**（自动识别时优先考虑日语，其次英语）。

## 6. 附注与理由 {#lang-6}

- **R1 为何如此严格（修复 totality 漏洞）**：R2 步 2 会回退到 `default_language`。旧规则"仅多语言或支持 runtime override 的引擎才必填"在**单语言**引擎上留有漏洞——该引擎既非多语言、又不支持 runtime override，按旧规则无需提供 `default_language`，但 R2 步 2 仍会读取它 → 行为未定义。改为"有语言轴就必填"，以保证 R2 为全函数（total function）。
- **`max_candidate_languages` 归位**：从 Properties 移入 `capabilities.<mode>.language.candidate_languages.constraints.max`——"只有在某功能被支持时才有意义的上限"应与该功能定义在一起（[§能力系统 R7](./capabilities.md) 的边界规则）。旧 Properties 中的表述以本节为准。
