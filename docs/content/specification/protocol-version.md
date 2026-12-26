---
title: 协议版本与兼容性
description: AR.1 规定如何读版本号、在哪里检查引擎，以及发布后哪些变更需要新版本。
lang: zh-Hans
---

# AR.1 协议版本与兼容性 — NORMATIVE {#ar-1}

当前核心接受协议 `0.2.x` 的引擎。`0.1.x` 的引擎需要升级插件。遇到更高的版本（如 `0.3.0`），请升级核心，或安装支持 `0.2.x` 的插件版本。列出已安装的模型不检查版本，所以能找到模型并不表示能调用它。

## 引擎声明的版本 {#version-syntax}

`properties.protocol_version` MUST 使用规范形式 `MAJOR.MINOR.PATCH`，最长 32 个字符。三个分量用十进制 ASCII 数字书写，以点分隔，除了 `0` 本身都不能有前导零。每个分量 MUST 在 `[0, 4294967295]` 范围内，便于各语言用无符号 32 位整数表示。`parse_protocol_version()` 返回三个整数，格式错误时抛 `ValueError`。协议版本没有预发布后缀。

协议版本说明引擎实现了哪一版约定。Python 包版本标识某次实现的发布。消费者 MUST NOT 假设两者同步。插件 MUST NOT 从已安装的核心自动读取最新版本作为自己的声明，应写明自身完整实现的版本。

## 版本匹配与功能查询 {#version-match}

`require_supported_protocol()` 先检查格式，再检查主版本是否受支持。主版本为 0 时，每个 `0.MINOR` 系列 MAY 引入不兼容变更，核心一次只支持一个系列。主版本和次版本都要相同。这个判断长期保留，主版本达到 1 后不再触发。

不兼容时抛 `ProtocolCompatibilityError`。版本不匹配的消息 MUST 按方向提示如何修复，即本页开头的两种处理方法。CLI 将这个异常映射为退出码 2。

`require_protocol_feature()` 另供调用方查询具体功能。先查 `PROTOCOL_FEATURE_MINIMUMS`，未知功能抛 `ValueError`。再调用 `require_supported_protocol()`，最后比较完整版本与功能所需的最低版本，低于下限也抛 `ProtocolCompatibilityError`。当前 `artifact_lifecycle` 的下限为 `0.2.0`。这些查询接口位于 `standard_asr.contract.protocol_version`。

同一主、次版本内，补丁版本只能修正缺陷、澄清文字或增加旧消费者可以安全忽略的内容，不能改变已有语法和行为。需要消费者识别的变更 MUST 通过功能最低版本（可以含非零补丁号）或新的次版本区分。不兼容的变更另按[冻结规则](#version-freeze)处理。

## 选定引擎后何时检查 {#version-checks}

核心用 [`require_engine_protocol()`](../reference/interface.md#require_engine_protocol) 判断能否解释某个引擎的声明。它要求 `properties` 是 `BaseProperties` 实例，再调用 [`require_supported_protocol()`](../reference/protocol.md#require_supported_protocol)，不查功能表。缺失或类型错误时抛 `EngineContractError`。版本检查失败时，不继续解释引擎的声明。

### 发现和构造 {#version-create}

只有插件发现、`standard-asr list` 和 `GET /v1/models` 这类不导入插件的清单操作跳过版本检查。

`ModelRegistry.create()` 能在构造前解析出引擎类时，先检查类声明。这样，缺少凭据之类的配置错误不会掩盖不兼容的问题。工厂返回对象的类型必须与入口点解析出的声明类完全相同。返回子类也会被拒绝，因为子类可能改写声明。构造后还要检查实例，实例的 `properties` 必须等于类上的声明。工厂没有可解析的具体返回类型时，构造后的检查依然执行，合规检查另报工厂声明问题。

`StandardASR` 是结构协议，第三方可以自行实现这些方法。若应用直接构造、注入或自行加载引擎，绕过了 `ModelRegistry.create()`，宿主 MUST 在首次按协议使用对象前调用一次 `standard_asr.require_engine_protocol(engine)`。不能假定任意第三方对象的方法都会检查协议版本。

### 推理、能力与工件 {#version-operations}

在 [`EngineBase`](../reference/engine-base.md) 中，以下七个公开方法各自检查版本，并标为 `@final`。合规检查以 `public_template_overridden` 拒绝覆盖它们的子类。即使 `transcribe_async` 或 `acquire_artifacts` 会再调用其他公开方法，也要在各自入口检查，避免重写后的方法绕过检查。

- [`transcribe`](../reference/interface.md#StandardASR.transcribe)、[`transcribe_async`](../reference/interface.md#StandardASR.transcribe_async)、[`start_transcription`](../reference/interface.md#StandardASR.start_transcription) 在不兼容时 MUST NOT 执行推理。
- [`supports`](../reference/interface.md#StandardASR.supports) 和 [`recommended_wire_format`](../reference/interface.md#StandardASR.recommended_wire_format) 在不兼容时 MUST NOT 给出能力结论或格式建议。
- [`artifact_status`](../reference/interface.md#StandardASR.artifact_status) 和 [`acquire_artifacts`](../reference/interface.md#StandardASR.acquire_artifacts) 涉及选定引擎的工件操作。工具要在查找工件成员之前检查版本。不兼容时报告类型明确的协议错误，不能等到访问成员时抛出 `AttributeError`，也 MUST NOT 解释为 `NO_ARTIFACT_LIFECYCLE`。

### 声明查询和合规 {#version-metadata}

`ModelRegistry.config_schema()`、`standard-asr show` 的声明部分和四个逐模型 GET 端点都要先检查类声明。端点分别为 `/v1/metadata/{model}`、`/v1/capabilities/{model}`、`/v1/params-schema/{model}` 和 `/v1/config-schema/{model}`。不兼容时服务器返回脱敏的 HTTP 500，`show` 打印入口点身份后停止，退出码为 2。

合规套件对类和实例采用相同的版本条件。遇到不兼容的版本，MUST 停止按当前协议继续解释该引擎。类检查只给出 `protocol_version_unsupported` 这一项版本裁决，不再检查其他类声明或探测实例行为。

类上缺少正确类型的 `properties` 时，报告 `missing_class_properties` 并停止，不构造实例。实例上同类错误报 `missing_instance_properties`。工厂返回其他类时，报告 `factory_return_class_mismatch`，停止探测实例。

## 发布与冻结 {#version-freeze}

### 首次发布 `0.MINOR` 系列 {#version-first-release}

首个携带该系列的核心公开发布会冻结语义。任何仓库外的消费者可以取得并依赖的分发物都算，包括 wheel、源码分发包和容器镜像，以及 alpha、beta 和 RC。仓库的 TestPyPI 发布演练不算。

冻结前，若消费者仅限同步开发的仓库，协议 MAY 在同一系列内修订。当前核心是唯一发布者，对应的开发包版本（如 `0.2.0.dev0`）用 `.dev` 标明这个阶段。冻结后，兼容的同系列修订使用补丁版本，任何不兼容改动 MUST 开新次版本。

首个系列冻结时（首次公开发布携带 `0.2` 的核心）在本规范建立协议发布台账附录。以后每个冻结系列都记录协议版本、冻结日期、规范快照对应的提交、兼容性分类、新增功能最低版本、被取代的系列与有期限的别名。协议沿革以这份台账为准。包的 `CHANGELOG` 记录的是实现的发布。

### 从候选版到稳定版 {#version-stable}

包 `1.0.0rcN` 仍声明当时最新的 `0.N` 协议，公开发布时照常冻结。RC 期间若有不兼容改动，MUST 另开 `0.MINOR`，由下一份 RC 携带。协议版本没有 RC 后缀，不能用同一个版本代表两种不相容的行为。

首个稳定发布将最后冻结的协议语义原样命名为 `1.0.0`，设置 `SUPPORTED_PROTOCOL_MAJOR = 1`。`PROTOCOL_FEATURE_MINIMUMS` 中纳入基线的功能条目 MUST 保留并改写为 `1.0.0`。否则查询已知功能会意外得到 `ValueError`。

稳定发布还 MUST 明确决定并记录以下三件事。

1. 如何处理恰好声明最后一个冻结版本 `0.N.P` 的插件。没有外部插件时可同步升级。已有外部插件时，定义有期限的别名或在 RC 阶段同时接受两个版本。若使用别名，MUST 在所有比较之前统一把该版本归一为 `1.0.0`。版本匹配、功能最低版本和合规检查中新旧版本的排序都使用归一后的值。
2. 在引入主版本 2 之前，MUST 重新评估能否同时支持多个主版本。当前的 `SUPPORTED_PROTOCOL_MAJOR` 只取一个值。
3. 将晋升 `1.0.0` 及以上两项决定记入协议发布台账。

从主版本 1 起，新增兼容功能使用次版本。同一主版本中，较新的次版本仍可使用旧功能。旧消费者按[工件 §3.3](./artifact-lifecycle.md#ar-section-3-3)保留未知标准节。改变既有约定、删除功能或新增会改变消费者控制流的状态，都需要新主版本。

## HTTP 路径版本 {#wire-versions}

`/v1` 表示 HTTP 消息格式。每次网络 API 修订 MUST 声明可以忠实表达哪些语义协议系列。当前 [`/v1`](./server-api.md) 只表达 `0.2.x`。改用不兼容的协议系列时，MUST 修订声明并说明客户端如何区分系列，或发布新版本的网络 API。

把 `0.N` 原样晋升为 `1.0.0` 的同一次发布 MUST 更新该声明。消息格式不变时，给 `/v1` 加入 `1.0.x`。格式改变时发布新版本的网络 API。
