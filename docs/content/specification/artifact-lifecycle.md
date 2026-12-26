---
title: 推理工件与协议版本
description: 协议版本兼容性、工件状态、获取、刷新、进度和失败优先级。
lang: zh-Hans
---

# 推理工件与协议版本 — NORMATIVE {#artifact-lifecycle}

> **本节定义**（协议 0.2 引入）：应用如何在不触发转写的前提下**观测**并**显式获取**一个已配置引擎的持久化推理工件——权重、tokenizer、对齐器、转换后的识别器 bundle 等。设计依据与逐案证据见 `docs/internal/feat_plan/model-management.md`（含审批记录）与 `engine-metadata-surface.md`；英文规范面见 download-policy.md、cli.md、server-api.md 与 `docs/content/reference/artifacts.md`。

## 1. 概述（要解决什么） {#ar-section-1}

插件发现列出「已安装插件能提供的每个模型」，不是「本机已就绪的模型」。应用因此无法回答：这个模型跑起来之前需要哪些持久化工件？它们就绪了吗？能显式获取吗？普通推理会不会隐式获取？用户/运维要不要先完成外部动作（接受条款、认证、提供文件）？`prepare()` 混合了持久化获取与进程内预热且返回 `None`，无法承载这些答案。本节把**观测**（status）、**显式获取**（acquire/pull）与**预热**（prepare，IC.11）拆成边界清晰的三件事。

**边界 = 生命周期所有权，不是进程拓扑。** 已配置引擎消费、检视或能请求他方供给的持久化资源在界内（运维提供的 NFS 路径、引擎管理的 sidecar 都算）；引擎只能**调用**的独立推理服务所拥有的工件在界外，即便该服务跑在 loopback（如 `std-qwen3-asr` 的 vLLM 后端）。本设计**不**做 `local | cloud | hybrid` 分类：那捆绑了推理位置、凭证、网络、隐私、计费、硬件等互不蕴含的事实；未来若需披露网络使用/计费/音频出程，各自立独立字段（见附注）。

## 2. 术语 {#ar-section-2}

| 术语 | 含义 |
|---|---|
| 推理工件 (inference artifact) | 引擎生命周期内、推理所需或有用的持久化材料：权重/checkpoint、tokenizer、编译图、OS 安装的语音资产等。描述生命周期所有权，不描述进程位置/网络/计费。 |
| `declared_metadata` | 第四个类级声明表面（typed 聚合）；其 `artifacts` 节 = `ArtifactDeclaration`。 |
| `artifact_status()` | 实例级只读观测操作及其 `ArtifactReport`。 |
| `acquire_artifacts()` / `pull` | 引擎所有的显式获取操作：下载、复制、解压、转换、校验或调用原生安装器，**不转写音频**。 |
| `refresh` | 对 `source_is_mutable=True` 的需求重新解析可变源引用（branch/tag/alias）；不是强制重传相同 blob。 |
| state / readiness | **state** 属单个逻辑需求（`ready/missing/incomplete/corrupt/unknown`）；**readiness** 是聚合推理判定（`ready/unavailable/unknown/not_applicable`）。两套词汇分开，聚合不复用逐项词。 |
| blocker / action | `acquisition_blocker` 说明非就绪需求为何**现在**不能获取（`downloads_disabled/action_required/unsupported`）；`ArtifactAction` 描述用户/运维需完成的外部动作（`accept_terms/authenticate/request_access/provide_artifacts/install_external/other`），仅 HTTPS 展示 URL、无内嵌凭证。 |

## 3. 声明与参数 {#ar-section-3}

### 3.1 第四声明表面 `declared_metadata` {#ar-section-3-1}

`StandardASR` 与 `EngineBase` 增加必填类变量 `declared_metadata: ClassVar[DeclaredEngineMetadata]`。它是 **typed 聚合、不是自由 metadata 口袋**（与 §AI 3.2「无 blanket metadata」相容）：已知节 closed（`extra="forbid"`），根层未知的字符串键+JSON 值**原样保留**（与能力树同一 tolerant JSON-extra 机制），生产者的未知非 `x_<vendor>_*` 键由合规套件标记为疑似 typo。未来 #8（静态硬件声明）与 #19（model card）作为**同一聚合的兄弟节**落地，不再新增类变量（决策记录：`engine-metadata-surface`）。

Wire 投影：`GET /v1/metadata/{model}`（逐模型、走既有 metadata fault boundary）；`standard-asr show` 渲染同一份 JSON（`DeclaredEngineMetadata.to_protocol_dict()` 返回的字典）。**批量面保持零 import**：`standard-asr list` 与 `GET /v1/models` MUST NOT 解析 entry point、import 插件或读取本表面——一个坏插件不得拖垮整个发现列表（DEP.4 的 numpy 冲突亦然）。

### 3.2 `ArtifactDeclaration` 三个正交上界 {#ar-section-3-2}

```text
applicable / supports_explicit_acquisition / may_acquire_during_inference : bool
```

三者是**对所有受支持 config 与请求上下文的上界**（or 语义），不宣称当前实例需要获取。`applicable=True` 表示至少一个受支持 context 使用由已安装插件之外另行提供、且位于引擎生命周期边界内的持久工件；它描述工件生命周期的适用性，不承诺存在 engine-owned acquisition path。`applicable=False` 时另两者 MUST 为 `False`（pydantic validator）；反向不要求——external-only 引擎声明 `True, False, False`。**无默认值**：`False, False, False` 的默认会把未升级引擎变成虚假的「工件生命周期不适用」声明；作者用导出的 `NO_ARTIFACT_LIFECYCLE` 常量显式声明常见情形（常量仍是 authored claim）。必填性由静态类型 + 合规期 `inspect.getattr_static` 强制（无 `__init_subclass__`，类创建保持廉价）；**插件自有基类可为其子类共享声明，继承核心 `EngineBase` 的过渡占位不算 authorship、合规判 error**（code `declared_metadata_core_placeholder`）。

### 3.3 报告数据模型与开放词汇 {#ar-section-3-3}

全部为 frozen pydantic v2、`extra="forbid"`。`ArtifactContext(mode: ModeName | None, params: RuntimeParams)` 打包请求上下文；`mode=None` 由引擎解析（batch 域存在取 batch；否则唯一声明的域；歧义抛 `ConfigError`，显式不支持的 mode 抛 `ValueError`）。`ArtifactRequirement` 携带 `artifact_id`（引擎作用域、非删除权威）、`state`、`required_for_inference`、`can_acquire_now`、`may_acquire_during_inference`、`source_is_mutable`、`acquisition_blocker`、`required_actions`、`location`（存在时 MUST 绝对路径）、`size_bytes/expected_size_bytes`（≥0；共享 blob 可致求和大于物理占用，不预示删除可回收量）、`artifact_version`。`ArtifactReport` 携带 `mode`、显式 `applicable`、需求元组、diagnostics、存储的 `readiness`（`from_requirements()` 派生；after-validator 拒绝已识别值与派生不符的报告——存储而非 `computed_field` 保 JSON dump/validate 同构）。

**逐需求不变量（pydantic validator，非仅合规约定）**：ready 需求无 action、无 blocker、`can_acquire_now=False`（refresh 是操作请求，不是就绪属性）；非 ready 需求 `can_acquire_now=True` ⟺ `blocker is None`；标准 blocker 中 `action_required` ⟺ 存在 action；`downloads_disabled` 仅当可用显式操作需要网络传输（本地解压仍可跑）；external 需求有已知动作（如 `provide_artifacts`）用 `action_required`，仅首推理可获取或无任何动作可改善时才用 `unsupported` 且 action 为空。**聚合规则**：`applicable=False` ⇒ 无需求且 `not_applicable`；必需需求全 ready（或无必需需求）⇒ `ready`；任一必需 `missing/incomplete/corrupt` ⇒ `unavailable`；其余含 unknown/未来态 ⇒ `unknown`。聚合是展示/路由摘要——获取永远逐需求迭代，可选非就绪工件不使推理不可用、但显式 `pull` 仍可获取它。

**开放词汇 + 保守投影（tolerant reader，normative）**：state/readiness/blocker/action kind/progress phase/unit 是受 `^[a-z][a-z0-9_]{0,63}$` 约束的**开放字符串词汇**（与流式错误码同款），不是封闭 enum——新生产者的未知 token 不使旧消费者拒收整份报告。消费侧控制流投影：未知 state 按 `unknown` 处理、未知 readiness 视为非 ready、未知 blocker 阻止获取并在需要错误时投影为 `unsupported`、未知 action 以其 message 作通用动作、未知 progress phase 仅展示；**原始 token 在报告与序列化中原样保留**，只有控制流投影保守。生产者 MUST 只发标准 token 或 `x_<vendor>_*`（合规检查生产者义务——仅当生产者声明的**完整协议版本**不高于 reader 时强制：较新版本的生产者（较新 minor，或同线较新 PATCH——AR.1 的 PATCH 规则允许其携带旧消费者可安全忽略的补充节）可合法携带本 reader 尚不认识的标准节，按本条保守保留、MUST NOT 报为未命名空间的 vendor 扩展）；新增会改变消费者控制流的标准 token = 协议 **major**。

## 4. 行为（规范） {#ar-section-4}

### AR.1 协议版本与 pre-stable 语义 {#ar-1}

`properties.protocol_version` MUST 为 canonical `MAJOR.MINOR.PATCH`（`parse_protocol_version`；长度上限 32；每个数字分量 MUST 在 `[0, 4294967295]`（u32）内——版本是跨语言 wire token，此界让任何实现语言无需任意精度算术即可精确表示与比较分量）。协议版本与 core 包版本是**两条独立的版本线**：前者命名引擎实现的契约世代（跨语言、跨包的兼容性 token），后者命名本 Python 实现的一次发布——两者当前同处 0.x 系是巧合，MUST NOT 假设 lockstep，插件也 MUST NOT 让声明跟随已安装 core 自动升版（声明的是插件自己完整实现的世代）。**major 0 = pre-stable**：每个 `0.MINOR` 世代 MAY 不兼容地改动契约，故 major 0 之下 **minor 是 breaking 轴**——核心恰支持一条 `0.MINOR` 线（当前 0.2；feature 最低版本表：`artifact_lifecycle → 0.2.0`，`PROTOCOL_FEATURE_MINIMUMS`），引擎声明其他 `(major, minor)` 组合即得 typed `ProtocolCompatibilityError`（invoker 可修，修复方向见下方错误消息规则；CLI exit 2）。该 minor 匹配规则**永久**内建于 `require_supported_protocol()`（`require_protocol_feature()` 委托它），进入 major 1 后自然休眠。**PATCH 语义**：同一线内（`0.MINOR` 线，或稳定 major 的同一 minor）PATCH 只允许不改变既有语法与行为的修订——缺陷修正、编辑性澄清、旧消费者可安全忽略的补充；需要消费者感知的变更 MUST 走 feature 最低版本（表条目可带非零 patch，`require_protocol_feature()` 据此比较）或新的 minor。**世代冻结点**：一个 `0.MINOR` 世代的契约在**首个携带它的 core 公开发布**时冻结。「公开发布」指任何可被仓库外消费者获取并依赖的分发构件——wheel、sdist、容器镜像，无论 stable 还是 alpha/beta/RC 预发布（本仓库的 TestPyPI dry-run 是发布演练，不算）。冻结前（core 包处于对应 `.dev` 版本期间，例如本世代的 `0.2.0.dev`）该世代的契约 MAY 就地修订而不升 minor——此窗口的消费者只有与 core lockstep 演进的仓库，当前（core 是协议的唯一发布者）包版本的 `.dev` 标记即是「本世代尚未冻结」的机器可读信号——长期的冻结记录归协议发布台账所有——台账在**首个世代冻结时**建立（首个携带 `0.2` 的公开发布），居所为本规范的世代台账附录，每个冻结世代记录：协议 token、冻结日期、规范快照 commit、兼容性分类、新增 feature 最低版本、被取代世代、任何有界别名；包 CHANGELOG 不得成为协议演进的事实 source of truth（协议 token 自身不携带 dev 标记：canonical 语法与跨语言 wire 面不为此复杂化）。冻结后：同线非破坏修订 = PATCH，任何 breaking 改动 MUST 开新 minor。**1.0 冻结前的 RC 窗口没有单独的可变期**：RC 是公开发布，包版本 `1.0.0rcN` 声明（并照常冻结）当时最新的 `0.N` 世代；RC 期间的 breaking 改动 MUST 开新 `0.MINOR`（由下一个 RC 携带）；最终稳定发布把最后冻结的世代语义**原样**命名为 `1.0.0`。可公开获取却仍可就地变动的契约没有可表示的身份——canonical 语法没有预发布后缀，这正是 `.dev` 可变窗口以「消费者仅限 lockstep 仓库」为前提的原因。**执法拓扑（normative）**：引擎门（`require_engine_protocol()`——typed `BaseProperties` 检查 + 一般线守卫 `require_supported_protocol()`，不查 feature 表）是每个 selected-engine 语义面共享的**唯一 fail-closed 边界**：`properties` 缺失或非 typed `BaseProperties` 同样 fail-closed（协议线无法确立的引擎比线错误的引擎**更**不可知，绝不更可信）。强制 seam：`ModelRegistry.create()`（工具链共享的构造 seam；可解析的类声明在工厂运行前预检——未类型化的类声明与线不匹配同样在构造前拒绝，构造时故障不得掩盖类契约裁决；并要求工厂返回的实例的类**恰为**入口点解析出的声明类——精确同一性而非 isinstance，子类可覆写任何类级契约面——且 instance properties **等于**类级声明：类读面投影声明类、runtime 执行返回类，二者必须看到同一份声明）；`EngineBase` 的推理入口（`transcribe` / `transcribe_async` / `start_transcription`：线外引擎的转写语义按定义不可知，结构上有效但语义漂移的结果正是 cardinal sin，故推理 MUST NOT 运行；`transcribe_async` 与 `acquire_artifacts` 经**虚派发**调用公开成员，各自独立设门，七个公开模板——三个推理入口、两个工件操作、下述两个协商面——标记 `@final` 且合规以 `public_template_overridden` 拒绝覆盖公开模板的 `EngineBase` 子类）；语义协商面（`supports` 与 `recommended_wire_format`——能力答案与 wire 推荐都是对声明的语义解读，线不匹配时 MUST NOT 给出）；工件成员查找之前（typed 错误而非 `AttributeError`，且 MUST NOT 被解读为 `NO_ARTIFACT_LIFECYCLE`）；类元数据投影面（`GET /v1/metadata|capabilities|params-schema|config-schema/{model}`、`ModelRegistry.config_schema()`、CLI `show` 的语义段——线不匹配的声明不得按当前语义序列化：server 映射 scrubbed 500，`show` 打印 entry-point 身份行后停止投影、经共享 arm 以 exit 2 结束）；以及合规套件（`protocol_version_unsupported`，类与 instance 两级共用同一守卫，线不匹配后 MUST 停止按当前世代的一切解读——类级其余声明检查与 instance 行为探测都不再运行，该引擎只得这一条错误；类级 `properties` 缺失或未类型化（`missing_class_properties`）同样在此停止且不实例化，与 `create()` 的类预检一致，instance 层的同类缺失报 `missing_instance_properties` 而非版本错误；类级裁决只对声明类成立，工厂返回其他类以 `factory_return_class_mismatch` 拒绝并停止 instance 探测）。仅插件发现与 `list` / `GET /v1/models`（import-free 面）不设版本门。**结构边界的归属**：`StandardASR` 是结构协议，core 无法向任意第三方实现的方法体注入守卫，故上述 seam 全部落在 core 拥有的边界上；`EngineBase` 的每入口门是纵深防御，不是结构世界可依赖的替代。不经 `ModelRegistry.create()` 取得引擎的宿主（直接构造、自定义装载或注入）MUST 在任何语义使用前对该对象运行一次 `require_engine_protocol(engine)`——协议兼容性是消费者拥有的选型前置条件，不是结构方法体的内在义务。错误消息 MUST 按方向给出修复建议：引擎较旧 ⇒ 升级插件；引擎较新 ⇒ 升级 core（或安装匹配线的插件版本）。**冻结计划**：首个稳定发布把当时的契约语义**原样**冻结并命名为 `1.0.0`（`SUPPORTED_PROTOCOL_MAJOR = 1`；「原样」指语义契约——版本 token 本身当然改变）。冻入 1.0 baseline 的 feature 的表条目 MUST **保留并改写为 `1.0.0`**，不得删除：`PROTOCOL_FEATURE_MINIMUMS` 与 `require_protocol_feature()` 是规范点名的公开内省面，删除条目会把一个已知 feature 的兼容性查询变成 `ValueError`（runtime 守卫不依赖该表——引擎门走一般线守卫——所以保留纯为公开查询面的稳定）；自 major 1 起 additive feature = minor（同 major 内较新 minor 对旧 feature 保持可用；其未知标准 metadata 节按 tolerant reader 保留，见 §3.3），改动既有契约、删除、或新增改变消费者控制流的状态 = major。冻结日算法与 tolerant-reader 行为由合成常数测试预先钉死（`tests/test_protocol_version.py`、`tests/test_artifact_interface.py`、`tests/test_compliance.py` 的 freeze 测试）。冻结发布还 MUST 显式决定并记录三件事：(1) 对声明**确切冻结 0.N token** 的插件的处理——语义与 1.0.0 逐字相同，直接拒绝会制造纯声明性 flag day；零外部插件时 lockstep 升级即可，否则定义有界别名或 RC 双接受期——别名 MUST 是在一切比较之前把 `0.N.P` 规范化为 `1.0.0` 的单一操作（线守卫、feature 最低版本比较、合规的 producer/reader 排序共用），而非线守卫里的局部放行：只放行线守卫的别名仍会在 `require_protocol_feature()` 拿原 token 与已改写为 `1.0.0` 的最低版本比较时失败；(2) `SUPPORTED_PROTOCOL_MAJOR` 单值是 pre-stable 简化，不是永久架构法则——引入 major 2 之前 MUST 重新评估多 major 并存政策（成熟生态无法原子升级全部生产者与消费者）；(3) 把 `1.0.0` 的晋升——含前两项决定——记入协议发布台账（台账自首个世代冻结起已存在，见上文世代冻结点）。**wire 版本轴（normative）**：`/v1` 路径组件版本化的是 HTTP 传输封套；`properties.protocol_version` 版本化的是应用—引擎语义契约。两个数字互不派生；一次 wire API 修订 MUST 声明它能忠实投影哪些语义协议世代——当前 `/v1` 投影且仅投影协议 0.2 线；换到不兼容语义线 MUST 要么修订该声明（并给出客户端区分世代的设计）、要么开新 wire 修订；稳定冻结把 0.N 语义原样晋升为 `1.0.0` 的同一发布 MUST 修订该声明——wire 表示不变时 `/v1` 加入 `1.0.x` 线（预期结果），否则开新 wire 修订（server-api.md 载有该 normative 声明）。

### AR.2 `artifact_status()` 只读契约 {#ar-2}

运行于配置解析后的实例（IC.9 纯构造是前提）。对可移植参数**一律 best-effort** gating（不论引擎 strict 策略；诊断并入报告；语言轴走 best-effort 解析路径），**唯 wrong-engine `provider_params` 仍无条件抛**（§RT 5.4 swap 安全是策略无关规则）。MUST NOT：加载权重、初始化加速器、跑推理、发起应用级网络请求、创建/修复/删除文件。MAY：检视文件系统、本地缓存索引、OS 资产清单；以 `unknown` 代替昂贵完整性检查（`corrupt` 仅在已有可靠证据时报告；unknown 永不等于 ready）。外部状态未变时重复调用 MUST 返回相同报告。status 不承诺知晓远端审批/条款状态（那些由获取失败发现并随错误返回新 action）。文件系统检查可能因 NFS 阻塞——协议不承诺有界延迟，扫描多模型的应用自行下线程与 deadline。宣告 `applicable=False` 的模型恒返回 not-applicable 报告；动态报告 MUST 只**收窄**静态上界（模板强制：`applicable`、`can_acquire_now`、`may_acquire_during_inference` 任一越界 = `EngineContractError`）。

### AR.3 `acquire_artifacts()` 契约与最终报告 {#ar-3}

同步；config 与上游解析不变时幂等。尝试解析闭包内每个「非 ready 且 `can_acquire_now=True`」的需求（`refresh=True` 时目标集按 AR.4 扩大）；不转写音频、不调计费推理端点；每次网络传输前应用 `STANDARD_ASR_ALLOW_DOWNLOAD`；锁/断点续传/临时文件/原子替换/跨进程安全归引擎或其原生库。操作后 MUST 重新查询 status 返回新报告，且**最终报告 MUST 保留传入 hook 的每个 target id**（闭包可新增子项、不得静默替换 target；缺失 = `EngineContractError`），**每个被尝试的 target MUST 为 ready**——仍非 ready 即 `ArtifactAcquisitionError(reason="failed")`，target 为可选也一样（原生 standalone 检视不透明的库可用「刚成功的同步获取返回」作该次最终查询的实例内证据；连这也建立不了就绪，就不得宣称成功）。无可运行需求且至少一个**必需**需求被阻塞 ⇒ 抛错；仅可选被阻塞 ⇒ 返回合法报告。部分可运行 ⇒ 获取可运行集、查询最终状态，再对剩余被阻塞的必需需求抛错（可选阻塞随报告返回）。调用方逐需求读报告，不得假设一次原生下载使每个条件依赖就绪。

### AR.4 `refresh` 语义（逐需求） {#ar-4}

`refresh=True` = 重新解析可变源引用并获取变更内容，**不是**重传相同 blob。**目标集**：AR.3 的「非 ready 且 `can_acquire_now=True`」需求，**并上**每个「`source_is_mutable=True` 且 `acquisition_blocker` 为 `None`」的需求（按 `artifact_id` 取并集）。第二个集合**含已 ready 的需求**，这正是 refresh 存在的理由：ready 需求按 §3.3 不变量恒为 `can_acquire_now=False`，只用 AR.3 的规则筛选会把每个浮动引用都漏掉，`pull --refresh` 于是永远发现不了新版本。逐需求生效：`source_is_mutable=False`（pinned commit/digest、运维路径、不透明已装资产）恒为 no-op，与可变兄弟并存也**不使整个操作失败**；带任何 blocker 的可变需求（不限于 `action_required`）**不**因 refresh 重新进 hook（blocker 优先序与最终报告行为照旧）。`reason="unsupported"` 保留给「确有 `source_is_mutable=True` 但引擎无法重新解析该源」的未阻塞需求，MUST NOT 因需求没有可变引用而抛。`STANDARD_ASR_ALLOW_DOWNLOAD=0` 时模板在 target 过滤与 hook 之前**即拒绝**任何含可变需求的 refresh 请求（`reason="downloads_disabled"`）：源重解析本身就是网络元数据请求，即便 blob 全在本地——MUST NOT 静默跳过查询而谎称新鲜。引擎 hook 同理 MUST 取得远端解析确实发生的证据（如比对解析出的版本与源端元数据查询的结果）：原生下载器可能在远端不可达时静默回退到本地缓存而不报错（Hugging Face Hub 客户端即如此），回退成功不是 refresh 成功（首批插件 rollout 的实测缺陷）。就绪 + 每个有效 `may_acquire_during_inference=False` + 可变源已 pin，三者齐备应用才可承诺「下次推理不获取」；一次 refresh 不是持久性保证。

### AR.5 `reason` 的来源与 blocker 优先序 {#ar-5}

closed `reason` 保持可移植（`Literal["downloads_disabled","action_required","unsupported","busy","failed"]`），其取值按抛出情形分三类，MUST NOT 混用——只有第一类读 blocker，另两类抛错时并无 blocker 可读（ready 需求按 §3.3 不变量不携带 blocker，未进入目标集的需求也一样）：**① 目标被阻塞**（无可运行需求而必需需求被阻塞，或最终报告仍有被阻塞的必需需求）：`reason` 由被阻塞需求的 blocker 决定，不从静态上界猜测；多 blocker 时 `action_required` > `downloads_disabled` > `unsupported`，未识别/`x_<vendor>_*` blocker 归入 `unsupported` 档。**② 策略性拒绝**：模板在 target 过滤与 hook 之前拒绝含可变需求的 refresh 请求，取 `downloads_disabled`（AR.4；这是全局下载开关作为 `reason` 来源的**唯一**情形）；引擎不支持显式获取却有可运行目标，取 `unsupported`（AR.4 的「有可变源但无法重新解析」同档）。**③ 操作失败**：原生获取失败、hook 抛出的非工件异常、最终报告里被尝试的 target 或必需需求仍非 ready，一律 `failed`（AR.3、AR.7 ②）；并发获取无法合并时引擎取 `busy`（AR.9），并 SHOULD 带 `retriable_after`。三类共同义务：错误保留完整报告与它已知的全部 action（原始 blocker token 随报告的需求保留）。`retriable_after: float | None`（≥0）替代弱布尔 retriable：建议新操作/新会话的等待秒数，从不使当前流式会话可恢复。

### AR.6 进度 {#ar-6}

模板在 hook 前发 `resolving`、最终查询前发 `finalizing`；引擎可自发更多事件。无总量 ⇒ 不定进度，MUST NOT 编造百分比。事件有序、回调调用不重叠；回调执行线程不可移植，应用回调须线程安全。核心包裹回调：逐事件校验（无效事件 = 引擎的 `EngineContractError`，获取成功后抛）、加锁串行投递、捕获**首个**回调异常并抑制后续投递——回调失败**不是**取消请求，原生操作继续；hook 与最终查询都成功后才抛 `ArtifactProgressCallbackError`（携带最终报告，语义=「工件操作成功、观测者失败」），获取/状态失败优先。首版**不承诺取消**：同步原生下载器多数不能安全停止、`asyncio.to_thread()` 的取消停不掉 worker、线程终止不可接受；async 变体推迟到能提供「协作取消 + 可独立 await 的最终报告」的获取句柄（async 迭代器返回不了最终报告，薄 `to_thread` 包装会误导调用方以为 task 取消能停下载）。

### AR.7 失败优先序（模板） {#ar-7}

① preflight status 失败 ⇒ `ArtifactStatusError`，不开始获取；② 原生获取失败 ⇒ `ArtifactAcquisitionError`（不被失败的最终查询掩盖；应用可再查 status）；③ hook 成功后最终查询失败 ⇒ `ArtifactStatusError`（消息言明「获取可能已成功但终态未知」）；④ 仅当 hook 与最终查询都成功，被捕获的回调失败 ⇒ `ArtifactProgressCallbackError`。中断后的下一次 status 可报 `incomplete/corrupt/missing/unknown`——MUST NOT 假设失败操作未留下文件；核心不回滚不属于它的文件。

### AR.8 错误类型与全链路映射 {#ar-8}

四个公开错误：`ArtifactStatusError`（意外检视失败；可预期的「查不了不透明缓存」不是异常——返回 unknown 需求 + 可选 diagnostic）、`ArtifactUnavailableError(reason, report)`（转写/预热路径因必需工件不可用而无法继续）、`ArtifactAcquisitionError(reason, report?, required_actions, retriable_after?)`（显式获取无法执行其请求的工作，或推理内允许的隐式获取失败；原生异常留 `__cause__`；message/report/action MUST NOT 含凭证、签名 URL 或原始校验错误回显）、`ArtifactProgressCallbackError(report)`。批量侧 R7 豁免见 [§RT R7](./runtime-parameters.md)；流式侧两个专用终态码见 [§流式 6.2](./streaming.md)（producer 在 blanket `except` 之前捕获、只构造固定安全 detail 与 `retriable_after`）；该映射**只覆盖 producer**——会话建立期（`__aenter__` → `_open`，引擎在此材料化 `may_acquire_during_inference` 的工件）抛出的工件错误还没有事件通道，MUST 原样传播给调用方，wire 侧由 server 在会话入口边界映射为同一个握手帧；server 把两者映射 scrubbed 503 + `service_unavailable` 握手帧（把 normative 503 条件从 `ConfigurationRequiredError` 扩为「运维侧配置或工件不可用」；server-api.md §3.7/§4.2），未认证 wire 客户端永远看不到本地路径/action/报告。`EngineBase` **不**在每次转写前做 status preflight（热路径不加文件系统操作，也不阻断合法隐式获取/回退）；各引擎的原生加载守卫把已知的缺失/不完整/损坏翻译成 `ArtifactUnavailableError`、把失败的允许隐式获取翻译成 `ArtifactAcquisitionError`。

### AR.9 并发、安全与下载门控 {#ar-9}

重复获取安全；并发获取 MUST NOT 损坏工件——引擎可合并、阻塞在原生锁上、或抛 `ArtifactAcquisitionError(reason="busy", retriable_after=…)`，MUST NOT 仅因两个应用请求同一模型就并行不安全写。另一进程获取期间 status 保持只读，观测不到稳定快照时报 `incomplete`/`unknown`。**就绪不单调**：OS 可回收托管资产、运维可删缓存、挂载可消失、gated 源的已批准访问可被撤销——每份报告都是时点观测。`STANDARD_ASR_ALLOW_DOWNLOAD=0` 阻断显式与推理路径的**网络**获取，不禁止读取/校验/复制/解压/转换已在本地的工件：显式 `pull` 本身即授权工件工作；推理路径只在声明 `may_acquire_during_inference` 时可做不可分离的本地材料化（CLI 预检通知使该成本可见）；该开关是网络传输策略，不是通用 CPU/磁盘工作的 kill switch。**引擎自有的离线配置（如 `local_files_only` 字段）MUST 在引擎的获取 hook 内自行门控**：模板的 refresh 前置拒绝只咨询全局 `allow_downloads()`，而 ready 需求按 §3.3 不变量不携带 blocker，故引擎级离线策略对模板不可见——不自行门控的引擎会让 `pull --refresh` 绕过它自己文档化的离线承诺（首批插件 rollout 的实测缺陷）。引擎 MUST NOT 经工件 diagnostics 记录凭证、签名 URL、原始原生异常链或校验错误回显。

### AR.10 合规边界 {#ar-10}

本条描述的 `--runtime` 与 `--acquire-artifacts` 是尚未实现的 CLI 旗标，进度见 #53 与 #33。默认合规的目标是零副作用：不加载模型、不跑推理、不联网、不写文件。今天它对 artifact 已经做到；artifact 指模型权重、tokenizer 这类识别时需要或用得上、放在磁盘上的文件，定义见本节 §2。对两个公开的转写方法还没有做到：默认运行仍会用刻意会被拒绝的输入调用 `transcribe()` 与 `start_transcription()`，三个探针的细节见 cli.md「Probe honesty」。合规的引擎在参数检查这一步就返回，不解码音频、不碰模型；`best_effort` 引擎会创建会话对象但不进入它，标准层不开任何连接。不合规的引擎可能真的加载模型，或者向云端发出收费的请求。让默认运行不再调用这两个方法，是 #53 Part 2 的工作，尚未实现。对 artifact，默认合规**零副作用**：只检查声明与调用形状（`declared_metadata.artifacts` 为插件直接 authored、声明不变量、两方法同步且签名正确、`EngineBase` 声明显式获取者已覆盖原生 hook），**从不**调用任一工件操作——对不合规引擎，「调用公开钩子以证明它无副作用」恰会触发那个副作用（#53 边界）。`artifact_status()` 调用进 opt-in `--runtime` 档（检查返回值有效、not-applicable 引擎返回空报告、动态不超静态、常见 Python socket/文件写陷阱无违禁动作——是对被观测 Python 路径的证据，不是对原生代码/子进程/OS API 的证明）；真实获取再单独 opt-in `--acquire-artifacts`（可用网络与磁盘，永不并入 `--runtime`），只检查实际路径触达的行为。合规不证明缓存完整性、不下载全量生产模型矩阵、不接受条款、不测付费推理端点。实施顺序 normative：#53 Part 1 → 版本校验与声明/形状检查 → #53 Part 2 与 #33 共享的 `--runtime` 命名空间 → status 档 → `--acquire-artifacts` 档。

## 5. 附注与理由 {#ar-section-5}

- **为何拒绝 `local | cloud | hybrid`**：捆绑互不蕴含的事实、分类的是部署而非本功能拥有的工件操作。`qwen3-asr/1.7b` 命名开源权重 checkpoint、当前引擎却调用独立部署的 vLLM——工件获取对它不适用，与 loopback 无关。
- **为何三个正交布尔而非互斥模式**：显式获取、推理内自动获取、外部前置动作**并存**（faster-whisper 同时有 `download_model()` 与构造器隐式下载；Vosk 按 config 在 path-only 与自动下载间切换）；正交声明 + 动态 action 覆盖组合而无需 `other/hybrid` 桶。
- **为何 `pull` ≠ `prepare`**：持久化获取与进程内预热的后置条件、成本、生命周期都不同；native 下载 API 可以不把多 GB 模型留在 RAM。`pull --refresh` 补上 docker/ollama/hf 生态中「pull 可变名 = 重解析」的缺口，而普通 `pull` 的帮助文本言明不检查浮动源更新。
- **为何删除推迟**：HF 共享 blob/revision 语义使通用删除不安全（上游 `delete_revisions()` 本身就是 plan-and-execute）；首版以 status + acquire 解决应用缺口而不引入破坏性行为。远端管理端点同理推迟（Speaches 证明有需求；reference server 尚无 operator 授权/角色/磁盘政策；#7 daemon-hub 是重启该讨论的 forcing function）。
- **为何开放词汇**：`extra="forbid"` 封闭**字段**（插件 typo 是错误），开放**值域**（新 token 不应使旧应用拒收报告）——与设计审查综合 §8 的 tolerant-reader 决议一致。
