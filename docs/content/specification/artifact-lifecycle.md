---
title: 推理工件的生命周期
description: 工件状态、获取、刷新、进度和失败优先级。协议 0.2 起适用。
lang: zh-Hans
---

# 推理工件的生命周期 — NORMATIVE {#artifact-lifecycle}

## 1. 如何判断模型能否使用 {#ar-section-1}

发现模型只说明装了相应的插件。即使插件可用，引擎也可能缺少权重、分词器或对齐器。先选定模型和配置，再针对要执行的请求检查这些工件。

- `artifact_status()` 报告哪些工件可用、哪些可以获取、哪些还需要用户操作。CLI 对应 `status`。
- `acquire_artifacts()` 尝试备齐持久工件，例如下载、复制、解压、转换、校验或调用原生安装器。CLI 对应 `pull`。
- [`prepare()`](./init-config.md#ic-11) 在当前进程中预热。CLI 的 `prepare` 可以单独检查这一步。

三种操作都不转写音频。Python 调用示例见[推理工件](../reference/artifacts.md)。判断一次获取的结果时，既要看报告中的整体就绪情况，也要看每项需求。可选工件缺失不一定影响推理，但如果明确尝试了获取，就要报告这次尝试是否成功。

## 2. 哪些资源属于推理工件 {#ar-section-2}

推理工件（inference artifact）是引擎在推理时需要或能用到的持久资源，包括检查点、编译图和系统安装的语音资产。一个逻辑需求可以对应多个协同工作的文件。引擎消费、检查或能要求其他组件提供的资源都在范围内，例如运维人员挂载的 NFS 目录和引擎管理的辅助进程使用的权重。

只供独立推理服务使用、引擎只能通过服务调用间接使用的资源不在范围内。即使服务在本机也一样。例如，调用独立部署的 vLLM 的引擎不管理该服务的模型。随插件一同安装、无需单独提供的工件也无需另行管理。

报告不区分 `local`、`cloud` 或 `hybrid`。工件由谁管理，无法说明推理在哪里发生、音频是否离开设备、是否收费或需要什么硬件。披露这些属性需要各自的字段。

## 3. 声明与报告 {#ar-section-3}

### 3.1 类声明 `declared_metadata` {#ar-section-3-1}

`StandardASR` 和 `EngineBase` 要求插件提供 `declared_metadata: ClassVar[DeclaredEngineMetadata]`。这是与 `properties`、`declared_capabilities`、`config_type` 并列的第四项声明。`artifacts` 节用 `ArtifactDeclaration` 描述模型的工件。计划中的硬件声明（#8）和模型卡（#19）也作为同级节加入。

已知节使用 `extra="forbid"`，拒绝未知字段。根层保留未知的字符串键及其 JSON 值，以便旧版本读取新节。合规检查按 §3.3 区分标准节和插件扩展。

`GET /v1/metadata/{model}` 和 `standard-asr show` 只加载所选模型的声明，使用 `DeclaredEngineMetadata.to_protocol_dict()` 提供的同一份 JSON。读取失败见[服务器规范](./server-api.md)。`standard-asr list` 和 `GET /v1/models` MUST NOT 加载入口点目标、导入插件或读取这份声明。一个插件无法导入时，应用仍能看到其他模型。

### 3.2 三个独立的布尔字段 {#ar-section-3-2}

`ArtifactDeclaration` 描述某个模型预设在所有受支持的配置与请求中可能有的行为。只要存在一个符合条件的组合，相应字段就为 `True`。

| 字段 | 取 `True` 的条件 |
| --- | --- |
| `applicable` | 引擎使用需要单独提供的持久工件。 |
| `supports_explicit_acquisition` | 应用可以显式请求引擎获取工件。 |
| `may_acquire_during_inference` | 正常推理期间，引擎可能自行获取工件。 |

`applicable=False` 时，后两项 MUST 都是 `False`。反过来，如果只能由运维人员提供模型文件，声明为 `True, False, False`。引擎也可以同时支持 `pull` 和首次推理时自动获取。决定本次实际需求的是实例报告。

三个字段都没有默认值。无需单独管理工件时，显式使用 `NO_ARTIFACT_LIFECYCLE` 作为 `artifacts` 的值。插件自己的基类可以提供共享声明。仅继承核心 `EngineBase` 的占位值会得到 `declared_metadata_core_placeholder`。静态类型和合规检查（`inspect.getattr_static`）负责确认声明，核心不在 `__init_subclass__` 中执行此检查。

### 3.3 报告、需求与开放词汇 {#ar-section-3-3}

以下数据模型在 Python 中使用 Pydantic v2，冻结字段，拒绝额外键。状态等字段的取值允许扩展。

#### 请求范围 {#artifact-context}

`ArtifactContext` 包含 `mode` 和 `params`，默认分别为 `None` 和一份空的 `RuntimeParams`。未给模式时，优先取存在的 `batch` 域，否则取唯一声明的模式。没有明确选择时抛 `ConfigError`。显式指定不支持的模式抛 `ValueError`。

实现说明：如果两个模式都未声明，且工件不适用，`EngineBase` 在省略模式时用 `batch` 标记空报告。这不表示引擎支持批量转写。

#### 单项需求 `ArtifactRequirement` {#artifact-requirement}

每项有展示名 `label` 和引擎范围内的 `artifact_id`。标识符符合 `^[A-Za-z0-9][A-Za-z0-9._:-]{0,127}$`，在一份报告中唯一。`required_for_inference` 表明推理是否必需，`may_acquire_during_inference` 表明推理时能否自行获取，`source_is_mutable` 表明源引用是否可能指向新内容。

`state` 可以是 `ready`（已就绪）、`missing`（缺失）、`incomplete`（不完整）、`corrupt`（已知损坏）或 `unknown`（不能确定）。`not_applicable` 只能用于报告。`location` 存在时 MUST 是绝对路径。可选的 `size_bytes` 和 `expected_size_bytes` 均为非负数，`artifact_version` 是引擎提供的版本标识。多项需求可以共享数据，大小总和可能超过实际磁盘占用。标识和路径不授予删除权限。

`can_acquire_now` 说明现在能否显式获取。`acquisition_blocker` 说明为什么做不到。`required_actions` 列出用户或运维人员要完成的动作。

- 已就绪时，`can_acquire_now=False`，没有阻碍和动作。刷新是单独的请求，见 [AR.4](#ar-4)。
- 未就绪时，`can_acquire_now=True` 当且仅当没有阻碍。此时也没有动作。`unknown` 仍可能允许获取。
- 对标准阻碍，`action_required` 与存在动作互为充要条件。例如，需要用户提供文件时使用 `provide_artifacts`。
- 只有本可显式获取、但需要被禁止的网络传输时，才用 `downloads_disabled`。仍可从本地解压时不适用。
- 仅首次推理能获取，或没有已知动作能改善状态时，用 `unsupported`，动作列表为空。

`ArtifactAction` 的 `kind` 取 `accept_terms`、`authenticate`、`request_access`、`provide_artifacts`、`install_external` 或 `other`。`message` 描述要做的事。可选 `url` 只作展示，使用带主机名的 HTTPS 地址，不能包含用户名、密码或凭据。

#### 整体就绪情况 `ArtifactReport` {#artifact-readiness}

报告保存已解析的 `mode`、`applicable`、需求元组 `requirements`、诊断元组 `diagnostics` 和 `readiness`。`from_requirements()` 按以下顺序计算 `readiness`。序列化时保留该字段，校验时拒绝与计算结果不符的已知值。

1. `applicable=False` 时，需求必须为空，结果为 `not_applicable`。
2. 所有必需项都是 `ready`，或没有必需项，结果为 `ready`。
3. 任一必需项为 `missing`、`incomplete` 或 `corrupt`，结果为 `unavailable`，即便还有未确定的项。
4. 其余情况为 `unknown`。

例如，权重已就绪，可选的对齐器缺失，整体仍为 `ready`。若对齐器可以获取，`pull` 仍会尝试。

#### 读取新版本的值 {#artifact-vocabulary}

`state`、`readiness`、`acquisition_blocker`、动作的 `kind`、进度的 `phase` 和 `unit` 都是符合 `^[a-z][a-z0-9_]{0,63}$` 的开放字符串。消费者保留并原样序列化不认识的值，按以下规则作决定。

- 未知状态按 `unknown` 处理，未知整体就绪值按未就绪处理。
- 未知阻碍阻止获取。需要给错误分类时按 `unsupported` 处理。
- 未知动作用 `message` 展示。未知进度阶段只供展示。

生产者 MUST 只发出标准值或 `x_<vendor>_*` 形式的扩展。检查生产者是否误用未加前缀的名称时，要比较完整协议版本。只有生产者版本不高于读取方时，才执行这项检查。若生产者的次版本或补丁版本更新，其未知标准节可能是合法补充，MUST NOT 当成缺少前缀的厂商扩展。加入会改变消费者控制流的标准值需要升主版本，稳定前的版本规则见 [AR.1](./protocol-version.md)。

## 4. 操作规则 {#ar-section-4}

### AR.1 协议版本与兼容性 {#ar-1}

[AR.1 全文](./protocol-version.md)规定版本号、检查时机和冻结规则。检查工件前，先确认可以按当前协议解释该引擎。

### AR.2 只读检查 `artifact_status()` {#ar-2}

在已配置的实例上执行。构造时不做文件或网络操作，见 [IC.9](./init-config.md#ic-9)。不论引擎的 `strict` 设置如何，标准参数和语言均按 `best_effort` 解析，诊断并入报告。错误引擎的 `provider_params` 仍会抛 `InvalidProviderParamError`，见 [RT R3](./runtime-parameters.md#rt-r3)。

检查 MUST NOT 加载权重、初始化加速器、运行推理、发起应用层网络请求或创建、修复、删除文件。引擎 MAY 检查文件系统、本地缓存索引或操作系统的资产清单。完整性检查太昂贵时返回 `unknown`。只有已有可靠证据时才报告 `corrupt`。

外部状态不变时，重复检查 MUST 返回相同的报告。检查无需掌握远端审批或条款接受情况。获取时才发现的前置条件随错误作为新动作返回。挂载的文件系统也可能阻塞，协议不保证延迟上限。扫描多个模型的应用要自行安排工作线程和超时。

声明为 `applicable=False` 的模型返回不适用的报告。动态报告 MUST 限于静态声明允许的范围。`applicable`、`can_acquire_now` 或 `may_acquire_during_inference` 超过对应上限时，`EngineBase` 抛 `EngineContractError`。

### AR.3 显式获取 `acquire_artifacts()` {#ar-3}

这是同步操作。配置和上游解析结果不变时，重复调用是幂等的。不得转写音频或调用计费推理端点。每次网络传输前都要检查 `STANDARD_ASR_ALLOW_DOWNLOAD`。锁、断点续传、临时文件、原子替换和跨进程安全由引擎或原生库负责。

先查状态。普通获取选择所有未就绪且 `can_acquire_now=True` 的需求，包括可选项。`refresh=True` 时按 AR.4 扩大目标范围。

1. 没有目标时，若必需项受阻，按 AR.5 抛错。若只有可选项受阻，或工件不适用，返回当前报告。
2. 有目标时，先让引擎处理这些目标。即使另有必需项受阻，也要先完成可以做的工作。
3. 获取完成后 MUST 重新查询状态。最终报告 MUST 保留传给引擎的每个目标标识。可以增加新发现的依赖，不能用其他标识替代原来的目标。漏掉目标抛 `EngineContractError`。
4. 每个尝试过的目标 MUST 为 `ready`，即便它是可选的。否则抛出 `reason="failed"` 的 `ArtifactAcquisitionError`。原生库无法单独检查缓存时，引擎可以用刚刚成功的同步获取结果作为本实例此次最终查询的证据。仍无法确认时不能报成功。
5. 对剩余受阻的必需项按 AR.5 抛错。若还有其他未就绪的必需项，也报告失败。否则返回新报告，可选项的阻碍随报告返回。

一次原生下载未必能备齐所有按条件加载的依赖。调用方要逐项读取最终报告。

### AR.4 刷新可变来源 `refresh` {#ar-4}

刷新（CLI 的 `pull --refresh`）会重新解析分支、标签、别名等可变引用，只获取发生变化的内容。按 `artifact_id` 合并两组目标。

- 普通获取已经会处理的全部需求。
- `source_is_mutable=True` 且 `acquisition_blocker is None` 的全部需求，包括已经就绪的项。

已就绪的需求按 §3.3 永远为 `can_acquire_now=False`。只检查这个字段会漏掉指向新版本的分支。相反，带有任何阻碍的可变需求都不能因刷新而进入目标集合。

固定提交、摘要、运维提供的路径和不透明的已安装资产等不可变来源，不做额外刷新。若它们缺失且可以获取，普通获取规则仍适用。只有确实有未受阻的可变目标、引擎却不能重新解析时，才因这项刷新请求报告 `unsupported`。MUST NOT 仅因没有可变引用就抛错。

刷新请求中只要有任一可变需求，且全局策略禁止下载，模板就在筛选目标和调用引擎之前以 `downloads_disabled` 拒绝。即使所有文件都已在本地或该项受阻也一样。重新解析源本身需要网络元数据查询，MUST NOT 跳过查询却声称已刷新。

引擎的获取方法 MUST 掌握远端查询确实发生的证据，例如核对远端元数据返回的版本。一些下载器在网络不通时会退回本地缓存。读到缓存只能说明本地有文件。

要向用户承诺下次推理不会获取工件，应先确认已就绪、每个生效的 `may_acquire_during_inference` 都为 `False`，并把可变来源固定到具体版本。一次刷新没有持续保证。

### AR.5 获取失败的原因与优先级 {#ar-5}

`ArtifactAcquisitionError.reason` 只取以下五种值。三种错误来源 MUST NOT 混用。

1. 必需项受阻时，根据受阻项的 `acquisition_blocker` 判断。多个阻碍并存时依次优先选 `action_required`、`downloads_disabled`、`unsupported`。未知阻碍和厂商扩展归入 `unsupported`，原值留在报告里。不能从类声明猜测阻碍。
2. 操作被拒绝时，AR.4 的全局下载策略直接给出 `downloads_disabled`。只有这个情形从全局开关直接取原因。有目标但引擎不支持显式获取，或无法刷新可变目标时，给出 `unsupported`。
3. 原生获取失败、引擎获取方法抛出意外异常，或尝试过的目标仍未就绪，使用 `failed`。处理完受阻的必需项后，若仍有未就绪的必需项，也用 `failed`。无法合并的并发获取可报告 `busy`，并 SHOULD 给出 `retriable_after`。

三类错误都要保留完整报告和已知的全部外部动作。调用方同时查看报告中每项的 `required_actions` 和错误自身的动作列表。`retriable_after` 可以是 `None` 或有限非负秒数，表示发起新操作或新会话前的建议等待时间。它不能恢复当前流式会话。

### AR.6 进度与回调 {#ar-6}

提供 `progress` 时，模板在调用获取方法前发出 `resolving`，在最终查询前发出 `finalizing`。引擎可以另发 `transferring`、`extracting`、`converting`、`verifying` 等阶段。不需要执行获取方法时，没有这组进度事件。

每个 `ArtifactProgress` 有 `phase`，可带 `artifact_id`。`completed_units` 和 `total_units` 是可选的非负整数。只要给了任一计数就要给 `unit`（如 `bytes` 或 `files`），没有计数不能给单位。两者都给出时，已完成量不能超过总量。总量未知时显示不定进度，MUST NOT 编造百分比。

回调是同步函数，接收一个进度事件，返回 `None`。核心校验事件，按顺序加锁投递，不会重叠调用。线程由实现决定，应用的回调要能安全地跨线程使用。无效事件属于引擎错误，获取成功后抛 `EngineContractError`。

回调首次抛错后，核心停止进一步投递，获取照常继续。只有获取和最终查询都成功时才报告 `ArtifactProgressCallbackError`，并带上最终报告。调用方可以据此判断工件已经备好。

本版没有取消获取的保证。取消 `asyncio.to_thread()` 的等待无法安全停止正在写文件的同步下载器。异步接口待能同时支持协作取消和单独等待最终报告时再定义。

### AR.7 多个步骤出错时先报哪一个 {#ar-7}

1. 首次状态检查意外失败，抛 `ArtifactStatusError`，不开始获取。
2. 原生获取失败，抛 `ArtifactAcquisitionError`。不要让后续检查覆盖该失败。应用可以再次查询状态。
3. 获取成功但最终状态检查意外失败，抛 `ArtifactStatusError`，消息说明获取可能已完成、最终状态未知。
4. 获取和最终检查都成功后，才报告回调失败 `ArtifactProgressCallbackError`。

这是操作失败的优先级。引擎违反调用契约时，模板仍保留 `EngineContractError`。中断后的检查可能返回 `incomplete`、`corrupt`、`missing` 或 `unknown`。调用方 MUST NOT 假设失败操作没有留下文件，核心也不会回滚引擎管理的文件。

### AR.8 错误在各接口中的表现 {#ar-8}

- `ArtifactStatusError` 表示检查意外失败。若早就知道原生缓存不提供查询，返回 `unknown`，可附诊断。
- `ArtifactUnavailableError` 表示推理或预热因缺少可用的必需工件而无法继续。携带 `report`。`reason` 为 `missing`、`incomplete`、`corrupt`、`unknown`、`action_required` 或 `downloads_disabled`。
- `ArtifactAcquisitionError` 表示无法完成显式获取，或已获准的隐式获取失败。除 `reason` 外可带 `report`、`required_actions` 和 `retriable_after`。原生异常保留在 `__cause__` 中。`EngineBase` 发现获取方法抛出的此类错误没有报告时，附上获取前的报告。消息、报告和动作 MUST NOT 包含凭据、签名 URL 或原始校验错误回显。
- `ArtifactProgressCallbackError` 表示获取成功但回调失败，携带最终 `report`。

`EngineBase` 不在每次转写前检查文件。引擎加载工件时，把已知的缺失、不完整或损坏转换为 `ArtifactUnavailableError`，把已获准却失败的隐式获取转换为 `ArtifactAcquisitionError`。批量转写直接传播这两种异常，见 [RT R7](./runtime-parameters.md#rt-r7)。

流式会话进入阶段（`__aenter__` 调用 `_open`）还没有事件通道。这两种异常 MUST 原样传播给调用方。事件生产者运行期间则在处理一般异常之前捕获它们，分别发出终止错误 `artifact_unavailable` 和 `artifact_acquisition_failed`。事件只带固定的安全说明，后者可另带 `retriable_after`。见 [ST §6.2](./streaming-sessions.md#st-6-2)。

[参考服务器](./server-api.md)对这两种异常返回脱敏的 HTTP 503。WebSocket 建立会话时使用 `service_unavailable` 握手错误，建立后使用上述终止事件。客户端不会收到本地路径、动作或报告。

### AR.9 并发、安全与下载限制 {#ar-9}

并发获取 MUST NOT 损坏工件。引擎可以合并请求、等待原生锁，或抛出 `reason="busy"` 的 `ArtifactAcquisitionError`。MUST NOT 因两个应用请求同一模型就允许不安全的并行写入。其他进程获取期间，状态检查仍为只读。看不到稳定快照时报告 `incomplete` 或 `unknown`。

每份报告只代表检查时的状态。系统可能回收资产，运维人员可能删除缓存，挂载可能消失，已批准的访问也可能被撤销。

[下载政策](./download-policy.md)禁止下载时，显式获取和推理都不能通过网络获取工件。本地读取、校验、复制、解压和转换仍可进行。显式请求 `pull` 就授权执行这些工件操作。推理时，只有声明了 `may_acquire_during_inference` 才能执行与加载不可分开的本地准备工作。CLI 的转写预检只看尚未就绪的必需项。该项允许推理时获取，或整体就绪情况未知且类声明允许这种获取时，才会提示可能产生的成本。

引擎自有的离线策略（如 `local_files_only`）MUST 在引擎的获取方法中自行检查。模板刷新前只检查全局 `allow_downloads()`，而就绪项无法用阻碍表达离线策略。如果引擎省略检查，刷新可能违反它自己的离线承诺。

引擎 MUST NOT 通过工件诊断记录凭据、签名 URL、原始异常链或校验错误回显。

### AR.10 合规检查的范围 {#ar-10}

当前合规检查只读取工件声明和调用签名。它检查插件是否提供 `declared_metadata.artifacts`、字段约束是否成立、两个方法是否同步且签名正确，以及声明显式获取的 `EngineBase` 子类是否覆盖获取方法。默认检查绝不调用两项工件操作。即使只为验证只读行为而调用，错误的插件也可能引起副作用。

这项保证限于工件接口。默认合规检查仍会用预计应被拒绝的输入调用 `transcribe()` 和 `start_transcription()`。合规的严格模式引擎会在参数检查时拒绝请求，不解码音频或加载模型。`best_effort` 引擎可能创建会话对象，检查不会进入会话，标准层不建立连接。不合规的插件可能加载模型，甚至发出计费请求。三个探测的具体条件见 [CLI 规范](./cli.md)。

以下两项开关尚未实现。目标是让默认检查既不加载模型和运行推理，也不联网或写文件。

- `--runtime` 将显式启用 `artifact_status()` 检查。核对返回值、工件不适用时的空报告、动态声明范围以及常见 Python 套接字和文件写入行为。这只能覆盖观察到的 Python 路径，无法证明原生代码、子进程和系统 API 没有副作用。
- `--acquire-artifacts` 将单独启用真实获取，可能使用网络和磁盘。它不会并入 `--runtime`，也只能检查实际走过的路径。

规定的实施顺序为 #53 第一部分、版本与声明和签名检查、#53 第二部分与 #33 共用的 `--runtime`、状态检查、最后才是 `--acquire-artifacts`。合规检查不证明缓存完整，不下载全套生产模型，不代用户接受条款，也不测试付费推理端点。

## 5. 范围之外的操作 {#ar-section-5}

多个预设或版本可能共享同一份数据。例如，Hugging Face 的 `delete_revisions()` 要先制定删除计划，再执行。仅凭报告中的位置或大小无法判断删掉文件会影响哪些模型，当前协议不提供通用删除操作。

参考服务器只公开静态声明。远端管理还需要操作员授权、角色和磁盘使用政策。是否加入这些操作留待常驻服务的设计（#7）处理。
