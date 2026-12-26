---
title: 引擎配置
description: 引擎身份、凭据、环境变量、配置校验和进程内预热。
lang: zh-Hans
---

# 引擎配置 — NORMATIVE {#init-config}

## IC.1 一个实例用一份配置 {#ic-1}

引擎在构造时读取配置，实例在整个生命周期内使用这些设置。应用选择模型后，可以先查 `ModelRegistry.config_schema()`，再根据返回的 JSON Schema 生成表单。没有声明 `config_type` 时，这个方法返回 `None`。

Python 配置继承基于 Pydantic v2 的 `BaseConfig`（由 `standard_asr.engine` 导出）。基类提供引擎标识 `engine`、参数策略 `strict` 和私有地址开关 `allow_private_urls`。引擎再加入适用的[标准字段](#ic-5)和自有字段。

## IC.2 入口点与引擎身份 {#ic-2}

配置中的 `engine` MUST 等于模型入口点决定的 `engine_id`。先校验 `<engine_id>/<model_name>` 的左段。首字符为小写 ASCII 字母或数字，之后还可以用 `-`、`_` 和 `.`。再按 PEP 503 把连续的这些分隔符换成一个 `-`。例如，`my_asr/tiny` 对应 `my-asr`。大写字母在校验时就会被拒绝。注册表按这个标识查找引擎，插件不能另起一个路由名。插件可以独立安装，应用无需把所有配置类列进同一个 `Union`。

### 模型键 {#model-key}

注册插件时，`standard_asr.models` 入口点名称 MUST 恰好包含一个斜线。斜线后的预设名区分大小写，以 ASCII 字母或数字开头，其余字符还可以用 `.`、`_`、`+`、`%`、`:` 和 `-`。引擎的 `properties.model_id` MUST 与规范化后的完整键一致。

默认预设用空名字，声明为 `my-asr/`，此时 `properties.model_name=""`。Python 记录警告，作者应说明默认预设的含义。只有查找时可以用 `my-asr` 代表 `my-asr/`，没有默认预设就查找失败。

### 配置和冲突 {#engine-identity}

Python 作者在配置类中把 `engine` 限定为规范化后的引擎标识，例如 `engine: Literal["my-asr"] = "my-asr"`。`ModelRegistry.create()` 将参数传给入口点工厂，不会自动注入 `engine`。应用只需选择预设。

发现层 MUST 检测两个发行包使用同一规范化 `engine_id` 的情况。即使模型名不同，或重复模型键按 `on_conflict` 只保留了一项，也要检测。否则安装顺序可能改变路由。

- `discover_models()` 默认记录警告，把冲突的标识放入 `ModelRegistry.shadowed_engine_ids`。严格发现抛出 `EntrypointValidationError`。
- `check_entrypoints()` MUST 为每个冲突标识生成级别为 `error` 的 `engine_id_collision`，且 MUST 在默认检查中也报告。
- 对无效入口点名称，合规检查 MUST 把严格发现抛出的 `EntrypointValidationError` 转为 `entrypoint_invalid` 错误，再以宽松模式重新发现并检查其他有效引擎。调用方得到一份报告。默认的宽松发现本身只记录警告并跳过无效名称。传入已有注册表会跳过发现。

## IC.3 凭据保护 {#ic-3}

### 声明和输入 {#credentials}

API 密钥和令牌属于凭据。`base_url`、`region` 和 `org_id` 用于路由，可以显示、序列化和记录。不要把凭据放进这些字段。

凭据字段 MUST 使用 `SecretStr` 或 `SecretBytes`，且 MUST 是 `BaseConfig` 的顶层标量字段。注解 MUST 只选其中一种类型，可以再允许 `None`。例如，`SecretStr | int` 允许明文绕过保护，`SecretStr | SecretBytes` 无法确定如何处理传入的字符串，两者都不合法。

```python
from typing import Literal

from pydantic import SecretStr
from standard_asr.engine import BaseConfig, secret_field


class Config(BaseConfig[Literal["demo"]]):
    engine: Literal["demo"] = "demo"
    key: SecretStr = secret_field(default=...)
```

类型和 `secret_field` 标记 MUST 成对出现。顶层字段注解中任何位置出现凭据类型，该字段 MUST 带标记。标记或未标记的凭据类型 MUST NOT 藏在子模型或 `list[SecretStr]` 等容器中。多项凭据分别声明为顶层标量。否则按字段名遮蔽、保留空白和读取原值都可能失效。

凭据可以是必填项（如上例），也可以默认使用同类型的实例。只有注解允许 `None` 时才能默认使用 `None`。Pydantic 通常不校验默认值，配置类在定义时就拒绝明文默认值、`default_factory` 和以上不合法的声明。

对任何 `Mapping` 输入，包括 `MappingProxyType` 这样的只读映射，先按字段类型包装凭据，再做普通字符串的空白处理。保留凭据首尾的空白。`SecretStr` 保留字符串原文，按 UTF-8 解码 `bytes` 和 `bytearray`，非法编码报错。`SecretBytes` 保留字节内容，按 UTF-8 编码字符串。Python 的 `model_validate_json()` 和 `model_validate_strings()` 也经过映射校验。不能从任意对象的属性提取配置。

### 未声明的键和序列化 {#config-shape}

配置输入 MUST 限于已声明的键。保留 `BaseConfig` 的 `extra="forbid"`。若接受额外字段，遮蔽逻辑可能漏掉其中的凭据。若忽略额外字段，用户把 `beam` 拼成 `baem` 就会在不知情时用上默认值。

各层子模型、`TypedDict` 和 dataclass 也 MUST 拒绝未声明的键。Python 在定义类时检查 Pydantic 核心 schema 的有效 `config.extra_fields_behavior`。找不到策略或策略不是 `forbid` 就拒绝定义。普通 `TypedDict` 和标准库 dataclass 可以继承外层配置。嵌套的 `BaseModel` 需声明 `model_config = ConfigDict(extra="forbid")`，Pydantic dataclass 需设置 `config=ConfigDict(extra="forbid")`。

输出要能由已声明的输入字段解释。Python 在定义类时检查本类、继承的声明、联合类型、容器、`Annotated` 元数据和嵌套子模型，拒绝以下情况。

1. 字段没有完整类型，如 `Any`、`object`、未指定元素类型的容器和 `dict[str, Any]`。改用具名子模型或明确的联合类型，如 `dict[str, str | int | bool | None]`。先定义或导入被引用的类型，避免无法解析的前向引用。
2. `SerializeAsAny` 会让运行时对象决定输出，子类可能带入未声明的内容。
3. `@computed_field`、`@model_serializer`、`@field_serializer`、`PlainSerializer` 和 `WrapSerializer` 能在遮蔽前把其他字段的凭据写入新键。派生值用普通 `@property` 或在引擎内计算。Python 还禁止直接或经由基类覆盖 `public_dump`、`reveal_dump`、`model_dump`、`model_dump_json` 和 `__iter__`。
4. `exclude=True` 会使持久化时丢失配置，重载后使用不同的值。

这些检查防止受信插件的常见失误。它们不会证明自定义 `__get_pydantic_core_schema__` 或任意插件代码的安全性。凭据 MUST 保存在带标记的凭据字段里，MUST NOT 复制到其他字段或对象状态中。冻结配置只能阻止直接赋值，不能阻止修改嵌套值，普通字符串也无法说明自己是否来自凭据。

### 对外输出与进程内使用 {#credential-output}

`secret_field` 用 `json_schema_extra` 声明 `format="password"`、`writeOnly=true` 和 `secret=true`。界面用只写的密码输入框。如果 REST 接口接受凭据，只能通过 POST 提交，GET 不回传。当前参考服务器只提供 `GET /v1/config-schema/{model}` 查询声明，没有提交引擎配置的路由。转写请求不接受这些凭据。

`/v1/models`、持久化和遥测只使用脱敏数据。需要序列化配置时调用 `public_dump()`。它按 JSON 模式导出，再按字段名把每个值不为 `None` 的凭据替换为 `SECRET_MASK`。重新加载配置时另行提供凭据，遮蔽后的值无法还原。

`repr`、`str` 和默认 `model_dump_json()` 不显示凭据明文。默认 `model_dump()` 的 Python 对象仍含可解包的凭据，不能把它交给外部。仅在进程内调用需要明文的引擎 SDK 时显式调用 `reveal_dump()`。其结果 MUST NEVER 写入日志、持久化、发往 `/v1/models` 或进入遥测。

### 异常链和运维日志 {#credential-logs}

普通错误消息可以帮助运维人员定位故障。Pydantic `ValidationError` 回显的输入 MUST NEVER 进入日志，包括包装异常的堆栈。`runtime.redaction.log_exception_safely` 采用以下规则。

1. 从当前异常沿 `__cause__` 追溯。没有显式原因时沿 `__context__` 追溯，即使 `raise ... from None` 抑制了显示。限制链长并检查循环。
2. 链中没有 `ValidationError` 时记录原生堆栈。只要有一个这样的错误，就改用 `safe_exception_summary`，逐项给出类型与消息，省去原始堆栈。
3. 校验错误与 [HTTP 422](./server-safety.md#validation-errors) 共用脱敏规则。只重建 `type`、`loc` 和 `msg`，丢弃 `input`、`ctx`、`url`。位置包含凭据名，或消息逐字含有出错的输入值时，消息改为 `[redacted]`。模型级校验的位置可能为空，因此也比对输入字典中各字段的值。位置中不像字段名的字符串替换为 `[redacted-key]`，保留 Pydantic 的结构标记和非字符串部分。
4. 其他异常用 `str()`。若包装消息逐字复制了链上校验异常的文本行，扣留该消息。`str()` 自身失败时用占位文本。每项都要限长并折成单行，按 `str.splitlines()` 处理包括 NEL、`U+2028`、`U+2029` 在内的行边界。

实现限制：当前 Python 实现最多追溯 8 项，只用去掉首尾空白后至少有 16 个字符的校验错误行查找复制的文本。普通消息会折行并截断，但直接拼接的校验消息仍可能跨行或过长。[服务器规范](./server-safety.md#operator-logs)要求运维输出省略被拒绝的未知键，目前短的字段名仍可能保留。插件不要在校验消息里插入原始数据和换行。

这些规则不能可靠识别改写或重编码的值、复制消息后丢弃的异常链、显式 `__cause__` 遮住的 `__context__` 或外形正好像字段名的敏感值。记录异常时也要检查自己传给日志函数的消息和参数。

## IC.4 用环境变量补齐配置 {#ic-4}

### 字段值的来源 {#config-precedence}

调用 `Config.from_env(engine_id, **explicit)` 时，先看调用方是否给出了这个字段，再查对应环境变量，最后才使用字段默认值。必填字段仍缺失就报错。直接调用配置类的构造器不会读取环境变量。引擎工厂应在构造配置时应用这项规则。

显式传入 `None` 也算给了值，会阻止环境变量生效。想让环境变量生效的包装函数应省略这个键。显式传入非法值时直接报错，不从环境变量补救。同一字段同时传入两个键也会报错。

`from_env` 只有在所有错误都是可从环境读取、确实没给值的顶层必填字段缺失时，才抛 `ConfigurationRequiredError`。其他校验错误（包括子模型缺字段）抛 `ConfigError`。单独调用 `env_overrides()` 返回的字典可能含明文凭据，不要记录。

### 名称与别名 {#config-names}

变量名为 `STANDARD_ASR_<NORMENGINE>__<NORMFIELD>`。把引擎标识与字段名分别转成大写，将每段连续的非 `A–Z`、非 `0–9` 字符替换为一个 `_`，再用双下划线连接两段。例如，`openai` 的 `api_key` 对应 `STANDARD_ASR_OPENAI__API_KEY`，`openai-api` 的 `key` 对应 `STANDARD_ASR_OPENAI_API__KEY`。单下划线无法区分这两个变量。同一配置类中两个字段对应同一变量时，读取环境变量会报错，即使该变量未设置。

所有标准和引擎自有字段都按字段名查找，包括 `device`、`download_root`、`beam_size` 和 `model_path`。只排除三项。`engine` 由入口点决定，`strict` 和 `allow_private_urls` 只能显式配置，防止环境变量改变参数策略或放宽地址检查。多账户的 profile 段留待以后定义。

引擎负责把供应商的名字（如 `xi-api-key`）映射到配置字段。判断是否已显式给值、保留凭据空白和定位缺失字段时，用同一组输入键。

- 规范字段名始终可用。另可使用字符串 `validation_alias` 或全部为字符串的 `AliasChoices`。没有单独指定 `validation_alias` 时，字符串 `alias` 也可用于输入。单独指定后，`alias` 只用于输出。
- 定义类时拒绝 `AliasPath`，包括出现在 `AliasChoices` 中的路径。输入键 MUST 跨字段唯一。同一字段的重复声明只计一次。显式给出任一输入键就会阻止该字段的环境变量生效。

### 字符串与 JSON {#config-env-codec}

环境变量总是字符串。对 `SecretStr`、`Path` 等标量，把原串交给字段校验。对列表、字典和子模型，先调用 `json.loads`。例如 `default_candidate_languages` 可以用 `["en","ja"]`。解码失败时保留原串交给构造器报错，不丢弃这个值。

分类 MUST 依据 Pydantic 的核心 schema。仅查看注解的类型名会漏掉 `Mapping`、`Sequence`、`TypedDict` 和 dataclass 等合法声明。穿过 `nullable`、`default`、联合类型、`json-or-python` 以及校验函数等包装后，按下列规则处理每个分支。

1. 遇到 `list`、`set`、`frozenset`、`tuple`、`dict`、`typed-dict`、`model`、`dataclass` 或 `generator`，按 JSON 解码，停止向内检查。成员类型只描述文档内容。
2. 遇到 `Json[T]` 对应的 `json` 节点，也停止检查，保留原串。该类型自行解析 JSON，不能预先解码。
3. 只有明确的结构化类型才预先解码。未知形态保留原串，避免把字符串 `"123"`、`"null"` 误解为整数或空值。
4. 如果一个字段既能接收标量又能接收结构化输入（如 `str | list[str]`），MUST 在定义类时拒绝，不能等到读取环境变量时再猜测。

## IC.5 如何判断一个设置是否适用 {#ic-5}

在配置类中加入相应的 mixin 就引入一组标准字段。`DeviceConfigMixin` 提供设备选项，`LanguageConfigMixin` 提供默认语言和候选语言，`DownloadConfigMixin` 提供下载目录，`CredentialsConfigMixin` 提供凭据和路由设置。

界面只显示配置类声明的字段。没有这个字段表示不适用。有字段且有默认值表示适用，用户可以接受默认值。单次请求可用哪些功能则看[实例能力](./capabilities.md#c-3-1)。

## IC.6 默认语言 {#ic-6}

只要 `selectable_languages` 非空，配置 MUST 提供 `default_language`，可以由类给出默认值。即使只有一种可选语言或只有 `["auto"]` 也一样。`<mode>.language.runtime_override` 只决定请求能否覆盖这个值。见 [LANG R1](./language-selection.md#lang-r1)。

## IC.7 配置和请求参数的分界 {#ic-7}

权重路径、设备、凭据、固定批量大小、对齐器和默认语言等实例存续期间不变的选择放入配置。模型由入口点的预设确定，配置中不设 `model` 选择器。

一个引擎选项即便可以传给构造器，只要能逐次请求改变，就作为请求参数传入。没有对应标准参数时用 [`provider_params`](./runtime-parameters.md#rt-r3)。

## IC.8 一个模型需要多个文件时 {#ic-8}

引擎可以按模型系列声明嵌套子模型，描述一组文件的位置。协议不规定这组字段的结构。核心 MAY 提供路径拼接工具。文件如何布局、是否完整、能否使用，由引擎判断。

例如，识别器可能需要词表、编码器、解码器和连接网络四个相互匹配的文件。即使某条路径存在，也不能据此断言模型可用。引擎按一个[逻辑需求](./artifact-lifecycle.md#ar-section-3-3)报告这组文件的状态。

## IC.9 构造与延迟加载 {#ic-9}

`__init__` 读取配置时 MUST 保持无副作用。不能创建文件或目录、探测路径、初始化 GPU 或访问网络。这样应用可以先解析配置、构造实例，再调用 `artifact_status()` 观察实际需要的工件。

后续操作产生的副作用 MUST 限于相应的步骤。工件检查与获取遵守 [AR.2–9](./artifact-lifecycle.md#ar-2)，进程内预热见 IC.11。推理路径 MAY 延迟加载。插件 MAY 用私有方法在预热和推理之间复用加载逻辑。第一方插件常用的 `_ensure_model_loaded` 没有对应的核心钩子。

`allow_downloads()` 只限制 [AR.9](./artifact-lifecycle.md#ar-9) 定义的网络获取。本地读取、校验、复制、解压、转换和加载仍可进行。使用 `DownloadConfigMixin` 的引擎按[下载政策 §3](./download-policy.md#3-cache-location)选择目录。`resolve_download_root()` 依次考虑配置的 `download_root`、`STANDARD_ASR_MODEL_DIR`、原生库默认缓存、`resolve_cache_dir()` 的共享缓存。前两项均未设置且 `has_library_default=True` 时返回 `None`，引擎把它传给原生库。

## IC.10 注册词表和模型句柄 {#ic-10}

`bias_resource` 这类账户级资源的身份由引擎自有配置字段给出，例如 Aliyun 的 `vocabulary_id` 或 Tencent 的 `HotwordId`。需要逐次请求选择其中一项时，用 `provider_params` 指定选择。

## IC.11 进程内预热 `prepare()` {#ic-11}

可选的 `prepare()` 把首次转写中的加载权重、初始化加速器、编译内核或安全的本地预运行移到单独的步骤。预热不能计费，不能用真实转写或伪造音频代替。应用要缩短首个请求的等待时间，应在提供服务的进程中预热该实例。单独运行 `standard-asr prepare` 只能检查这一步能否完成，进程退出后不会替下一个进程保留已加载的模型。

签名 MUST 是不需要调用方参数的同步方法 `def prepare(self) -> None`，MUST NOT 定义成 `async def`。重复调用应安全，已加载时可以直接返回。同名方法不能另作他用。没有此方法或沿用 `EngineBase` 默认空实现时，工具报告无需预热。

持久工件由 [`acquire_artifacts()`](./artifact-lifecycle.md#ar-3) 获取。`standard-asr pull` 只调用这条路径，不调用 `prepare()`。原生库不能把获取和加载分开时，`prepare()` MAY 先走同一获取路径再预热。

需要网络获取时，引擎 MUST 自行检查 `standard_asr.engine.allow_downloads()`。禁止下载且缺少必需工件时 MUST 抛 `ArtifactUnavailableError`。已获准的获取尝试失败时抛 `ArtifactAcquisitionError`，不能默默跳过。自协议 0.2 起，`DiscoveryError` 只用于插件发现和工厂加载，MUST NOT 用于权重缺失。见 [AR.8](./artifact-lifecycle.md#ar-8)。

合规检查验证该方法可无参调用且不是协程函数。CLI 还检查属性是否可调用、返回值是否为 `None`，对协程函数和返回可等待对象的同步函数都报错。
