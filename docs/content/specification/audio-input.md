---
title: 音频输入与采样率
description: 如何选择音频表示，何时解码、编码或重采样，以及谁负责检查远程地址。
lang: zh-Hans
---

# 音频输入与采样率 — NORMATIVE {#audio-input}

## 1. 选择音频表示 {#ai-1}

应用可以传入文件路径、文件内容、波形数组或明确标注的远程地址。引擎声明自己接受哪些表示。标准层优先传递原有形式，必要时按 [R3](#ai-r3) 选择转换步骤。如果只有本地文件，而引擎只能从远程地址读取，标准层会拒绝请求，不会替应用上传录音。

音频表示和采样率分开判断。例如，一段 44.1 kHz 的波形可以按数组交给引擎，但在交付前可能要重采样到 16 kHz。采样率规则见 [R6–8](#ai-r6)。

## 2. 应用输入与引擎输入 {#ai-2}

`AudioInput` 是应用提交的六种显式输入类型的联合。`InputKind` 则是引擎能接收的五种表示。两者的差别在于 Base64 只是一种传输编码，解开后仍是音频文件的字节。

协商（negotiation）为这两端选择转换路径。透传（passthrough）保留原有表示，仍需执行适用的安全、大小和采样率检查。若标准层做了有损转换或假定了缺失的参数，应用可以从 `Diagnostic` 得知详情。

基准波形为单声道 `float32`，样本取值范围 `[-1, 1]`。基准传输编码 `pcm_s16le` 为小端有符号 16 位 PCM。默认采样率为 16 kHz。实际接受的采样率取决于所选引擎。

## 3. 声明与参数 {#ai-3}

### 3.1 六种 `AudioInput` {#ai-3-1}

| 输入 | 内容与采样率 |
| --- | --- |
| `AudioPath(value)` | 本地路径，接受 `str` 或 `os.PathLike[str]`。解码时从文件读取采样率。 |
| `AudioBytes(data, container=None)` | `bytes` 形式的编码音频。可选的 `container` 是格式提示。采样率由音频自身提供。 |
| `AudioArray(samples, sample_rate=None)` | 浮点 NumPy 波形。数组本身不含采样率，单位为 Hz。 |
| `AudioBase64(value)` | 编码音频的 Base64 字符串，或带 `;base64,` 的数据 URI。采样率由解码后的音频提供。 |
| `AudioUrl(value)` | 引擎可以通过 HTTPS 取得音频的地址。远端负责读取文件信息。 |
| `AudioStorageUri(value)` | 引擎用自己的云存储凭据访问对象的 URI。远端负责读取文件信息。 |

Python 的 `AudioInputLike` 还允许下列简写。

- `str` 和 `os.PathLike` 一律解释为 `AudioPath`。URL、Base64、数据 URI 和存储 URI 都要显式包装。
- `bytes` 解释为 `AudioBytes`。
- `(ndarray, int)` 解释为 `AudioArray(samples, sample_rate)`。元组恰好有两项，采样率可以是 Python 或 NumPy 整数，不能是布尔值。
- 单独的 `ndarray` 解释为 `AudioArray(samples, sample_rate=None)`，见 [R6](#ai-r6)。

数组样本要用浮点类型。对于有符号 16 位 PCM，先用 `samples.astype(np.float32) / 32768.0` 还原幅度。直接用整数数组构造 `AudioArray` 抛 `TypeError`，给出非正采样率抛 `ValueError`。

[流式转写](./streaming.md#st-3-1)如果一次提交整段音频，`start_transcription(audio=...)` 使用同一套输入。增量输入则在建立会话时用 `audio_format` 指定格式，之后按此格式调用 `send_audio(chunk)` 发送裸帧。

### 3.2 引擎的 `BaseProperties` 声明 {#ai-3-2}

引擎至少声明 `accepted_input: set[InputKind]`、`native_sample_rate: int` 和 `accepted_sample_rates`。`accepted_input` 非空，原生采样率为正数，单位为 Hz。

可选的 `required_input_sample_rate` 指定硬性输入采样率。`max_file_size` 以字节限制文件或编码数据大小，`max_audio_duration` 以秒限制时长。三者若指定都取正值。可选的 `wire_encodings` 限定流式传输编码。这四个字段都默认 `None`。

`engine_id` 的来源与冲突见 [IC.2](./init-config.md#ic-2)。`model_name` 是入口点 `<engine_id>/<model_name>` 的第二段，语法由 `validate_model_name` 校验。`protocol_version` 见 [AR.1](./protocol-version.md)。工件等运维信息归 [`declared_metadata`](./artifact-lifecycle.md#ar-section-3-1)。

可选的 `description` 只供展示，MUST NOT 承载影响协商或参数检查的机器可读信息。`BaseProperties` 不设自由填写的 `extra` 字典。机器可读信息 MUST 采用结构化声明，提出新的标准字段，或在能力树使用 `x_<vendor>_*` 实验命名空间。引擎是否自行重采样是行为特征，用 `self_resamples.supported` 表达，见 [C R7](./capabilities.md#c-r7)。

#### 可接受的采样率 {#accepted-sample-rates}

`accepted_sample_rates` 只能采用以下三种形式。声明检查、批量重采样和流式会话检查都用相同的 `sample_rate_accepted` 判定。

- `list[int]` 枚举接受的采样率。只有列表中的值可用。定义时 MUST 拒绝重复值，MUST 拒绝空列表，每个值 MUST 大于零。
- `SampleRateRange` 表示闭区间，例如 `{"min":8000,"max":48000}`。两端 MUST 大于零且 `min ≤ max`。区间内每个采样率都可用，含两端。支持一个连续区间的引擎 MUST 按区间声明。列几个采样点会导致不必要的转换，使用 `"any"` 又会接受区间外的值。
- `"any"` 接受任意有效采样率。若还有硬性要求，见 [R7.1](#ai-r7-1)。

#### 可接受的流式编码 {#wire-encodings}

具体的 `wire_encodings` 列表不能为空。去掉首尾空白、转成小写后，编码名不能空白或重复。`AudioFormat.encoding` 同样归一化。会话建立时 MUST 拒绝列表外的编码，MUST NOT 把未知编码当作 PCM 解析。

`wire_encodings=None` 表示标准层跳过编码检查，信任引擎接受所给编码。它适用于由引擎管理传输格式、无参建立会话的情况，不放宽采样率或声道检查。声明了 `streaming_input` 却省略编码列表的引擎会收到合规警告 `streaming_input_without_wire_encodings`，自行管理格式的引擎可忽略该警告。

## 4. 操作规则 {#ai-4}

### AI R1 判断输入类型 {#ai-r1}

标准层 MUST 根据显式类型判断 `AudioInput`，MUST NOT 通过字符串内容猜测。特别是，直接传入 `"https://example.com/audio.wav"` 仍表示本地路径。

### AI R2 声明接受的表示 {#ai-r2}

每个引擎 MUST 在 `properties.accepted_input` 声明实际接受的 `InputKind`。

### AI R3 选择转换路径 {#ai-r3}

从对应行左起，选择引擎声明接受的第一种表示。没有匹配时，转写抛 `IncompatibleAudioInputError`，其中 `provided` 标明原输入类型，`accepted` 列出引擎接受的表示，`hint` 说明如何更换输入。

| 应用输入 | 按优先级排列的引擎输入 |
| --- | --- |
| `AudioPath` | `encoded_file` 透传路径 → `encoded_bytes` 读文件 → `array` 解码 |
| `AudioBytes` | `encoded_bytes` 透传字节 → `array` 解码 |
| `AudioArray` | `array` 交付波形 → `encoded_bytes` 编码为 WAV |
| `AudioBase64` | `encoded_bytes` 解 Base64 → `array` 解 Base64 再解码音频 |
| `AudioUrl` | `fetchable_url` 校验后透传 |
| `AudioStorageUri` | `storage_uri` 透传 |

这张表选择一种路径。选定后若解码或安全检查失败，不会另试一列。标准层对有损转换 MUST 发出 `audio_conversion` 诊断。`Diagnostic` 由 `level`、`code`、`message` 和可选的 `param`、`provided`、`effective` 组成，转换前后表示和损失写入这些字段。采样率处理另见 R6–8。

协商 MUST 允许调用前判断，并在引擎说明或模型卡中体现。`can_accept(provided, accepted)` 返回布尔值。`negotiate(provided, accepted)` 返回 `ConversionPlan` 或 `NoViablePath`。这两个函数使用显式的 `AudioInput` 和引擎接受的表示集合，只判断转换路径，不读取文件或验证远端地址。

本地输入没有本地可达的表示，或远程地址没有对应的接受类型时，标准层 MUST 明确报错。标准层 MUST NOT 替应用上传文件，也 MUST NOT 在没有引擎凭据的情况下读取云存储。当前没有从 URL 抓取到本地的路径，见 R5。

`encoded_file` 表示磁盘上的文件，`encoded_bytes` 表示内存中的字节。只有后者能接收新编码的 WAV。标准层 MUST NOT 为交付内存数据而写临时文件。只接受 `encoded_file` 的引擎只能用现有的 `AudioPath`。

### AI R4 从数组编码为 WAV {#ai-r4}

当目标为 `encoded_bytes` 时，编码器 MUST 用内存中的 `BytesIO` 生成 WAV，MUST NOT 写入磁盘。结果以 `bytes` 交给引擎。文件使用单声道小端 16 位有符号 PCM。多声道输入 MUST 混为单声道并给出诊断。Python 对形状为 `(样本数, 声道数)` 的数组沿声道轴求平均。

从 `float32` 量化为 `int16` 有损，MUST 给出诊断。编码后 MUST 检查 `max_file_size`，超限时在本地抛 `AudioProcessingError`。

量化 MUST 先把幅度限制到 `[-1.0, 1.0]`，再把 `sample × 32767` 舍入到最近的整数，MUST NOT 向零截断。Python 用 `np.rint`，恰好在中点时取偶数。转换为整数前 MUST 把 NaN、正无穷和负无穷分别替换为 `0`、`1`、`-1`，并 MUST 通过 `non_finite_audio` 诊断报告替换。解码时除以 32768。往返的幅度比例为 `32767/32768`，约衰减 0.00027 dB。

实现限制：传给编码器的 `float16` 数组可能在乘法时把 32767 舍入为 32768，正满幅值在转成 `int16` 后会变成负值。编码前请先转成 `float32`。

### AI R5 HTTPS 地址 `AudioUrl` {#ai-r5}

攻击者可能借服务器的网络权限获取内网数据。这类风险称为服务器端请求伪造（SSRF）。

在转交 `AudioUrl` 前，标准层 MUST 检查地址使用 HTTPS，默认拒绝私有、环回和链路本地地址，包括 RFC 1918 地址、`127.0.0.0/8`、`169.254.0.0/16`、`::1` 和 `fc00::/7`。Python 的 `validate_fetchable_url` 还检查主机名和端口格式。直接给出 IP 时检查该地址，域名则检查 DNS 返回的每个地址。无法解析、没有结果或任一地址不符合要求时抛 `UnsafeAudioUrlError`。检查也排除保留、未指定、组播和非全局地址，IPv4 映射的 IPv6 地址按对应的 IPv4 判断。

只有部署者可以通过初始化配置 `allow_private_urls=True` 为可信端点放宽地址检查。默认值为 `False`。该设置不在 `RuntimeParams` 中，环境变量 MUST NOT 放宽它。Python 允许私有地址时仍检查 HTTPS、主机和端口格式，但跳过 IP 限制和 DNS 查询。

当前标准层 MUST NOT 自行获取远程音频。它只检查初始地址，然后把原 URL 传给引擎。实际发起请求的引擎或云服务负责限制重定向次数并逐跳重新检查。获取方可能再次解析域名，初次解析不能防止 DNS 重新绑定。若以后由标准层自行获取，除以上检查外，还 MUST 固定已验证的 DNS 解析结果、限制流式读取总量并设置超时。

### AI R5.2 云存储地址 `AudioStorageUri` {#ai-r5-2}

引擎用自己配置的云 SDK 和凭据读取对象。标准层在构造 `AudioStorageUri` 时 MUST 检查 `scheme://` 中的协议名。允许的名称由 `STORAGE_URI_SCHEMES` 定义，当前为 `s3`、`gs`、`gcs`、`oss`、`abfs`、`abfss`、`az`、`wasb` 和 `wasbs`。按小写比对，不提供运行时注册接口。

构造器 MUST 拒绝空值、缺少协议名、`file://`、`http://`、`https://` 或其他未知协议，抛出说明原因的 `ValueError`。构造成功只代表协议名有效，存储桶、对象和访问权限由引擎检查。

云存储 URI MUST NOT 经过 R5 的 HTTPS 和公网 IP 检查。标准层不访问对象。只对接受 `storage_uri` 的引擎原样传递，否则按 R3 拒绝。

### AI R6 确定输入采样率 {#ai-r6}

波形数组的采样率可以省略。遇到缺失值，`strict` MUST 抛 `AudioProcessingError` 并提示提供 `AudioArray(samples, sample_rate)`。`best_effort` MAY 假定 16 kHz，但每次这样做都 MUST 发 `assumed_sample_rate` 诊断。即使引擎接受 `"any"`，也要先确定采样率。

整段编码音频的采样率由音频自身提供。分块提交裸 PCM 时，`AudioFormat.sample_rate` 必填，整个会话内固定。由引擎自行管理传输格式的入口见 [ST §3.1](./streaming.md#st-3-1)。

### AI R7 重采样责任 {#ai-r7}

判断是否接受某个采样率，始终以 `accepted_sample_rates` 为准。`self_resamples` 只说明引擎的内部行为。输入采样率既不在可接受范围内又不等于硬性要求时，标准层 MUST 重采样。没有可达目标属于声明错误，MUST NOT 原样传递。

声明时，若给出 `required_input_sample_rate`，它 MUST 属于可接受范围。`native_sample_rate` 也 MUST 属于该范围。`BaseProperties` 在声明时就校验这两项。列表按成员关系判断，区间包括端点，`"any"` 自动满足。

原生 8 kHz 的电话模型 MUST 通过独立的入口点预设选择。对该模型的原生 8 kHz 输入，标准层 MUST NOT 为凑 16 kHz 基准而升采样。

流式重采样尚未实现。目前增量会话拒绝不符合声明的帧格式，见 R7.2。协议为以后由标准层重采样增量音频保留的规则是，若这条路径需要 `[audio]` 而未安装，MUST 在建立会话时就报错。

### AI R7.1 批量输入的硬性采样率 {#ai-r7-1}

对于批量数组和编码音频，若 `required_input_sample_rate` 已设定且与输入采样率不同，标准层 MUST 重采样到指定值。即使 `accepted_sample_rates="any"` 或列表包含输入采样率，硬性要求仍优先。

例如，接受 `[16000, 24000]` 且要求 `24000`，输入为 `16000` 时，标准层 MUST 转成 24 kHz，MUST NOT 直接传递 16 kHz 音频。

实现限制：Python 目前只在拿到波形后执行这一步，包括将文件解码为数组和将数组编码为 WAV。直接传递编码文件或字节、只把文件读成字节或只解开 Base64 时，标准层不检查文件头，也不改变采样率。因此不能依靠这些路径满足硬性采样率要求。需要确保采样率的应用可先解码，向接受数组的引擎传入带采样率的波形，或事先准备符合要求的文件。

### AI R7.2 目标采样率与流式检查 {#ai-r7-2}

决定要重采样后，标准层 MUST 优先选择 `required_input_sample_rate`，未设置时取 `native_sample_rate`。R7 的声明校验保证能使用这个目标。没有硬性要求且原采样率已被接受时，保留原采样率。

绕过声明校验直接调用 `execute_plan` 时，如果前两个目标都不可用，实现 MAY 从接受的值中另选最接近的采样率。列表按绝对差值选择，等距时优先不升采样。区间把原采样率限制到最近的端点。原采样率未知时选列表最小值或区间下限。其他实现也可以明确报错。这条后备路径不改变正常引擎的选择顺序。

当前 `EngineBase.ensure_stream_format_supported` 不重采样增量帧。建立指定 `audio_format` 的会话时，任一条件不满足都抛 `UnsupportedFeatureError`。

- 编码符合 [§3.2](#wire-encodings) 中的 `wire_encodings` 声明。
- `audio_format.channels` MUST 等于 `1`。
- 设置了 `required_input_sample_rate` 时，`audio_format.sample_rate` MUST 与它相等，包含接受 `"any"` 的情况。否则采样率 MUST 落在 `accepted_sample_rates` 的范围内。

### AI R8 重采样质量与许可证 {#ai-r8}

后备重采样器 MUST 使用有抗混叠处理的 FFT 算法，MUST NOT 只用线性插值或直接抽取。启用它时 MUST 发出 `code="resampled_with"`、`effective="fallback"` 的诊断。

核心 SHOULD 独立实现 FFT 重采样，MUST NOT 把 SoX、soxr 或 2016 年以前的 libsamplerate 源码随核心分发。如采用 soxr，只能作为 `[audio]` 的依赖。当前 Python 的 `[audio]` 使用 SciPy 的 `resample_poly`，诊断为 `effective="scipy"`。无法导入时使用内置的 NumPy FFT 实现。

### AI R9 内存与大文件 {#ai-r9}

`AudioBytes` 和 `AudioArray` 适用于能放入内存的数据。对于大文件，应用 SHOULD 优先用 `AudioPath`，或在引擎支持时用 `AudioUrl`。标准层读取文件或将来按 R5 允许的方式读取 URL 以交付给文件型引擎时，SHOULD 采用流式读取，避免把全部数据装入内存。

当前 Python 可以直接传递路径，但把路径转换成 `encoded_bytes` 时会一次性读完整个文件。解码成数组也会占用内存。只要输入仍是编码数据，就不能根据文件大小推断解码后的内存占用。

### AI R10 属性与限额 {#ai-r10}

`accepted_input`、`max_file_size`、`max_audio_duration`、`native_sample_rate`、`accepted_sample_rates`、`required_input_sample_rate` 和 `wire_encodings` MUST 按[能力系统的分工](./capabilities.md#c-r7)放在 `properties` 中。当前没有单独的 `supported_input_formats` 容器协商字段。表示匹配不保证原生解码器能读某个文件格式。

有了波形和采样率，标准层按样本帧数除以采样率计算时长，超过 `max_audio_duration` 就报错。对文件或字节透传，标准层 MUST NOT 为测量时长而强制完整解码。它按 `max_file_size` 做本地检查，由引擎执行剩余限制。对 Base64，Python 先估算解开后的字节数，再核对实际大小。

## 5. 示例 {#ai-5}

### 示例 A：波形交给接受上传的引擎 {#ai-example-a}

引擎接受 `encoded_file` 和 `encoded_bytes`，上限为 26,214,400 字节（25 MiB）。应用提交 `AudioArray(samples, 16000)`。标准层在内存中编码为 WAV，若大小为 12 MiB，就交付 `encoded_bytes`，并用 `audio_conversion` 报告量化损失。若引擎只接受磁盘文件，此输入按 R3 被拒绝。

### 示例 B：本地文件交给只接受数组的引擎 {#ai-example-b}

引擎接受 `array`，声明 `accepted_sample_rates="any"`，没有硬性采样率，自行重采样。应用传入 `AudioPath("/data/interview.mp3")`。解码读出 44,100 Hz，标准层报告解码，并按原采样率交付 `float32` 数组。引擎可在内部降至 16 kHz。

### 示例 C：远程地址交给只接受数组的引擎 {#ai-example-c}

应用传入 `AudioUrl("https://example.com/audio.wav")`。由于引擎不接收 `fetchable_url`，协商时就抛 `IncompatibleAudioInputError`，提示改用本地文件 `AudioPath`。标准层没有下载该文件。

### 示例 D：引擎接受远程地址 {#ai-example-d}

引擎接受 `encoded_file`、`encoded_bytes` 和 `fetchable_url`。应用传入 `AudioUrl`，初始 URL 通过 R5 的检查后，标准层把原地址交给引擎。跟随重定向时由实际获取方逐跳检查。

### 示例 E：增量输入要求 24 kHz {#ai-example-e}

引擎声明 `required_input_sample_rate=24000` 和 `accepted_sample_rates=[24000]`。今天传 `audio_format.sample_rate=16000` 建立会话会被拒绝。应用应先把音频转为 24 kHz，按真实采样率声明并发送帧。

按 R7 为未来流式重采样保留的规则，届时标准层 MUST 把 16 kHz 转成 24 kHz，将转换后的帧交给引擎并发出 `resampled_with` 诊断。缺少所需的 `[audio]` 时在建立会话时报错。

## 6. 解码位置与交付结果 {#ai-6}

Python 解码本地路径时会先尝试用标准库读取扩展名为 `.wav` 的 8 位或 16 位 PCM。其他路径及内存字节可以用 `[audio]` 中的 SoundFile 解码，失败时尝试系统上的 ffprobe 和 FFmpeg。具体支持的容器取决于解码器。`[audio]` 不安装这两个可执行程序。

从文件或字节解码到波形时，Python 先得到原生采样率的单声道数组，再决定是否重采样。直接接收数组的路径转换为 `float32`，不会自动把多声道数组混成单声道或把每个样本限制到基准范围。交付数组仍含非有限值时会给出 `non_finite_audio` 诊断，保留这些值。需要单声道的应用应在传入数组前自行混音。

[参考服务器](./server-api.md)收到 multipart 文件时 MUST 用 `AudioBytes`，收到 JSON 音频时用 `AudioBase64`，交给所选引擎的标准协商路径。服务器 MUST NOT 预先解码或统一转换到 16 kHz。否则既可能改变原生 8 kHz 电话录音，也会让只接受编码字节的引擎无法使用。
