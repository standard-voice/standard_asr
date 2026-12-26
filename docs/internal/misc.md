# 杂项与待整理想法 (Miscellaneous and Unsorted Ideas)

早期笔记把接口问题、产品点子和宣传草稿写在了一起。下面先列已经有答案的问题，再列还停留在构想阶段的用法。[路线图](https://github.com/standard-voice/standard_asr/issues/27)记录项目选定的工作。原始讨论见 [2025 年的计划](./work_doc/plan.md)和[随笔](./work_doc/notebook.md)。

## 技术细节与开放问题

### 模型文件放在哪里

最初的想法是优先复用识别库的缓存。现在还要考虑部署者的选择。先看引擎的 `download_root`，再看 `STANDARD_ASR_MODEL_DIR`。两者都没设置，才使用识别库原有的缓存。没有原生缓存时，用 Standard ASR 的目录。具体路径和权限开关见[下载策略](../content/specification/download-policy.md)。

### 谁负责音频格式转换

预设通过 `properties` 声明能接收的输入和采样率。标准层根据[输入协商规则](../content/specification/audio-input.md)选择传递原始输入或转换。FFmpeg 是可选的解码途径之一。应用需要处理错误，也要检查成功结果里的诊断。见[音频输入指南](../content/app-developers/audio.md)。

### 新功能还没有标准字段怎么办

旧想法把配置和结果都塞进 `extra`。现在要先问这个值什么时候用。构造引擎时要用的值属于具体配置类。每次请求可能变化的引擎专用参数放在 `provider_params`。返回给应用的引擎专用数据才考虑放在结果的 `extra`。参见[配置与请求](../content/engine-authors/configuration.md)和[结果](../content/specification/transcription-result.md)。

## 一些问题

**同一个推理库支持多种模型，设置不同怎么办？** 原笔记以 sherpa-onnx 为例。一个发行包可以为多个预设[分别注册入口点](../content/engine-authors/plugin-entry-points.md)，各自声明引擎类、配置和能力。应用按用户选定的模型键[读取配置结构](../content/app-developers/settings.md)。是否要把两个预设放在同一个引擎 ID 下，仍需作者根据实现和发布方式决定。

**两个插件占用同一个引擎 ID 会怎样？** 即使模型名不同，两个发行包也不应共用同一个规范化的引擎 ID。常规发现会警告，严格发现会失败。相同模型键默认保留第一个。改为保留最后一个也没有解决 ID 冲突。见[发现规则](../content/specification/init-config.md)和[合规检查](../content/engine-authors/compliance.md)。

## 命令行接口 (CLI) 构思

下面这些 `asr` 命令来自早期草稿。现有工具叫 `standard-asr`。可运行的例子见[命令行指南](../content/tools/command-line.md)。

| 当时的设想 | 现有做法或未决问题 |
| --- | --- |
| `asr` 直接监听麦克风 | 应用自己采集并[发送音频块](../content/app-developers/streaming.md)。是否提供录音命令仍是产品问题。 |
| `asr <filename>` 自动选择引擎 | `standard-asr transcribe` 需要模型键和音频。由应用或用户选择预设。 |
| `asr serve [--model <model_name>]` | `standard-asr serve` 启动参考服务器，客户端在请求中选择模型。 |
| `asr install <model_url_or_name>` | 先用包管理器安装可信插件，再按需要对已发现的模型运行 `pull`。后者不能安装 Python 包。 |

## 社区与推广

原稿提议做一枚 “Standard ASR Compliant” 徽章，在插件和应用的 README 中展示。要采用这个提议，先要说清楚谁验证过哪个版本、运行了哪些检查、哪些需要硬件或凭据的检查没有执行。现有的[合规报告](../content/engine-authors/compliance.md)只记录实际检查的范围。

早期还计划录一段给引擎作者看的介绍视频。[当时的文案](./work_doc/words.md)同时提到 ASR 和 TTS。这里保留当时针对 ASR 的两个英文草稿。

> "Stop manually writing API servers for your ASR project. Let your users use your ASR library like plugging in a USB device."
>
> "Standard ASR is very simple. It defines a standard way of interacting with ASR modules, so that application developers can write code once and run any ASR models they like. For ASR developers like you, adopting Standard ASR makes adoption much quicker and easier."

## 开发实践

当时考虑用 [repomix](https://repomix.com/) 汇总仓库内容，也考虑让助手逐项询问作者，帮助填写 Pydantic 的属性和配置。旧的[工具用法](./work_doc/ai.md)和[提示词](./work_doc/master_prompt.md)只用于回溯。现在请从[贡献指南](../../CONTRIBUTING.md)和[最小插件](../content/engine-authors/adapt-an-asr-system.md)开始。
