---
title: Protocol · 协议索引
description: 按主题和规则编号查找 Standard ASR 的规范性条款。
lang: zh-Hans
---

# Standard ASR 设计规范 {#standard-asr-设计规范}

本规范定义应用与引擎之间的约定。各章标有 NORMATIVE。`MUST`、`MUST NOT`、`SHOULD`、`MAY` 按 [RFC 2119](https://www.rfc-editor.org/rfc/rfc2119) 解释。示例和实现说明帮助读者理解条款，不另设协议义务。

协议版本由引擎的 `properties.protocol_version` 声明。当前协议为 `0.2.0`。判断两个版本能否协作，请查 [AR.1](./protocol-version.md#ar-1)。Python 包的版本和 HTTP 路径中的 `v1` 各自独立。

查规则时请带上章名。例如，语言选择的 [LANG R3](./language-selection.md#lang-r3) 规定候选语言如何生效，请求参数的 [RT R3](./runtime-parameters.md#rt-r3) 规定引擎专用参数的错误处理。两者的编号都是 R3。

## 引擎声明与配置

- [IC 引擎配置](./init-config.md)规定入口点与身份、凭据、环境变量、默认语言、构造和预热的边界。
- [C 能力系统](./capabilities.md)规定引擎能声明什么，应用如何查询，以及实例何时可以收窄能力。
- [AR 推理工件](./artifact-lifecycle.md)规定如何检查权重等持久资源、按需获取、处理阻碍和报告进度。
- [DEP 依赖与兼容性](./dependencies.md)规定核心依赖、版本冲突和 `doctor` 的诊断范围。

## 一次转写

1. [AI 音频输入与采样率](./audio-input.md)规定输入判别、地址安全、透传和重采样。
2. [LANG 语言选择](./language-selection.md)规定默认语言、覆盖、自动检测与语言标签匹配。
3. [RT 请求参数](./runtime-parameters.md)规定参数和能力的对应关系、引导、说话人分离与错误处理。
4. [TR 转写结果](./transcription-result.md)规定文本、分段、词、时间戳、声道、说话人和字幕之间的关系。

## 流式转写

流式协议沿用同一组 ST 节号。批量与流式共用 TR 中的 `Segment` 和 `Word`。

- [§1–3 接口与能力](./streaming.md)区分增量音频和整段输入。引擎的承诺见 [§9 能力清单](./streaming.md#st-9)。
- [§4 事件与稳定文本](./streaming-events.md)规定事件字段、`stable_text` 的边界和音频时间。
- [§5 分段与替换](./streaming-segments.md)规定 `partial`、`final`、`supersede` 的顺序和 `closed` 的含义。
- [§6 会话与错误处理](./streaming-sessions.md)规定结束输入、超时、取消、重连、背压和同步调用。
- [§7 示例](./streaming.md#st-7)、[§8 设计理由](./streaming.md#st-8)和[§10 范围](./streaming.md#st-10)解释这些规则如何配合。

## 配套规范

[命令行](./cli.md)、[HTTP](./server-api.md)、[WebSocket](./websocket.md)和[下载政策](./download-policy.md)分别定义工具、网络传输和部署行为。网络客户端收到的字段见 [JSON 结果与事件](./wire-values.md)。Python 的调用签名与异常说明见 [API 参考](../reference/index.md)。

本规范源自 2026 年 6 月的差距分析、设计与审查，后续修订沿用条款编号。早期原型保存在仓库 `docs/internal/legacy/`，只供追溯。
