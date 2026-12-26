---
title: 依赖与兼容性
description: 核心依赖的版本下限、插件冲突、进程隔离和 doctor 的诊断范围。
lang: zh-Hans
---

# 依赖与兼容性 — NORMATIVE {#dependencies}

核心和同一进程内的插件共用一份 NumPy。判断冲突时先看每个插件能否与核心共存，再看这些插件能否共用一个环境。两种冲突的处理方法不同。

## DEP.1 核心依赖 {#dep-1}

核心只依赖 `pydantic` 和 `numpy`。项目在 `pyproject.toml` 中按解释器版本声明 NumPy 的下限，不设上限。Python 3.13 没有 NumPy 1.x 的官方 wheel。

```text
numpy>=1.26; python_version <  "3.13"
numpy>=2.1;  python_version >= "3.13"
```

## DEP.2 兼容 NumPy 1.x 和 2.x {#dep-2}

核心只使用两个系列行为一致的 API。对 `clip`、`astype` 等可能因版本而改变结果的操作，核心 MUST 主动消除差异。编码时先 `clip` 再转换为整数。用 `np.asarray` 转换数组，禁止依赖 `copy=False`。

CI MUST 通过以下检查覆盖两个系列。

- Ruff 的 `NPY201` 检查 NumPy 2.0 删除或改名的 API。pytest 通过 `filterwarnings` 把弃用警告等警告视为错误，个别例外见项目配置。
- 锁定版本的测试在 Python 3.10–3.14 上以 `--locked` 使用提交的 `uv.lock`。下限测试在 Python 3.10 上用 `--resolution lowest-direct` 安装直接依赖的最低可用版本，覆盖 NumPy 1.x。
- 核心下限测试在 Python 3.10 上不安装额外功能，按元数据固定 `numpy==1.26.0` 和 `pydantic==2.5.0`。安装服务器会引入 FastAPI，把 Pydantic 的下限提高到 2.7。
- 单独的 NumPy 下限测试在 Python 3.13 上按元数据精确固定 `numpy==2.1.0`，其余依赖使用锁定版本。
- 每日 canary 分别运行 `uv lock --upgrade` 和 `uv lock --upgrade --prerelease allow`，覆盖稳定版与预发布版，接替原先的 NumPy 每夜构建测试。两者都不阻塞拉取请求。稳定版失败会创建或更新跟踪议题，预发布版只报告测试结果。

检查命令见仓库的 `.github/workflows/ci.yml` 和 `.github/workflows/canary.yml`。依赖版本的维护规则见 `CONTRIBUTING.md` 的 Dependency policy。

## DEP.3 数组类型 {#dep-3}

引擎接收的音频数组是元素类型为 `float32` 的 `numpy.ndarray`。在满足 DEP.1 的解释器上，插件仍可依赖 NumPy 1.x。见[音频输入与采样率](./audio-input.md#ai-3-1)。

## DEP.4 冲突与进程隔离 {#dep-4}

如果两个插件分别要求 NumPy 1.x 和 2.x，就要在独立环境的不同进程中运行。每个进程仍要安装核心。若某个插件和核心的版本范围没有交集，在同一解释器上另开进程也无济于事。

本地隔离方案优先使用子进程、Unix 域套接字（UDS）和 `shared_memory`，以便不经文本序列化就能共享音频。远程或跨语言调用可用[参考服务器](./server-api.md)。

隔离层 MUST 定义 `engine_id → endpoint` 的寻址方式。设计还要求提供一层转发接口，让应用继续按引擎调用。

当前核心没有内置的进程隔离或自动转发功能。部署者需要自行启动进程并配置路由。

## DEP.5 `standard-asr doctor` {#dep-5}

`doctor` 枚举已安装的插件入口点，读取发行包的 `Requires-Dist`，并按正在运行的解释器求值 PEP 508 环境标记。只有未带标记或标记为真的 NumPy 约束参与分析。命令只读，不解析完整依赖图，也不安装软件。

检查先找单个插件自相矛盾的约束，再找插件与核心的冲突，最后检验其余插件和核心是否有共同可用的版本。只接受 NumPy 1.x 的插件在 Python 3.13 及以上还会收到无兼容 wheel 的提示。遇到冲突，报告指出相关发行包及处理方法。

分析有三种结论。能证明交集为空时才报告冲突。找到一个满足约束的版本就能证明交集非空。既无法证明为空又找不到可用版本时，报告分析不完整。可选依赖 `packaging`、元数据读取失败及退出状态见 [CLI 规范](./cli.md#standard-asr-doctor)。

### Python 实现的限制 {#doctor-limitations}

有三个原因需要核对原始依赖声明和实际安装结果。

- 检查只读取发行包直接声明的 NumPy 版本条件。格式错误的声明可能被跳过。只给出下载网址时，工具无法从网址判断版本，报告中可能显示 `(any)`。
- 版本条件有交集，不保证仓库中有对应的发行版，也不保证有适合当前解释器和平台的 wheel。命令不会检查当前安装的 NumPy 是否满足这些条件。
- 判断 1.x 与 2.x 冲突的代码只考察这两个范围。例如，在 Python 3.13 上，插件声明 `numpy!=2.*`，核心要求 `numpy>=2.1`。两者在版本条件上都允许 `3.0`，但当前实现会把插件当作只允许 1.x，报告冲突和缺少 wheel。这不符合前述交集规则。遇到这样的排除条件，先检查完整版本范围，再决定是否隔离进程。

### 其他依赖 {#other-dependencies}

诊断范围限于 NumPy。`torch` 的 CPU 和 CUDA 构建差异可能没有体现在版本约束中。`onnxruntime` 和 `onnxruntime-gpu` 涉及不同发行包之间的冲突。NumPy 版本相容并不能排除这些问题。遇到此类硬冲突，按 DEP.4 隔离进程。
