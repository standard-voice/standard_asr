---
title: 依赖与兼容性
description: 核心依赖、插件冲突及 doctor 的诊断范围。
lang: zh-Hans
---

# 依赖与兼容性 — NORMATIVE {#dependencies}

> 定稿。对应 D4。

## DEP.1 核心依赖 {#dep-1}
核心 = `pydantic` + `numpy`（仅此）。numpy 用 **interpreter-conditional 下界、无硬上限、只用长期稳定 API 子集**：
```
numpy>=1.26; python_version <  "3.13"
numpy>=2.1;  python_version >= "3.13"
```
（1.24/1.26 无 cp313 wheel；Python 3.13+ 起需 numpy 2.x。）**无上限 cap**（遵 numpy 下游指南 / SPEC-0）。

## DEP.2 稳定子集强制 {#dep-2}
核心只用 numpy 1&2 行为一致的 API；**`clip`/`astype` 等有行为变化的点 MUST 防御**（编码路径**先 `clip` 再 cast**；禁 `copy=False`，用 `np.asarray`）。

CI MUST 守住 numpy 1.x↔2.x 的兼容面,通过以下并行通道(实现见 `.github/workflows/`,策略见 `CONTRIBUTING.md`「Dependency policy」):
- **ruff NPY201** —— 静态拦截 numpy 2.0 移除/改名的 API。
- **warnings-as-errors** —— `pytest` `filterwarnings=["error", …]`,把 numpy(及其他)的 deprecation 升级为失败(取代旧的逐 job `-W error`)。
- **锁定通道**(`--locked`,py3.10–3.14):跑提交的 `uv.lock`,即当前 numpy 2.x。
- **下界通道**(`--resolution lowest-direct`,py3.10):贴 `numpy>=1.26` 下界跑,守住 numpy 1.x 兼容面。
- **core floor 通道**(py3.10,不装任何 extra):按包元数据把每个核心依赖钉在声明的下界(今天是 `numpy==1.26.0` 与 `pydantic==2.5.0`)并跑核心测试。下界通道装着 server extra,fastapi 会把 pydantic 抬到 2.7,碰不到核心下界。
- **numpy floor 通道**(py3.13 钉从包元数据读出的精确下界,今天是 `numpy==2.1.0`):守住 `numpy>=2.1` 这一 interpreter-conditional 下界(下界通道在 3.10 上不会触及它)。
- **每日 canary**(两轴):`latest` 稳定 + `prerelease`(`uv lock --upgrade [--prerelease allow]`)。prerelease 轴是旧 **numpy-nightly canary 的后继**,提前捕捉 NEP 50 等尚未发布的上游行为变更;非 PR 门禁,失败仅开追踪 issue。

> 旧表述「numpy 1.26 与最新 2.x 双测 + numpy-nightly canary lane」由上述锁定/下界/core-floor/numpy-floor/canary 五通道等价替代(对应 D1/D4 与依赖管理规格)。

## DEP.3 不强制 numpy 2+ {#dep-3}
标准固定 **numpy-float32-ndarray 类型**，不固定版本；不排除仍绑 numpy 1 的引擎（如 FunASR）。

## DEP.4 硬冲突 = 进程隔离 {#dep-4}
插件-插件 numpy1-vs-2 **无法在单进程共存**（Python 事实，非设计可消除）。逃生舱：**subprocess + UDS + `shared_memory`**（轻于 FastAPI；避免文本序列化、保零拷贝）为首选；FastAPI server 留给真·远程/跨语言。MUST 定义 `engine_id → endpoint` 寻址；提供薄 **isolation shim**（fast-follow）使 app 代码不变。

## DEP.5 `standard-asr doctor` {#dep-5}
只读诊断：枚举已装插件 entrypoint，读各自 `Requires-Dist`，按**运行解释器**求值环境标记（PEP 508 marker；只取标记成立或缺失的行），算 numpy 版本区间交集，空交集报冲突 + 一行补救（含「3.13 上 `numpy<2` 无 wheel」）。**不做** resolve/install。

**当前范围（诚实声明）**：doctor **只精确诊断 `numpy`**——它是标准本身唯一的共享原生依赖（DEP.1），其 1.x↔2.x 是干净的 C-ABI 断层、且冲突完整编码在版本区间里，故版本区间交集可判定。其余共享原生库的冲突当前**明确未覆盖（known-uncovered）**，因为其冲突模型与 numpy 根本不同、无法用同一套版本区间交集判定：
- **torch**：冲突是 CUDA 构建*变体*（`cpu`/`cu118`/`cu121`…），**不**体现在版本号 specifier 里。
- **onnxruntime vs onnxruntime-gpu**：是包*身份*冲突（两个不同分发包），非版本区间冲突。

把 numpy 的版本交集逻辑泛化到上述库会给出**自信而错误**的诊断（本工具的基数罪），故当前不做。对这些库的硬冲突，依 **DEP.4** 的通用进程隔离（subprocess + UDS + `shared_memory`）逃生舱处理。未来若要精确诊断，需为每类库引入其特有的冲突模型，而非复用 numpy 的版本交集。
