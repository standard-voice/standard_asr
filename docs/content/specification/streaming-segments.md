---
title: 分段与替换
description: 如何原位替换已显示的段，哪些段可以撤回，以及 final 和 closed 分别保证什么。
lang: zh-Hans
---

# 分段与替换 — NORMATIVE {#streaming-segments}

## 5. 段的生命周期 {#st-5}

每个 `segment_id` 在一次会话中标识一个段。`partial` 和 `final` 更新该段。引擎要合并相邻段、拆段或重新分配说话人时，用 `supersede` 撤回旧段，再为新段发送文字。段的 ID 一旦撤回就不能复用。

### 5.1 哪些状态可以转移 {#st-5-1}

第一次收到某个 ID 的 `partial` 或 `final` 时，该段就已声明。列入 `supersede.new_ids` 也算声明，即使还没有文字。下表的 `closed` 代表 `type="final"` 且 `finality="closed"` 的事件。

| 当前状态 | 能接受的事件 | 新状态 |
| --- | --- | --- |
| `open`，包括刚声明的段 | 同一 ID 的 `partial` | 仍为 `open` |
| `open` | 普通 `final` | `final` |
| `open` 或 `final` | `closed` | `closed` |
| `open` 或 `final` | ID 出现在 `supersede.old_ids` 中 | `superseded` |
| `closed` 或 `superseded` | 不再接受该 ID 的更新或撤回 | 不变 |

引擎 MUST NOT 发送表中不允许的转移，适配器 MUST 抑制上游的此类更新。例如，普通 `final` 之后不能再发 `partial` 或重复普通 `final`。已关闭或撤回的段不能再接收文字。一个段可以直接以 `closed` 定稿，无须先发 `partial` 或普通 `final`。

### 5.2 用 `supersede` 替换段 {#st-5-2}

假设画面上已有 `"Tea now."`。引擎发现第一段需要重新识别，撤回 `a` 并声明 `c`。新段取得 `a` 的位置。哪怕 `c` 的文字最后到达，它也排在 `b` 前面。

| 收到的事件 | 阅读顺序 | 显示文字 |
| --- | --- | --- |
| `final(a, "Tea")` | `a` | `"Tea"` |
| `final(b, " now.")` | `a, b` | `"Tea now."` |
| `supersede([a], [c])` | `c, b` | `" now."` |
| `partial(c, "Coff")` | `c, b` | `"Coff now."` |
| `final(c, "Coffee")` | `c, b` | `"Coffee now."` |

#### 应用如何更新显示 {#replace-in-place}

每个合规应用都 MUST 实现以下更新规则。即使当前引擎声明 `streaming.re_segments` 不受支持，应用也 MUST 保留处理替换的逻辑，以便切换引擎。

1. 维护存活段的阅读顺序和每个 ID 最新的完整文本。一个独立的新段首次出现时，追加到列表末尾。已有 ID 的新文字覆盖旧文字。
2. 收到 `supersede` 时，从列表中移除 `old_ids` 对应的连续区间，删除它们的文字，并在原位置按顺序插入 `new_ids`。新列表为空就是纯删除。
3. 为新段预留位置，尚无文字时显示空串。收到第一个 `partial` 或 `final` 就更新该位置。按 [TR.1](./transcription-result.md#segment-join) 直接串接文字，不加分隔符。

没有时间戳时，阅读顺序是确定位置的唯一依据。只用字典的插入顺序，上例就会错误地显示为 `" now.Coffee"`。

Python 的 `reduce_event` 就地更新顺序和文本。下面的例子可以直接执行。

```python
from standard_asr import TranscriptionEvent as Event
from standard_asr.runtime.streaming import reduce_event

events = [
    Event.final("a", "Tea"),
    Event.final("b", " now."),
    Event.supersede(["a"], ["c"]),
    Event.partial("c", "Coff"),
    Event.final("c", "Coffee"),
]
order: list[str] = []
texts: dict[str, str] = {}
for event in events:
    reduce_event(order, texts, event)
    print("".join(texts.get(key, "") for key in order))

assert order == ["c", "b"]
assert texts == {"b": " now.", "c": "Coffee"}
```

#### 适配器如何声明替换 {#supersede-order}

`old_ids` 至少有一个 ID。`old_ids` 与 `new_ids` MUST 没有交集，两个列表各自内部也 MUST NOT 有重复 ID。这些条件在构造 `TranscriptionEvent` 时检查。

两个列表都 MUST 按阅读顺序排列。`old_ids` MUST 是当前存活段中的一个连续区间，且顺序与列表一致。`new_ids` MUST 原位接管这个区间。要合并不相邻的两段，不能跨过它们之间仍然存活的段。

`supersede` MUST 先于任一新 ID 的 `partial` 或 `final` 到达。旧 ID 都要已经声明，新 ID 都要从未用过。可以连续用 `A → B`、`B → C` 替换，即使 `B` 从未收到文字。生成 ID 的规则见 [§3.4](./streaming.md#st-3-4)。

#### 撤回的范围 {#withdrawal}

撤回覆盖整个段，包括此前的稳定文本和说话人。应用丢弃这个段的显示，撤销由它触发的可撤销工作。每个新段的稳定前缀从空开始，遵循[§4.2](./streaming-events.md#st-4-2)。

协议说明哪些段被撤回、哪些段接替它们，没有逐段或逐字对应关系。多段替换为多段时，不能从两个列表的下标推断来源。标准层不比较替换前后的文字。两边文本相同、部分相同或完全不同都合法。靠字符串匹配追踪重复词或夹在未稳定内容之间的词可能误判。

适配器可以因自己切段或收到较晚的说话人信息而主动发起替换，即使上游没有撤回事件。它仍有责任正确标示稳定文本，不能把明知还要改写的词先标为稳定，再靠替换改掉。完整的逐项编辑记录尚未纳入协议。

#### 不同说话人的段不能合成一段 {#cross-speaker-merge}

引擎 MUST NOT 把带不同说话人标签的段合成一个新段。新段只能有一个段级标签，合并会让其中一人的话被归给别人。

标准层检查每个旧段最后接受的非 `None` 段级标签。若有至少两种不同标签，且不同新 ID 数量大于零、少于不同标签数，标准层 MUST 抑制整个事件并报告 `supersede_cross_speaker_merge`。例如，两个不同说话人的段合成一个就会触发。纯删除不触发。

即使检查通过，适配器仍 MUST NOT 在替换中把不同说话人的话归到同一新段。新段数够多也不代表分配正确。Python 会话和合规重放都只看事件上的段级标签，不根据词标签推断。即使[归约结果](./transcription-result.md#speaker-inheritance)能从词推算出不同的段级说话人，也不能依赖这项检查发现错误。

#### 违规时哪些段还在 {#supersede-diagnostics}

会话按顺序检查旧 ID 是否已声明、是否仍能替换、新 ID 是否首次出现、旧区间是否连续，最后检查跨说话人合并。以下是与替换有关的诊断。

| 诊断码 | 事件的问题 |
| --- | --- |
| `supersede_unknown_old_id` | 旧 ID 从未声明 |
| `lifecycle_closed_superseded` | 旧段已关闭 |
| `lifecycle_retired_resuperseded` | 旧段已撤回 |
| `supersede_reintroduces_segment` | 新 ID 曾用过，或替换事件晚于新段的文字到达 |
| `supersede_noncontiguous_old_ids` | 旧 ID 不连续或顺序不对 |
| `supersede_cross_speaker_merge` | 新段数不足以保留不同的段级说话人 |

默认情况下，违规的替换事件不会交给应用。旧段仍在，后面首次出现的 ID 会当作全新段处理，因此结果可能出现重复文字。启用 `strict_lifecycle=True` 时，会话改以 `engine_error` 终止。与此不同，合法替换仅违反 `re_segments` 声明时，默认仍然投递并[报告能力违规](./streaming.md#streaming-violations)。

`reduce_event` 只负责显示。它能在找不到旧位置、旧区间顺序不对或新 ID 已占有位置时抛出 `ValueError`，没有保存全部历史状态。独立的 `StreamReducer` 也不能代替会话检查关闭和说话人规则。验证引擎原始事件序列请用 `check_event_sequence`。

### 5.3 普通定稿和关闭 {#st-5-3}

普通 `final` 表示这段文字不再随新音频改变。它仍可能整段撤回，或通过一次 `closed` 原位更新标点、大小写、数字写法等呈现形式。关闭时还可以修正说话人。`closed` 之后段已不可变，MUST NOT 再出现在 `supersede.old_ids` 中。

不能确定是否还有后处理修订的引擎 MUST 声明 `streaming.finality_level.mode="final"`，MUST NOT 声明 `"closed"`。声明 `"final"` 的引擎可以发 `closed`，但不保证每段都发。声明 `"closed"` 的引擎在发 `done` 之前，要让每个已定稿且没有撤回的段都到达 `closed`。

如果定稿之后还要多次修订说话人，每次用 `supersede` 换成一个或多个新段，保留原话。等最后一次修订完成再关闭段。

### 5.4 不允许重分段时还能做什么 {#st-5-4}

`streaming.re_segments` 不支持表示引擎承诺不发 `supersede`。它仍可对同一 ID 发出 `closed`。例如，普通 `final` 为 `"Coffee"`，随后 `closed` 为 `"Coffee."`。段的 ID 和边界不变。应用替换屏幕上的原文，不能显示成 `"CoffeeCoffee."`。
