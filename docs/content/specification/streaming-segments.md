---
title: 分段与替换
description: 分段状态、替换顺序、终态及关闭后的限制。
lang: zh-Hans
---

# 分段与替换 — NORMATIVE {#streaming-segments}

## 5. 段生命周期 {#st-5}

### 5.1 状态机 {#st-5-1}

每个 `segment_id` 有一个生命周期，按以下规则转移：

| 当前状态 | 合法事件 | 转移到 |
|---|---|---|
| `open`（刚出现的新段） | `partial`(同 id) | `open`（停留） |
| `open` | `final`(同 id) | `final` |
| `open` | `closed`(同 id，`finality=closed`) | `closed`（无需先经过普通 `final`——一步定稿合法） |
| `open` | `supersede`(该 id 在 `old_ids` 中) | `superseded` |
| `final` | `supersede`(该 id 在 `old_ids` 中) | `superseded` |
| `final` | `closed`(同 id，`finality=closed`) | `closed` |
| `closed` | —（终态） | `closed` |
| `superseded` | —（终态） | `superseded` |

**不合法的转移**（MUST NOT 发生，适配器 MUST 抑制）：
- 同一 id 的 `partial` 在 `final` 之后。
- 同一 id 的 `partial`/`final` 在 `closed` 之后。
- `closed` 段出现在任何 `supersede` 的 `old_ids` 中。

### 5.2 `supersede`（段替换） {#st-5-2}

有的引擎会在事后调整已经送出的段：把两段合并、把一段拆开、重新识别一段还没有定的文字，或者把一段改派给另一位说话人（说话人分离的结果常常晚于文字）。`supersede` 就是为此设计的：

```
supersede(old_ids=["seg-3","seg-4"], new_ids=["seg-5"])
```

意思是"原来的 seg-3 和 seg-4 作废，用新的 seg-5 替代"。之后 seg-5 会像正常段一样收到 `partial` → `final`。

**核心 reduce（每个 compliant 应用 MUST 实现）**：

```python
order: list[str] = []  # 存活段 id 的阅读顺序（列表顺序即阅读顺序）
texts: dict[str, str] = {}  # segment_id -> 当前文本

if event.type in ("partial", "final"):
    if event.segment_id not in order:
        order.append(event.segment_id)  # 首次宣告认领下一个阅读位置
    texts[event.segment_id] = event.text  # 显示 / 提交
elif event.type == "supersede":
    pos = order.index(event.old_ids[0])  # 旧块起点（old_ids 连续、按阅读顺序）
    for old_id in event.old_ids:
        order.remove(old_id)  # 退休旧段
        texts.pop(old_id, None)
    order[pos:pos] = event.new_ids  # 新段原位接管旧块的阅读位置
# 显示文本 = 按 order 直接串接 texts，不加分隔符（§TR.1）；new_ids 的内容随后经 partial/final 到达
```

状态是**阅读顺序列表 + 文本映射**而非裸映射：无时间戳流（`start=null`）的阅读顺序就是列表顺序（§TR），而 mid-stream 的 `supersede` 必须把替换段**原位**接进被退休块的位置——裸 dict 只能在末尾追加，会静默改变词序（cardinal sin）。参考实现 `runtime.streaming.reduce_event` 与上述逐行一致（对违反 placement 不变量的事件 fail-loud；经 `TranscriptionSession` 驱动时守卫已先抑制它们）。

**`supersede` 是核心事件（非可选）**——即使 `re_segments` capability 为 `false`（引擎承诺不发 supersede），应用代码也 MUST 包含上面的 reduce 逻辑。这样无论切换到任何引擎都安全。

**规则与不变量**：
- `old_ids` 与 `new_ids` **MUST 无交集**——一个被替换的 id 不会被复用；id 一旦出现在 `old_ids` 中即退休。两个列表各自内部也 **MUST NOT 重复** id——lineage 是 set-to-set（见下），`old_ids`/`new_ids` 本质是集合：`old_ids` 重复 = 同一段退休两次；`new_ids` 重复会使守卫的跨说话人鸽笼计数把同一段计两次。三条皆**构造期拒绝**。
- **顺序语义**：`old_ids` 与 `new_ids` 都 MUST 按**阅读（时间）顺序**排列——这是下面「原位替换」规则的前提。
- **连续区间与原位替换（placement，normative）**：`old_ids` MUST 构成**当前存活阅读顺序**中的一个**连续区间**，且事件内顺序与存活顺序一致；`new_ids` MUST **原位**接管该区间的阅读位置（区间内按 `new_ids` 顺序）。每个段 id 在**首次宣告**时（收到首个 `partial`/`final`，或作为 `supersede` 的 `new_ids` 被引入）认领当前阅读顺序的下一个位置。这是无时间戳流（`start=null`，列表顺序即阅读顺序，见 §TR）在 supersede 后仍有确定阅读顺序的**唯一**依据——把替换段当作新段追加到末尾会静默改变最终词序（cardinal sin：`final(a,"hi") final(b," world") supersede([a],[a2]) final(a2,"HI")` 的正确归约是 `HI world`，追加式归约给出 ` worldHI`）。语义根据：supersede 表达对一段**连续语音区间**的重转写（合并/拆分**相邻**段）——跨越无关存活段的"替换"没有连贯语义。非连续或乱序的 `old_ids` 使整个 supersede 事件被**抑制**并发 **`supersede_noncontiguous_old_ids`** diagnostic（strict 模式下会话以 code 为 `engine_error` 的终态 `error` 事件结束；抑制语义与跨说话人合并禁令一致：旧段继续存活、新段以全新段到达、归约可能出现重复文本——只伤害不合规适配器）。
- `new_ids` 中的段可能先以 `partial` 到达（不一定立刻是 `final`）——应用的 reduce 应在 `new_ids` 的第一个事件到达时就开始渲染新段文本。
- **排序**：`supersede` 事件 MUST 在其 `new_ids` 的任何 `partial`/`final` 之前投递；`old_ids` 中的 id 必须在之前已被**宣告**过——「宣告」= 收到过至少一个 `partial` / `final`，**或**作为更早一次 `supersede` 的 `new_ids` 被引入（链式 supersede `A→B`、`B→C` 中，`B` 即使从未收到 partial/final 也算已宣告）。
- **`supersede` 是整段撤回（normative）**：`supersede` 撤回 `old_ids` 中的每个段，连同它们的稳定文本（§4.2）。标准层在 `supersede` 上**不比较任何文字**。新段（`new_ids`）是全新的段：每个新段的稳定文本都从空开始，按 §4.2 的规则各自增长。新段的文字与被撤回的文字相同、部分相同或完全不同，都合法。
  - **为什么不跨 `supersede` 保护稳定文字**：协议不携带「旧段的哪些字对应新段的哪些字」（见下方 lineage 条）。没有这个对应关系，任何「旧的稳定文字必须留在新段里」的规则都只能靠字符串比较去近似。这种近似会拒绝正确的替换（旧段之间隔着还不稳定的文字时），也会放行错误的替换（有重复的词时）。业界调查也没有显示需要它：调查中没有发现哪个引擎有文档说明，它会在把文字标为稳定之后，再靠重新切段改写其中的**用词**（火山引擎 `fixed_prefix_result` 的行为未能确认）。事后会变的是分段、说话人归属，以及由 `closed` 承载的格式化重述。
  - **应用怎么处理**：把 `supersede` 当作明确的撤回通知：丢掉从 `old_ids` 得到的显示和已经做的工作，从 `new_ids` 重新开始。这正是上面的核心 reduce 做的事，每个应用本来就必须实现它。
  - **引擎的义务**：`supersede` 不必对应上游引擎的某个撤回事件：适配器自己累积文字、切段，或把晚到的说话人结果对应到段上时，也可能需要撤回或重新切分已经送出的段。但把自己还会改写的文字标成稳定、再靠 `supersede` 改掉，是不诚实的适配。标准层查不出这种做法，责任在适配器。
- **跨说话人合并禁令（normative）**：引擎 MUST NOT 把携带**不同** speaker 的段 supersede 进单一新段——合并后的段只有一个 `speaker` 字段，无论选谁，另一人说的文字都被静默错误归属；set-to-set lineage（见下）原理上无法保留 per-speaker 归属。标准层的运行时守卫做**鸽笼式**最佳努力执行：当退休旧段（`old_ids`）各自**最后已知**的非 `None` speaker 互不相同（≥2 个不同标签），且 `new_ids` 非空而数量**少于**这些不同标签的数量（跨 speaker 合并不可避免；典型即多→1）时，MUST 抑制整个 `supersede` 事件并发 `supersede_cross_speaker_merge` diagnostic。set-to-set lineage 证明不了更细的映射，其余形态（如等基数换牌）仅由本条 MUST NOT 约束——守卫检不出（合规重放共用同一鸽笼守卫，同样检不出），是防线不是完备判定。**被抑制 supersede 的副作用（明示）**：旧段在应用/归约器中继续存活，而 `new_ids` 的段随后以全新段到达——归约结果出现**重复文本**。这是既有「只伤害不合规适配器」立场的延续；合法引擎（同 speaker 合并、保 speaker 拆分）不受影响。
- `re_segments` capability：`false` 表示引擎承诺不发 `supersede`，所以普通 `final` 之后，文字唯一还可能有的变化是一次 `closed` 重述（§4.2「各阶段还允许什么变化」）；`true` 表示可能发。
- **lineage 是 set-to-set（当前已知限制）**：`old_ids`/`new_ids` 表达 re-segmentation 的**基数**（哪些退休、哪些出现），但**不**承载 per-old→per-new 的逐对映射——merge+split（多→多）时无法判定某个新段具体源自哪个旧段。规范不要求逐对映射；正因为没有映射，标准层不跨 `supersede` 比较文字，被撤回的段连同稳定文本一起撤回（上）。逐对 edit-ops/diff 是 §10 deferred 方向（additive-later）。

### 5.3 两级终态 {#st-5-3}

- **`final`**：该段的文本**不再因新音频而改变**（整段稳定）——但仍可能被 `supersede` 整段撤回，或被 `closed` 事件原位修正一次（后处理标点/ITN/大小写修正）。
- **`closed`**：该段**彻底不可变**——连后处理修正都不会再有。`closed` 段 MUST NOT 出现在任何后续 `supersede` 的 `old_ids` 中。

引擎通过 `finality_level` capability 声明它能保证到哪一级。**默认保守**：若引擎无法确认 `final` 后是否还会有后处理修正，MUST 声明 `final`、MUST NOT 声明 `closed`。声明 `mode="closed"` 给引擎带来什么义务，见 §4.2「各阶段还允许什么变化」。

`closed` 事件的格式：对同一 `segment_id` 再发一次 `final`，携带 `finality="closed"` 标记（文本可能因后处理而有变化——例如补了标点）。此后该 id 进入终态。

**已知限制**：一个段在 `final` 之后只能被原位修正一次，就是 `closed`（它也可以同时修正 speaker）；`closed` 之后，这个段不能再被 `supersede`。如果引擎会对同一段多次修订说话人，它每修订一次就发一个 `supersede`，用文字不变的新段替换旧段（1→1 或 1→多）。最后一次修订之后才发 `closed`。引擎声明 `streaming.finality_level` 为 `mode="final"` 时，也可以不发；声明 `mode="closed"` 时，到达 `final` 又没有被撤回的段要在会话以 `done` 结束之前到达 `closed`（§4.2「各阶段还允许什么变化」）。

### 5.4 `closed` 与 `re_segments=false` 的交互 {#st-5-4}

当引擎声明 `re_segments=false`（不发 `supersede`；普通 `final` 之后，文字唯一还可能有的变化是一次 `closed` 重述）时，`closed` 事件仍然可能**原位修改文本**（例如加标点），这不算"重分段"——段的 id 和边界不变，只是内容被后处理修正。应用在收到 `closed` 事件时应当用新文本**替换**（非追加）已显示的内容。
