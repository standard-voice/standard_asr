# 從哪裡查 Standard ASR 的設計和歷史

這裡保存研究、提案、決策和舊稿。網站不會發佈這個目錄。要判斷引擎或客戶端是否相容，先看[現行規格](../content/specification/protocol.md)。要確認 Python 呼叫方式，看[型別與說明產生的參考頁](https://standard-voice.github.io/standard_asr/docs/reference/)。要找接下來的工作，看[路線圖](https://github.com/standard-voice/standard_asr/issues/27)。

## 正在維護的文件

- [審查與決策紀錄](./documentation-review.md)列出哪些說法經不起測試、如何處理，以及哪些決定還需要討論。[逐頁清單](./documentation-inventory.md)可從舊檔名查到新的位置。
- [早期問題的處理結果](./misc.md)整理模型目錄、同名外掛、參數、格式轉換與尚未採用的構想。
- [貢獻指南](../../CONTRIBUTING.md)、[網站維護指南](../site/README.md)和[發版手冊](../../RELEASING.md)分別記錄當前操作。重現一筆舊決策時，先對照該日期的版本。

## 查一項設計為什麼這樣做

維護者會更新[延遲載入檢查步驟](./feat_plan/lazy-load.md)。其餘 `feat_plan/` 文件保留當時的推導。回顧舊名時，先看文件開頭有沒有補記。

- **如何讓應用知道哪些功能可以請求？** [能力節點](./feat_plan/capability-kinds.md)記錄了 `kind` 改為 `role`、`behavior` 改為 `trait` 的理由。查詢方式見[能力規格](../content/specification/capabilities.md)。
- **為何不只設一個模型下載開關？** [工件生命週期](./feat_plan/model-management.md)討論本機檔案、可變版本與使用者授權。[引擎中繼資料](./feat_plan/engine-metadata-surface.md)解釋為何另設 `declared_metadata`。舊版號和過渡方案已由 [AR.1](../content/specification/protocol-version.md) 取代。
- **引擎如何標記說話人？** 對照[調查與方案](./feat_plan/diarization.md)和[八項取捨](./feat_plan/diarization-decisions.md)。需要實作時看 [TR.5](../content/specification/transcription-result.md) 和[串流事件](../content/specification/streaming-events.md)。
- **能否指定引擎多久交付一次字幕？** [串流頻率與調校](./feat_plan/streaming-cadence-and-tuning.md)已選定設計。`0.2.0.dev0` 沒有這些欄位。現有的[逾時設定](../content/specification/streaming-sessions.md)控制應用等待多久。
- **為何發版要先查每個站點的狀態？** [發版工作流](./feat_plan/release-pipeline-redesign.md)記錄 0.1.0 的事故與後續修正。是否啟用額外保護要另查儲存庫設定，不能從提案推定。實際值班時用[發版手冊](../../RELEASING.md)。

## 回查 2026 年 6 月的設計審查

最早的三份筆記各問一個問題。[語言標籤](./design-notes/1%20language%20code%20设计.md)應該比對到多細？[請求參數](./design-notes/2%20runtime_params%20设计.md)無法生效時，應用如何得知？[功能開關](./design-notes/3%20feature%20flag%20设计.md)要不要附版本？[第四份檔案](./design-notes/4%20capabilities%20调查.md)原本只有空白。

6 月 5 日的[差距分析](./design-notes/5%20差距分析%202026-06-05.md)拿三個系統檢驗草案。6 月 6 日的[決策 D1–D10](./design-notes/6%20核心设计决策%202026-06-06.md)有些標題仍寫著草案，要連同節末修訂和[審查結論](./design-notes/7%20设计审查综合%202026-06-06.md)一起看。[驗證與修訂](./design-notes/8%20验证综合与修订清单%202026-06-06.md)記錄當時比對規格的結果。[審查清單](./design-notes/9%20审查清单%202026-06-06.md)的路徑和待辦都屬於那一輪。

## 查當初看過哪些引擎

[5 月 9 日調查](./research/1%20大規模%20ASR%20調查%202026-05-09.md)列出服務和模型當時的介面與查不到的資訊。[FireRedASR 摘記](./research/2%20FireRedASR.md)只比較兩種模型的參數。[6 月 5 日串流補充調查](./research/3%20streaming%20补充调查%202026-06-05.md)的 §4 仍須實測。[6 月 18 日 mlx-audio 調查](./research/6%20mlx-audio%20模型原生能力調查%202026-06-18.md)區分原始框架和外掛。今天要選模型，請[查實際安裝的外掛](../content/app-developers/discover-and-use.md)。

有兩份研究常用來追溯預設值。[採樣率調查](./research/4%20採樣率調查報告.md)區分模型原生採樣率與服務可接受的格式。要決定是否重採樣，查[音訊協商](../content/specification/audio-input.md)。[6 月 12 日逾時調查](./research/5%20流式活性与超时业界调查%202026-06-12.md)解釋為何不能把一段沉默當作斷線。設定停止條件時，請分清[不活動計時與會話總時限](../content/specification/streaming-sessions.md)。

## 原型與專案起源

[原型規格索引](./legacy/README.md)收錄 2026 年 6 月 10 日封存的八份草稿，並連到各自的替代文件。初期的 `StreamChunk.is_final` 和今天的 `final` 有不同承諾。不要把這些範例移入新外掛。

`work_doc/` 保留了更早的想法。日期取自作者當時的標記。舊命令和提示詞只供回顧。

- [2025 年 6 月的計畫](./work_doc/plan.md)記下為何要讓引擎分開安裝，包括相依與授權衝突。[隨筆](./work_doc/notebook.md)和[當時的待辦](./work_doc/todo.md)記錄了預設引擎、麥克風、工具和社群構想。
- [程式草稿](./work_doc/sample.py)假設存在 `StandardWhisperModel`、`options=` 與空白音訊。要執行範例，改看[第一次轉錄](../content/quickstart.md)或[本機辨識外掛](../examples/pocketsphinx/)。
- [文案](./work_doc/words.md)曾把語音辨識與語音合成放在一起。現行[使命](../content/mission.md)與[目標](../content/goals.md)只涵蓋語音辨識推論。
- [工具筆記](./work_doc/ai.md)沿用舊的網站路徑，[提示詞](./work_doc/master_prompt.md)保存當年的協作方式。現在的協作規則見 [AGENTS.md](../../AGENTS.md)。
