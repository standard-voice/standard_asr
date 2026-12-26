# 從哪裡查 Standard ASR 的設計和歷史

這裡保存研究、提案、決策和舊稿。網站不會發佈這個目錄。要判斷引擎或客戶端是否相容，先看[現行規格](../content/specification/protocol.md)。要確認 Python 呼叫方式，看[型別與說明產生的參考頁](https://standard-voice.github.io/standard_asr/docs/reference/)。要找接下來的工作，看[路線圖](https://github.com/standard-voice/standard_asr/issues/27)。

## 正在維護的文件

- [審查與決策紀錄](./documentation-review.md)列出哪些說法經不起測試、如何處理，以及哪些決定還需要討論。[逐頁清單](./documentation-inventory.md)可從舊檔名查到新的位置。
- [早期問題的處理結果](./misc.md)整理模型目錄、同名外掛、參數、格式轉換與尚未採用的構想。
- [貢獻指南](../../CONTRIBUTING.md)、[網站維護指南](../site/README.md)和[發版手冊](../../RELEASING.md)分別記錄當前操作。重現一筆舊決策時，先對照該日期的版本。

## 原型與專案起源

[原型規格索引](./legacy/README.md)收錄 2026 年 6 月 10 日封存的八份草稿，並連到各自的替代文件。初期的 `StreamChunk.is_final` 和今天的 `final` 有不同承諾。不要把這些範例移入新外掛。

`work_doc/` 保留了更早的想法。日期取自作者當時的標記。舊命令和提示詞只供回顧。

- [2025 年 6 月的計畫](./work_doc/plan.md)記下為何要讓引擎分開安裝，包括相依與授權衝突。[隨筆](./work_doc/notebook.md)和[當時的待辦](./work_doc/todo.md)記錄了預設引擎、麥克風、工具和社群構想。
- [程式草稿](./work_doc/sample.py)假設存在 `StandardWhisperModel`、`options=` 與空白音訊。要執行範例，改看[第一次轉錄](../content/quickstart.md)或[本機辨識外掛](../examples/pocketsphinx/)。
- [文案](./work_doc/words.md)曾把語音辨識與語音合成放在一起。現行[使命](../content/mission.md)與[目標](../content/goals.md)只涵蓋語音辨識推論。
- [工具筆記](./work_doc/ai.md)沿用舊的網站路徑，[提示詞](./work_doc/master_prompt.md)保存當年的協作方式。現在的協作規則見 [AGENTS.md](../../AGENTS.md)。
