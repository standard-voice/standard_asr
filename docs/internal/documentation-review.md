# Standard ASR 文件審查與決策紀錄

本次以 `4a70a91`（套件 `0.2.0.dev0`）為基準。[文件清單](./documentation-inventory.md)逐頁列出讀者、問題、去向和驗證狀態。以下提及的舊行號都屬於這個版本。

## 怎麼判斷一段話可不可信

協議、CLI、網路介面和下載政策的義務以 `docs/content/specification/` 為準。Python 呼叫契約由型別簽名和 docstring 定義。實作和測試用來查明現況。研究報告、設計提案與發行紀錄只能說明當時的背景。

指南按讀者實際要做的事編排。能在本機完成一次轉錄的人，接著才需要知道音訊如何轉換、哪些選項可用，以及如何顯示或匯出結果。類別的完整參數留在 API 參考。引擎作者先建立可安裝的外掛，再按宣告的能力查實作義務。遇到差異時保留原有契約，註明現況與尚待裁決之處。

## 起點與可重現性

- 原站有 23 個公開頁面。以 `NEXT_PUBLIC_BASE_PATH=/standard_asr` 產生靜態網站，保存各頁標題、API 成員與欄位的 HTML 識別碼，另檢查 `docs/site/scripts/postbuild.mjs` 維護的 21 個 MkDocs 入口。瀏覽器元件每次建置自動生成的控制項 ID 不屬於正文。
- 原站 `docs/site/app/layout.tsx:1–15` 在建置時從 Google Fonts 取得兩套字型。代理拒絕連線，重試結果相同。改由 CSS 優先使用本機同名字型，再依作業系統選字型。基準網站只套用這項修正，保留既有內容、導覽和錨點。乾淨部署不需要為字型開放網路。
- 原始 `uv run pytest` 在 Python 3.13.5 通過 2,908 項，行與分支覆蓋率 100%。原始 `prek run --all-files` 的 zizmor 指出 `.github/workflows/release.yml:243,351` 的 PyPA 發佈動作 v1.14.2 命中 `GHSA-5xjx-3w67-w9x9`。單獨更新兩處固定雜湊至上游 v1.14.3 的提交 `7245906`。已對照兩版的 `action.yml`，維持發佈輸入、權限、環境、驗證與測試設定。沒有執行發佈。

## 安裝與首次驗證

舊 `quickstart.md` 先裝 PyPI 套件，再裝 Git 上的外掛，並直接選用 `large-v3`。查核時 PyPI 提供 `0.1.1`，本工作區使用 `0.2` 協議線。`std-faster-whisper` 的 `e54f0d5` 本身依賴 Git 的 `main`，該次解析到 `4a70a91`。套件、引擎宣告的協議版本與 HTTP 路徑的 `v1` 是三件不同的事。入門範例改用 `faster-whisper/tiny`，並把環境、網路、權重和音檔列為可確認的前提。

在獨立虛擬環境安裝後，`standard-asr list` 找到七個預設，`compliance run faster-whisper/tiny` 通過，`status` 回報 `missing`。執行 `pull` 收到 `resolving`、`transferring` 後，代理拒絕連線至 Hugging Face。合規檢查不代表權重可取得或推理成功。
