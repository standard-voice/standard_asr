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

## 拆分協議與保留書籤

原協議九章中的 R1、R2 等編號多次重用。將章名加入可搜尋的標題，保留 R 編號。流式協議再依「宣告與入口、事件欄位、分段替換、會話操作」拆分。§7–10 和入口放在一起，讀者可以同頁核對範例及能力清單。各章仍以簡體中文撰寫。

先獨立提交移動與加錨點，再逐章改寫。移動時依舊行號比對每章的程式碼區塊、行內字面值與 RFC 2119 用語。原正文有 247 個 MUST、93 個 MUST NOT、17 個 SHOULD、25 個 MAY，機械拆分後一致。這項檢查只能防止搬移時漏段，條文含義還須對照例外、責任主體和實作。原先只免查單一中文檔的 Vale 英文檢查改為列舉相同中文內容的新檔名，英文頁仍受檢。已執行自我測試。

原協議頁有 112 個標題，頁首保留，111 個移至新頁。舊網址的片段由瀏覽器處理，靜態主機看不到。網站為舊 ID 保留可直接點的連結，啟用 JavaScript 時自動導向；對照表在 `docs/site/lib/section-moves.json`。更早的 MkDocs 對照表有四項目標在基準版已消失（下載政策首頁、請求參數 §3.1、串流 §9、音訊範例 C），已修正。建置加驗這些目標及移動後的頁內連結，防止循環轉址。分享圖片採章節路徑，避免圖片產生器在建置時另行下載中文字型，文章保留中文標題與語言標記。

## 語言選擇和依賴診斷

原協議第 209–298 行的 R3 範例顛倒了選定列表和檢查能力的順序。R4 對單字元子標籤的描述又和自己的例子相反。依 RFC 4647 §3.4、`runtime/interface.py:402–437,1949–2057` 及 `contract/language.py:295` 以下的實作，改用三個同一引擎的例子，區分完整標籤交給引擎、精確比對候選值和刪除無法使用的選項。`contract/params.py:207,320,498` 在建立請求時就檢查格式。無法在該模式使用候選語言時，即使是 `strict` 也只產生診斷，這不會放寬格式檢查。

待決：原 R1 說沒有語言選項時生效語言為 `None`，R3 因而沒有候選限制。`EngineBase._resolve_language_axis` 遇到空的 `selectable_languages` 直接傳回檢查過的參數，可能仍保留選項，見 `tests/test_asr_interface.py:1228` 附近。保留規格和現有行為，各自說明。後續要決定這類引擎可否宣告支援覆寫，以及是否清空候選列表。

原協議第 815–856 行把 `doctor` 的結論簡化成「有衝突或無衝突」，也讓讀者以為可直接啟用隔離。`toolchain/doctor.py:685–975` 有無法證明交集是否為空的結果。改寫 DEP.4–5，區分單一外掛、與核心衝突、多外掛衝突和分析不完整。保留隔離層的定址要求，標明尚未提供自動轉送。按 `.github/workflows/canary.yml:65–73` 修正預發行版失敗會開議題的說法。以上兩章核對了五組測試，共 415 項通過。

## 憑據、配置和預熱

舊 IC.2 要求入口點決定引擎名稱，又說作者不需要寫這個值。`plugins/discovery.py:757–792` 直接把參數交給工廠，`runtime/config.py:859,1679` 沒有注入 `engine`。外掛 `std-faster-whisper` 在 `_config.py:78` 明列 `Literal`。保留身份來自入口點的要求，補上 Python 中的具體寫法。同時區分嚴格發現把錯誤轉成報告、寬鬆發現跳過無效名稱及兩種模式都要報告身份衝突，依據 `compliance.py:386–440`。

舊 IC.3 把預設匯出、脫敏和 REST 輸入放在同一句。用假值 `" example "` 驗證，`model_dump()` 保留可解包的 Python 物件，`public_dump()` 只留下遮罩，重新載入遮罩也取不回原憑據。`toolchain/server.py:478–726` 提供結構查詢，沒有接收初始化配置的 POST 路由。改為分述協議的寫入限制與參考服務實際提供的端點。按 `runtime/config.py:1318–1431,1588–1769,1829–1889` 補上唯讀映射、別名方向、明確傳入 `None`、純粹缺值和無效值的差別。`SerializeAsAny` 實際在定義類別時就被拒絕，舊 `public_dump` 說明誤稱沒檢查，見 `tests/test_config.py:1838`。

待修：舊 IC.3 要求例外摘要逐節限長且合併換行。`runtime/redaction.py:413–440` 只對一般例外呼叫 `_one_line`，校驗錯誤直接接上 `sanitized_validation_message`，而且只比對去掉首尾空白後至少 16 個字元的原文行。以 `field_validator` 對數字 2 拋出含換行與 501 個 a 的訊息，實測 `safe_exception_summary` 為 544 字元、兩行。保留協議義務，註明現況和插件注意事項。建議另外修正此分支並加上不同換行符號、長訊息與多項校驗錯誤的迴歸測試。未改日誌或安全政策。

IC.8 的路徑工具仍屬可選，檔案與完整性以引擎為準，依 `docs/internal/feat_plan/model-management.md:1559,1689` 的第 12 項決定。IC.9–11 區分工件和程序內預熱。舊 `runtime.allow_downloads()` 無法從該套件匯入，公開來源為 `standard_asr.engine`。`toolchain/cli.py:890–947` 除了檢查協程函式，也拒絕回傳可等待物件的同步方法。五組相關測試共 741 項通過。

## AR.1 獨立成章

原協議第 962 行把協議版本語法、相容性、建構和合規檢查、發行凍結與 HTTP 版本放在單一段落。獨立為 `protocol-version.md`，保留 AR.1，工件章和協議索引都能直達。以 `contract/protocol_version.py:14–190`、`runtime/interface.py:810–849`、`plugins/discovery.py:769–847`、`compliance.py:2086–2110,2271–2285,2416–2446` 為現行實作依據。特別保留未經註冊表取得物件時宿主的檢查責任，以及工廠回傳子類仍然不合約的限制。

`docs/internal/feat_plan/engine-metadata-surface.md` 與 `model-management.md` 使用早期 1.0/1.1 版本名稱，且當時打算讓舊引擎繼續辨識。這項過渡設計已由現行 AR.1 取代。保留文件的日期與原始推論。現在只允許列出不相容的引擎。1.0 晉升時的別名、最低功能版本和台帳是未來維護義務。核對七組測試共 929 項，包含模擬穩定版本的測試。英文 Vale 範圍自我測試通過。

## 動態工件狀態和取得結果

原協議第 914–989 行、`contract/artifacts.py:160–411` 和 `runtime/interface.py:1127–1621` 共同決定工件使用方式。把「模型可以推理」和「本次取得成功」分開。可選項沒備妥時，前者可能成立。只要實際嘗試取得該項，最終報告就必須保留它的 ID 並標示已就緒。AR.3–5 改用操作順序說明靜態宣告、現有阻礙、下載開關和原生失敗各自決定什麼。不可變來源只是不需要額外刷新，仍在一般取得的範圍。檢查下載開關在篩選可變需求之前，不能以命中快取替代遠端查詢。

補述實作特例：如果沒有任何模式且工件不適用，省略模式會得到標成 `batch` 的空報告；有工件卻無模式則拋 `ConfigError`。這兩條路徑由 `tests/test_artifact_interface.py` 明確區分。CLI 的預檢只對部分必需項提示可能在推理時取得工件，條件見 `toolchain/cli.py:2094–2119`。新章也保留工件管理尚未採用的合規選項和實施順序。`tests/test_artifacts.py`、`tests/test_artifact_interface.py`、`tests/test_metadata.py` 共 159 項通過。

## 音訊轉換的邊界

原協議第 17–205 行的矩陣將檔案路徑和編碼位元組合在同一欄，註腳才說只能收檔案的引擎無法處理記憶體資料。依 `audio/negotiation.py:417–589` 拆開各種輸入的優先順序，新增 `tests/test_docs_protocol.py` 直接讀 AI R3 表格，逐一比對六種輸入和五種目標的 31 種非空組合。另有 652 項音訊、宣告與介面測試通過。舊例 B 對 Faster Whisper 的描述和外掛 `e54f0d5` 的 `src/std_faster_whisper/_metadata.py:75–88,174` 不符，例子改寫成明確假設，不再假稱是外掛的行為。初稿的 IC.2 範例曾用大寫引擎名，實跑 `parse_entrypoint_name` 確認語法檢查早於正規化，已換成合法的 `my_asr/tiny`。

以下三點需要另案決定。沒有變更音訊處理或協議。

1. AI R7.1 規定硬性取樣率也適用於編碼輸入。`audio/conversion.py:329–374,412–414` 只在取得波形時執行 `_apply_sample_rate`。用 16 kHz WAV、引擎接受 16/24 kHz 且要求 24 kHz 測試，直接交位元組與只解開 Base64 都留下 16 kHz，先解碼成陣列或從陣列編成 WAV 時才得到 24 kHz。R3 允許原樣交付，R10 又禁止只為測時長而強制解碼。保留義務和例外，明列差異。建議先決定遇到硬性取樣率要檢查檔頭、改走解碼路徑，或由接受編碼資料的引擎保證。
2. `audio/wire.py:106–111` 在輸入精度下計算。Python 3.13、NumPy 2.5.2 下，`pcm16_encode` 和 WAV 編碼把 `float16` 的 `[-1, 0, 1]` 轉為 `[-32768, 0, -32768]`。相同 `float32` 輸入得 `[-32767, 0, 32767]`。已提示先轉 `float32`。建議另外修正共同量化函式，加測正負滿刻度。規格的 `round_half` 未明說中點方向，現行 `np.rint` 在中點取偶，列為 Python 行為，跨語言一致性仍待決定。
3. 基準波形為單聲道，直接陣列交付並不自動混音或截幅。雙聲道 160 幀陣列重採樣後仍有兩個聲道且有 240 幀，WAV 編碼則混為單聲道。`audio/conversion.py:600–631` 和 `audio/wav.py:87–99` 也表明這個差別。流式增量輸入只能接受符合聲明的單聲道格式。保留 AI R7 對未來流式重採樣的規定，將今天可採用的作法放在例 E 開頭。

原 AI R8 談的是可採用的重採樣器和授權限制。`pyproject.toml:110–111` 實際的 `[audio]` 使用 SoundFile 和 SciPy。路徑解碼還可用標準庫，其他格式可以借助系統工具。分開列出，避免把可選依賴寫成必要條件或誤稱已安裝 soxr。

## 用真實語音驗證

獨立的 Python 3.13 環境從工作區安裝 `.[audio,server]`。未裝外掛時清單為空。另在暫存目錄封裝 PocketSphinx 5.1.1 隨附的英語模型，採用符合 0.2 的入口點 `voice-check/english`，不增加此專案的依賴。對照上游 `cmusphinx/pocketsphinx` 的 `test/data/goforward.raw`（SHA-256 `f15c60ec54059d8b66e410d0064945a0b0a04ea56e1ddca1958e493c0cf70e71`），以單聲道 16 kHz、16 位元小端 PCM 封裝成 WAV。外掛安裝、發現和合規檢查皆通過。原生辨識器、Standard ASR Python 和 CLI 的結果都是 `go forward ten meters`。工件隨套件安裝，所以報告 `not_applicable`。這項測試不代表 Faster Whisper 已成功下載或載入。

## 能力樹與查詢結果

原協議第 302–487 行重複敘述 `role`，又以無法直接載入的 YAML 描述結構。依 `contract/capabilities.py:315–925,945–1107` 和 `compliance.py:1163–1215` 改用可查的相對路徑表，測試對照批量與串流兩種模式下全部標準 `requestable` 節點。範例實跑，四組相關測試 545 項通過。`effective_capabilities` 是 `EngineBase` 的便利屬性，直接實作 `StandardASR` 時可不提供。`show` 本身就不建構實例，`--no-instantiate` 屬於合規指令。原設計 `docs/internal/feat_plan/capability-kinds.md` 已在頁首註明早期名稱與現行名稱的對應。

待決：`covers()` 不是任意擴充資料的完整檢查器。兩棵樹都以 `x_demo_align` 宣告 `supported=True` 時，`granularities` 從 `["word"]` 變到 `[]`，`contract/capabilities.py:1481–1487` 仍回傳真，但依 C §3.3 空清單代表無上限。另一個例子是在停用的標準節點下加入受支援的實驗節點，直接 `supports()` 可為真，`iter_supported_paths()` 卻不會走到那裡，`covers()` 也可能放行（第 1338–1353 行）。保留只得收窄的契約，說明迭代範圍，建議決定是否拒絕無法驗證的擴充組合。標準時間戳欄位啟用時不允許空清單，並未套用這個例外。

舊 C R6 已提到序列化 schema 少了衍生的 `supported`。實跑還發現 `streaming.guidance` 在 schema 指向 `GuidanceCapabilities`，但伺服器文件會多一個 `mutable_mid_stream`（第 812–851 行）。保留網路介面與 Python 欄位的區別。

## RT 的呼叫錯誤與 Unicode 上限

原協議第 491–672 行把「不轉成提示文字」與「整個請求失敗」寫在過長的表格裡。依 `contract/params.py:153–181,453–480`、`runtime/gating.py:215–280,786–892` 和 `toolchain/server.py:674–704` 拆開說明。`on_unsupported="fail"` 只關閉轉換。`strict=False` 仍可忽略參數。候選語言另有 LANG R3 的例外。專用參數可查 JSON Schema，HTTP 和 WebSocket 不接受這個欄位。新測試直接讀七列，對照網路欄位與能力路徑。四個 Python 範例各自在空命名空間執行，兩份 JSON 交給伺服器首幀、選項和事件模型驗證。請求、語言、介面和伺服器測試共 498 項通過。

保留原規則。另有四點值得決定或修正。

- RT R3 要求一律拋 `InvalidProviderParamError`，但直接建構錯誤的專用模型或傳 `provider_params={}` 會先得到 Pydantic `ValidationError`。`runtime/gating.py:719–730` 只比對型別，連 `strict=False` 都拒絕錯用的模型，卻不會重驗略過建構檢查的欄位值。建議釐清 R3 對建構 API 的適用範圍。
- RT R7 的責任在外掛。用測試引擎讓 `_transcribe` 拋 `RuntimeError`，原始錯誤直接傳出。`runtime/interface.py:1763–1796` 只在此包裝 Pydantic 校驗錯誤。保留工件錯誤豁免，另在引擎指南示範包裝。
- `runtime/gating.py:398–474` 的字元範圍表比 Unicode 17.0 小。以 Node 的 Unicode Script 屬性逐一比對九種文字的全部碼位，缺 Myanmar U+116D0–116E3、Han U+16FF2–16FF6 與 U+323B0–33479。各取第一個字元，Python 分別只算 1，規則要求至少 2。建議指定 Unicode 基準版本，產生範圍表與覆蓋測試。未更動執行邏輯。
- `phrase_hints=[" x"]`、`max_chars_per_term=1`、`strict=False` 會產生 `[" "]`，無法通過同一模型的建構校驗。`runtime/gating.py:599–615,674–688` 截短後用 `model_copy(update=...)` 交付。建議決定丟棄變成純空白的項目時如何診斷。`frozen=True` 也未禁止改動內部串列，會話雙方仍須遵守凍結參數的義務。

## TR 的分段、詞與字幕

原協議第 676–811 行把資料模型、交付前檢查和字幕顯示規則交錯描述，TR.2 還引用不存在的 `TranscriptionEvent.segment`。依 `contract/results.py:181–837`、`runtime/interface.py:440–514,773–807`、`runtime/streaming.py:1151–1161,1239–1288`、`compliance.py:2808–2968` 和 `renderers.py:115–177,265–314,383–441,507–609` 重編原有七節。事件直接帶欄位，彙整才有 `Segment`。保留流式與批次共用結果模型的義務。加入跨聲道插話與兩種字幕的可執行範例，固定測試讀取結果欄位表並執行範例。

實測不一致的雙聲道結果，`finalize_result` 保留原文並補回三份遺漏的詞列表，重複呼叫會回傳同一物件。這個函式不合成說話人，批次範本與串流彙整器另有這一步。合規檢查仍能辨認已補過的遺漏。另測空白、未測量、零毫秒、三種渲染策略、空段列表與無分段的差異。以 Chromium 讀回 WebVTT，多行文字、尖括號、箭號、語者標記和 1.4–3.125 秒時間均符合預期。結果、介面、串流、合規共 962 項測試通過。

待議：TR.7 寫「同一主版本內」鎖定既有結果欄位。AR.1 明許不同 `0.MINOR` 系列不相容。這可以是結果欄位特別嚴格的約定，也可能是舊條文尚未納入發行前的例外。保留兩者，標明適用範圍待確認。另測 `Segment.no_speech_prob=1.5` 能建構，`Word.probability` 才有 0 到 1 的校驗。先不把後者的保證套到前者。

## 串流入口與可執行範例

原協議 §3.1 把四個僅限關鍵字的參數解釋成三個同型參數，§3.3 和 §7 的顯示程式未維護替換位置，§9 把根節點放在 `streaming` 之下且表格漏列 `word_timestamps`。對照 `runtime/interface.py:2241–2292,2310–2317,2402–2535`、`runtime/streaming.py:847–916,1668–1734,1948–1991,3537–3598` 與 `compliance.py:3559–3606`，以三種輸入方式重寫。無參呼叫合法，即使兩參數同傳時的 Python 錯誤訊息寫著「pass exactly one」。取樣率為 0 在推導規則中作未設定處理，正常的 `BaseProperties` 會先拒絕它。合規檢查驗證非空推薦格式會通過格式檢查，不強制重算推薦值。

用四個測試引擎各試完整音訊、指定格式、省略兩者和同時提供兩者共 16 組。純批次也能得到格式，仍無法開啟串流。比較實際簽名、七個能力診斷碼、執行全部三個程式範例。模擬句首替換、接續刪除、可恢復的 `content_lost`、終止錯誤、`closed` 改寫及結尾尚未定稿的 `partial`，畫面最後收斂到 `COFFEE now.`。會話與結果的診斷各自讀取。後者有 `segment_timestamps_unavailable`，前者為空。

## ST §5 的原位替換與說話人檢查

原第 1287–1370 行把替換順序和違規後果放在很長的單一段落。改成逐幀的閱讀順序、用 `reduce_event` 執行的例子、狀態表和六項診斷。核對 `runtime/streaming.py:544–627,881–916,973–1018,2003–2185`。121 項針對測試通過。實跑 `a, b, c` 三段卻要求撤回 `a, c`，會話保留原段，新段當作獨立內容，結果為 `ABCAC`。規格解釋出現重複字的原因。

兩個分別標有 `x`、`y` 的段合成一段，會話產生 `supersede_cross_speaker_merge`，合規重放報 `streaming_invariant:supersede_cross_speaker_merge`。改成僅標記各段中的詞，合併獲准，兩種檢查皆無診斷。`_last_speaker` 只記錄事件的段級標籤，TR.5 由詞合成的標籤在稍後才出現。保留不同說話人不得合併的規則，同時指出檢查範圍。建議討論是否讓兩處使用同一套推算。目前轉接程式仍應在確定後給段級標籤。

## ST §4 的穩定文字和事件欄位

原第 1117–1284 行先說已穩定部分不會改變，後面才說明撤回與最後一次修正；還把 `closed` 說成必然是第二次送出 `final`，與 §5.1 可直接關閉矛盾。依 `runtime/streaming.py:397–627,1937–2186,2201–2363`、`runtime/_text.py:32–86` 和 `toolchain/server.py:1190–1238,1407–1445` 分開說明建構檢查、會話處理、應用行動時機和伺服器傳輸。使用事件建立方法和穩定前綴範例，新增事件類型與欄位表測試。伺服器只移除錯誤的 `extra`，日誌用跳脫後的表示法，非字串詳情不直接輸出。對照實際序列化確認其他事件保留 `extra`。

Python 3.13 的 Unicode 15.1 和 Node 的 ICU 78.3 / Unicode 17 對照 19 組字元。表中 17 組切點都會通過 Python 檢查，ICU 則視為同一個字素簇。另兩組泰米爾文和卡納達文是可以切開的對照。移除對整個語言和文字系統都完整的推斷。嚴格與一般模式各重放七組序列，核對重音、泰文、文字回退、游標、抑制、終止錯誤和最終修正。236 項相關測試通過。

待修：以 `TranscriptionEvent.model_validate(UserDict(type="error", code="bad"))` 建立事件，`recoverable` 保留 `None`，`is_terminal` 為假。會話依序交付 `error`、`final`、`done`，仍返回文字。改用普通字典只交付 `error`。`runtime/streaming.py:445–473` 的校驗器只處理 `dict`，模型卻也接受其他映射。建議在校驗後確保所有錯誤都有布林值，並測試自訂映射。其餘事件目前也能帶非空 `stable_text`，但 §4.1 要求為 `null`。這是外掛義務，不把寬鬆的檢查寫成許可。

## ST §6 的計時、背壓與同步會話

原協議第 1373–1476 行同時要求引擎在輸入耗盡後於 `done_timeout` 內結束，又規定任何事件都能重置它。沒有先替兩個要求定優先序。在 `streaming-sessions.md` 說明這個衝突，拆開三種時限、結束輸入與收到終態的差別。`runtime/streaming.py:3106,3330–3389,3486–3496` 用活動時間計算逾時。用 0.05 秒時限，輸入耗盡後持續發 10 次進度，實際約 0.124 秒才正常結束。加 0.07 秒的 `max_idle` 則收到 `stream_stalled`。`_open` 花 0.08 秒、全程時限 0.01 秒，等到第一次迭代才收到 `session_timeout`。`StreamDeadlines` 接受正無窮大。建議決定是否另設輸入結束的期限及是否拒絕非有限值。

在 `_CoalescingBuffer`（同檔第 1407–1439、1476–1549 行）發現兩個值得優先處理的問題。

1. 同段連續兩個 `partial` 的游標分別是 1 和空值，慢速消費者收不到 1。若依序是 `a=1, b=2, a=3`，讀到 3、2。會話診斷為空，對輸出執行 `check_event_sequence` 才得到 `streaming_invariant:audio_cursor_decreased`。保留最大值可解決第一種情況，仍須決定如何在原位替換時維持跨段順序。相同次序換成語言 `en, fr, None` 時，末次合併會沿用 `en`，結果與終態都顯示 `en`，最後一筆明示值卻是 `fr`。
2. 將容量設為 1，兩個不同段的 `partial` 觸發 `backpressure`。分別送 25 個 `final` 或可恢復錯誤，全部送達並收到 `done`。文件說明不能把容量當成記憶體上限。要同時保留不得遺失的事件與硬上限，須決定何時讓生產者等待或中止。

輸入失敗要等引擎取到錯誤標記才會成為事件（第 2716–2733、2994–3034 行）。同一個失敗的生成器，提前結束的引擎只送 `done`，讀完的引擎送 `input_source_error`。重放歷史設為一塊，同樣送兩塊，列表能取回兩塊，生成器只能取回最後一塊。重連後確認缺漏，依序收到進度、`content_lost`、定稿、結束。

`SyncSession`（第 3617–4046 行）在建構時就開執行緒，沒有公開 `close()`，兩個同步迭代器會分走事件。改用 `with` 和單一讀取者，實跑同步範例，退出後 `is_loop_alive()` 為假。新增期限預設值測試。此階段 `uv run pytest` 共 2,915 項通過，`prek run --all-files`、網站建置與離線連結檢查通過。

## 帶編號的搜尋與舊書籤

在 `/standard_asr` 子路徑提供靜態輸出，實際用 Chromium 開啟 111 個原協議書籤。每個都抵達指定頁面和段落。再從 MkDocs 舊址 `spec/specification.html?old=1#42-stable_until` 測到新的 §4.2，查詢參數保留。停用 JavaScript 時，直接開啟 Fumadocs 舊段落會顯示一個可點的轉向連結。

原站的全文搜尋會拆開標點，輸入 AR.1 時，最先看到工件頁的轉介。移除重複的 AR.1 轉介標題，保留文字連結。曾試過另外建立索引與排序，現已撤回，連測試用的 `/api/lookup` 也一併移除。原生搜尋的實測見[保留原生導覽與搜尋](#保留原生導覽與搜尋)。

`docs/site/scripts/check-export.mjs` 直接核對公開成品。從 HTML 取出 140 個規格編號，對照搜尋索引，再用 Python 匯出清單檢查 33 個模組及 1,329 條成員匯入路徑的定義與書籤。在建置副本依次改錯 `RuntimeParams.language` 的轉向、刪去定義錨點、重複錨點、從搜尋移除 AI R7.1 或 `StreamDeadlines.done_timeout`。五次都能偵測，還原後通過。

## 下載政策與離線檢查

原 `docs/content/specification/download-policy.md:7–21,25–40` 沒交代是否忽略大小寫、相對路徑的兩種處理和禁下載的網路範圍。對照 `runtime/downloads.py:42–89,129–201`、`runtime/interface.py:1495–1520`、IC.9、IC.11、AR.4、AR.9。分開說明每次網路傳輸的外掛義務、標準層在刷新前的檢查、引擎自有政策和部署層的網路隔離。離線步驟用相同設定查驗，說明 CLI 預熱不能保留另一個程序的實例。

用 14 種環境值驗證去空白、大小寫、缺省、空字串和錯字。測試從不同優先層選路徑，明確的相對路徑保持相對，環境值則依呼叫時的工作目錄轉成絕對路徑。以 `os_name="nt"` 測 Windows 分支，未在 Windows 主機執行。共 94 個相關測試通過。

對 `std-faster-whisper` 的 `faster-whisper/tiny` 指定空快取並禁下載。`cache` 印出目錄，`status --require-ready` 顯示 `missing` 和 `downloads_disabled`，結束碼 1。`pull`、`pull --refresh`、`prepare` 都回 2。全程沒有建立目錄。原 `feat_plan/lazy-load.md` 是較早的設計草案，當時的 `DiscoveryError` 例子不再適用。

## CLI 的查詢、參數與結束碼

原 `specification/cli.md:11–134` 分散重述旗標，且把一般命令對輸入錯誤的處理推廣到合規報告。改為命令表、共用設定、逐命令回傳約定，以及適用於一般執行的錯誤分類。保留原有 15 個片段。新測試從 `toolchain/cli.py:258–585` 的解析器遞迴取得每個命令的本機旗標，比對整張表。CLI 測試連同此表共 212 項通過。

在無外掛、真實批次辨識與 faster-whisper 三套環境中共做 44 次命令呼叫，另加入隔離的錯誤入口點。觀察結果和原文需要補充之處如下。

- `plugins/discovery.py:131–150,575–584,918–1004` 先檢查小寫格式，再正規化分隔符號。`voice_check/english` 找到 `voice-check/english`，大寫形式失敗。命令列允許以引擎 ID 查預設模型，前提是外掛有宣告帶斜線的預設值。
- `toolchain/cli.py:696–838,1190–1337,2011–2031,2083–2195` 的輸出各有適用範圍。`show` 部分區段可顯示無效而結束碼仍為 0。`pull --json` 拋出例外時可能沒有 stdout。`--config ''` 會被當成省略，`--options ''` 則是錯誤，建議決定是否一致拒絕。`--set` 的值保留為字串，無論次序均覆蓋 `--config`。實際辨識用英文預設值成功，明確送 `language="en"` 卻因引擎不支援覆寫而回 2。要求不支援的詞時間戳，嚴格模式回 2，盡力模式回 0 並在 stderr 說明忽略的參數。
- `compliance.py:385–405,486–500,530–642,3115–3207` 和 `toolchain/cli.py:1340–1505,1565–1692,1770–1834` 顯示兩種合規檢查的不同範圍和風險。無效入口點搭配 `--strict-discovery` 時，`compliance entrypoints` 記錯後以寬鬆模式重試，回 1；`compliance run` 在探索時就回 2。未知模型在 `run` 是 `unknown_model`，回 1。檢查報告及其中的錯誤都是 stdout 上的結果。`--quiet` 不遮蔽一般日誌或資訊。補齊可能付費的探測與略過條件。建議討論嚴格探索失敗的命令差異是否要保留。
- `toolchain/doctor.py:715–768` 在無外掛時可直接完成。有外掛但缺 `packaging` 時回 1，沒有證明衝突。`--debug` 的驗證錯誤路徑用虛構憑據測試，未在任一輸出重現該值。重整後不再承諾所有不能重新設定編碼的輸出串流都能強制採用 UTF-8，見 `toolchain/cli.py:2497–2509`。

## WebSocket 用戶端收到的順序

原 `server-api.md:146–235` §4 的數份範例含不可解析的省略號，並按「開始前、開始後」區分錯誤。依 `toolchain/server.py:740–1024,1069–1089,1123–1187,1226–1238,1288–1519`，把規格移到 `websocket.md` 並保留原章節。伺服器轉送音訊失敗時也會送帶 `message` 的錯誤。引擎產生事件時若立即失敗，第一則回覆也可能是完整錯誤事件。應先看 `type` 和 `message` 是否存在。保留錯誤事件先排除 `extra` 才序列化的規則。收到終止事件後仍可能有診斷更新，溢位摘要要取代舊摘要。

在另一個本機測試外掛用 PocketSphinx 逐塊識別，通過含橋接的 CLI 合規檢查。對實際 Uvicorn 執行 16 次 WebSocket 連線，其中 14 次檢查拒絕原因，另兩次每次送出 100 毫秒的音訊，分別以空文字及 `end` 結束。最後中間結果的 meters 改為 years，整段輸入的串流模式也一樣。初始診斷與規格範例逐欄一致。另用測試引擎重放溢位更新及 `done` 後的診斷。新增可重跑的 JSON 檢查。相關測試 178 項通過。

另以 128 位元組單幀、130 位元組總量測試 ASGI 和實際傳輸。達上限可通過。應用層看到多一個位元組會回 `payload_too_large`，但 Uvicorn 可先關閉過長的訊息，這次只見關閉碼 1009。應用層不檢查結束文字的長度。§4.4 要求記錄所有超限事件，目前程式只明確記錄音訊超限，設定超限直接報錯並關閉（第 767–773 行）。保留要求並標明實作差距。

待議：原 ST §3.2 把 `streaming_output` 定義為轉寫完成前陸續回傳結果，與音訊抵達方式無關。`runtime/interface.py:2404–2459` 同時用它決定能否走整段輸入。初版測試外掛只宣告 `streaming_input` 和 `streaming.emits_partials` 也通過合規檢查。修正 C 的解釋和範例。測試外掛最後兩項根能力都宣告，且由外掛把整段音訊分塊。未來應決定是否另表達「支援整段輸入」，或要求所有有流式輸出的引擎實作該路徑。

## 上傳音訊與 HTTP 回應

原 `server-api.md:1–145` §2 說只收 URL 的引擎也能從 HTTP 上傳推理。依 AI R3 和 `audio/negotiation.py:470–512`，兩種上傳都只能轉成位元組或陣列。用真實 `EngineBase` 依次只開放一種輸入，各送 multipart 和 JSON。位元組和陣列共四次成功，網址、雲端儲存位置和本機檔案共六次得到 HTTP 400。保留 AI R7.1 的硬性取樣率要求，說明編碼直傳的缺口。

保留原路徑、§1–4、D5、G.3.1、G.5.2 的對應和 `/v1` 的 `0.2` 限制與凍結條件。依 `toolchain/server.py:314–377,438–740,1569–1744,1772–1918` 重編各端點、共用結果和錯誤。用 CLI 啟動伺服器，執行十次 GET、十六次 JSON 和十次表單請求，讀回 OpenAPI 端點。兩種上傳的有效語音都得到「go forward ten meters」。同一模型的底線別名也能查到，回應保留傳入的拼法。新測試核對 OpenAPI 方法和路徑、七個選項、三個上限、實際 422、模型與中繼資料、回傳值和範例 WAV。實際建站，連結檢查通過，Chromium 逐一開啟 111 個協議和 6 個伺服器的舊錨點。

待議：JSON 的 `optinos` 會被拒絕，表單多一個同名欄位卻回 200 並照預設轉錄。空字串或文字 `null` 也被當成省略。兩種介面都拒絕選項物件內的錯字。建議決定是否也要拒絕表單外層的未知欄位，避免用戶誤以為設定生效。另依第 1910 行的例外範圍，讀取中繼資料時若外掛自己拋出 FastAPI `HTTPException`，也會原樣傳出。規格只允許端點有意給出的狀態直通。這是程式碼審閱發現的缺口，未修改處理器。

## 網路存取與錯誤詳情

把舊 §1 和 §3.7 中給維運人員的要求整理到 `server-safety.md`。保留部署到 localhost 以外必須用反向代理認證與限流的規定，從 CLI 的 `serve` 連入。兩份新分頁沿用伺服器規格的編號規則，Vale 自測通過。依 `toolchain/server.py:74–90,253–311,419–449`，應用程式在讀取途中累計實際位元組，分塊解析器可能已經看過前面的資料。用 100 位元組上限測 99、100、101，前兩次進入模型查詢，最後一次直接回 413。

舊 §1 明定運維輸出刪除被拒絕的未知鍵，即使很短也一樣。用 `WireRuntimeParams` 產生校驗失敗，`safe_exception_summary` 和 `config_error_from_validation` 都仍出現 `optinos` 和 `api_key`，33 字元的長鍵則變成 `[redacted-key]`，測試值未出現。依 `runtime/redaction.py:138–159,201–254,285–309,331–477` 分開記錄規則和已知限制，同步補入 IC.3。保留第 142 行禁止日誌換行的義務。建議釐清呼叫者與維運端的共用過濾器如何依輸出位置區分，並讓校驗消息遵守相同長度與換行限制。

## 第一次轉錄從全新的環境開始

原 `installation.md:7–54` 和 `quickstart.md:7–79` 讓讀者先裝兩個來源的套件、再用大模型試跑，沒有分開安裝、下載和載入。入門改用一行安裝外掛。外掛 `e54f0d5` 的 `pyproject.toml:41–47` 讓 pip 自動取得所需核心，`src/std_faster_whisper/engine.py:551–574` 可直接交付路徑，所以首次轉錄不需要另外安裝音訊解碼套件。依本庫 `pyproject.toml:7,42–58,110–145` 和 `src/standard_asr/audio/loader.py:515–580,1388–1427`，把選裝功能、不同環境和依賴衝突放在安裝頁。移除時間保證。即時字幕改連專頁，保留舊錨點。原用語讓人誤以為只換模型鍵就一定成功，改成明示裝置、音訊與權重等前提。

- 在乾淨的 Python 3.12 虛擬環境，只裝上述外掛，得到七個模型。核心未安裝 `soundfile`、SciPy 或 FastAPI。另測加入兩個 extra，`pip check`、`compliance entrypoints`、`doctor` 成功。另一個全新的 uv 專案透過 `uv add` 也找到七個模型。獨立安裝 PyPI 的 `0.1.1`，確認 `--help` 沒有 `status` 和 `pull`。Debian 的系統 Python 3.13 缺少 `ensurepip`，安裝頁增列處置。沒有改動系統環境。
- 直接擷取教學指令和 Python。無權重且禁下載時，CLI 退出 2，Python 拋出 `ArtifactUnavailableError`。換成先前的本機語音外掛，在新建的 Python 3.13 環境僅用核心和外掛，兩者皆辨識出「go forward ten meters」，並收到 `audio_conversion`。只替換模型鍵，保留 `device="cpu"`。不把這次結果算為 Whisper 推理成功。Windows 的啟用指令未上機測試。
- `tests/test_docs_apps.py` 用測試入口點執行入門程式，從真正的 WAV 檔案檢查樣本數、設定與診斷，不需要連網或下載模型。全套測試 2,921 項，行與分支 100%。建站通過。另修正 `tests/test_docs_cli.py` 的註解，說清楚子命令與其他帶選項的參數如何區分。

## 下載失敗後保留報告

原 `app-developers/discover-and-use.md:36–63` 的程式捕捉取得錯誤後只替換區域變數，沒有顯示新動作或傳回失敗。原 `reference/artifacts.md:7–117` 混合操作指南和資料結構。依 AR.2–9、`runtime/interface.py:853–935,1326–1652`、`contract/artifacts.py:101–411` 和 `contract/exceptions.py:355–451`，把從狀態判斷是否提供下載、合併操作指示、回呼執行緒、準備離線及重新整理放到 `app-developers/model-files.md`。類型、狀態、就緒判斷和阻礙留在參考頁。使用者刪除快取後引擎仍可能重新下載。下載開關管的是網路取得工件，不能據此判斷是否會把語音送往遠端。

從 Markdown 擷取範例，實跑一般成功、必需項受阻但其他項成功、只有阻礙、選用項未就緒、不支援、禁止下載、嘗試後仍未就緒、回呼失敗、原生錯誤和未知狀態十種情況。另測四組進度計數，含未知總量和零總量。用實際外掛重現 `downloads_disabled`。新增測試證實同一項動作同時跟著例外和需求傳入時只顯示一次，程式仍把原例外傳回。相關測試 146 項通過。

## 錄音輸入的實際可用範圍

原 `discover-and-use.md:64–77` 標題表示可以隨意給音訊，程式卻沒有定義 `samples`、沒有檢查引擎是否能用網址。按 AI R1–10、`audio/input.py:257–317`、`audio/negotiation.py:326–391` 和 `audio/loader.py:1227–1302,1352–1410` 分開檔案、上傳、波形、裸 PCM 和遠端資源。協商只選路徑。實際支援的容器與存取權仍由解碼器和引擎決定。遠端範例只判斷能力，沒有對外傳送語音。

本機語音外掛分別讀取路徑、編碼位元組、Base64、由解碼器得到的陣列、由裸 PCM 還原的陣列。五者都得出「go forward ten meters」，只在需要解碼的三種路徑收到 `audio_conversion`。新增測試比對原始編碼、波形、首兩個帶正負號的樣本、取樣率與遠端輸入不支援的判斷。音訊和文件測試共 478 項通過。

## 先選模型，逐次指定選項，最後解讀結果

原 `discover-and-use.md:9–35,78–115` 先建立 `faster-whisper/large-v3`，再把說話人分離、詞級時間戳和提示一起交給它。實查 `std-faster-whisper` 在 `e54f0d5` 的 `_metadata.py:109–129`，支援時間戳與兩種提示，未宣告說話人分離。依 `plugins/discovery.py:526–587,607–688,769–846,895–1006`，在列表、載入類別、相容性檢查、設定表單和建立實例之間加上明確分界。按 C §3、LANG R2–4 和 RT R2–3，另頁示範如何判斷是否能要求每種功能。只看時間戳的支援旗標無法確認詞級粒度。只在宣告上看到語言也不能直接要求覆寫。

- 用同一個 WAV 和選用指南的函式切換兩個本機引擎，都得到「go forward ten meters」。用實際 `faster-whisper/tiny` 在禁下載下分別檢查嚴格與寬鬆模式，測試詞級、上下文、候選清單、語言細分、說話人分離、正確及錯用的專用參數。依 `runtime/interface.py:1189–1206,1747–1761`，狀態查詢一律採寬鬆策略，嚴格轉錄則在載入前拒絕說話人分離。真正載入時仍受權重限制。
- 原第 116–215 行複製結果類別，再混用不同的檔案示範欄位。改為兩人短對話，讓讀者能看到標點、前導空白和說話人繼承的效果。按 TR.1–6 和 `renderers.py:383–441` 區分缺段、空段、時間缺測、量化後零長度與三種策略。未計算出字幕時不能先截斷原檔。實際將輸出的 WebVTT 載入 Chromium，讀得兩條，分別為 0 至 0.5 秒、0.7 至 1 秒，說話人 A 與 B，文字分別為「Ready?」「Yes.」。檔案測試同時檢查不顯示人名的 SRT。範例、結果、語言、能力、註冊和介面測試共 660 項通過。
- 原第 216 行以後的短例沒有設定麥克風，也沒有處理替換段的插入位置。移除這個片段，讓原有連結直達完整的串流教學。

## 由症狀定位失敗

原 `app-developers/errors.md:7–129` 重複列樹與大表，忽略多重繼承，兩段示例欠缺匯入，一段 `except` 不能單獨執行。依 `contract/exceptions.py:25–78,111–233,355–659`、`plugins/discovery.py:783–802` 和 `runtime/interface.py:2480–2506`，改由讀者看到的現象出發。設定、請求、下載、解碼、引擎執行與事件各有處置。保留所有公開錯誤名稱與父子關係，完整定義以參考頁為準。同步說明錯誤與各種診斷，避免用比對英文消息或一律重試來處理。

實測十個失敗，包含兩種參數建構錯誤、同時給串流的兩種輸入、傳入錯誤型別、未知模型、設定錯字與零毫秒字幕。`ConfigError` 的 `param` 可為 `None`，此時不一定缺少 `details`。`SubtitleRenderingError.total` 只計有可見文字的段，例外類別原說明寫所有段，應以 TR.6 及 `renderers.py:393–420` 修正說明。`audio/negotiation.py:58–70` 把網址放在 `UnsafeAudioUrlError` 中，用虛構權杖確認字串包含該值。新增具體日誌提醒，未改變現有過濾政策。另在本機辨識引擎上執行兩段範例，嚴格拒絕，寬鬆回傳診斷。新測試從公開匯出反查例外覆蓋，相關測試共 666 項通過。

## 送出音訊、修訂字幕、結束會話

原 `app-developers/streaming.md:7–249` 說支援三十多種引擎，沒有可驗證的名單。大部分範例省略音源和完整讀取迴圈。移除數量宣稱，按使用次序分成三頁。原址保留從 WAV 讀取裸樣本、邊送邊讀和儲存結果。新頁分別回答「這段字何時還會變？」和「哪一邊應該先停止？」。所有舊節名均有去向，包含較早的 `stability-guarantees`。

- 依 ST §3–6、`runtime/streaming.py:847–918,1091–1276,2922–3088,3517–3598` 與 TR.2，在即時顯示呼叫 `reduce_event`。到 `done` 時改用仍有效的定稿段，避免留下沒有定稿的 `partial`。每次會話獨立記錄音訊遺失，成功終止不會消除缺口。修正舊第 120–148 行的提早處理程式。以前若 `closed` 改寫為空字串，會取消工作卻留下舊前綴。新測試驗證清除記錄。字素邊界的跨語言個案見 ST §4.2，指南保留泰文例子及不同平台的處理方式。
- 實際從 48 kHz 雙聲道 MP3 依教學轉換，得到 16 kHz 單聲道 PCM，44,580 個樣本。用本機辨識外掛替換腳本的建立引擎那一行，讀取原 WAV。最後一個暫時結果是「go forward ten meters」，定稿為「go forward ten years」，與批量結果不同。這一段只證明修訂確實發生，不能從中推論辨識品質。測試引擎另製造中段替換、末尾未定稿及重連遺失。八個事件的練習逐行核對七次顯示，並用 `check_event_sequence` 和 `StreamReducer` 驗證定稿。
- 整段輸入、手動送入和同步介面三次實際串流都得到「go forward ten years」。另測手動輸入 1,500 塊、來源拋錯、三種逾時，以及仍等待來源時收到正常和錯誤終態，兩者都能取消發送。手動程式用了 Python 3.11 的 `TaskGroup`，明列版本條件，其他範例不需要它。全部 2,930 項測試、行與分支覆蓋率 100%。網站建置和連結檢查通過。
- 外掛差異待議：在 `std-faster-whisper` 的 `e54f0d5`，`_metadata.py:75–88` 同時接受路徑、檔案位元組和陣列，`engine.py:594–623` 的整段串流卻假設一定拿到陣列。分別傳路徑與 WAV 位元組，開啟前就收到 `TranscriptionError`。改用陣列或增量 PCM 才抵達模型載入，在禁下載時收到終態 `artifact_unavailable`。依 AI R3，傳入路徑時優先保留路徑是正確行為。把差異和可用的替代輸入寫在整段串流操作旁，建議外掛作者補齊解碼或精確表達分模式輸入。

## 從命令列與網路用戶端完成轉錄

原本主要路徑只有安裝、規格和散在外掛登錄頁中的命令。新增 `tools/` 三篇操作指南，與 CLI、HTTP、WebSocket 規格分開。依 `toolchain/cli.py:2121–2298` 與 `toolchain/server.py:314–379,438–740,1241–1520` 說明 CLI 回傳結果本身、HTTP 使用 `result` 欄位，以及 WebSocket 只有事件和診斷。設定、選項和操作員的責任也分開。以實際外掛驗證 `STANDARD_ASR_FASTER_WHISPER__DEVICE=cpu` 由建立時讀取。沒有發送憑據或對外開放伺服器。

- 從 Markdown 擷取命令與 Python，在真實外掛驗證發現、宣告、檔案狀態、禁下載及程序退出碼。只換模型鍵後，本機語音引擎的 CLI、Bash 與 Python 呼叫、curl 表單和 JSON 上傳都讀回「go forward ten meters」。該本機引擎不提供分段時間，時間戳命令使用測試引擎跑成功路徑。
- 實際執行兩個版本的 WebSocket 用戶端，Python 3.12 的 `websockets==12.0` 和 Python 3.13 的 `17.4`。各跑有無初始診斷、找不到模型、不支援串流、設定無效五條真實連線。另各重播四種情境，涵蓋替換、未定稿刪除、音訊遺失、沒有終態就關閉、終態後的診斷、伺服器與引擎兩種錯誤。實際 WAV 有 `LIST` 區段，音訊從第 78 個位元組偏移開始。驗證時改用原始 `goforward.raw` 核對所有 89,160 個位元組，指南補上不能直接略過 44 位元組的理由。
- 回歸測試執行命令、檢查 HTTP 本文與回應型別、讀取 WebSocket 傳出的取樣和最後一則診斷。相關測試共 388 項通過，建置與連結檢查通過。

## 從空目錄建立第一個外掛

原 `engine-authors/adapt-an-asr-system.md:27–91` 呼叫沒有定義的 `my_model_infer`。`tests/test_docs_samples.py` 在測試前塞入實作，掩蓋了讀者複製原文會遇到的 `NameError`。新教學只要 `pyproject.toml` 和 `my_engine.py`。刻意用固定字串隔離封裝問題，每次呼叫都回報 `example_fixed_text` 警告，不能把它當成辨識結果。對照 IC.2、IC.4、IC.6、IC.9 和 AR.1，明訂協議版本、註冊名稱、讀取設定與不必另行取得工件的前提。第一頁只在無別名與無憑據的設定下合併環境值，讓直接呼叫建構函式仍能測得原本要求的 Pydantic `ValidationError`。另頁說明正式外掛的 `from_env`。

- 從文件取出兩個檔案，在乾淨的 Python 3.12.14 和 3.13 環境用 pip 安裝 Git 的核心與本機套件。執行 `list`、`show`、嚴格發現、指定模型的 `compliance run` 和 `pip check`。用 `python -I check_plugin.py` 排除原始目錄後，仍能得到一秒結果和警告。
- 測試不再代寫推理函式。保留語言、未知選項、設定 schema 和固定協議版本斷言，新增警告、時長、環境值優先序及依原文入口點跑應用程式的檢查。
- 在這個最小環境中，`doctor` 可能因為缺少 `packaging` 而回傳 1，不能據此判定套件衝突。對照 `specification/cli.md` 的 `doctor` 與 DEP.5，安裝頁補上報告讀法。在 3.12 加裝 `packaging` 26.4 後，重試回傳 0。

## 批量外掛及結果

舊介接指南第 92–114、122–133、181–197 行把聲道空白、詞列表、音訊與 JSON 編碼放在首個類別之後，且說作者不必處理解碼。依 `audio/conversion.py:245–293`，直接交付的路徑或位元組仍由引擎處理。新 `engine-authors/batch.md` 讓現有辨識器作者可以直接查輸入欄位和輸出責任。對照 TR.1–4 及 RT R7，保留多聲道空白反例，區分沒有字詞和推理失敗，以及核心能補的缺漏和無法發現的錯誤。

- 第二個預設以 PocketSphinx 5.1.1 隨套件提供的英文模型做完整示範。依 AR §2 無須另外下載工件。這個第三方套件只在讀者選用範例時安裝，未加入核心、測試或網站相依。使用上游發行的二進位套件，核對其 BSD 授權及 Python 介面。Linux x86-64 的 Python 3.12 找不到該版 wheel，3.13 有。文件以後者為前提，明示沒有相符 wheel 時應查何處。該版本未附 Python 型別宣告，單獨對讀者檔案跑嚴格 Pyright 會在 `pocketsphinx.Decoder` 回報未知型別。沒有關閉此檢查或在專案加例外。
- 依文件修改第一個專案的兩處 TOML 和附加類別，重新安裝。在禁止模型下載時跑過兩個預設、嚴格發現、合規、`pip check` 與 JSON 輸出。上面的測試檔得到 `go forward ten meters`，時長 2.78625 秒，只有音訊轉換提示。單元測試另以可控制的解碼器核對傳入的 PCM、聲道與語言拒絕、無詞、保留失敗原因等分支。

## 外掛設定、憑據和請求參數

原介接指南第 115–121、160–180 行混用應用能傳的參數與引擎固定設定，並稱設定可以寫出再還原。`runtime/config.py:1588–1677` 與 `tests/test_config.py:724–739` 顯示 `public_dump()` 的非空憑據會換成遮罩。重新驗證公開字典會把遮罩當成新密鑰，原值無法還原。一般 Python `model_dump()` 還可能傳出能取回原值的 `SecretStr` 物件。依 IC.3、IC.4、IC.7，改用明示的公開輸出、再輸入前移除憑據鍵並從環境補足，分開教學與程序內使用。原 `public_dump` 的 docstring 還把 `SerializeAsAny` 列為可能通過的例子，與類別定義時的檢查不合，列入 API 校訂。

獨立的設定範例以虛構值和指定的 `environ` 執行，驗證優先序、結構化環境值、憑據遮罩與重新取得、缺值和錯值。引擎專用參數範例驗證相同欄位的另一個類別仍會遭拒（RT R3）。Pyright 及設定、參數檢查、教材測試共 223 項通過。

## 檢查工件與實際取得

原介接指南第 24–25 行與 `reference/artifacts.md` 只列出鉤子。AR.2–9 與 `runtime/interface.py:1326–1630` 將檢查、選擇目標、執行與事後驗證分開。增加離線練習，讓作者判斷哪個步驟由引擎負責。只用獨立暫存目錄的五位元組檔案，不需真的下載權重，也不把測試目錄當成快取規範。

在 Python 3.13 用已安裝的最小外掛、`STANDARD_ASR_ALLOW_DOWNLOAD=0` 和 `python -I` 核對唯讀檢查、取得後再次查驗、無工作不發進度。另測損毀、遺失、推理拒絕、進度回呼失敗仍可拿到成功報告，在 Linux 以八條執行緒重做十輪併行取得。測的是固定內容與同一檔案系統上的替換，不能據此保證第三方快取鎖。嚴格型別及 157 項工件與教材測試通過。

## 串流引擎與事件

舊介接指南第 134–159、198–283 行把建立會話、傳輸、逐段事件和測試合成一份職責清單。改為可逐步完成的 `engine-authors/streaming.md`，另在 `events.md` 用完整事件序列說明何時可修改文字、怎樣換段、重連後的缺口及錯誤。違規對照表集中於 ST §4–6、9，保留英文的常見症狀與對應診斷。舊文同時說「錯誤事件只供致命錯誤」與「用可恢復的 content_lost」，前者違反 ST §6.2–3。明寫可恢復錯誤、警告和終態各自對本次會話的影響。舊文只說緩衝有上限，改為區分輸入佇列與保證交付的事件，參見上面的慢速消費者案例。

- 依 `runtime/interface.py:2402–2535`，`streaming_output` 在現行 Python 中同時讓呼叫者傳入整段音訊。示範在 `_open` 把已準備好的完整錄音分塊，增量模式則由應用餵入。兩者從同一個 `audio_chunks()` 讀取。保留「輸出增量」與「接受整段輸入」之間的設計問題供討論。
- 從文章追加第三個入口點及兩種輸入程式。在 Linux 3.13 以 `python -I`、停用下載、同一份錄音測試。兩種串流輸入最後的暫稿皆為 `go forward ten meters`，定稿卻是 `go forward ten years`。原生解碼器的增量模式可與整句辨識不同。文件用這次觀察說明定稿不保證正確，不將某個字串寫成每次執行都該出現的結果。
- 範例測試用相同發行套件中繼資料驗證兩個預設，否則沒有套件身分時 `plugins/discovery.py:1009–1029` 會把不同目標當成不同來源。另測不完整 PCM 的終態錯誤、`supersede` 後逆序到達與缺少終態。兩個輸入腳本均檢查會話與結果各自的診斷。串流與文件相關子集共 391 項通過。

### 零長度音訊的第二輪檢查

用 `--include-bridge` 讓已安裝的外掛建立會話並立即結束輸入，合規通過，但原生解碼器在 stderr 報告找不到第一幀。直接測空陣列又觸發 PocketSphinx 的 `IndexError`。`audio/input.py:126` 允許空陣列，`compliance.py:4059` 關心的是能否結束會話，不能保證辨識器沒有抱怨。範例改為批量收到零筆取樣就給空文字、時長零；串流等到第一個非空塊才啟動解碼器。重新打包安裝後檢查空輸入、真實辨識、同步介面和 stderr，原生錯誤不再出現。

## 註冊與合規

原 `plugin-entry-points.md:13–40` 建議引擎 ID 與發行名稱相同，範例卻不相同。核對 IC.2、`contract/identifiers.py:25–26`、`plugins/discovery.py:94–150,917–1003`、`compliance.py:1039` 和第一方外掛。路由使用規範化過的引擎 ID，發行名稱可以不同。宣告時必須寫斜線，只有預設模型的查詢可省略。這些既有規則原先只在指南、實作與測試，集中寫入 IC.2，未改變接受範圍。

原第 116–231 行的特定版本 CLI 輸出改為可執行命令與讀法。第 232–335 行用了省略號當錄音和事件，改成 `engine-authors/compliance.md` 用真實模型執行。合規報告無錯誤可能包含跳過項目，合法的終態錯誤也可能通過事件序列檢查。程式另查 `done`，並提醒比對錄音。保留 CLI 顯示的原始指南路徑及兩個 Python 檢查入口。

從第一個類別改為有具體回傳註解的工廠，和兩個具名類別打入同一個 wheel。在另一個乾淨環境安裝，重跑讀取宣告、實例、檔案、錄音、`--include-bridge`、`check_transcription_result`、`check_event_sequence` 和 `pip check`。完整測試 2,944 項、行與分支 100%，`prek run --all-files` 通過。站點 53 頁通過 lint、格式、API 產生、型別、建置、投影檢查與離線連結檢查。瀏覽器逐一測試當時 156 個已遷移錨點和關閉 JavaScript 的備援。

## 參考頁能不能取代翻原始碼

原本的 `docs/site/scripts/dump_api.py` 只走類別直接宣告的成員，並排除所有單底線方法。引擎作者看不到 `EngineBase` 的四個實作方法和 `TranscriptionSession` 的三個方法。應用開發者也無法從 `DiarizationCapability` 確認 `supported` 的型別與預設值。依據是 `runtime/interface.py` 的 `_artifact_requirements`、`_acquire_artifacts`、`_transcribe`、`_start_transcription`，`runtime/streaming.py` 的 `_open`、`_produce`、`_close`，以及 `contract/capabilities.py` 的 `_FlagLikeNode`。以下 Python 模組路徑都相對於 `src/standard_asr/`。

我讓產生器只公開這七個供外掛實作的底線方法，按 Python 的方法解析順序合併欄位與繼承的建構式。欄位區分必填、預設為 `None` 和屬性。像 `StreamDeadlines.done_timeout` 同時列出來源常數和實際秒數。`secret_field` 的預設值取自函式宣告。產生器只解析原始碼，不執行預設工廠。另以獨立測試匯入實際類別，核對 `model_fields` 的欄位集合、必填條件與預設值。首次掃描全部模組涵蓋 49 個模型、207 欄。沒有修改任何模型。

舊欄位表的名稱和型別不能折行。手機上要把其他兩欄捲出畫面才能讀說明。改用逐欄定義清單，點連結時一併顯示所屬類別。方法標題保留類別，簽名改用已繫結的方法名，避免產生 `def Class.method(...)` 這種無效的 Python 寫法。`tests/test_dump_api.py` 與網站匯出檢查涵蓋這些介面及其搜尋位置。

## 一份定義，保留不同的匯入方式

舊 `reference/index.md` 和 `reference/engine.md` 依各自的 `__all__` 複製完整定義，合計 201 筆。這讓 `TranscriptionResult.text` 在好幾頁搜尋得到，卻沒告訴讀者哪個位置可長期引用。兩個匯入路徑都要保留，使用者也可以直接查底層模組。

產生器依 `MODULE_PAGES` 順序選定一份定義。其他入口改按目的頁分組列名並連過去。搜尋、網頁與 Markdown 共用同一個目標。相關模組可透過 `api_module` 陣列合併成一頁，各自保留可供查詢的模組位置。舊的類別、方法和欄位書籤由產生器建立轉往新位置的連結。使用者停用 JavaScript 時仍有實體連結可以按。

第一次合併後，原來 1,213 個符號依然都能查到，重複刊出的定義少了 111 個。對照 `4a70a91` 匯出的 1,200 個內容錨點，632 個原位保留，568 個有新去向。用瀏覽器測試四個匯入路徑的搜尋與新舊書籤，在有和沒有 JavaScript 的情況下都能找到。後續新增模組會改變原位與轉移的數量。`scripts/check-export.mjs` 會在每次建置檢查所有別名及其成員的靜態連結和搜尋目的地。

## 讀檔、資料 URI 和未完整的 WAV

`audio/input.py` 的 `coerce_audio_input` 和 `audio/loader.py` 的 `decode_audio` 都把字串視為路徑。只有便利函式 `load_audio` 先去除兩端空白，再辨認 `data:` 開頭且含有 `;base64,` 的字串。前綴忽略大小寫，標記必須小寫。這點與裸 Base64 的處理、檔案和記憶體位元組用哪個解碼器、`max_bytes` 預設值都有關。新頁列出選擇方法，也用實際數值比較轉換型別與正規化。`max_bytes` 限制的是編碼內容，不能當成記憶體保證。`_guard_wav_nframes`、`_enforce_soundfile_info_ceiling` 和 `_load_with_ffmpeg` 檢查的是不同階段的大小。

原本 `audio/loader.py:515–583` 的 `_read_wav_stdlib` 沒有攔截 `wave.open` 拋出的 `EOFError`，讀完也沒有比對宣告的音框數。以 Python 3.12.14 無音訊額外套件、3.13.5 含額外套件驗證兩種路徑，另透過第一個教學外掛呼叫 `transcribe`。空檔和只含 `RIFF` 的檔案都漏出 `EOFError`。把一秒的 16 kHz 單聲道 16 位元 WAV 刪去後半秒資料、保留原檔頭，外掛成功收到 0.5 秒，只有一般的轉換與示範診斷。疑難排解現在建議比對已知長度。值得優先討論是否把殘缺檔頭統一轉成 `AudioProcessingError`，以及明確拒絕短讀或要求診斷。此次不改解碼邏輯。

## 公開常數與診斷碼

原產生器只讀 docstring，忽略常數上方的 `#:` 註解。這會把 `DEFAULT_EVENT_BUFFER_CAPACITY` 和許多診斷碼列成孤立數值，有的註解本身也高估了限制。新增靜態解析，只取緊鄰模組屬性的 `#:` 行，原有的屬性 docstring 優先。每個常數保留自己的錨點和搜尋入口，主目錄把它們收在同一節。逐一核對 17 份原始檔裡的解釋和數值，沒有改值。掃描 30 個實作模組的 298 筆成員（包括一筆跨模組重複匯出），沒有缺少說明的名稱。新增測試會檢查產生器涵蓋的名稱。

`runtime/streaming.py` 的 `_LifecycleGuard._record` 把最後一格保留給統計。設定容量為一，連送三次相同違規，清單長度一直是一，統計依次為一、二、三。`DIAG_SUPERSEDE_NONCONTIGUOUS` 在模組中有定義，且 `supersede_noncontiguous_old_ids` 是 [ST §5](../content/specification/streaming-segments.md#st-5) 診斷碼。它是本模組唯一沒有列在 `__all__` 的 `DIAG_*`，故只在參考頁說明落差。是否也要公開該名稱，留給 API 維護者決定。

## 取樣率與 WAV 輸出

舊 `audio/resampling.py` 將 `"fallback"` 解釋為實際執行內建方法。直接傳入相同取樣率時，`resample_with_backend` 沒有重採樣，仍會回傳這個字串。另一項行為差異是輸出長度。以 48 kHz 的雙聲道四個音框轉成 16 kHz，SciPy 得到兩個音框，內建方法得到一個。這會影響分段處理後的長度，故加上對齊提醒。是否統一取整規則與新增「未轉換」標記，留待討論。

實際比較 `audio/wav.py` 的兩種寫法。`save_wav` 保留兩個聲道、可寫出零音框檔案，`encode_array_to_wav_bytes` 會混成單聲道、拒絕空輸入，且在混音後計算取代的非有限樣本數。一幀中的兩個 NaN 計作一個。兩者都受先前記錄的半精度問題影響。網址、取樣率與時長限制另以 186 種輸入及宣告組合、6 次實際轉換核對。

## 模型索引、工廠與設定查詢

舊 `plugins/discovery.py:67–80` 以 `StandardASR` 為工廠回傳註解，與同檔 `ModelSpec._ensure_engine_class` 拒絕協議類別的檢查矛盾。原 `ModelRegistry.create` 還把建構完成直接說成可推理。這既不能證明檔案齊備，也不代表宣告鍵正確。新參考頁和方法說明分開列出讀套件資訊、匯入、呼叫工廠和合規檢查。

以 Python 3.12 和 3.13 的教學外掛實測。工廠標回協議類別時，讀類別和結構描述拋 `FactoryLoadError`，均未呼叫工廠。`create` 能呼叫並得到合法實例，但 `check_entrypoints` 報 `class_metadata_unreadable`。改成具體類別後兩次查詢仍未建構實例，合規也通過。另把 `my-engine/base` 的類別登錄為 `other/different`，建立成功，實際 `properties.model_id` 仍是 `my-engine/base`。只有建構後的合規檢查報 `properties_key_mismatch`（原 `compliance.py:1039`）。建議討論是否在建立時也拒絕，以免應用程式展示與執行的模型不同。此次未更改檢查或公開介面。

也用合成入口點確認 `keys_by_engine` 直接正規化篩選字串，`spec` 先驗證宣告格式，大寫引擎 ID 的結果不同。相同提供者的重複鍵在嚴格模式仍依 `on_conflict` 處置。不同提供者認領同一引擎 ID 時，即使模型名稱不同，嚴格模式仍會拒絕。新增範例不需要真的安裝假套件。

## 單獨呼叫語言與參數處理函式

原 `contract/language.py:184–207` 承諾沒有可選語言一律回傳 `None`。直接呼叫 `effective_language("DE", None, has_language_axis=False, runtime_override_supported=True)` 得到原字串 `"DE"`。有覆寫值且允許覆寫的分支較早。`EngineBase` 在沒有可選語言時會略過此流程，不能從這個輔助函式推論完整呼叫。參考頁按原有執行順序區分兩者。同樣地，`gate_params` 單獨使用不會處理候選清單。

`is_valid_bcp47` 接受 `"English-UK"`、`"auto"` 和 `"x-LA"`，拒絕 `"English"`。這是格式初篩，無法判斷標籤是否登記。實測 `WireRuntimeParams` 接受 `language="en_US"` 時保留原字串，轉成 `RuntimeParams` 也一樣。正規化在後面的語言處理才發生。送 `provider_params=null` 仍是 `extra_forbidden`。兩個新參考頁以測試固定候選清單和引擎專用參數的例外，沒有調整協議或解析器。

## 設定匯出與兩個 strict

原 `runtime/config.py:1589–1633` 把 `SerializeAsAny` 列為無法在定義時檢查的情況，與同一檔檢查欄位及內層型別的程式、`tests/test_config.py:1838–1891` 相反。改正 API 說明，保留自訂核心 schema 和外掛把憑據複製到一般欄位時的限制。更新舊檢查編號的註解與測試說明，以移除 docstring 的抽象語法樹逐檔比對，程式與斷言相同。

舊 `DownloadConfigMixin` 說最後使用 `~/.cache`，不符合 `runtime/downloads.py:125–141`。改指向實際選路徑的函式，並區分查找與新建目錄。另補驗設定還原、JSON 與環境變數。`{"batch_size":"2","strict":false}` 在一般驗證轉為整數，方法傳 `strict=True` 則報 `int_type`。把 JSON 的 `"2"` 換成數值可在嚴格驗證下取得 `config.strict is False` 的設定。只有後者決定請求處理政策。

## 取樣率、名稱與靜態宣告

原 `contract/properties.py:82–131,558–597` 把最接近值稱作重採樣目標，沒有說清楚一般宣告先用硬性或原生值。依 AI R7.1、R7.2 與 `audio/conversion.py:185–200` 更正。實測直接呼叫 `sample_rate_accepted("any", -1)` 為真，所以補上正值前提。對 `[48000, 16000]` 和 32000 則得到 16000。另以 `engine_id="my_engine"` 確認 `model_id` 保留底線，類別應自行給出和登錄表相同的標準名稱。`protocol_version=" 0.2.0 "` 在宣告中先去空白，與直接把同一字串送到版本解析函式有別。

工件的類別宣告不等於當前可取得或就緒。依 `contract/metadata.py:15–77` 和 AR §3.2 以手動安裝為例，驗證 `applicable=True` 與兩種取得方式均為假可以同時成立。

## 能力文件額外的 supported 欄位

原 C R6 和 `tests/test_capabilities.py:726–743` 都說根物件沒有 `supported`。一般宣告確實如此。另試 `Capabilities.model_validate({"supported": True})` 時，Python 允許該鍵，`to_protocol_dict()` 保留它，但 `supports("supported")` 為假。提示詞的 `constraints` 也能保留同名額外鍵，本身仍不受支援。已知分組及模式的輸出改由計算結果覆蓋，例如 `timestamps.mode="none"` 搭配額外 `supported=True` 仍輸出假。`role` 有容器專屬檢查（同測試檔第 1551 行起），`supported` 沒有對等規則。

依 `contract/capabilities.py` 的 `_get_child`、`_derive_supported` 和 `_to_canonical`，分開寫出規格和現況。另一例是非 `x_*` 的未知欄位若為含 `mode` 的字典，輸出也可能有推算的 `supported`，查詢仍會忽略該路徑。建議另案釐清 C R2 保留未知內容與 C R6 產生衍生欄位的邊界。未改序列化。

## 第二輪實讀發現 API 回傳值被按行切斷

在 360 像素寬的畫面開啟 `Capabilities.can_request`，同一段說明的每一行前面都出現 `bool`。根因是 `docs/site/scripts/dump_api.py` 直接採用 Griffe 的 Google 解析預設。每個齊頭的實體行被當成獨立的回傳值或產出值。句首 `A :class:` 還會把冠詞讀成回傳值名稱，連結遺失。修改解析順序，先處理角色連結，再依來源的單值約定解析 `Returns`、`Yields` 和 `Receives`，保留函式本身的型別。元組也算一個回傳值。程式碼範例仍在分節後才處理縮排。

新增 `tests/test_dump_api.py` 的函式及產生器兩案。檢查這輪 131 個回傳段和 4 個產出段，每段都只有一個值。重新輸出、型別檢查與 23 項產生器測試通過。於桌面和手機驗證說明連續、型別只有一份。

## 手機上的欄位與目錄

在 360 像素寬的 Chromium 從搜尋開啟 `RuntimeParams.prompt`，欄位內容正確，目錄按鈕卻顯示下一個類別 `WireRuntimeParams`。欄位有錨點，沒有單獨加入目錄。當下一個標題也出現在畫面內，Fumadocs 會選它。試過讓行動版按鈕只顯示頁名，但這樣會依賴網站框架的內部結構，最終撤回這項修改。另修正長簽名第一行多縮排、方法名在末尾斷字。處理位置是 `docs/site/app/docs/[[...slug]]/page.tsx`、`app/global.css` 和 `components/api.tsx`。

用 320、360 和 390 像素寬度直接進入方法或欄位，再展開目錄選類別。按鈕可辨識，選單收起後，標題在固定列下方。這是瀏覽器模擬，沒有在實體手機上測試。

## 需求狀態、報告與回呼

舊的 `reference/artifacts.md` 兼談作者和使用者的工作，讀者難以分辨某個選項缺檔和整個模型無法使用。`specification/artifact-lifecycle.md` 的 AR §3.3、AR.6 和 AR.7 分別規定整體就緒值、回呼和錯誤順序。改用可選醫學詞典示範 `ready` 與 `can_acquire_now=True` 同時成立，並說明回呼失敗後要先看最後的報告。同步補上 `contract/artifacts.py` 的說明和參考頁所有公開型別。

核對 `ArtifactReport._readiness_matches_requirements`、`from_requirements` 及 `tests/test_artifacts.py`。實測直接傳入 `applicable=False, readiness="x_demo_future"` 也可建構。原因是驗證器只比對已知值。規格的推算規則適用於產生報告，轉送端仍須保留未知代碼。這一點沒有改成新的就緒規則。

## 檢查協議與同步呼叫

原本可以從合規報告讀到方法的錯誤，但 `contract.protocol_version` 和 `runtime.protocol_boundary` 沒有參考頁。依 AR.1、IC.11、`tests/test_protocol_version.py` 和 `tests/test_protocol_boundary.py` 補上版本、功能檢查順序，以及同步方法回傳協程時的處理。在 `reference/protocol.md` 執行舊引擎宣告、支援的特性、錯誤回傳值和字串 `"no"`。特別分開 `expected_type=None` 和 `expected_type=type(None)`，後者才能驗證 `prepare()` 是否回傳 `None`。檢查器可能嘗試關閉協程，因此呼叫者應選回報問題或拋例外其中一種做法。未擴大它對任意外掛的安全承諾。

## 交付文字、序列化和字幕

- `contract/results.py:49`（基準）的 `to_json_value` 容易被讀成任意物件的 JSON 驗證器。實際只對 Pydantic 模型呼叫 `model_dump(mode="json")`，其他值原樣傳出。直接交給 `extra` 的數字鍵會失敗。若先把 `{1: "first", "1": "last"}` 放入接受任何鍵的模型，再呼叫這個函式，實測只留下 `{"1": "last"}`。TR.1 要求原始鍵為普通字串。文件補上轉換前的責任，未改公用函式。
- 另測巢狀的非有限值、位元組、集合和元組，結果欄位拒絕。有單獨 UTF-16 代理碼位的字串能通過建構，實測 `model_dump_json()` 會失敗。這和建構後更改內部容器都是保留伺服器編碼錯誤處理的理由。後續可討論協議怎樣描述 Unicode 的範圍。`Segment.no_speech_prob` 只檢查有限數，不能據名稱宣稱會拒絕小於零的值。
- `renderers.py:4` 原稱供應商輸出僅能放在 `extra["provider_formats"]`。TR.6 舉這個鍵為例，沒有保留鍵名。另依 `_cues` 和 `_whole_text_cue` 把空陣列、無分段、只有空白的段和無法量化的時間分開。實測 0.0005 秒全文回退到三秒，開始與結束均捨入一秒的短段則由策略決定。極端但有限的 `1e308` 秒乘千會溢位，Python 會拋 `OverflowError`。未另設上限。
- 參考頁以有段內詞但沒合併列表的結果驗證 TR.4。檢查函式不修改資料，`finalize_result` 傳回有補齊診斷的副本。搭配程式碼測試分別確認段文字保留空白、詞不因繼承說話人而改值、空段不增加字幕例外的 `total`。

## 例外的實際範圍

- `contract/exceptions.py:484`（基準）的 `UnsupportedFeatureError` 只提嚴格模式。`runtime/interface.py:2404` 在處理標準選項前就檢查串流模式，兩種策略都能拋。`TranscriptionError`（原第 191 行）也涵蓋 `_start_transcription` 內未包裝的驗證錯誤（`interface.py:2489`）。其他原生錯誤要由外掛包裝，不能承諾核心攔截全部。對照 RT R7、AR.8 和啟動會話測試。
- `StreamClosedError`（原第 596 行）還包括未進入同步橋就讀取、橋已關閉等情況。`InvalidSessionUseError`（原第 612 行）也可能在讀完後再次取迭代器時發生，不能從類型推斷會話仍在執行。依 `runtime/streaming.py:3271,3693,3916` 說明先後順序。字幕例外 `total`（原第 580 行附近）依 TR.6 和 `renderers._cues` 改為有可見文字的段數。
- 以 `BaseConfig.from_env` 檢查省略的可用環境變數供應欄位、無效字串和整數。前兩者都沒有單一 `param`，用 `details` 看欄位。補上巢狀欄位缺值仍是設定無效，依據 `runtime/config.py:1456`。確認所有 23 個例外都可從主套件匯入。

## 一個 Python 模組如何分成幾頁

`runtime.streaming` 的 40 個公開名稱原本擠在同一篇。使用者查 `supersede` 和驅動會話是兩個不同的問題。`docs/site/lib/api.ts` 原本要求模組和頁面一一對應，改讓一個主頁收錄未指定的成員，其他頁可依 `api_members` 取走完整的函式或類別，重複或找不到的名稱會使建置失敗。這項選擇保留單一 Python 定義，新增成員也不會因為沒列在選取清單而消失。

在 `reference/events.md` 重播最後一個片段只有 `partial` 的例子。重新匯出，比對基準的 1,200 個內容錨點，全數留有可達目標。Chromium 360 像素分別測試 JavaScript 開關、舊模組的欄位、函式與方法書籤。開啟時自動換頁保留查詢字串，關閉時有可點選的連結。以三種匯入路徑搜尋，確認到達同一個定義。全站 Markdown 只有一份 `TranscriptionEvent.supersede` 標題。`check-export.mjs` 新增移動成員與原書籤檢查。

## 結構型別、引擎契約和呼叫順序

基準 `runtime/interface.py:98` 說只要物件有成員就合規。實測替身的每個方法都回傳字串，仍能通過 `isinstance(..., StandardASR)`。只要 `properties` 和宣告版本正確，`require_engine_protocol` 也能通過。依 AR.1 和合規檢查，拆成 `reference/interface.md` 給應用程式、`reference/engine-base.md` 給作者，各自說明應用程式與引擎的義務。

- 實測教材的批量外掛 `my-engine/base`。推薦格式為單聲道、16 kHz 的 `pcm_s16le`，`streaming_input` 仍為 `False`。嚴格與盡力處理都拒絕增量會話。兩種設定的工件檢查都略過不支援的提示詞並附診斷，嚴格設定在批量轉寫才拒絕它。依 ST §3、AR.2、`runtime/interface.py` 的模式檢查和 `tests/test_docs_apps.py`，將這兩種「有值仍不能直接使用」的情況寫入例子。
- 使用等待訊號才結束的 `_transcribe` 替身。取消 `transcribe_async` 的等待後收到 `CancelledError`，工作執行緒仍然在跑，釋放訊號後才完成。依 `asyncio.to_thread` 實作，補上重試與資源競爭的風險，未承諾取消底層服務請求。這是 `EngineBase` 的行為，其他實作可能不同。
- `EngineBase.start_transcription` 建立會話時若外掛覆寫了保留欄位，`_ensure_reserved_attrs_checked` 拋出 `TypeError`。這和回傳類別錯誤時的 `EngineContractError` 要分開處理。另核對初始診斷、有效能力、明確設的期限覆寫順序，以及 `finalize_result` 只處理文字一致性和缺失詞列表，單獨呼叫不補說話人。

## 查參數能否省略和省略後的值

`runtime/streaming.py:2417–2424` 的會話建構式引用多個常數。原本讀者得循著名稱找數值，手機自動換行又難以分辨哪裡開始下一個參數。另一個問題是 Griffe 替 `**kwargs` 補的空字典在參數說明看起來像真有預設值。

讓簽名、搜尋和 Markdown 顯示同一模組裡可以靜態讀出的常數值，參數說明也保留常數名。只循名稱、讀 Python 字面值，或相乘定義容量的正整數。遇到匯入或呼叫保留原式，文件產生時不執行它。兩處都排除可變參數的假預設值。簽名換行時多縮排兩格，讓一個參數的末尾與下一個開頭容易辨識。

在完整模組清單初查 209 個可呼叫物件，涵蓋 403 個參數及 170 個預設值。以 `inspect.signature` 自動核對已收錄的名稱、參數種類、是否可省略及展開後的值。另查 320、360 與 900 像素的六組方法和建構式，包括最長的會話建構式。

## 事件能通過哪一種檢查

原 `runtime/streaming.py:828–848` 說不合規事件直接交給 `reduce_event` 就會拋錯，`:1002–1031` 也容易讓人把獨立的 `StreamReducer` 當成驗證器。依 ST §4–5、`_LifecycleGuard`、兩種歸約的狀態和 `tests/test_streaming.py`，明確分開建構單筆事件、會話檢查、顯示、重建逐字稿和合規重播。在 `reference/events.md` 留下可重現的截斷錄製案例。

- 先用合法事件驗證結果。撤回帶語言的段之後，段消失，最近一次偵測到的語言還在。普通定稿有時間、詞和說話人，最後的 `closed` 只帶文字時，前三者都會消失並增加時間不足的診斷。這是整筆替換。已提醒作者重送要保留的欄位。
- 以不存在的段作替換，字幕函式拋出 `ValueError`，逐字稿記 `supersede_unknown_old_id`。讓已撤回的段重新出現，字幕函式再度顯示，逐字稿忽略並記 `lifecycle_after_terminal`。對已關閉的段做純刪除，或在 `done` 後發新的定稿，兩者都能接受。保留這些工具原本的分工，建議先對原始事件做合規檢查。
- 事件建構能接受切在字母與重音之間的前綴。`validate_stable_text` 會拒絕，卻接受泰文字母和 U+0E33 之間、CR 和 LF 之間的切點。以 `tests/test_streaming.py:88` 起的案例和共用的 `tests/fixtures/streaming/stable_text.json` 核對。保留 Unicode 版本、兩側連接符及已知漏判範圍，沒有降低協議要求。
- 建構時亦可接受 `gap_start=10, gap_end=5` 的進度通知，以及 `finality="closed"` 的部分結果。後者不會變成定稿。先寫清欄位適用條件，將是否增加型別相依的欄位校驗留作協議討論。

## 讀取音訊、時限和提早離開

基準 `runtime/streaming.py:2429–2437` 把 `done_timeout` 寫成送完音訊後的固定上限，`:2474–2484` 則說緩衝容量都得大於零。依 ST §6、`_iterate`、`audio_chunks` 和實際佇列，重新寫計時、緩衝、錯誤和資源管理。測試 462 項涵蓋應用、引擎、參考頁、規格和會話，另做以下對照。

- 同一個測試引擎在輸入結束後每隔 8 毫秒發進度，共十次。僅設 40 毫秒不活動限制時正常完成，另設 25 毫秒無內容限制時收到 `stream_stalled`，改設整場 50 毫秒時收到 `session_timeout`。使用有限正數或明確的 `None`。`StreamDeadlines` 會接受正無窮，直接建構會話甚至接受 `NaN`，建議日後統一。歷史長度零合法，表示不留最近的音訊。
- 對 `feed([a, b])` 傳入的同一份列表追加 `c`，引擎收到三塊，重播只有兩塊。原因在 `feed` 為重播轉成元組，卻把原清單交給 `_drain_source`。單塊 `bytearray` 在呼叫時就複製，後續修改不會傳入。列表、元組、迭代器和單塊輸入也測了超過歷史容量時能重播哪些內容。操作指南、規格的 Python 實作說明和 API 都提醒呼叫後勿修改。後續可討論兩者是否應共用一份快照。
- 使用不取音訊的引擎和容量一的佇列。在終態前離開 `async with`，另一個工作仍卡在 `send_audio`。`__aexit__` 只取消生產者和託管來源。手動來源應由應用取消並等候結束，範例採用 `TaskGroup`。另測 `_open` 失敗時沒有呼叫 `_close`，已提醒引擎作者自行回收部分取得的資源。
- 容量一的事件佇列仍收到三個定稿和 `done`。尚未開始取事件即可讀到完整三段結果。兩個診斷位置只保留第一個獨立項目和按代碼彙總的第二項，使用不同代碼仍會增加彙總大小。關閉後撤回同一段，預設略過並記診斷，嚴格模式改送 `engine_error`。把這些限制寫在選項及相應方法，各自交代由誰負責。

## 同步讀取和關閉時限

將 `SyncSession` 從原會話參考移到 `reference/sync.md`。原 `runtime/streaming.py:3582–3596,3750–3782` 的說明容易讓人以為所有操作都限時、離開必定停好執行緒。依 ST §6.5 與實作，把等待事件、提交操作與引擎自己的超時分開。原書籤在 360 像素下測試類別、`feed`、`__exit__`，有無 JavaScript 均到達目標。

- 以兩個同步迭代器交錯呼叫 `next`，第一個拿到定稿，第二個拿到 `done`。再讀只有空序列。兩者使用同一個底層迭代器，與重複取得非同步讀取者時拋錯的契約不同。補到操作指南和規格的 Python 實作說明。是否也要立即拒絕第二個同步讀取者有待討論。
- 構造時執行緒已啟動，進入之前讀事件會拋 `StreamClosedError`。設定提交時限 45 毫秒，等待 80 毫秒後仍能收到終態。正常離開後可讀結果和診斷，送音訊、讀事件都會失敗。
- 測試關閉動作超過提交時限且區塊同時發生 `ValueError`，收到警告和原例外。在 `_close` 直接拋出 `TimeoutError`，即使區塊已有例外也會改拋引擎例外，原例外留在 `__context__`。正常退出、合作取消及開啟失敗後都確認 `is_loop_alive()` 為假。不能據此保證阻塞的第三方程式碼一定可以中斷。

## 合規報告何時會通過

原 `compliance.py:333–382` 說入口點名稱有誤會在報告中顯示，原參考頁還建議應用程式啟動時順手呼叫。依 `specification/init-config.md:33`、CLI 規格和驗證路徑，改寫預設發現模式、工廠呼叫與可能產生成本的檢查。將錄製資料和註冊留在 `reference/compliance.md`，將用到引擎實例的檢查放在 `reference/engine-checks.md`。

- 同時給一個有效與一個無效入口點。預設跳過壞名稱並在記錄檔警告，嚴格模式報告 `entrypoint_invalid`，仍會檢查合法的模型。整個註冊表為空則失敗。指定 `names=[]` 或不存在的模型，若註冊表非空且環境規則無問題，報告仍可通過。`check_entrypoints` 只做與實際名稱的交集，不負責解析別名。範例先確認精確鍵值。三種外掛預設值、錯誤鍵及拒絕不支援的串流輸入，都在獨立 wheel 環境執行。
- 在嚴格與盡力兩種設定下，分別測批量和串流引擎。批量引擎沒做串流參數檢查也可通過。若工廠拒絕啟動，提供引擎才能判斷是否為 `sync_bridge_not_applicable`。測試會話立即送出終態錯誤，`check_sync_bridge` 和 `check_event_sequence` 仍都通過。前者檢查結束與清理，後者檢查順序，測試成功辨識仍應確認 `done` 並比對預期文字。
- 用空序列、終態後追加、開放段直接失敗、無效缺口範圍、僅含段時間的事件核對邊界。穩定文字斷言不要求終態，遇到終態立即停止。未定稿的穩定文字到 `done` 才報錯。能力檢查針對游標、詞、標籤等可判斷項目，不檢查所有時間欄位。提醒讀者保留會話修正之前的原始事件。
- 規格和說明都不能保證每個不合規外掛的例外都能轉成報告。測試引擎的 `config` 屬性拋錯時，`check_streaming_param_gating` 會向呼叫者傳出例外。原文「never re-raised」太廣，已分開說明產生會話和讀取設定兩個階段。後續可討論是否把這種屬性錯誤也統一收進報告。

API 產生器已能解析當時收錄的 287 個頂層成員、1,333 個符號下所有明確交叉引用。先前指向私有實作的連結改成相關的公開方法或直接說明。保留原本會攔下新斷鏈的檢查，允許清單已空。

## Python 伺服器和自動產生的 HTTP 文件

原 `toolchain/server.py:388–418` 說任何超大請求都會在剖析內容前拒絕，可以限制最高記憶體使用量。依 `server-safety.md:18–38`、接收中介層和 `tests/test_server.py:3061–3101`，分開宣告長度與讀取時計數，補上解碼、模型記憶體、傳輸層和伺服器各有上限的差別。沒有更動上限、安全機制或錯誤回應。

- 從 `reference/server.md` 直接抽取工廠及命令啟動 Uvicorn。兩個實際安裝的本地引擎出現在清單，`/docs` 和 `/openapi.json` 回應 200。JSON 和 multipart 各以宣告長度及分塊傳輸測試。8,388,608 位元組通過大小檢查到達模型查詢，刻意提供不存在的鍵所以是 404。宣告或實收多一個位元組就得到 413。再用真實語音重跑兩種 HTTP 輸入、WebSocket 及各種失敗情境。CI 另外驗證範例的註冊表和宣告長度檢查。
- 以代碼基準版與修改版各建立空註冊表的 FastAPI 應用，比對除 `description` 外的完整 OpenAPI 3.1 文件，八個路徑、十二個資料模型和欄位均相同。路由說明不再把內部 Google docstring 的 `Args: None` 和私有函式當成操作指示。FastAPI 只自動列出部分回應，請以 HTTP 規格的完整狀態表為準。請求模型可先接受錯誤的選項，端點再用 `WireRuntimeParams` 檢查，補上兩層的區別。
- 實測 Uvicorn 0.54.0，本機連接埠已被占用時，`run` 拋出 `SystemExit`，`standard-asr serve` 退出碼為 3。關閉正常服務則為 0。啟動和關閉紀錄走 stderr，預設存取紀錄卻在 stdout，與 `AGENTS.md` 的輸出規則衝突。測試 `--log-level warning` 可使資訊級別紀錄不顯示，但也會少掉其他資訊。只揭露實作差異，不改輸出規則，日後應評估調整 Uvicorn 的存取紀錄輸出與啟動失敗處理。

## 指令入口與 NumPy 相容性判斷

原 `toolchain/cli.py:523–534,2301–2312` 將 `main` 描述成不會拋例外。以同一處理程序分別呼叫，空參數列回傳 0，`["-h"]` 拋 `SystemExit(0)`，無效旗標和缺少子命令的 `["compliance"]` 都拋 `SystemExit(2)`。補上改變輸出編碼的副作用，以及需要隔離時使用子處理程序的做法。`reference/cli.md` 合併兩個小模組的 Python 用法，命令本身仍查 CLI 規格。

原 DEP.5 要求只在能確定版本交集為空時報衝突。`toolchain/doctor.py` 的一般交集判斷和 1.x、2.x 分類支線不同。實測 Python 3.13.5 配 `packaging 26.3`，在暫存目錄加一份 `std_example-1.0.dist-info`，註冊 `example/base` 並宣告 `Requires-Dist: numpy!=2.*`。指令回傳 1，錯把條件說成 `numpy<2`，還說缺少 wheel。`SpecifierSet(">=2.1,!=2.*").is_unsatisfiable()` 回傳假，`3.0`、`3.1` 都滿足版本條件。這只能證明版本範圍有交集，不代表這些 wheel 確實存在。相同測試改用 `numpy>=3` 卻回傳 0。建議未來判定「只支援 1.x」時檢查整個補集，並在報告版本衝突前確認完整交集。

另測不合法的 `numpy>=not-a-version` 會被忽略並回傳 0，直接參照網址的條件會顯示 `(any)`。缺外掛套件中繼資料時可能只顯示未知名稱，與缺少核心套件資料或 `packaging` 導致 `analysis_unavailable` 不同。保留 DEP.5 原則，把差異明列於「Python 实现的限制」與診斷參考。以無 `packaging` 的隔離外掛環境、受標記條件限制的資料、實際執行 `uv pip check` 和 `python -m pip check` 及 379 項相關測試交叉核對。

## 公開匯入和跨模組預設值

`diagnose` 從 `plugins/discovery.py:52` 匯入預設入口點群組。原來僅解開同一模組的常數，簽名仍要讀者去查 `ENTRYPOINT_GROUP`。將範圍擴到 Griffe 已載入的同一套件中能靜態追查的名稱，不匯入外部套件，不執行函式。新增這個案例和未安裝外部套件的反例。兩個主要入口各有 97、104 個公開名稱；測試匯入每一個，確認它和參考頁指向的是同一個 Python 物件。27 項產生器測試通過。

舊 `engine.py:4–35` 稱所有外掛作者只需要一條匯入路徑，但例外和合規檢查另有匯入位置。更新模組 docstring 和 `reference/{index,engine}.md`，每頁放一個能直接執行的範例。獨立安裝外掛後，從參考頁取出函式，實際讀檔轉出 `go forward ten meters`。另確認 `Capabilities()` 可同時不宣告批次與串流，不能用不支援批次來推斷一定可以串流。

把兩處匯入依定義頁歸類。常數多的群組用原生展開元件，縮短翻查距離。例如查模型檔案時，先看到報告和動作型別，可以再展開 26 個常數。以 Chromium 在 320、360、1,280 像素、有無 JavaScript 分別比對共 201 條匯入連結、鍵盤展開、前往常數。重新比對原站全部 1,200 個正文錨點，347 個直接到達、853 個提供轉向。

## 保留原生導覽與搜尋

在 Fumadocs 16 點搜尋結果，畫面雖捲到欄位，瀏覽器卻不一定套用 CSS 的 `:target`。曾在 `80061aa` 試用導覽監聽器。依使用者要求，撤回監聽器、目錄按鈕的自訂樣式與搜尋排序。現在參考頁正文直接列出類別和欄位的完整名稱，手機和桌面讀到的是同一份文字。舊頁面移動仍由文件自己的書籤對照表處理。

套件 `@fumadocs/base-ui` 17 的 README 指出 `fumadocs-ui` 已採用 Base UI。改為直接安裝 `fumadocs-ui`，移除 `.github/workflows/dependency-review.yml:36–44` 只為舊別名設定的授權檢查豁免。用套件提供的靜態搜尋、頁面載入和 Markdown 字串匯出。沒有修補上游套件。12 月 26 日最新版發佈還不到 24 小時，移除 pnpm 自動加上的等待期例外。先用符合等待期的 17.0.6 和 MDX 16.1.6 校稿，Shiki 依新版要求更新。

在 375、1,280 像素的 Chromium 中搜尋 AI R7.1、LANG R3、ST §4.2、AR.1、IC.6。點選條款標題，十次都到達對應段落。直接按 Enter 可能選到整頁。全文搜尋也不保證同名 Python 欄位一定排第一。原生搜尋會出現兩個 CSS 最佳化警告，指向搜尋結果的 `::highlight`。建置、型別、格式、程式碼檢查和離線連結檢查通過。

## 從外掛作者的發行環境回看教學

舊外掛頁和第一輪改寫都沒把「列出模型」與「wheel 裡真的有程式碼」的差別說透。依 `specification/init-config.md` IC.2、`plugins/discovery.py` 的 `load_factory` 及合規檢查，補上失敗案例、使用者需要的安裝資訊，以及該移除的測試入口。試驗只在本機安裝，沒有對外發佈。

在新的 Python 3.13.5 虛擬環境照抄第一頁兩份檔案。刻意把 `py-modules` 改成空陣列，再執行封裝頁的建置與安裝指令。`pip check` 通過，`standard-asr list` 有模型，在原始碼旁執行 `check_plugin.py` 還能得到 `hello`。`show` 和 `python -I check_plugin.py` 卻找不到模組，合規報 `entrypoint_factory_unloadable`。重裝完整的 wheel，六項檢查都通過。另在乾淨環境移除 `my-engine/base` 登錄，保留 `English` 繼承的 `MyEngine`，只提供兩個真實的語音預設。關閉下載後，批次回傳 `go forward ten meters`，串流回傳 `go forward ten years`，結構檢查都通過。這是作者還要用已知音檔檢查辨識品質的直接理由。

## 讓三種讀者都能從首頁找到下一步

原 `README.md:48–178` 和 `docs/content/index.md:20–28` 省略了實際使用前提。第一頁想說明的「一行換引擎」只有在模式、輸入、設定和需求都相容時才成立。改以會議錄音說明哪些程式碼可以共用，提前交代開發版本、使用者安裝選擇、引擎作者的起點。保留原有的 21 個 GitHub 標題位置，首頁引用的 21 條文件網址都在靜態輸出中找到。README 原有的字幕政策、下載和串流程式碼移交既有工作指南維護。移除在所有網路介面啟動伺服器的預設示範，安全要求仍以 `server-safety.md#access` 為準。

新增 `choose-a-plugin.md` 給使用現成應用程式的人。指出選擇本機或遠端服務對錄音去向的影響，以及在錯的環境安裝時，為什麼應用程式看不到外掛。依 `download-policy.md`，關閉工件下載不能阻止把音訊傳往遠端。

將 README 第一段 Python 與入門範例做逐字核對，連同下一段能力查詢和選外掛頁的三個命令納入測試。以 Python 3.12 實際安裝的 faster-whisper 確認列舉、檢視與檔案狀態。關閉下載、缺少檔案時，裸 `status` 回傳 0，加 `--require-ready` 回傳 1，`pull` 及轉錄回傳 2。另以本機外掛替換模型鍵，命令及 Python 都轉出 `go forward ten meters`。本機建置原始碼壓縮檔和 wheel，兩者都通過 `twine check --strict`。沒有發佈。

## 目標上的落差與採用條件

原 `mission.md` 的一行換引擎、免設定及零複製說法，忽略了裝置、音訊轉換與能力差異。保留共通介面的願景，改以即時翻譯的時機說明為何要統一事件。依 `AGENTS.md` 的規則先修使命，再同步三方利益、權威來源和信任模型。保留優先順序、強制檢查與發佈前相容政策。

比對 `4a70a91:docs/content/goals.md`，15 個子目標逐一保留，並為每項加固定錨點。具體界線如下。

- G.1.1–1.5 以 `runtime/interface.py:85–191` 與音訊、能力、事件規格為準。批次引擎也有串流入口。要查能力，不能查方法是否存在。穩定文字可以先處理，仍要能撤回。
- G.2.1–2.3 見 `specification/cli.md#probe-honesty`。合規探測、CLI、參考伺服器和 doctor 可用。真實辨識認證與可下載的範本未交付。兩檔範例可以自行安裝。
- G.3.1–3.2 入口點清單免匯入外掛。設定結構需要讀取類別。表單、帳號和機密的保管由應用或部署者負責。
- G.4.1–4.3 依 DEP.4、DEP.5，分包不提供自動隔離、轉送或授權保證。公開目錄仍待建置。
- G.5.1–5.2 依 AR.1 和 HTTP §1–2，`/v1` 與 `0.2.x` 已有獨立的版本意義。兩端須對應，網路只接受可傳輸的選項，WebSocket 客戶端自行組合事件。正式 OpenAPI 契約、獨立發行流程及其他語言 SDK 仍需確認或完成。

核對[路線圖 #27](https://github.com/standard-voice/standard_asr/issues/27) 第 23、24、26、27、29、34、36、37 項。應繼續討論合規標章須涵蓋的實機與音檔，以及兩套協議如何同步發行。

## 安裝第二個外掛前後

舊首頁 `app/(home)/page.tsx:21–44` 在程式最後建立第二個實例，沒有再轉錄。後續驗證也發現安裝者要跨三篇作者教學組合可用的本機範例。把作者範例的成品放在 `docs/examples/pocketsphinx/`，只保留 `english` 和 `live`，不註冊回傳固定文字的 `base`。兩個檔案由讀者選擇安裝，不在核心依賴中，也沒有發行此套件。可下載的通用專案範本仍是 G.2.3 的待辦。測試逐項比對範例和教學的宣告、設定與兩種輸入。第三方套件及測試錄音均取自前述上游，未把權重或錄音加入儲存庫。

從 `two-engines.md` 取出程式和命令，在乾淨的 Linux x86-64 CPython 3.13.18 環境以工作區的原始碼代替尚未發佈的遠端版本。只有核心時選單提示安裝外掛。安裝範例後有兩個鍵。`speech.wav` 轉錄出 `go forward ten meters`，分塊辨識最後改成 `go forward ten years`。加入 `std-faster-whisper@e54f0d5` 後同一個 `pick.py` 顯示九個鍵，`faster-whisper/tiny` 可指定語言並支援即時輸入和輸出。停用下載時缺少權重，程式給出 `downloads_disabled` 和狀態查詢命令，切回 `my-engine/english` 仍可完成辨識。未把列出第二種引擎算成第二種模型成功辨識。

## 從首頁判斷能否採用

原 `docs/site/app/(home)/page.tsx` 的安裝指令缺外掛，`End users` 在桌面和手機都連到開發環境設定。新版把讀者分流到雙引擎試用、製作外掛和既有應用的選擇。以記者想加入西班牙文為例。九個鍵逐一跑過。`distil-large-v3` 也允許每次選語言，卻沒有 `es`。依 LANG R1、R2 把兩項一起查。應用和外掛的程式碼分別以教學替身和 PocketSphinx 跑過。右邊的片段只示範辨識步驟，連回完整的檔案。

原 `components/streaming-timeline.tsx` 把中間結果分開顯示，掩蓋接合時少空格的錯誤，並把 `done` 當成最後畫面一定等於結果。依 ST §4.2、§5.2 及 TR.1，改為能倒退的九步示例。B 撤回後先預留 D、E，再讓 E 先到。測試把相同事件交給 `check_event_sequence`、`reduce_event` 和 `StreamReducer`。Chromium 在 320、375、768、1024、1366、1440 像素逐步核對顯示順序與文字。首次手機檢查首頁兩份程式碼都有橫向捲動。修正後在 320、375 重讀，無須橫移。未修改 Fumadocs 行為。

## 從未看過的外掛取得設定

原 `discover-and-use.md` 只印欄位名，G.3.1 的應用開發者仍要猜如何處理密碼與預設值。依 IC.3–4、`plugins/discovery.py:555–600` 及 `runtime/config.py:71–91,1349`，補上可操作的 `settings.py`。只用在本機信任環境，保留應用掌握的三個設定，要求終端能關閉密碼回顯。空白輸入省略該鍵。這個簡例無法輸入空字串，也不把任意檔案路徑授權給網路呼叫者。

實際在終端操作，英文範例有兩個提示，`faster-whisper/tiny` 有十三個，含可選遮蔽欄。空白、假憑證、無效 JSON、負執行緒數及無法隱藏輸入都測過。再用作者指南的 `ServiceConfig` 驗證必填項空白觸發 `ConfigurationRequiredError`、首尾空白原樣進入憑證、公開輸出不含原值。沒有使用真實服務憑證。

## 讓 README 能帶人實際試用

原本的 `README.md:19` 把 `standard-asr-live` 當現況示範。用 Python 3.12 在該專案 `339c646` 執行 `uv sync` 後，`uv run standard-asr-live models` 在 `src/standard_asr_live/discovery.py:23` 匯入 `DeclaredCapabilities` 失敗。它的 `pyproject.toml:19` 依賴核心 `main`，實際取到 `4a70a91`，名字已在 `2a9e638` 改為 `Capabilities`。保留影片連結並註明年代，未驗證影片播放。試跑入口改到已用兩個外掛驗證的 `pick.py`。另從 README 直達首頁的字幕回放、從總覽直達表單。建議示範程式作者獨立處理相容性及固定測過的核心版本。

## 安裝、傳送音訊和使用服務是三件事

- 原 `quickstart.md` 沒說下載哪些檔案，也沒有既有應用的安裝路徑。`choose-a-plugin.md` 先查應用的說明與執行位置，再用 `std-faster-whisper@e54f0d5` 的 `_artifacts.py:55–82`、`std-mlx-audio@3f5549f` 的 README、兩者的 `LICENSE-THIRD-PARTY.md` 和下列服務比較硬體、授權與音訊去向。補上拿不到權重時的英語試跑。Apple 硬體僅查文件。
- `std-qwen3-asr@150edba` 的 `engine.py:85–167` 將連線延至轉錄時。實測無金鑰時，`standard-asr status qwen3-asr/flash --require-ready` 得 `not_applicable`、退出 0，同一個 `pick.py` 建得出引擎，第一次轉錄才拋 `ConfigError`。故在 `settings.md` 和 `model-files.md` 說明另外測一筆。只用回送位址，切成 `qwen3-asr/0.6b` 後，本機假服務確實收到 `/v1/audio/transcriptions` 的模型名與相同錄音樣本，應用印出測試回覆。這證實請求流程，未驗證 Qwen 辨識品質或雲端服務。
- `std_qwen3asr_ane@b7e3906` 的 `pyproject.toml:16` 固定核心 `97bfdb2`。`plugin.py:33,215` 宣告協議 0.2.0，但匯入舊型別。在本版執行 `from standard_asr.engine import DeclaredCapabilities` 會得到 `ImportError`。保留各套件自行決定依賴的權利，`installation.md` 提醒依照版本安裝，勿把協議號當 Python 相容保證。未在 Mac 上執行此外掛。

## 用非 Python 客戶端檢驗 G.5

原先的串流指南要在客戶端匯入 Python。新增 `tools/javascript.md`，只在伺服器安裝範例外掛。以 Node 24 從教學組裝兩個檔案，在全新 CPython 3.13 環境依頁面順序跑過。HTTP 上傳得「ten meters」，WebSocket 得「ten years」。重現 400、404、422、`unknown_model`、`unsupported`、`bad_request` 和奇數位元組樣本的引擎錯誤。四種啟動錯誤的關閉碼也都是 1000。依 `specification/websocket.md` §4.1.2、4.1.4、4.2 分開處理傳輸與轉錄終態。另用測試事件重播過早中斷、`content_lost`、結束後診斷與首頁九步字幕。`node --test docs/site/scripts/client.test.mjs` 保留語法與替換順序測試。

`server-api.md` §3 只說帶完整鍵。IC.2 允許名稱包含 `%`。用 `discover_models([EntryPoint("my-engine/v%31", …)])` 註冊本機外掛，Uvicorn 實測直接拼路徑會查 `v1`（404 與 `unknown_model`），改用 `v%2531` 得 200 和 `done`。更新兩種路徑與範例，表單仍傳原鍵。`plugins/discovery.py:388` 和 `toolchain/server.py:487–666` 的標準回覆沒有可選語言、音訊格式或即時檔案狀態。請部署者提供。將來是否在網路介面提供這些屬性，值得討論。

## 手機上的長識別碼

逐頁開啟 76 頁時，320px 有 24 頁的 50 處內文或標題超寬，含不宜改名的 `effective_candidate_languages`。只對本站正文加換行樣式，表格保留整個指令的寬度。沒有修改 Fumadocs。Chromium 再跑 320、375、1280px，這些欄位都不再超寬。選取 LANG R3 的欄位名，並在 320 與 1280px 分別按 17 個複製按鈕，對照 JavaScript、最小外掛與雙引擎三頁的 Markdown（忽略末尾換行）。

## 外掛之間的 NumPy 衝突

`goals.md` G.2.2 和安裝頁把 `doctor` 說成一般相依檢查。依 DEP.4–5、`toolchain/doctor.py:82–92,948–980`，限縮為已安裝發行包的直接 NumPy 需求，補 `installation.md#conflicts`。實測用兩個本機測試發行包的 `Requires-Dist` 和入口點，令 `std-news` 要求 `numpy>=2`，`std-studio` 要求 `numpy<2`。Python 3.12 各別分析都退出 0，合併退出 1。只留後者時，已有的 NumPy 2.5.5 仍讓 `pip check` 退出 1。Python 3.13 的核心下限是 2.1，單獨分析後者也失敗。缺少 `packaging` 的環境則無法完成分析。這些是相依宣告測試，並無這兩個辨識引擎。

## 外掛能否交給另一個人

`adapt-an-asr-system.md` 的相依範圍由 `0.2.0.dev0` 起算。PyPI 的 `standard-asr/json` 只列 `0.1.1`，全新環境以 `pip install --ignore-installed --dry-run` 測 wheel 確實找不到版本。安裝指引分開指定核心與外掛，保留一般版本條件。PyPA 的 `setuptools/docs/userguide/dependency_management.rst:212–218` 說明為何上架時不可把 Git URL 放進依賴。加入給測試者的完整指令與獨立發佈、維護流程。無上架或上傳。

依教學組合英語與串流類別、拿掉固定回答的入口點後，在另一個目錄、全新 CPython 3.13.18 安裝 wheel 和 Git 核心。CLI、`pick.py`、`check_output.py`、`--include-bridge` 皆通過。製作兩次本機測試升級。第一次把 `english` 的入口點誤寫成 `eng`，保留類別宣告，重現 `compliance.py:1024` 的 `properties_key_mismatch`，原鍵也無法選取。第二次恢復鍵、重裝後重跑全數通過。將修復過程寫進 `engine-authors/compliance.md#key-mismatch`。

## 從乾淨副本走過貢獻流程

原 PR 範本要求 `pre-commit`，`CONTRIBUTING.md` 標示 Node 22，遺漏 Python 3.13 的 NumPy 下限檢查，也沒區分兩種 canary 的通報。按 `.pre-commit-config.yaml:15,50–67,96–101`、`ci.yml:71,257,528–613`、`canary.yml:107–115` 與 `docs/site/package.json` 重排，保留原 13 個標題和授權條款。獨立副本實裝兩種 hook，驗證 uv 0.11.21 鎖檔、actionlint 1.7.12 和 zizmor 1.28.0。未變更使用者的 hook 設定。

CI 的 `ruff format --check` 也掃 Markdown。單跑 hook 會漏掉七頁。修正排版後以 AST 比較其中 16 個範例，語法相同。重跑範例與參考測試。Pyright 在原版與改版都是 0 錯誤、43 警告，比對檔案與訊息相同。

## 勘正 Starlette 上限的日期

`docs/compatibility-advisories.md:20` 把 2026-07-05 標為解除日。[PR #40](https://github.com/standard-voice/standard_asr/pull/40) 那天提出，`99a6088` 在 08-08 才移除上限。分列兩個事件，保留 07-15 的更正。對照 PyPI 上 Starlette 1.2.0 與 1.3.1 的 wheel 內 `testclient.py`，確認有舊用戶端時會回退並警告。另查 FastAPI 0.132 與 0.133 的相依宣告、合併時的鎖檔、五筆公告的首次修復版本與目前專案依賴。保留舊標題錨點，未改版本政策。

## 根據回傳型別區分術語

原 `TERMINOLOGY.md` 把 segment 定義成帶時間範圍的文字，會讓讀者直接相減。`contract/results.py:291` 與規格允許 `start`、`end` 同時未知，只有 `Word` 必有兩者。保留 31 個詞條和五個入口，按情境分組。將範例和 API 裡的 `stable prefix` 統一為 `stable text`，讓人能以欄位名找到規則。另依 `runtime/interface.py:1402–1424` 補上取得選用檔案後仍未就緒和整項消失的不同例外。重新比對 38 個來源檔的非文件 AST 相同，文件、API 匯出與檔案生命週期共 181 測試通過。

## 寫作與檢查範圍

`.vale/styles/README.md` 以為規則放在庫內，CI 就完全不需要網路。`scripts/fetch_vale.py:126` 在快取未命中時仍下載工具。分清規則、執行檔和離線路徑。`STYLE.md` 保留原規則及例外，補上具體的 API 寫法、Markdown 格式檢查和中文分頁時的檢查責任。逐條比對 36 份規則與 `.vale.ini`，保留 19 個舊錨點，三個基準測試、`scripts/vale.sh --selfcheck` 與 `--gate` 通過。

## 新副本能否只看網站說明完成建置

`docs/site/README.md:14` 先啟動才交代 Python 環境。依 `package.json` 的 `generate:api` 和 `ci.yml:545–601` 將同步前置，補上子目錄選單、移動章節、API 產生、前綴和匯出檔案。新副本直接跑四段命令（uv 0.11.21、Python 3.13、Node 24.22.3、pnpm 11.15.1）。開發伺服器實讀三頁，靜態站再讀三頁、搜尋檔、全站及單頁 Markdown。型別、三個 JS 測試、格式、建置與 8,210 筆離線連結通過，732 筆排除。`next dev` 在這個版本會另外產生兩個本機指引檔，指南提醒勿誤交。

## 發版前能中止的時機

舊 `RELEASING.md:7–19,163–194` 讓人以為每次都有人工核准、重跑必定能續作。`.github/workflows/release.yml:332,479–512` 僅引用環境，且 `main` 已換版就不再補開 PR。按 `feat_plan/release-pipeline-redesign.md` §2.4 與 §6 分開保護設定與工作流。補充 `scripts/release_index.py:310` 只查有無證明包、AR.1 的完整凍結條件與站外設定前提。未改發行政策。81 個發版測試通過。在暫存副本模擬 `0.2.0rc1` 後再加一筆提交，正確選回前一筆。以 uv 0.11.21 在兩個獨立副本依工作流擷取同一段筆記並建置，wheel、sdist 分別得到相同 SHA-256，安裝、匯入與 CLI 正常。另實跑 PyPI `0.1.1` 的手動檢查。未觸發 Actions、查改外部保護設定或發佈。

## 已發行版和開發版能否共用客戶端

原 `CHANGELOG.md:38–44` 的改名敘述從開發中途算起。實裝 `standard-asr==0.1.1` 後匯出 42 個應用與 52 個引擎名稱，所有舊應用名仍在，引擎有 13 個舊名已不在。舊版 `ModelInfo` 位於 `standard_asr.server:223`，開發途中才有 `toolchain.server`。`main` 在 `plugins/discovery.py:388`。新設 `upgrade.md` 從已裝版本出發。兩版 `_scrub_event_for_client` 對同一語句的 `partial` 與 `final` 分別傳 `stable_until=3/null` 和 `stable_text="go "/"go back"`。新版拒收舊鍵，兩版路徑卻都是 `/v1`。比對 `list --strict`、`--strict-discovery`、`--json`、`status`、`pull`、時間欄位、配置鍵及公開匯出。新增範例測試。建議第一次凍結前討論如何讓獨立部署的客戶端辨識這個代差，未擅改路徑或相容語義。

## 發版說明的時間界線

原 `CHANGELOG.md:11–845` 會原樣進入下次 Release 筆記，混有多輪開發推導和已被修正的斷言，如「公開 API 不變」（第 377 行，僅當次搬動）與 `doctor` 的無條件保證（第 666 行）。以 0.1.1 使用者需要的改動、舊名與例外重寫尚未發行段，保留相容性與安全限制並連至規格。逐項對照上述程式證據，所有原始調查與推導仍可由 `git show 4a70a91:CHANGELOG.md` 取得。比照 `release.yml:125–145` 提取，約 7.85 萬字元縮至 1.41 萬。自 `## [0.1.1]` 起 3,488 位元組不變。

## 原型與正在使用的文件分流

`2b4ed1c` 在 2026-06-10 封存八份草稿，`legacy/README.md` 卻還說 HTTP 規格待定。舊作者範例也有 `0.2.0` 字樣，不能靠版本字串區分世代。修正總表，各篇只加封存日期和現行入口，移去新增提示後八份原稿完全相同。`work_doc/` 七份草稿維持原文。舊 `misc.md` 還在問同名插件和下載目錄，對照 `plugins/discovery.py:825–882` 與下載政策 §3 補上答案。早期 `asr`、徽章和宣傳草稿保留在原語言，與可用命令分開。

## 何時需要下載權限

舊 `feat_plan/lazy-load.md:58–80,97–98,117–118` 讓人把缺少權重當作 `DiscoveryError`、禁用下載當成不能讀快取，還建議不存在的 `--instantiate`。按 `model-management.md:16–18` 把這份仍在維護的筆記改成檢查步驟，原稿保留永久連結。依 `runtime/downloads.py:41`、下載政策 §1 和 AR.4–5，離線時可讀快取、在本機建立檔案，刷新可變來源則須在查詢前拒絕。依 `toolchain/cli.py:418–428` 修正命令。用測試外掛實跑 `compliance entrypoints` 與 `--no-instantiate` 均成功，舊旗標退出碼為 2。禁用下載後單獨重跑建立與刷新三項測試通過。

## 設計案的狀態

`feat_plan/` 有四份容易讓人誤判進度的文件。`diarization.md:3` 與 `model-management.md:3` 分別停在 #31 與 #69 合併前。`diarization-decisions.md:349` 仍用撤回時不再適用的舊承諾（見 #107）。`streaming-cadence-and-tuning.md:106–136` 的 D1、D3、D4 已定案，但查 `StreamingCapabilities`、`RuntimeParams`、`BaseProperties` 的 `model_fields` 均無這些欄位。加上狀態與替代查詢入口，保留原文。另三份已有更正，從索引說明如何讀。版本、能力、工件、中繼資料、串流及規格範例共 577 項測試通過。

## 早期調查與決策的界線

`design-notes/1–3` 的精確語言比對、環境別參數策略與逐功能版本均可能被誤當規格。現行 LANG R4 允許查找較短標籤，RT R3 的錯誤不因降級而消失，版本按 AR.1。`research/5:31` 還把結束輸入後的計時視為固定窗口，與 `runtime/streaming.py:3163` 不符。四處只補導讀，按問題編入索引。另五份研究、六份設計資料維持原貌。音訊、語言與請求測試 198 項通過。逐檔移除新增提示後，16 份加註原稿與基準逐位元組相同，另 21 份未編輯。未重新調查當時的外部服務。

## 原樣使用應用程式，換上另一個能實際辨識的引擎

沿 `engine-authors/batch.md`、`configuration.md`、`model-files.md` 在乾淨的 CPython 3.13 環境做一個不發佈的測試外掛 `voice-kit/english`。引擎為 `sherpa-onnx==2.0.4` 與[官方 Zipformer 20M 英文模型](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2)，依上游使用 int8 編碼器與 joiner、fp32 解碼器。未加入儲存庫依賴。`two-engines.md` 的 `pick.py` 前後 SHA-256 同為 `c575d7ad831b498daf66717ff4bcbdb9d7addf170b792f493dec786854449040`。外掛和 PocketSphinx 各跑三段語音，含同一個 `speech.wav`。前者用貪婪解碼只辨出 `S`，改用 `modified_beam_search` 得到 `O FORWARD TEN METERS`。直接呼叫解碼器也一樣。後者得到 `go forward ten meters`。兩者都通過合規。於批量指南補原生比對步驟。這不能替代尚未成功的 Hugging Face 下載。

外掛只支援管理者提供檔案，故 `can_acquire_now` 在缺件和就緒時都為假。原說明未示範如何告知原因。依 `contract/artifacts.py:294–314`、`toolchain/cli.py:1211–1222` 新增雙方範例與回歸測試。實測空目錄、只有詞表、完整資料夾的 `status --require-ready` 分別為 1、1、0，前兩個印出 `provide_artifacts` 與處置。AR.10 的兩個計畫旗標均退出 2。`doctor` 少 `packaging` 時回 1，照指引裝 26.4 後回 0，`pip check` 也通過。

## 有時間戳不代表可以要求逐字時間

第一輪的 `app-developers/request-options.md:37,63` 用 `supports()` 查實例，卻向類別查值。讓測試引擎從支援逐字與逐段收窄到只接受逐段，兩種配置查 `batch.word_timestamps` 都得到真。範例第二種呼叫在 `runtime/gating.py:335` 拋出 `UnsupportedFeatureError`。依能力規格 §3.1 與 `runtime/interface.py:861–885`，有 `effective_capabilities` 時改讀實例限制，沒有時把宣告當上限。連同作者設定與應用選用指南說明理由。`test_options_respect_limits_on_the_instance` 驗證兩種時間單位與候選語言數從二降為一。相關 205 項通過。另用實際 faster-whisper 驗證參數篩選及 `candidate_languages_ignored`。

## 讓應用真的送出語言設定

`two-engines.md` 第一輪只印選項。依 LANG R2、R4 與 `contract/params.py:118` 新增 `--language`。選單只提供明列值，固定語言時連 `--language en` 也不能用。這個選單比協議允許的語言細化更保守。重跑後 `pick.py` SHA-256 為 `ced4fe327d07aae9ef423cf1b00049bb584042746a370848b0672de8f9d78969`。兩套本機辨識器重跑三段音訊。實際裝入 faster-whisper 後的九個選項都查過，`distil-large-v3` 在開檔前拒絕 `es`，`tiny` 通過選項檢查後停在下載。另以 Qwen3-ASR `0.6b` 的測試端點比對 multipart，只有加旗標才收到 `language=es`。沒有拿這個固定回應當辨識結果。

## 同一句字幕，兩邊如何合作

首頁用中間的 B，兩篇 Python 指南原先分裂第一段，作者版還多關閉一段。改成照 ST §4.2、§5.2–3 重播相同九個事件。`caption-updates.md` 示範為何中間的空位可能讓人把房號讀成時間。`engine-authors/events.md` 解釋在文字之前宣告順序。保留首段分裂的測試。兩篇逐事件對照 `components/caption-steps.json` 和實際顯示順序。42 項 Python 範例、3 項 Node 測試通過，最終文字同為 `Meet at five in room 10. Bring a map.`。

另測本機多語選擇，沒有更動倉庫依賴。用同一個 `pick.py`，暫存外掛透過 `sherpa-onnx==2.0.4` 載入[另一種格式的 Whisper tiny](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.tar.bz2)。依序送英文原檔、`--language es` 的本機合成西語和英文原檔，輸出 `Go forward 10 meters.`、`¡Hoy, es un día muy bonito!`、`Go forward 10 meters.`。第二段漏掉開頭，同條件原生解碼一致。更快的合成錄音在原生解碼還有截斷警告。只證實能傳遞選項和切回預設，無法據此評估準確率或驗證 CTranslate2 的下載。

## 試聽與比對第一次的結果

第一輪 `quickstart.md` 把找錄音的人送到另一個教學，還得先裝 FFmpeg。改用 [PocketSphinx v5.1.1 的 005.wav](https://raw.githubusercontent.com/cmusphinx/pocketsphinx/v5.1.1/test/data/cards/005.wav)，原庫 [cards.transcription](https://github.com/cmusphinx/pocketsphinx/blob/v5.1.1/test/data/cards/cards.transcription#L5) 提供真值。比對下載檔與標籤版相同。16 kHz、16 位元單聲道，56,040 個取樣。README、快速入門、兩個引擎、發佈外掛和網路範例都能用它。JavaScript 範例到模擬麥克風時才用 FFmpeg 抽出 PCM。

在三個新環境照頁面指令操作。核心和範例目錄從本機 Git 副本取得。CLI、應用、發行 wheel 及 Node.js HTTP 都辨識對三張牌。兩條串流路徑都把中間一句 `four of clubs` 聽成 `for up close`。兩篇串流教學用這次的輸出說明字幕要整段更新，定稿仍可能聽錯。再試一次無引擎、禁用下載、壞的外掛升級、HTTP 400／404／422 與串流失敗，依頁面恢復。先前十公尺的例子保留為首輪實測紀錄。

## 網路用戶端看見的版本與可用欄位

原 G.5.1 及 `reference/server.md` 未處理 FastAPI 自生的版本與請求結構。對 `create_app()` 用 `TestClient` 查 `/openapi.json`，回應列出八條 HTTP 路由，`info.version` 是預設的 `0.1.0`。沒有 WebSocket 路由，轉錄只列 200 和 422。`TranscribeJsonRequest.options` 接受一般物件，`toolchain/server.py:1670–1689` 再用 `WireRuntimeParams` 檢查可傳輸欄位。

依 AR.1、HTTP §1 和路線圖 #27 第 29 項，指明版本及正式契約應查何處。版本能各自變化，現有發佈工作流未打包獨立規格。補測 `{"provider_params":{}}` 通過請求模型、實際收到 422。建議正式化網路契約時再決定如何把這兩層驗證反映在 OpenAPI。

## 用 JSON 讀懂結果與事件

舊 HTTP §3.3 只給外層形狀。WebSocket §4.1 僅列出引擎事件的關鍵差異。非 Python 客戶端若依 `finality` 判斷，連猜測也被當作定稿。依 `toolchain/server.py:1048,1155–1158,1599`、TR.1–5 和 ST §4.1–5.3 補 `specification/wire-values.md`，標明網路上有哪些鍵，什麼時候欄位才有意義。這些是線上傳輸的實例，中文規格仍定義引擎義務。

用 `tests/test_docs_server.py` 從文字取出四個 JSON 物件，驗證每個欄位及結果合規性。另以本機回放外掛經 `create_app` 送出兩個 POST，使用 `word_timestamps="segment"` 及 `diarization={}`，回傳與頁面逐欄相同。透過同一服務的 WebSocket 逐條比對首頁九個事件。第一個訊息同時帶 `type="partial"` 與 `finality="final"`。

## 合規警告與實際設定

第一次建立回放引擎時，單看 `config_type` 可以省略，忽略了 `EngineBase.config` 的必要性。依 `runtime/interface.py:779–803,1476–1482` 和 `compliance.py:1056–1099,2441–2466`，在 `engine-authors/compliance.md#configuration` 說明四個結果。未宣告設定類別（`missing_config_type`）仍可轉錄，無法由類別取得表單。未給實例設定（`missing_config`）會在讀取策略時觸發 `AttributeError`。類別和實例不符（`config_type_mismatch`）仍可能轉錄成功。後兩者在 `--no-instantiate` 都通過，預設 `compliance entrypoints` 都退出 1。從首個外掛教學安裝這三個變體，再重裝原作，`python -I check_plugin.py` 和 `compliance run my-engine/base` 都恢復成功。

## 只收到 done 不能證明音訊完整

重走 `app-developers/streaming.md` 與 `tools/websocket.md`，保留牌名 WAV 的標頭但去掉尾端 37,200 位元組。兩條路徑仍印出成功與只有前兩張牌的文字。另模擬收第一塊時對端就結束，舊程式回報音訊無缺。ST §6.2 及 `runtime/streaming.py:2582,2750` 說明引擎只在讀到輸入錯誤標記時才有機會回報。`done` 不是對所有輸入的收據。

兩例都比較 `tell()` 與 `getnframes()`，網路版再檢查傳送工作。現在截短、取消或 `content_lost` 都會保留文字並顯示 `Incomplete`，完整錄音才印 `Result`。實跑相同檔案、末尾診斷和 `websockets` 12.0、17.4。新增五個案例見 `tests/test_docs_apps.py`。進度頁補 ST §6.4 合併後時間倒退的限制。
