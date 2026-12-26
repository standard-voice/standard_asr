# 文件清單與舊頁對照

每節標明主要讀者。路徑從儲存庫根目錄算起。`＋` 表示基準 `4a70a91` 沒有這個檔案，其餘都保留原路徑。查舊文用 `git show "4a70a91:路徑"`。原有 75 份 Markdown 都已列入。各列記下當時實際做過的檢查。最後一輪的範圍和限制見[審查紀錄](./documentation-review.md)。

## 先找一篇舊文

| 原頁 | 現在去哪裡 |
| --- | --- |
| [選用引擎](../content/app-developers/discover-and-use.md) | 原址示範選模型與切換。另查[建立表單](../content/app-developers/settings.md)、[模型檔案](../content/app-developers/model-files.md)、[音訊](../content/app-developers/audio.md)、[請求](../content/app-developers/request-options.md)、[結果](../content/app-developers/results.md) |
| [應用串流](../content/app-developers/streaming.md) | 原址可直接跑字幕程式。[文字修訂](../content/app-developers/caption-updates.md)與[會話控制](../content/app-developers/session-control.md)分開查 |
| [介接指南](../content/engine-authors/adapt-an-asr-system.md) | 原址製作兩個檔案。實作見[批次](../content/engine-authors/batch.md)、[設定](../content/engine-authors/configuration.md)、[工件](../content/engine-authors/model-files.md)、[串流](../content/engine-authors/streaming.md)、[事件](../content/engine-authors/events.md) |
| [入口點](../content/engine-authors/plugin-entry-points.md) | 原址含工廠和發佈。測試與錯誤代碼見[合規檢查](../content/engine-authors/compliance.md) |
| [協議](../content/specification/protocol.md) | 原址按識別碼導覽。下表的協議分章列出基準行號。跨頁書籤見[逐錨點對照](../site/lib/section-moves.json) |
| [伺服器](../content/specification/server-api.md) | §1–3 留在原址，另查 [§4](../content/specification/websocket.md)、[部署限制](../content/specification/server-safety.md)和 [JSON 欄位](../content/specification/wire-values.md) |
| [Python 參考](../content/reference/index.md) | 使用者與[引擎作者](../content/reference/engine.md)按匯入路徑查名稱。成員移往定義頁，對照由[匯出清單](../site/scripts/dump_api.py)和[頁面索引](../site/lib/api.ts)產生 |

## 初次評估的開發者與使用既有應用的人

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `README.md` | 選擇與試用 | 重複推銷，前提不清 | 讓第二個外掛改變選項，標示舊影片的 API 世代，連到實作與字幕回放 | GitHub 原有 21 個錨點，PyPI 0.1.1 有 20 個。兩種發行檔、25 個站內連結。字幕連結測 320、375、1280px |
| `docs/site/app/(home)/page.tsx` | 首頁 | 範例不完整 | 兩種語言的需求、實測清單、共用呼叫與適用界線 | 實測各入口、九個鍵、兩段程式與手機排版 |
| `docs/content/index.md` | 選閱讀路徑 | 角色表重複首頁 | 按評估、首次轉錄、使用既有應用、開發外掛分流，給整合與查詢入口 | 360 與 1280px 各點六個入口，無頁面溢出 |
| `docs/content/choose-a-plugin.md` | ＋手上有應用程式的使用者 | 只說要裝外掛，沒有說要裝在哪裡 | 先查應用設定、再選安裝位置。對照本機與服務外掛、權重與帳號，最後才用指令排查 | 終端兩個環境、四種裝置寬度。上游授權及模型說明。Qwen 只連本機測試服務 |
| `docs/content/quickstart.md` | 第一次轉錄 | 時間承諾與不完整串流 | 可直接取用 WAV，分開安裝與權重檢查，提供終端、Python 及免下載權重的選擇 | 新環境安裝、下載失敗、替代引擎轉錄。已核對樣本長度、格式與原始錄音 |
| `docs/content/two-engines.md` | ＋應用開發者試用第二個引擎 | 舊例只改一個常數並假定模型可用 | 不需 FFmpeg 就能轉錄。原樣用 pick.py 查詢並選語言，拒絕不支援的選擇 | 三張牌錄音、兩個預設、第二個外掛 2→9、離線錯誤。另驗兩個解碼器及 Qwen3 測試端點收 es |
| `docs/content/installation.md` | 安裝與額外套件 | 未區分版本 | 版本、doctor 與 pip check、在不同環境部署的前提 | 三種相依結果、pip、uv、兩種 extra、PyPI 與 Git。重現舊匯入失敗。未測原生 Windows |
| `docs/content/upgrade.md` | ＋既有應用、WebSocket 客戶端與外掛移植 | 同為 /v1 卻用不同的穩定文字欄位 | 從兩套環境檢查，對照公開名稱與序列化範例 | 實裝 PyPI 0.1.1 與開發版，實跑 CLI 與兩版事件輸出，20 項應用測試 |
| `docs/content/mission.md` | 取捨原則 | 目標寫成保證 | 以實例說明各角色責任 | 核對字幕實例、三類讀者與決策原則 |
| `docs/content/goals.md` | 追蹤方向 | 規劃與現況難分 | 保留目標編號，標明界線 | 15 項依序校對。核對 #27 路線圖、AR.1、DEP.4、CLI 及 HTTP 規格 |

## 應用開發者使用 Python 整合

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/content/app-developers/discover-and-use.md` | 選用與切換模型 | 音訊、參數、輸出擠在一起 | 原址保留 §1、§2、§5，設定、音訊、結果各有專頁，§7 接串流教學 | 兩個辨識引擎切換實測與註冊表測試 |
| `docs/content/app-developers/settings.md` | ＋應用開發者處理未知外掛 | 只取得設定結構，沒有表單或保護憑證的流程 | 終端機依欄位產生提示，區分未填、無效與缺必要設定 | 真實終端機、兩個外掛、必填憑證、JSON、無法隱藏輸入等分支 |
| `docs/content/app-developers/model-files.md` | ＋部署和下載（原選用指南 §2 和工件參考前七節） | 捕捉錯誤後未傳回，未顯示新動作 | 依實際操作順序區分檢查、取得、重試和離線 | 報告與失敗流程。實測 DashScope 無金鑰，檔案檢查退出 0，轉錄拋 ConfigError |
| `docs/content/app-developers/audio.md` | ＋音訊輸入（原選用指南 §3） | 檔案、PCM 和網址未分清 | 六種表示、前置檢查與能力邊界 | 五種本機輸入和遠端路徑判斷，478 項測試 |
| `docs/content/app-developers/request-options.md` | ＋每次請求（原選用指南 §4、§5） | 原選定引擎無法執行整組參數 | 按實例決定候選語言與時間單位，保留不提供能力樹的路徑 | 成功與縮限測試，實測七種請求兩種策略。未取得 Whisper 權重 |
| `docs/content/app-developers/results.md` | ＋讀取結果、輸出字幕（原選用指南 §6） | 型別複本、字幕失敗前就覆寫檔案 | 以雙人對話示範欄位和輸出 | SRT 測試及 Chromium 實際讀取兩條 WebVTT |
| `docs/content/app-developers/errors.md` | 定位失敗 | 先列類別，缺少症狀 | 按階段導向處置及完整例外參考 | 匯出例外逐項比對，十種失敗、兩種策略與 666 項測試通過 |
| `docs/content/app-developers/streaming.md` | 即時字幕 | 混合接線、顯示與生命週期 | 原址改為串流程式。另兩頁分述畫面與會話控制 | 實跑完整與截短 WAV，重播事件、音訊缺口與過早完成。七個舊錨點可達 |
| `docs/content/app-developers/caption-updates.md` | ＋更新顯示（原串流第 68–187 行） | 分段次序、撤銷與穩定文字混讀 | 可單獨重播的句子修訂和取消工作示範 | 同一組九項事件、精確輸出、合規、歸約、首段替換與空字串 |
| `docs/content/app-developers/session-control.md` | ＋控制會話（原串流開頭和第 204–249 行） | 沒有處理傳送中提前結束、輸入與事件佇列 | 完整輸入、手動、同步、連線與逾時分流 | 真實整檔與即時辨識、來源失敗、TaskGroup、清單更動、提早退出及函式庫測試 |

## 終端使用者與網路客戶端作者

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/content/tools/command-line.md` | ＋從終端機和腳本取得轉錄結果 | 檢查檔案成功仍可能缺憑證 | 示範設定、請求與 Bash 的 `&&` | 三個外掛分別退出 0、1、2。另測讀 JSON 的腳本 |
| `docs/content/tools/javascript.md` | ＋非 Python 整合者上傳與接收字幕 | 原客戶端仰賴 Python 的歸約器 | 兩支完整 Node.js 程式、一次失敗示範 | 新環境兩預設。實測 HTTP、WebSocket、關閉和無效旗標，重播九步與中斷 |
| `docs/content/tools/http.md` | ＋在本機啟動服務和上傳檔案 | 欠缺可以直接使用的用戶端 | 分兩個終端機示範 curl 和 Python | 兩種上傳實際辨識、型別與錯誤測試 |
| `docs/content/tools/websocket.md` | ＋邊上傳邊收回覆 | 容易等候不存在的確認或漏讀尾端診斷 | 完整可執行程式，分處理樣本、事件和終態 | 兩版套件。完整與截短錄音、提早結束、遺失音訊、無效旗標與尾端診斷 |

## 引擎作者製作和交付外掛

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/content/engine-authors/adapt-an-asr-system.md` | 第一個外掛 | 缺推理函式，責任清單過長 | 首個外掛留在原址。另見 batch、configuration、model-files、streaming、events、compliance 與 plugin-entry-points | 3.12 與 3.13 安裝、固定與自動語言、20 項外掛教材測試及真實串流 |
| `docs/content/engine-authors/batch.md` | ＋接上辨識器 | 音訊交付與辨識責任不清，少可運作實例 | 舊介接指南音訊、分段、JSON 及第二個預設 | 兩個原生解碼器、三段語音、音訊錯誤與結果測試 |
| `docs/content/engine-authors/configuration.md` | ＋設定與請求映射 | 遮罩還原有誤 | 舊介接指南設定、參數、能力 | 憑據及專用參數範例、環境與參數測試 |
| `docs/content/engine-authors/model-files.md` | ＋實作工件檢查與取得 | 只有鉤子名稱 | 參考頁作者說明與離線測試 | 取得、損毀、重試、進度失敗與 CLI 顯示 provide_artifacts |
| `docs/content/engine-authors/streaming.md` | ＋讓引擎接收即時音訊 | 整段與增量輸入的責任混淆 | 兩種輸入、同一會話類別 | 真實辨識與可控制測試，含不完整取樣 |
| `docs/content/engine-authors/events.md` | ＋送出正確更新 | 穩定、替換和錯誤條件散落 | 依時間順序重排，連 ST 與應用重播，說明診斷碼衝突 | 與應用及首頁逐事件相同，合規、順序、終態及彙總覆寫實測 |
| `docs/content/engine-authors/plugin-entry-points.md` | 登錄與驗證 | 重述 CLI，與封裝混雜 | 說明名稱、註冊與封裝。補測試者安裝、發佈和維護，合規移到 compliance.md | 跨目錄交付、無模組、版本升級、索引無可用核心及實際辨識。未上傳 |
| `docs/content/engine-authors/compliance.md` | ＋外掛行為驗證 | 原測試留白 | 重現宣告錯誤、檢查設定與修復，區分執行及錄製驗證 | 錄音、略過、錯鍵、三種設定失敗重裝後複驗、自管格式。兩個計畫旗標退出 2 |
| `docs/examples/pocketsphinx/my_engine.py` | ＋比較錄音與串流辨識 | 不能把固定測試回傳當作真實逐字稿 | 整理兩種預設，拿掉固定回應，使用 from_env | 獨立環境真實錄音與 CI 替身 |
| `docs/examples/pocketsphinx/pyproject.toml` | ＋直接安裝教學結果 | 從三篇作者文件組合檔案妨礙試用 | 獨立套件，只註冊兩個辨識預設 | 建置、安裝、pip check、CLI 合規 |

## 應用開發者查 Python API

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/content/reference/index.md` | 公開匯入 | 別名重複，缺任務索引 | 分清匯入與定義 | 獨立安裝的外掛成功轉錄，97 個公開匯入的連結符合定義 |
| `docs/content/reference/discovery.md` | ＋讀取名稱、外掛和設定 | 匯入與建立的時機未分開 | 查詢對照及可執行入口點範例 | 四種衝突、兩個直譯器、144 項相關測試 |
| `docs/content/reference/interface.md` | ＋應用程式呼叫引擎 | 先前靠套件重匯出，看不到完整的協議與檢查 | 以接受現有引擎的兩個函式說明批量和增量輸入 | 範例外掛讀 WAV，兩個模型建議相同的 16 kHz 格式，但僅其一能接收即時輸入 |
| `docs/content/reference/audio.md` | ＋選擇輸入包裝和解碼工具 | 無原生取樣率與指定取樣率對照 | 合併 audio.input 和 audio.loader，補型別和縮放範例 | 兩段 Python、網站與連結通過 |
| `docs/content/reference/params.md` | ＋按模式檢查請求 | 缺少可獨立重現的降級與失敗對照 | 比較空提示與換引擎。由 Python 連到 JSON 驗證和跨語言欄位 | 範例、欄位對照、型別和 88 組請求 |
| `docs/content/reference/language.md` | ＋選擇語言與候選清單 | 未說清楚兩種比對方式 | 示範繼承、清空、去重與忽略 | 嚴格模式範例 |
| `docs/content/reference/results.md` | 結果欄位 | 缺少時間和選填指引 | 從結果導向聲道、時間與說話人，分開檢查、補齊和改寫 | 合併詞列表與原結果分別驗證 |
| `docs/content/reference/subtitles.md` | ＋查詢字幕策略 | 缺乏可比較的實際輸出 | 同一結果比較三種策略，連到 TR.6 | 逐字比對兩種檔案，檢查錯誤物件 |
| `docs/content/reference/exceptions.md` | 領域例外 | 驗證錯誤界線模糊 | 說明攔截順序，示範缺漏與無效值，連到各介面 | 重播三種設定輸入，核對 23 個匯出名稱和回應型別 |
| `docs/content/reference/streaming.md` | 事件與工作階段 | 缺操作順序 | 保留輸入、診斷和時限，指引到 events.md 與 sync.md | 核對事件欄位和同步方法書籤、搜尋及無 JavaScript 路徑 |
| `docs/content/reference/events.md` | ＋事件與字幕的即時或事後解讀 | 與長篇生命週期混在一頁 | 移入五個公開成員。區分字幕、逐字稿及合規重播，附兩組可執行範例 | 完整事件、截斷錄製和違規順序三組實測 |
| `docs/content/reference/sync.md` | ＋阻塞式串流 | 關閉和超時語義埋在事件列表內 | 移入 SyncSession，解釋執行緒和讀取者限制，示範空錄音 | 439 項相關測試及手機書籤 |
| `docs/content/reference/wire.md` | PCM 編解碼 | 只提一種編碼 | 加入 audio.format，實跑三樣本 PCM 往返與單聲道檢查 | 四個程式區塊及 166 項相關測試通過，網站已建置 |

## 應用及引擎開發者查模型、引擎和工具

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/content/reference/config.md` | ＋設定讀寫和序列化 | 同名 strict 的作用不同 | 分別驗證方法引數及欄位，遮罩後再讀憑據 | 兩種 JSON、供應及還原假憑據 |
| `docs/content/reference/capabilities.md` | 能力型別 | 缺少查詢選擇 | 示範如何判斷說話人標籤、上限與時間戳，區分用途與支援 | 505 項含合規、路徑與能力測試，六個請求欄位皆可點入 |
| `docs/content/reference/properties.md` | ＋模型宣告查詢 | 缺少取樣率與檔案需求的決策範例 | 示範硬性要求和自行供應工件 | 98 項屬性與宣告相關測試 |
| `docs/content/reference/artifacts.md` | 推理工件 | 三種讀者混雜 | 保留報告參考，操作移至 app-developers/model-files.md，作者義務連 AR。對照必需與選用檔案 | 報告範例、未來狀態碼與自動產生的欄位通過 |
| `docs/content/reference/downloads.md` | ＋下載與快取位置 | 把選路徑與建立混為一談 | 示範相對路徑、環境與原生快取 | 不寫檔的測試與先前平台案例 |
| `docs/content/reference/engine.md` | 作者匯入 | 常數淹沒基底類別 | 依實作工作導向方法 | 實測檢查一份結果，104 個公開匯入的連結符合定義 |
| `docs/content/reference/engine-base.md` | ＋實作外掛 | 公開方法和要覆寫的方法混在一起 | 整個 EngineBase 從 interface.md 單獨列出，內含格式檢查 | 比較 8 kHz 與 16 kHz，兩種書籤模式均通過 |
| `docs/content/reference/protocol.md` | ＋檢查協議與回傳值 | 找不到檢查單一值的方法 | 分開檢查版本、特性、同步呼叫的結果 | 兩個程式區塊、錯誤案例和舊版本測試 |
| `docs/content/reference/negotiation.md` | ＋判斷輸入是否適用 | 類型相容容易被誤認為可以成功解碼 | 放入缺檔路徑與實際轉換兩個例子 | 兩段 Python 和 186 組矩陣通過 |
| `docs/content/reference/waveforms.md` | ＋重採樣與 WAV 寫入 | 檔頭頻率容易誤解成改變取樣率 | 補雙聲道上傳與長度差異 | 實跑 Python、兩種後端及網站 |
| `docs/content/reference/compliance.md` | 合規函式 | 命令與錄製資料界線模糊 | 區分註冊、錄製與實際呼叫。檢查指定名稱，解釋報告何時會通過 | 365 項相關測試、wheel 內三個模型、名稱錯誤和失敗終態 |
| `docs/content/reference/engine-checks.md` | ＋已設定好的引擎 | 原頁裡測錄製和會呼叫服務的檢查混雜 | 將實例和同步會話測試與其輔助型別移入此頁 | wheel 中兩類引擎及只接受無參開啟的測試引擎 |
| `docs/content/reference/cli.md` | ＋從 Python 使用指令與診斷 | 遺漏 CLI 和 doctor 的介面 | 新增解析、狀態和診斷讀法 | 379 項相關檢查和兩種環境 |
| `docs/content/reference/server.md` | ＋自行部署和驗證請求 | 只有 CLI 和協議入口 | 新增嚴格發現的應用工廠與可攜選項範例 | Uvicorn、上限兩側與 18 組 FastAPI 和 Pydantic 版本 |
| `docs/content/reference/redaction.md` | ＋傳回欄位問題與記錄例外 | 容易誤傳 Pydantic 輸入 | 用拒絕欄位示範客戶端細節，連至維運差異 | 344 項相關測試含伺服器與範例 |

## 整合者及管理者查命令、網路與下載政策

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/content/specification/cli.md` | 命令與退出狀態 | 長段落中藏有例外 | 按命令整理，另給操作流程 | 表格與解析器一致，212 項測試和 44 次 CLI 呼叫，另驗證實際伺服器 |
| `docs/content/specification/server-api.md` | 網路協議 | 端點、錯誤和限制混雜 | 保留 §1–3，§4 到 websocket.md，欄位見 wire-values.md。§1、§3.7 的維運要求到 server-safety.md | 36 次 HTTP、十種上傳、八條路由、OpenAPI 成敗、表單及 JSON 各四輪選項和 6 個舊錨點 |
| `docs/content/specification/websocket.md` | ＋串流協議 §4（原伺服器第 146–235 行） | 握手、事件、錯誤和關閉混讀 | 按連線階段重寫，保留 §4.1–4.4 | 16 次 Uvicorn 連線、ASGI 上限、提早結束與錯誤時序、JSON 範例和四輪各 22 組選項 |
| `docs/content/specification/wire-values.md` | ＋跨語言開發者解析結果和事件 | OpenAPI 未涵蓋 WebSocket，空值與預設易誤讀 | 完整訊息、詞與聲道、重連、診斷。引用 TR 和 ST，不新增協議條件 | 逐欄來回驗證、兩個 POST 與 WebSocket 九個事件 |
| `docs/content/specification/server-safety.md` | ＋原伺服器 §1、§3.7 的存取、上限與日誌 | 混淆客戶端與維運輸出 | 保存原義務，列出已驗證的實作差異 | 八組 8 MiB 邊界實測、HTTP 與 WebSocket、日誌與例外規則 |
| `docs/content/specification/download-policy.md` | 下載與路徑 | 網路與預熱混淆 | 區分檢查、預熱和本機操作 | 核對 14 組環境值，Windows 分支模擬，94 個測試及實際外掛的離線結果 |

## 相容實作的作者查原 protocol.md 的分章和行號

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/content/specification/protocol.md` | 協議義務 | 九章共用一頁，編號重複 | 同址保留規則索引，章節逐一對應下表 | 已核對所有分章、111 個移動目標、舊版轉址與條文搜尋 |
| `docs/content/specification/protocol-version.md` | ＋引擎、核心及 HTTP 相容性 | 原協議第 962 行 | 分開查現行檢查和日後的凍結義務 | 已核對 AR.1 與模擬晉升測試 |
| `docs/content/specification/init-config.md` | ＋引擎配置 | 原第 860–910 行 | 依輸入、輸出和日誌拆解 IC.3，補上欄位選擇與預熱生命週期 | 已核對 IC.1–11 與假憑據實驗 |
| `docs/content/specification/capabilities.md` | ＋能力系统 | 原第 302–487 行 | 按查詢情境解釋模式、用途和限制。補上擴充節點的差異 | 已核對 C R1–7、實跑範例和查詢表測試 |
| `docs/content/specification/audio-input.md` | ＋音频输入与采样率 | 原第 17–205 行 | 列出轉換優先級、目前無法滿足的取樣率要求、陣列和編碼差異 | 已核對 AI R1–10、186 種組合與編碼實驗 |
| `docs/content/specification/language-selection.md` | ＋语言选择 | 原第 209–298 行 | 分開說明請求的逐級比對與精確比對，修正步驟和例子 | 已核對 R1–R4，保留實作差異 |
| `docs/content/specification/runtime-parameters.md` | ＋请求参数 | 原第 491–672 行 | 分清選項、轉換與錯誤，標出 Unicode 與截短差異 | 已核對七欄、四段 Python、兩份 JSON 及 498 項測試 |
| `docs/content/specification/transcription-result.md` | ＋转写结果 | 原第 676–811 行 | 區分建構、交付、合規檢查與顯示，保留 TR.1–7 | 已核對九個欄位、兩段程式、字幕解析與 962 項測試 |
| `docs/content/specification/artifact-lifecycle.md` | ＋推理工件与协议版本 | 原第 914–989 行 | AR.1 移至 protocol-version.md，按宣告、狀態、取得、錯誤和安全整理 | 已核對 AR.2–10，工件測試 159 項通過 |
| `docs/content/specification/dependencies.md` | ＋依赖与兼容性 | 原第 815–856 行 | 保留 DEP.1–5，區分交集定義、其他依賴與版本分類誤判 | 依賴上下限、NumPy 版本排除式及缺少 metadata 的實際判讀 |
| `docs/content/specification/streaming.md` | ＋流式接口与能力 | 原第 993–1114、1479–1587 行 | 分開輸入與輸出，字幕依閱讀順序更新並處理終止錯誤 | 已核對簽名、16 組呼叫、三段程式與七個診斷碼 |
| `docs/content/specification/streaming-events.md` | ＋事件与稳定文本 | 原第 1117–1284 行 | 拆開前綴、邊界、修正、抑制、標籤及時間游標 | 已核對六種事件、全部欄位、19 組字元、14 次重放與 236 項測試 |
| `docs/content/specification/streaming-segments.md` | ＋分段与替换 | 原第 1287–1370 行 | 用顯示順序和範例解釋替換，區分關閉與撤回 | 已比對實際事件序列、六種替換診斷及 121 項測試 |
| `docs/content/specification/streaming-sessions.md` | ＋会话与错误处理 | 原第 1373–1476 行 | 按會話階段解釋時限和錯誤，保留原規則，標示合併游標與緩衝上限的落差 | 已核對時限、緩衝、重連和同步範例，7 項條文測試通過 |

## 貢獻者與發版維護者

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `CONTRIBUTING.md` | 提交、依賴與 CI | Node 版本錯誤，CI 清單漏項 | 分開必要步驟與政策 | 獨立副本設定、工具與全庫格式檢查。保留錨點與授權 |
| `RELEASING.md` | 發行與復原 | 設計和操作前提交錯 | 依準備、操作、續跑與首次設定重排，澄清核准與凍結條件 | 27 個原錨點，81 測試，暫存版本兩次建置及安裝、已發行版 CLI。未對外發版 |
| `CHANGELOG.md` | 發行變更 | 歷史記錄容易被當成現行手冊 | 重寫尚未發行的升級摘要。保留 0.1.1 發行全文、日期與歷史連結 | 比對原發行起算 3,488 位元組相同。8 個舊錨點及發版摘錄、站內連結 |
| `docs/compatibility-advisories.md` | 版本限制 | 政策與舊案例並列 | 分開上限提案、勘誤與合併日期，列出安全下限依據 | PR #40、兩個發行檔、五筆修復版本、四個舊錨點 |
| `STYLE.md` | 英文寫作標準 | 規則與工具範圍交錯 | 先示範路徑誤判，再按契約、讀者與檢查範圍查找。保留例外和新增記事的人工審查 | 19 個舊錨點、36 條規則對照、3 個基準測試與 Vale 通過 |
| `TERMINOLOGY.md` | 術語及詞彙來源 | 過寬表格 | 依安裝、請求、支援、串流、結果與錯誤查詞，保留用字限制 | 31 詞條、原 5 錨點、代碼與型別來源、範例測試 |
| `AGENTS.md` | 協作規範 | 過度承諾互換 | 對齊 mission，保留權威層級與檢查 | 逐項對照原規範、STYLE 範圍及 mission，Vale 通過 |
| `CLAUDE.md` | 工具轉介 | 只有一行轉介 | 保留 @AGENTS.md 單行指引 | 已核對 |
| `.github/copilot-instructions.md` | 協作工具入口 | 重述規範 | 只留專案規範與術語的路標 | 相對路徑、Vale |
| `.github/pull_request_template.md` | 送審證據 | 舊命令 pre-commit，缺文件檢查 | 改用實際檢查流程 | 安裝 prek 與兩個 hook，對照 CI |
| `.vale/styles/README.md` | 維護 Vale | 未區分規則來源與工具下載 | 保留授權、版本與更新流程 | 核對 NOTICE、授權、下載腳本、自檢與 gate |
| `docs/site/README.md` | 建置與發佈 | 版本與驗證細節不足 | 依修改、預覽、檢查、保留書籤重寫。分清產物與來源 | 乾淨副本依序執行四段命令，含 dev、型別、build、lychee、9 次 HTTP 讀取。5 個舊錨點 |

## 維護者查現行內部文件

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/internal/README.md` | ＋維護者查設計與提案 | 舊規格像現行指令 | 列明來歷、現況、讀者應看哪裡 | 站外路徑和日期核對 |
| `docs/internal/documentation-inventory.md` | ＋從舊檔追去向 | 分章、移動或新增容易遺漏 | 按主要讀者和任務編排 | 比對兩版 Git 清單與網站選單 |
| `docs/internal/documentation-review.md` | ＋判斷差異與風險 | 規格、程式與舊研究結論會衝突 | 依影響排序，保留來源及待議項目 | 以基準、命令輸出及測試交叉核對 |
| `docs/internal/misc.md` | 待討論構想 | 部分已有答案 | 分開已解與未決 | 核對 discovery.py:825–882、CLI、下載策略和 6 個舊錨點 |
| `docs/internal/feat_plan/lazy-load.md` | 延遲載入 | 錯誤名稱已演變 | 改寫審查步驟，保留原稿連結，區分已有快取和刷新 | 舊書籤 10，CLI 三種參數，離線測試 3 |

## 維護者查歷史設計與提案

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/internal/design-notes/1 language code 设计.md` | 語言代碼設計 | 早期方案 | 對照現行語言規則 | 史料，LANG R4 與語言測試 |
| `docs/internal/design-notes/2 runtime_params 设计.md` | 執行期參數 | 早期降級方案 | 對照參數規範 | 史料，RT R2–3 與請求測試 |
| `docs/internal/design-notes/3 feature flag 设计.md` | 功能旗標 | 已演變為能力樹 | 保留當時問題 | 史料，改查能力規格和 AR.1 |
| `docs/internal/design-notes/4 capabilities 调查.md` | 能力調查占位 | 原檔空白 | 標明無正文，不補寫歷史 | 史料，原檔只有空白 |
| `docs/internal/design-notes/5 差距分析 2026-06-05.md` | 2026-06-05 差距分析 | 缺口有時效 | 保留方法、編號與日期 | 史料，三個基準與階段界線 |
| `docs/internal/design-notes/6 核心设计决策 2026-06-06.md` | 2026-06-06 核心決策 | 後有修訂 | 串起同期審查 | 史料，含 D10 節末更正 |
| `docs/internal/design-notes/7 设计审查综合 2026-06-06.md` | 2026-06-06 設計審查 | 多個提案有時序 | 對照後續清單 | 史料，D1–D10 與審查結果 |
| `docs/internal/design-notes/8 验证综合与修订清单 2026-06-06.md` | 2026-06-06 驗證 | 結論仍待當時修訂 | 保留驗證軸 | 史料，V1–V4 當時的檢驗 |
| `docs/internal/design-notes/9 审查清单 2026-06-06.md` | 2026-06-06 清單 | 舊路徑與未來工作 | 標明用途 | 史料，未沿用待辦與舊路徑 |
| `docs/internal/feat_plan/capability-kinds.md` | 能力節點 | 名稱隨實作調整 | 對照 role、shape | 史料，#124 與 role_at() |
| `docs/internal/feat_plan/diarization-decisions.md` | 說話人決策 | 仍有 stable_until | 註明後續語義 | 史料，#31、#107 與 ST §4.2 |
| `docs/internal/feat_plan/diarization.md` | 說話人調查 | 證據與計畫並存 | 另指實際欄位 | 史料，TR.5、欄位及串流測試 |
| `docs/internal/feat_plan/engine-metadata-surface.md` | 引擎中繼資料 | 與能力規則交錯 | 核對第四份宣告及端點 | 史料，AR.1、metadata 與版本測試 |
| `docs/internal/feat_plan/model-management.md` | 推理工件決策 | 推導不適合作為手冊 | 指向生命週期 | 史料，#69、AR.2–10 與工件測試 |
| `docs/internal/feat_plan/release-pipeline-redesign.md` | 發行管線 | 事後分析與作業混讀 | 保留日期，連到執行手冊 | 史料，#125、本機演練，未查站外設定 |
| `docs/internal/feat_plan/streaming-cadence-and-tuning.md` | 串流頻率與調校 | 規劃與宣告有別 | 標示範圍和現行規則 | 提案，三項欄位均未實作 |

## 維護者回查研究、舊規格與原型

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/internal/legacy/README.md` | 原型索引 | 漏作者頁，稱網路協議待定 | 補足替代頁 | 8 份原型的對照與連結 |
| `docs/internal/legacy/api.md` | 原型伺服器 | 舊端點 | 封存並對照網路協議 | 史料。2b4ed1c 封存，除頁首指引外逐位元組比對 |
| `docs/internal/legacy/features.md` | 原型旗標 | 已由能力樹取代 | 封存 | 史料。2b4ed1c 封存，除頁首指引外逐位元組比對 |
| `docs/internal/legacy/for_asr_dev-properties.md` | 原型作者屬性 | 類別已變 | 封存 | 史料。2b4ed1c 封存，除頁首指引外逐位元組比對 |
| `docs/internal/legacy/options.md` | 原型選項 | 已由 RuntimeParams 取代 | 封存 | 史料。2b4ed1c 封存，除頁首指引外逐位元組比對 |
| `docs/internal/legacy/properties.md` | 原型屬性 | 與能力尚未分離 | 封存 | 史料。2b4ed1c 封存，除頁首指引外逐位元組比對 |
| `docs/internal/legacy/protocol.md` | 原型協議 | 早期介面 | 封存 | 史料。2b4ed1c 封存，除頁首指引外逐位元組比對 |
| `docs/internal/legacy/results.md` | 原型結果 | 欄位層次已變 | 封存 | 史料。2b4ed1c 封存，除頁首指引外逐位元組比對 |
| `docs/internal/legacy/streaming.md` | 原型串流 | 舊事件失效 | 封存 | 史料。2b4ed1c 封存，除頁首指引外逐位元組比對 |
| `docs/internal/research/1 大規模 ASR 調查 2026-05-09.md` | 2026-05-09 跨服務調查 | 觀察有時效 | 保留樣本、證據與結論 | 史料，保留未確認項 |
| `docs/internal/research/2 FireRedASR.md` | FireRedASR 摘記 | 單一系統研究 | 保留研究範圍 | 史料，模型參數摘記 |
| `docs/internal/research/3 streaming 补充调查 2026-06-05.md` | 2026-06-05 串流補充調查 | 原生能力未必是規格 | 保留可信度和待查項目 | 史料，保留 §4 待實測項 |
| `docs/internal/research/4 採樣率調查報告.md` | 採樣率調查 | 原生率與預設值有別 | 連到協商規則 | 史料，AI R6–8 及協商測試 |
| `docs/internal/research/5 流式活性与超时业界调查 2026-06-12.md` | 2026-06-12 活性與逾時 | 外部計時與預設不同 | 對照各階段期限 | 史料，ST §6.1 及 _iterate |
| `docs/internal/research/6 mlx-audio 模型原生能力調查 2026-06-18.md` | 2026-06-18 mlx-audio 調查 | 原生與外掛宣告不同 | 保留當時矩陣 | 史料，2026-06-18 模型與框架範圍 |
| `docs/internal/work_doc/ai.md` | 早期協作工具 | 仍提舊目錄 | 標明歷史做法 | 史料。原文不變，內部索引另列用途 |
| `docs/internal/work_doc/master_prompt.md` | 提示文字 | 非專案指示 | 標明歷史素材 | 史料。原文不變，內部索引另列用途 |
| `docs/internal/work_doc/notebook.md` | 功能筆記 | 想像中的命令 | 指向 CLI 規格 | 史料。原文不變，內部索引另列用途 |
| `docs/internal/work_doc/plan.md` | 2025-06-29 計畫 | 原型與今日介面不同 | 保留起源與取捨 | 史料。原文不變，內部索引另列用途 |
| `docs/internal/work_doc/sample.py` | 原型程式 | 舊匯入與 options | 標明年代，另給可執行範例 | 史料。原文不變，內部索引另列用途 |
| `docs/internal/work_doc/todo.md` | 早期清單 | 非現行待辦 | 指向路線圖 | 史料。原文不變，內部索引另列用途 |
| `docs/internal/work_doc/words.md` | 早期文案 | 包含 TTS 構想 | 標明範圍 | 史料。原文不變，內部索引另列用途 |

## 網站維護者查導覽、搜尋和舊書籤

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/content/app-developers/meta.json` | ＋應用整合目錄 | 所有操作都在同一篇 | 先錄音，再按顯示和會話查串流 | 逐頁比對檔名與導覽 |
| `docs/content/engine-authors/meta.json` | ＋外掛製作目錄 | 讀完一篇超長指南才找得到測試 | 按安裝、實作、交付和驗證分組 | 逐頁比對檔名與導覽 |
| `docs/content/meta.json` | 全站導覽 | 手冊與規格混讀 | 總覽、首次轉錄、安裝和選外掛優先，再按工作和規格分組 | 桌面與手機、六組導覽的建置檢查 |
| `docs/content/reference/meta.json` | ＋Python 目錄 | 依檔名排序不利查找 | 依轉錄、串流、模型、外掛、工具排列 | 28 頁全列入、建置和手機檢查 |
| `docs/content/specification/meta.json` | ＋規格目錄 | 英文網路規格與中文協議混列 | 按對象、語言與章節排序 | 逐頁比對檔名與導覽 |
| `docs/content/tools/meta.json` | ＋終端和網路目錄 | 分不清協議與教學 | 指定 CLI、HTTP、WebSocket、JavaScript 順序 | 逐頁比對檔名與導覽 |
| `docs/site/app/(home)/layout.tsx` | 首頁導覽 | 主要入口埋在頁尾 | 提供文件、Python API 和規格入口 | 桌面與手機 |
| `docs/site/app/api/search/route.ts` | 靜態搜尋資料 | 換版後需載入正文與參考頁內容 | 使用套件的靜態搜尋，保留 API 成員 | 實測搜尋並對照 HTML 和索引 |
| `docs/site/app/docs/[[...slug]]/page.tsx` | 行動版目錄 | 從搜尋跳到欄位會出現其他類別名 | 保留預設目錄，正文給完整名稱。讓長識別碼在窄螢幕換行 | 建置、型別、書籤。76 頁三種寬度及 34 次複製 |
| `docs/site/app/global.css` | 手機簽名與目錄 | 右側回傳型別難讀，首行重複縮排 | 移除重複的內距，類別與方法之間可換行，參數續行額外縮排 | 320、360、900 像素檢查六組簽名 |
| `docs/site/app/layout.tsx` | 網站描述 | 未表明如何接入 | 標明 Python、HTTP 和 WebSocket | 建置和 HTML |
| `docs/site/app/og/docs/[...slug]/route.tsx` | 分享頁面標題 | 新頁面也要有分享圖片 | 配合新版頁面載入 | 靜態建置 |
| `docs/site/components/caption-steps.json` | ＋試讀事件序列 | 部分事件少穩定文字與分隔空白 | 重寫同一場景，附各步顯示原因 | Python 事件型別、合規、重播與瀏覽器 |
| `docs/site/components/code-card.tsx` | 兩端接入範例 | 手機範例右側遭截斷 | 縮短範例與調整首頁程式碼卡片分行 | 320、375 和桌面寬度 |
| `docs/site/components/moved-sections.tsx` | ＋移動舊段落 | 舊網址能開但找不到條文 | 保留查詢字串與無腳本時的連結 | 開關 JavaScript 測新舊連結 |
| `docs/site/components/search.tsx` | 從搜尋結果開啟文件 | 精確編號停在頁首或其他頁 | 使用 Fumadocs 原生靜態搜尋，標題補齊章名與條款號 | 桌面與手機，檢查結果文字和點進條款的位置 |
| `docs/site/components/streaming-timeline.tsx` | 互動字幕 | 空格、終態及顯示順序 | 改為可前進、倒退、跳步的中段替換。明示空位與終態 | 六種寬度、九步與 Python 比對 |
| `docs/site/lib/layout.shared.tsx` | 導覽列辨識 | 極小圖示重複顯示專案名稱 | 顯示一次名稱與原有藍色標記 | 日夜模式 |
| `docs/site/lib/section-moves.json` | ＋保留既有片段連結 | 拆頁後舊書籤失效 | 建置檢查雙端 ID，保留停用腳本時的指引 | 156 條皆有起點和終點，瀏覽器實測原協議 111 條 |
| `docs/site/lib/source.ts` | 頁面欄位 | 單一模組與參考頁一對一 | 加入選填 api_members | 網站型別與靜態匯出 |
| `docs/site/package.json` | 安裝文件工具 | 舊 UI 別名妨礙更新 | 直接引用 Fumadocs 官方套件 | 核對套件說明及安裝 |
| `docs/site/pnpm-lock.yaml` | 重現安裝 | 舊別名和新相依版本 | 交給 pnpm 解析，保留等待期 | 凍結安裝和網站檢查 |

## 維護者查 API 生成與匯出

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `docs/site/components/api.tsx` | 參考頁 | 手機表格超寬、名稱截斷、方法簽名無效 | 方法和欄位提供完整名稱，長識別碼依單字換行，保留複製內容 | 320、360 與 1280 像素，開關指令碼時均核對文字和連結 |
| `docs/site/lib/api-text.ts` | 搜尋和文字匯出 | 部分欄位看不出能否省略 | 與頁面共用欄位及方法資訊，標明參數預設值和來源常數 | 已檢查 HTML、搜尋及 Markdown |
| `docs/site/lib/api.ts` | 每個公開名稱的定義位置 | 同一模組不能按讀者工作分頁 | 按頁選取成員，方法和欄位跟著類別走。依名稱找定義，匯入處區分常數 | 程式碼、欄位、公開匯入與舊書籤均核對 |
| `docs/site/scripts/check-content.mjs` | 檢查目錄 | 錯字或遺漏會讓導覽不完整 | 逐層比對 meta.json 和內容 | 匯出前檢查 |
| `docs/site/scripts/check-export.mjs` | 檢查網站投影 | 移動可能使舊書籤失效 | 直接核對 HTML、正式搜尋索引及 Markdown。移除暫用的 `/api/lookup` | 在副本製造錯誤，五種都能攔截。重建與書籤回歸通過 |
| `docs/site/scripts/client.test.mjs` | ＋維護者重跑跨語言範例 | 標準庫不執行 JavaScript | 在既有文件 CI 檢查兩支程式及替換事件 | Node 24 四項通過，含五種恢復旗標 |
| `docs/site/scripts/dump_api.py` | Python 簽名和欄位 | 漏繼承欄位、外掛方法和部分預設值 | 讀取繼承欄位、實作方法與常數註解。展開可靜態判定的預設值，保留完整回傳說明、別名與書籤 | 28 項測試、207 個模型欄位及全體呼叫簽名。97 和 104 個匯入與定義物件相同 |
| `docs/site/scripts/legacy_fragments.json` | 舊 MkDocs 段落 | 標題轉換後的片段碼不對 | 改正四條對照 | 逐條比對實際 HTML |
| `docs/site/scripts/postbuild.mjs` | 產生舊站入口 | 編碼過的段名和查詢字串會遺失 | 解碼、查對照及保留查詢 | 21 個入口與舊協議書籤 |
| `docs/site/scripts/xref_baseline.txt` | API 交叉引用例外 | 已收錄的名稱仍未連到定義 | 逐一補齊或修正引用，清空舊例外 | 無未解析引用 |

## 維護者查資料型別與音訊的原始說明

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `src/standard_asr/contract/__init__.py` | 共用資料型別 | 用途抽象 | 分清應用與外掛匯入 | 語法樹 |
| `src/standard_asr/contract/_json_extra.py` | 共用 JSON 驗證 | 結果或事件可能帶無法傳送的值 | 維持內部工具，限制寫在 TR.1 | 核對有限數字與巢狀鍵 |
| `src/standard_asr/contract/artifacts.py` | 檔案需求、報告和進度回呼 | 就緒、能否取得與實際成功混淆 | 重寫各型別及欄位。說明不認得的代碼和回呼失敗後的報告 | 198 項含工件、參考與產生器測試，手機閱讀 |
| `src/standard_asr/contract/capabilities.py` | 模式、能力、角色與約束 | 查詢範圍、語言上限、提示估算與擴充例外分散 | 分組說明與範例，區分角色和支援 | 宣告與生效、未知鍵、輸出及查詢差異 |
| `src/standard_asr/contract/exceptions.py` | 例外類別、原因及欄位 | 把部分錯誤限於嚴格模式、批量或仍存活的會話 | 重寫各錯誤、實例欄位、處理範圍及字幕統計 | 1,226 項含錯誤、會話、設定和伺服器測試 |
| `src/standard_asr/contract/identifiers.py` | 名稱格式 | 未列出完整允許字元 | 分開 ID 和預設模型名稱 | 實作規則及安裝測試 |
| `src/standard_asr/contract/language.py` | 語言判定與輔助函式 | 宣稱有效值一定經過完整校驗 | 區別語法、正規化、選擇和子標籤查找 | 十種標籤、無可選語言與覆寫衝突 |
| `src/standard_asr/contract/metadata.py` | 模型工件行為上限 | 靜態上限與就緒狀態混淆 | 說明適用但不能取得的組合、驗證與未知節 | 宣告與更新後重新驗證的測試 |
| `src/standard_asr/contract/params.py` | Python 與傳輸欄位 | 建構和引擎拒絕混寫 | 區分建構與引擎檢查，列出 JSON 的空值、標籤和詞條限制 | 362 項參數、語言與伺服器測試，欄位實例與 Griffe |
| `src/standard_asr/contract/properties.py` | 輸入條件與集合查詢 | 最近取樣率與協商目標容易混淆 | 分開成員、硬性要求、模型原生值與距離 | 反向排列等距、any 負值、底線與編碼名稱 |
| `src/standard_asr/contract/protocol_version.py` | 版本解析與最低版本 | 套件、協議和功能版本混淆 | 說明何時先檢查特性，如何判斷相容 | AR.1、版本解析與功能測試 |
| `src/standard_asr/contract/results.py` | 結果模型與檢查 | 驗證、引擎義務與交付補齊混雜 | 按來源拆開時間、空值、說話人和 JSON 規則 | 362 項含結果、介面、應用和參考測試及 JSON 反例 |
| `src/standard_asr/audio/__init__.py` | 音訊套件 | 匯入途徑不清 | 指向呼叫者及作者匯入 | 語法樹 |
| `src/standard_asr/audio/conversion.py` | 執行轉換 | 缺少診斷清單和直通限制 | 補上 PreparedAudio.diagnostics、取樣率與長度限制 | 執行六種轉換，核對聲道、取樣率及診斷 |
| `src/standard_asr/audio/format.py` | 串流欄位宣告 | 把宣告檢驗和會話接受條件混為一談 | 分開正整數限制、規格與引擎檢查 | 三個 docstring、測試與語法樹 |
| `src/standard_asr/audio/input.py` | 六種錄音包裝 | 把包裝、驗證與存取混為一談 | 區分型別轉換、方案選擇和安全檢查 | 所有說明、43 項輸入測試及語法樹 |
| `src/standard_asr/audio/loader.py` | 讀檔與正規化 | 輸入大小、解碼器和錯誤承諾不符 | 區分路徑與記憶體、輸入與解碼結果，標出短檔問題 | 八個公開函式和模組說明，兩個環境實測 |
| `src/standard_asr/audio/negotiation.py` | 選擇途徑和檢查網址 | 混用路徑可行性和實際存取權 | 交代各輸入的偏好順序及 DNS 檢查範圍 | 公開符號和網址測試 |
| `src/standard_asr/audio/resampling.py` | 長度、頻率與演算法 | 把相同頻率誤述為使用內建方法 | 補取整、同頻回傳字串、波形邊界及演算法 | 雙後端、個別長度測試與語法樹 |
| `src/standard_asr/audio/wav.py` | 記憶體與檔案輸出 | 空輸入和混音後統計未說清楚 | 分開兩種編碼結果、錯誤和副作用 | 兩種聲道、異常樣本、空檔與語法樹 |
| `src/standard_asr/audio/wire.py` | PCM 轉換 | 量化、反向轉換和精度說明不完整 | 補上半精度問題、取整、位元序和空陣列 | 五個 docstring、PCM 實測與測試 |

## 維護者查執行階段、入口與工具的原始說明

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `src/standard_asr/__init__.py` | 應用程式入口 | 舊範例混用安裝來源 | 連到探索、建立和結果型別 | 匯入、語法樹、範例和站內連結 |
| `src/standard_asr/compliance.py` | 合規檢查 | 混淆報告、跳過和可拋出的例外 | 改寫 19 個公開說明與方法，列明影響結果的條件 | 語法樹、實例、例外與交叉引用 |
| `src/standard_asr/engine.py` | 外掛作者入口 | 聲稱所有需要的型別在同一處 | 說明兩種實作選擇，引導到合規測試 | 同上 |
| `src/standard_asr/plugins/__init__.py` | 探索匯入指引 | 舊說明沒有指明匯入名稱 | 指向 discover_models | 語法樹 |
| `src/standard_asr/plugins/discovery.py` | 模型登錄、讀取與建立 | 工廠示範和可用性承諾錯誤 | 說明協議、具體型別、呼叫順序、回傳和錯誤 | 類別與函式工廠、衝突和未對齊的 ID |
| `src/standard_asr/renderers.py` | 字幕輸出 | 聲稱引擎專屬字幕必須使用固定鍵，省略空白邊界 | 重寫 SRT 與 WebVTT 的格式、選項及例外 | 極短時長、無法表示的毫秒與標記 |
| `src/standard_asr/runtime/__init__.py` | 執行請求 | 暗示自動隱藏所有機密 | 縮小到驗證時避免回顯輸入值 | 語法樹與機密資料測試 |
| `src/standard_asr/runtime/_text.py` | 檢查字元邊界 | 容易把組合符號檢查視為完整分群 | 不公開工具，在 ST §4.2 說明界線 | 組合符號與 emoji 例 |
| `src/standard_asr/runtime/config.py` | 設定類別、混入類別和驗證器 | 過期的輸出保護說明、憑據和路徑預設不清 | 按宣告、輸入和輸出重寫，保留限制 | 177 項含設定、參考、執行與產生器測試 |
| `src/standard_asr/runtime/downloads.py` | 檢查下載和處理路徑 | 部分錯誤和空值不明 | 說明平台差異、存取與建立的副作用 | 14 個值及頁內範例 |
| `src/standard_asr/runtime/gating.py` | 逐項檢查引擎支援 | 未說明候選列表例外 | 交代轉換、截短及保留原物件 | 空提示與不同引擎測試 |
| `src/standard_asr/runtime/interface.py` | 協議、基底類別與輔助函式 | 把結構型別說成合規，缺實例檢查和取消限制 | 重寫 30 個說明，區分誰驗版本、何時補輸出與處理錯誤 | 987 項含教材與介面，錯誤型別、嚴格策略、執行緒實測 |
| `src/standard_asr/runtime/protocol_boundary.py` | 同步回傳值檢查 | 沒有區分略過類別檢查與必須回傳 None | 示範準備方法的錯誤回傳值，說明清理協程和兩種結果 | 104 項含協議、同步呼叫和參考測試 |
| `src/standard_asr/runtime/redaction.py` | 憑據處理與範圍 | 承諾所有鏈節一律單行且限長 | 分開普通訊息與驗證訊息，說明連鎖上限及參數 | 具換行的驗證錯誤與包裝、循環案例 |
| `src/standard_asr/runtime/streaming.py` | 事件、非同步會話、同步橋接 | 將顯示和重播說成完整校驗，未區分會話與引擎限制 | 事件、歸約、時限、來源和同步包裝，分清引擎與應用生命週期 | 51 個 docstring、共享案例、非同步和同步實測與語法樹 |
| `src/standard_asr/toolchain/__init__.py` | 工具入口 | 含糊的定位 | 說明各工具與額外套件 | 模組和安裝測試 |
| `src/standard_asr/toolchain/cli.py` | Python 內呼叫 CLI | 誤稱不拋例外 | 說明 argv、輸出和 SystemExit | 六種實際呼叫、連接埠衝突及測試 |
| `src/standard_asr/toolchain/doctor.py` | NumPy 相依診斷 | 高估版本範圍檢查的能力 | 說明分析未完成、核心限制與版本排除式 | 有無 packaging，模擬和暫時安裝中繼資料 |
| `src/standard_asr/toolchain/server.py` | Python 伺服器及 FastAPI 說明 | 對 413、健康狀態和錯誤過度承諾 | 改寫模組、模型、公開函式和路由說明 | 15 個 docstring，OpenAPI 3.1 結構比對及真實服務 |

## 維護者重做驗證

| 位置 | 用途 | 原有問題或來源 | 處理與去向 | 驗證 |
| --- | --- | --- | --- | --- |
| `tests/test_config.py` | 設定類別的回歸測試 | 註解指向過期且未定義的編號 | 改說明各測試要防止的錯誤 | 剔除文件字串前後的可執行語法樹相同 |
| `tests/test_docs_apps.py` | ＋應用程式範例 | 程式碼和指令雖能閱讀，卻可能無法執行 | 用暫存錄音與登錄的測試引擎跑 README、命令、會話和網路請求。分開檢查 Bash 條件和兩條 CLI 命令 | 31 項，含設定、語言、首頁事件、缺音訊、截短 WAV、無效旗標、三種串流讀法與過早完成。另抓出四種腳本錯誤 |
| `tests/test_docs_cli.py` | ＋CLI 參考與命令列旗標 | 漏寫或過時選項 | 由解析器反查表格 | 逐命令比對 |
| `tests/test_docs_protocol.py` | ＋協議資料表與範例 | 改寫可能漏掉欄位 | 核對輸入、能力、請求、結果、事件與期限 | 十項，含可執行範例、雙重簽名與 TR.1 的正反例 |
| `tests/test_docs_reference.py` | ＋參考頁範例 | 無法確定匯入或範例能執行 | 循序執行各頁 Python 區塊，對照探測使用的上限 | 27 頁 Python 範例及提示詞上限 |
| `tests/test_docs_samples.py` | 驗證引擎教學 | 只測可匯入會漏掉推理及預設差異 | 由段落 ID 取得各自的範例。比對教學與已安裝成品的宣告和兩種音訊輸入 | 20 項、Pyright、四種缺漏實驗、原生解碼、CLI 與跨頁事件 |
| `tests/test_docs_server.py` | ＋伺服器文件驗證 | JSON、路由、選項和限制容易過期 | 核對 HTTP、WebSocket 和應用工廠 | 七項測試，含 HTTP 結果、首頁首則事件及最低版本的 OpenAPI 故障重現 |
| `tests/test_dump_api.py` | 參考頁與公開介面核對 | 簽名或欄位遺失時缺少回歸檢查 | 逐一測匯入身分、簽名和欄位，含跨模組常數與外部名稱保留 | 28 項測試，涵蓋 89 個方法和 281 個屬性說明 |
| `scripts/vale.sh` | 英文檢查範圍 | 拆出的中文檔誤套英文規則 | 列舉中文檔案，保留英文規格檢查 | 自我測試及全庫檢查 |
| `.github/workflows/ci.yml` | 範例回歸 | 跨語言示例缺檢查 | 文件工作加入 Node.js 解析及事件重播 | 本機執行相同命令 |
| `.github/workflows/dependency-review.yml` | 套件授權核對 | 已不用舊 UI 別名 | 移除舊豁免 | 比對安裝清單、工作流靜態檢查 |
| `.github/workflows/release.yml` | 安全發版 | 基準工具命中 GHSA-5xjx-3w67-w9x9 | 獨立提交更新兩處 PyPA 動作的雜湊 | zizmor 及輸入比對，未執行發佈 |
| `.vale.ini` | 英文標題規則 | 新分章需保留原有條號 | 沿用既有編號章節的例外範圍 | 核對範圍及 Vale |
