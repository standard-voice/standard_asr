# Standard ASR 文件審查與決策

起點為乾淨的 `4a70a91`，套件 `0.2.0.dev0`。下文的原位置和舊行號都指這個版本。75 份 Markdown 及新增內容的讀者、去向和檢查見[逐頁清單](./documentation-inventory.md)。[內部索引](./README.md)區分現行決策、提案和歷史。要查某次試驗用過的舊例或版本，可用 `git show b462885:docs/internal/documentation-review.md` 讀編輯期間的長紀錄。長紀錄中的輪次、數字與臨時方案只代表當時狀態。

先看[讀者實測](#從三個入口試用)，再看[待決落差](#值得先處理的落差)。協議義務由 `docs/content/specification/` 定義，Python 承諾由簽名和 docstring 定義。測試、實作和實機結果用來釐清這一版能做到什麼。歷史設計用來找理由。這次沒有改公開 API、辨識行為或安全預設值。

## 從三個入口試用

原 `docs/site/app/(home)/page.tsx:21–44` 只建立第二個實例。安裝指令沒有外掛。原 `README.md:48–178` 沒交代哪些設定能共用，`docs/content/index.md:20–28` 還要先讀專案結構。現在首頁讓英文錄音程式多一個西班牙文選項，README 可以直接看介面、版本和試跑方式，總覽讓人從手上的工作找教學。從三處實際點到下列流程。未發佈的檔案從同一工作樹的本機 Git 副本安裝。

### 應用開發者

1. 舊 `quickstart.md` 先裝 PyPI 再選 `large-v3`。獨立安裝 PyPI 的 `0.1.1`，連 `status`、`pull` 都沒有。`std-faster-whisper@e54f0d5` 依賴核心的 Git 主分支。安裝頁分開列版本和來源。入門改用 `tiny`，另備[免另抓權重的錄音教學](../content/two-engines.md)。在 Linux x86-64、CPython 3.13 從空環境下載 PocketSphinx 5.1.1 的 `005.wav`。CLI、Python 和 Node HTTP 都辨識出三張牌。分塊時第二張變成 `for up close`。兩種輸入的結果可以不同。
2. 同一個 `pick.py` 從空清單到兩個預設，再到九個鍵。逐一查過。`tiny` 接受 `es`，`distil-large-v3` 可以選語言卻不接受 `es`。依 LANG R1–4 同查能力和選單。關閉下載得 `downloads_disabled`，切回英文仍可轉錄。這裡存取 Hugging Face 得 403，沒有驗到 faster-whisper 實際載入與辨識。
3. 為了實測換引擎，用作者指南在暫存目錄接上 `sherpa-onnx==2.0.4` 的 [Zipformer 20M](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-streaming-zipformer-en-20M-2023-02-17.tar.bz2) 和 [Whisper tiny](https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/sherpa-onnx-whisper-tiny.tar.bz2)。只換安裝、模型目錄和命令列參數。`pick.py` 的 SHA-256 前後均為 `ced4fe32…8969`。同一段 `go forward ten meters` 分別少了首音與改寫成數字，直接用原生引擎也一樣。再用 `--language es` 辨識合成西語。沒有把這兩個測試外掛加入依賴。
4. 原 `discover-and-use.md` 只列欄位。依 IC.3–4 增加 `settings.py`，試出英文外掛兩個提示、`tiny` 十三個。空白省略、假憑證、無法隱藏輸入、無效 JSON 及負執行緒數都試過。第一輪另有查實例卻讀類別上限的錯。引擎只剩逐段時間時仍曾送逐字。依 C §3.1 改查 `effective_capabilities`。見 `test_options_respect_limits_on_the_instance`。
5. 原 `streaming-timeline.tsx` 分開顯示文字，漏空格不易察覺。依 ST §4–5、TR.1，首頁、字幕與事件指南共用九步。B 被撤回，E 比 D 先到，結果是 A、D、E、C。穩定前綴能先處理，仍須能撤回。對照 `check_event_sequence`、兩個 reducer、Node 和瀏覽器，逐步重播後均為 `Meet at five in room 10. Bring a map.`。

### 外掛作者

原 `adapt-an-asr-system.md:27–91` 的 `my_model_infer` 由測試注入。現在從空目錄複製兩檔，先驗證固定結果與 `example_fixed_text` 診斷，再接英語辨識器、註冊、打包和跑合規。提供[可直接安裝的成品](../examples/pocketsphinx/)給應用作者。只註冊真實辨識的兩個預設。沒有發行套件，也沒收錄外部權重或錄音。

- 原 `tests/test_docs_samples.py` 用英文標題定位，少了區塊可能讀到下一節。改依固定錨點，限制在該節。改標題兩次仍可執行，刻意刪除或重複標題錨點與範例四種情形都會失敗。用乾淨環境安裝兩檔後跑 `python -I check_plugin.py`，驗到自動偵測回傳 `en`、指明 `en` 時不填偵測值。這是測試外掛的表現，沒有要求所有引擎都同樣回傳。
- 在 Python 3.12、3.13 裝過 wheel。試著漏包模組，`pip check`、`list` 及在原始碼旁執行都可能過。改用 `python -I check_plugin.py` 及 `compliance run` 才查出。依 `plugins/discovery.py` 的 `ModelSpec._ensure_engine_class`，讀工廠宣告要有具體回傳類別。改標 `StandardASR`，讀設定結構得 `FactoryLoadError`，沒有先呼叫工廠。
- 依 `compliance.py` 的宣告與實例檢查，重現少 `config_type` 只有警告、少 `config` 或兩者不符失敗。`--no-instantiate` 會漏後兩種。另把入口點的模型名錯標 `eng` 再修正。`--include-bridge` 讓原生解碼器在 stderr 報錯，另測空陣列得 `IndexError`，批次與串流都補空輸入。合規頁區分能裝、能辨識和檢查通過。
- 原工件說明無法處理管理者預裝。依 AR 和 `contract/artifacts.py` 的狀態型別補例子。模型目錄從空、只有詞表到完整，`status --require-ready` 依序回 1、1、0。三次 `can_acquire_now` 都是假。看缺件原因和 `provide_artifacts` 才能決定下一步。

### 既有應用的使用者

原首頁的 End users 指向要寫 Python 的 Quickstart。現在[先確認應用支援與安裝位置](../content/choose-a-plugin.md)，再查硬體、帳號、錄音去向和授權。區分應用登入、取得模型的權限和遠端服務金鑰。依據為外掛 `LICENSE-THIRD-PARTY.md`、faster-whisper 的 `_artifacts.py` 和 `_config.py:108–109`、`std-mlx-audio@3f5549f` 的 README。沒有 Apple 硬體。下載開關管不了上傳錄音，離線可用也不保證重連後沒有同步。

實裝 `std-qwen3-asr@150edba`，沒有金鑰時 `status qwen3-asr/flash --require-ready` 仍回 `not_applicable` 和 0，首次轉錄才有 `ConfigError`。取出 CLI 指南的 Bash 範例，依 CLI 的 `status` 條文，逐一換鍵和設定。缺檔停在檢查，退出 1。PocketSphinx 通過並認出三張牌。Qwen 通過檢查，轉錄退出 2。用本機替身確認只有指定時才送 `language=es`。沒有送到真實服務。另試 `README.md:19` 影片裡的 `standard-asr-live@339c646`，`models` 匯入舊名 `DeclaredCapabilities` 失敗。影片保留年代，未驗播放。`std_qwen3asr_ane@b7e3906` 也依賴舊型別。建議示範專案固定已測的核心修訂版。

## 目標還缺什麼

對照[十五個子目標](../content/goals.md)和[路線圖 #27](https://github.com/standard-voice/standard_asr/issues/27) 第 23、24、26、27、29、34、36、37 項。使命與貢獻規則同步修正「免設定」和「換一行」的適用範圍。

- G.1.1–1.5 可共用批次、非同步、音訊轉換、結果與事件處理。可選項和檔案須逐一核對。下節列出尚未完整執行的義務。
- G.2.1–2.3 有 CLI、伺服器、合規和 doctor。通用範本和跨硬體的認證尚未交付，待定認證要測的設備和音檔。
- G.3.1–3.2 列舉免匯入，產生表單要載入類別。憑證保管、設定及選擇信任哪些外掛仍屬於應用。
- G.4.1–4.3 可分包。沒有自動隔離或公開目錄。DEP.4–5 的衝突只檢查直接 NumPy 需求。
- G.5.1–5.2 依 AR.1、HTTP §1–2，`/v1` 與 `0.2.x` 有各自的版本意義。網路共用宣告、結果和事件，但只接受可傳輸選項。`release.yml` 只發行 Python 套件。獨立發行流程、正式 OpenAPI 契約與其他語言 SDK 待辦。

## 值得先處理的落差

下列問題都維持規格原義。文件在會影響操作的段落說明本版表現。建議的修法供討論，沒有改程式或安全預設。檔案簡稱從 `src/standard_asr/` 算起。規則編號可從[協議索引](../content/specification/protocol.md)或搜尋進入。

### 送出的錄音和拿到的文字

1. **編碼資料的取樣率。** 原協議 AI R7.1 要求硬性取樣率，R3 又允許直通。用 16 kHz WAV，宣告接受 16、24 且指定 24 kHz。`audio/conversion.py` 的 `_apply_sample_rate` 在波形路徑會得到 24，直通或只解 Base64 仍是 16。AI、HTTP 和音訊指南都提醒先準備目標格式。要決定何時查檔頭、改走解碼，或由外掛保證。
2. **正滿刻度變負。** `audio/wire.py` 的 `pcm16_encode` 以輸入精度量化。NumPy 2.5.2 對 `float16` 的 `[-1,0,1]` 得 `[-32768,0,-32768]`，WAV 編碼相同。先轉 `float32` 得 `[-32767,0,32767]`。AI 和 API 補上限制。建議修共同量化路徑，明定 `round_half` 中點方向。現行 `np.rint` 取偶。
3. **讀完與讀對。** `audio/loader.py` 的 `_read_wav_stdlib` 對短標頭可能拋 `EOFError`，也能讀出比標頭少的音框。把教學 WAV 截掉最後 37,200 位元組，字幕和網路範例只收到前兩張牌，仍見 `done`。改比對 `tell()`、`getnframes()` 和傳送狀態。截短、取消或 `content_lost` 顯示 `Incomplete`。完整檔與提前結束見 `tests/test_docs_apps.py`。仍要決定讀檔函式是否拒絕截短資料。

### 串流中的順序和終態

- **不帶格式才能開的會話。** 原 AI §3.2 的 `wire_encodings=None` 既指不限編碼，也容許外掛自行管理格式。[#45 補充](https://github.com/standard-voice/standard_asr/issues/45#issuecomment-5167503497) 已指出差異。讓 `tests/test_asr_interface.py` 的 `_StreamEngine` 具備完整設定與中繼資料，只在傳入格式時拒絕。無參呼叫到 `done`，`check_sync_bridge(engine.start_transcription, engine=engine)` 通過。CLI `compliance run` 回 0，加 `--include-bridge` 回 1 與 `sync_bridge_raised`。WebSocket 省略格式得 `bad_request`，明傳得 `unsupported`。見 `toolchain/cli.py:1833`、`toolchain/server.py:786`。補應用與合規指南、API、CLI 和 WebSocket 說明。待決是否另宣告可省略或必須省略格式。
- **緩衝合併。** 原 ST §6.4 要保留進度。`runtime/streaming.py` 的 `_CoalescingBuffer` 把同段 1 秒再無值合成無值。慢讀時依序送 `a=1,b=2,a=3` 可能讀到 3、2。現場無診斷，`check_event_sequence` 才報 `audio_cursor_decreased`。語言改送 `en,fr,null`，結果和終態可能為 `en`。在[合併欄位](../content/specification/streaming-sessions.md#partial-fields)、進度和 JSON 指南提示。要決定合併時如何同時保持段落位置、時間與最後明示的語言。
- **容量和失敗。** 同一緩衝區容量 1，兩段暫稿觸發 `backpressure`，25 則定稿或可恢復錯誤都能送達。不可丟事件會繼續佔用記憶體。輸入端的失敗標記也得由引擎讀到才有 `input_source_error`。ST §6 與會話指南要求讀者並行讀寫，說明不能假設有硬上限。要決定何時阻塞或終止。
- **截止時間。** 原 ST §6.1 同時說耗盡後有期限、任一事件重置期限。設定 `done_timeout=0.05` 並發十次進度，約 0.124 秒仍正常結束。加 `max_idle=0.07` 得 `stream_stalled`。`_open` 用 0.08 秒而總限 0.01 秒，開始迭代才得 `session_timeout`。列明計時起點與重置條件。要決定是否另限收尾時間、是否拒絕無窮大。
- **說話人合併。** ST §5.2 禁合併不同人。兩段各標 `x`、`y` 時會話和合規重播都報 `supersede_cross_speaker_merge`。改標在詞上，兩者都放行。`_last_speaker` 檢查早於 TR.5 的投票。提醒外掛給出已知段標籤，待議是否共用推算。另測 `a,b,c` 跨過 `b` 撤回 `a,c`，替換遭抑制，後續新段仍到，得到 `ABCAC`。規格保留此反例。
- **穩定文字與字元。** ST §4、§5.1 允許直接 `closed`，撤回會讓已穩定工作失效。用 `runtime/_text.py` 對照 ICU 78.3，19 組中有 17 個不當切點仍被 Python 接受。保留字素邊界義務，列出例外與顯示端的保守切法。另有非文字事件可帶非空 `stable_text`，外掛仍應填 `null`。
- **錯誤成了可繼續。** `TranscriptionEvent.model_validate(UserDict(type="error", code="bad"))` 留下 `recoverable=None`。實測伺服器送出 `null` 後還能送 `final` 和 `done`。普通字典只收到錯誤。ST §4.1 要求布林值。兩份客戶端教學都在實際 Uvicorn 連線拒絕無效旗標。建議在欄位校驗後檢查所有映射。另測引擎先結束，`toolchain/server.py` 的 `_pump_audio` 可能先遇 `StreamClosedError`，改送 `stream_input_error`。WebSocket §4.2 補上排查方式。
- **彙總覆寫外掛警告。** ST §6.4 限條數。將 `max_guard_diagnostics` 設為 2，依序送 `diagnostics_truncated` 和兩次 `language_change`。`runtime/streaming.py` 的 `_record` 依碼辨認彙總，首次溢出就覆寫第一條。換成 `demo_clip` 則原文保留。Python 和 WebSocket 結果一致。另設上限 1，送 500 次相同碼或 500 個不同碼，彙總各長 91、8,078 字元。在 `emit_diagnostic`、引擎事件指南和 ST §6.4 說明如何避開碰撞和重用代碼。待議是否保留這個碼及限制彙總大小。

### 設定、能力與請求

- **校驗錯誤。** 舊 IC.3 要求例外摘要逐節限長、合併換行。讓欄位校驗器對數字 2 拋出含換行和 501 個 a 的訊息。`runtime/redaction.py` 的 `safe_exception_summary` 產生 544 字元、兩行。校驗分支沒有經過 `_one_line`，複製文字的比對門檻還有 16 字元。IC.3 和日誌指南列出限制。建議統一處理、補不同換行與多錯誤的測試。
- **沒有語言選單。** 原 LANG R1、R3 要求無生效語言與候選限制。`EngineBase._resolve_language_axis` 遇空 `selectable_languages` 直接交回檢查過的參數，可能保留語言和候選。見 `tests/test_asr_interface.py`。保留兩者說明，待決這類引擎能否宣告覆寫。
- **擴充節點。** C §3.3 的空清單可代表無上限。`x_demo_align` 的 `granularities` 從 `["word"]` 換成 `[]`，`Capabilities.covers` 仍為真。停用父節點下的擴充還可能 `supports` 為真而列舉不到。C、API 提醒作者人工檢查擴充是否收窄。待決是否拒絕無法驗證的組合。
- **錯誤型別。** RT R3 的專用參數錯誤在建構時可能先是 Pydantic `ValidationError`。例如 `provider_params={}`。已建構但錯用另一引擎的型別，`runtime/gating.py` 即使寬鬆仍拋 `InvalidProviderParamError`。RT R7 要求外掛包裝原生錯誤，實測 `_transcribe` 的 `RuntimeError` 直接傳出。在請求和批次作者指南分開說明。待議 R3 是否延伸到建構。
- **提示限制。** 依 RT 與 `runtime/gating.py`，`phrase_hints=[" x"]` 在每詞一字、寬鬆策略下可截成純空白，無法再次通過建構校驗。另對照 Unicode 17，U+116D0、U+16FF2、U+323B0 各只計 1。列入 RT 限制。建議釐清空白詞的診斷與字元表版本。
- **結果演進。** TR.7 在同主版本內鎖定欄位，AR.1 允許不同 `0.MINOR` 不相容。保留原文強度，請決定結果欄位是否有更嚴格的例外。`Segment.no_speech_prob=1.5` 可以建構，`Word.probability` 才有限制。欄位說明不承諾未驗證的範圍。

### 伺服器與命令列

- 由 `reference/server.md` 進 `/docs`，最低相依版本會載入頁面卻無法顯示 API。FastAPI 0.133.0 的 `_compat/v2.py:52` 產生檔案上傳結構時讀取 `val_json_bytes`。在起點和只有一個 `bytes = File()` 參數的獨立服務都重現。FastAPI 0.133.0、0.133.1、0.134.0 各搭配 Pydantic 2.7.0、2.7.4、2.8.2 都失敗，改用 2.9.0、2.9.2、2.13.5 都成功。指南補上檢查方式。`test_docs_server.py` 在兩種情形都核對八條路由和 422，另查 OpenAPI，失敗時要求可獨立重現相同例外、500 和健康檢查 200。鎖定版本正常。是否調整 `[server]` 和開發組的最低版本留給維護者決定。
- **對外和對內的錯誤。** 舊伺服器 §1 要求維運輸出刪掉未知鍵。用 `WireRuntimeParams` 和假資料驗證，`safe_exception_summary`、`config_error_from_validation` 仍保留短鍵 `optinos`、`api_key`，33 字元的鍵被遮蔽。沒看到測試值。另從 `toolchain/server.py` 的 `_metadata_or_http_error` 讀到外掛拋出的 `HTTPException` 也會直通，這點僅經程式審閱。保留 §3.7 的端點例外，另在[維運規格](../content/specification/server-safety.md)區分兩種輸出。建議按錯誤來源和收件者決定揭露範圍。
- **容易被忽略的選項。** `POST /v1/transcribe:json` 把 `options` 打成 `optinos` 回 422，表單回 200 但套用預設。表單的空字串及 `null` 也等於省略。CLI 的 `--config ''` 當作省略，`--options ''` 卻失敗。HTTP §3.3、§3.4 和 CLI 分列實測差異，建議一致拒絕錯字與不合法的空字串。
- **限制由哪一層執行。** 依 `create_app`、HTTP §1 和 WebSocket §4.4，實測 100 位元組及 8 MiB 上傳邊界，含分塊。超出回 413。WebSocket 單幀 128、總量 130 位元組的測試中，超限可能由 Uvicorn 先關閉（1009），應用層能處理的才有 `payload_too_large`。結束文字沒做相同檢查。設定超限也未如條文要求留下應用日誌。分開描述，建議補齊記錄。
- **串流能力不足以選擇輸入。** ST §3.2 的 `streaming_output` 表示辨識結束前能輸出，`EngineBase.start_transcription` 還用它判斷是否能傳整段音訊。四種引擎各試四種呼叫。只宣告輸入和暫稿也可通過檢查。`std-faster-whisper@e54f0d5` 的 `engine.py:594–623` 對路徑和 WAV 位元組拋 `TranscriptionError`，陣列或增量 PCM 才進入模型載入。兩份指南示範分塊，待決是否另宣告整段支援。
- **版本相同但訊息不相容。** 舊 `CHANGELOG.md:38–44` 從開發中途算改名。實裝 `0.1.1`，應用 42 個名稱都在，作者 52 個少了 13 個。兩版 `_scrub_event_for_client` 同走 `/v1`，卻分別給 `stable_until` 和 `stable_text`。新版拒收舊鍵。補[升級指南](../content/upgrade.md)，請在凍結前決定如何讓遠端辨識版本差異。
- **診斷誤判。** DEP.5 要求確定沒有交集才報衝突。用 Python 3.13、packaging 26.3，入口 `example/base` 的發行包宣告 `numpy!=2.*`，`toolchain/doctor.py` 誤判為 `<2`。其實 3.0 符合 `>=2.1,!=2.*`，能否安裝又是另一件事。錯誤條件 `>=not-a-version` 會被略過。缺 `packaging` 也回 1。安裝頁、DEP 與 API 分開說明，建議統一交集判斷。另測照指引安裝 26.4 後完成分析。
- **輸出通道。** `AGENTS.md` 規定日誌只走 stderr。用 Uvicorn 0.54.0 啟動 `serve`，存取日誌卻走 stdout。連接埠已佔用時 `run` 拋 `SystemExit`，CLI 回 3。命令和伺服器說明標出。`--log-level warning` 會一起省掉其他資訊。建議另處理日誌和啟動失敗。

## 哪些規則重新釐清了

原 `protocol.md` 有多個 R3，無法單靠編號辨別。保留中文、章名和原編號，按一次呼叫會查的問題分章。ST 分入口、事件、替換和會話。AR.1 獨立。先搬移，再改寫。核對舊行號、程式片段、行內字面值和錨點。搬移前後各有 247 個 MUST、93 個 MUST NOT、17 個 SHOULD、25 個 MAY。完成改寫後，僅 IC.2 多出兩個 MUST。兩項源自舊 `engine-authors/plugin-entry-points.md:36–38,239` 的斜線與鍵名一致性。用 `plugins/discovery.py` 的名稱解析和 `compliance.py` 的 `properties_key_mismatch` 核對，保留預設名稱為空的例外。數量只用來查漏。以下對照例外、實作與測試。`tests/test_docs_protocol.py` 另讀頁面檢驗矩陣、選項、能力路徑、欄位與診斷。

- AI R3 原表混合路徑與位元組。現與 `audio/negotiation.py` 的六種輸入、31 種非空宣告組合逐格核對。`discover-and-use.md:64–77` 的來源不完整。音訊頁示範字串指本機、網址包 `AudioUrl`，另說明 `load_audio` 識別資料 URI 的條件。測雙聲道陣列重採樣仍是雙聲道，轉 WAV 位元組卻會混音。`max_bytes` 不能保證解碼記憶體上限。
- LANG R3 舊例先判能力，R4 的單字元規則跟例子相反。依 `_resolve_language_axis` 和 RFC 4647 §3.4 重排，`zh-x-foo` 去尾時一起去掉 `x`。RT 依 `runtime/gating.py` 分開請求策略和提示策略。`on_unsupported="fail"` 只關閉轉成提示文字的選項，不能替代 `strict`。
- IC.2 和舊作者指南暗示自動注入 `engine`。`plugins/discovery.py` 只轉交參數，示例用 `Literal` 對上入口點。IC.3–4 以假值 `" example "` 實測 `model_dump()` 還可解包，`public_dump()` 的遮罩無法還原。顯式 `None`、省略與環境來源分開示範。HTTP 只提供初始化設定結構查詢。
- 舊 `discover-and-use.md:36–63` 吞掉取得失敗。依 AR.2–9，必需項就緒不保證所有嘗試的 ID 都成功。改列最新報告、去重處理動作後再拋出。測十種狀態與四種進度。另驗無模式時，工件不適用可得空批次報告，適用卻無模式則 `ConfigError`。準備記憶體、取得檔案和重抓分開。
- `download-policy.md:7–40` 的路徑與網路範圍不明。依 `runtime/downloads.py` 測 14 種環境值和路徑優先序。明傳相對路徑仍是相對，環境值轉絕對。空快取停用下載，`status --require-ready` 回 1，`pull`、`pull --refresh`、`prepare` 回 2，不建目錄。
- TR.2 原引不存在的 `TranscriptionEvent.segment`。先有事件欄位，彙整才有段。用雙聲道例測 `finalize_result` 補三份詞列表，不合成說話人。TR.6 的 `provider_formats` 是例子。依 `renderers.py` 修正無段、空段、缺時間和毫秒取整後零長度的結果，檢查 SRT、VTT 與瀏覽器讀取。

### 命令與網路

- 原 `server-api.md` 的選項說明不足以讓其他語言的用戶端判斷哪些設定會生效。依 `contract/params.py:383–490`、LANG R3、RT §3.1–3.3，在 §2 補入兩種模式的能力路徑、空值和降級診斷。兩種能力組合各用嚴格及寬鬆模式，對表單、JSON 與 WebSocket 各送 22 組選項。候選清單 `null` 保留預設，`[]` 清除，`["auto"]` 即使固定語言也遭拒。錯字給 422 或 `bad_request`，有效但不支援的值則可能給 422 或 `unsupported`，也可能成功並有診斷。兩張表的路徑由測試相互核對。
- 原 `cli.md:11–134` 混用一般錯誤和合規報告。`tests/test_docs_cli.py` 比對解析器，另做 44 次命令呼叫。`--set` 的字串不論位置都蓋過 `--config`。`show` 部分無效可回 0，`pull --json` 失敗時 stdout 可空。嚴格探索有壞入口時，`compliance entrypoints` 記錯後重試回 1，`run` 直接回 2，未知模型回 1。`toolchain/cli.py` 的 `main([])` 回 0，但 `-h` 與錯誤旗標各拋 `SystemExit(0)`、`SystemExit(2)`。
- 舊 §2 說只收 URL 也能從 HTTP 上傳。對五種單一宣告各送表單和 JSON。只有位元組與陣列四次成功，其他六次 400。§3 增補逐段編碼。以模型 `v%31` 測試，未編碼查到 `v1`，傳 `v%2531` 才成功。`/openapi.json` 實列八條 HTTP 路由，沒有 WebSocket，`info.version` 為 `0.1.0`。送 `provider_params` 可過外層模型，`WireRuntimeParams` 再拒絕。補版本和錯誤表，兩版 OpenAPI 僅描述變動。
- 原 §4 的 JSON 不能直接剖析。引擎第一個回應就能是錯誤事件，送音訊中途也可能收到帶 `message` 的錯誤。依 `toolchain/server.py` 改按欄位判斷，讀完終態後的診斷。實跑 Uvicorn 36 次 HTTP 和 16 次 WebSocket，含 14 次串流拒絕。另以 `tests/test_docs_server.py`、回放引擎與兩個 POST 對照 JSON 和九個事件。新增 [JavaScript 教學](../content/tools/javascript.md)，用 Node 24 從客戶端完成兩種請求。

## Python 查閱和驗證的界線

原 `docs/site/scripts/dump_api.py` 漏掉繼承欄位、七個外掛實作方法和常數註解。回傳段每行印一次型別。兩個公開入口又重複定義。現在由 `MODULE_PAGES` 和 `api_members` 指向一份來源，保留所有匯入名。自 Griffe 靜態讀取簽名、預設值、`#:` 與欄位，不呼叫預設工廠。另以 `tests/test_dump_api.py` 匯入比對 49 個模型、207 欄、209 個可呼叫物件、403 個參數、170 個預設值及兩入口的 97、104 個名稱。欄位直接顯示所屬類別。行動版目錄可能選到附近的章節，保留框架行為。

以下每項都改了來源說明和[參考頁](../content/reference/index.md)。主要重現見 `tests/test_docs_reference.py` 與對應模組測試。其餘為編輯時用測試替身或教學外掛的觀察。

### 哪些檢查會通過卻仍不能用

- `runtime/interface.py:98` 高估 `isinstance`。方法全回字串仍可通過。`require_engine_protocol` 也只查特定宣告。`reference/protocol.md` 示範檢查同步回傳值。要驗證回傳 `None`，須用 `expected_type=type(None)`。`None` 本身會略過檢查。
- `plugins/discovery.py:67–80` 及 `ModelRegistry.create` 混淆能讀類別和能建構。無法讀類別的工廠仍可能建出實例。把 `my-engine/base` 登記為 `other/different`，建立也成功。合規才報 `properties_key_mismatch`。建議評估建立時是否也拒絕。`keys_by_engine` 能正規化大寫篩選字，`spec` 先驗格式。嚴格模式仍依 `on_conflict` 處理同提供者的重複鍵。
- `compliance.py:333–382` 漏掉預設會跳過無效入口點。非空註冊表用 `names=[]` 或只給不存在的名稱可能過。立即送出終止錯誤仍可通過橋接和序列檢查。讀 `config` 失敗可能跳出 `check_streaming_param_gating`。建議決定空篩選、設定失敗要不要轉為報告。
- 原 `contract/capabilities.py` 的 14 個 `role` 在產生頁只有型別和預設。依 C §3.3 與 RT §3.1，在類別說明指出六個可請求欄位，另說明特性和限制。用說話人標籤及關閉的時間戳驗證表單判斷。核對 HTML 的 281 個屬性與六個連結、`llms-full.txt` 和 `tests/test_dump_api.py` 的方法與屬性檢查。
- C R2、R6 下，`Capabilities.model_validate({"supported": True})` 輸出會保留這個鍵，查詢仍為假。非 `x_*` 的未知節點帶 `mode` 也可能多出計算值。規格與 `reference/capabilities.md` 區分查詢和轉送。要釐清未知資料與衍生鍵的優先序。
- `contract/language.py:184–207` 直接呼叫 `effective_language("DE", None, has_language_axis=False, runtime_override_supported=True)` 得 `"DE"`。驗證標籤只篩格式，`"auto"` 也過。`gate_params` 不處理候選。`contract/properties.py` 的 `sample_rate_accepted("any", -1)` 也為真。各頁補輸入前提與完整呼叫的不同步驟。

### 送出、等待和關閉

- `EngineBase.transcribe_async` 取消等候後，測試引擎仍在工作執行緒等訊號。`prepare` 與取得檔案分開。即使設定嚴格，工件檢查也可略過不支援的提示，實際請求才失敗。反過來，缺串流模式在兩種策略下都會失敗。修正 `contract/exceptions.py:191,484,596–612`，包括啟動失敗、同步橋關閉與重複讀取。
- `runtime/streaming.py:828–848,1002–1031` 的兩種歸約都無法驗證完整歷程。關閉後刪除、結束後加定稿都可能通過。未知段會讓 `reduce_event` 拋錯，`StreamReducer` 記診斷。補 `reference/events.md` 的替換與撤回。只留文字的 `closed` 會蓋掉先前的詞、時間、說話人。撤回語言來源也可能保留語言。建議補跨欄驗證，例 `gap_start=10, gap_end=5`。
- `TranscriptionSession.feed([a,b])` 後追加 c，引擎收到三塊，重播只有兩塊。手動 `send_audio` 在滿佇列等待，離開會話仍可能卡住。`_open` 失敗不呼叫 `_close`。教學用不可變來源、管理傳送工作與分段清理。建議決定是否統一快照和中斷策略。
- `SyncSession` 啟動時即開執行緒。兩個讀取者交替 `next` 拿到不同事件，提交時限 45 毫秒仍可等 80 毫秒。關閉超時可能只警告，`_close` 直接拋的 `TimeoutError` 則會蓋過區塊錯誤。`reference/sync.md` 列出差異。待決是否與非同步會話一樣拒絕第二位讀者。
- `_LifecycleGuard._record` 容量一連犯三次只留統計 1、2、3。代碼種類仍可增加。`DIAG_SUPERSEDE_NONCONTIGUOUS` 是該模組唯一未列入 `__all__` 的 `DIAG_*`。保留 ST §5 的代碼，是否匯出常數待議。

### 轉換可能丟失資訊

- `audio/resampling.py` 同率未轉也報 `fallback`。48 kHz 四幀轉 16 kHz，SciPy 給兩幀，內建法一幀。建議統一取整與未執行標記。`audio/wav.py` 的 `save_wav` 可保留雙聲道和空檔，`encode_array_to_wav_bytes` 先混音再數非有限值，拒絕空輸入。
- `runtime/config.py:1589–1633` 低估 `SerializeAsAny` 的型別檢查。依 `tests/test_config.py` 補上仍可能外洩的自訂 schema 與欄位複製。字串數字遇 `model_validate(..., strict=True)` 報 `int_type`，設定裡的 `strict` 只管請求。環境錯誤看 `details`，可能沒有單一 `param`。
- `contract/results.py:49` 的 `to_json_value` 只轉換模型。模型裡的 1 和 `"1"` 當鍵可合成同一鍵。孤立代理碼位能通過建構，送 JSON 失敗。`renderers._cues` 也可能因 `1e308` 秒轉毫秒而溢位。保留例外，待定文字和時間上界。

## 維護和歷史

- `CONTRIBUTING.md`、PR 範本與網站指南曾列錯工具，建站後才交代 Python。按 `ci.yml`、`canary.yml`、`.pre-commit-config.yaml` 和 `package.json` 排序。在乾淨副本安裝兩種 hook，測 uv 0.11.21、Node 24.22.3、pnpm 11.15.1、開發站及靜態站。`ruff format --check` 另查 Markdown，首輪補正七頁。
- `TERMINOLOGY.md` 的 segment 不一定有時間，詞才有。據 `contract/results.py` 修正。`STYLE.md` 與 `.vale/styles/README.md` 依 `scripts/fetch_vale.py` 補離線條件，保留 31 個詞條。上游由 `errata-ai/Google` 搬至 `vale-cli/Google`。用 GitHub 核對 v0.7.1 標籤下 36 份規則、字表、中繼資料和根目錄授權，39 份 Git 物件識別碼都相同。中文規格分章後同步 `scripts/vale.sh`，比對自測與舊錨點。
- `docs/compatibility-advisories.md:20` 把 [#40](https://github.com/standard-voice/standard_asr/pull/40) 的 07-05 提案當解除。依 `99a6088` 改為 2026-08-08，保留 07-15 更正。比對 Starlette 1.2.0、1.3.1 的 `testclient.py`、FastAPI 依賴和當時鎖檔。`CHANGELOG.md` 僅重寫未發行段，從已發佈版列實際變化。
- `RELEASING.md:7–19,163–194` 高估人工核准和重跑能力。依 `release.yml` 及 `scripts/release_index.py` 區分站外保護、證明包存在和主分支換版後的恢復。兩個獨立副本模擬 `0.2.0rc1` 和後加提交，選版正確，同一版 wheel 與 sdist 各自雜湊相同。基準 `prek` 報 `GHSA-5xjx-3w67-w9x9`。兩處 PyPA 動作由 v1.14.2 固定至 v1.14.3 的 `7245906`，核對 `action.yml`，通過 actionlint 和 zizmor。沒觸發發佈或改權限。
- `docs/internal/feat_plan/lazy-load.md` 曾建議不存在的 `--instantiate`。依 IC、AR 和 CLI 改為檢查步驟，保留舊稿入口。`legacy`、研究和提案加註日期及現況，特別指出早期 1.0/1.1 方案、語言比對、串流計時、#31、#69、#107。16 份加註稿移去導讀與基準逐位元組相同，21 份未動。

## 網站與驗收範圍

- 原 `README.md` 的 GitHub 書籤有 21 個，與 PyPI 上的 0.1.1 不同。依 [Warehouse 的選擇](https://github.com/pypi/warehouse/blob/7dc151045aed016c70239bed93aee5b565e17406/warehouse/utils/readme.py) 用 `readme-renderer[md]==46.0` 處理發行檔的說明。它會移除 `name`，13 個舊標題因此失去目標。保留 GitHub 用的 `name`，另給 PyPI 對應的 `user-content-` ID。wheel 和 sdist 渲染結果一致，37 個超連結、3 個徽章網址和 6 段範例完整。在本機用 375 和 1280 像素寬度各試 PyPI 原有的 20 個書籤。GitHub 用 Markdown 及標題規則在本機核對。沒有上傳。
- 原 `docs/site/app/layout.tsx` 需連 Google Fonts，遭拒。改用本機字型後才取得基準 23 頁與 1,200 個正文錨點。111 個協議標題跨頁，另修舊 MkDocs 四個失效目標。`section-moves.json`、API 別名和 `check-export.mjs` 保留舊址。實際用瀏覽器測跨頁、查詢字串及停用 JavaScript 時的連結。
- 改用正式 `fumadocs-ui`、原生靜態搜尋與頁面載入。移除 `@fumadocs/base-ui` 別名和舊授權豁免。試過的搜尋排序、導覽監聽和目錄改寫都已撤回。沒改框架。查 AI R7.1、LANG R3、ST §4.2、AR.1、IC.6 時，桌機和手機點編號十次都到對應段。直接按 Enter 可能先選整頁。
- 320 像素第一輪有 24 頁、50 處超寬。讓本站正文可折行，保留程式和表格內的水平捲動。用 Chromium 重測全站三種寬度，另比對手機與桌機的 17 個複製按鈕。只測 Linux 與模擬視窗，未測實體手機、Windows、macOS、GPU、真實雲端帳戶或各廠牌模型準確率。
- 公開 Markdown、網站首頁和維護入口有 42 處正式站連結，40 個不同目標，含 10 個片段。逐一對照本機成品。另抽查 28 個站外說明頁與徽章。PyPI 的兩頁可開，其餘 26 個連線被代理拒絕。另以 GitHub 核對外掛原始碼、授權、五筆 Starlette 公告、uv、Python Packaging、Warehouse 與 GitHub Docs 的相關來源。沒有驗證所有外部服務和舊影片。新範例的 `main` 連結要等合併才會有內容。

### 重跑驗收

- 以 `4a70a91` 為起點，對照 `git diff --name-only -z` 和清單。222 列涵蓋 133 份 Markdown 和全部修改檔。移除 docstring 後比對 `src/` 語法樹，38 個檔案有 359 段說明改動，執行內容相同。
- Linux，uv 0.11.21。`uv run pytest` 通過 3,011 項，行與分支覆蓋率 100%。另以獨立環境跑全部測試。鎖定版本的 3.11–3.14 和 3.13 配 NumPy 2.1 各過 3,011 項。3.10 鎖定及最低直接依賴含選用套件各過 2,985 項，跳過 15 項。3.10 只裝測試組，NumPy 1.26.0、Pydantic 2.5.0，過 2,717 項，跳過 256 項。CLI 教學新增 `&&` 後曾被測試當成參數。現在另查前後兩個模型鍵、條件與退出碼。拿掉條件、刪旗標、換錯鍵、傳錯參數都讓測試失敗。
- `uv lock --check`、Ruff、Vale 自測、actionlint、zizmor 均通過。60 頁有 117 段 Python。TR.1 和 ST §3 的片段由協議測試執行，其餘按前提組合，連可安裝的範例共 70 份檔案。一般 Pyright 檢查無錯。額外開嚴格模式後，兩份 PocketSphinx 範例的原生 `Decoder` 各有 28 個未知型別錯誤。沒有用假宣告壓掉。實際載入和轉錄另測。
- 專案 `uv run pyright` 檢查 96 個檔案，0 錯誤、43 警告。原版 91 個檔案也有 43 警告。依檔名、檢查規則和訊息首行逐筆比較，沒有增加或消失。
- Node.js 24.22.3、pnpm 11.15.1。依 [網站說明](../site/README.md#checks) 跑 lint、格式、四項用戶端測試、API 產生、型別和 `/standard_asr` 建置。另試無前綴部署。產生 78 頁、21 份舊址轉接頁。核對 HTML、搜尋和 `llms-full.txt`，1,362 個符號，交叉引用未解決數為零。故意破壞兩個搜尋目標、一個舊址、一個定義和一處 ID 唯一性，五次檢查都失敗。
- 2026-12-26 通過 `prek run --all-files`。以 Fumadocs 17.0.6、MDX 16.1.6 完成上述網站驗收。lychee 依 CI 離線檢查 7,823 項，排除 743 項，錯誤 0。Turbopack 對套件搜尋樣式 `::highlight(fd-search)` 報兩處警告。靜態輸出與實際查詢成功，未覆寫框架。17.0.7 和 MDX 16.1.7 當時發行不到一天，`pnpm install --frozen-lockfile` 報 `ERR_PNPM_MINIMUM_RELEASE_AGE_VIOLATION`。保留預設安全檢查。
