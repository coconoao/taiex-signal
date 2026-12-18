# 資料每日增量排程（廣度 / 基差·OI / 融資 / 夜盤）

日期：2026-12-12。藍授權自主推進。背景見 `data-backup-rebuild-plan.md`。
**不寫正式 Supabase、不改正式模型、不部署正式站**；只 commit 研究分支
`feat/chips-shrinkage-direct-ridge`（同 shadow/analyst 前例）。

## 結論先講

1. **排程分兩段**（夜盤盤後抓不到完整版，這是關鍵修正）：
   盤後 22:07 CST 抓廣度+基差/OI/法人+融資；盤前 06:17 CST 抓夜盤
   （夜盤 15:00–翌日 05:00，TAIFEX 以 origin 日 D 戳記，06:17 在
   05:00 收盤後、07:47 shadow 前）。各加一次冪等重試
   （23:37 / 07:07），Actions 排程延遲或來源晚公布都能吸收。
2. **本地增量已實跑驗證**（2026-12-12 週六，`--mode all` 128 秒 +
   `--mode night` 4 秒）：無新交易日正確冪等，三表列數/最大日期不變
   （廣度 2,176 列、基差 2,422 列、夜盤 2,338 列，皆至 2026-12-11），
   數值逐格不變（僅廣度最近 3 日 `fetched_at` 因強制重抓更新）。
   首個真增量日是 2026-12-14（週一）盤後/12-15 盤前，屆時看
   `incremental_log.jsonl` 的 `new_dates` 確認。
3. **修了三個增量 bug/缺口**（原本歷史建置腳本直接排程會壞）：
   - 廣度 FMTQIK 當月月檔快取永不刷新 → 新交易日永遠進不來。
     已修 `fetch_twse_breadth.py`：當月+前一月強制重抓。
   - 基差表融資依賴靜態 `e1_run/data/margin.csv`（至 2026-12-11 就斷）。
     新增官方 TWSE MI_MARGN 逐日增量 → `data-backup/margin_daily.csv`
     （種子沿用既有 margin.csv 3,404 列，之後只用官方端點；
     2026-12-10/11 與既有值逐格一致已驗證）。
   - 夜盤 driver 快取檔名含迄日、當月永不刷新且 END 寫死。
     編排器改抓當月+前月原始檔、重算近 14 日窗口合併，歷史列不動。
4. **已知外部限制（明示不假造）**：FinMind 無 token 目前回 402
   限流（2026-12-12 實測）。法人淨 OI 主來源是 TAIFEX 官方端點，
   FinMind 只是 3 年前補缺+交叉核對，402 時以快取續行並在
   status 記 warning；不影響當日新列完整性。融資已改官方端點，
   不再受 FinMind 限流影響。

## 1. 排程設計

| 段 | 時間 (CST) | cron (UTC) | 內容 | 可用時點依據 |
|---|---|---|---|---|
| 盤後主跑 | 週一–五 22:07 | `7 14 * * 1-5` | 廣度、基差/OI/法人、融資 | 廣度 15:30 定版；基差表整列保守 21:30；22:07 留公布緩衝 |
| 盤後重試 | 週一–五 23:37 | `37 15 * * 1-5` | 同上（冪等） | 吸收來源晚公布/Actions 延遲；下次使用是隔日 07:47，不趕 |
| 夜盤主跑 | 週一–五 06:17 | `17 22 * * 0-4` | TX 夜盤特徵（origin=當日） | 夜盤 05:00 結束；06:17 給 TAIFEX 下載檔緩衝 |
| 夜盤重試 | 週一–五 07:07 | `7 23 * * 0-4` | 同上（冪等） | 仍在 07:47 shadow 之前 |

- 假日：腳本以來源回應判定（FMTQIK 交易日清單、MI_MARGN stat、
  夜盤 `has_night_session`），無新列即 no-op commit 跳過，不假造。
  週六日不排（週五夜盤戳記為週一 origin，週一 06:17 抓到）。
- 與既有排程關係：shadow/analyst 07:47 不動；本排程夜盤段在它之前
  更新 `tx_night_features.csv` 供研究/核對（shadow 內部計算不依賴
  此檔，兩者可交叉核對）。commit 同研究分支，push 前 rebase 重試，
  concurrency group 獨立、cancel-in-progress=false。

## 2. 增量機制（raw 快取 + 續跑）

編排器 `data-backup/incremental_update.py --mode postmarket|night|all`：

- **廣度**：`fetch_twse_breadth.py --start 2018-01-01 --refresh-recent-days 3`
  全表由 raw 快取重建（2,284 檔），只真抓當月/前月 FMTQIK +
  最近 3 日 MI_INDEX（吸收官方修正）。429 立即停、靠快取續跑。
- **基差/OI**：`fetch_taifex_basis_oi.py --margin-csv margin_daily.csv`
  當月 TAIFEX 四端點+當年 FinMind 重抓、其餘快取；全表重建不截斷歷史。
- **融資**：MI_MARGN 逐日補缺（raw 存 `raw/twse_margin/`），
  非交易日 stat≠OK 記 `no_data` 明示，不 ffill。
- **夜盤**：當月+前月 TX 原始檔重抓覆寫 `tx_night_cache/`，
  `build_features` 口徑不變，只合併近 14 日窗口。
- **raw 快取必須 commit 到研究分支**（約 23MB + 夜盤 5.5MB，種子一次）：
  這是備援本體（官方改版可由快取重建），且沒快取 Actions 每次會
  重抓 2017 年起全歷史、必被限流。每日 diff 小（當月月檔+新日檔，
  FinMind 當年 json 約 0.5MB/日改寫為最大項）。不用 actions/cache
  （會被 evict、不是備援）、不用 LFS（量級不需要）。

## 3. 存證（feature_available_at）

- 逐列既有欄不變：廣度 `feature_available_at_cst`=D 15:30 + 逐列
  `fetched_at`；基差/融資 =D 21:30；夜盤 =D 08:30（保守，實際
  06:17 已抓到）。歷史回補 lag 規則不變（見 rebuild plan §1）；
  即時管線起的實際抓取時間由下兩項存證，累積後才評估放寬 lag。
- `data-backup/incremental_status.json`：最近一次 run 全貌。
- `data-backup/incremental_log.jsonl`：append-only，每 run 一列
  （started/finished CST、每表 before/after 列數與最大日期、
  新增日期、warnings/failures、最新列 feature_available_at）。
  這是「當天幾點抓到什麼」的證據鏈，隨 commit 進研究分支。

## 4. 失敗告警（明示不假造）

- 編排器 exit≠0 條件：子腳本失敗、列數縮水、重複日期、
  最大日期落後 >4 日曆天（stale）。Workflow job 紅燈 =
  GitHub 預設通知；status 同步寫入 Step Summary + artifact。
- warning（exit 0 但明示）：假日/來源未公布（max_date 落後 1 日）、
  最新列關鍵欄 null、子腳本 manifest failures（如 FinMind 402）、
  夜盤 origin 當日 `has_night_session=0`、融資 `no_data` 日期。
- 缺值規則：保持缺失；夜盤沿用 0+`has_night_session=0` 慣例；
  禁止 ffill/媒體數字回填（融資維持率等不可得項同 rebuild plan §1.3）。
- 失敗後續跑：重試段自動再跑；手動 `workflow_dispatch` 選 mode；
  快取使重跑只補缺口。429 不繞道，等下一段。

## 5. 本地實跑驗證（2026-12-12）

```
python3 data-backup/incremental_update.py --mode all   # 128s, exit 0
python3 data-backup/incremental_update.py --mode night # 4s, exit 0
```
週六無新交易日：三表列數/最大日期/數值不變（逐格比對，僅廣度
最近 3 日 fetched_at 更新）；margin_daily.csv 種子建立 3,404 列至
2026-12-11；MI_MARGN 2026-12-10/11 官方值與既有 margin.csv 一致；
FinMind 402 三筆 failures 正確落入基差 manifest（編排器已改為
轉記為 warning）。workflow yml 已過 YAML 解析。
未驗證：真增量日（12-14 盤後首跑看 new_dates）、TAIFEX 夜盤檔
05:00 後實際上線時刻（06:17/07:07 雙段吸收，log 存證實際抓到時間）。

## 6. 待 parent 瀏覽器步驟（workflow 上 main）

connector 推不了 workflow 檔，比照 shadow/analyst 前例走網頁版：

1. **先把資料檔推上研究分支** `feat/chips-shrinkage-direct-ridge`
   （connector 可推，非 workflow 檔），路徑與 workspace 一致：
   `data-backup/`（含 `incremental_update.py`、修過的
   `fetch_twse_breadth.py`、`margin_daily.csv`、三表 CSV+manifest、
   `raw/` 全部快取）、`tx_night_features.csv`、`tx_night_cache/`、
   `fetch_taifex_night_gemini.py`。raw 種子約 28MB，網頁上傳不適合，
   建議 connector 分批推或本地 git push 該分支（只推研究分支）。
2. **網頁版加 workflow 到 main**：GitHub repo → `.github/workflows/`
   新增 `data-incremental.yml`，內容 = workspace
   `data-incremental-workflow.yml` 全文（schedule 只註冊 main）。
3. **手動驗證**：Actions → Data incremental update → Run workflow
   （mode=all）→ 確認綠燈、Step Summary 有 status、研究分支出現
   `data: incremental update (all)` commit（或 no delta 訊息）。
4. 之後四段排程自動跑；12-14 盤後檢查 log 的 `new_dates` 含
   2026-12-14、12-15 盤前夜盤 origin 2026-12-15 `has_night=1`。

## 7. 檔案清單

- 編排器：`data-backup/incremental_update.py`（新）
- 融資增量：`data-backup/margin_daily.csv`（新）+ `raw/twse_margin/`
- 存證：`data-backup/incremental_status.json`、`incremental_log.jsonl`（新）
- 修正：`data-backup/fetch_twse_breadth.py`（FMTQIK 當月/前月重抓）
- Workflow 草案：`data-incremental-workflow.yml`（待網頁版上 main）
- 本文件：`data-incremental-schedule.md`
