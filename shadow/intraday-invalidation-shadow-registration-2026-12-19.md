# 盤中失效 shadow 對帳登記（L1，定版）

作者：Claude 子代理寫碼，Muse 主代理驗證整合。
批准：**藍 2026-12-19 批准，2026-12-21（週一）起生效**。部署未批：
不 merge main、不部署正式站、不寫 Supabase、不切模型、不回填歷史列。
本文件取代 2026-12-19 登記草稿，判準照草稿凍結、未改值。

## 登記內容

- 盤中**每 5 分鐘只記錄**：五組 A–E 各一列 append-only 落
  `shadow/records/intraday_invalidation_shadow.jsonl`。
- **不否決**盤前訊號、**不上畫面**、不產生反向操作建議；失效旗標
  只是「勿依原方向追價／加碼」的風險提示（文案禁令由測試鎖定）。
- 程式：`shadow/intraday_invalidation.py`（三條件：翻黑/翻紅、整數
  關卡、跳空回吐 >50%）、`shadow/intraday_invalidation_shadow.py`
  （落列格式 `intraday-invalidation-shadow/1`、計分、`REGISTRATION`
  status=effective、effective_from=2026-12-21）、
  `shadow/intraday_poller.py`（排程入口）。
- 資料來源：Fugle IX0001 quote（openPrice 必備；缺 open 時 gap 條件
  只列 provisional、不進主判準）；五組 pred 取當日
  `shadow/records/shadow_daily.jsonl` formal 列（A–D `pred_*_d1`、
  E `pred_e_m1_d1`、`base_close` 為昨收）。當日 formal 列缺席或
  quote 日期不符時不落列、不假造。stale（>180s）/no_edge 列照落
  但不觸發。

## 目的

三條件門檻是起步值、未經分鐘級驗證。本登記要回答：
**首次觸發失效後，剩餘段是否真的比未觸發時差？**
本地回測警示（`intraday-correction-backtest.md`）：overshoot 觸發後
剩餘段平均仍同向 +0.491%（n=161），只有 adverse_break（n=18）
平均逆向；故失效旗標預設只是風險提示，**不是反向操作訊號**。

## 計分口徑（事先凍結，改口徑 = 重新登記）

- 單位：origin × group 的**首次有效觸發事件**（非逐列，避免自相關灌水）。
- 觸發後剩餘段 = close/首次觸發價 − 1；同向剩餘 = direction × 剩餘段；
  延續率 = 同向剩餘 >0 比例；假觸發 = 剩餘段同向且收盤仍在昨收同向側。
- 對照組：同日同組全日未觸發者，09:05 檢查點（首列 ts ≥09:05）起算剩餘段。
- 分組/分條件碼（by_group/by_code）只作診斷，不作採用判準（防多重挑選）。
- 收盤價另檔記錄來源，不回寫改列。

## 判準（事先凍結）

累積 **≥60 交易日且首次觸發事件 ≥30**（五組 pooled）後才判定：

- **GO**（旗標有區分力，可呈現為失效警示）：觸發組平均同向剩餘比對照組
  低 ≥0.20pp，且 origin 叢集 bootstrap（同日五組一起重抽，2,000 次，
  seed 20261219）95% CI（觸發−對照）上界 <0。
- **NO-GO**：未達上述任一項。旗標維持呈現警示，不得否決盤前訊號、
  不得寫成反向建議；門檻調整須新登記、不得在同一批資料上調完再判。
- 未達樣本門檻：`INSUFFICIENT`，不下任何有效性結論（計分器自動輸出）。

**熔斷**：若假觸發率在 ≥30 事件後仍 >60%，提前降級呈現（只顯示狀態、
不顯示失效字眼），不等 60 日；計分器輸出 `CIRCUIT_BREAKER_DOWNGRADE`。

## 排程（2026-12-21 起）

- 本地 Muse cron `taiex-intraday-invalidation-shadow`：交易日 08:55
  啟動 poller `--loop`（Fugle connector helper），09:00–13:30 每
  5 分鐘一版；收盤後 cron `taiex-l1l4-daily-scoring` 計分並同步
  records 回研究分支。部署未批期間以本地為準。
- GitHub Actions workflow `.github/workflows/intraday-invalidation-shadow.yml`
  已寫入研究分支；schedule 只認 main 上的 workflow，藍批准把該檔加到
  main 後才會自動觸發，屆時本地 cron 停用避免雙寫（poller 冪等，
  同 slot 不重複落列）。

## 已知限制

- 同日五組 pred 高度相關，pooled 事件有效樣本小於名目 n；
  叢集 bootstrap 處理同日相關，但跨日 regime 相關未處理。
- 對照組 09:05 檢查點與觸發時點不同（觸發多在盤中），剩餘段長度不同；
  判讀時須併看觸發時點分佈，不可只看平均差。
- 整數關卡條件無先驗證據；by_code 診斷若顯示其假觸發率顯著高於其他碼，
  處置是新登記移除/調整，不是事後改判準。
- Actions schedule 有延遲/掉版可能；本地 cron 亦可能因 VM 狀態缺版。
  缺版不補造，計分以實際落列為準並揭露缺口。
