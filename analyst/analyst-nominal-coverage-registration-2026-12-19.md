# 分析師名目覆蓋率與熔斷登記（L4，定版）

作者：Claude 子代理寫碼，Muse 主代理驗證整合。
批准：**藍 2026-12-19 批准，2026-12-21（週一）起生效**。部署未批：
不 merge main、不部署正式站、不寫 Supabase、不切模型、不回填。
本文件取代 2026-12-19 登記草稿，名目值與熔斷判準照草稿凍結、未改值。
程式：`analyst/analyst_scoring_automation_2026_12_19.py` 的 `REGISTRATION`
（status=effective、nominal_coverage=0.70、
nominal_effective_from=2026-12-21），計分定義重用
`analyst/score_analyst.py`。

## 名目覆蓋率

- 簡報區間自 2026-12-21 起明示為 **70% 區間**：分析師簡報 cron
  （`taiex-analyst-daily`）輸出與紀錄欄位 `nominal_coverage=0.70`
  皆須明示「70% 區間」字樣；計分輸出同步明示。
  選 70% 而非 80/90% 是因現行平均寬度已 3.03% of base，更高名目需
  更寬區間、資訊量更低。
- 生效日（含）之後的 origin 才進覆蓋判定與全部熔斷；之前的 4 筆
  （2026-12-15~18，方向 3/4、區間 0/4）永遠只作描述，**不回套**、
  不計區間連續未命中與方向連錯。
- 判定沿用既有 30/60 規格：n=30 二項檢定 CI 不含名目值才判校準偏離，
  並同時看平均寬度（靠放寬換覆蓋不算數）；n=60 覆蓋落在名目二項 95%
  接受域（名目 70% 約 35–49/60）。

## 熔斷判準（事先凍結；改判準須新登記、舊樣本不回套）

| 熔斷 | 觸發 | 理由/誤報率 | 觸發動作（自動降級） |
|---|---|---|---|
| 區間連續未命中 | 生效後連續 5 筆未覆蓋 | 名目 70% 下機率 0.3^5=0.24% | 區間標「未校準」、暫停以區間定部位 |
| 方向連續 miss | 生效後連續 5 筆 miss | 方向真實命中率 60% 時 0.4^5≈1.0% | 方向標「熔斷中」、部位上限降至 0.25 以下 |
| 方向滾動低命中 | 生效後最近 20 筆 decided 命中 ≤7 | 60% 命中率下二項尾機率約 2% | 同上，並檢討方向邏輯 |
| 中樞輸 naive | 生效後最近 30 筆中樞 MAE/naive MAE >1.10 | 沿用 30 筆規格門檻 | 中樞改以收縮版呈現（須另登記收縮規則） |
| 管線 pending | 應計分無實際值 >2 筆 | 計分完整率規格 ≥95% 的前置警報 | 停止宣稱計分結果、先補實際值來源 |

- 恢復：觸發後連續 10 筆新樣本回到判準內，且經藍確認，才解除降級顯示。
- 熔斷只降級顯示，不刪紀錄、不改模型、不回填；觸發與恢復都 append
  進 ledger（`analyst/records/analyst_scoring_ledger.jsonl`，冪等、
  衝突不覆寫）。

## 每日計分（2026-12-21 起）

- 本地 Muse cron `taiex-l1l4-daily-scoring`：交易日收盤後（14:05）
  以 Fugle IX0001 收盤 quote 補當日 actual，跑計分器、append ledger、
  同步 records 回研究分支；熔斷觸發時在回報中明示降級動作，
  次日簡報依降級呈現。
- GitHub Actions workflow `.github/workflows/analyst-scoring-daily.yml`
  已寫入研究分支；schedule 只認 main 上的 workflow，藍批准把該檔加到
  main 後才會自動觸發，屆時本地 cron 停用避免雙寫。
- 實際收盤來源：Fugle IX0001 close（quote date 須等於 origin 且
  isClose，否則該日 pending 不假造）；2026-12-15~18 用既有
  KNOWN_ACTUALS（已知紀錄/Fugle 核對）。
