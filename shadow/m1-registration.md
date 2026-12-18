# E 組 M1 殘差隔日模型 shadow 登記（2026-12-14）

藍批准：**選 M1 殘差單模型進 shadow**；D 組夜盤版為長線、不動，正式模型不動。
登記檔：`shadow/m1-registration.json`（機讀凍結規格）；程式：`shadow/shadow_daily.py`。
本登記不含正式切換（需藍另行批准）、不含自動下單。

## 起算

- **start_origin：2026-12-15**，E 自此起算自己的 origins，與 D 同 origin 配對。
- **不回填 2026-12-14**：此前 `pred_e_m1_*` / `beta_e_m1_*` / `strong_e_m1_d1`
  為 null、`e_counts_as_origin=false`、`e_record_status=pre_start_excluded`。
- 休市日不產列；缺日註記、順延累計、不回填（沿用 shadow_daily 既有規則）。
- A–D 邏輯與欄位完全不因 E 加入而改變（改前/改後同 cache 逐欄比對驗證）。

## 凍結規格

- `model_version_e = ridge-direct-3session-v3-chips-shrink16+residual-m1-beta-txnight`
- 特徵（23 欄）：Xf 22 欄 + `has_night_session`；
  **排除**三欄夜盤報酬 `tx_night_ret` / `tx_night_open_gap` / `tx_night_intra_ret`
  （夜盤報酬只經 beta 項進入）。
- 目標：`r_h = y_h − beta_h · tx_night_ret · has_night_session`（has=0 列 beta 項為 0）。
- beta：逐期限 h=1,2,3 各自估計；僅訓練窗 `has_night_session=1`（且有限值）列，
  `y_h` 對 `tx_night_ret` 過原點 OLS，**clip[0, 1.5]**；
  可用列 ≤50 或分母為 0 時 fallback beta=1.0（同 dev M1）。
- 模型：Ridge **alpha=25**；StandardScaler **只 fit 訓練窗**；
  懲罰籌碼欄（`chips:`/`margin:`/`futures:`）**×16**、其餘含 `has_night_session` ×1
  （標準化後除以 sqrt(penalty)，同 B/D 的 E6 收縮）。
- 預測：`pred_e_m1_dh = beta_h · tx_night_ret(origin)`（origin has=0 時 beta 項=0）
  `+ Ridge 對 r_h 的預測`。
- 訓練窗與 A–D 同 `train_idx`（標籤成熟、purge h+EMBARGO、Xf 完整）；
  beta 與 scaler 都只用訓練窗，origin 列不進訓練。
- 夜盤缺失：0 + `has_night_session=0`，不 ffill、不假造（沿用 D 組規則）。
- 記錄欄位：`model_version_e`、`pred_e_m1_d1/d2/d3`、`beta_e_m1_d1/d2/d3`、
  `strong_e_m1_d1`（|pred| ≥ 0.5%）、`e_record_status`、`e_counts_as_origin`、
  `e_has_night_session`、`e_tx_night_ret`。

## dev 證據（僅登記動機，不計入判定）

`daily-logic-p0-refactor.md`（n=1,281，僅 d1）：M1 vs D（B0）MAE 改善 **+1.00%**、
block-bootstrap CI **[+0.10, +1.94]**、DA 71.3%、強 DA 85.3%@覆蓋 44%、
tradable 強淨 **+0.330%/筆**（D +0.324%）、beta 均值 0.893±0.035。
M3 stack 門票未全過判定 NO-GO 後，依事先寫明的合法路徑新登記單一候選 M1；
shadow 從零計數，已消耗 holdout 不用於任何選擇或判定。
d2/d3 dev 未驗證，以同一凍結構造記錄，主判定 d1、d2/d3 看非劣與平均。

## 判定（對照 D 組，同 origin 配對；改善% = 100·(MAE_D−MAE_E)/MAE_D）

- **60 origins：只判管線 + 非劣**。管線：配對完整 ≥55/60、覆蓋 ≥99%、
  08:30 前準時 ≥98%、look-ahead=0、計數列 E 欄位非 null 且 beta∈[0,1.5]。
  非劣：三期限平均改善 ≥−1.50%、單一期限 ≥−2.50%、d1 DA 下降 ≤2.5pp。
- **120–180 origins：判優勢**，全過才構成切換提案資格：
  平均改善 >0%、**d1 改善 >0%**、平均改善 bootstrap 95% CI 下界 >−0.50%、
  d1 DA 下降 ≤2.5pp、**tradable 強淨不退**
  （strong_e 集合 `sign(pred_e_m1_d1)·intra_d1 − 0.045%` 平均 ≥ strong_d 同口徑；
  同時報覆蓋率與多空分開 n/勝率/淨報酬；gap 段不可交易、不計入 tradable）。
- 判定點外每週只看管線與熔斷，不以期中績效調參或提前宣稱優勢。
- 未全過：維持 D 長線 + 正式不動，不得事後改選其他候選宣稱通過。

## 熔斷

20 日滾動 E vs D 三期限平均 MAE 惡化 >2.5%／strong_e 連錯 ≥5／
NaN 或 stale 連續 ≥2 日／look-ahead ≥1／beta 超出 [0,1.5]（規格違反）：
觸發即凍結 E 計數並通報藍；A–D 與正式模型照常。

## 變更與切換

改特徵/目標/beta 定義/alpha/懲罰/門檻/判定定義視同**重新起算**：
修訂本登記、訂新 start_origin、經藍批准，舊 origins 不併入新計數；
會改變預測值的 bug 修復同樣重新起算（起始日前修復除外）。
**正式模型切換需藍明確批准**；shadow 結果本身不切換正式站、不自動下單。
