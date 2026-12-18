# Shadow 計數註記（2026-12-17 藍定版）

2026-12-16 formal 列於台北 01:04 鎖定，夜盤未收完（05:00 結束），
D/E 夜盤特徵零填（`e_has_night_session=0`、`night_missing_zero_indicator`）。

藍 2026-12-17 決定：
- A/B/C：2026-12-16 照算（第 1 筆），2026-12-17 為第 2 筆。
- D/E：2026-12-16 該筆不計配對判定，2026-12-17 起算（第 1 筆完整夜盤）。
- append-only 原列不改寫；判定/配對統計讀取時依本註記排除 D/E 12/16。
- 防護：台北 05:00 前不鎖 formal 列（`formal_lock_time_ok`，見 shadow_daily.py）。
