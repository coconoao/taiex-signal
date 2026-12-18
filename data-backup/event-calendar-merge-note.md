# 併入 data-backup-rebuild 計畫：重要人士言行事件
（rebuild 主計畫由另一工作線撰寫中，本檔供其合併，避免覆寫）
- 新增資料集 event_calendar：官方日曆抓取（Fed/央行/BLS/台積電IR/MOPS），
  raw 快取 + known_at 存證 + severity 1-3 + scheduled 旗標。
- 歷史回補 FOMC/央行/台積電法說日期，OOS 驗證事件窗波動/強訊號衰減。
- 盤前風險燈號進 shadow 並行記錄，凍結規則見 key-person-events.md。
- GUI 事件燈號卡與強訊號降級合併呈現。
- 禁：言行情緒方向分、突發事件回填盤前特徵。
