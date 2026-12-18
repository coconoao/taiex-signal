#!/usr/bin/env python3
"""05:00 前不鎖 formal 列時間窗防護自測（2026-12-16 01:04 跨午夜鎖列回歸）。"""
import sys
from datetime import date, datetime, timezone, timedelta
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "e1_run"))
import shadow_daily as sd
CST = timezone(timedelta(hours=8))
d = date(2026, 12, 16)
assert not sd.formal_lock_time_ok(datetime(2026,12,16,1,4,tzinfo=CST), d)
assert not sd.formal_lock_time_ok(datetime(2026,12,16,4,59,59,tzinfo=CST), d)
assert sd.formal_lock_time_ok(datetime(2026,12,16,5,0,0,tzinfo=CST), d)
assert sd.formal_lock_time_ok(datetime(2026,12,16,7,47,tzinfo=CST), d)
assert sd.formal_lock_time_ok(datetime(2026,12,16,8,30,7,tzinfo=CST), d)
print("test_shadow_time_guard: PASS")
