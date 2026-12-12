"""重要人士言行/重大事件日曆 + 盤前事件風險燈號.

原則(誠實):
- 事件「內容/方向」盤前不可預測; 本模組不產生方向訊號.
- 可統計的是: 已排程事件前後波動放大、跳空風險、強訊號勝率衰減.
- 用途僅: 降訊號強度、擴大預測區間、提高不做/縮小部位門檻.
- 突發言行(未排程)只能事後標記, 嚴禁回填成盤前已知特徵(洩漏).

事件分級 severity 1-3:
 3 = FOMC決議+記者會 / 台灣央行理監事 / 台積電法說 / 美國總統重大政策宣布(事後)
 2 = Fed主席演講 / CPI·非農 / 金管會重大政策 / 總統公開談話(排程已知)
 1 = 一般官員演講 / 次要法說 / 例行記者會
"""
from __future__ import annotations
import csv, json
from dataclasses import dataclass, asdict
from datetime import date, datetime, timedelta
from pathlib import Path

HERE = Path(__file__).parent
SEED = HERE / "event_calendar_seed.csv"

@dataclass
class Event:
    event_date: str          # Asia/Taipei 日期 YYYY-MM-DD (影響台股的交易日口徑見 note)
    event_time_cst: str      # HH:MM CST, 未知填 ""
    actor: str               # Fed / 台灣央行 / 金管會 / 總統府 / 台積電 / 美國總統 ...
    category: str            # rate_decision/speech/earnings/macro/policy/unscheduled
    title: str
    severity: int            # 1-3
    scheduled: bool          # True=事前已知可作盤前特徵; False=突發,僅事後標記
    known_at_cst: str        # 何時得知此事件存在(防洩漏存證)
    source: str
    note: str = ""

def load_events(path: Path = SEED) -> list[Event]:
    rows=[]
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            r["severity"]=int(r["severity"]); r["scheduled"]=r["scheduled"].lower()=="true"
            rows.append(Event(**r))
    return rows

def risk_light(origin: date, events: list[Event], horizon_days: int = 3) -> dict:
    """盤前(origin 當日08:30)事件風險: 只用 scheduled 且 known_at < origin 的事件.
    回傳燈號與建議調整(起始值, 待 shadow/OOS 校準, 非已驗證參數)."""
    window=[e for e in events if e.scheduled
            and origin <= date.fromisoformat(e.event_date) <= origin+timedelta(days=horizon_days)
            and (not e.known_at_cst or e.known_at_cst[:10] < origin.isoformat())]
    sev=max((e.severity for e in window), default=0)
    # 起始規則(事先登記、待驗證): sev3 強訊號降一級+區間x1.3; sev2 區間x1.15
    adj={0:dict(light="green",strength_downgrade=0,interval_mult=1.0,size_mult=1.0),
         1:dict(light="green",strength_downgrade=0,interval_mult=1.05,size_mult=1.0),
         2:dict(light="yellow",strength_downgrade=0,interval_mult=1.15,size_mult=0.75),
         3:dict(light="red",strength_downgrade=1,interval_mult=1.30,size_mult=0.5)}[sev]
    return {"origin":origin.isoformat(),"max_severity":sev,
            "events":[asdict(e) for e in window], **adj,
            "disclaimer":"事件方向不可預測; 僅調整強度/區間/部位, 不改方向. 參數為起始值待OOS校準."}

if __name__=="__main__":
    import sys
    ev=load_events()
    origin=date.fromisoformat(sys.argv[1]) if len(sys.argv)>1 else date(2026,12,14)
    print(json.dumps(risk_light(origin,ev),ensure_ascii=False,indent=2))
