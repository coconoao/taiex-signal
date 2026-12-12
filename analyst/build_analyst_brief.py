#!/usr/bin/env python3
"""分析師簡報證據層（確定性、可在 GitHub Actions 雲端跑，無 LLM、無假數據）。

兩層架構：
  1. 證據層（本檔）：機械彙整 signals.json / news.json / 事件日曆，
     產出 analyst.json 的 evidence / event_light / credibility 上限。
  2. 判斷層（Muse 分析師 cron，07:47）：讀證據層輸出，補 judgment 欄位
     （方向裁決、多空權衡、失效條件）後同路徑發布。
判斷層缺席時 status="evidence_only"，可信度封頂 medium，GUI 明示。
來源缺失/示範/過期 -> status="unavailable" 或 credibility="low"，不硬給方向。
"""
from __future__ import annotations
import argparse, json, sys
from datetime import date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Taipei")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "data-backup"))
try:
    from event_calendar import load_events, risk_light
except Exception:  # 事件模組缺席不擋簡報，燈號標 unknown
    load_events = risk_light = None


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def evidence_from_signals(s: dict | None) -> tuple[list, list, dict]:
    bull, bear, model = [], [], {}
    if not s:
        return bull, bear, model
    f = s.get("forecast") or {}
    sessions = f.get("sessions") or []
    d1 = sessions[0] if sessions else {}
    model = {
        "model_version": f.get("model_version"),
        "asof": f.get("asof") or s.get("asof"),
        "base_close": f.get("base_close"),
        "d1_predicted_return_pct": d1.get("predicted_return_pct"),
        "d1_forecast_close": d1.get("forecast_close"),
        "target_date": d1.get("target_date"),
        "prob_up": s.get("prob_up"),
        "demo": bool(s.get("demo")),
    }
    for name, v in (s.get("layers") or {}).items():
        if isinstance(v, (int, float)) and abs(v) >= 0.05:
            (bull if v > 0 else bear).append(
                {"source": f"signals.layers.{name}", "value": v,
                 "note": f"{name}層貢獻 {v:+.3f}"})
    for feat in (s.get("features") or [])[:5]:
        c = feat.get("contrib")
        if isinstance(c, (int, float)) and abs(c) >= 0.1:
            (bull if c > 0 else bear).append(
                {"source": "signals.features", "value": c,
                 "note": f"{feat.get('name')} 貢獻 {c:+.3f}"})
    return bull, bear, model


def evidence_from_news(n: dict | None) -> tuple[list, list]:
    bull, bear = [], []
    agg = (n or {}).get("agg") or {}
    for key, label in (("next_day", "新聞隔日綜合分數"), ("next_week", "新聞一週綜合分數")):
        m = (agg.get(key) or {}).get("mean")
        if isinstance(m, (int, float)) and abs(m) >= 0.05:
            (bull if m > 0 else bear).append(
                {"source": f"news.agg.{key}", "value": m, "note": f"{label} {m:+.2f}（僅供參考）"})
    return bull, bear


def build(origin: date, signals_path: Path, news_path: Path) -> dict:
    now = datetime.now(TZ)
    s, n = load_json(signals_path), load_json(news_path)
    bull, bear, model = evidence_from_signals(s)
    nb, nr = evidence_from_news(n)
    bull, bear = bull + nb, bear + nr

    light = {"level": "unknown", "severity": None, "events": []}
    if load_events and risk_light:
        try:
            light = risk_light(origin, load_events())
        except Exception as e:
            light = {"level": "unknown", "severity": None, "events": [], "error": str(e)}

    # 可信度上限（事先登記規則 v1，待 shadow 校準；判斷層只能下修不能上修）
    reasons, cap = [], "medium"  # 證據層封頂 medium；high 需判斷層+shadow 驗證
    if not s or model.get("d1_predicted_return_pct") is None:
        status, cap = "unavailable", "low"
        reasons.append("正式模型預測缺失，不給方向")
    elif model.get("demo"):
        status, cap = "unavailable", "low"
        reasons.append("signals.json 為示範資料")
    else:
        status = "evidence_only"
        asof = model.get("asof")
        if asof:
            try:
                age = (origin - date.fromisoformat(str(asof)[:10])).days
                if age > 4:
                    cap = "low"; reasons.append(f"模型資料日期 {asof} 距 origin {age} 天，過期")
            except ValueError:
                cap = "low"; reasons.append("模型資料日期無法解析")
        agree = len(bull) - len(bear)
        ret = model["d1_predicted_return_pct"]
        if ret and ((ret > 0) != (agree > 0)) and abs(agree) >= 2:
            cap = "low"; reasons.append("模型方向與證據多空計數衝突")
        if light.get("max_severity") == 3 or light.get("severity") == 3:
            reasons.append("事件紅燈：強訊號降一級、區間放大、部位減半（起始規則）")
            if cap == "medium":
                cap = "low"
    ret = model.get("d1_predicted_return_pct")
    direction = None if status == "unavailable" or ret is None else (
        "偏多" if ret > 0.05 else "偏空" if ret < -0.05 else "中性")
    return {
        "schema_version": 1,
        "origin_date": origin.isoformat(),
        "generated_at": now.isoformat(),
        "generated_by": "evidence-layer(build_analyst_brief.py)",
        "status": status,  # evidence_only | analyst_judgment | unavailable
        "direction": direction,
        "credibility": cap,  # low | medium | high（high 僅判斷層+驗證後）
        "credibility_reasons": reasons,
        "model": model,
        "evidence": {"bull": bull, "bear": bear},
        "event_light": light,
        "judgment": None,  # Muse 分析師 cron 補：{verdict,rationale,invalidation[],position_note,analyst_id,locked_at}
        "invalidation": [],  # 判斷層填；證據層不假造門檻
        "disclaimer": "研究參考，不構成投資建議；真錢操作前看可信度與失效條件。",
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--origin", default=datetime.now(TZ).date().isoformat())
    ap.add_argument("--signals", default="signals.json")
    ap.add_argument("--news", default="news.json")
    ap.add_argument("--out", default="analyst.json")
    ap.add_argument("--append-record", default="",
                    help="append-only JSONL 路徑（同 origin 已存在則不重複寫）")
    a = ap.parse_args()
    brief = build(date.fromisoformat(a.origin), Path(a.signals), Path(a.news))
    try:  # 多空辯論（確定性引擎；LLM 辯手由分析師 cron 補，缺席明示 engine）
        sys.path.insert(0, str(HERE))
        from debate import run_debate
        brief["debate"] = run_debate(brief)
    except Exception as e:
        brief["debate"] = None
        brief["credibility_reasons"].append(f"辯論層未產出：{e}")
    Path(a.out).write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
    if a.append_record:
        p = Path(a.append_record); p.parent.mkdir(parents=True, exist_ok=True)
        existing = p.read_text(encoding="utf-8") if p.exists() else ""
        if f'"origin_date": "{a.origin}"' not in existing:
            with p.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(brief, ensure_ascii=False) + "\n")
    print(json.dumps({k: brief[k] for k in
          ("origin_date", "status", "direction", "credibility")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
