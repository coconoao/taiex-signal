#!/usr/bin/env python3
"""分析師 AI 辯論層 v1：多方 AI vs 空方 AI -> 裁判整合。

誠實邊界：
- 本檔是確定性「辯論引擎」（證據加權、反駁規則、裁判收縮），可在
  GitHub Actions 雲端跑，不需要 LLM，也不假稱訓練了大模型。
- LLM 版多/空/裁判用 prompts/ 下的提示詞，由分析師 cron 派
  GPT/Gemini/Claude 輪替擔任，產出同 schema 的 debate 欄位；
  LLM 缺席時本引擎輸出並標明 engine="deterministic"。
- 權重在 weights.json，事先登記、版本化；改權重 = 新版本 +
  shadow 重新起算，禁止事後偷改（見 analyst-ai-system.md）。
- 裁判永不翻轉模型方向：衝突高時只收縮幅度、降可信度、降部位，
  最多降為中性。翻方向需 shadow 前瞻證據 + 藍批准。
"""
from __future__ import annotations
import argparse, json, math
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TZ = ZoneInfo("Asia/Taipei")
HERE = Path(__file__).resolve().parent


def load_weights() -> dict:
    return json.loads((HERE / "weights.json").read_text(encoding="utf-8"))


def _score(items: list, w: dict) -> tuple[float, list]:
    """單邊證據分數：每項 cap 防單一證據灌爆，來源權重事先登記。"""
    cap = w["item_cap"]
    scored = []
    for e in items:
        v = e.get("value")
        if not isinstance(v, (int, float)):
            continue
        src = str(e.get("source", ""))
        sw = 1.0
        for prefix, weight in w["source_weights"].items():
            if src.startswith(prefix):
                sw = weight
                break
        s = min(abs(v), cap) * sw
        scored.append({**e, "debate_score": round(s, 4)})
    scored.sort(key=lambda x: -x["debate_score"])
    return round(sum(x["debate_score"] for x in scored), 4), scored


def _rebuttal(own: list, opp: list, opp_score: float, side: str) -> list[str]:
    """反駁規則：集中度、證據單薄、對方最強證據未被回應。"""
    out = []
    if not opp:
        out.append(f"{side}：對方無量化證據，論點不成立。")
        return out
    top_share = opp[0]["debate_score"] / opp_score if opp_score else 0
    if top_share > 0.6:
        out.append(f"{side}：對方論點 {top_share:.0%} 集中於單一證據"
                   f"（{opp[0].get('note')}），單點失效即全盤崩解。")
    if len(opp) <= 2:
        out.append(f"{side}：對方僅 {len(opp)} 項證據，廣度不足。")
    if own and opp and own[0]["debate_score"] > opp[0]["debate_score"] * 1.5:
        out.append(f"{side}：我方最強證據（{own[0].get('note')}）"
                   f"強度逾對方最強 1.5 倍。")
    if not out:
        out.append(f"{side}：對方證據分布尚稱分散，無明顯結構弱點，"
                   f"但強度未壓過我方。")
    return out


def run_debate(brief: dict, w: dict | None = None) -> dict:
    w = w or load_weights()
    ev = brief.get("evidence") or {}
    bull_score, bull_items = _score(ev.get("bull") or [], w)
    bear_score, bear_items = _score(ev.get("bear") or [], w)
    total = bull_score + bear_score
    net = bull_score - bear_score
    conflict = (min(bull_score, bear_score) / total) if total else 0.0

    model = brief.get("model") or {}
    ret = model.get("d1_predicted_return_pct")
    light = brief.get("event_light") or {}
    red = light.get("light") == "red" or light.get("max_severity") == 3

    # 裁判：收縮係數只由衝突與逆勢證據決定（事先登記公式）
    shrink = 1.0
    reasons = []
    if conflict >= w["conflict_high"]:
        shrink *= w["shrink_conflict_high"]
        reasons.append(f"多空衝突比 {conflict:.2f} 高，幅度收縮")
    elif conflict >= w["conflict_mid"]:
        shrink *= w["shrink_conflict_mid"]
        reasons.append(f"多空衝突比 {conflict:.2f} 中等，幅度小幅收縮")
    opposing = bear_score if (ret or 0) > 0 else bull_score
    supporting = bull_score if (ret or 0) > 0 else bear_score
    if ret and opposing > supporting:
        shrink *= w["shrink_opposing_stronger"]
        reasons.append("逆模型方向證據強於順向，額外收縮（不翻方向）")
    if red:
        shrink *= w["shrink_event_red"]
        reasons.append("事件紅燈，幅度收縮、部位減半")

    adjusted = round(ret * shrink, 4) if isinstance(ret, (int, float)) else None
    if brief.get("status") == "unavailable" or adjusted is None:
        verdict_dir = None
    elif abs(adjusted) < w["neutral_band_pct"]:
        verdict_dir = "中性"
    else:
        verdict_dir = "偏多" if adjusted > 0 else "偏空"

    # 可信度：只能下修證據層上限
    cred = brief.get("credibility", "low")
    if conflict >= w["conflict_high"] and cred == "medium":
        cred = "low"
        reasons.append("衝突高，可信度降為低")
    size_mult = round(shrink * (0.5 if red else 1.0), 3)

    return {
        "engine": "deterministic",
        "weights_version": w["version"],
        "bull": {"score": bull_score, "top_evidence": bull_items[:3],
                 "claim": f"多方總分 {bull_score:.2f}，{len(bull_items)} 項證據"},
        "bear": {"score": bear_score, "top_evidence": bear_items[:3],
                 "claim": f"空方總分 {bear_score:.2f}，{len(bear_items)} 項證據"},
        "rebuttals": {
            "bull_rebuts_bear": _rebuttal(bull_items, bear_items, bear_score, "多方反駁"),
            "bear_rebuts_bull": _rebuttal(bear_items, bull_items, bull_score, "空方反駁"),
        },
        "judge": {
            "net_score": round(net, 4),
            "conflict_ratio": round(conflict, 4),
            "model_return_pct": ret,
            "shrink_factor": round(shrink, 4),
            "adjusted_return_pct": adjusted,
            "direction": verdict_dir,
            "credibility": cred,
            "position_size_mult": size_mult,
            "reasons": reasons or ["多空證據與模型方向一致，無收縮"],
            "invalidation": [
                "盤中指數反向穿越前日收盤且量能放大，裁決失效",
                "重大事件/重要人士突發言行，裁決失效、部位歸零重評",
                "跳空已實現預測幅度 80% 以上，不追價",
            ],
        },
        "debated_at": datetime.now(TZ).isoformat(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--brief", default=str(HERE / "analyst.json"))
    ap.add_argument("--out", default="", help="預設覆寫 brief 檔並加入 debate 欄位")
    a = ap.parse_args()
    brief = json.loads(Path(a.brief).read_text(encoding="utf-8"))
    brief["debate"] = run_debate(brief)
    out = Path(a.out or a.brief)
    out.write_text(json.dumps(brief, ensure_ascii=False, indent=2), encoding="utf-8")
    j = brief["debate"]["judge"]
    print(json.dumps({"origin": brief.get("origin_date"),
                      "bull": brief["debate"]["bull"]["score"],
                      "bear": brief["debate"]["bear"]["score"],
                      "judge": j}, ensure_ascii=False))


if __name__ == "__main__":
    main()
