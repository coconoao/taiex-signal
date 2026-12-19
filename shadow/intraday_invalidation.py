#!/usr/bin/env python3
"""盤中失效條件模組（taiex-signal）— GPT 包的本地對照版，Claude 子代理寫。

定位：藍自己操作參考、**不自動下單**、不產生反手/追價訊號。
盤前訊號是主體，盤中只回答三件事：
  1. 現在與盤前方向同向嗎（alignment_status）？
  2. 指定失效條件觸發了嗎（翻黑/翻紅、整數關卡失守或站回、跳空回吐 > 50%）？
  3. 還剩多少預測空間（remaining space，乘法分解，與 intraday_correction.py 同式）？

與既有 intraday_correction.py 的分工（不重複、不取代）：
  - intraday_correction.py：燈號/機率/區間/遲滯/Fugle 輪詢骨架，
    失效碼 overshoot / adverse_break / open_reversal。
  - 本模組：dispatch 指定的三個「給人看的」失效條件，純函數、無 IO、
    無時鐘依賴（時間由參數傳入），可被 Poller 每分鐘呼叫、5 分鐘版落 shadow。
    兩者可並行輸出；本模組不改燈號、不覆寫 correction 結論。

重要口徑（本地回測 intraday-correction-backtest.md 的教訓）：
  失效 ≠ 反向訊號。開盤檢查點 overshoot 觸發後剩餘段平均仍同向 +0.491%
  （n=161）；只有 adverse_break（n=18）平均逆向。故本模組輸出的是
  「原論點風險旗標」，呈現文案只能寫「勿依原方向追價/加碼」，
  不得寫成「反手做空/做多」。三條件本身未經分鐘級回測驗證，
  門檻是預先寫死的起步值，須靠 shadow 對帳（見報告）。

只用標準函式庫（Python 3.10+）。無網路、無檔案、無密鑰。
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Optional

__all__ = [
    "InvalidationConfig",
    "DEFAULT_CONFIG",
    "ConditionResult",
    "InvalidationResult",
    "remaining_space",
    "round_levels",
    "gap_retracement_fraction",
    "evaluate_invalidation",
]

# 同向狀態（字串常數，方便 JSON / shadow 直接用）
STATUS_ALIGNED = "aligned"          # 現價在昨收同向側、未觸發失效
STATUS_FLAT = "flat"                # 現價 = 昨收（或盤前無邊際見 no_edge）
STATUS_AGAINST = "against"          # 現價在昨收逆向側，但未達失效門檻組合
STATUS_INVALIDATED = "invalidated"  # 任一失效條件「現在」觸發
STATUS_NO_EDGE = "no_edge"          # |盤前預測| 太小，失效判斷無意義
STATUS_STALE = "stale"              # 資料過舊，數字不可依（條件仍計算供對帳）

# 失效條件代碼
CODE_FLIP = "flip_against_prev_close"   # 翻黑（預測多）/ 翻紅（預測空）
CODE_ROUND = "round_number_lost"        # 整數關卡逆向失守 / 同向整數站不穩被站回
CODE_GAP_RETRACE = "gap_retracement_gt_50pct"  # 跳空回吐 > 50%


@dataclass(frozen=True)
class InvalidationConfig:
    """門檻集中在此，預先寫死的起步值、非回測調出的最優值。

    改門檻須先登記 shadow 判準再改，不要在呼叫端散落 magic number。
    """

    min_pred_edge: float = 0.0015       # |pred| < 0.15% → no_edge（同 correction 模組）
    round_step: float = 1000.0          # 整數關卡間距（TAIEX 千點關卡；500 可設定）
    gap_retrace_threshold: float = 0.50  # 跳空回吐比例 > 50% 觸發（嚴格大於）
    min_gap_for_retrace: float = 0.002  # 同向跳空 < 0.2% 時回吐比例噪訊大 → 不適用
    flip_buffer: float = 0.0            # 翻黑緩衝：逆向超過此幅度才算失效（預設 0=一翻即失效；
                                        # shadow 若證明細翻多為噪訊，登記後才可調大）
    stale_after_sec: float = 180.0      # 資料延遲 > 180 秒 → stale（同 correction 模組）

    def validate(self) -> None:
        assert 0 < self.min_pred_edge < 0.05
        assert self.round_step > 0
        assert 0 < self.gap_retrace_threshold < 1
        assert 0 <= self.min_gap_for_retrace < 0.05
        assert self.stale_after_sec > 0
        assert 0 <= self.flip_buffer < 0.05


DEFAULT_CONFIG = InvalidationConfig()


@dataclass(frozen=True)
class ConditionResult:
    """單一失效條件的判定。triggered = 現在成立；ever_touched = 今日高低曾觸及。

    兩者分開是刻意的：曾翻黑又站回 ≠ 現在失效，呈現層應降為警示而非失效。
    """

    code: str
    triggered: bool
    ever_touched: bool
    applicable: bool          # False = 前提不成立（如跳空逆向、無 open 且無極值）
    detail: str               # 一句話理由（給人看）
    value: Optional[float] = None      # 條件的量測值（如回吐比例）
    threshold: Optional[float] = None  # 對應門檻/關卡價位


@dataclass(frozen=True)
class InvalidationResult:
    """一版失效判定。to_dict() 可直接 JSON 化（schema 見報告）。"""

    pred_return: float                 # 盤前預測總報酬（小數，如 +0.019 = +1.9%）
    prev_close: float
    price: float
    open_price: Optional[float]
    high_price: Optional[float]
    low_price: Optional[float]
    direction: int                     # +1 預測多 / -1 預測空 / 0 無邊際
    alignment_status: str              # aligned/flat/against/invalidated/no_edge/stale
    invalidated: bool                  # 任一條件現在觸發（stale/no_edge 時仍如實回報）
    conditions: list = field(default_factory=list)   # list[ConditionResult]
    triggered_codes: list = field(default_factory=list)
    ever_touched_codes: list = field(default_factory=list)
    realized_return: float = 0.0       # 現價/昨收 − 1
    aligned_realized: float = 0.0      # 同向已實現（direction × realized）
    remaining_space: float = 0.0       # 剩餘預測空間（現價→預測收盤，乘法分解）
    aligned_remaining: float = 0.0     # 同向剩餘（>0 空間未吃完，<0 已超漲/超跌）
    target_price: float = 0.0          # 預測收盤價 = 昨收 × (1+pred)
    remaining_points: float = 0.0      # target − 現價（帶號，點數）
    gap_return: Optional[float] = None        # 跳空（open/昨收−1；無 open 用極值代理）
    gap_source: str = "none"           # open / extreme_proxy / none
    gap_retracement: Optional[float] = None   # 回吐比例（1 = 跳空全吐回昨收）
    favorable_round: Optional[float] = None   # 同向整數關卡（如多方 39,000）
    adverse_round: Optional[float] = None     # 逆向整數關卡（如多方 38,000）
    stale: bool = False
    delay_sec: Optional[float] = None
    warnings: list = field(default_factory=list)
    note: str = "參考資訊，非投資建議；不自動下單，操作由使用者自行決定"

    def to_dict(self) -> dict:
        return asdict(self)


def remaining_space(pred_return: float, prev_close: float, current_price: float) -> float:
    """剩餘預測空間 ŷ_rest = (1+ŷ_total)/(1+r_realized) − 1（乘法分解）。

    與 intraday_correction.remaining_space 同式（測試有等價檢查），
    本模組自帶一份是為了可獨立移植（Worker JS 版/單檔交付）不拖 IO 層。
    """
    if prev_close <= 0 or current_price <= 0:
        raise ValueError("prices must be > 0")
    realized = current_price / prev_close - 1.0
    return (1.0 + pred_return) / (1.0 + realized) - 1.0


def round_levels(prev_close: float, direction: int, step: float) -> tuple[float, float]:
    """回傳 (favorable_round, adverse_round)：昨收兩側最近的整數關卡。

    多方（direction=+1）：favorable = 昨收上方第一個整數（站上才算攻克），
    adverse = 昨收下方第一個整數（跌破才算失守）。
    空方對稱交換。昨收恰在整數上時，兩側各退一格（該整數本身是昨收，
    翻黑條件已涵蓋，不重複計）。
    例：昨收 38,267.23、step=1000、多方 → (39,000, 38,000)。
    """
    if prev_close <= 0 or step <= 0:
        raise ValueError("prev_close/step must be > 0")
    if direction == 0:
        raise ValueError("direction must be +1 or -1")
    lower = math.floor(prev_close / step) * step
    upper = math.ceil(prev_close / step) * step
    if lower == upper:  # 昨收恰在整數上
        lower -= step
        upper += step
    return (upper, lower) if direction > 0 else (lower, upper)


def gap_retracement_fraction(
    gap_return: float, realized_return: float, direction: int
) -> Optional[float]:
    """跳空回吐比例 = (同向跳空 − 同向已實現) / 同向跳空。

    0 = 跳空全守住；0.5 = 吐回一半；1 = 回到昨收；>1 = 已翻到逆向側。
    跳空與預測不同向（或為 0）時回傳 None（不適用，不是 0）。
    """
    aligned_gap = direction * gap_return
    if aligned_gap <= 0:
        return None
    aligned_realized = direction * realized_return
    return (aligned_gap - aligned_realized) / aligned_gap


def evaluate_invalidation(
    pred_return: float,
    prev_close: float,
    price: float,
    open_price: Optional[float] = None,
    high_price: Optional[float] = None,
    low_price: Optional[float] = None,
    *,
    source_ts: Optional[float] = None,
    now: Optional[float] = None,
    cfg: InvalidationConfig = DEFAULT_CONFIG,
) -> InvalidationResult:
    """純函數：盤前 pred% + 昨收 + 盤中現價/開高低 → 同向狀態/失效/剩餘空間。

    參數：
      pred_return  盤前預測總報酬（小數；+0.019 表 +1.9%，不是 1.9）
      prev_close   昨收（點數）
      price        盤中現價
      open_price   今日開盤價（跳空回吐的正規輸入；缺時用同向極值代理並標示）
      high/low     今日迄今高/低（ever_touched 與整數站回判定用；缺時以現價代替，
                   ever_touched 退化為「現在」，warnings 會註明）
      source_ts/now  資料時間與現在（epoch 秒，可選；兩者都給才判 stale）

    失效條件（任一「現在」觸發 → invalidated）：
      1. flip_against_prev_close：多方現價 < 昨收（翻黑）/ 空方現價 > 昨收（翻紅）。
         現價恰等於昨收不觸發（flat）。
      2. round_number_lost：(a) 現價跌破/站上逆向整數關卡，或
         (b) 今日極值曾攻克同向整數關卡、現價又退回關卡內側（站不穩/被站回）。
         恰等於關卡不算失守（守住）。
      3. gap_retracement_gt_50pct：同向跳空 ≥ 0.2% 且回吐比例 > 50%（嚴格大於；
         恰 50% 不觸發）。跳空逆向或太小 → applicable=False。

    狀態優先序：stale > no_edge > invalidated > against/flat/aligned。
    stale/no_edge 時條件仍計算（供 shadow 對帳），但 alignment_status 明示不可依。
    """
    cfg.validate()
    if prev_close <= 0 or price <= 0:
        raise ValueError("prev_close/price must be > 0")
    if not (-0.5 < pred_return < 0.5):
        raise ValueError(f"pred_return out of sane range: {pred_return}（小數，非百分比數字）")
    for name, v in (("open_price", open_price), ("high_price", high_price),
                    ("low_price", low_price)):
        if v is not None and v <= 0:
            raise ValueError(f"{name} must be > 0")

    warnings: list[str] = []
    high = high_price if high_price is not None else price
    low = low_price if low_price is not None else price
    if high_price is None or low_price is None:
        warnings.append("缺今日高/低，ever_touched 以現價代替（可能低估曾觸及）")
    if high < low:
        raise ValueError("high_price < low_price")
    if not (low <= price <= high):
        # 報價快照不一致（現價在高低外）：不默默修正，警示並以給定值計算。
        warnings.append(f"現價 {price:.2f} 不在今日高低 [{low:.2f}, {high:.2f}] 內，資料可能不一致")

    delay = (now - source_ts) if (now is not None and source_ts is not None) else None
    stale = delay is not None and delay > cfg.stale_after_sec
    if delay is not None and delay < -30:
        warnings.append(f"資料時間比現在快 {-delay:.0f} 秒，時鐘可能異常")

    realized = price / prev_close - 1.0
    rest = remaining_space(pred_return, prev_close, price)
    target = prev_close * (1.0 + pred_return)

    if abs(pred_return) < cfg.min_pred_edge:
        return InvalidationResult(
            pred_return=pred_return, prev_close=prev_close, price=price,
            open_price=open_price, high_price=high_price, low_price=low_price,
            direction=0, alignment_status=STATUS_STALE if stale else STATUS_NO_EDGE,
            invalidated=False, conditions=[], triggered_codes=[], ever_touched_codes=[],
            realized_return=realized, aligned_realized=0.0,
            remaining_space=rest, aligned_remaining=0.0,
            target_price=target, remaining_points=target - price,
            stale=stale, delay_sec=delay,
            warnings=warnings + [f"盤前預測 {pred_return:+.2%} 無邊際（< {cfg.min_pred_edge:.2%}），不判失效"],
        )

    direction = 1 if pred_return > 0 else -1
    aligned_realized = direction * realized
    aligned_rest = direction * rest
    favorable_round, adverse_round = round_levels(prev_close, direction, cfg.round_step)
    side = "多" if direction > 0 else "空"
    conditions: list[ConditionResult] = []

    # --- 1. 翻黑 / 翻紅（跌破/站上昨收）---
    flip_now = aligned_realized < -cfg.flip_buffer
    flip_ever = (low < prev_close) if direction > 0 else (high > prev_close)
    flip_word = "翻黑" if direction > 0 else "翻紅"
    conditions.append(ConditionResult(
        code=CODE_FLIP, triggered=flip_now, ever_touched=flip_ever, applicable=True,
        detail=(
            f"{flip_word}：現價 {price:,.2f} 已在昨收 {prev_close:,.2f} 逆向側"
            f"（{realized:+.2%}），盤前{side}方論點當日不成立"
            if flip_now else
            f"未{flip_word}：現價 {price:,.2f} 仍在昨收 {prev_close:,.2f} 同向側或平盤"
            + ("（今日曾觸及逆向側後站回，警示）" if flip_ever else "")
        ),
        value=realized, threshold=0.0,
    ))

    # --- 2. 整數關卡：逆向失守 或 同向攻克後被站回 ---
    breach_now = (price < adverse_round) if direction > 0 else (price > adverse_round)
    breach_ever = (low < adverse_round) if direction > 0 else (high > adverse_round)
    extreme = high if direction > 0 else low
    conquered = (extreme >= favorable_round) if direction > 0 else (extreme <= favorable_round)
    reclaimed_now = conquered and (
        (price < favorable_round) if direction > 0 else (price > favorable_round)
    )
    round_now = breach_now or reclaimed_now
    if breach_now:
        round_detail = (
            f"整數關卡失守：現價 {price:,.2f} 已越過逆向關卡 {adverse_round:,.0f}"
        )
    elif reclaimed_now:
        round_detail = (
            f"整數關卡站不穩：今日極值 {extreme:,.2f} 曾攻克 {favorable_round:,.0f}，"
            f"現價 {price:,.2f} 已退回關卡內側"
        )
    else:
        round_detail = (
            f"整數關卡未失守：同向關卡 {favorable_round:,.0f}、逆向關卡 {adverse_round:,.0f}，"
            f"現價 {price:,.2f}"
        )
    conditions.append(ConditionResult(
        code=CODE_ROUND, triggered=round_now,
        ever_touched=breach_ever or reclaimed_now, applicable=True,
        detail=round_detail,
        value=price,
        threshold=adverse_round if breach_now else favorable_round,
    ))

    # --- 3. 跳空回吐 > 50% ---
    if open_price is not None:
        gap: Optional[float] = open_price / prev_close - 1.0
        gap_source = "open"
    else:
        # 無開盤價：以同向極值代理「最大同向跳空+衝高」，回吐比例會偏大，
        # 明標 extreme_proxy，呈現層不可寫成正式跳空回吐。
        gap = extreme / prev_close - 1.0
        gap_source = "extreme_proxy"
        warnings.append("缺開盤價，跳空以今日同向極值代理（回吐比例偏大，僅供參考）")
    retrace = gap_retracement_fraction(gap, realized, direction)
    gap_applicable = retrace is not None and direction * gap >= cfg.min_gap_for_retrace
    gap_now = bool(gap_applicable and retrace is not None
                   and retrace > cfg.gap_retrace_threshold + 1e-12)  # epsilon：恰 50% 不觸發，防浮點
    if not gap_applicable:
        gap_detail = (
            f"跳空回吐不適用：跳空 {gap:+.2%} 與盤前{side}方不同向或 < {cfg.min_gap_for_retrace:.1%}"
        )
    elif gap_now:
        gap_detail = (
            f"跳空回吐 {retrace:.0%} > {cfg.gap_retrace_threshold:.0%}："
            f"跳空 {gap:+.2%} 已吐回過半（現 {realized:+.2%}）"
        )
    else:
        gap_detail = (
            f"跳空回吐 {retrace:.0%} ≤ {cfg.gap_retrace_threshold:.0%}："
            f"跳空 {gap:+.2%} 大致守住（現 {realized:+.2%}）"
        )
    # ever：以今日逆向極值算最深回吐（曾吐過半又拉回 ≠ 現在失效）
    worst_realized = (low / prev_close - 1.0) if direction > 0 else (high / prev_close - 1.0)
    worst_retrace = gap_retracement_fraction(gap, worst_realized, direction)
    gap_ever = bool(gap_applicable and worst_retrace is not None
                    and worst_retrace > cfg.gap_retrace_threshold + 1e-12)
    conditions.append(ConditionResult(
        code=CODE_GAP_RETRACE, triggered=gap_now, ever_touched=gap_ever,
        applicable=gap_applicable, detail=gap_detail,
        value=retrace if gap_applicable else None,
        threshold=cfg.gap_retrace_threshold,
    ))

    triggered = [c.code for c in conditions if c.triggered]
    ever = [c.code for c in conditions if c.ever_touched]
    invalidated = bool(triggered)

    if stale:
        status = STATUS_STALE
    elif invalidated:
        status = STATUS_INVALIDATED
    elif aligned_realized > 0:
        status = STATUS_ALIGNED
    elif aligned_realized < 0:
        status = STATUS_AGAINST  # 理論上 flip 必觸發，此分支防浮點/未來改門檻
    else:
        status = STATUS_FLAT

    return InvalidationResult(
        pred_return=pred_return, prev_close=prev_close, price=price,
        open_price=open_price, high_price=high_price, low_price=low_price,
        direction=direction, alignment_status=status, invalidated=invalidated,
        conditions=conditions, triggered_codes=triggered, ever_touched_codes=ever,
        realized_return=realized, aligned_realized=aligned_realized,
        remaining_space=rest, aligned_remaining=aligned_rest,
        target_price=target, remaining_points=target - price,
        gap_return=gap, gap_source=gap_source,
        gap_retracement=retrace if gap_applicable else None,
        favorable_round=favorable_round, adverse_round=adverse_round,
        stale=stale, delay_sec=delay, warnings=warnings,
    )
