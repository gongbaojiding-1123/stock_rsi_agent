from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .types import Bar


def sma(values: List[float], period: int) -> List[Optional[float]]:
    n = len(values)
    out: List[Optional[float]] = [None] * n
    if period <= 0 or period > n:
        return out
    running = 0.0
    for i, val in enumerate(values):
        running += val
        if i >= period:
            running -= values[i - period]
        if i >= period - 1:
            out[i] = running / period
    return out


def ema(values: List[float], period: int) -> List[Optional[float]]:
    n = len(values)
    out: List[Optional[float]] = [None] * n
    if period <= 0 or period > n:
        return out
    k = 2.0 / (period + 1.0)
    prev = sum(values[:period]) / period
    out[period - 1] = prev
    for i in range(period, n):
        prev = (values[i] - prev) * k + prev
        out[i] = prev
    return out


def rsi(values: List[float], period: int = 14) -> List[Optional[float]]:
    n = len(values)
    out: List[Optional[float]] = [None] * n
    if period <= 0 or n <= period:
        return out
    gain_sum = 0.0
    loss_sum = 0.0
    for i in range(1, period + 1):
        diff = values[i] - values[i - 1]
        if diff > 0:
            gain_sum += diff
        else:
            loss_sum -= diff
    avg_gain = gain_sum / period
    avg_loss = loss_sum / period
    out[period] = _rsi_val(avg_gain, avg_loss)
    for i in range(period + 1, n):
        diff = values[i] - values[i - 1]
        gain = diff if diff > 0 else 0.0
        loss = -diff if diff < 0 else 0.0
        avg_gain = (avg_gain * (period - 1) + gain) / period
        avg_loss = (avg_loss * (period - 1) + loss) / period
        out[i] = _rsi_val(avg_gain, avg_loss)
    return out


def _rsi_val(avg_gain: float, avg_loss: float) -> float:
    if avg_loss == 0.0:
        return 50.0 if avg_gain == 0.0 else 100.0
    rs = avg_gain / avg_loss
    return 100.0 - 100.0 / (1.0 + rs)


def macd(
    values: List[float], fast: int = 12, slow: int = 26, signal: int = 9
) -> List[Optional[Tuple[float, float, float]]]:
    n = len(values)
    out: List[Optional[Tuple[float, float, float]]] = [None] * n
    f_arr = ema(values, fast)
    s_arr = ema(values, slow)
    m_vals: List[float] = []
    m_idx: List[int] = []
    for i in range(n):
        if f_arr[i] is not None and s_arr[i] is not None:
            m_vals.append(f_arr[i] - s_arr[i])  # type: ignore[operator]
            m_idx.append(i)
    sig_arr = ema(m_vals, signal)
    for j, m_val in enumerate(m_vals):
        s_val = sig_arr[j]
        if s_val is not None:
            out[m_idx[j]] = (m_val, s_val, m_val - s_val)
    return out


def atr(bars: List[Bar], period: int = 14) -> List[Optional[float]]:
    n = len(bars)
    out: List[Optional[float]] = [None] * n
    if period <= 0 or period > n:
        return out
    tr: List[float] = [bars[0].high - bars[0].low]
    for i in range(1, n):
        pc = bars[i - 1].close
        b = bars[i]
        tr.append(max(b.high - b.low, abs(b.high - pc), abs(b.low - pc)))
    prev = sum(tr[:period]) / period
    out[period - 1] = prev
    for i in range(period, n):
        prev = (prev * (period - 1) + tr[i]) / period
        out[i] = prev
    return out


def bollinger(
    values: List[float], period: int = 20, mult: float = 2.0
) -> List[Optional[Tuple[float, float, float]]]:
    n = len(values)
    out: List[Optional[Tuple[float, float, float]]] = [None] * n
    mid = sma(values, period)
    for i in range(period - 1, n):
        m = mid[i]
        if m is None:
            continue
        window = values[i - period + 1 : i + 1]
        var = sum((x - m) ** 2 for x in window) / period
        sd = math.sqrt(var)
        out[i] = (m + mult * sd, m, m - mult * sd)
    return out


def precompute_features(bars: List[Bar]) -> Dict[str, List]:
    closes = [b.close for b in bars]
    return {
        "sma5": sma(closes, 5),
        "sma15": sma(closes, 15),
        "sma20": sma(closes, 20),
        "rsi14": rsi(closes, 14),
        "macd": macd(closes, 12, 26, 9),
        "atr14": atr(bars, 14),
        "boll20": bollinger(closes, 20, 2.0),
    }


def classify_regime(
    bars: List[Bar], features: Dict[str, List], idx: int
) -> str:
    close = bars[idx].close
    a = features["atr14"][idx]
    s5 = features["sma5"][idx]
    s20 = features["sma20"][idx]
    if a is not None and close > 0 and (a / close) >= 0.042:
        return "high_vol"
    if s5 is not None and s20 is not None:
        spread = (s5 - s20) / s20 if s20 else 0.0
        if spread > 0.015:
            return "uptrend"
        if spread < -0.015:
            return "downtrend"
    return "sideways"
