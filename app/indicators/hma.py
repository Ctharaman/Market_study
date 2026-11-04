import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view


def wma(series: pd.Series, period: int) -> pd.Series:
    """
    Computes the Weighted Moving Average (WMA) of a series with linear weights.
    Weights: 1, 2, ..., period.
    Uses causal expanding window for warm-up bars to strictly prevent look-ahead bias.
    """
    if series is None or series.empty:
        return pd.Series(dtype=float)

    vals = series.to_numpy(dtype=float)
    n = len(vals)
    p = max(1, int(period))
    out = np.empty(n, dtype=float)

    # Causal expanding window for bars prior to full period length (no look-ahead)
    warmup_len = min(p - 1, n)
    for i in range(warmup_len):
        k = i + 1
        w = np.arange(1, k + 1, dtype=float)
        out[i] = np.dot(vals[:k], w) / w.sum()

    # Vectorized sliding window for bars >= period
    if n >= p:
        weights = np.arange(1, p + 1, dtype=float)
        w_sum = weights.sum()
        windows = sliding_window_view(vals, window_shape=p)
        out[p - 1:] = np.dot(windows, weights) / w_sum

    return pd.Series(out, index=series.index)


def hma(close: pd.Series, period: int = 100) -> pd.Series:
    """
    Hull Moving Average (HMA).
    Formula:
        WMA(2 * WMA(close, n/2) - WMA(close, n), sqrt(n))
    Strictly causal without backward-fill (bfill) look-ahead bias.
    """
    if close is None or close.empty:
        return pd.Series(dtype=float)

    p = int(period)
    if p < 1:
        p = 100

    n_bars = len(close)
    if n_bars < 4:
        return close.copy()

    half_p = max(1, int(p / 2))
    sqrt_p = max(1, int(np.sqrt(p)))

    wma_half = wma(close, half_p)
    wma_full = wma(close, p)

    raw_diff = 2.0 * wma_half - wma_full
    result = wma(raw_diff, sqrt_p)

    return result
