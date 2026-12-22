#!/usr/bin/env python3
"""Fetch weekly OHLC bars via yfinance and compute exact Weekly SuperTrend(10,3)
plus Daily ATR(14) stops for NSE tickers (zero API key required).

Follows the exact Wilder RMA ATR(10) and band-carryover rules used in
core.weekly_supertrend_close(), dropping the incomplete current week if the
last bar is not a Friday.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np
import pandas as pd


def compute_weekly_supertrend_from_ohlc(
    df: pd.DataFrame,
    period: int = 10,
    mult: float = 3.0,
) -> dict | None:
    """Compute exact Weekly SuperTrend(period, mult) and Daily ATR(14) from OHLC DataFrame."""
    if df is None or df.empty:
        return None
    req = {'High', 'Low', 'Close'}
    if not req.issubset(df.columns):
        return None

    clean = df[['High', 'Low', 'Close']].apply(pd.to_numeric, errors='coerce').dropna()
    if len(clean) < 15:
        return None

    # Sort ascending and drop duplicate timestamps
    clean = clean[~clean.index.duplicated(keep='last')].sort_index()
    last_close = float(clean['Close'].iloc[-1])
    if not math.isfinite(last_close) or last_close <= 0:
        return None

    # Daily ATR(14) via Wilder RMA
    d_pc = clean['Close'].shift(1)
    d_tr = pd.concat(
        [
            (clean['High'] - clean['Low']).abs(),
            (clean['High'] - d_pc).abs(),
            (clean['Low'] - d_pc).abs(),
        ],
        axis=1,
    ).max(axis=1)
    d_atr = d_tr.ewm(alpha=1.0 / 14.0, adjust=False, min_periods=14).mean()
    atr14 = float(d_atr.iloc[-1]) if pd.notna(d_atr.iloc[-1]) else None
    atr14_pct = round((atr14 / last_close) * 100.0, 2) if (atr14 and atr14 > 0) else None
    atr_stop = round(last_close - 3.0 * atr14, 2) if (atr14 and atr14 > 0) else None

    out: dict = {
        'last_close_ohlc': round(last_close, 2),
        'daily_bars': int(len(clean)),
        'atr14': round(atr14, 2) if atr14 else None,
        'atr14_pct': atr14_pct,
        'atr_stop': atr_stop,
        'st_up': None,
        'st_level': None,
        'st_week_end': None,
        'weekly_bars': 0,
    }

    # Weekly W-FRI OHLC resampling (matches core.weekly_supertrend_close)
    idx = pd.to_datetime(clean.index)
    if getattr(idx, 'tz', None) is not None:
        idx = idx.tz_localize(None)
    clean_w = clean.copy()
    clean_w.index = idx
    wk = clean_w.index.to_period('W-FRI')
    wk_last_dt = pd.Series(clean_w.index, index=clean_w.index).groupby(wk).max()
    wc = clean_w['Close'].groupby(wk).last()
    wh = clean_w['High'].groupby(wk).max()
    wl = clean_w['Low'].groupby(wk).min()

    # Drop incomplete current week if the latest session is not Friday
    if clean_w.index[-1].weekday() != 4 and len(wc) > 1:
        wc, wh, wl, wk_last_dt = wc.iloc[:-1], wh.iloc[:-1], wl.iloc[:-1], wk_last_dt.iloc[:-1]

    n = len(wc)
    out['weekly_bars'] = int(n)
    if n < period + 2:
        return out

    pc = wc.shift(1)
    tr = np.fmax(
        np.fmax((wh - wl).to_numpy(dtype=float), (wh - pc).abs().to_numpy(dtype=float)),
        (wl - pc).abs().to_numpy(dtype=float),
    )
    atr_arr = (
        pd.Series(tr, index=wc.index)
        .ewm(alpha=1.0 / period, adjust=False, min_periods=period)
        .mean()
        .to_numpy(dtype=float)
    )
    hl2 = ((wh + wl) / 2.0).to_numpy(dtype=float)
    wc_arr = wc.to_numpy(dtype=float)
    ub0 = hl2 + mult * atr_arr
    lb0 = hl2 - mult * atr_arr

    fu = float(ub0[0])
    fl = float(lb0[0])
    up = True
    for w in range(1, n):
        if np.isnan(atr_arr[w]) or np.isnan(wc_arr[w]):
            continue
        pcw = wc_arr[w - 1]
        if math.isnan(fu) or ub0[w] < fu or pcw > fu:
            fu = float(ub0[w])
        if math.isnan(fl) or lb0[w] > fl or pcw < fl:
            fl = float(lb0[w])
        if up:
            if wc_arr[w] < fl:
                up = False
        else:
            if wc_arr[w] > fu:
                up = True

    if not math.isnan(atr_arr[-1]):
        lvl = fl if up else fu
        if math.isfinite(lvl) and lvl > 0:
            out['st_up'] = bool(up)
            out['st_level'] = round(float(lvl), 2)
            out['st_week_end'] = str(wk_last_dt.iloc[-1].date())
    return out


def fetch_ohlc_stops(
    symbols: Iterable[str],
    period: str = '2y',
    st_period: int = 10,
    st_mult: float = 3.0,
) -> dict[str, dict]:
    """Batch-fetch NSE daily OHLC via yfinance and return stop metadata keyed by plain symbol."""
    clean_syms = sorted({str(s).strip().upper() for s in symbols if str(s).strip()})
    if not clean_syms:
        return {}

    try:
        import yfinance as yf
    except ImportError:
        print('yfinance not installed; skipping OHLC weekly SuperTrend enrichment.')
        return {}

    tickers = [f'{s}.NS' for s in clean_syms]
    try:
        raw = yf.download(
            tickers=tickers,
            period=period,
            interval='1d',
            auto_adjust=True,
            group_by='ticker',
            threads=True,
            progress=False,
        )
    except Exception as e:
        print(f'yfinance download failed (non-fatal): {e}')
        return {}

    if raw is None or raw.empty:
        print('yfinance returned empty DataFrame; skipping OHLC stop enrichment.')
        return {}

    results: dict[str, dict] = {}
    is_multi = isinstance(raw.columns, pd.MultiIndex)
    for sym, tkr in zip(clean_syms, tickers, strict=True):
        try:
            if is_multi:
                if tkr not in raw.columns.get_level_values(0):
                    continue
                sub = raw[tkr]
            else:
                if len(clean_syms) != 1:
                    continue
                sub = raw
            res = compute_weekly_supertrend_from_ohlc(sub, period=st_period, mult=st_mult)
            if res is not None:
                results[sym] = res
        except Exception:
            continue

    st_ok = sum(1 for v in results.values() if v.get('st_level') is not None)
    print(f'OHLC stops fetched for {len(results)}/{len(clean_syms)} symbols ({st_ok} with weekly SuperTrend(10,3))')
    return results
