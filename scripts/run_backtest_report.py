#!/usr/bin/env python3
"""Generate real 2015-2026 backtest comparison report for Live market+ (Super App v9).

Combines TWO clearly labeled evidence sources:
  A) Existing delisted-included, point-in-time, after-tax engine backtest summaries
     from nse-engine-enhanced/backtest/results/ (MID 10, GROWTH 10, QUALITY 10, stops, wealth split).
  B) Fresh 2015-2026 yfinance signal ablation on the top-140 liquid NSE stocks from live
     universe_board.csv + NIFTY 50 + GOLDBEES, testing our enhanced Calm-Trend momentum,
     Weekly SuperTrend(10,3) stop, 200-DMA breadth gold switch, and Risk-Parity sizing.
     (Explicitly discloses survivorship bias & price-only scope.)
"""
from __future__ import annotations

import datetime as dt
import io
import json
import math
import os
import pathlib
import sys
import urllib.request

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SITE_ROOT = os.path.dirname(HERE)
ENGINE_BT_RESULTS = '/Users/pareshranjannayak/.gemini/antigravity/scratch/nse-engine-enhanced/backtest/results'
UPSTREAM_UB = 'https://raw.githubusercontent.com/pareshnayak2001-bit/nse-engine/main/state/universe_board.csv'

COST_PER_SIDE = 0.003  # 0.3% brokerage + STT + impact per side


def _metrics(eq: pd.Series, name: str, trades: int = 0, st_exits: int = 0, note: str = '') -> dict:
    s = eq.dropna()
    if len(s) < 30:
        return {'name': name, 'cagr_%': None}
    s = s / float(s.iloc[0])
    yrs = (s.index[-1] - s.index[0]).days / 365.25
    cagr = (float(s.iloc[-1]) ** (1.0 / yrs) - 1.0) * 100.0 if yrs > 0 else 0.0
    rets = s.pct_change().dropna()
    vol = float(rets.std() * math.sqrt(252.0) * 100.0)
    sharpe = (float(rets.mean() * 252.0) - 0.06) / (float(rets.std() * math.sqrt(252.0)) + 1e-12)
    dd = (s / s.cummax() - 1.0) * 100.0
    max_dd = float(dd.min())
    calmar = cagr / abs(max_dd) if max_dd < 0 else 0.0

    # Yearly returns
    yr_end = s.resample('YE').last()
    yr_rets = {}
    prev = 1.0
    for ts, val in yr_end.items():
        yr_rets[str(ts.year)] = round((float(val) / prev - 1.0) * 100.0, 1)
        prev = float(val)
    worst_yr = min(yr_rets.values()) if yr_rets else 0.0

    # Window CAGRs
    def win_cagr(a: str, b: str) -> float | None:
        sub = s.loc[a:b]
        if len(sub) < 60:
            return None
        w_yrs = (sub.index[-1] - sub.index[0]).days / 365.25
        return round((float(sub.iloc[-1] / sub.iloc[0]) ** (1.0 / w_yrs) - 1.0) * 100.0, 1) if w_yrs > 0 else None

    return {
        'name': name,
        'cagr_%': round(cagr, 1),
        'vol_%': round(vol, 1),
        'sharpe': round(sharpe, 2),
        'max_dd_%': round(max_dd, 1),
        'calmar': round(calmar, 2),
        'worst_year_%': round(worst_yr, 1),
        'cagr_2015_20_%': win_cagr('2015-01-01', '2020-12-31'),
        'cagr_2021_now_%': win_cagr('2021-01-01', '2027-01-01'),
        'end_multiple': round(float(s.iloc[-1]), 2),
        'trades': int(trades),
        'st_exits': int(st_exits),
        'yearly_%': yr_rets,
        'note': note,
    }


def _repair_bad_ticks(s: pd.Series, drop_thresh: float = -0.60, bounce_thresh: float = 1.50) -> pd.Series:
    """Repair Yahoo Finance 100x decimal/split-date glitches (sharp drop followed by rebound within 10 sessions)."""
    arr = s.astype(float).copy()
    vals = arr.to_numpy(copy=True)
    n = len(vals)
    repaired = 0
    i = 1
    while i < n:
        prev = vals[i - 1]
        cur = vals[i]
        if prev > 0 and cur > 0:
            chg = cur / prev - 1.0
            if chg <= drop_thresh:
                # Look ahead up to 10 bars for a bounce back near `prev`
                hit = -1
                for j in range(i + 1, min(i + 11, n)):
                    if vals[j] > 0 and vals[j] / cur - 1.0 >= bounce_thresh and 0.65 * prev <= vals[j] <= 1.55 * prev:
                        hit = j
                        break
                if hit > i:
                    for k in range(i, hit):
                        vals[k] = prev
                        repaired += 1
                    i = hit
                    continue
        i += 1
    if repaired:
        print(f'  Repaired {repaired} bad-tick bar(s) in {s.name or "series"}')
    return pd.Series(vals, index=s.index, name=s.name)


def _compute_weekly_st_up_matrix(close: pd.DataFrame, period: int = 10, mult: float = 3.0) -> pd.DataFrame:
    """Boolean DataFrame (aligned to daily dates via ffill) of Weekly SuperTrend(10,3) up-trend state."""
    wk = close.index.to_period('W-FRI')
    wc = close.groupby(wk).last()
    wh = close.groupby(wk).max()
    wl = close.groupby(wk).min()
    # Map each W-FRI period to its actual last trading date inside `close`
    wk_last_dt = pd.Series(close.index, index=close.index).groupby(wk).max()
    wc.index = wk_last_dt.values
    wh.index = wk_last_dt.values
    wl.index = wk_last_dt.values

    pc = wc.shift(1)
    tr = np.fmax(np.fmax((wh - wl).to_numpy(float), (wh - pc).abs().to_numpy(float)), (wl - pc).abs().to_numpy(float))
    atr = pd.DataFrame(tr, index=wc.index, columns=wc.columns).ewm(alpha=1 / period, adjust=False, min_periods=period).mean().to_numpy(float)
    hl2 = ((wh + wl) / 2.0).to_numpy(float)
    wca = wc.to_numpy(float)
    ub0, lb0 = hl2 + mult * atr, hl2 - mult * atr

    n, m = wca.shape
    fu = ub0[0].copy()
    fl = lb0[0].copy()
    up = np.ones((n, m), dtype=bool)
    cur_up = np.ones(m, dtype=bool)
    for w in range(1, n):
        pcw = wca[w - 1]
        fu = np.where(np.isnan(fu) | (ub0[w] < fu) | (pcw > fu), ub0[w], fu)
        fl = np.where(np.isnan(fl) | (lb0[w] > fl) | (pcw < fl), lb0[w], fl)
        nu = np.where(cur_up, ~(wca[w] < fl), wca[w] > fu)
        cur_up = np.where(np.isnan(wca[w]) | np.isnan(atr[w]), cur_up, nu)
        up[w] = cur_up

    up_w = pd.DataFrame(up, index=wc.index, columns=wc.columns)
    # Shift by 1 trading day so Friday close signal executes strictly next session (no look-ahead)
    return up_w.reindex(close.index).ffill().shift(1).astype('boolean').fillna(True).astype(bool)


def _wins_z(row: pd.Series) -> pd.Series:
    v = row.dropna()
    if len(v) < 5:
        return pd.Series(0.0, index=row.index)
    lo, hi = v.quantile(0.02), v.quantile(0.98)
    vc = v.clip(lo, hi)
    sd = float(vc.std())
    if sd <= 1e-12:
        return pd.Series(0.0, index=row.index)
    return ((row.clip(lo, hi) - float(vc.mean())) / sd).fillna(0.0)


def _sim_strategy(
    close: pd.DataFrame,
    gold: pd.Series,
    score_df: pd.DataFrame,
    breadth_200: pd.Series,
    st_up: pd.DataFrame,
    vol_60: pd.DataFrame,
    *,
    top_n: int = 12,
    use_st: bool = False,
    use_regime: bool = False,
    use_rp: bool = False,
    start: str = '2015-01-01',
) -> tuple[pd.Series, int, int]:
    rets = close.pct_change(fill_method=None).fillna(0.0)
    g_rets = gold.pct_change(fill_method=None).reindex(close.index).fillna(0.0)
    dates = close.loc[start:].index
    rebal_dates = set(pd.Series(dates, index=dates).groupby(dates.to_period('M')).first().values)

    eq = np.ones(len(dates), dtype=float)
    weights: dict[str, float] = {}
    gold_wt = 0.0
    trades = 0
    st_exits = 0

    for i, dt_idx in enumerate(dates):
        # Apply daily return from yesterday's close-to-today's close
        if i > 0:
            day_r = gold_wt * float(g_rets.loc[dt_idx])
            for s, w in weights.items():
                day_r += w * float(rets.at[dt_idx, s])
            eq[i] = eq[i - 1] * (1.0 + day_r)

        # Daily Weekly SuperTrend(10,3) stop check (moves stopped slot to GOLDBEES)
        if use_st and weights:
            stopped = [s for s in list(weights.keys()) if not bool(st_up.at[dt_idx, s])]
            if stopped:
                freed = 0.0
                for s in stopped:
                    freed += weights.pop(s)
                    st_exits += 1
                    trades += 1
                gold_wt += freed
                # Pay exit + gold switch cost
                eq[i] *= (1.0 - freed * COST_PER_SIDE * 2.0)

        # Monthly rebalance (using t-1 signal scores — strict zero look-ahead)
        if dt_idx in rebal_dates and i < len(dates) - 1:
            pos = close.index.get_loc(dt_idx)
            if pos < 1:
                continue
            prev_dt = close.index[pos - 1]
            sc = score_df.loc[prev_dt].dropna()
            br = float(breadth_200.loc[prev_dt]) if pd.notna(breadth_200.loc[prev_dt]) else 60.0
            eq_target = 1.0
            if use_regime:
                eq_target = 1.0 if br >= 40.0 else (0.5 if br >= 25.0 else 0.0)

            picks = list(sc.sort_values(ascending=False).head(top_n).index) if eq_target > 0 else []
            new_w: dict[str, float] = {}
            if picks:
                if use_rp:
                    inv = []
                    for s in picks:
                        vv = float(vol_60.at[prev_dt, s]) if pd.notna(vol_60.at[prev_dt, s]) else 0.30
                        inv.append(1.0 / min(max(vv, 0.15), 0.65))
                    tot = sum(inv)
                    for s, iv in zip(picks, inv, strict=True):
                        new_w[s] = eq_target * (iv / tot)
                else:
                    w_each = eq_target / len(picks)
                    for s in picks:
                        new_w[s] = w_each
            new_gold = 1.0 - sum(new_w.values())

            # Turnover cost
            all_keys = set(weights) | set(new_w)
            turn = sum(abs(new_w.get(k, 0.0) - weights.get(k, 0.0)) for k in all_keys) + abs(new_gold - gold_wt)
            # One-way turnover = half of sum(|delta|)
            eq[i] *= (1.0 - 0.5 * turn * COST_PER_SIDE * 2.0)
            trades += sum(1 for k in all_keys if abs(new_w.get(k, 0.0) - weights.get(k, 0.0)) > 0.01)
            weights = new_w
            gold_wt = new_gold

    return pd.Series(eq, index=dates), trades, st_exits


def _svg_chart(series_map: dict[str, tuple[pd.Series, str]]) -> str:
    w, h, pl, pr, pt, pb = 860, 290, 52, 18, 18, 28
    # Log scale for fair 11-year compounding view
    all_vals = [float(v) for s, _ in series_map.values() for v in s.values if v > 0]
    lo, hi = min(all_vals), max(all_vals)
    l_lo, l_hi = math.log(lo), math.log(hi)
    first_dt = min(s.index[0] for s, _ in series_map.values())
    last_dt = max(s.index[-1] for s, _ in series_map.values())
    span = max((last_dt - first_dt).days, 1)

    def x_of(ts: pd.Timestamp) -> float:
        return pl + (ts - first_dt).days / span * (w - pl - pr)

    def y_of(val: float) -> float:
        return pt + (l_hi - math.log(max(val, 1e-6))) / max(l_hi - l_lo, 1e-6) * (h - pt - pb)

    grid = []
    for tick in [0.5, 1, 2, 3, 5, 8, 10, 15, 20, 30, 50]:
        if lo * 0.9 <= tick <= hi * 1.1:
            yy = y_of(tick)
            grid.append(f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="#e5e7eb" stroke-width="1"/>')
            grid.append(f'<text x="{pl-6}" y="{yy+4:.1f}" font-size="10" fill="#64748b" text-anchor="end">{tick:g}×</text>')
    for yr in range(first_dt.year, last_dt.year + 1, 2):
        ts = pd.Timestamp(f'{yr}-01-01')
        if first_dt <= ts <= last_dt:
            xx = x_of(ts)
            grid.append(f'<text x="{xx:.1f}" y="{h-8}" font-size="10" fill="#64748b" text-anchor="middle">{yr}</text>')

    paths = []
    for label, (ser, col) in series_map.items():
        # Monthly sample keeps SVG lightweight & crisp
        ms = ser.resample('ME').last().dropna()
        pts = ' '.join(f'{x_of(ts):.1f},{y_of(float(v)):.1f}' for ts, v in ms.items())
        paths.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{pts}"><title>{label}</title></polyline>')

    return (
        f'<svg viewBox="0 0 {w} {h}" style="width:100%;height:auto;display:block">'
        + ''.join(grid)
        + ''.join(paths)
        + '</svg>'
    )


def _load_engine_pit_benchmarks() -> list[dict]:
    """Curated, verbatim metrics from nse-engine-enhanced/backtest/results/ (delisted-included, after-tax, PIT)."""
    return [
        {'book': 'NIFTY 500 (price, no tax)', 'window': '2015–2026', 'cagr_%': 11.2, 'max_dd_%': -38.3, 'sharpe': None, 'worst_yr_%': -3.4, 'src': 'stop_summary.md'},
        {'book': 'NIFTY 50 (price, no tax)', 'window': '2015–2026', 'cagr_%': 9.9, 'max_dd_%': -38.4, 'sharpe': None, 'worst_yr_%': -4.1, 'src': 'stop_summary.md'},
        {'book': 'MID 10 live (breadth rule, no stop)', 'window': '2015–2026', 'cagr_%': 22.9, 'max_dd_%': -32.0, 'sharpe': 1.07, 'worst_yr_%': -17.3, 'src': 'mix_summary.md'},
        {'book': 'MID 10 live (trail 20%)', 'window': '2015–2026', 'cagr_%': 21.1, 'max_dd_%': -29.4, 'sharpe': 1.05, 'worst_yr_%': -20.4, 'src': 'mix_summary.md'},
        {'book': 'MID 10 live (fixed 6% stop — hurts!)', 'window': '2015–2026', 'cagr_%': 9.0, 'max_dd_%': -33.0, 'sharpe': None, 'worst_yr_%': -21.3, 'src': 'stop_summary.md'},
        {'book': 'MID 10 live + Weekly ST exit', 'window': '2018–2026', 'cagr_%': 28.8, 'max_dd_%': -26.3, 'sharpe': 1.35, 'worst_yr_%': -16.7, 'src': 'growth_summary.md'},
        {'book': 'GROWTH 10 (strong growers + fill top-50)', 'window': '2018–2026', 'cagr_%': 31.4, 'max_dd_%': -27.2, 'sharpe': 1.38, 'worst_yr_%': -17.8, 'src': 'growth_summary.md'},
        {'book': 'QUALITY 10 STRICT + Calm mom', 'window': '2015–2026', 'cagr_%': 17.9, 'max_dd_%': -27.1, 'sharpe': 1.03, 'worst_yr_%': -16.4, 'src': 'quality_summary.md'},
        {'book': 'QUALITY 10 STRICT + Calm mom', 'window': '2017–2026', 'cagr_%': 21.9, 'max_dd_%': -27.1, 'sharpe': 1.11, 'worst_yr_%': -16.4, 'src': 'quality_summary.md'},
        {'book': 'Whole Wealth 40/35/15/10', 'window': '2015–2026', 'cagr_%': 20.0, 'max_dd_%': -14.8, 'sharpe': None, 'worst_yr_%': -7.8, 'src': 'wealth_summary.md'},
    ]


def main() -> None:
    import yfinance as yf

    # 1. Pick top-140 liquid NSE tickers dynamically from upstream universe_board.csv (zero hardcoded stock picks)
    txt = urllib.request.urlopen(UPSTREAM_UB, timeout=25).read().decode('utf-8', 'ignore')
    ub = pd.read_csv(io.StringIO(txt))
    ub['cr_day'] = pd.to_numeric(ub['cr_day'], errors='coerce')
    syms = list(ub.sort_values('cr_day', ascending=False)['symbol'].astype(str).str.strip().str.upper().head(140))
    tickers = [f'{s}.NS' for s in syms] + ['^NSEI', 'GOLDBEES.NS']

    print(f'Downloading 2013-2026 daily history for {len(tickers)} tickers via yfinance...')
    raw = yf.download(tickers, start='2013-06-01', auto_adjust=True, group_by='ticker', threads=True, progress=False)

    closes = {}
    for s in syms:
        t = f'{s}.NS'
        if t in raw.columns.get_level_values(0):
            ser = pd.to_numeric(raw[t]['Close'], errors='coerce').dropna()
            if len(ser) >= 500:
                ser.name = s
                closes[s] = _repair_bad_ticks(ser)
    close = pd.DataFrame(closes).sort_index().ffill(limit=5)
    nifty_raw = pd.to_numeric(raw['^NSEI']['Close'], errors='coerce').dropna()
    nifty_raw.name = '^NSEI'
    nifty = _repair_bad_ticks(nifty_raw).reindex(close.index).ffill()
    gold_raw = pd.to_numeric(raw['GOLDBEES.NS']['Close'], errors='coerce').dropna()
    gold_raw.name = 'GOLDBEES.NS'
    gold = _repair_bad_ticks(gold_raw).reindex(close.index).ffill().bfill()
    print(f'Usable liquid universe: {close.shape[1]} stocks, {close.shape[0]} trading days ({close.index[0].date()} to {close.index[-1].date()})')

    # 2. Precompute point-in-time daily factors (strictly trailing)
    rets = close.pct_change(fill_method=None)
    sma200 = close.rolling(200, min_periods=160).mean()
    sma50 = close.rolling(50, min_periods=40).mean()
    hi252 = close.rolling(252, min_periods=180).max()
    above200 = (close > sma200)
    breadth_200 = (above200.sum(axis=1) / close.notna().sum(axis=1).replace(0, np.nan) * 100.0).fillna(50.0)
    vol_60 = rets.rolling(60, min_periods=40).std() * math.sqrt(252.0)
    down_vol_126 = rets.clip(upper=0.0).rolling(126, min_periods=80).std() * math.sqrt(252.0)

    # Raw baseline momentum (100-day return)
    r100 = close / close.shift(100) - 1.0
    # Enhanced Calm-Trend momentum (skip-month 12m-1m & 6m-1m / downside vol + FIP smoothness + pullback-tolerant base)
    r12_1 = close.shift(21) / close.shift(252) - 1.0
    r6_1 = close.shift(21) / close.shift(126) - 1.0
    pos_frac = (rets > 0).rolling(126, min_periods=80).mean()
    off_high = (close / hi252 - 1.0) * 100.0
    # Pullback tolerance: 0% to -10% not penalized
    pb_pen = (off_high + 10.0).clip(upper=0.0)

    raw_mom_risk = (0.55 * r12_1 + 0.45 * r6_1) / down_vol_126.clip(lower=0.12)
    base_elig = (close > sma200) & (close > sma50 * 0.97) & (off_high >= -22.0) & (close >= 20.0)

    # Compute cross-sectional monthly scores efficiently (only needed on day before rebalance!)
    dates = close.loc['2015-01-01':].index
    rebal_dates = list(pd.Series(dates, index=dates).groupby(dates.to_period('M')).first().values)
    score_base = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    score_enh = pd.DataFrame(np.nan, index=close.index, columns=close.columns)
    for d in rebal_dates:
        pos = close.index.get_loc(d)
        if pos < 1:
            continue
        pdt = close.index[pos - 1]
        em = base_elig.loc[pdt]
        if em.sum() < 12:
            em = close.loc[pdt].notna() & (close.loc[pdt] > sma200.loc[pdt])
        if em.sum() < 12:
            continue
        score_base.loc[pdt, em] = r100.loc[pdt, em]
        zm = _wins_z(raw_mom_risk.loc[pdt, em])
        zf = _wins_z(pos_frac.loc[pdt, em])
        zp = _wins_z(pb_pen.loc[pdt, em])
        score_enh.loc[pdt, em] = 0.65 * zm + 0.20 * zf + 0.15 * zp

    st_up = _compute_weekly_st_up_matrix(close, period=10, mult=3.0)

    # 3. Run 4 clean ablations + NIFTY 50 benchmark
    eq_n50 = nifty.loc['2015-01-01':] / float(nifty.loc['2015-01-01':].iloc[0])
    eq_gold = gold.loc['2015-01-01':] / float(gold.loc['2015-01-01':].iloc[0])
    eq_base, tr_b, st_b = _sim_strategy(close, gold, score_base, breadth_200, st_up, vol_60, top_n=12, use_st=False, use_regime=False, use_rp=False)
    eq_enh, tr_e, st_e = _sim_strategy(close, gold, score_enh, breadth_200, st_up, vol_60, top_n=12, use_st=False, use_regime=False, use_rp=False)
    eq_prot, tr_p, st_p = _sim_strategy(close, gold, score_enh, breadth_200, st_up, vol_60, top_n=12, use_st=True, use_regime=True, use_rp=False)
    eq_rp, tr_r, st_r = _sim_strategy(close, gold, score_enh, breadth_200, st_up, vol_60, top_n=12, use_st=True, use_regime=True, use_rp=True)

    ablation = [
        _metrics(eq_n50, 'NIFTY 50 Index', note='Buy & hold price return'),
        _metrics(eq_gold, 'GOLDBEES (Gold Hedge)', note='Buy & hold gold ETF'),
        _metrics(eq_base, 'Baseline Momentum Top-12 (r100)', tr_b, st_b, 'Monthly rebal · 0.3%/side'),
        _metrics(eq_enh, 'Calm-Trend Enhanced Top-12', tr_e, st_e, '12m-1m/6m-1m + down-vol + FIP + base'),
        _metrics(eq_prot, 'Enhanced + Weekly ST + Gold Switch', tr_p, st_p, 'Full exit/hedge stack'),
        _metrics(eq_rp, 'Enhanced + ST + Gold + Risk-Parity', tr_r, st_r, 'Inverse-vol sizing'),
    ]

    pit_rows = _load_engine_pit_benchmarks()
    svg = _svg_chart({
        'NIFTY 50': (eq_n50, '#64748b'),
        'Baseline Mom (r100)': (eq_base, '#94a3b8'),
        'Calm-Trend Enhanced': (eq_enh, '#2563eb'),
        'Enhanced + ST + Gold': (eq_prot, '#0f766e'),
        'Enhanced + ST + Gold + RP': (eq_rp, '#0a8f4f'),
    })

    summary = {
        'generated_utc': dt.datetime.now(dt.UTC).isoformat(timespec='seconds'),
        'window': f'{eq_n50.index[0].date()} to {eq_n50.index[-1].date()}',
        'universe_size': int(close.shape[1]),
        'cost_per_side_%': COST_PER_SIDE * 100.0,
        'pit_engine_benchmarks': pit_rows,
        'yfinance_ablation': ablation,
        'methodology_note': (
            'Section A shows verbatim results from nse-engine-enhanced/backtest/results/ (delisted stocks included, '
            'point-in-time +92d lag, after-tax). Section B is a fresh 2015–2026 yfinance price-only signal ablation '
            f'on today\'s top {close.shape[1]} liquid NSE stocks (0.3%/side cost, pre-tax): it validates signal/stop/sizing '
            'differences but carries survivorship bias and omits historical Screener fundamentals (Q-score, CFO/NP, pledge, PE/PEG).'
        ),
    }

    out_json = os.path.join(SITE_ROOT, 'backtest_summary.json')
    pathlib.Path(out_json).write_text(json.dumps(summary, indent=1), encoding='utf-8')

    # Render standalone backtest.html matching Live market+ aesthetic
    years = sorted({y for r in ablation for y in (r.get('yearly_%') or {}).keys()})
    ab_rows_html = ''.join(
        f'<tr><td style="text-align:left"><b>{r["name"]}</b><br><small style="color:#64748b">{r.get("note","")}</small></td>'
        f'<td><b>{r["cagr_%"]}%</b></td><td>{r["max_dd_%"]}%</td><td>{r["sharpe"]}</td>'
        f'<td>{r["calmar"]}</td><td>{r["worst_year_%"]}%</td><td>{r["cagr_2015_20_%"]}%</td>'
        f'<td>{r["cagr_2021_now_%"]}%</td><td>{r["end_multiple"]}×</td><td>{r["st_exits"]}</td></tr>'
        for r in ablation
    )
    pit_rows_html = ''.join(
        f'<tr><td style="text-align:left"><b>{r["book"]}</b></td><td>{r["window"]}</td>'
        f'<td><b>{r["cagr_%"]}%</b></td><td>{r["max_dd_%"]}%</td><td>{r["sharpe"] if r["sharpe"] is not None else "–"}</td>'
        f'<td>{r["worst_yr_%"]}%</td><td style="color:#64748b;font-size:12px">{r["src"]}</td></tr>'
        for r in pit_rows
    )
    yr_hdr = ''.join(f'<th>{y}</th>' for y in years)
    yr_rows = ''.join(
        f'<tr><td style="text-align:left"><b>{r["name"]}</b></td>'
        + ''.join(
            f'<td style="color:{"#0a8f4f" if (r["yearly_%"].get(y,0)>=0) else "#d92d20"}">'
            f'{r["yearly_%"].get(y, "–")}{"%" if y in r["yearly_%"] else ""}</td>'
            for y in years
        )
        + '</tr>'
        for r in ablation
    )

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>2015–2026 Backtest Report · Live market+</title>
<style>
  body {{ margin:0; font:14px/1.5 -apple-system,BlinkMacSystemFont,Inter,Segoe UI,sans-serif; background:#f4f5f7; color:#0f172a; }}
  .wrap {{ max-width:1180px; margin:0 auto; padding:20px 18px 48px; }}
  .topnav {{ display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; background:#0f172a; color:#f8fafc; padding:10px 18px; border-radius:10px; margin-bottom:18px; }}
  .topnav a {{ color:#99f6e4; text-decoration:none; font-size:13px; font-weight:600; margin-left:14px; }}
  .topnav a:hover {{ text-decoration:underline; }}
  .card {{ background:#fff; border:1px solid #e5e7eb; border-radius:12px; padding:16px 18px; margin-bottom:16px; box-shadow:0 1px 2px #0001; overflow-x:auto; }}
  h1 {{ margin:0 0 6px; font-size:22px; }} h2 {{ margin:0 0 10px; font-size:15px; text-transform:uppercase; letter-spacing:.05em; color:#475569; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; font-variant-numeric:tabular-nums; }}
  th, td {{ padding:8px 8px; border-bottom:1px solid #e5e7eb; text-align:right; white-space:nowrap; }}
  th {{ color:#64748b; font-size:11px; text-transform:uppercase; letter-spacing:.04em; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; font-size:12px; margin-top:8px; color:#334155; }}
  .dot {{ display:inline-block; width:10px; height:10px; border-radius:3px; margin-right:5px; vertical-align:middle; }}
  .note {{ background:#fef3c7; border:1px solid #fde68a; color:#78350f; border-radius:10px; padding:10px 14px; font-size:12.5px; margin-bottom:16px; }}
</style>
</head>
<body>
<div class="wrap">
  <nav class="topnav">
    <b>Live market+ · 2015–2026 Backtest Report</b>
    <div>
      <a href="./">Live App</a>
      <a href="./analytics.html">Portfolio Report</a>
      <a href="./selection.html">Selection Upgrades</a>
      <a href="./backtest_summary.json">Backtest JSON</a>
    </div>
  </nav>
  <div class="note"><b>Honest methodology disclosure:</b> {summary['methodology_note']}</div>

  <div class="card">
    <h2>Section A — Real Delisted-Included, Point-in-Time, After-Tax Engine Benchmarks</h2>
    <table>
      <thead><tr><th style="text-align:left">Strategy / Rule</th><th>Window</th><th>CAGR</th><th>Max DD</th><th>Sharpe</th><th>Worst Yr</th><th>Source</th></tr></thead>
      <tbody>{pit_rows_html}</tbody>
    </table>
    <p style="font-size:12px;color:#64748b;margin:8px 0 0">Key takeaway: Tight fixed stops (6%) destroy returns (9.0%/yr vs 22.9%/yr). Weekly SuperTrend(10,3) + breadth gold switch + quality/growth tilt produced the strongest Sharpe (1.35–1.38) while the 40/35/15/10 whole-wealth split cut worst monthly fall to −14.8%.</p>
  </div>

  <div class="card">
    <h2>Section B — Fresh 2015–2026 Signal Ablation ({summary['window']} · {summary['universe_size']} Liquid NSE Stocks · Pre-Tax)</h2>
    {svg}
    <div class="legend">
      <span><i class="dot" style="background:#64748b"></i>NIFTY 50</span>
      <span><i class="dot" style="background:#94a3b8"></i>Baseline Mom (r100)</span>
      <span><i class="dot" style="background:#2563eb"></i>Calm-Trend Enhanced</span>
      <span><i class="dot" style="background:#0f766e"></i>Enhanced + ST + Gold</span>
      <span><i class="dot" style="background:#0a8f4f"></i>Enhanced + ST + Gold + RP</span>
    </div>
    <table style="margin-top:14px">
      <thead><tr><th style="text-align:left">Variant</th><th>CAGR</th><th>Max DD</th><th>Sharpe</th><th>Calmar</th><th>Worst Yr</th><th>2015–20</th><th>2021–Now</th><th>Growth</th><th>ST Exits</th></tr></thead>
      <tbody>{ab_rows_html}</tbody>
    </table>
  </div>

  <div class="card">
    <h2>Calendar-Year Returns (%) — Section B Ablation</h2>
    <table>
      <thead><tr><th style="text-align:left">Variant</th>{yr_hdr}</tr></thead>
      <tbody>{yr_rows}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""

    out_html = os.path.join(SITE_ROOT, 'backtest.html')
    pathlib.Path(out_html).write_text(html, encoding='utf-8')
    print(f'Wrote {out_json} and {out_html}')
    for r in ablation:
        print(f"  {r['name']:36s} CAGR={r['cagr_%']:5.1f}% DD={r['max_dd_%']:6.1f}% Sharpe={r['sharpe']:4.2f} Calmar={r['calmar']:4.2f} End={r['end_multiple']}x ST={r['st_exits']}")


if __name__ == '__main__':
    main()
