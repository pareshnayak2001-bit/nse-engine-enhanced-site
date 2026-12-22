#!/usr/bin/env python3
"""Data-driven Ideal Portfolio generator (GARP + Quality + Calm-Trend Momentum).

Replaces ad-hoc momentum-only ranking with a reproducible, outlier-safe 5-factor model
that stops punishing healthy tight-base pullbacks (-5% to -12% off highs) and explicitly
rewards ROCE, cash conversion (CFO/NP), earnings acceleration, and valuation discipline (PE/PEG).

Zero hardcoded stock picks: every stock enters strictly on live engine CSVs/JSONs.

Model weights (default):
  - Quality & Moat (30%): quality_score + ROCE/ROE + CFO/NP cash conversion
  - Momentum & Base Health (25%): RS + r100 (capped) + pullback tolerance + tight-base readiness
  - Growth & Acceleration (20%): TTM EPS growth + latest quarter profit growth + 3y profit CAGR
  - Valuation Discipline (15%): inverse log(P/E) + inverse log(PEG)
  - Confirmation (10%): 200-DMA slope + Strong 8/8 list + BUY verdict + re-rating signal

Hard safety gates:
  - Price >= Rs 50, ADV >= Rs 10 Cr/day, age >= 126 trading days
  - Uptrend intact: vs200 > 0, vs50 > -3, off_high >= -22%
  - Zero ASM (no LT-ASM / ST-ASM)
  - Quality Score >= 65 (missing quality excluded)
  - CFO/NP >= 0.65x (non-financials)
  - D/E <= 1.2 (non-financials)
  - Promoter holding change > -1.0 pt
  - Positive earnings momentum (EPS YoY > 0 OR latest quarter profit YoY > 10%)
  - Strict sector cap (max 2 stocks per broad industry)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import os
import re
from typing import Any

import numpy as np
import pandas as pd

import core
import signal_selection as ss


DEFAULT_WEIGHTS = {
    'quality': 0.30,
    'momentum': 0.25,
    'growth': 0.20,
    'valuation': 0.15,
    'confirm': 0.10,
}


def _read_csv(state_dir: str, name: str) -> pd.DataFrame:
    p = os.path.join(state_dir, name)
    if not os.path.exists(p):
        return pd.DataFrame()
    df = pd.read_csv(p)
    if 'symbol' in df.columns:
        df['symbol'] = df['symbol'].astype(str).str.strip().str.upper()
        df = df.drop_duplicates('symbol')
    return df


def _fnum(val: Any, nd: int = 2) -> float | None:
    try:
        x = float(val)
        return round(x, nd) if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def _parse_pledge_pct(checks: Any) -> float | None:
    """Extract numeric promoter pledge % from quality_score.csv `checks` string."""
    txt = str(checks or '')
    if not txt or txt.lower() == 'nan':
        return None
    for part in txt.split(';'):
        if part.startswith('pledge|'):
            fields = part.split('|')
            if len(fields) < 3:
                return None
            detail = fields[2].strip()
            if not detail or fields[1] == '-':
                return None
            m = re.search(r'([0-9]+(?:\.[0-9]+)?)\s*%', detail)
            if m:
                return float(m.group(1))
            if 'none' in detail.lower() or 'nil' in detail.lower():
                return 0.0
    return None


def _parse_days_to_results(badge: Any, as_of: str) -> int | None:
    """Parse badges.csv `results` string (e.g. 'results 23 Dec') into calendar days from `as_of`."""
    txt = str(badge or '').strip()
    if not txt or txt.lower() == 'nan' or not as_of:
        return None
    m = re.search(r'(\d{1,2})\s+([A-Za-z]{3})', txt)
    if not m:
        return None
    try:
        ref = dt.date.fromisoformat(str(as_of)[:10])
    except ValueError:
        return None
    day_s, mon_s = m.group(1), m.group(2).title()
    for yr in (ref.year, ref.year + 1):
        try:
            cand = dt.datetime.strptime(f'{day_s} {mon_s} {yr}', '%d %b %Y').date()
        except ValueError:
            return None
        delta = (cand - ref).days
        if -2 <= delta <= 180:
            return delta
    return None


def _clip_num(s: pd.Series, lo: float, hi: float) -> pd.Series:
    return pd.to_numeric(s, errors='coerce').clip(lower=lo, upper=hi)


def build_universe_scores(
    state_dir: str,
    *,
    min_turnover_cr: float = 10.0,
    min_qscore: float = 65.0,
    min_cfo_np: float = 0.65,
    max_pledge_pct: float = 15.0,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Load engine state CSVs, apply hard safety & forensic gates, and score eligible stocks with 5-factor model."""
    ub = _read_csv(state_dir, 'universe_board.csv')
    if ub.empty:
        raise FileNotFoundError(f'universe_board.csv not found or empty in {state_dir}')

    fa = _read_csv(state_dir, 'fund_app.csv').set_index('symbol') if not _read_csv(state_dir, 'fund_app.csv').empty else pd.DataFrame()
    qs = _read_csv(state_dir, 'quality_score.csv').set_index('symbol') if not _read_csv(state_dir, 'quality_score.csv').empty else pd.DataFrame()
    bdg = _read_csv(state_dir, 'badges.csv').set_index('symbol') if not _read_csv(state_dir, 'badges.csv').empty else pd.DataFrame()
    ts = _read_csv(state_dir, 'tight_setups.csv').set_index('symbol') if not _read_csv(state_dir, 'tight_setups.csv').empty else pd.DataFrame()
    sl = _read_csv(state_dir, 'strong_list.csv').set_index('symbol') if not _read_csv(state_dir, 'strong_list.csv').empty else pd.DataFrame()
    vd = _read_csv(state_dir, 'verdicts.csv').set_index('symbol') if not _read_csv(state_dir, 'verdicts.csv').empty else pd.DataFrame()
    rr = _read_csv(state_dir, 'rerating.csv').set_index('symbol') if not _read_csv(state_dir, 'rerating.csv').empty else pd.DataFrame()
    sc = _read_csv(state_dir, 'stock_checks.csv').set_index('symbol') if not _read_csv(state_dir, 'stock_checks.csv').empty else pd.DataFrame()

    as_of = str(ub['date'].iloc[0]) if 'date' in ub.columns else ''
    df = ub.copy()
    for col in ('close', 'cr_day', 'age', 'rs', 'r100', 'r30', 'r10', 'vs200', 'vs50', 'off_high', 'up200'):
        df[col] = pd.to_numeric(df[col], errors='coerce') if col in df.columns else np.nan

    # Merge fundamentals, quality, badges, forensic columns, and signal tables
    fa_num_cols = (
        'roce', 'roe', 'eps_g', 'qp_g', 'pg3', 'sg3', 'cfo_np', 'de', 'pe', 'prom', 'prom_chg', 'mcap',
        'debtor_days', 'debtor_days_prev', 'ccc', 'ccc_prev', 'opm_q', 'opm_q_prev',
        'fcf_neg', 'fcf_yrs', 'eqcap_raises',
    )
    if not fa.empty:
        for col in (*fa_num_cols, 'ind_broad'):
            df[col] = df['symbol'].map(fa[col]) if col in fa.columns else np.nan
    else:
        for col in (*fa_num_cols, 'ind_broad'):
            df[col] = np.nan

    for col in fa_num_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')

    df['dd_chg'] = df['debtor_days'] - df['debtor_days_prev']
    df['ccc_chg'] = df['ccc'] - df['ccc_prev']
    df['opm_chg'] = df['opm_q'] - df['opm_q_prev']

    df['qscore'] = pd.to_numeric(df['symbol'].map(qs['score']), errors='coerce') if not qs.empty else np.nan
    df['qband'] = df['symbol'].map(qs['band']).fillna('') if (not qs.empty and 'band' in qs.columns) else ''
    df['ai_note'] = df['symbol'].map(qs['ai_why']).fillna('') if (not qs.empty and 'ai_why' in qs.columns) else ''
    df['pledge_pct'] = (
        df['symbol'].map(qs['checks']).map(_parse_pledge_pct)
        if (not qs.empty and 'checks' in qs.columns)
        else np.nan
    )
    df['pledge_filings_90d'] = (
        pd.to_numeric(df['symbol'].map(sc['pledge_filings_90d']), errors='coerce').fillna(0.0)
        if (not sc.empty and 'pledge_filings_90d' in sc.columns)
        else 0.0
    )

    df['asm'] = df['symbol'].map(bdg['asm']).fillna('') if (not bdg.empty and 'asm' in bdg.columns) else ''
    df['results_badge'] = df['symbol'].map(bdg['results']).fillna('') if (not bdg.empty and 'results' in bdg.columns) else ''
    df['days_to_results'] = df['results_badge'].map(lambda b: _parse_days_to_results(b, as_of))

    df['tight_status'] = df['symbol'].map(ts['status']).fillna('') if (not ts.empty and 'status' in ts.columns) else ''
    df['tight_pivot'] = pd.to_numeric(df['symbol'].map(ts['pivot']), errors='coerce') if (not ts.empty and 'pivot' in ts.columns) else np.nan
    df['tight_stop'] = pd.to_numeric(df['symbol'].map(ts['stop']), errors='coerce') if (not ts.empty and 'stop' in ts.columns) else np.nan

    df['strong_status'] = df['symbol'].map(sl['status']).fillna('') if (not sl.empty and 'status' in sl.columns) else ''
    df['verdict'] = df['symbol'].map(vd['verdict']).fillna('') if (not vd.empty and 'verdict' in vd.columns) else ''
    df['rerating_status'] = df['symbol'].map(rr['status']).fillna('') if (not rr.empty and 'status' in rr.columns) else ''

    is_fin = df['ind_broad'].astype(str).str.contains('Financial|Bank|Capital Markets|Insurance|NBFC', case=False, na=False)
    df['is_fin'] = is_fin

    # Hard quality & safety gates
    has_asm = df['asm'].astype(str).str.strip().ne('')
    cfo_ok = is_fin | (df['cfo_np'].notna() & (df['cfo_np'] >= min_cfo_np))
    de_ok = is_fin | (df['de'].isna() | (df['de'] <= 1.2))
    prom_ok = df['prom_chg'].isna() | (df['prom_chg'] > -1.0)
    earn_ok = (df['eps_g'].fillna(-999) > 0) | (df['qp_g'].fillna(-999) > 10)
    pe_ok = df['pe'].notna() & (df['pe'] > 0) & (df['pe'] <= 160)

    base_mask = (
        (df['close'] >= 50.0)
        & (df['cr_day'] >= min_turnover_cr)
        & (df['age'] >= 126)
        & (df['vs200'] > 0)
        & (df['vs50'] > -3.0)
        & (df['off_high'] >= -22.0)
        & (df['rs'] >= 70.0)
        & (~has_asm)
        & (df['qscore'].fillna(0.0) >= min_qscore)
        & cfo_ok
        & de_ok
        & prom_ok
        & earn_ok
        & pe_ok
    )

    # Forensic & governance hard gates (applied after base gates so we can audit exact drops)
    bad_pledge = df['pledge_pct'].notna() & (df['pledge_pct'] > max_pledge_pct)
    bad_receiv = (~is_fin) & df['debtor_days'].notna() & df['dd_chg'].notna() & (df['debtor_days'] > 120.0) & (df['dd_chg'] >= 30.0)
    bad_ccc = (~is_fin) & df['ccc'].notna() & df['ccc_chg'].notna() & (df['ccc'] > 120.0) & (df['ccc_chg'] >= 60.0)
    bad_opm = df['opm_q_prev'].notna() & df['opm_chg'].notna() & (df['opm_q_prev'] > 0.0) & (df['opm_chg'] <= -6.0)
    bad_fcf_burn = (~is_fin) & (df['fcf_yrs'].fillna(0) >= 4) & (df['fcf_neg'].fillna(0) >= 4) & (df['cfo_np'].fillna(0) < 0.85)
    bad_dilution = df['eqcap_raises'].fillna(0) >= 4

    forensic_bad = bad_pledge | bad_receiv | bad_ccc | bad_opm | bad_fcf_burn | bad_dilution
    forensic_filtered = {
        'pledge': int((base_mask & bad_pledge).sum()),
        'receivables': int((base_mask & bad_receiv).sum()),
        'ccc': int((base_mask & bad_ccc).sum()),
        'opm_drop': int((base_mask & bad_opm).sum()),
        'fcf_burn': int((base_mask & bad_fcf_burn).sum()),
        'dilution': int((base_mask & bad_dilution).sum()),
        'total_blocked': int((base_mask & forensic_bad).sum()),
    }

    elig = df[base_mask & (~forensic_bad)].copy()

    if elig.empty:
        return elig, {
            'as_of': as_of,
            'universe_count': len(df),
            'eligible_count': 0,
            'forensic_filtered': forensic_filtered,
        }

    # 1) Quality & Moat (30%): quality_score + effective ROCE/ROE + cash conversion
    eff_roc = elig['roce'].where(~elig['is_fin'], elig['roe'])
    cfo_c = _clip_num(elig['cfo_np'], -1.0, 2.0).where(~elig['is_fin'])
    elig['z_quality'] = (
        0.55 * ss.winsorized_z(elig['qscore']).fillna(0.0)
        + 0.30 * ss.winsorized_z(_clip_num(eff_roc, 0.0, 80.0)).fillna(0.0)
        + 0.15 * ss.winsorized_z(cfo_c).fillna(0.0)
    )

    # 2) Momentum & Base Health (25%):
    # Healthy pullbacks of 0% to -10% (tight bases!) are NOT penalized; only drops below -10% lose points.
    pullback_pen = (elig['off_high'].fillna(-22.0) + 10.0).clip(upper=0.0)
    tight_bonus = np.where(elig['tight_status'].isin(['READY', 'BREAKOUT']), 1.0, np.where(elig['tight_status'] == 'FORMING', 0.6, 0.0))
    elig['z_momentum'] = (
        0.50 * ss.winsorized_z(elig['rs']).fillna(0.0)
        + 0.30 * ss.winsorized_z(_clip_num(elig['r100'], -30.0, 120.0)).fillna(0.0)
        + 0.12 * ss.winsorized_z(pullback_pen).fillna(0.0)
        + 0.08 * pd.Series(tight_bonus, index=elig.index)
    )

    # 3) Growth & Acceleration (20%): EPS YoY + latest quarter profit YoY + 3y profit CAGR
    elig['z_growth'] = (
        0.40 * ss.winsorized_z(_clip_num(elig['eps_g'], -40.0, 150.0)).fillna(0.0)
        + 0.35 * ss.winsorized_z(_clip_num(elig['qp_g'], -40.0, 150.0)).fillna(0.0)
        + 0.25 * ss.winsorized_z(_clip_num(elig['pg3'], -20.0, 100.0)).fillna(0.0)
    )

    # 4) Valuation Discipline / GARP (15%): inverse log(PE) + inverse log(PEG)
    eff_g = elig['eps_g'].fillna(elig['pg3']).clip(lower=8.0, upper=80.0).fillna(15.0)
    peg = (elig['pe'] / eff_g).clip(lower=0.3, upper=8.0)
    elig['peg'] = peg
    elig['z_valuation'] = (
        0.50 * ss.winsorized_z(-np.log(elig['pe'].clip(lower=5.0, upper=160.0))).fillna(0.0)
        + 0.50 * ss.winsorized_z(-np.log(peg)).fillna(0.0)
    )

    # 5) Multi-Signal Confirmation (10%): 200-DMA slope + Strong list + BUY verdict + Re-rating
    conf_raw = (
        ss.winsorized_z(_clip_num(elig['up200'], -5.0, 12.0)).fillna(0.0) * 0.40
        + np.where(elig['strong_status'] == 'STRONG', 1.2, np.where(elig['strong_status'] != '', 0.4, 0.0)) * 0.25
        + np.where(elig['verdict'] == 'BUY', 1.0, 0.0) * 0.20
        + np.where(elig['rerating_status'] == 'SIGNAL', 1.0, 0.0) * 0.15
    )
    elig['z_confirm'] = ss.winsorized_z(pd.Series(conf_raw, index=elig.index)).fillna(0.0)

    w = DEFAULT_WEIGHTS
    elig['score_ideal'] = (
        w['quality'] * elig['z_quality']
        + w['momentum'] * elig['z_momentum']
        + w['growth'] * elig['z_growth']
        + w['valuation'] * elig['z_valuation']
        + w['confirm'] * elig['z_confirm']
    )
    elig = elig.sort_values('score_ideal', ascending=False)
    meta = {
        'as_of': as_of,
        'universe_count': int(len(df)),
        'eligible_count': int(len(elig)),
        'weights': w,
        'forensic_filtered': forensic_filtered,
        'gates': {
            'min_price': 50.0,
            'min_turnover_cr': min_turnover_cr,
            'min_age': 126,
            'vs200_gt': 0.0,
            'vs50_gt': -3.0,
            'off_high_gte': -22.0,
            'rs_gte': 70.0,
            'min_qscore': min_qscore,
            'min_cfo_np': min_cfo_np,
            'max_de': 1.2,
            'prom_chg_gt': -1.0,
            'max_pledge_pct': max_pledge_pct,
            'max_eqcap_raises': 3,
            'max_opm_drop_pts': 6.0,
            'exclude_asm': True,
            'max_per_sector': 2,
        },
    }
    return elig, meta


def _collect_final_holdings(state_dir: str) -> tuple[dict[str, list[str]], dict[str, float]]:
    books_of: dict[str, list[str]] = {}
    exits: dict[str, float] = {}
    for pid in ('mid10', 'mid10b', 'growth10'):
        p = os.path.join(state_dir, f'holdings_{pid}.json')
        if not os.path.exists(p):
            continue
        h = core.read_json(p, default={})
        for s in (h.get('units') or {}):
            books_of.setdefault(s, []).append(pid)
            ex = (h.get('exit_level') or {}).get(s)
            if ex is not None:
                exits[s] = float(ex)
    return books_of, exits


def _build_note(r: pd.Series, role: str) -> str:
    bits: list[str] = []
    if role == 'KEEP':
        bits.append('Core holding')
    if r.get('strong_status') == 'STRONG':
        bits.append('Strong 8/8')
    if r.get('tight_status') in ('FORMING', 'READY', 'BREAKOUT'):
        piv = _fnum(r.get('tight_pivot'), 0)
        bits.append(f"Tight base {r['tight_status'].lower()}" + (f' (pivot ₹{int(piv):,})' if piv else ''))
    if r.get('rerating_status') == 'SIGNAL':
        bits.append('Re-rating signal')
    peg = _fnum(r.get('peg'), 2)
    pe = _fnum(r.get('pe'), 0)
    if peg is not None and peg <= 1.5:
        bits.append(f'GARP PEG {peg:.2f}')
    elif pe is not None and pe > 90:
        bits.append(f'High PE {pe:.0f} — trim wt')
    return ' · '.join(bits) if bits else f"Q-score {int(r['qscore'])}"


def _build_forensic_flags(r: pd.Series) -> list[str]:
    """Build concise caution tags for metrics that pass hard gates but deserve watching."""
    flags: list[str] = []
    pl = _fnum(r.get('pledge_pct'), 1)
    if pl is not None and pl > 2.0:
        flags.append(f'Pledge {pl:.1f}%')
    pf90 = _fnum(r.get('pledge_filings_90d'), 0)
    if pf90 is not None and pf90 > 0:
        flags.append(f'{int(pf90)} pledge filing(s) 90d')
    is_fin = bool(r.get('is_fin'))
    dd_chg = _fnum(r.get('dd_chg'), 0)
    if not is_fin and dd_chg is not None and dd_chg >= 20:
        flags.append(f'Debtor days +{int(dd_chg)}d')
    opm_chg = _fnum(r.get('opm_chg'), 1)
    if opm_chg is not None and opm_chg <= -3.0:
        flags.append(f'OPM {opm_chg:+.1f} pts')
    fcf_n = _fnum(r.get('fcf_neg'), 0)
    fcf_y = _fnum(r.get('fcf_yrs'), 0)
    if not is_fin and fcf_y is not None and fcf_y >= 4 and fcf_n is not None and fcf_n >= 4:
        flags.append(f'FCF neg {int(fcf_n)}/{int(fcf_y)}y')
    eqr = _fnum(r.get('eqcap_raises'), 0)
    if eqr is not None and eqr >= 3:
        flags.append(f'Dilution {int(eqr)}×')
    dtr = _fnum(r.get('days_to_results'), 0)
    if dtr is not None and 0 <= dtr <= 3:
        flags.append(f'Results in {int(dtr)}d — hold buy')
    return flags


def _build_stock_dict(
    r: pd.Series,
    role: str,
    weight: float,
    exits: dict[str, float],
    ohlc_stops: dict[str, dict] | None = None,
) -> dict[str, Any]:
    sym = str(r['symbol'])
    cl = _fnum(r.get('close'), 2)
    eng_ex = exits.get(sym)
    ohlc = (ohlc_stops or {}).get(sym) or {}
    st_lvl = _fnum(ohlc.get('st_level'), 2)
    st_up = ohlc.get('st_up')
    st_week_end = ohlc.get('st_week_end')
    atr14_pct = _fnum(ohlc.get('atr14_pct'), 2)
    atr_stop_raw = _fnum(ohlc.get('atr_stop'), 2)

    # Best valid weekly SuperTrend(10,3) stop (prefer live OHLC when bullish & below close, else engine holdings)
    weekly_st_px: float | None = None
    weekly_st_src = ''
    if st_up is True and st_lvl is not None and cl and 0 < st_lvl < cl:
        weekly_st_px = st_lvl
        weekly_st_src = 'ohlc_weekly_st'
    elif eng_ex is not None and cl and 0 < eng_ex < cl:
        weekly_st_px = round(eng_ex, 2)
        weekly_st_src = 'engine_weekly_st'

    ts_stop = _fnum(r.get('tight_stop'), 2)
    ts_stat = str(r.get('tight_status') or '')
    ts_piv = _fnum(r.get('tight_pivot'), 2)
    has_valid_tight = ts_stat in ('FORMING', 'READY', 'BREAKOUT') and ts_stop is not None and cl and 0.70 * cl <= ts_stop < cl

    if has_valid_tight and (weekly_st_px is None or ts_stop > weekly_st_px):
        stop_type = f'Tight-base stop ({ts_stat})' + (f' · pivot ₹{ts_piv:,.2f}' if ts_piv else '')
        stop_px = round(ts_stop, 2)
        stop_pct = round((stop_px / cl - 1.0) * 100.0, 1) if cl else None
        stop_src = 'tight_base'
    elif weekly_st_px is not None:
        stop_type = 'Weekly SuperTrend(10,3)' + (f' · wk {st_week_end}' if (weekly_st_src == 'ohlc_weekly_st' and st_week_end) else '')
        stop_px = round(weekly_st_px, 2)
        stop_pct = round((stop_px / cl - 1.0) * 100.0, 1) if cl else None
        stop_src = weekly_st_src
    elif atr_stop_raw is not None and cl and cl > 0:
        # Volatility-adjusted ATR(14)×3.0 fallback clamped to [-22%, -8%]
        lo_px, hi_px = cl * 0.78, cl * 0.92
        stop_px = round(min(max(atr_stop_raw, lo_px), hi_px), 2)
        stop_pct = round((stop_px / cl - 1.0) * 100.0, 1)
        stop_type = f'ATR(14)×3 stop (vol {atr14_pct:.1f}%)' if atr14_pct is not None else 'ATR(14)×3 stop'
        if st_up is False:
            stop_type += ' · ST bearish'
        stop_src = 'ohlc_atr14'
    else:
        stop_type = 'Initial hard stop (-17% until weekly ST)'
        stop_px = round(cl * 0.83, 2) if cl else None
        stop_pct = -17.0
        stop_src = 'fallback_17'

    adv_cr = _fnum(r.get('cr_day'), 1)
    max_order_1pct_rs = round(adv_cr * 1e7 * 0.01, 0) if adv_cr is not None and adv_cr > 0 else None
    dtr_raw = _fnum(r.get('days_to_results'), 0)
    dtr = int(dtr_raw) if dtr_raw is not None else None
    earnings_soon = bool(dtr is not None and 0 <= dtr <= 3)

    return {
        'sym': sym,
        'role': role,
        'weight_%': round(weight, 1),
        'rp_weight_%': round(weight, 1),
        'note': _build_note(r, role),
        'sector': str(r.get('ind_broad') or ''),
        'score_ideal': _fnum(r.get('score_ideal'), 2),
        'z_quality': _fnum(r.get('z_quality'), 3),
        'z_momentum': _fnum(r.get('z_momentum'), 3),
        'z_growth': _fnum(r.get('z_growth'), 3),
        'z_valuation': _fnum(r.get('z_valuation'), 3),
        'z_confirm': _fnum(r.get('z_confirm'), 3),
        'close': cl,
        'exit_px': stop_px,
        'exit_type': stop_type,
        'stop_src': stop_src,
        'st_level': st_lvl,
        'st_up': st_up,
        'st_week_end': st_week_end,
        'atr14_%': atr14_pct,
        'risk_%': stop_pct,
        'pivot': ts_piv,
        'tight_status': ts_stat,
        'results_badge': str(r.get('results_badge') or ''),
        'days_to_results': dtr,
        'earnings_soon': earnings_soon,
        'max_order_1pct_rs': max_order_1pct_rs,
        'rs': _fnum(r.get('rs'), 0),
        'r30': _fnum(r.get('r30'), 1),
        'r100': _fnum(r.get('r100'), 1),
        'vs200': _fnum(r.get('vs200'), 1),
        'off_high': _fnum(r.get('off_high'), 1),
        'cr_day': adv_cr,
        'qscore': _fnum(r.get('qscore'), 0),
        'qband': str(r.get('qband') or ''),
        'roce': _fnum(r.get('roce'), 1),
        'eps_g': _fnum(r.get('eps_g'), 1),
        'qp_g': _fnum(r.get('qp_g'), 1),
        'cfo_np': _fnum(r.get('cfo_np'), 2),
        'de': _fnum(r.get('de'), 2),
        'pe': _fnum(r.get('pe'), 1),
        'peg': _fnum(r.get('peg'), 2),
        'prom_chg': _fnum(r.get('prom_chg'), 2),
        'pledge_%': _fnum(r.get('pledge_pct'), 1),
        'debtor_days': _fnum(r.get('debtor_days'), 0),
        'dd_chg': _fnum(r.get('dd_chg'), 0),
        'ccc': _fnum(r.get('ccc'), 0),
        'opm_chg': _fnum(r.get('opm_chg'), 1),
        'fcf_neg': _fnum(r.get('fcf_neg'), 0),
        'fcf_yrs': _fnum(r.get('fcf_yrs'), 0),
        'eqcap_raises': _fnum(r.get('eqcap_raises'), 0),
        'forensic_flags': _build_forensic_flags(r),
        'ai_note': str(r.get('ai_note') or ''),
    }


def _assign_risk_parity_weights(stocks: list[dict[str, Any]], max_weight: float = 11.0) -> list[float]:
    """Inverse stop-risk weights (clamped risk distance 8%-25%, single-stock cap <= max_weight%), summing to 100.0%."""
    if not stocks:
        return []
    inv = []
    for s in stocks:
        r_abs = abs(float(s.get('risk_%') or 17.0))
        clamped = min(max(r_abs, 8.0), 25.0)
        inv.append(1.0 / clamped)
    tot = sum(inv)
    wts = [100.0 * x / tot for x in inv]
    # Iterative cap redistribution so no stock exceeds max_weight
    for _ in range(5):
        over = [i for i, w in enumerate(wts) if w > max_weight]
        if not over:
            break
        excess = sum(wts[i] - max_weight for i in over)
        for i in over:
            wts[i] = max_weight
        under = [i for i, w in enumerate(wts) if w < max_weight]
        if not under:
            break
        u_tot = sum(wts[i] for i in under)
        for i in under:
            wts[i] += excess * (wts[i] / u_tot if u_tot > 0 else 1.0 / len(under))
    rounded = [round(w, 1) for w in wts]
    diff = round(100.0 - sum(rounded), 1)
    if rounded:
        # Adjust the largest non-capped slot if possible
        idx = max(range(len(rounded)), key=lambda i: rounded[i] if rounded[i] + diff <= max_weight else -1)
        rounded[idx] = round(rounded[idx] + diff, 1)
    return rounded


def _build_action_queue(
    stocks: list[dict[str, Any]],
    flagged: list[dict[str, Any]],
    books_of: dict[str, list[str]],
    exits: dict[str, float],
    ub: pd.DataFrame,
    bdg: pd.DataFrame,
) -> list[dict[str, str]]:
    """Build prioritized Today's Action Queue for Ideal + held final-book stocks."""
    items: list[dict[str, str]] = []
    seen_stop: set[str] = set()

    # 1. Check STOP_HIT / STOP_NEAR across Ideal picks & held final books
    for s in stocks:
        sym = s['sym']
        cl = s.get('close')
        ex = s.get('exit_px')
        if cl and ex and ex > 0:
            dist_pct = (cl / ex - 1.0) * 100.0
            if cl <= ex:
                items.append({
                    'severity': 'HIGH',
                    'kind': 'STOP_HIT',
                    'sym': sym,
                    'title': f'Exit stop HIT ({sym})',
                    'detail': f'Close ₹{cl:,.2f} <= stop ₹{ex:,.2f} ({s.get("exit_type", "")})',
                })
                seen_stop.add(sym)
            elif dist_pct <= 5.0:
                items.append({
                    'severity': 'MED',
                    'kind': 'STOP_NEAR',
                    'sym': sym,
                    'title': f'Near stop: {dist_pct:.1f}% buffer ({sym})',
                    'detail': f'Close ₹{cl:,.2f} vs stop ₹{ex:,.2f} ({s.get("exit_type", "")})',
                })
                seen_stop.add(sym)

        # Breakout / pivot readiness
        tstat = str(s.get('tight_status') or '')
        piv = s.get('pivot')
        if tstat in ('READY', 'BREAKOUT'):
            detail = f'Close ₹{cl:,.2f}' + (f' vs pivot ₹{piv:,.2f}' if piv else '') + f' · {tstat}'
            items.append({
                'severity': 'MED' if tstat == 'READY' else 'HIGH',
                'kind': 'BREAKOUT_READY',
                'sym': sym,
                'title': f'Tight base {tstat} ({sym})',
                'detail': detail,
            })
        elif tstat == 'FORMING' and cl and piv and piv > 0 and abs(cl / piv - 1.0) <= 0.04:
            items.append({
                'severity': 'INFO',
                'kind': 'PIVOT_WATCH',
                'sym': sym,
                'title': f'Approaching pivot ({sym})',
                'detail': f'Close ₹{cl:,.2f} · pivot ₹{piv:,.2f} ({(piv / cl - 1) * 100:+.1f}% away)',
            })

        # Upcoming results badge (elevate severity within 3 trading days)
        rb = str(s.get('results_badge') or '').strip()
        dtr = s.get('days_to_results')
        if s.get('earnings_soon'):
            items.append({
                'severity': 'HIGH',
                'kind': 'RESULTS_IMMINENT',
                'sym': sym,
                'title': f'Hold buy — results in {dtr}d ({sym})',
                'detail': rb or f'Earnings within {dtr} day(s); wait for post-results reaction',
            })
        elif rb and rb.lower() != 'nan':
            items.append({
                'severity': 'MED',
                'kind': 'RESULTS_SOON',
                'sym': sym,
                'title': f'Results soon ({sym})',
                'detail': rb,
            })

        # Bearish weekly SuperTrend alert from live OHLC
        if s.get('st_up') is False:
            items.append({
                'severity': 'HIGH',
                'kind': 'ST_BEARISH',
                'sym': sym,
                'title': f'Weekly ST bearish ({sym})',
                'detail': f'OHLC weekly ST flipped down (level ₹{s.get("st_level"):,.2f}); using {s.get("exit_type", "ATR stop")}'
                if s.get('st_level') else f'OHLC weekly ST bearish; using {s.get("exit_type", "ATR stop")}',
            })

    # Also check held final stocks NOT in Ideal 12 for stop hits/near or results
    for sym, bks in sorted(books_of.items()):
        if sym in seen_stop:
            continue
        ur = ub.loc[sym] if (not ub.empty and sym in ub.index) else {}
        cl = _fnum(ur.get('close'), 2) if len(ur) else None
        ex = exits.get(sym)
        if cl and ex and ex > 0:
            dist_pct = (cl / ex - 1.0) * 100.0
            if cl <= ex:
                items.append({
                    'severity': 'HIGH',
                    'kind': 'STOP_HIT',
                    'sym': sym,
                    'title': f'Held stop HIT ({sym})',
                    'detail': f'In {", ".join(bks)} · Close ₹{cl:,.2f} <= weekly ST ₹{ex:,.2f}',
                })
            elif dist_pct <= 5.0:
                items.append({
                    'severity': 'MED',
                    'kind': 'STOP_NEAR',
                    'sym': sym,
                    'title': f'Held near stop ({sym})',
                    'detail': f'In {", ".join(bks)} · {dist_pct:.1f}% above weekly ST ₹{ex:,.2f}',
                })
        if not bdg.empty and sym in bdg.index:
            rb = str(bdg.loc[sym].get('results') or '').strip()
            if rb and rb.lower() != 'nan' and not any(it['sym'] == sym and it['kind'] == 'RESULTS_SOON' for it in items):
                items.append({
                    'severity': 'MED',
                    'kind': 'RESULTS_SOON',
                    'sym': sym,
                    'title': f'Held results soon ({sym})',
                    'detail': f'In {", ".join(bks)} · {rb}',
                })

    # 2. High-priority red flags / overlaps
    for f in flagged:
        sev = 'HIGH' if ('ASM' in f['reason'] or 'Negative CFO' in f['reason'] or 'Promoter' in f['reason'] or 'Weak Q-score' in f['reason']) else 'INFO'
        kind = 'OVERLAP_ALERT' if (sev == 'INFO' and 'overlap' in f['reason'].lower()) else 'RED_FLAG'
        items.append({
            'severity': sev,
            'kind': kind,
            'sym': f['sym'],
            'title': f'{"Overlap" if kind == "OVERLAP_ALERT" else "Holding warning"} ({f["sym"]})',
            'detail': f['reason'],
        })

    order = {'HIGH': 0, 'MED': 1, 'INFO': 2}
    items.sort(key=lambda x: (order.get(x['severity'], 9), x['kind'], x['sym']))
    return items


def _assign_weights(selected: list[pd.Series]) -> list[float]:
    """Valuation-aware equal-ish weights summing to 100.0% (high PE > 90 trimmed slightly, cap <= 10%)."""
    if not selected:
        return []
    raw = []
    for r in selected:
        pe = _fnum(r.get('pe'), 1)
        # Mild trim for very expensive stocks, mild bump for GARP compounders
        if pe is not None and pe > 100:
            raw.append(0.80)
        elif pe is not None and pe < 40:
            raw.append(1.08)
        else:
            raw.append(1.00)
    tot = sum(raw)
    wts = [round(100.0 * x / tot, 1) for x in raw]
    # Reconcile rounding to exact 100.0%
    diff = round(100.0 - sum(wts), 1)
    if wts:
        wts[0] = round(wts[0] + diff, 1)
    return wts


def _summarize_stops(items: list[dict[str, Any]]) -> dict[str, int]:
    counts = {'weekly_st': 0, 'tight_base': 0, 'atr14': 0, 'fallback_17': 0}
    for s in items:
        src = str(s.get('stop_src') or '')
        if src in ('ohlc_weekly_st', 'engine_weekly_st'):
            counts['weekly_st'] += 1
        elif src == 'tight_base':
            counts['tight_base'] += 1
        elif src == 'ohlc_atr14':
            counts['atr14'] += 1
        else:
            counts['fallback_17'] += 1
    return counts


def generate_ideal_portfolio(
    state_dir: str | None = None,
    *,
    top_n: int = 12,
    max_per_sector: int = 2,
    min_turnover_cr: float = 10.0,
    min_qscore: float = 65.0,
    min_cfo_np: float = 0.65,
    max_pledge_pct: float = 15.0,
    ohlc_stops: dict[str, dict] | None = None,
) -> dict[str, Any]:
    state_dir = state_dir or os.path.join(core.HERE, 'state')
    elig, meta = build_universe_scores(
        state_dir,
        min_turnover_cr=min_turnover_cr,
        min_qscore=min_qscore,
        min_cfo_np=min_cfo_np,
        max_pledge_pct=max_pledge_pct,
    )
    books_of, exits = _collect_final_holdings(state_dir)

    # Select top_n with strict broad-sector cap
    sec_counts: dict[str, int] = {}
    selected: list[pd.Series] = []
    backups: list[pd.Series] = []
    for _, r in elig.iterrows():
        sec = str(r.get('ind_broad') or 'Other')
        if len(selected) < top_n:
            if sec_counts.get(sec, 0) < max_per_sector:
                selected.append(r)
                sec_counts[sec] = sec_counts.get(sec, 0) + 1
            elif len(backups) < 3:
                backups.append(r)
        elif len(backups) < 3:
            backups.append(r)
        else:
            break

    wts = _assign_weights(selected)
    stocks = [
        _build_stock_dict(r, 'KEEP' if str(r['symbol']) in books_of else 'UPGRADE', w, exits, ohlc_stops=ohlc_stops)
        for r, w in zip(selected, wts, strict=True)
    ]
    rp_wts = _assign_risk_parity_weights(stocks, max_weight=11.0)
    for s, rw in zip(stocks, rp_wts, strict=True):
        s['rp_weight_%'] = rw
    backup_list = [_build_stock_dict(r, 'BACKUP', 0.0, exits, ohlc_stops=ohlc_stops) for r in backups]
    # Export top-35 eligible candidates so the app's live weight sliders can re-rank instantaneously
    pool_list = [
        _build_stock_dict(r, 'KEEP' if str(r['symbol']) in books_of else 'UPGRADE', 0.0, exits, ohlc_stops=ohlc_stops)
        for _, r in elig.head(35).iterrows()
    ]
    meta['stop_coverage'] = {
        'top': _summarize_stops(stocks),
        'pool': _summarize_stops(pool_list),
    }

    # Automatic audit of current final holdings with red flags
    ub = _read_csv(state_dir, 'universe_board.csv').set_index('symbol') if not _read_csv(state_dir, 'universe_board.csv').empty else pd.DataFrame()
    fa = _read_csv(state_dir, 'fund_app.csv').set_index('symbol') if not _read_csv(state_dir, 'fund_app.csv').empty else pd.DataFrame()
    qs = _read_csv(state_dir, 'quality_score.csv').set_index('symbol') if not _read_csv(state_dir, 'quality_score.csv').empty else pd.DataFrame()
    bdg = _read_csv(state_dir, 'badges.csv').set_index('symbol') if not _read_csv(state_dir, 'badges.csv').empty else pd.DataFrame()

    flagged: list[dict[str, Any]] = []
    for sym, bks in sorted(books_of.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        reasons: list[str] = []
        ur = ub.loc[sym] if (not ub.empty and sym in ub.index) else {}
        fr = fa.loc[sym] if (not fa.empty and sym in fa.index) else {}
        qr = qs.loc[sym] if (not qs.empty and sym in qs.index) else {}
        br = bdg.loc[sym] if (not bdg.empty and sym in bdg.index) else {}
        qsc = _fnum(qr.get('score'), 0) if len(qr) else None
        cfo_np = _fnum(fr.get('cfo_np'), 2) if len(fr) else None
        de = _fnum(fr.get('de'), 2) if len(fr) else None
        prom_chg = _fnum(fr.get('prom_chg'), 2) if len(fr) else None
        eps_g = _fnum(fr.get('eps_g'), 1) if len(fr) else None
        asm = str(br.get('asm') or '').strip() if len(br) and pd.notna(br.get('asm')) else ''
        if len(bks) >= 3:
            reasons.append(f'Held in {len(bks)} books (overlap risk)')
        if asm:
            reasons.append(asm)
        if qsc is not None and qsc < 55:
            reasons.append(f'Weak Q-score {int(qsc)}')
        if cfo_np is not None and cfo_np < 0:
            reasons.append(f'Negative CFO/NP {cfo_np:.2f}x')
        if de is not None and de > 1.5:
            reasons.append(f'High D/E {de:.2f}')
        if prom_chg is not None and prom_chg <= -1.0:
            reasons.append(f'Promoter {prom_chg:+.2f}%')
        if eps_g is not None and eps_g < 0:
            reasons.append(f'EPS YoY {eps_g:+.1f}%')
        if reasons:
            flagged.append({
                'sym': sym,
                'books': bks,
                'close': _fnum(ur.get('close'), 2) if len(ur) else None,
                'exit_px': round(exits[sym], 2) if sym in exits else None,
                'qscore': qsc,
                'reason': ' · '.join(reasons),
            })

    action_queue = _build_action_queue(stocks, flagged, books_of, exits, ub, bdg)

    # Market & crash context
    ms = core.read_json(os.path.join(state_dir, 'market_signal.json'), default={})
    cr = core.read_json(os.path.join(state_dir, 'crash_risk.json'), default={})
    bl = core.read_json(os.path.join(state_dir, 'breadth_ledger.json'), default={})
    br200 = _fnum((ms.get('numbers') or {}).get('above_200dma_%'), 1)
    eq_exp = 100 if (br200 is None or br200 >= 40) else (50 if br200 >= 25 else 0)

    return {
        'as_of': meta['as_of'],
        'title': f'Ideal GARP + Quality + Momentum Portfolio ({len(stocks)} Stocks · {len(sec_counts)} Sectors)',
        'disclaimer': 'Mechanical data-driven output from the 5-factor GARP + Quality + Calm-Trend selector (zero hardcoded picks) — not personalized investment advice.',
        'model': meta,
        'action_queue': action_queue,
        'market': {
            'signal': ms.get('signal'),
            'action': ms.get('action'),
            'warnings': ms.get('warnings', []),
            'breadth_200_%': br200,
            'breadth_50_%': _fnum((ms.get('numbers') or {}).get('above_50dma_%'), 1),
            'nifty50': _fnum((ms.get('numbers') or {}).get('nifty50'), 0),
            'nifty_200dma': _fnum((ms.get('numbers') or {}).get('nifty_200dma'), 0),
            'nifty_from_high_%': _fnum((ms.get('numbers') or {}).get('nifty_from_high_%'), 2),
            'vix': _fnum((cr.get('vix_rule') or {}).get('vix'), 2),
            'crash_score': _fnum(cr.get('score'), 1),
            'crash_level': cr.get('level'),
            'risk_off_count': (cr.get('risk_off_flow') or {}).get('count', 0),
            'ledger_label': bl.get('label'),
            'ledger_score': bl.get('score'),
            'equity_exposure_%': eq_exp,
        },
        'wealth_split': [
            {'bucket': f'Direct Stocks ({len(stocks)})', 'pct': 40, 'role': 'Primary alpha engine'},
            {'bucket': 'Diversified Mutual Funds', 'pct': 35, 'role': 'Core ballast · keep SIPs running'},
            {'bucket': 'Gold (GOLDBEES / Gold Funds)', 'pct': 15, 'role': 'Crash & rupee hedge'},
            {'bucket': 'US Equity (S&P 500 / LRS)', 'pct': 10, 'role': 'INR depreciation hedge'},
        ],
        'hedges': [
            {'layer': '1. Asset Allocation', 'trigger': 'Always on', 'action': '40% Stocks / 35% MF / 15% Gold / 10% US. A -30% stock drop hits total wealth by only ~-12%.'},
            {'layer': '2. Breadth Regime Switch', 'trigger': f'Top-500 > 200-DMA (now {br200}%)', 'action': '>= 40%: 100% stocks · 25-39%: 50% stocks + 50% GOLDBEES · < 25%: 100% GOLDBEES.'},
            {'layer': '3. Fast Crash Rule', 'trigger': 'NIFTY 50 drops >= 7% in 5 days', 'action': 'Move 100% of stock sleeve into GOLDBEES for 20 trading sessions.'},
            {'layer': '4. Crash Re-Entry Rule', 'trigger': 'NIFTY month-end >= 20% below ATH', 'action': 'Redeploy half of gold back into equity.'},
            {'layer': '5. Optional Tail Hedge', 'trigger': 'Low VIX / Ledger Soft / Rs 25L+', 'action': 'Hold 10-15% in LIQUIDBEES or cap a monthly 6-8% OTM NIFTY put/spread at <= 0.25-0.50% budget/month.'},
        ],
        'exit_rules': [
            'Primary trend exit: Sell when weekly SuperTrend(10,3) flips down at a Friday close. Park cash in GOLDBEES until next rebalance.',
            'Tight-base / breakout stop: For tight-base entries (e.g. FORMING/READY), honor the setup stop below base low until weekly ST rises above it.',
            'Earnings gap exit: Sell at close if a stock drops >= 5% in one day within 3 trading days of results.',
            'Emergency red-flag exit: Exit immediately on fraud/SEBI action, auditor resignation, default, new LT-ASM, or promoter drop >= 1% without benign cause.',
            'Tax-aware rank exit: Monthly rebalance with 2x keep buffer; defer rank-only exits aged 305-365 days to cross into 12.5% LTCG vs 20% STCG.',
        ],
        'stocks': stocks,
        'pool': pool_list,
        'backup': backup_list[0] if backup_list else {},
        'backups': backup_list,
        'flagged_holdings': flagged,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description='Generate data-driven GARP + Quality + Momentum ideal portfolio.')
    ap.add_argument('--top-n', type=int, default=12)
    ap.add_argument('--max-per-sector', type=int, default=2)
    ap.add_argument('--min-turnover-cr', type=float, default=10.0)
    ap.add_argument('--min-qscore', type=float, default=65.0)
    ap.add_argument('--min-cfo-np', type=float, default=0.65)
    ap.add_argument('--out', default=None, help='Output JSON path (default: state/ideal_portfolio.json)')
    args = ap.parse_args()

    out = generate_ideal_portfolio(
        top_n=args.top_n,
        max_per_sector=args.max_per_sector,
        min_turnover_cr=args.min_turnover_cr,
        min_qscore=args.min_qscore,
        min_cfo_np=args.min_cfo_np,
    )
    out_path = args.out or core.paper_path('ideal_portfolio.json')
    core.atomic_write_json(out_path, out, indent=1)
    print(f"Wrote {out_path} ({len(out['stocks'])} stocks from {out['model']['eligible_count']} eligible / {out['model']['universe_count']} total)")
    print(f"  {'#':>2s} {'Symbol':11s} {'Role':7s} {'Wt%':>5s} {'Score':>5s} {'Close':>9s} {'Exit':>9s} {'Risk%':>6s} {'Q':>3s} {'RS':>3s} {'PE':>5s} {'PEG':>4s} {'Sector'}")
    for i, s in enumerate(out['stocks'], 1):
        f = lambda v, fmt: f'{v:{fmt}}' if v is not None else '  —'
        print(
            f"  {i:2d} {s['sym']:11s} {s['role']:7s} {s['weight_%']:5.1f} {f(s['score_ideal'],'5.2f')} "
            f"{f(s['close'],'9.2f')} {f(s['exit_px'],'9.2f')} {f(s['risk_%'],'6.1f')} "
            f"{f(s['qscore'],'3.0f')} {f(s['rs'],'3.0f')} {f(s['pe'],'5.1f')} {f(s['peg'],'4.2f')} {s['sector']}"
        )
    if out['backups']:
        print('Backups:', ', '.join(f"{b['sym']} ({b['score_ideal']:.2f})" for b in out['backups']))


if __name__ == '__main__':
    main()
