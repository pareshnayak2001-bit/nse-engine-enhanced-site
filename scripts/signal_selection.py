#!/usr/bin/env python3
"""Enhanced, leakage-safe stock selection & factor accuracy evaluation for nse-engine.

Upgrades over baseline Calm Trend Momentum (kept opt-in so existing paper logs stay 100% reproducible):
  1. Skip-month momentum (12m-1m & 6m-1m): skips the last 21 sessions to avoid short-term reversal / climax spikes.
  2. Downside-volatility scaling (Sortino momentum): penalizes violent crashes without punishing upside breakouts.
  3. Winsorized / MAD robust z-scores: stops a single outlier stock from distorting every other stock's rank.
  4. Frog-in-the-Pan (Information Discreteness): rewards smooth, persistent uptrends over jagged lottery-ticket moves.
  5. Institutional accumulation check: ratio of traded value on up-days vs down-days over the last 60 sessions.
  6. Liquidity consistency: flags stocks whose median turnover relies on sporadic spike days.
  7. Fundamental cash-conversion quality: adds CFO/Net Profit check and shrinks missing fundamentals instead of a free 0.5.
  8. Sector concentration cap: prevents accidental crowding into a single industry group.
  9. Out-of-sample Factor IC & Quintile Spread evaluator (Spearman Rank IC, IC IR, t-stat, Q5-Q1 spread, monotonicity).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def winsorized_z(s: pd.Series, q: float = 0.02, clip: float = 3.0) -> pd.Series:
    """Cross-sectional z-score after quantile winsorization and clipping (outlier-safe)."""
    x = s.replace([np.inf, -np.inf], np.nan).astype(float)
    valid = x.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=s.index).where(x.notna())
    if 0.0 < q < 0.5:
        lo, hi = valid.quantile(q), valid.quantile(1.0 - q)
        x = x.clip(lower=lo, upper=hi)
        valid = x.dropna()
    sd = float(valid.std(ddof=1))
    if not math.isfinite(sd) or sd == 0.0:
        return pd.Series(0.0, index=s.index).where(x.notna())
    return ((x - float(valid.mean())) / sd).clip(-clip, clip)


def robust_z(s: pd.Series, clip: float = 3.5) -> pd.Series:
    """Median/MAD robust z-score (0.6745 * (x - median) / MAD), falling back to winsorized_z if MAD == 0."""
    x = s.replace([np.inf, -np.inf], np.nan).astype(float)
    valid = x.dropna()
    if len(valid) < 2:
        return pd.Series(0.0, index=s.index).where(x.notna())
    med = float(valid.median())
    mad = float((valid - med).abs().median())
    if mad == 0.0 or not math.isfinite(mad):
        return winsorized_z(x, clip=clip)
    return (0.6745 * (x - med) / mad).clip(-clip, clip)


def enhanced_features(A: pd.DataFrame, TV: pd.DataFrame, skip_days: int = 21) -> dict[str, pd.DataFrame]:
    """Compute leakage-safe enhanced momentum, smoothness, downside-risk, and flow features."""
    Cf = A.ffill(limit=5)
    r = Cf.pct_change(fill_method=None)

    # Skip-month momentum (avoids 1-month short-term reversal / climax)
    c_skip = Cf.shift(skip_days) if skip_days > 0 else Cf
    r6m_skip = c_skip / Cf.shift(126) - 1.0
    r12m_skip = c_skip / Cf.shift(252) - 1.0
    r6m = Cf / Cf.shift(126) - 1.0
    r12m = Cf / Cf.shift(252) - 1.0

    # Volatility: total and downside semideviation (annualized)
    vol = r.rolling(252, min_periods=200).std() * math.sqrt(252)
    down_sq = r.clip(upper=0.0) ** 2
    down_vol = np.sqrt(down_sq.rolling(252, min_periods=200).mean()) * math.sqrt(252)
    down_vol = down_vol.where(down_vol > 1e-4, vol)

    # Frog-in-the-Pan (Information Discreteness): lower = smoother compounding
    pos_frac = (r > 0).astype(float).where(r.notna()).rolling(252 - skip_days, min_periods=180).mean()
    neg_frac = (r < 0).astype(float).where(r.notna()).rolling(252 - skip_days, min_periods=180).mean()
    fip = np.sign(r12m_skip) * (neg_frac - pos_frac)

    # Up-day vs down-day traded value ratio (60 sessions): >1 suggests institutional accumulation
    up_tv = TV.where(r > 0, 0.0).rolling(60, min_periods=40).sum()
    dn_tv = TV.where(r < 0, 0.0).rolling(60, min_periods=40).sum()
    up_dn_tv = np.log1p(up_tv) - np.log1p(dn_tv)

    # Liquidity consistency: 25th percentile / median turnover over 20 sessions
    adv_med = TV.rolling(20, min_periods=15).median()
    adv_p25 = TV.rolling(20, min_periods=15).quantile(0.25)
    liq_consistency = (adv_p25 / adv_med.replace(0.0, np.nan)).clip(0.0, 2.0)

    # Extreme single-day jump guard (60d max abs return)
    max_abs_1d = r.abs().rolling(60, min_periods=40).max()

    return {
        'C': Cf,
        'r6m': r6m,
        'r12m': r12m,
        'r6m_skip': r6m_skip,
        'r12m_skip': r12m_skip,
        'vol': vol,
        'down_vol': down_vol,
        'dma50': Cf.rolling(50, min_periods=45).mean(),
        'dma200': Cf.rolling(200, min_periods=180).mean(),
        'hi52': Cf.rolling(252, min_periods=200).max(),
        'adv': adv_med,
        'liq_consistency': liq_consistency,
        'fip': fip,
        'up_dn_tv': up_dn_tv,
        'max_abs_1d': max_abs_1d,
        'n': Cf.notna().rolling(260, min_periods=1).sum(),
    }


def score_quality_enhanced(Q: pd.DataFrame, missing_prior: float = 0.40) -> pd.Series:
    """Compute outlier-safe fundamental quality percentile with cash-conversion & missing-data shrinkage.

    Unlike baseline `fillna(0.5)` which gave unverified stocks a free average score, missing metrics
    shrink toward `missing_prior` (default 0.40) proportional to missingness.
    """
    if Q is None or Q.empty:
        return pd.Series(dtype=float)

    fin = Q['fin'].fillna(False).astype(bool) if 'fin' in Q.columns else pd.Series(False, index=Q.index)
    parts: dict[str, pd.Series] = {}

    if 'roce' in Q.columns:
        roce = pd.to_numeric(Q['roce'], errors='coerce')
        if 'roe' in Q.columns:
            roce = roce.where(~fin, pd.to_numeric(Q['roe'], errors='coerce'))
        parts['roce'] = winsorized_z(roce).rank(pct=True)
    if 'de' in Q.columns:
        de = pd.to_numeric(Q['de'], errors='coerce').where(~fin)
        parts['low_de'] = winsorized_z(-de).rank(pct=True)
    if 'np_cagr3' in Q.columns:
        parts['np_cagr3'] = winsorized_z(pd.to_numeric(Q['np_cagr3'], errors='coerce')).rank(pct=True)
    if 'sales_cagr3' in Q.columns:
        parts['sales_cagr3'] = winsorized_z(pd.to_numeric(Q['sales_cagr3'], errors='coerce')).rank(pct=True)
    if 'cfo_to_np' in Q.columns:
        cfo_np = pd.to_numeric(Q['cfo_to_np'], errors='coerce').where(~fin).clip(-1.0, 2.0)
        parts['cash_conv'] = winsorized_z(cfo_np).rank(pct=True)

    if not parts:
        return pd.Series(missing_prior, index=Q.index, dtype=float)

    mat = pd.DataFrame(parts, index=Q.index)
    coverage = mat.notna().mean(axis=1)
    raw_mean = mat.mean(axis=1).fillna(missing_prior)
    # Confidence shrinkage: full data -> raw_mean; missing data -> shrunk toward missing_prior
    return (coverage * raw_mean + (1.0 - coverage) * missing_prior).clip(0.0, 1.0)


def apply_sector_cap(ranked: pd.Series, sector_map: dict[str, str] | None, max_per_sector: int | None, top_n: int) -> pd.Series:
    """Select top candidates while enforcing a maximum count per sector (prevents theme crowding)."""
    if not sector_map or not max_per_sector or max_per_sector <= 0:
        return ranked
    counts: dict[str, int] = {}
    selected: list[str] = []
    deferred: list[str] = []
    for sym in ranked.index:
        sec = sector_map.get(sym, 'UNKNOWN')
        if len(selected) < top_n:
            if sec == 'UNKNOWN' or counts.get(sec, 0) < max_per_sector:
                selected.append(sym)
                if sec != 'UNKNOWN':
                    counts[sec] = counts.get(sec, 0) + 1
            else:
                deferred.append(sym)
        else:
            deferred.append(sym)
    return ranked.reindex(selected + deferred)


def enhanced_momentum_scores(
    F: dict[str, pd.DataFrame],
    t: pd.Timestamp,
    c: dict,
    p: dict | None = None,
    Q: pd.DataFrame | None = None,
    sector_map: dict[str, str] | None = None,
) -> tuple[pd.Series, pd.DataFrame]:
    """Compute enhanced multi-factor stock selection scores with full per-factor diagnostics.

    Weights (customizable via portfolio config):
      - w_mom (0.55): skip-month downside-risk-adjusted momentum (6m-1m & 12m-1m / downside vol)
      - w_fip (0.20): Frog-in-the-Pan smoothness (-FIP; steady trend beats noisy spikes)
      - w_flow (0.10): institutional up-day vs down-day traded-value confirmation
      - w_qual (0.15 when Q provided, else 0): confidence-adjusted fundamental quality + cash conversion
    """
    R = c['rule']
    p = p or {}
    floor = float(p.get('min_turnover_cr', R['min_turnover_cr']))
    rfloor = float(p.get('size_rank_floor_cr', floor))
    min_price = float(R.get('min_price', 50))
    near_high = float(R.get('near_high', 0.75))
    max_vol_q = float(R.get('max_vol_quantile', 0.90))
    min_liq_cons = float(p.get('min_liq_consistency', 0.0))
    max_1d_spike = float(p.get('max_1d_spike', 0.0))

    C = F['C'].loc[t]
    adv = F['adv'].loc[t]
    n_obs = F['n'].loc[t]
    r12 = F['r12m_skip'].loc[t] if 'r12m_skip' in F else F['r12m'].loc[t]
    r6 = F['r6m_skip'].loc[t] if 'r6m_skip' in F else F['r6m'].loc[t]
    dvol = F['down_vol'].loc[t] if 'down_vol' in F else F['vol'].loc[t]
    vol = F['vol'].loc[t]

    base = (C >= min_price) & (n_obs >= 250) & r12.notna() & r6.notna() & dvol.notna()
    el = base & (adv >= rfloor * 1e7)
    if p.get('size_rank'):
        lo, hi = p['size_rank']
        rk = adv[el].rank(ascending=False, method='first')
        el = el & el.index.isin(rk[(rk >= lo) & (rk <= hi)].index)
    el = el & (adv >= floor * 1e7)

    if not el.any():
        return pd.Series(dtype=float), pd.DataFrame()

    # Cross-sectional outlier-safe z-scores on the eligible universe
    z_m6 = winsorized_z(r6[el] / dvol[el].replace(0, np.nan))
    z_m12 = winsorized_z(r12[el] / dvol[el].replace(0, np.nan))
    z_mom = (z_m6 + z_m12) / 2.0

    z_fip = winsorized_z(-F['fip'].loc[t][el]) if 'fip' in F else pd.Series(0.0, index=z_mom.index)
    z_flow = winsorized_z(F['up_dn_tv'].loc[t][el]) if 'up_dn_tv' in F else pd.Series(0.0, index=z_mom.index)

    has_q = Q is not None and not Q.empty
    if has_q:
        q_raw = score_quality_enhanced(Q.reindex(z_mom.index))
        z_qual = winsorized_z(q_raw)
    else:
        q_raw = pd.Series(np.nan, index=z_mom.index)
        z_qual = pd.Series(0.0, index=z_mom.index)

    w_mom = float(p.get('w_mom', 0.55 if has_q else 0.70))
    w_fip = float(p.get('w_fip', 0.20))
    w_flow = float(p.get('w_flow', 0.10))
    w_qual = float(p.get('w_qual', 0.15 if has_q else 0.0))
    w_sum = w_mom + w_fip + w_flow + w_qual
    if w_sum <= 0:
        raise ValueError('selection weights must sum to > 0')

    composite = (w_mom * z_mom + w_fip * z_fip.fillna(0.0) + w_flow * z_flow.fillna(0.0) + w_qual * z_qual.fillna(0.0)) / w_sum

    # Trend, drawdown, volatility, liquidity consistency, and spike filters
    ok = (
        (C[el] > F['dma200'].loc[t][el])
        & (F['dma50'].loc[t][el] > F['dma200'].loc[t][el])
        & (C[el] >= near_high * F['hi52'].loc[t][el])
        & (vol[el] <= vol[el].quantile(max_vol_q))
    )
    if min_liq_cons > 0 and 'liq_consistency' in F:
        ok = ok & (F['liq_consistency'].loc[t][el].fillna(0.0) >= min_liq_cons)
    if max_1d_spike > 0 and 'max_abs_1d' in F:
        ok = ok & (F['max_abs_1d'].loc[t][el].fillna(0.0) <= max_1d_spike)

    diag = pd.DataFrame({
        'score': composite,
        'z_mom': z_mom,
        'z_fip': z_fip,
        'z_flow': z_flow,
        'z_qual': z_qual,
        'quality_pct': q_raw,
        'r6m_skip_%': r6[el] * 100.0,
        'r12m_skip_%': r12[el] * 100.0,
        'down_vol_%': dvol[el] * 100.0,
        'passed': ok,
    }).sort_values('score', ascending=False)

    ranked = composite.where(ok).dropna().sort_values(ascending=False)
    if sector_map and p.get('max_per_sector'):
        ranked = apply_sector_cap(ranked, sector_map, int(p['max_per_sector']), int(p.get('top_n', R['top_n'])))
    return ranked, diag


def spearman_ic(scores: pd.Series, fwd_returns: pd.Series) -> float | None:
    """Pure-pandas Spearman rank correlation (no SciPy dependency)."""
    df = pd.DataFrame({'s': scores, 'r': fwd_returns}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(df) < 5:
        return None
    if df['s'].nunique() < 2 or df['r'].nunique() < 2:
        return None
    val = df['s'].rank().corr(df['r'].rank())
    return float(val) if pd.notna(val) and math.isfinite(val) else None


def evaluate_signal(
    scores_by_date: dict[pd.Timestamp, pd.Series],
    fwd_returns_by_date: dict[pd.Timestamp, pd.Series],
    top_n: int = 10,
    n_quantiles: int = 5,
) -> dict:
    """Evaluate stock-selection accuracy out-of-sample across rebalance dates.

    Reports:
      - mean_ic, std_ic, ic_ir, ic_tstat, positive_ic_%
      - quintile_mean_returns (Q1 lowest -> QN highest), q_spread (QN - Q1), monotonic (bool)
      - top_n_excess_%, top_n_hit_rate_%
      - avg_rank_autocorr (signal stability / turnover proxy)
    """
    ics: list[float] = []
    q_rets: dict[int, list[float]] = {q: [] for q in range(1, n_quantiles + 1)}
    top_excess: list[float] = []
    top_hits: list[float] = []
    autocorrs: list[float] = []

    dates = sorted(set(scores_by_date) & set(fwd_returns_by_date))
    prev_ranks: pd.Series | None = None

    for d in dates:
        sc = scores_by_date[d]
        fr = fwd_returns_by_date[d]
        df = pd.DataFrame({'s': sc, 'r': fr}).replace([np.inf, -np.inf], np.nan).dropna()
        if len(df) < max(n_quantiles * 2, 10):
            continue

        ic = spearman_ic(df['s'], df['r'])
        if ic is not None:
            ics.append(ic)

        # Quantile buckets
        try:
            buckets = pd.qcut(df['s'].rank(method='first'), n_quantiles, labels=range(1, n_quantiles + 1))
            for q in range(1, n_quantiles + 1):
                sub = df.loc[buckets == q, 'r']
                if not sub.empty:
                    q_rets[q].append(float(sub.mean()))
        except ValueError:
            pass

        # Top-N vs equal-weight eligible universe
        univ_mean = float(df['r'].mean())
        top = df.sort_values('s', ascending=False).head(top_n)
        top_excess.append(float(top['r'].mean() - univ_mean))
        top_hits.append(float((top['r'] > univ_mean).mean()))

        # Rank persistence (turnover proxy)
        cur_ranks = df['s'].rank(ascending=False)
        if prev_ranks is not None:
            common = cur_ranks.index.intersection(prev_ranks.index)
            if len(common) >= 5:
                ac = cur_ranks.loc[common].corr(prev_ranks.loc[common])
                if pd.notna(ac):
                    autocorrs.append(float(ac))
        prev_ranks = cur_ranks

    if not ics:
        return {'periods': 0, 'mean_ic': None, 'ic_ir': None, 'q_spread_%': None}

    ic_arr = np.asarray(ics, dtype=float)
    mean_ic = float(ic_arr.mean())
    std_ic = float(ic_arr.std(ddof=1)) if len(ic_arr) > 1 else 0.0
    ic_ir = (mean_ic / std_ic) if std_ic > 0 else None
    tstat = (mean_ic / (std_ic / math.sqrt(len(ic_arr)))) if (std_ic > 0 and len(ic_arr) > 1) else None

    q_means = [float(np.mean(q_rets[q])) * 100.0 if q_rets[q] else None for q in range(1, n_quantiles + 1)]
    valid_q = [v for v in q_means if v is not None]
    monotonic = len(valid_q) == n_quantiles and all(valid_q[i] <= valid_q[i + 1] for i in range(n_quantiles - 1))
    q_spread = (q_means[-1] - q_means[0]) if (q_means[0] is not None and q_means[-1] is not None) else None

    return {
        'periods': len(ics),
        'mean_ic': round(mean_ic, 4),
        'std_ic': round(std_ic, 4),
        'ic_ir': round(ic_ir, 3) if ic_ir is not None else None,
        'ic_tstat': round(tstat, 2) if tstat is not None else None,
        'positive_ic_%': round(100.0 * float((ic_arr > 0).mean()), 1),
        'quantile_returns_%': [round(v, 2) if v is not None else None for v in q_means],
        'q_spread_%': round(q_spread, 2) if q_spread is not None else None,
        'monotonic': monotonic,
        'top_n_excess_%': round(float(np.mean(top_excess)) * 100.0, 2) if top_excess else None,
        'top_n_hit_rate_%': round(float(np.mean(top_hits)) * 100.0, 1) if top_hits else None,
        'avg_rank_autocorr': round(float(np.mean(autocorrs)), 3) if autocorrs else None,
    }
