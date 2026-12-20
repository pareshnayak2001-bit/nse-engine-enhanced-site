#!/usr/bin/env python3
"""Portfolio risk, attribution, overlap, LTCG tax-countdown, and HTML report generator.

Reads paper_nav_*.csv, paper_log_*.csv, and state/holdings_*.json without modifying any
strategy state. Outputs:
  - state/analytics.json (when --save is passed or called from report)
  - reports/portfolio_report.html (self-contained, zero external CDN dependencies)
"""
from __future__ import annotations

import argparse
import datetime as dt
import html
import json
import math
import os
from collections import defaultdict

import numpy as np
import pandas as pd

import core
import health_check

TRADING_DAYS = 252
DEFAULT_RF = 0.065  # ~6.5% India T-bill / short-term G-Sec rate


def _safe_float(v, default=None):
    try:
        x = float(v)
        return x if math.isfinite(x) else default
    except (TypeError, ValueError):
        return default


def _round(v, nd=2):
    if v is None or (isinstance(v, float) and not math.isfinite(v)):
        return None
    return round(float(v), nd)


def compute_nav_metrics(nav: pd.DataFrame, rf: float = DEFAULT_RF) -> dict:
    """Compute risk, return, drawdown, and benchmark-relative metrics from a paper_nav DataFrame."""
    if nav is None or nav.empty:
        return {}
    df = nav.copy()
    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date', 'paper_value_rs']).sort_values('date').drop_duplicates('date', keep='last')
    if df.empty:
        return {}

    vals = df['paper_value_rs'].astype(float)
    n_days = len(df)
    total_ret = float(df['paper_return_%'].iloc[-1]) / 100.0 if 'paper_return_%' in df.columns else (vals.iloc[-1] / vals.iloc[0] - 1.0)
    rets = vals.pct_change().dropna()

    # Drawdowns
    peak = vals.cummax()
    dd = vals / peak - 1.0
    max_dd = float(dd.min())
    cur_dd = float(dd.iloc[-1])
    underwater = dd < -1e-9
    max_dd_dur = 0
    cur_dur = 0
    for uw in underwater:
        cur_dur = cur_dur + 1 if uw else 0
        max_dd_dur = max(max_dd_dur, cur_dur)

    # Annualized stats (only meaningful when >= 10 return observations)
    ann_vol = float(rets.std(ddof=1) * math.sqrt(TRADING_DAYS)) if len(rets) >= 5 else None
    cal_days = max((df['date'].iloc[-1] - df['date'].iloc[0]).days, 1)
    cagr = ((1.0 + total_ret) ** (365.25 / cal_days) - 1.0) if (n_days >= 20 and total_ret > -0.99) else None

    daily_rf = rf / TRADING_DAYS
    sharpe = None
    sortino = None
    if len(rets) >= 5:
        excess = rets - daily_rf
        std = float(rets.std(ddof=1))
        if std > 0:
            sharpe = float((excess.mean() / std) * math.sqrt(TRADING_DAYS))
        downside = excess[excess < 0]
        if len(downside) >= 2:
            dstd = float(np.sqrt((downside ** 2).mean()))
            if dstd > 0:
                sortino = float((excess.mean() / dstd) * math.sqrt(TRADING_DAYS))
    calmar = (cagr / abs(max_dd)) if (cagr is not None and max_dd < -1e-6) else None

    out = {
        'start': str(df['date'].iloc[0].date()),
        'end': str(df['date'].iloc[-1].date()),
        'trading_days': n_days,
        'latest_value_rs': _round(vals.iloc[-1], 0),
        'total_return_%': _round(total_ret * 100, 2),
        'cagr_%': _round(cagr * 100, 2) if cagr is not None else None,
        'ann_vol_%': _round(ann_vol * 100, 2) if ann_vol is not None else None,
        'sharpe': _round(sharpe, 2),
        'sortino': _round(sortino, 2),
        'calmar': _round(calmar, 2),
        'max_drawdown_%': _round(max_dd * 100, 2),
        'current_drawdown_%': _round(cur_dd * 100, 2),
        'max_dd_duration_days': int(max_dd_dur),
        'positive_days_%': _round(100.0 * (rets > 0).mean(), 1) if len(rets) else None,
        'best_day_%': _round(100.0 * rets.max(), 2) if len(rets) else None,
        'worst_day_%': _round(100.0 * rets.min(), 2) if len(rets) else None,
    }

    # Benchmark-relative stats (NIFTY 500 and MOM30)
    for col, prefix in (('nifty500_return_%', 'nifty500'), ('mom30_return_%', 'mom30')):
        if col not in df.columns:
            continue
        b_cum = pd.to_numeric(df[col], errors='coerce')
        if b_cum.notna().sum() < 2:
            continue
        b_last = float(b_cum.dropna().iloc[-1])
        out[f'{prefix}_return_%'] = _round(b_last, 2)
        out[f'excess_vs_{prefix}_%'] = _round(total_ret * 100 - b_last, 2)
        b_idx = 1.0 + b_cum / 100.0
        aligned = pd.DataFrame({'p': vals / vals.iloc[0], 'b': b_idx}).dropna()
        pr = aligned['p'].pct_change().dropna()
        br = aligned['b'].pct_change().dropna()
        if len(pr) >= 5 and br.std(ddof=1) > 0:
            cov = float(np.cov(pr, br, ddof=1)[0, 1])
            bvar = float(br.var(ddof=1))
            beta = cov / bvar if bvar > 0 else None
            diff = pr - br
            te = float(diff.std(ddof=1) * math.sqrt(TRADING_DAYS))
            ir = float((diff.mean() / diff.std(ddof=1)) * math.sqrt(TRADING_DAYS)) if diff.std(ddof=1) > 0 else None
            up_m = br > 0
            dn_m = br < 0
            up_cap = float(pr[up_m].mean() / br[up_m].mean() * 100) if up_m.any() and br[up_m].mean() != 0 else None
            dn_cap = float(pr[dn_m].mean() / br[dn_m].mean() * 100) if dn_m.any() and br[dn_m].mean() != 0 else None
            out[f'beta_{prefix}'] = _round(beta, 2)
            out[f'tracking_error_{prefix}_%'] = _round(te * 100, 2)
            out[f'info_ratio_{prefix}'] = _round(ir, 2)
            out[f'up_capture_{prefix}_%'] = _round(up_cap, 1)
            out[f'down_capture_{prefix}_%'] = _round(dn_cap, 1)
            out[f'beat_days_{prefix}_%'] = _round(100.0 * (pr > br).mean(), 1)
    return out


def compute_trade_stats(log_df: pd.DataFrame, cost_per_side: float = 0.003) -> dict:
    if log_df is None or log_df.empty:
        return {'total_orders': 0, 'buys': 0, 'sells': 0, 'closed_round_trips': 0, 'est_cost_rs': 0.0}
    actions = log_df['action'].astype(str).str.upper()
    vals = pd.to_numeric(log_df.get('value_rs', 0), errors='coerce').fillna(0.0)
    buys = int(actions.str.startswith('BUY').sum())
    sells = int(actions.str.contains('SELL').sum())
    est_cost = float(vals.abs().sum() * cost_per_side)

    # Round-trip matching (FIFO-style per symbol)
    open_pos: dict[str, dict] = {}
    closed_rets = []
    for r in log_df.itertuples():
        act = str(r.action).upper()
        sym = str(r.symbol)
        px = _safe_float(getattr(r, 'exec_price', None))
        if px is None or px <= 0:
            continue
        if act.startswith('BUY') and sym not in open_pos:
            open_pos[sym] = {'price': px, 'date': str(getattr(r, 'exec_date', ''))}
        elif 'SELL' in act and sym in open_pos:
            entry = open_pos.pop(sym)['price']
            closed_rets.append(px / entry - 1.0)

    win_rate = None
    profit_factor = None
    if closed_rets:
        arr = np.asarray(closed_rets, dtype=float)
        win_rate = float(100.0 * (arr > 0).mean())
        gains = arr[arr > 0].sum()
        losses = abs(arr[arr < 0].sum())
        profit_factor = float(gains / losses) if losses > 0 else None

    return {
        'total_orders': int(len(log_df)),
        'buys': buys,
        'sells': sells,
        'closed_round_trips': len(closed_rets),
        'win_rate_%': _round(win_rate, 1),
        'profit_factor': _round(profit_factor, 2),
        'est_cost_rs': _round(est_cost, 0),
    }


def compute_overlap(holdings_by_id: dict[str, dict], final_ids: list[str], capital: float) -> dict:
    """Measure cross-portfolio stock overlap & effective concentration across final real-money books."""
    active_ids = [pid for pid in final_ids if pid in holdings_by_id and (holdings_by_id[pid].get('units') or {})]
    if not active_ids:
        return {'portfolios': [], 'overlapping': [], 'hhi': None, 'effective_n': None, 'top_weights': []}

    # Approximate equal weight across active final portfolios (using cost/unit count proxies if no live prices)
    # Better: use peak/exit_level proxy or entry value from holdings when market prices aren't loaded
    book_share = 1.0 / len(active_ids)
    weights: dict[str, float] = defaultdict(float)
    owners: dict[str, list[str]] = defaultdict(list)

    for pid in active_ids:
        st = holdings_by_id[pid]
        units = st.get('units') or {}
        peaks = st.get('peak') or {}
        total_est = float(st.get('cash') or 0) + float(st.get('gold_units') or 0) * float(st.get('gold_px') or 0)
        pos_vals = {}
        for s, u in units.items():
            px = _safe_float(peaks.get(s), 0.0)
            pos_vals[s] = float(u) * px
            total_est += pos_vals[s]
        if total_est <= 0:
            total_est = capital
        for s, v in pos_vals.items():
            w = (v / total_est) * book_share
            weights[s] += w
            owners[s].append(pid)

    w_arr = np.asarray(list(weights.values()), dtype=float)
    hhi = float((w_arr ** 2).sum()) if len(w_arr) else 0.0
    eff_n = float(1.0 / hhi) if hhi > 0 else 0.0
    ranked = sorted(weights.items(), key=lambda kv: -kv[1])
    overlapping = [
        {'symbol': s, 'books': owners[s], 'effective_weight_%': _round(w * 100, 2)}
        for s, w in ranked if len(owners[s]) > 1
    ]
    top_weights = [
        {'symbol': s, 'books': owners[s], 'effective_weight_%': _round(w * 100, 2)}
        for s, w in ranked[:12]
    ]
    return {
        'portfolios': active_ids,
        'unique_stocks': len(weights),
        'overlapping': overlapping,
        'hhi': _round(hhi, 4),
        'effective_n': _round(eff_n, 1),
        'top_weights': top_weights,
    }


def compute_tax_countdown(holdings_by_id: dict[str, dict], asof: dt.date | None = None) -> list[dict]:
    """Days held and days remaining until LTCG (365 days) for each open position across portfolios."""
    asof = asof or dt.date.today()
    rows = []
    for pid, st in holdings_by_id.items():
        bought = st.get('bought') or {}
        units = st.get('units') or {}
        for sym in sorted(units):
            b_str = bought.get(sym, '')
            if not b_str:
                continue
            try:
                bd = dt.date.fromisoformat(str(b_str)[:10])
            except ValueError:
                continue
            held_days = max(0, (asof - bd).days)
            to_ltcg = max(0, 365 - held_days)
            status = 'LTCG (12.5%)' if to_ltcg == 0 else ('NEAR LTCG' if to_ltcg <= 60 else 'STCG (20%)')
            rows.append({
                'portfolio': pid,
                'symbol': sym,
                'bought': str(bd),
                'days_held': held_days,
                'days_to_ltcg': to_ltcg,
                'tax_status': status,
            })
    return sorted(rows, key=lambda r: (r['days_to_ltcg'], r['portfolio'], r['symbol']))


def compute_correlation(nav_series: dict[str, pd.Series]) -> dict:
    """Pairwise Pearson correlation of daily returns across portfolios."""
    if len(nav_series) < 2:
        return {'ids': list(nav_series.keys()), 'matrix': []}
    df = pd.DataFrame(nav_series).sort_index()
    rets = df.pct_change().dropna(how='all')
    if len(rets) < 3:
        return {'ids': list(df.columns), 'matrix': []}
    corr = rets.corr(min_periods=3)
    ids = list(corr.columns)
    matrix = [[_round(corr.at[r, c], 2) for c in ids] for r in ids]
    return {'ids': ids, 'matrix': matrix}


def analyze_all(c: dict | None = None, base_dir: str | None = None, rf: float = DEFAULT_RF) -> dict:
    c = c or core.cfg(validate=False)
    base_dir = base_dir or core.HERE
    state_dir = os.path.join(base_dir, 'state')
    cost = float(c['portfolio'].get('cost_per_side', 0.003))
    capital = float(c['portfolio'].get('capital', 1_000_000))

    portfolios = []
    holdings_by_id: dict[str, dict] = {}
    nav_series: dict[str, pd.Series] = {}
    nav_curves: dict[str, list[list]] = {}
    final_ids: list[str] = []

    for p in c.get('portfolios') or []:
        pid = p.get('id', 'main')
        if p.get('final'):
            final_ids.append(pid)
        hp = os.path.join(state_dir, core.paper_file(p, 'holdings.json'))
        navp = os.path.join(base_dir, core.paper_file(p, 'paper_nav.csv'))
        logp = os.path.join(base_dir, core.paper_file(p, 'paper_log.csv'))

        st = core.read_json(hp, default={}) if os.path.exists(hp) else {}
        holdings_by_id[pid] = st

        nav = pd.read_csv(navp) if os.path.exists(navp) else pd.DataFrame()
        lg = pd.read_csv(logp) if os.path.exists(logp) else pd.DataFrame()
        metrics = compute_nav_metrics(nav, rf=rf)
        tstats = compute_trade_stats(lg, cost_per_side=cost)

        if not nav.empty and {'date', 'paper_value_rs'}.issubset(nav.columns):
            nd = nav.copy()
            nd['date'] = pd.to_datetime(nd['date'], errors='coerce')
            nd = nd.dropna(subset=['date', 'paper_value_rs']).sort_values('date').drop_duplicates('date', keep='last')
            s = pd.Series(nd['paper_value_rs'].astype(float).values, index=nd['date'], name=pid)
            nav_series[pid] = s
            nav_curves[pid] = [[str(d.date()), round(float(v) / float(capital) * 100.0, 2)] for d, v in s.items()]
            if 'nifty500_return_%' in nd.columns and 'nifty500' not in nav_curves and pid == (final_ids[0] if final_ids else pid):
                nb = pd.to_numeric(nd['nifty500_return_%'], errors='coerce')
                if nb.notna().any():
                    nav_curves['NIFTY500'] = [
                        [str(d.date()), round(100.0 + float(x), 2)]
                        for d, x in zip(nd['date'], nb) if pd.notna(x)
                    ]

        portfolios.append({
            'id': pid,
            'name': p.get('name', pid),
            'final': bool(p.get('final')),
            'holdings_count': len(st.get('units') or {}),
            'cash_rs': _round(st.get('cash', 0.0), 0),
            'gold_units': _round(st.get('gold_units', 0.0), 2),
            'exposure': _safe_float(st.get('exposure'), 1.0),
            'pending': bool(st.get('pending')),
            'metrics': metrics,
            'trades': tstats,
        })

    # Blended real-money curve (equal weight across active final portfolios)
    blend_metrics = {}
    final_series = [nav_series[pid] for pid in final_ids if pid in nav_series]
    if final_series:
        # Normalize each to 1.0 from start and align on union date index with forward fill
        norm = pd.concat([s / float(capital) for s in final_series], axis=1).sort_index().ffill().dropna()
        if not norm.empty:
            avg = norm.mean(axis=1) * capital
            bdf = pd.DataFrame({
                'date': avg.index.strftime('%Y-%m-%d'),
                'paper_value_rs': avg.values,
                'paper_return_%': (avg.values / capital - 1.0) * 100.0,
            })
            blend_metrics = compute_nav_metrics(bdf, rf=rf)
            nav_curves['FINAL_BLEND'] = [[d, round(float(v) / capital * 100.0, 2)] for d, v in zip(bdf['date'], avg.values)]

    overlap = compute_overlap(holdings_by_id, final_ids, capital=capital)
    corr = compute_correlation(nav_series)
    tax = compute_tax_countdown({k: holdings_by_id[k] for k in final_ids if k in holdings_by_id})
    health = health_check.run_health_check(c, base_dir=base_dir)

    return {
        'generated': dt.datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
        'risk_free_rate_%': round(rf * 100, 2),
        'final_blend': blend_metrics,
        'portfolios': portfolios,
        'overlap': overlap,
        'correlation': corr,
        'tax_countdown': tax,
        'curves': nav_curves,
        'health': health,
    }


def _svg_equity_chart(curves: dict[str, list[list]], width: int = 860, height: int = 290) -> str:
    """Render a crisp, zero-dependency inline SVG equity curve (indexed to 100)."""
    palette = {
        'FINAL_BLEND': ('#0f766e', 3.0, ''),
        'mid10': ('#2563eb', 2.0, ''),
        'mid10b': ('#60a5fa', 1.7, '4,3'),
        'growth10': ('#7c3aed', 2.0, ''),
        'q10': ('#d97706', 1.6, ''),
        'main': ('#475569', 1.5, ''),
        'NIFTY500': ('#dc2626', 1.8, '6,4'),
    }
    selected = [(k, v) for k, v in curves.items() if k in palette and len(v) >= 2]
    if not selected:
        return '<p class="muted">Not enough NAV history yet to render chart.</p>'

    all_dates = sorted({pt[0] for _, pts in selected for pt in pts})
    all_vals = [pt[1] for _, pts in selected for pt in pts]
    if len(all_dates) < 2:
        return '<p class="muted">Need at least 2 trading days to plot equity curves.</p>'
    vmin, vmax = min(all_vals), max(all_vals)
    pad = max((vmax - vmin) * 0.12, 0.8)
    ymin, ymax = vmin - pad, vmax + pad
    ml, mr, mt, mb = 52, 20, 18, 34
    pw, ph = width - ml - mr, height - mt - mb
    d_idx = {d: i for i, d in enumerate(all_dates)}
    sx = lambda d: ml + (d_idx[d] / max(len(all_dates) - 1, 1)) * pw
    sy = lambda v: mt + (1.0 - (v - ymin) / max(ymax - ymin, 1e-6)) * ph

    parts = [f'<svg viewBox="0 0 {width} {height}" class="chart" role="img" aria-label="Equity curves indexed to 100">']
    for i in range(5):
        yv = ymin + (ymax - ymin) * i / 4
        y = sy(yv)
        parts.append(f'<line x1="{ml}" y1="{y:.1f}" x2="{width-mr}" y2="{y:.1f}" stroke="#e2e8f0" stroke-width="1"/>')
        parts.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" font-size="11" fill="#64748b">{yv:.1f}</text>')
    if ymin < 100 < ymax:
        y0 = sy(100.0)
        parts.append(f'<line x1="{ml}" y1="{y0:.1f}" x2="{width-mr}" y2="{y0:.1f}" stroke="#94a3b8" stroke-dasharray="3,3" stroke-width="1"/>')
    step = max(1, len(all_dates) // 6)
    for i in range(0, len(all_dates), step):
        d = all_dates[i]
        parts.append(f'<text x="{sx(d):.1f}" y="{height-10}" text-anchor="middle" font-size="10" fill="#64748b">{html.escape(d[5:])}</text>')

    legend = []
    for name, pts in selected:
        color, sw, dash = palette[name]
        coords = ' '.join(f'{sx(d):.1f},{sy(v):.1f}' for d, v in pts)
        da = f' stroke-dasharray="{dash}"' if dash else ''
        parts.append(f'<polyline fill="none" stroke="{color}" stroke-width="{sw}"{da} points="{coords}"/>')
        last_v = pts[-1][1]
        legend.append(f'<span class="leg"><i style="background:{color}"></i>{html.escape(name)} <b>{last_v-100:+.2f}%</b></span>')
    parts.append('</svg>')
    return ''.join(parts) + '<div class="legend">' + ''.join(legend) + '</div>'


def render_html_report(data: dict) -> str:
    """Build a clean, self-contained HTML dashboard report."""
    blend = data.get('final_blend') or {}
    health = data.get('health') or {}
    ov = data.get('overlap') or {}
    corr = data.get('correlation') or {}
    fmt = lambda v, suf='': '—' if v is None else f'{v}{suf}'
    sfmt = lambda v, suf='': '—' if v is None else f'{v:+.2f}{suf}'

    port_rows = []
    for p in data.get('portfolios') or []:
        m = p.get('metrics') or {}
        if not m:
            continue
        badge = '<span class="pill real">FINAL</span>' if p['final'] else '<span class="pill">PAPER</span>'
        ret = m.get('total_return_%')
        cls = 'pos' if (ret is not None and ret >= 0) else 'neg'
        port_rows.append(
            f'<tr><td><b>{html.escape(p["id"])}</b> {badge}</td>'
            f'<td>{html.escape(str(m.get("start", "—")))}</td>'
            f'<td>{m.get("trading_days", 0)}</td>'
            f'<td class="{cls}"><b>{sfmt(ret, "%")}</b></td>'
            f'<td>{sfmt(m.get("excess_vs_nifty500_%"), "%")}</td>'
            f'<td>{fmt(m.get("max_drawdown_%"), "%")}</td>'
            f'<td>{fmt(m.get("ann_vol_%"), "%")}</td>'
            f'<td>{fmt(m.get("sharpe"))}</td>'
            f'<td>{p["holdings_count"]}</td>'
            f'<td>{int(round(p["exposure"]*100))}%</td></tr>'
        )

    ov_rows = ''.join(
        f'<tr><td><b>{html.escape(r["symbol"])}</b></td>'
        f'<td>{html.escape(", ".join(r["books"]))}</td>'
        f'<td><b>{r["effective_weight_%"]:.2f}%</b></td></tr>'
        for r in (ov.get('overlapping') or [])
    ) or '<tr><td colspan="3" class="muted">No overlapping holdings across final books.</td></tr>'

    corr_html = '<p class="muted">Not enough overlapping history for correlation matrix.</p>'
    if corr.get('matrix'):
        ids = corr['ids']
        hdr = '<tr><th></th>' + ''.join(f'<th>{html.escape(i)}</th>' for i in ids) + '</tr>'
        body = []
        for r_id, row in zip(ids, corr['matrix']):
            cells = []
            for v in row:
                if v is None:
                    cells.append('<td class="muted">—</td>')
                else:
                    alpha = min(abs(v), 1.0) * 0.55
                    bg = f'rgba(15,118,110,{alpha:.2f})' if v >= 0 else f'rgba(220,38,38,{alpha:.2f})'
                    cells.append(f'<td style="background:{bg}">{v:.2f}</td>')
            body.append(f'<tr><th>{html.escape(r_id)}</th>{"".join(cells)}</tr>')
        corr_html = f'<table class="corr">{hdr}{"".join(body)}</table>'

    tax_rows = ''.join(
        f'<tr><td>{html.escape(r["portfolio"])}</td><td><b>{html.escape(r["symbol"])}</b></td>'
        f'<td>{html.escape(r["bought"])}</td><td>{r["days_held"]}</td><td>{r["days_to_ltcg"]}</td>'
        f'<td><span class="pill">{html.escape(r["tax_status"])}</span></td></tr>'
        for r in (data.get('tax_countdown') or [])[:30]
    ) or '<tr><td colspan="6" class="muted">No open holdings.</td></tr>'

    h_rows = ''.join(
        f'<tr><td><span class="pill {f["level"].lower()}">{f["level"]}</span></td>'
        f'<td>{html.escape(f["area"])}</td><td>{html.escape(f["message"])}</td></tr>'
        for f in (health.get('findings') or [])
    )

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width,initial-scale=1"/>
<title>NSE Engine — Portfolio Analytics Report</title>
<style>
  :root {{ --bg:#f8fafc; --card:#fff; --ink:#0f172a; --muted:#64748b; --line:#e2e8f0; --accent:#0f766e; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:var(--bg); color:var(--ink); }}
  .wrap {{ max-width:1120px; margin:0 auto; padding:24px 18px 48px; }}
  h1 {{ margin:0 0 4px; font-size:24px; }}
  h2 {{ margin:26px 0 10px; font-size:16px; border-bottom:1px solid var(--line); padding-bottom:6px; }}
  .sub {{ color:var(--muted); margin:0 0 20px; font-size:13px; }}
  .kpis {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(160px,1fr)); gap:12px; margin:16px 0; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px 16px; box-shadow:0 1px 2px rgba(15,23,42,.04); }}
  .kpi-l {{ font-size:11px; text-transform:uppercase; letter-spacing:.04em; color:var(--muted); }}
  .kpi-v {{ font-size:22px; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ padding:8px 10px; border-bottom:1px solid var(--line); text-align:left; }}
  th {{ font-size:11px; text-transform:uppercase; color:var(--muted); background:#f1f5f9; }}
  .corr th, .corr td {{ text-align:center; font-variant-numeric:tabular-nums; }}
  .pos {{ color:#0f766e; }} .neg {{ color:#dc2626; }} .muted {{ color:var(--muted); }}
  .pill {{ display:inline-block; font-size:10px; font-weight:700; padding:2px 6px; border-radius:99px; background:#e2e8f0; color:#334155; }}
  .pill.real, .pill.ok {{ background:#ccfbf1; color:#115e59; }}
  .pill.warn {{ background:#fef3c7; color:#92400e; }}
  .pill.error {{ background:#fee2e2; color:#991b1b; }}
  .grid2 {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(320px,1fr)); gap:14px; }}
  .chart {{ width:100%; height:auto; display:block; }}
  .legend {{ display:flex; flex-wrap:wrap; gap:14px; margin-top:8px; font-size:12px; }}
  .leg i {{ display:inline-block; width:12px; height:3px; vertical-align:middle; margin-right:5px; border-radius:2px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>NSE Engine — Enhanced Portfolio Analytics</h1>
  <p class="sub">Generated {html.escape(data['generated'])} · Risk-free rate {data['risk_free_rate_%']}% · Health: <b>{html.escape(health.get('status','?'))}</b></p>

  <div class="kpis">
    <div class="card"><div class="kpi-l">Final Blend Return</div><div class="kpi-v pos">{sfmt(blend.get('total_return_%'), '%')}</div></div>
    <div class="card"><div class="kpi-l">Max Drawdown</div><div class="kpi-v">{fmt(blend.get('max_drawdown_%'), '%')}</div></div>
    <div class="card"><div class="kpi-l">Ann. Volatility</div><div class="kpi-v">{fmt(blend.get('ann_vol_%'), '%')}</div></div>
    <div class="card"><div class="kpi-l">Sharpe Ratio</div><div class="kpi-v">{fmt(blend.get('sharpe'))}</div></div>
    <div class="card"><div class="kpi-l">Effective N (Final)</div><div class="kpi-v">{fmt(ov.get('effective_n'))}</div></div>
    <div class="card"><div class="kpi-l">Overlapping Stocks</div><div class="kpi-v">{len(ov.get('overlapping') or [])}</div></div>
  </div>

  <div class="card">
    <h2 style="margin-top:0">Equity Curves (Indexed to 100)</h2>
    {_svg_equity_chart(data.get('curves') or {})}
  </div>

  <div class="card" style="margin-top:14px;overflow-x:auto">
    <h2 style="margin-top:0">Portfolio Scoreboard</h2>
    <table>
      <thead><tr><th>Portfolio</th><th>Start</th><th>Days</th><th>Return</th><th>vs NIFTY 500</th><th>Max DD</th><th>Ann. Vol</th><th>Sharpe</th><th>Holdings</th><th>Exposure</th></tr></thead>
      <tbody>{''.join(port_rows)}</tbody>
    </table>
  </div>

  <div class="grid2" style="margin-top:14px">
    <div class="card" style="overflow-x:auto">
      <h2 style="margin-top:0">Cross-Portfolio Overlap (Final Books)</h2>
      <p class="sub" style="margin-bottom:8px">Unique stocks: {ov.get('unique_stocks', 0)} · HHI: {fmt(ov.get('hhi'))} · Effective N: {fmt(ov.get('effective_n'))}</p>
      <table><thead><tr><th>Symbol</th><th>Held In</th><th>Est. Combined Wt</th></tr></thead><tbody>{ov_rows}</tbody></table>
    </div>
    <div class="card" style="overflow-x:auto">
      <h2 style="margin-top:0">Daily Return Correlation Matrix</h2>
      {corr_html}
    </div>
  </div>

  <div class="card" style="margin-top:14px;overflow-x:auto">
    <h2 style="margin-top:0">LTCG Tax Countdown (Open Final Holdings)</h2>
    <table><thead><tr><th>Portfolio</th><th>Symbol</th><th>Bought</th><th>Days Held</th><th>Days to LTCG</th><th>Status</th></tr></thead><tbody>{tax_rows}</tbody></table>
  </div>

  <div class="card" style="margin-top:14px;overflow-x:auto">
    <h2 style="margin-top:0">Engine Health Audit ({health.get('errors',0)} errors, {health.get('warnings',0)} warnings)</h2>
    <table><thead><tr><th>Level</th><th>Area</th><th>Message</th></tr></thead><tbody>{h_rows}</tbody></table>
  </div>
</div>
</body>
</html>
"""


def write_report(out_path: str | None = None, save_json: bool = True, rf: float = DEFAULT_RF) -> tuple[dict, str]:
    data = analyze_all(rf=rf)
    if save_json:
        core.atomic_write_json(core.paper_path('analytics.json'), data, indent=1, default=str)
    out_path = out_path or os.path.join(core.HERE, 'reports', 'portfolio_report.html')
    core.atomic_write_text(out_path, render_html_report(data))
    return data, out_path


def main():
    ap = argparse.ArgumentParser(description='NSE Engine portfolio risk, overlap, and HTML report generator.')
    ap.add_argument('--rf', type=float, default=DEFAULT_RF, help='Annual risk-free rate (default 0.065)')
    ap.add_argument('--save', action='store_true', help='Save JSON output to state/analytics.json')
    ap.add_argument('--report', action='store_true', help='Generate self-contained HTML report')
    ap.add_argument('--out', default=None, help='Custom output path for HTML report')
    args = ap.parse_args()

    if args.report:
        data, path = write_report(out_path=args.out, save_json=True, rf=args.rf)
        print(f'Report written to {path}')
    else:
        data = analyze_all(rf=args.rf)
        if args.save:
            core.atomic_write_json(core.paper_path('analytics.json'), data, indent=1, default=str)
            print(f"Saved {core.paper_path('analytics.json')}")

    print(f"\nPortfolio Analytics (rf={data['risk_free_rate_%']}%):")
    print(f"  {'ID':10s} {'Days':>4s} {'Return%':>8s} {'vsN500%':>8s} {'MaxDD%':>7s} {'Vol%':>6s} {'Sharpe':>6s} {'Hold':>4s}")
    for p in data['portfolios']:
        m = p['metrics']
        if not m:
            continue
        f = lambda x, w=8: f"{x:{w}.2f}" if x is not None else f"{'—':>{w}s}"
        print(f"  {p['id']:10s} {m['trading_days']:4d} {f(m.get('total_return_%'))} {f(m.get('excess_vs_nifty500_%'))} {f(m.get('max_drawdown_%'),7)} {f(m.get('ann_vol_%'),6)} {f(m.get('sharpe'),6)} {p['holdings_count']:4d}")
    ov = data['overlap']
    if ov.get('overlapping'):
        print(f"\nCross-portfolio overlap ({len(ov['overlapping'])} stocks, Effective N={ov['effective_n']}):")
        for r in ov['overlapping'][:10]:
            print(f"  {r['symbol']:12s} {','.join(r['books']):18s} ~{r['effective_weight_%']:.2f}%")


if __name__ == '__main__':
    main()
