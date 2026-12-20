#!/usr/bin/env python3
"""Data and state integrity checker for nse-engine.

Inspects config.yaml, paper holdings JSON files, NAV CSVs, trade logs,
raw bhavcopy store (if present), index closes, and cached risk files.
Reports structured OK / WARN / ERROR findings without modifying any state.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import json
import math
import os
import sys

import pandas as pd

import core


def _finding(level: str, area: str, message: str) -> dict:
    return {'level': level, 'area': area, 'message': message}


def check_config(c: dict) -> list[dict]:
    errors, warnings = core.validate_config(c)
    out = [_finding('ERROR', 'config', e) for e in errors]
    out += [_finding('WARN', 'config', w) for w in warnings]
    if not errors and not warnings:
        out.append(_finding('OK', 'config', f"config.yaml valid ({len(c.get('portfolios') or [])} portfolios)"))
    return out


def check_portfolios(c: dict, base_dir: str | None = None) -> list[dict]:
    base_dir = base_dir or core.HERE
    state_dir = os.path.join(base_dir, 'state')
    findings: list[dict] = []
    today = dt.date.today()

    for p in c.get('portfolios') or []:
        pid = p.get('id', 'main')
        hp = os.path.join(state_dir, core.paper_file(p, 'holdings.json'))
        navp = os.path.join(base_dir, core.paper_file(p, 'paper_nav.csv'))
        logp = os.path.join(base_dir, core.paper_file(p, 'paper_log.csv'))

        # Holdings JSON checks
        if os.path.exists(hp):
            try:
                with open(hp, encoding='utf-8') as f:
                    st = json.load(f)
            except Exception as e:
                findings.append(_finding('ERROR', f'holdings:{pid}', f'corrupted JSON: {e}'))
                continue
            cash = st.get('cash', 0.0)
            if not isinstance(cash, (int, float)) or not math.isfinite(cash):
                findings.append(_finding('ERROR', f'holdings:{pid}', f'invalid cash value: {cash!r}'))
            elif cash < -1.0:
                findings.append(_finding('ERROR', f'holdings:{pid}', f'negative cash balance: Rs {cash:,.2f}'))
            units = st.get('units') or {}
            bad_units = [s for s, u in units.items() if not isinstance(u, (int, float)) or not math.isfinite(u) or u <= 0]
            if bad_units:
                findings.append(_finding('ERROR', f'holdings:{pid}', f'non-positive/NaN units for: {", ".join(bad_units)}'))
            if p.get('exit') == 'supertrend_weekly' and units:
                miss_exit = [s for s in units if s not in (st.get('exit_level') or {})]
                if miss_exit:
                    findings.append(_finding('WARN', f'holdings:{pid}', f'missing exit_level for: {", ".join(miss_exit[:8])}'))
            pend = st.get('pending')
            if isinstance(pend, dict) and pend.get('signal_date'):
                try:
                    sd = dt.date.fromisoformat(str(pend['signal_date'])[:10])
                    age = (today - sd).days
                    if age > 5:
                        findings.append(_finding('WARN', f'holdings:{pid}', f'pending order from {sd} is {age} days old'))
                except ValueError:
                    findings.append(_finding('WARN', f'holdings:{pid}', f'unparseable pending signal_date: {pend["signal_date"]!r}'))
            if st.get('held_signal'):
                findings.append(_finding('WARN', f'holdings:{pid}', f'rebalance currently ON HOLD: {st["held_signal"].get("why")}'))
        else:
            findings.append(_finding('WARN', f'holdings:{pid}', f'missing {os.path.basename(hp)}'))

        # NAV CSV checks
        if os.path.exists(navp):
            try:
                nav = pd.read_csv(navp)
            except Exception as e:
                findings.append(_finding('ERROR', f'nav:{pid}', f'unreadable CSV: {e}'))
                continue
            if nav.empty:
                findings.append(_finding('WARN', f'nav:{pid}', 'NAV file is empty'))
            else:
                req = {'date', 'paper_value_rs', 'paper_return_%'}
                missing_cols = req - set(nav.columns)
                if missing_cols:
                    findings.append(_finding('ERROR', f'nav:{pid}', f'missing columns: {sorted(missing_cols)}'))
                else:
                    dups = int(nav['date'].duplicated().sum())
                    if dups:
                        findings.append(_finding('ERROR', f'nav:{pid}', f'{dups} duplicate date row(s) in NAV'))
                    dates = pd.to_datetime(nav['date'], errors='coerce')
                    if dates.isna().any():
                        findings.append(_finding('ERROR', f'nav:{pid}', 'unparseable date(s) in NAV'))
                    elif not dates.is_monotonic_increasing:
                        findings.append(_finding('ERROR', f'nav:{pid}', 'NAV dates are not sorted ascending'))
                    vals = pd.to_numeric(nav['paper_value_rs'], errors='coerce')
                    if vals.isna().any() or (vals <= 0).any():
                        findings.append(_finding('ERROR', f'nav:{pid}', 'NaN or non-positive paper_value_rs detected'))
                    elif len(vals) > 1:
                        rets = vals.pct_change().dropna()
                        spikes = rets[rets.abs() > 0.25]
                        if not spikes.empty:
                            idx = spikes.index[0]
                            findings.append(_finding(
                                'WARN',
                                f'nav:{pid}',
                                f'extreme single-day NAV move ({spikes.iloc[0]*100:+.1f}% on {nav.loc[idx, "date"]}) — check for missing price or split',
                            ))

        # Trade log CSV checks
        if os.path.exists(logp):
            try:
                lg = pd.read_csv(logp)
            except Exception as e:
                findings.append(_finding('ERROR', f'log:{pid}', f'unreadable CSV: {e}'))
                continue
            if not lg.empty and 'exec_price' in lg.columns:
                px = pd.to_numeric(lg['exec_price'], errors='coerce')
                bad_px = lg[px.isna() | (px <= 0)]
                if not bad_px.empty:
                    findings.append(_finding('ERROR', f'log:{pid}', f'{len(bad_px)} trade(s) with invalid/zero exec_price'))

    return findings


def check_data_store(c: dict) -> list[dict]:
    findings: list[dict] = []
    raw_dir = os.path.join(c['data']['path'], 'raw')
    files = sorted(glob.glob(os.path.join(raw_dir, '*.csv.gz')))
    if not files:
        findings.append(_finding('WARN', 'data', 'no raw bhavcopy files in data/raw (run `python engine.py update` to populate)'))
        return findings

    dates = []
    for f in files:
        bn = os.path.basename(f)[:8]
        try:
            dates.append(dt.datetime.strptime(bn, '%Y%m%d').date())
        except ValueError:
            continue
    if dates:
        last = max(dates)
        age = (dt.date.today() - last).days
        if age > 5:
            findings.append(_finding('WARN', 'data', f'latest raw bhavcopy ({last}) is {age} days old'))
        else:
            findings.append(_finding('OK', 'data', f'{len(dates)} raw bhavcopies stored (latest {last})'))

    yf_tmp = glob.glob(os.path.join(raw_dir, '*.yf.csv.gz'))
    if yf_tmp:
        findings.append(_finding('WARN', 'data', f'{len(yf_tmp)} temporary yfinance stand-in file(s) awaiting official bhavcopy'))

    idx_path = core.index_path(c)
    if os.path.exists(idx_path):
        idx = core.load_index(c)
        if idx.empty:
            findings.append(_finding('WARN', 'index', 'index.csv exists but is empty'))
        else:
            last_i = idx.index[-1].date()
            findings.append(_finding('OK', 'index', f'{len(idx)} index days (latest {last_i})'))
    else:
        findings.append(_finding('WARN', 'index', 'data/index/index.csv not yet created'))
    return findings


def run_health_check(c: dict | None = None, base_dir: str | None = None) -> dict:
    c = c or core.cfg(validate=False)
    findings = check_config(c) + check_portfolios(c, base_dir=base_dir) + check_data_store(c)
    n_err = sum(1 for f in findings if f['level'] == 'ERROR')
    n_warn = sum(1 for f in findings if f['level'] == 'WARN')
    status = 'ERROR' if n_err else ('WARN' if n_warn else 'OK')
    return {
        'generated': dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),
        'status': status,
        'errors': n_err,
        'warnings': n_warn,
        'findings': findings,
    }


def main():
    ap = argparse.ArgumentParser(description='Audit nse-engine config, state, NAV, and data integrity.')
    ap.add_argument('--json', action='store_true', help='Print report as JSON')
    ap.add_argument('--strict', action='store_true', help='Exit non-zero on WARN as well as ERROR')
    args = ap.parse_args()
    res = run_health_check()
    if args.json:
        print(json.dumps(res, indent=2))
    else:
        print(f"Health status: {res['status']} ({res['errors']} errors, {res['warnings']} warnings)")
        for f in res['findings']:
            icon = {'OK': 'OK  ', 'WARN': 'WARN', 'ERROR': 'ERR '}[f['level']]
            print(f"  [{icon}] {f['area']:18s} {f['message']}")
    if res['errors'] > 0 or (args.strict and res['warnings'] > 0):
        sys.exit(1)


if __name__ == '__main__':
    main()
