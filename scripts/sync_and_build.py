#!/usr/bin/env python3
"""Read-only daily sync & builder for Live market+ (nse-engine-enhanced-site).

Downloads the latest public state files from pareshnayak2001-bit/nse-engine (never modifying
any master repo), runs our 5-factor GARP + Quality + Calm-Trend selector and portfolio analytics,
and writes:
  - ideal_portfolio.json
  - analytics.json
  - analytics.html
  - last_updated.json
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sys
import tempfile
import urllib.error
import urllib.request

import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
SITE_ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)

import analytics  # noqa: E402
import core  # noqa: E402
import ideal_portfolio  # noqa: E402
import notify_diff  # noqa: E402
import stops_ohlc  # noqa: E402

UPSTREAM_REPO = os.environ.get('UPSTREAM_REPO', 'pareshnayak2001-bit/nse-engine')
UPSTREAM_BRANCH = os.environ.get('UPSTREAM_BRANCH', 'main')
RAW_BASE = f'https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_BRANCH}'

STATE_FILES = [
    'universe_board.csv',
    'fund_app.csv',
    'quality_score.csv',
    'badges.csv',
    'tight_setups.csv',
    'strong_list.csv',
    'verdicts.csv',
    'rerating.csv',
    'stock_checks.csv',
    'market_signal.json',
    'crash_risk.json',
    'breadth_ledger.json',
    'drift.json',
    'drift_ref.json',
]

REQUIRED_FILES = {'state/universe_board.csv'}

NAV_CSS = """  .topnav { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:10px; background:#0f172a; color:#f8fafc; padding:10px 18px; border-radius:10px; margin-bottom:18px; }
  .topnav a { color:#99f6e4; text-decoration:none; font-size:13px; font-weight:600; margin-left:14px; }
  .topnav a:hover { text-decoration:underline; }
  .topnav .brand { font-weight:700; font-size:14px; letter-spacing:.01em; color:#fff; }
</style>"""

NAV_BAR = """<div class="wrap">
  <nav class="topnav">
    <span class="brand">Live market+ · Enhanced v2.0</span>
    <div>
      <a href="./">Live App</a>
      <a href="./analytics.html">Portfolio Report</a>
      <a href="./selection.html">Selection Upgrades</a>
      <a href="./ideal_portfolio.json">Ideal JSON</a>
      <a href="./analytics.json">Analytics JSON</a>
    </div>
  </nav>"""


def _download(rel_path: str, dst_path: str, required: bool = False) -> bool:
    url = f'{RAW_BASE}/{rel_path}'
    req = urllib.request.Request(url, headers={'User-Agent': 'nse-engine-enhanced-site-sync/1.0'})
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                data = resp.read()
            if data:
                os.makedirs(os.path.dirname(dst_path), exist_ok=True)
                with open(dst_path, 'wb') as f:
                    f.write(data)
                return True
        except urllib.error.HTTPError as e:
            if e.code == 404:
                if required:
                    raise RuntimeError(f'Required upstream file missing (404): {url}') from e
                return False
            if attempt == 2 and required:
                raise
        except Exception:
            if attempt == 2 and required:
                raise
    return False


def _inject_nav(report_html: str) -> str:
    if '.topnav' not in report_html:
        report_html = report_html.replace('</style>', NAV_CSS, 1)
    if 'class="topnav"' not in report_html:
        report_html = report_html.replace('<div class="wrap">', NAV_BAR, 1)
    return report_html


def _strip_volatile_timestamp(obj: dict) -> str:
    """Serialize ignoring generated timestamp so we only commit real data changes."""
    clone = json.loads(json.dumps(obj))
    clone.pop('generated', None)
    if isinstance(clone.get('health'), dict):
        clone['health'].pop('generated', None)
    return json.dumps(clone, sort_keys=True)


def main() -> None:
    with tempfile.TemporaryDirectory(prefix='nse_sync_') as tmp:
        state_dir = os.path.join(tmp, 'state')
        os.makedirs(state_dir, exist_ok=True)

        # 1. Fetch upstream config.yaml (falls back to bundled scripts/config.yaml)
        cfg_path = os.path.join(tmp, 'config.yaml')
        if not _download('config.yaml', cfg_path, required=False):
            cfg_path = os.path.join(HERE, 'config.yaml')
        with open(cfg_path, encoding='utf-8') as f:
            c = yaml.safe_load(f)
        c['data']['path'] = os.path.join(tmp, 'data')
        os.makedirs(os.path.join(c['data']['path'], 'raw'), exist_ok=True)

        # 2. Download shared state files
        ok_state = 0
        for name in STATE_FILES:
            rel = f'state/{name}'
            if _download(rel, os.path.join(state_dir, name), required=(rel in REQUIRED_FILES)):
                ok_state += 1

        # 3. Download per-portfolio holdings, NAV, and trade logs
        ok_port = 0
        for p in c.get('portfolios') or []:
            hf = core.paper_file(p, 'holdings.json')
            nf = core.paper_file(p, 'paper_nav.csv')
            lf = core.paper_file(p, 'paper_log.csv')
            if _download(f'state/{hf}', os.path.join(state_dir, hf), required=False):
                ok_port += 1
            _download(nf, os.path.join(tmp, nf), required=False)
            _download(lf, os.path.join(tmp, lf), required=False)

        print(f'Synced {ok_state}/{len(STATE_FILES)} state files and {ok_port} portfolio holdings from {UPSTREAM_REPO}')

        # 4. Generate ideal_portfolio.json (5-factor GARP + Quality + Calm-Trend model)
        #    Pass 1 identifies the top-35 pool + backups (offline, instant);
        #    then fetch real weekly OHLC bars via yfinance for exact Weekly SuperTrend(10,3) & ATR(14) stops.
        ideal_pass1 = ideal_portfolio.generate_ideal_portfolio(
            state_dir=state_dir,
            top_n=12,
            max_per_sector=2,
            min_turnover_cr=10.0,
            min_qscore=65.0,
            min_cfo_np=0.65,
            max_pledge_pct=15.0,
        )
        ohlc_syms = {s['sym'] for s in (ideal_pass1.get('pool') or [])}
        ohlc_syms.update(s['sym'] for s in (ideal_pass1.get('stocks') or []))
        ohlc_syms.update(s['sym'] for s in (ideal_pass1.get('backups') or []))
        ohlc_stops = stops_ohlc.fetch_ohlc_stops(ohlc_syms, period='2y') if ohlc_syms else {}
        if ohlc_stops:
            ideal = ideal_portfolio.generate_ideal_portfolio(
                state_dir=state_dir,
                top_n=12,
                max_per_sector=2,
                min_turnover_cr=10.0,
                min_qscore=65.0,
                min_cfo_np=0.65,
                max_pledge_pct=15.0,
                ohlc_stops=ohlc_stops,
            )
        else:
            ideal = ideal_pass1

        # 5. Generate analytics.json + analytics.html
        ana = analytics.analyze_all(c=c, base_dir=tmp)
        report_html = _inject_nav(analytics.render_html_report(ana))

        # 6. Write outputs only when data meaningfully changed (prevents noisy empty commits)
        ideal_path = os.path.join(SITE_ROOT, 'ideal_portfolio.json')
        diff_path = os.path.join(SITE_ROOT, 'ideal_diff.json')
        hist_path = os.path.join(SITE_ROOT, 'ideal_history.json')
        ana_path = os.path.join(SITE_ROOT, 'analytics.json')
        html_path = os.path.join(SITE_ROOT, 'analytics.html')
        meta_path = os.path.join(SITE_ROOT, 'last_updated.json')

        changed = []
        old_ideal = core.read_json(ideal_path, default={})
        diff = notify_diff.compute_ideal_diff(old_ideal, ideal)
        if json.dumps(old_ideal, sort_keys=True) != json.dumps(ideal, sort_keys=True):
            core.atomic_write_json(ideal_path, ideal, indent=1)
            changed.append('ideal_portfolio.json')
            core.atomic_write_json(diff_path, diff, indent=1)
            changed.append('ideal_diff.json')

            # Append compact history entry (keep last 60 snapshots)
            hist = core.read_json(hist_path, default=[])
            if not isinstance(hist, list):
                hist = []
            entry = {
                'as_of': ideal.get('as_of'),
                'symbols': [s['sym'] for s in ideal.get('stocks') or []],
                'added': [a['sym'] for a in diff.get('added') or []],
                'removed': [r['sym'] for r in diff.get('removed') or []],
                'breadth_200_%': (ideal.get('market') or {}).get('breadth_200_%'),
                'signal': (ideal.get('market') or {}).get('signal'),
            }
            if not hist or hist[-1].get('as_of') != entry['as_of'] or hist[-1].get('symbols') != entry['symbols']:
                hist.append(entry)
                core.atomic_write_json(hist_path, hist[-60:], indent=1)
                changed.append('ideal_history.json')
        elif not os.path.exists(diff_path):
            core.atomic_write_json(diff_path, diff, indent=1)
            changed.append('ideal_diff.json')

        old_ana = core.read_json(ana_path, default={})
        if _strip_volatile_timestamp(old_ana) != _strip_volatile_timestamp(ana):
            core.atomic_write_json(ana_path, ana, indent=1, default=str)
            core.atomic_write_text(html_path, report_html)
            changed.extend(['analytics.json', 'analytics.html'])

        if changed or not os.path.exists(meta_path):
            now_ist = (dt.datetime.now(dt.UTC) + dt.timedelta(hours=5, minutes=30)).strftime('%Y-%m-%d %H:%M IST')
            meta = {
                'updated_utc': dt.datetime.now(dt.UTC).isoformat(timespec='seconds'),
                'updated_ist': now_ist,
                'as_of': ideal.get('as_of'),
                'upstream_repo': UPSTREAM_REPO,
                'ideal_count': len(ideal.get('stocks') or []),
                'eligible_count': (ideal.get('model') or {}).get('eligible_count'),
                'health_status': (ana.get('health') or {}).get('status'),
                'stale': bool((diff.get('staleness') or {}).get('stale')),
                'added': [a['sym'] for a in diff.get('added') or []],
                'removed': [r['sym'] for r in diff.get('removed') or []],
                'action_high_count': len(diff.get('high_alerts') or []),
                'stop_coverage': (ideal.get('model') or {}).get('stop_coverage') or {},
                'forensic_filtered': (ideal.get('model') or {}).get('forensic_filtered') or {},
                'changed_files': changed,
            }
            core.atomic_write_json(meta_path, meta, indent=1)
            changed.append('last_updated.json')

        print(f"Ideal as_of={ideal.get('as_of')} | stocks={', '.join(s['sym'] for s in ideal['stocks'])}")
        scov = (ideal.get('model') or {}).get('stop_coverage') or {}
        ff = (ideal.get('model') or {}).get('forensic_filtered') or {}
        if scov:
            print(f"Stop coverage: top={scov.get('top')} | pool={scov.get('pool')}")
        if ff:
            print(f"Forensic blocked: {ff}")
        print(f"Diff: +{len(diff['added'])} -{len(diff['removed'])} | high_alerts={len(diff['high_alerts'])} | stale={diff['staleness']['stale']}")
        print(f"Changed files: {changed or 'none (already up to date)'}")
        if changed:
            try:
                notify_diff.send_telegram_if_configured(diff, ideal)
            except Exception as e:
                print(f'Telegram notification failed (non-fatal): {e}')


if __name__ == '__main__':
    main()
