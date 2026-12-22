"""Diff builder, staleness guard, and optional Telegram notifier for Ideal Portfolio updates."""
from __future__ import annotations

import datetime as dt
import os
import urllib.parse
import urllib.request
from typing import Any


def expected_last_nse_date(now_utc: dt.datetime | None = None) -> dt.date:
    """Expected most-recent NSE trading day (IST): today after 21:30 on Mon-Fri, else prior weekday."""
    now_utc = now_utc or dt.datetime.now(dt.UTC)
    ist = now_utc + dt.timedelta(hours=5, minutes=30)
    d = ist.date()
    if not (ist.weekday() < 5 and (ist.hour, ist.minute) >= (21, 30)):
        d -= dt.timedelta(days=1)
    while d.weekday() >= 5:
        d -= dt.timedelta(days=1)
    return d


def staleness_info(as_of_str: str | None, now_utc: dt.datetime | None = None) -> dict[str, Any]:
    exp = expected_last_nse_date(now_utc)
    if not as_of_str:
        return {'stale': True, 'as_of': None, 'expected': exp.isoformat(), 'lag_days': None, 'warning': 'Missing as_of date'}
    try:
        as_of = dt.date.fromisoformat(str(as_of_str)[:10])
    except ValueError:
        return {'stale': True, 'as_of': str(as_of_str), 'expected': exp.isoformat(), 'lag_days': None, 'warning': f'Unparseable as_of: {as_of_str}'}
    lag = (exp - as_of).days
    stale = lag >= 2
    warn = f'Data lagging: Ideal is as of {as_of}, expected >= {exp} ({lag}d behind)' if stale else None
    return {'stale': stale, 'as_of': as_of.isoformat(), 'expected': exp.isoformat(), 'lag_days': lag, 'warning': warn}


def compute_ideal_diff(old: dict[str, Any], new: dict[str, Any], now_utc: dt.datetime | None = None) -> dict[str, Any]:
    """Compare previous vs new ideal_portfolio.json and capture entries, exits, role/stop/weight shifts."""
    old_map = {s['sym']: s for s in (old.get('stocks') or []) if s.get('sym')}
    new_map = {s['sym']: s for s in (new.get('stocks') or []) if s.get('sym')}

    added = [
        {'sym': sym, 'weight_%': new_map[sym].get('weight_%'), 'rp_weight_%': new_map[sym].get('rp_weight_%'),
         'close': new_map[sym].get('close'), 'exit_px': new_map[sym].get('exit_px'), 'score': new_map[sym].get('score_ideal')}
        for sym in new_map if sym not in old_map
    ]
    removed = [
        {'sym': sym, 'old_weight_%': old_map[sym].get('weight_%'), 'old_close': old_map[sym].get('close'), 'old_role': old_map[sym].get('role')}
        for sym in old_map if sym not in new_map
    ]
    role_changes = []
    stop_changes = []
    weight_changes = []
    for sym in new_map:
        if sym not in old_map:
            continue
        o, n = old_map[sym], new_map[sym]
        if o.get('role') != n.get('role'):
            role_changes.append({'sym': sym, 'from': o.get('role'), 'to': n.get('role')})
        o_ex, n_ex = o.get('exit_px'), n.get('exit_px')
        if o_ex and n_ex and abs(float(n_ex) / float(o_ex) - 1.0) >= 0.01:
            stop_changes.append({'sym': sym, 'from': o_ex, 'to': n_ex, 'type': n.get('exit_type')})
        o_w, n_w = o.get('weight_%'), n.get('weight_%')
        if o_w is not None and n_w is not None and abs(float(n_w) - float(o_w)) >= 0.5:
            weight_changes.append({'sym': sym, 'from': o_w, 'to': n_w})

    high_alerts = [it for it in (new.get('action_queue') or []) if it.get('severity') == 'HIGH']
    stale = staleness_info(new.get('as_of'), now_utc=now_utc)
    has_changes = bool(added or removed or role_changes or stop_changes)

    return {
        'from_as_of': old.get('as_of'),
        'to_as_of': new.get('as_of'),
        'generated_ist': ((now_utc or dt.datetime.now(dt.UTC)) + dt.timedelta(hours=5, minutes=30)).strftime('%Y-%m-%d %H:%M IST'),
        'has_changes': has_changes,
        'added': added,
        'removed': removed,
        'role_changes': role_changes,
        'stop_changes': stop_changes,
        'weight_changes': weight_changes,
        'high_alerts': high_alerts,
        'staleness': stale,
    }


def format_telegram_message(diff: dict[str, Any], ideal: dict[str, Any]) -> str:
    mkt = ideal.get('market') or {}
    lines = [f"🎯 Ideal Portfolio Update ({diff.get('to_as_of')})"]
    if diff.get('from_as_of') and diff.get('from_as_of') != diff.get('to_as_of'):
        lines[0] += f" vs {diff['from_as_of']}"
    lines.append(f"Market: {mkt.get('signal', '?')} · Breadth >200D: {mkt.get('breadth_200_%')}% · Eq Rule: {mkt.get('equity_exposure_%')}%")

    if diff.get('added'):
        lines.append('')
        lines.append('➕ ADDED:')
        for a in diff['added']:
            lines.append(f"  {a['sym']} @ ₹{a['close']} (wt {a['weight_%']}%, stop ₹{a['exit_px']})")
    if diff.get('removed'):
        lines.append('')
        lines.append('➖ REMOVED:')
        for r in diff['removed']:
            lines.append(f"  {r['sym']} (was {r['old_weight_%']}%)")
    if diff.get('role_changes'):
        lines.append('')
        lines.append('🔁 ROLE CHANGES: ' + ', '.join(f"{x['sym']} ({x['from']}→{x['to']})" for x in diff['role_changes']))
    if diff.get('stop_changes'):
        lines.append('')
        lines.append('🛑 STOP MOVES:')
        for s in diff['stop_changes'][:8]:
            lines.append(f"  {s['sym']}: ₹{s['from']} → ₹{s['to']}")
    if diff.get('high_alerts'):
        lines.append('')
        lines.append('🚨 HIGH ALERTS:')
        for h in diff['high_alerts'][:8]:
            lines.append(f"  {h['title']} — {h['detail']}")
    if (diff.get('staleness') or {}).get('stale'):
        lines.append('')
        lines.append('⚠️ ' + str(diff['staleness'].get('warning')))

    lines.append('')
    lines.append('https://pareshnayak2001-bit.github.io/nse-engine-enhanced-site/')
    return '\n'.join(lines)


def send_telegram_if_configured(diff: dict[str, Any], ideal: dict[str, Any]) -> bool:
    """Send Telegram diff alert ONLY when secrets exist AND something meaningful changed or fired."""
    tok = os.environ.get('TELEGRAM_BOT_TOKEN', '').strip()
    chat = os.environ.get('TELEGRAM_CHAT_ID', '').strip()
    if not (tok and chat):
        print('Telegram secrets not set; skipping diff alert.')
        return False
    should_send = bool(diff.get('has_changes') or diff.get('high_alerts') or (diff.get('staleness') or {}).get('stale'))
    if not should_send:
        print('No Ideal portfolio changes or high alerts; Telegram alert skipped.')
        return False
    msg = format_telegram_message(diff, ideal)
    for i in range(0, len(msg), 3800):
        body = urllib.parse.urlencode({'chat_id': chat, 'text': msg[i:i + 3800], 'disable_web_page_preview': 'true'}).encode()
        req = urllib.request.Request(f'https://api.telegram.org/bot{tok}/sendMessage', data=body)
        with urllib.request.urlopen(req, timeout=30) as resp:
            resp.read()
    print('Sent Telegram Ideal Portfolio diff alert.')
    return True
