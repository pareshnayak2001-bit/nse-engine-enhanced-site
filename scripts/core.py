"""Shared code: config, validation, atomic I/O, data store, panel caching, adjusted prices, features, the rule, fundamentals."""
import os, io, re, glob, math, json, time, random, pickle, hashlib, zipfile, logging, tempfile, datetime as dt
import urllib.request, urllib.error, urllib.parse
import numpy as np, pandas as pd, yaml

HERE = os.path.dirname(os.path.abspath(__file__))
UA = {'User-Agent': 'Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120 Safari/537.36'}
log = logging.getLogger('engine')
VALID_REGIMES = {'nifty200_half', 'breadth200_40', 'breadth200_twostep', 'none', None}
VALID_RANKS = {None, 'momentum', 'enhanced_momentum', 'blend_quality', 'growth_first', 'new_listings'}
VALID_EXITS = {None, 'supertrend_weekly'}

def atomic_write_bytes(path, data):
    """Write bytes atomically via a temp file in the same directory + os.replace."""
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=parent, prefix='.tmp_', suffix='.part')
    try:
        with os.fdopen(fd, 'wb') as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise

def atomic_write_text(path, text, encoding='utf-8'):
    atomic_write_bytes(path, text.encode(encoding))

def atomic_write_json(path, obj, indent=1, default=str, separators=None):
    kw = {'default': default}
    if separators is not None:
        kw['separators'] = separators
    else:
        kw['indent'] = indent
    atomic_write_text(path, json.dumps(obj, **kw))

def read_json(path, default=None):
    if not os.path.exists(path):
        return {} if default is None else default
    with open(path, encoding='utf-8') as f:
        return json.load(f)

def validate_config(c):
    """Validate config.yaml structure and values. Returns (errors, warnings) lists."""
    errors, warnings = [], []
    if not isinstance(c, dict):
        return ['config root must be a mapping'], []
    for sec in ('rule', 'portfolio', 'data', 'outputs'):
        if sec not in c or not isinstance(c[sec], dict):
            errors.append(f'missing or invalid section: {sec}')
    if errors:
        return errors, warnings

    R, P0, D = c['rule'], c['portfolio'], c['data']
    top_n = R.get('top_n', 0)
    keep_rank = R.get('keep_rank', 0)
    if not (isinstance(top_n, int) and top_n >= 1):
        errors.append(f'rule.top_n must be >= 1, got {top_n!r}')
    if not (isinstance(keep_rank, int) and keep_rank >= top_n):
        errors.append(f'rule.keep_rank ({keep_rank!r}) must be >= rule.top_n ({top_n!r})')
    if R.get('regime') not in VALID_REGIMES:
        errors.append(f'rule.regime invalid: {R.get("regime")!r}')
    if not (0 < float(R.get('max_vol_quantile', 0.9)) <= 1.0):
        errors.append('rule.max_vol_quantile must be in (0, 1]')
    if not (0 < float(R.get('near_high', 0.75)) <= 1.0):
        errors.append('rule.near_high must be in (0, 1]')
    if float(P0.get('capital', 0)) <= 0:
        errors.append('portfolio.capital must be > 0')
    cost = float(P0.get('cost_per_side', 0))
    if not (0 <= cost < 0.05):
        errors.append(f'portfolio.cost_per_side out of range [0, 0.05): {cost}')
    if int(D.get('history_days', 0)) < 300:
        errors.append('data.history_days must be >= 300 for 200-DMA and 12m momentum')
    gap = float(D.get('screener_gap_seconds', 8))
    if gap < 4:
        warnings.append(f'data.screener_gap_seconds ({gap}) < 4s risks Screener rate-limiting')

    seen_ids, seen_tabs = set(), set()
    for p in c.get('portfolios') or []:
        pid = p.get('id')
        if not pid:
            errors.append('portfolio entry missing id')
            continue
        if pid in seen_ids:
            errors.append(f'duplicate portfolio id: {pid}')
        seen_ids.add(pid)
        tab = p.get('sheet_tab')
        if tab:
            if tab in seen_tabs:
                errors.append(f'duplicate sheet_tab {tab!r} on portfolio {pid}')
            seen_tabs.add(tab)
        ptop = int(p.get('top_n', top_n))
        pkeep = int(p.get('keep_rank', keep_rank))
        if ptop < 1 or pkeep < ptop:
            errors.append(f'[{pid}] invalid top_n={ptop} / keep_rank={pkeep}')
        if p.get('regime') is not None and p.get('regime') not in VALID_REGIMES:
            errors.append(f'[{pid}] invalid regime: {p.get("regime")!r}')
        if p.get('rank') not in VALID_RANKS:
            errors.append(f'[{pid}] invalid rank: {p.get("rank")!r}')
        if p.get('exit') not in VALID_EXITS:
            errors.append(f'[{pid}] invalid exit: {p.get("exit")!r}')
        sr = p.get('size_rank')
        if sr is not None:
            if not (isinstance(sr, (list, tuple)) and len(sr) == 2 and 1 <= sr[0] <= sr[1]):
                errors.append(f'[{pid}] invalid size_rank: {sr!r}')
        band = p.get('rebalance_band')
        if band is not None and not (0 <= float(band) < 1.0):
            errors.append(f'[{pid}] invalid rebalance_band: {band!r}')
        cr = p.get('crash_rule')
        if cr is not None:
            if not (isinstance(cr, dict) and 0 < float(cr.get('fall', 0)) < 0.5 and int(cr.get('days', 0)) >= 1 and int(cr.get('out_days', 0)) >= 1):
                errors.append(f'[{pid}] invalid crash_rule: {cr!r}')
        if p.get('seed_signal'):
            try:
                pd.Timestamp(p['seed_signal'])
            except Exception:
                errors.append(f'[{pid}] invalid seed_signal date: {p["seed_signal"]!r}')
        rday = p.get('rebalance_day')
        if rday is not None and not (1 <= int(rday) <= 23):
            warnings.append(f'[{pid}] unusual rebalance_day={rday}')
        if p.get('growth_eps') is not None and p.get('rank') != 'growth_first':
            warnings.append(f'[{pid}] growth_eps set but rank != growth_first')
        if p.get('quality_weight') is not None and not (0 <= float(p['quality_weight']) <= 1):
            errors.append(f'[{pid}] quality_weight must be in [0, 1]')

    targets = ((c.get('wealth') or {}).get('targets') or {})
    if targets:
        total = sum(float(v) for v in targets.values())
        if abs(total - 100.0) > 0.01:
            errors.append(f'wealth.targets sum to {total}, expected 100')
    for k, pat in ((c.get('smart_money') or {}).get('investors') or {}).items():
        try:
            re.compile(pat, re.I)
        except re.error as e:
            errors.append(f'smart_money.investors[{k!r}] invalid regex: {e}')
    for k, pat in ((c.get('smart_money') or {}).get('foreign') or {}).items():
        try:
            re.compile(pat, re.I)
        except re.error as e:
            errors.append(f'smart_money.foreign[{k!r}] invalid regex: {e}')
    return errors, warnings

def cfg(validate=False):
    with open(os.path.join(HERE, 'config.yaml'), encoding='utf-8') as f:
        c = yaml.safe_load(f)
    d = c['data']['dir']; c['data']['path'] = d if os.path.isabs(d) else os.path.join(HERE, d)
    c['data']['start'] = (dt.date.today() - dt.timedelta(days=int(c['data'].get('history_days', 600)))).isoformat()
    for sub in ['raw', 'index', 'screener', 'state', 'cache']:
        os.makedirs(os.path.join(c['data']['path'], sub), exist_ok=True)
    if validate:
        errs, warns = validate_config(c)
        for w in warns:
            log.warning('config warning: %s', w)
        if errs:
            raise ValueError('Invalid config.yaml: ' + '; '.join(errs))
    return c

def setup_logging(c, name):
    log_dir = os.path.join(c['data']['path'], 'logs')
    os.makedirs(log_dir, exist_ok=True)
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s %(message)s',
        handlers=[logging.FileHandler(os.path.join(log_dir, f'{name}.log')), logging.StreamHandler()],
    )

def http_get(url, timeout=30, tries=4, backoff=5, headers=None):
    hdrs = {**UA, **(headers or {})}
    last_err = None
    for a in range(tries):
        try:
            req = urllib.request.Request(url, headers=hdrs)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return None
            last_err = e
            mult = 6 if e.code == 429 else (2 if e.code >= 500 else 1)
            wait = backoff * (a + 1) * mult + random.uniform(0, 1.5)
            if a + 1 < tries:
                time.sleep(wait)
        except Exception as e:
            last_err = e
            if a + 1 < tries:
                time.sleep(backoff * (a + 1) + random.uniform(0, 1.0))
    raise RuntimeError(f'failed after {tries} tries: {url} ({last_err})')

# ───────────────────────── NSE bhavcopy (official archives) ─────────────────────────
NEW_FORMAT_FROM = dt.date(2024, 7, 8)
SERIES = {'EQ': 0, 'BE': 1, 'BZ': 2}

def bhav_url(d):
    if d >= NEW_FORMAT_FROM:
        return f'https://nsearchives.nseindia.com/content/cm/BhavCopy_NSE_CM_0_0_0_{d:%Y%m%d}_F_0000.csv.zip'
    mon = d.strftime('%b').upper()
    return f'https://nsearchives.nseindia.com/content/historical/EQUITIES/{d:%Y}/{mon}/cm{d:%d}{mon}{d:%Y}bhav.csv.zip'

def parse_bhav_zip(raw, d):
    z = zipfile.ZipFile(io.BytesIO(raw)); x = pd.read_csv(io.BytesIO(z.read(z.namelist()[0])), dtype=str)
    x.columns = [c.strip() for c in x.columns]
    if 'TckrSymb' in x.columns:
        x = x.rename(columns={'TckrSymb': 'SYMBOL', 'SctySrs': 'SERIES', 'ClsPric': 'CLOSE', 'PrvsClsgPric': 'PREVCLOSE', 'TtlTrfVal': 'TOTTRDVAL',
                              'HghPric': 'HIGH', 'LwPric': 'LOW', 'TtlTradgVol': 'TOTTRDQTY'})
    x = x[['SYMBOL', 'SERIES', 'CLOSE', 'PREVCLOSE', 'TOTTRDVAL', 'HIGH', 'LOW', 'TOTTRDQTY', 'ISIN']].copy()
    for c in ['SYMBOL', 'SERIES', 'ISIN']: x[c] = x[c].fillna('').str.strip()
    x = x[x['SERIES'].isin(SERIES) & ~x['ISIN'].str.startswith('INF') & ~x['SYMBOL'].str.contains(r'-RE\d*$', regex=True)]   # no ETFs/MF units/rights entitlements
    for c in ['CLOSE', 'PREVCLOSE', 'TOTTRDVAL', 'HIGH', 'LOW', 'TOTTRDQTY']: x[c] = pd.to_numeric(x[c], errors='coerce')
    x = x.assign(p=x['SERIES'].map(SERIES)).sort_values('p').drop_duplicates('SYMBOL')
    x.insert(0, 'date', pd.Timestamp(d))
    return x[['date', 'SYMBOL', 'CLOSE', 'PREVCLOSE', 'TOTTRDVAL', 'HIGH', 'LOW', 'TOTTRDQTY']]

def raw_path(c, d): return os.path.join(c['data']['path'], 'raw', f'{d:%Y%m%d}.csv.gz')
def none_path(c, d): return os.path.join(c['data']['path'], 'raw', f'{d:%Y%m%d}.none')

def symbol_changes(c):
    p = os.path.join(c['data']['path'], 'symbolchange.csv')
    if not os.path.exists(p) or time.time() - os.path.getmtime(p) > 7 * 86400:
        raw = http_get('https://nsearchives.nseindia.com/content/equities/symbolchange.csv')
        if raw:
            atomic_write_bytes(p, raw)
    s = pd.read_csv(p, dtype=str, encoding='latin-1'); s.columns = [x.strip() for x in s.columns]
    s = s.rename(columns={s.columns[1]: 'old', s.columns[2]: 'new', s.columns[3]: 'eff'})
    s['old'] = s['old'].str.strip(); s['new'] = s['new'].str.strip()
    s['eff'] = pd.to_datetime(s['eff'].str.strip(), format='%d-%b-%Y', errors='coerce')
    return s.dropna(subset=['eff']).sort_values('eff')

def _raw_cache_key(c, files, tag):
    """Deterministic cache key based on raw file list, mtimes, symbolchange and corporate_actions mtimes."""
    h = hashlib.sha256()
    h.update(f'{tag}|{len(files)}|'.encode())
    for f in files:
        try:
            st = os.stat(f)
            h.update(f'{os.path.basename(f)}:{st.st_size}:{int(st.st_mtime)}|'.encode())
        except OSError:
            pass
    for extra in (os.path.join(c['data']['path'], 'symbolchange.csv'), state_path(c, 'corporate_actions.csv')):
        try:
            st = os.stat(extra)
            h.update(f'{os.path.basename(extra)}:{st.st_size}:{int(st.st_mtime)}|'.encode())
        except OSError:
            pass
    return h.hexdigest()[:16]

def clear_caches():
    """Clear in-process module caches (useful for tests or multi-date runs)."""
    global _RD, _BSE_IDS
    _RD = None
    _BSE_IDS = None
    _gold.clear()

def build_panel(c, use_cache=True):
    """Split/bonus-adjusted closes (A) and traded value (TV, Rs) for every NSE equity traded in the last `history_days`.
    Uses an automatic binary cache in data/cache/ keyed by raw bhavcopy + corporate_actions state so sequential scripts
    skip re-decompressing 600 gzipped CSVs."""
    cut = c['data']['start'].replace('-', '')
    files = [f for f in sorted(glob.glob(os.path.join(c['data']['path'], 'raw', '*.csv.gz'))) if os.path.basename(f)[:8] >= cut]
    if not files:
        raise FileNotFoundError(f'No raw bhavcopy files found in {os.path.join(c["data"]["path"], "raw")} on/after {cut}')
    cache_dir = os.path.join(c['data']['path'], 'cache')
    cache_file = os.path.join(cache_dir, 'panel.pkl')
    key = _raw_cache_key(c, files, 'panel_v2') if use_cache else None
    if use_cache and os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as fp:
                ck, A, TV = pickle.load(fp)
            if ck == key:
                return A, TV
        except Exception as e:
            log.debug('panel cache read skipped: %s', e)
    L = pd.concat([pd.read_csv(f, parse_dates=['date'], usecols=['date', 'SYMBOL', 'CLOSE', 'TOTTRDVAL'],
                               dtype={'SYMBOL': str, 'CLOSE': 'float32', 'TOTTRDVAL': 'float64'}) for f in files], ignore_index=True)
    for _, r in symbol_changes(c).iterrows():
        m = (L['SYMBOL'] == r['old']) & (L['date'] < r['eff'])
        if m.any(): L.loc[m, 'SYMBOL'] = r['new']
    L = L[~L['SYMBOL'].astype(str).str.contains(r'-RE\d*$', regex=True)]
    L = L.sort_values('date').drop_duplicates(['date', 'SYMBOL'], keep='last')
    C = L.pivot(index='date', columns='SYMBOL', values='CLOSE').sort_index()
    TV = L.pivot(index='date', columns='SYMBOL', values='TOTTRDVAL').reindex_like(C)
    f = corporate_factors(c, C)
    A = C * f.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
    A = A.where(A > 0)
    if use_cache:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            key = _raw_cache_key(c, files, 'panel_v2')
            atomic_write_bytes(cache_file, pickle.dumps((key, A, TV), protocol=pickle.HIGHEST_PROTOCOL))
        except Exception as e:
            log.debug('panel cache write skipped: %s', e)
    return A, TV

RATIOS = np.array([1/2, 1/3, 1/4, 1/5, 1/10, 2/3, 2/5, 3/4, 1/6, 1/20, 3/5, 2, 3, 4, 5, 10])

def corporate_factors(c, C):
    """Split/bonus factors. NSE bhavcopies are unadjusted (PREVCLOSE too), so an overnight gap beyond the 20% price
    band is checked against Yahoo's split-adjusted series (exact factor, or 'real move'); stocks Yahoo lacks are
    snapped to the nearest standard ratio when the leftover move fits inside the band. Decisions are cached."""
    cp = state_path(c, 'corporate_actions.csv')
    known = pd.read_csv(cp, parse_dates=['date']) if os.path.exists(cp) else pd.DataFrame(columns=['date', 'symbol', 'gap', 'factor', 'source'])
    r = C / C.ffill(limit=5).shift(1)
    cand = r.where((r < 0.78) | (r > 1.6)).stack().dropna()
    seen = set(zip(pd.to_datetime(known['date']), known['symbol']))
    todo = [(d, s, g) for (d, s), g in cand.items() if (d, s) not in seen]
    if todo:
        syms = sorted({s for _, s, _ in todo}); yr = {}
        try:
            import yfinance as yf
            for i in range(0, len(syms), 100):
                part = [s + '.NS' for s in syms[i:i + 100]]
                y = yf.download(part, start=c['data']['start'], auto_adjust=True, progress=False, threads=True)
                if y is None or y.empty: continue
                cl = y['Close'] if isinstance(y.columns, pd.MultiIndex) else y[['Close']].rename(columns={'Close': part[0]})
                for k in cl.columns: yr[k[:-3]] = cl[k] / cl[k].ffill(limit=5).shift(1)
        except Exception as e:
            log.warning('yfinance check for corporate actions failed (%s); using standard-ratio snapping', e)
        rows = []
        for d, s, g in todo:
            m = yr[s].get(d, np.nan) if s in yr else np.nan
            if pd.notna(m) and m > 0:
                rows.append((d, s, g, g / m if abs(np.log(g / m)) > np.log(1.25) else 1.0, 'yahoo'))
            else:
                dd = np.abs(np.log(g) - np.log(RATIOS))
                rows.append((d, s, g, RATIOS[dd.argmin()] if dd.min() < np.log(1.2) else 1.0, 'ratio'))
        known = pd.concat([known, pd.DataFrame(rows, columns=known.columns)], ignore_index=True)
        known.to_csv(cp, index=False)
        log.info('corporate actions: checked %d new gap(s)', len(rows))
    f = pd.DataFrame(1.0, index=C.index, columns=C.columns)
    adj_rows = known[known['factor'] != 1.0]
    if not adj_rows.empty:
        r_idx = f.index.get_indexer(pd.to_datetime(adj_rows['date']))
        c_idx = f.columns.get_indexer(adj_rows['symbol'])
        valid = (r_idx >= 0) & (c_idx >= 0)
        if valid.any():
            arr = f.to_numpy(copy=True)
            arr[r_idx[valid], c_idx[valid]] = adj_rows['factor'].to_numpy(dtype=float)[valid]
            f = pd.DataFrame(arr, index=C.index, columns=C.columns)
    return f

# ───────────────────────── NSE daily index closes ─────────────────────────
IDX = {'nifty 50': 'NIFTY50', 'nifty 500': 'NIFTY500', 'nifty200 momentum 30': 'MOM30'}

def index_path(c): return os.path.join(c['data']['path'], 'index', 'index.csv')

def load_index(c):
    p = index_path(c)
    return pd.read_csv(p, index_col=0, parse_dates=True) if os.path.exists(p) else pd.DataFrame(columns=list(IDX.values()))

def parse_index_file(raw, d):
    x = pd.read_csv(io.BytesIO(raw)); x.columns = [k.strip() for k in x.columns]
    close = [k for k in x.columns if k.lower().startswith('closing')][0]; out = {}
    for _, r in x.iterrows():
        k = str(r[x.columns[0]]).strip().lower()
        if k in IDX: out[IDX[k]] = pd.to_numeric(r[close], errors='coerce')
    return out

# ───────────────────────── features and the rule ─────────────────────────
def features(A, TV, I):
    Cf = A.ffill(limit=5); r = Cf.pct_change(fill_method=None); F = {'C': Cf, 'TV': TV}
    for k, n in [('r6m', 126), ('r12m', 252)]: F[k] = Cf / Cf.shift(n) - 1
    F['vol'] = r.rolling(252, min_periods=200).std() * math.sqrt(252)
    F['dma50'] = Cf.rolling(50, min_periods=45).mean(); F['dma200'] = Cf.rolling(200, min_periods=180).mean()
    F['hi52'] = Cf.rolling(252, min_periods=200).max()
    F['adv'] = TV.rolling(20, min_periods=15).median()
    F['n'] = Cf.notna().rolling(260, min_periods=1).sum()
    n50 = I['NIFTY50'].reindex(Cf.index).ffill()
    F['nifty'] = n50; F['nifty_dma200'] = n50.rolling(200, min_periods=180).mean()
    # market breadth: % of the 500 most-traded stocks (>= 200 days of prices, price >= 20) above their 200-day average
    top = F['adv'].where((F['n'] >= 200) & (Cf >= 20)).rank(axis=1, ascending=False) <= 500
    F['br200'] = 100 * ((Cf > F['dma200']) & top).sum(axis=1) / top.sum(axis=1).replace(0, np.nan)
    return F

def z(s):
    s = s.replace([np.inf, -np.inf], np.nan)
    sd = s.std()
    if pd.isna(sd) or sd == 0:
        return pd.Series(0.0, index=s.index).where(s.notna())
    return (s - s.mean()) / sd

def momentum_scores(F, t, c, p=None):
    """p = one entry of config 'portfolios' (optional): its own liquidity floor and size bucket
    (size_rank [lo, hi] = rank by 20-day median traded value among eligible stocks; 1-100 ~ large, 101-250 ~ mid, 251-500 ~ small)."""
    R = c['rule']; p = p or {}
    floor = p.get('min_turnover_cr', R['min_turnover_cr'])
    rfloor = p.get('size_rank_floor_cr', floor)      # size ranks can be taken among a wider set (e.g. >= Rs 1 Cr), then the floor applied
    base = (F['C'].loc[t] >= R['min_price']) & (F['n'].loc[t] >= 250) & F['r12m'].loc[t].notna()
    el = base & (F['adv'].loc[t] >= rfloor * 1e7)
    if p.get('size_rank'):
        lo, hi = p['size_rank']; rk = F['adv'].loc[t][el].rank(ascending=False, method='first')
        el = el & el.index.isin(rk[(rk >= lo) & (rk <= hi)].index)
    el = el & (F['adv'].loc[t] >= floor * 1e7)
    v = F['vol'].loc[t][el]; C = F['C'].loc[t][el]
    s = (z(F['r6m'].loc[t][el] / v) + z(F['r12m'].loc[t][el] / v)) / 2       # NSE Momentum Index method
    ok = (C > F['dma200'].loc[t][el]) & (F['dma50'].loc[t][el] > F['dma200'].loc[t][el]) \
        & (C >= R['near_high'] * F['hi52'].loc[t][el]) & (v <= v.quantile(R['max_vol_quantile']))
    s = s.where(ok).dropna()
    if p.get('ipo_min_days'):
        s = pd.concat([s, ipo_scores(F, t, c, p, base & (F['adv'].loc[t] >= floor * 1e7))])
    return s.sort_values(ascending=False)

def bse_young(c, index, nse_symbols=None):
    """18 Dec 2026 (PARESH chose: NSE Ltd + other BSE-only stocks in the NEW LISTINGS 10 paper book): young BSE-only listings from the
    stored BSE bhavcopies (bse_watch.py), as extra columns for the NSE panel. Only stocks first traded after the BSE store's 5th
    day (so they really are new listings), price >= 50, >= Rs 10 Cr/day median. Returns (closes, traded value Rs, {symbol: isin})
    on `index`, or None. A symbol that clashes with an NSE one gets '-BSE'; duplicate BSE symbols are disambiguated with code."""
    import bse_watch
    try: bse_watch.fetch(c)          # today's BSE bhavcopy (the BSE-only tab step runs later in the evening job)
    except Exception as e: log.warning('BSE fetch failed, using stored days: %s', e)
    P = bse_watch.panel(c)
    if P is None: return None
    Ab, TVb, meta = P
    first = Ab.apply(lambda x: x.first_valid_index())
    young = first[first > Ab.index[min(5, len(Ab) - 1)]].index
    adv = TVb[young].iloc[-20:].median(); last = Ab[young].ffill(limit=5).iloc[-1]
    ok = [k for k in young if last.get(k, 0) >= 50 and adv.get(k, 0) >= 1e8]
    if not ok: return None
    nse_set = set(nse_symbols) if nse_symbols is not None else set()
    used, names = set(), {}
    for k in ok:
        raw_sym = meta.at[k, 'sym'] if isinstance(meta.at[k, 'sym'], str) and meta.at[k, 'sym'].strip() else str(k)
        sym = raw_sym.strip()
        if sym in nse_set:
            sym = f'{sym}-BSE'
        if sym in used:
            sym = f'{sym}-{k}'
        used.add(sym)
        names[k] = sym
    Cb = Ab[ok].rename(columns=names).reindex(index); Tb = TVb[ok].rename(columns=names).reindex(index)
    return Cb, Tb, {names[k]: str(meta.at[k, 'isin']) for k in ok}

def weekly_supertrend_close(C, period=10, mult=3.0):
    """Weekly SuperTrend from closes only (BSE-only stocks: the BSE store keeps no daily high/low), same rules as weekly_supertrend."""
    C = C.ffill(limit=5); d = C.index; wk = d.to_period('W-FRI'); last = pd.Series(d, index=d).groupby(wk).max()
    Wc = C.groupby(wk).last(); Wh = C.groupby(wk).max(); Wl = C.groupby(wk).min()
    if d[-1].weekday() != 4: Wc, Wh, Wl, last = Wc.iloc[:-1], Wh.iloc[:-1], Wl.iloc[:-1], last.iloc[:-1]
    pc = Wc.shift(1)
    tr = np.fmax(np.fmax((Wh - Wl).to_numpy(), (Wh - pc).abs().to_numpy()), (Wl - pc).abs().to_numpy())
    atr = pd.DataFrame(tr, index=Wc.index, columns=Wc.columns).ewm(alpha=1 / period, adjust=False, min_periods=period).mean().to_numpy()
    hl2 = ((Wh + Wl) / 2).to_numpy(); wc = Wc.to_numpy(); ub0, lb0 = hl2 + mult * atr, hl2 - mult * atr
    n, m = wc.shape
    if n == 0: return {}
    fu, fl = ub0[0].copy(), lb0[0].copy(); up = np.ones(m, bool)
    for w in range(1, n):
        pcw = wc[w - 1]
        fu = np.where(np.isnan(fu) | (ub0[w] < fu) | (pcw > fu), ub0[w], fu)
        fl = np.where(np.isnan(fl) | (lb0[w] > fl) | (pcw < fl), lb0[w], fl)
        nu = np.where(up, ~(wc[w] < fl), wc[w] > fu)
        up = np.where(np.isnan(wc[w]) | np.isnan(atr[w]), up, nu)
    we = last.iloc[-1].date()
    return {s: {'up': bool(up[i]), 'level': float(fl[i] if up[i] else fu[i]), 'week_end': we} for i, s in enumerate(Wc.columns) if not np.isnan(atr[-1][i])}

def new_listing_scores(F, t, c, p):
    """🆕 NEW LISTINGS 10 (17 Dec 2026, PARESH: "NSE Ltd gave me 45%, get such shares in our logic"; backtest/newlist_bt.py):
    ONLY young listings, min_age..249 trading days since listing (before MID 10 / GROWTH 10 can hold them), all sizes.
    Score = return since day 5 after listing (max 6 months) / volatility since listing. Filters: price >= 50, liquidity floor
    (default Rs 10 Cr/day), above its 50-day (or since-listing) average, within 25% of the high since listing, not above the
    regular stocks' 90% volatility cut, return > 0; strong=True also needs close above the listing-day close and within 10%
    of the high since listing. NSE only."""
    R = c['rule']; C = F['C']; d = C.index.get_loc(t); floor = p.get('min_turnover_cr', 10)
    if 'nl_first' not in F:
        nn = C.notna().to_numpy(); first = nn.argmax(axis=0); first = np.where(nn.any(axis=0), first, len(C))
        F['nl_first'] = pd.Series(first, index=C.columns)
        r = C.pct_change(fill_method=None)
        F['nl_vol'] = r.rolling(252, min_periods=20).std() * math.sqrt(252)
        F['nl_hi'] = C.rolling(252, min_periods=1).max(); F['nl_ma'] = C.rolling(50, min_periods=15).mean()
    first = F['nl_first']; age = d - first
    ct = C.loc[t]; adv = F['adv'].loc[t]; vs = F['nl_vol'].loc[t]
    el = (first > 5) & (age >= int(p.get('min_age', 21))) & (age < 250) & (ct >= R['min_price']) & (adv >= floor * 1e7) & vs.notna()
    if not el.any(): return pd.Series(dtype=float)
    base = (C.loc[t] >= R['min_price']) & (F['n'].loc[t] >= 250) & F['r12m'].loc[t].notna() & (adv >= floor * 1e7)
    vcut = F['vol'].loc[t][base].quantile(R['max_vol_quantile'])
    idx = el[el].index
    col_pos = C.columns.get_indexer(idx)
    f0 = first[idx].to_numpy(dtype=int)
    k0 = np.maximum(np.minimum(f0 + 5, d - 15), d - 126)
    c_arr = C.to_numpy()
    p0 = c_arr[k0, col_pos]
    c_now = ct[idx].to_numpy(dtype=float)
    with np.errstate(divide='ignore', invalid='ignore'):
        ret = np.where(p0 > 0, c_now / p0 - 1.0, np.nan)
    ma_now = F['nl_ma'].loc[t, idx].to_numpy(dtype=float)
    hi_now = F['nl_hi'].loc[t, idx].to_numpy(dtype=float)
    v_now = vs[idx].to_numpy(dtype=float)
    ok = np.isfinite(ret) & (ret > 0) & (c_now > ma_now) & (c_now >= R['near_high'] * hi_now) & (v_now <= vcut) & (v_now > 0)
    if p.get('strong'):
        list_px = c_arr[f0, col_pos]
        ok = ok & (c_now > list_px) & (c_now >= 0.9 * hi_now)
    return pd.Series(ret[ok] / v_now[ok], index=idx[ok], dtype=float).sort_values(ascending=False)

def ipo_scores(F, t, c, p, regular):
    """Recent listings (ipo_min_days..249 trading days old) that the 1-year rule can't score yet (29 Nov 2026, PARESH; backtest/ipo_bt.py).
    Score = return since listing (from day 5, max 6 months) / volatility since listing, put on the regular stocks' 6m z scale.
    Same filters: price, liquidity floor, size rank (ranked together with regular stocks), above 50-day average (min 20 days),
    within 25% of the high since listing, not above the regular 90% volatility cut."""
    R = c['rule']; C = F['C']; d = C.index.get_loc(t); floor = p.get('min_turnover_cr', R['min_turnover_cr'])
    if 'first' not in F:
        nn = C.notna().to_numpy(); first = nn.argmax(axis=0); first = np.where(nn.any(axis=0), first, len(C))
        F['first'] = pd.Series(first, index=C.columns)
        r = C.pct_change(fill_method=None)
        F['vol_short'] = r.rolling(252, min_periods=40).std() * math.sqrt(252)
        F['hi_since'] = C.rolling(252, min_periods=1).max(); F['ma_short'] = C.rolling(50, min_periods=20).mean()
    first = F['first']; age = d - first
    ct = C.loc[t]; adv = F['adv'].loc[t]; vs = F['vol_short'].loc[t]
    el = (first > 5) & (age >= p['ipo_min_days']) & (age < 250) & (ct >= R['min_price']) & (adv >= floor * 1e7) & vs.notna()
    if not el.any(): return pd.Series(dtype=float)
    idx = el[el].index; k0 = np.maximum(np.minimum(first[idx].to_numpy() + 5, d - 20), d - 126)
    base_px = C.to_numpy()[k0, [C.columns.get_loc(x) for x in idx]]
    ret = pd.Series(ct[idx].to_numpy() / base_px - 1, index=idx); v = vs[idx]
    vcut = F['vol'].loc[t][regular].quantile(R['max_vol_quantile'])
    ok = ret.notna() & (ct[idx] > F['ma_short'].loc[t][idx]) & (ct[idx] >= R['near_high'] * F['hi_since'].loc[t][idx]) & (v <= vcut)
    if p.get('size_rank'):
        lo, hi = p['size_rank']; rk = pd.concat([adv[regular], adv[idx]]).rank(ascending=False, method='first')
        ok = ok & rk[idx].between(lo, hi)
    x6 = (F['r6m'].loc[t] / F['vol'].loc[t])[regular]
    return ((ret / v - x6.mean()) / x6.std())[ok]

def exposure(F, t, c, p=None):
    """Share of capital in stocks. Market rule per portfolio (config 'regime', else rule.regime):
    nifty200_half = NIFTY 50 below its 200-DMA -> 50%; breadth200_40 = under 40% of the 500 most-traded stocks above
    their 200-DMA -> 50% (2015-2026 backtest: MID 10 kept its return and the biggest fall shrank from -36% to -29%); none = 100%."""
    reg = (p or {}).get('regime', c['rule']['regime'])
    if reg == 'nifty200_half':
        a, b = F['nifty'].loc[t], F['nifty_dma200'].loc[t]
        return 1.0 if (pd.isna(b) or a > b) else 0.5
    if reg == 'breadth200_40':
        v = F['br200'].loc[t]
        return 1.0 if (pd.isna(v) or v >= 40) else 0.5
    if reg == 'breadth200_twostep':   # 29 Nov 2026 test (with the rest in gold): 22.9%/yr vs 21.1%, same -29% worst fall, better in both halves
        v = F['br200'].loc[t]
        e = 1.0 if (pd.isna(v) or v >= 40) else 0.5 if v >= 25 else 0.0
        return 0.0 if crash_on(F, t, p) else e
    return 0.0 if crash_on(F, t, p) else 1.0

def crash_on(F, t, p=None):
    """17 Dec 2026 (PARESH chose; backtest/r17_long.py + combo17_bt.py): crash rule. When NIFTY 50 has fallen >= `fall` (7%) over
    `days` (5) trading days at any close in the last `out_days` (20) sessions, the book holds no stocks (all in gold).
    MID 10 2005-now 21.2%/yr vs 20.7, worst fall -29% vs -47% (2008 -7% vs -31%); 50/50 mix 2017-now with the cash-flow skip
    37.8% vs 35.2%, better in both halves."""
    cr = (p or {}).get('crash_rule')
    if not cr: return False
    n = F['nifty'].loc[:t].dropna()
    k = int(cr.get('days', 5)); w = int(cr.get('out_days', 20)) + 1
    if len(n) < k + w: return False
    f = (n / n.shift(k) - 1).iloc[-w:]
    return bool((f <= -float(cr.get('fall', 0.07))).any())

def cfo_negative(c, sym, asof):
    """17 Dec 2026 (PARESH chose; backtest/r17_fund.py): latest annual cash from operations usable on `asof` (year-end + 92 days)
    is negative. GROWTH 10 does not BUY such a stock: 38.2%/yr vs 36.1, both halves better. None = no data (not skipped)."""
    from bs4 import BeautifulSoup
    html = _screener_page(c, sym)
    if not html: return None
    cf = _table(BeautifulSoup(html, 'lxml'), 'cash-flow')
    if cf is None or cf.empty: return None
    cols = list(cf.columns); v = _row(cf, cols, 'Cash from Operating')
    avail = pd.Series([pd.Timestamp(int(k[-4:]), MON[k[:3]], 1) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=92) for k in cols], index=cols)
    v = v[(avail <= pd.Timestamp(asof)).to_numpy() & v.notna().to_numpy()]
    if v.empty: return None
    return bool(v.iloc[-1] < 0)

_gold = {}
def gold_price(t, sym='GOLDBEES'):
    """Close of the gold ETF on or before day t (yfinance; NSE bhavcopy files here leave ETFs out). None if not available."""
    if sym not in _gold:
        try:
            import yfinance as yf
            y = yf.download(sym + '.NS', period='3mo', auto_adjust=False, progress=False)['Close'].squeeze().dropna()
            y.index = pd.to_datetime(y.index).tz_localize(None); _gold[sym] = y
        except Exception as e:
            log.warning('gold price %s failed: %s', sym, e); _gold[sym] = pd.Series(dtype=float)
    y = _gold[sym]; y = y[y.index <= pd.Timestamp(t)]
    return float(y.iloc[-1]) if len(y) else None

def pick(ranked, held, c, fscore=None, p=None, block=(), tax_keep=()):
    """Apply the optional Piotroski filter (only where fundamentals exist), then top-N with the keep-rank buffer.
    A portfolio entry may set its own top_n / keep_rank. `block`: stocks not to BUY (holdings are kept); the next-ranked comes up."""
    R = dict(c['rule']); R.update({k: v for k, v in (p or {}).items() if k in ('top_n', 'keep_rank')})
    if fscore is not None and R.get('piotroski_min', 0):
        f = fscore.reindex(ranked.index)
        ranked = ranked[f.isna() | (f >= R['piotroski_min'])]
    names = list(ranked.index); zone = set(names[:R['keep_rank']])
    keep = [s for s in held if s in zone] + [s for s in held if s not in zone and s in tax_keep]   # tax_keep: see run_monthly tax_hold_days
    return (keep + [s for s in names if s not in keep and s not in block])[:R['top_n']], ranked

# ───────────────────────── Quality blend (quality10 backtest, variant E) ─────────────────────────
def quality_from_html(html, asof):
    """Point-in-time annual quality figures from a Screener page: the last fiscal year usable on `asof` (year-end + 92 days).
    Returns dict roce, roe, de, np_cagr3, sales_cagr3, cfo_to_np, fin (bank/financial) or {}."""
    from bs4 import BeautifulSoup
    s = BeautifulSoup(html, 'lxml')
    pl, bs, ra, cf = (_table(s, k) for k in ['profit-loss', 'balance-sheet', 'ratios', 'cash-flow'])
    if pl is None or pl.empty: return {}
    cols = list(pl.columns)
    bank = _row(pl, cols, 'Revenue').notna().any() and not _row(pl, cols, 'Sales').notna().any()
    m = re.search(r'title="Broad Sector">([^<]*)<', html)
    d = pd.DataFrame({'sales': _row(pl, cols, 'Sales', 'Revenue'), 'np': _row(pl, cols, 'Net Profit'), 'eqcap': _row(bs, cols, 'Equity Capital'),
                      'reserves': _row(bs, cols, 'Reserves'), 'borrow': _row(bs, cols, 'Borrowings', 'Borrowing'), 'roce': _row(ra, cols, 'ROCE'),
                      'cfo': _row(cf, cols, 'Cash from Operating')})
    d['avail'] = [pd.Timestamp(int(k[-4:]), MON[k[:3]], 1) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=92) for k in cols]
    d = d.dropna(subset=['np']).sort_values('avail').reset_index(drop=True)
    eq = d['eqcap'] + d['reserves']; prev = lambda x, k=1: x.shift(k)
    d['roe'] = 100 * d['np'] / ((eq + prev(eq).fillna(eq)) / 2)
    d['de'] = d['borrow'] / eq
    d['cfo_to_np'] = np.where(d['np'] > 0, d['cfo'] / d['np'], np.nan)
    g = lambda x: np.where((x > 0) & (prev(x, 3) > 0), (x / prev(x, 3)) ** (1 / 3) - 1, np.nan)
    d['np_cagr3'] = g(d['np']); d['sales_cagr3'] = g(d['sales'])
    d = d[d['avail'] <= pd.Timestamp(asof)]
    if d.empty: return {}
    a = d.iloc[-1]
    return {'roce': float(a['roce']) if pd.notna(a['roce']) else float(a['roe']), 'roe': float(a['roe']), 'de': float(a['de']),
            'np_cagr3': float(a['np_cagr3']), 'sales_cagr3': float(a['sales_cagr3']),
            'cfo_to_np': float(a['cfo_to_np']) if pd.notna(a['cfo_to_np']) else np.nan,
            'fin': bool(bank or (m and m.group(1).strip() == 'Financial Services'))}

def quality_table(c, syms, asof, fetch_top=0, max_age_days=90):
    """Quality figures for `syms`; fetches missing/stale Screener pages for the first `fetch_top` symbols."""
    out = {}
    for i, s in enumerate(syms):
        p = screener_path(c, s)
        if i < fetch_top and (not os.path.exists(p) or time.time() - os.path.getmtime(p) > max_age_days * 86400):
            try: _screener_page(c, s, max_age_days=max_age_days)
            except Exception as e: log.warning('screener fetch %s: %s', s, e)
        if os.path.exists(p):
            try:
                with open(p, encoding='utf-8', errors='replace') as fp:
                    q = quality_from_html(fp.read(), asof)
                if q: out[s] = q
            except Exception as e: log.warning('quality parse failed for %s: %s', s, e)
    return pd.DataFrame(out).T if out else pd.DataFrame(columns=['roce', 'roe', 'de', 'np_cagr3', 'sales_cagr3', 'fin'])

def blend_quality(c, ranked, asof, p):
    """Re-rank the Calm Trend list: (1-w) x momentum percentile + w x quality percentile (quality = mean percentile of
    ROCE (ROE for financials), low D/E (skipped for financials), 3y profit CAGR, 3y sales CAGR; no data = 0.5)."""
    if ranked.empty: return ranked, pd.DataFrame()
    w = float(p.get('quality_weight', 0.4))
    Q = quality_table(c, list(ranked.index), asof, fetch_top=int(p.get('fundamentals_top_k', 120)))
    Q = Q.reindex(ranked.index)
    fin = Q['fin'].fillna(False).astype(bool)
    num = lambda k: pd.to_numeric(Q[k], errors='coerce')
    parts = [num('roce').rank(pct=True), (-num('de')).where(~fin).rank(pct=True), num('np_cagr3').rank(pct=True), num('sales_cagr3').rank(pct=True)]
    q = pd.concat(parts, axis=1).mean(axis=1).fillna(0.5)
    score = (1 - w) * ranked.rank(pct=True) + w * q.rank(pct=True)
    return score.sort_values(ascending=False), Q

def _screener_chart(c, sym, max_age_days=6, query='Price+to+Earning-Median+PE-EPS', suffix='.chart.json'):
    """Shared cached fetcher for Screener chart JSON API (avoids duplicate fetches & rate-limit sleeps)."""
    cp = os.path.join(c['data']['path'], 'screener', sym + suffix)
    if not os.path.exists(cp) or time.time() - os.path.getmtime(cp) > max_age_days * 86400:
        html = _screener_page(c, sym)
        m = re.search(r'data-company-id="(\d+)"', html)
        if not m:
            return None
        j = None
        for cflag in ['true', 'false']:
            time.sleep(c['data'].get('screener_gap_seconds', 8))
            try:
                raw = http_get(f'https://www.screener.in/api/company/{m.group(1)}/chart/?q={query}&days=1825&consolidated={cflag}', tries=3, backoff=20)
                j = json.loads(raw) if raw else None
            except Exception:
                j = None
            if j and j.get('datasets'):
                break
        if not j:
            return None
        atomic_write_json(cp, j, separators=(',', ':'))
    try:
        return read_json(cp, default=None)
    except Exception:
        return None

def growth_series(c, sym, max_age_days=6):
    """TTM EPS and TTM sales history from Screener's chart data (public, no login), each point dated when the result was
    published. Returns {'eps': [(date, v)], 'sales': [(date, v)]} (empty lists if unknown). Cached in data/screener.
    Reuses the shared .chart.json cache for EPS to halve Screener requests."""
    cp = os.path.join(c['data']['path'], 'screener', sym + '.growth.json')
    if os.path.exists(cp) and time.time() - os.path.getmtime(cp) <= max_age_days * 86400:
        try: return read_json(cp, default={'eps': [], 'sales': []})
        except Exception: pass
    out = {'eps': [], 'sales': []}
    try:
        j_eps = _screener_chart(c, sym, max_age_days=max_age_days, query='Price+to+Earning-Median+PE-EPS', suffix='.chart.json')
        if j_eps:
            for d in j_eps.get('datasets', []):
                if d.get('metric') == 'EPS':
                    v = [[x[0], float(x[1])] for x in d.get('values', []) if x[1] is not None]
                    if v and not out['eps']:
                        out['eps'] = v
        j_sales = _screener_chart(c, sym, max_age_days=max_age_days,
                                  query='Market+Cap+to+Sales-Median+Market+Cap+to+Sales-Sales', suffix='.sales_chart.json')
        if j_sales:
            for d in j_sales.get('datasets', []):
                if d.get('metric') == 'Sales' or (d.get('metric') not in ('Market Cap to Sales',) and 'Median' not in str(d.get('label', ''))):
                    v = [[x[0], float(x[1])] for x in d.get('values', []) if x[1] is not None]
                    if v and not out['sales']:
                        out['sales'] = v
    except Exception as e:
        log.warning('growth data %s: %s', sym, e)
    atomic_write_json(cp, out, separators=(',', ':'))
    return out

def yoy_growth(series, asof, lag_days=7):
    """Latest value known by asof (7-day lag) vs the value about a year earlier; None if unknown or the base is not positive."""
    if not series: return None
    t = pd.Timestamp(asof) - pd.Timedelta(days=lag_days)
    pts = [(pd.Timestamp(d), v) for d, v in series if pd.Timestamp(d) <= t]
    if not pts or (t - pts[-1][0]).days > 200: return None
    d1, v1 = pts[-1]; prev = [(d, v) for d, v in pts if d <= d1 - pd.Timedelta(days=330)]
    if not prev or (d1 - prev[-1][0]).days > 420 or prev[-1][1] <= 0: return None
    return v1 / prev[-1][1] - 1

def growth_first(c, ranked, asof, p):
    """GROWTH 10 / 20 paper portfolios (6 Dec 2026, PARESH; backtest/growth_bt.py): among the top `growth_pool` (50) of the
    momentum list, stocks with TTM EPS up >= growth_eps (50%) and TTM sales up >= growth_sales (30%) vs a year earlier go
    first (in momentum order), then the rest of the list. 2018-now: 32.7%/yr vs MID 10 28.8%, but 2018-20 weaker on the
    survivorship-safe test, so paper only."""
    if ranked.empty: return ranked, pd.DataFrame()
    pool = list(ranked.index[:int(p.get('growth_pool', 50))]); rows = {}
    for s in pool:
        g = growth_series(c, s); rows[s] = {'eps_g': yoy_growth(g.get('eps'), asof), 'sales_g': yoy_growth(g.get('sales'), asof)}
    if p.get('growth_check_quarters'):   # 6 Dec 2026 (PARESH): the latest 4 quarters must agree (TTM EPS up vs the 4 quarters a year
        import fund_app                    # earlier); GREAVESCOT showed +50% on the chart but -24% and a loss quarter in its results
        for s in pool:
            try: rows[s]['q_eps_g'] = fund_app.parse(_screener_page(c, s)).get('eps_g')
            except Exception as e: log.warning('quarter EPS check %s: %s', s, e); rows[s]['q_eps_g'] = None
    G = pd.DataFrame(rows).T
    qok = lambda s: not p.get('growth_check_quarters') or rows[s].get('q_eps_g') is None or rows[s]['q_eps_g'] > 0
    ok = lambda s: (rows[s]['eps_g'] or -9) >= float(p.get('growth_eps', 0.5)) and (rows[s]['sales_g'] or -9) >= float(p.get('growth_sales', 0.3)) and qok(s)
    first = [s for s in pool if ok(s)]
    order = first + [s for s in ranked.index if s not in first]
    log.info('[%s] growth first: %d of top %d are strong growers: %s', p.get('id'), len(first), len(pool), ', '.join(first[:15]))
    if p.get('growth_check_quarters'):
        out_ = [s for s in pool if s not in first and (rows[s]['eps_g'] or -9) >= float(p.get('growth_eps', 0.5)) and (rows[s]['sales_g'] or -9) >= float(p.get('growth_sales', 0.3))]
        if out_: log.info('[%s] not counted as growers (latest 4 quarters disagree): %s', p.get('id'), ', '.join(f"{s} ({rows[s]['q_eps_g']:+.0f}%)" for s in out_))
    return pd.Series(np.arange(len(order), 0, -1, dtype=float), index=order), G

# ───────────────────────── Screener fundamentals (public pages, no login) ─────────────────────────
MON = {m: i for i, m in enumerate(['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec'], 1)}

def _num(x):
    try: return float(str(x).replace(',', '').replace('%', '').strip())
    except ValueError: return np.nan

def _table(soup, sid):
    sec = soup.find('section', id=sid)
    if sec is None or sec.find('table') is None: return None
    df = pd.read_html(io.StringIO(str(sec.find('table'))))[0]
    df.iloc[:, 0] = df.iloc[:, 0].astype(str).str.replace('\xa0', ' ').str.replace('+', '').str.strip()
    df = df.set_index(df.columns[0]); keep = {}
    for col in df.columns:
        m = re.match(r'^([A-Z][a-z]{2}) (\d{4})(\s*\(S\))?$', re.sub(r'\s+', ' ', str(col)).strip())
        if m and m.group(1) in MON: keep.setdefault(f'{m.group(1)} {m.group(2)}', col)
    out = df[list(keep.values())].map(_num); out.columns = list(keep); return out

def _row(df, cols, *names):
    if df is not None:
        for n in names:
            for r in df.index:
                if str(r).lower().startswith(n.lower()): return df.loc[r].reindex(cols)
    return pd.Series(np.nan, index=cols)

def fscore_from_html(html, asof):
    """8-point Piotroski F-score from the latest fiscal year usable on `asof` (year-end + 92 days)."""
    from bs4 import BeautifulSoup
    s = BeautifulSoup(html, 'lxml')
    pl, bs, cf = (_table(s, k) for k in ['profit-loss', 'balance-sheet', 'cash-flow'])
    if pl is None or pl.empty: return np.nan
    cols = list(pl.columns)
    d = pd.DataFrame({'sales': _row(pl, cols, 'Sales', 'Revenue'), 'np': _row(pl, cols, 'Net Profit'), 'opm': _row(pl, cols, 'OPM', 'Financing Margin'),
                      'eqcap': _row(bs, cols, 'Equity Capital'), 'borrow': _row(bs, cols, 'Borrowings', 'Borrowing'),
                      'ta': _row(bs, cols, 'Total Assets'), 'cfo': _row(cf, cols, 'Cash from Operating')})
    d['avail'] = [pd.Timestamp(int(k[-4:]), MON[k[:3]], 1) + pd.offsets.MonthEnd(0) + pd.Timedelta(days=92) for k in cols]
    d = d[d['avail'] <= pd.Timestamp(asof)].dropna(subset=['np'])
    if len(d) < 2: return np.nan
    a, b = d.iloc[-1], d.iloc[-2]
    roa = lambda r: r['np'] / r['ta'] if r['ta'] else np.nan
    lev = lambda r: (r['borrow'] if pd.notna(r['borrow']) else 0) / r['ta'] if r['ta'] else np.nan
    tr = lambda r: r['sales'] / r['ta'] if r['ta'] else np.nan
    return float(sum([a['np'] > 0, a['cfo'] > 0, roa(a) > roa(b), a['cfo'] > a['np'], lev(a) <= lev(b),
                      a['eqcap'] <= b['eqcap'] * 1.001, a['opm'] > b['opm'], tr(a) > tr(b)]))

def screener_path(c, sym): return os.path.join(c['data']['path'], 'screener', sym + '.html')

def fscores(c, syms, asof):
    out = {}
    for s in syms:
        p = screener_path(c, s)
        if os.path.exists(p):
            try:
                with open(p, encoding='utf-8', errors='replace') as fp:
                    out[s] = fscore_from_html(fp.read(), asof)
            except Exception as e: log.warning('fscore parse failed for %s: %s', s, e)
    return pd.Series(out, dtype=float)

def state_path(c, name): return os.path.join(c['data']['path'], 'state', name)   # cache-only state (rebuildable)

def paper_file(p, name):
    """Per-portfolio file names: the main portfolio keeps the original names, others get a suffix."""
    if p.get('id', 'main') == 'main': return name
    stem, ext = os.path.splitext(name); return f"{stem}_{p['id']}{ext}"

def paper_path(name):
    """Paper-portfolio state that must persist: kept in the repo's state/ folder and committed after each run."""
    os.makedirs(os.path.join(HERE, 'state'), exist_ok=True); return os.path.join(HERE, 'state', name)

# ───────────────────────── info columns: TTM EPS streak and PE vs 5-year median (Screener chart data) ─────────────────────────
_BSE_IDS = None
def _bse_id(sym):
    """BSE code of a BSE-only board stock (universe_board.csv bse_code), else None."""
    global _BSE_IDS
    if _BSE_IDS is None:
        _BSE_IDS = {}
        try:
            b = pd.read_csv(paper_path('universe_board.csv'), dtype=str)
            if 'bse_code' in b:
                _BSE_IDS = {r.symbol: r.bse_code.split('.')[0] for r in b.itertuples() if isinstance(r.bse_code, str) and r.bse_code.strip()}
        except Exception: pass
    return _BSE_IDS.get(sym)

def _screener_page(c, sym, max_age_days=30, url_id=None):
    """url_id: Screener's id when it is not the NSE symbol (BSE-only stocks use their BSE code, e.g. NSE Ltd = 544937; looked up
    from the board when not given)."""
    url_id = url_id or _bse_id(sym)
    p = screener_path(c, sym)
    if not os.path.exists(p) or time.time() - os.path.getmtime(p) > max_age_days * 86400:
        q = urllib.parse.quote(str(url_id or sym), safe='')
        for url in [f'https://www.screener.in/company/{q}/consolidated/', f'https://www.screener.in/company/{q}/']:
            time.sleep(c['data'].get('screener_gap_seconds', 8))
            try: raw = http_get(url, tries=3, backoff=20)
            except RuntimeError: raw = None
            if raw and raw.count(b'<td') > 60:
                atomic_write_bytes(p, raw)
                break
    if os.path.exists(p):
        with open(p, encoding='utf-8', errors='replace') as fp:
            return fp.read()
    return ''

def pe_eps_info(c, sym):
    """Returns {'eps_up4': 'Yes'/'No'/'', 'eps_streak': n, 'pe': x, 'pe_median5y': y} from Screener's chart data (5 years).
    TTM EPS points carry the date each result was published, so this is what was known at the time."""
    j = _screener_chart(c, sym, max_age_days=6, query='Price+to+Earning-Median+PE-EPS', suffix='.chart.json')
    if not j:
        return {}
    out = {}
    for d in j.get('datasets', []):
        v = [x for x in d.get('values', []) if x[1] is not None]
        if d.get('metric') == 'EPS' and v:
            e = [float(x[1]) for x in v]; e = [x for i, x in enumerate(e) if i == 0 or x != e[i - 1]]   # drop repeated (unchanged) points
            n = 0
            for i in range(len(e) - 1, 0, -1):
                if e[i] > e[i - 1]: n += 1
                else: break
            out['eps_streak'] = n; out['eps_up4'] = 'Yes' if n >= 4 else 'No'
        elif d.get('metric') == 'Price to Earning' and v: out['pe'] = float(v[-1][1])
        elif 'Median' in str(d.get('label', '')) and v: out['pe_median5y'] = float(v[-1][1])
    return out


def fii_dii_info(c, sym):
    """Latest FII / DII holding from Screener's quarterly shareholding table, with change vs last quarter and vs a year ago.
    Returns {'fii': '20.4% (+0.2 / +1.0)', 'dii': ...} (strings for the sheet) or {}."""
    html = _screener_page(c, sym)
    i = html.find('id="quarterly-shp"')
    if i < 0: return {}
    t = html[i:html.find('</table>', i)]; out = {}
    for row in re.findall(r'<tr[^>]*>([\s\S]*?)</tr>', t):
        cells = [re.sub(r'<[^>]+>', '', x).replace('&nbsp;', ' ').strip() for x in re.findall(r'<td[^>]*>([\s\S]*?)</td>', row)]
        if len(cells) < 2: continue
        lab = cells[0].replace('+', '').strip().lower()
        key = 'fii' if lab.startswith('fii') else ('dii' if lab.startswith('dii') else None)
        if not key: continue
        v = [_num(x.replace('%', '')) for x in cells[1:]]
        v = [x for x in v if x is not None and x == x]
        if not v: continue
        f = lambda b: '—' if b is None else f'{v[-1] - b:+.1f}'
        out[key] = f'{v[-1]:.1f}% ({f(v[-2] if len(v) > 1 else None)} / {f(v[-5] if len(v) > 4 else None)})'
    return out


def weekly_supertrend(c, period=10, mult=3.0):
    """Weekly SuperTrend(period, mult) on split-adjusted NSE High/Low/Close (Wilder ATR, TradingView method), last COMPLETED week only
    (the current week counts once its Friday close is in; after a Friday holiday the week counts from the next run).
    Returns {symbol: {'up': bool, 'level': SuperTrend line, 'week_end': date of that week's last close}}."""
    X = build_ohlv(c, cal_days=int(c['data'].get('history_days', 600)))
    return weekly_supertrend_frames(X['Close'], X['High'], X['Low'], period, mult)

def weekly_supertrend_frames(C, Hh, Ll, period=10, mult=3.0):
    """weekly_supertrend on daily Close/High/Low frames already loaded (same rules, same output)."""
    C, Hh, Ll = C.ffill(limit=5), Hh.ffill(limit=5), Ll.ffill(limit=5)
    d = C.index; wk = d.to_period('W-FRI'); last = pd.Series(d, index=d).groupby(wk).max()
    Wc, Wh, Wl = C.groupby(wk).last(), Hh.groupby(wk).max(), Ll.groupby(wk).min()
    if d[-1].weekday() != 4: Wc, Wh, Wl, last = Wc.iloc[:-1], Wh.iloc[:-1], Wl.iloc[:-1], last.iloc[:-1]
    pc = Wc.shift(1)
    tr = np.fmax(np.fmax((Wh - Wl).to_numpy(), (Wh - pc).abs().to_numpy()), (Wl - pc).abs().to_numpy())
    atr = pd.DataFrame(tr, index=Wc.index, columns=Wc.columns).ewm(alpha=1 / period, adjust=False, min_periods=period).mean().to_numpy()
    hl2 = ((Wh + Wl) / 2).to_numpy(); wc = Wc.to_numpy(); ub0, lb0 = hl2 + mult * atr, hl2 - mult * atr
    n, m = wc.shape; fu, fl = ub0[0].copy(), lb0[0].copy(); up = np.ones(m, bool)
    for w in range(1, n):
        pcw = wc[w - 1]
        fu = np.where(np.isnan(fu) | (ub0[w] < fu) | (pcw > fu), ub0[w], fu)
        fl = np.where(np.isnan(fl) | (lb0[w] > fl) | (pcw < fl), lb0[w], fl)
        nu = np.where(up, ~(wc[w] < fl), wc[w] > fu)
        up = np.where(np.isnan(wc[w]) | np.isnan(atr[w]), up, nu)
    we = last.iloc[-1].date()
    return {s: {'up': bool(up[i]), 'level': float(fl[i] if up[i] else fu[i]), 'week_end': we} for i, s in enumerate(Wc.columns) if not np.isnan(atr[-1][i])}

def build_ohlv(c, cal_days=230, use_cache=True):
    """Split/bonus-adjusted daily High, Low, Close and Volume (shares) for the last `cal_days` calendar days.
    Cached automatically in data/cache/ keyed by raw files + corporate_actions."""
    cut = (dt.date.today() - dt.timedelta(days=cal_days + 5)).strftime('%Y%m%d')
    files = [f for f in sorted(glob.glob(os.path.join(c['data']['path'], 'raw', '*.csv.gz'))) if os.path.basename(f)[:8] >= cut]
    if not files:
        raise FileNotFoundError(f'No raw bhavcopy files found in {os.path.join(c["data"]["path"], "raw")} on/after {cut}')
    cache_dir = os.path.join(c['data']['path'], 'cache')
    cache_file = os.path.join(cache_dir, f'ohlv_{cal_days}.pkl')
    key = _raw_cache_key(c, files, f'ohlv_{cal_days}') if use_cache else None
    if use_cache and os.path.exists(cache_file):
        try:
            with open(cache_file, 'rb') as fp:
                ck, out = pickle.load(fp)
            if ck == key:
                return out
        except Exception as e:
            log.debug('ohlv cache read skipped: %s', e)
    L = pd.concat([pd.read_csv(f, parse_dates=['date']) for f in files], ignore_index=True)
    for _, r in symbol_changes(c).iterrows():
        m = (L['SYMBOL'] == r['old']) & (L['date'] < r['eff'])
        if m.any(): L.loc[m, 'SYMBOL'] = r['new']
    L = L.sort_values('date').drop_duplicates(['date', 'SYMBOL'], keep='last')
    P = {k: L.pivot(index='date', columns='SYMBOL', values=k).sort_index() for k in ['CLOSE', 'HIGH', 'LOW', 'TOTTRDQTY', 'OPEN'] if k in L}
    f = corporate_factors(c, P['CLOSE'])
    adj = f.iloc[::-1].cumprod().iloc[::-1].shift(-1).fillna(1.0)
    out = {'Close': P['CLOSE'] * adj}
    if 'HIGH' in P: out['High'] = P['HIGH'] * adj.reindex_like(P['HIGH'])
    if 'LOW' in P: out['Low'] = P['LOW'] * adj.reindex_like(P['LOW'])
    if 'TOTTRDQTY' in P: out['Volume'] = P['TOTTRDQTY'] / adj.reindex_like(P['TOTTRDQTY'])
    if 'OPEN' in P: out['Open'] = P['OPEN'] * adj.reindex_like(P['OPEN'])
    if use_cache:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            key = _raw_cache_key(c, files, f'ohlv_{cal_days}')
            atomic_write_bytes(cache_file, pickle.dumps((key, out), protocol=pickle.HIGHEST_PROTOCOL))
        except Exception as e:
            log.debug('ohlv cache write skipped: %s', e)
    return out
