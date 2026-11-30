"""A Compustat daily price panel for every 2025 earnings call, built the way section 7.2 built Hazel's Q4 panel.

Hazel's cleaned panel (PIPELINE.md section 7.2) starts on 2025-09-02, so it only covers Q4 2025 events, and
extend_compustat_prices.py only adds days after its end. This builds the same three files from scratch for any
span, by default 2024-11-01 to 2026-04-30: a month of history before the first 2025 call (for the 20-day dollar
volume and the previous-day market cap) and 6 months of holding period after the last one. CRSP daily ends on
2025-12-31, so post-announcement windows of Q3/Q4 calls need Compustat.

The rules are section 7.2's, with the code of extend_compustat_prices.py (normalize, derive), so this panel and
Hazel's agree by construction:
    drop duplicate rows, rows with a missing or non-positive close, and non-USD rows
    trading calendar = the days VTI traded
    return close to close from the security's previous record, valid only if that record is the previous
           trading day and its close is at least $0.01: total return (dividend factor) where it exists on both
           days, else the split-adjusted price return; nothing imputed
    helpers from earlier records only: prev_prccd, mcap_lag1, adv_lag1 (mean dollar volume of the previous 20
           records), primary_pit (the company's issue with the highest adv_lag1 that day)

Output folder, the layout scripts/factor_backtest.py and the long-short scripts read:
    prices_clean.parquet      one row per security and trading day, base + derived columns + attributes
    market_ret.parquet        VTI's daily return (datadate, mkt_ret, mkt_source)
    events_baseline.parquet   this pipeline's I/B/E/S-matched calls (all of them, not only in_sample), keyed to the
                              company's primary issue on the event date: gvkey, iid, event_date,
                              surprise_pct (= the pipeline's sue, i.e. CE), ibes_ticker, announce_date, keydevid,
                              transcriptid. Hazel's file holds every I/B/E/S announcement; this one holds the
                              announcements with a call, so factor_backtest's "I/B/E/S events" sample becomes the
                              matched calls (its "pipeline calls" sample, the one the LLM tests use, is unchanged)
    cleaning_summary.json     row counts, drops and the checks below
    README.txt

Checks, printed and saved:
    1. truncation   rebuilding with every row after a mid-panel cutoff removed changes nothing up to the cutoff,
                    while a deliberately leaky column does change (so the test can see leakage)
    2. market       a cap-weighted market of the panel's US common stocks against VTI (correlation)
    3. CRSP         the day-0 return of each call in the panel against the pipeline's CRSP `ret`

Two steps, from the repo root. Licensed WRDS data: the folders must be outside the repo or under data/ (ignored):
    uv run python scripts/build_price_panel.py pull data/raw/comp_secd_2025
    uv run python scripts/build_price_panel.py build data/raw/comp_secd_2025 data/processed_panel_2025

`pull` downloads comp.secd one month per parquet (months already on disk are skipped, so an interrupted pull
resumes) plus comp.security and comp.company for the attributes. Expect a few minutes per month and ~10 GB of
memory for `build`.

For factor_backtest.py, give this folder as data_dir. Two things in that script are hard-wired to Q4 2025 and
need widening for a full-year run: momentum() only forms months 2025-10 to 2025-12, and performance_delisted()
only counts deletions from 2025-09-01. fama_macbeth() uses neither.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from extend_compustat_prices import (ATTRS, BASE_FLOATS, EXACT_DERIVED, FLOAT_DERIVED, HIST, KEYS, derive,
                                     guard, match, normalize)
from extend_compustat_prices import pull as pull_secd   # same folder (scripts/)


# --------------------------------------------------------------------------- build

def clean_rows(raw):
    """Section 7.2's row filters, in Hazel's order."""
    n = len(raw)
    dup = raw.duplicated(KEYS + ['datadate'])
    raw = raw[~dup]
    bad = raw.prccd.isna() | raw.prccd.le(0)
    raw = raw[~bad]
    non_usd = ~raw.curcdd.eq('USD').fillna(False)
    drops = {'raw_rows': n, 'dropped_duplicates': int(dup.sum()), 'dropped_bad_price': int(bad.sum()),
             'dropped_non_usd': int(non_usd.sum())}
    return raw[~non_usd].copy(), drops


def find_vti(clean, head):
    ids = head.loc[head.tic.eq('VTI'), KEYS].drop_duplicates()
    rows = clean.merge(ids, on=KEYS).groupby(KEYS).size()
    if rows.empty:
        sys.exit('VTI not found in comp.secd / comp.security')
    return rows.idxmax()


def truncation_check(hist, cal, d):
    """Rebuild with every row after a mid-panel cutoff removed; the last month before it must not change."""
    cut = cal[len(cal) // 2]
    lo = cal[max(len(cal) // 2 - 21, 0)]
    tr = derive(hist[hist.datadate <= cut], cal[cal <= cut])
    keep_f = (d.datadate > lo) & (d.datadate <= cut)
    keep_t = (tr.datadate > lo)
    full, part = d[keep_f].reset_index(drop=True), tr[keep_t].reset_index(drop=True)
    same_rows = full[KEYS + ['datadate']].equals(part[KEYS + ['datadate']])
    mism = {c: int(round((1 - match(full[c], part[c], exact=c in EXACT_DERIVED)) * len(full)))
            for c in FLOAT_DERIVED + EXACT_DERIVED} if same_rows else {}

    def leak(x):   # the next record's close uses the future, so the test must catch it
        nxt = x.gvkey.eq(x.gvkey.shift(-1)) & x.iid.eq(x.iid.shift(-1))
        return x.prccd.shift(-1).where(nxt)

    control = int(round((1 - match(leak(d)[keep_f].reset_index(drop=True),
                                   leak(tr)[keep_t].reset_index(drop=True))) * len(full))) if same_rows else 0
    return {'cutoff': str(cut.date()), 'rows_checked': len(full), 'same_rows': bool(same_rows),
            'mismatches': mism, 'negative_control': control,
            'passed': bool(same_rows and not any(mism.values()) and control > 0)}


def market_check(px, mk):
    """Cap-weighted daily return of the panel's US common stocks (primary issues) against VTI."""
    u = px[px.primary_pit.fillna(False).astype(bool) & px.tpci.eq('0') & px.fic.eq('USA')
           & px.ret.notna() & px.mcap_lag1.gt(0)]
    own = (u.ret * u.mcap_lag1).groupby(u.datadate).sum() / u.mcap_lag1.groupby(u.datadate).sum()
    both = pd.concat([own.rename('own'), mk.set_index('datadate').mkt_ret], axis=1).dropna()
    return {'days': len(both), 'corr_with_vti': round(float(both.own.corr(both.mkt_ret)), 4),
            'cum_ret_own': round(float((1 + both.own).prod() - 1), 4),
            'cum_ret_vti': round(float((1 + both.mkt_ret).prod() - 1), 4)}


def build_events(final, px):
    """Pipeline calls keyed to the company's primary issue on the event date (events_baseline layout)."""
    cols = ['keydevid', 'transcriptid', 'gvkey', 'event_date', 'sue', 'ticker', 'anndats', 'ret', 'in_sample']
    ev = pd.read_parquet(final, columns=cols).dropna(subset=['gvkey', 'event_date'])
    ev['gvkey'] = pd.to_numeric(ev.gvkey).astype('int64')
    ev['event_date'] = pd.to_datetime(ev.event_date).astype('datetime64[us]')
    prim = px.loc[px.primary_pit.fillna(False).astype(bool), ['gvkey', 'iid', 'datadate', 'ret']].rename(
        columns={'datadate': 'event_date', 'ret': 'ret_comp'})
    ev = ev.merge(prim, on=['gvkey', 'event_date'], how='left')
    n_all, n_in = len(ev), int(ev.in_sample.fillna(False).sum())
    hit = ev[ev.iid.notna()]
    r = hit.dropna(subset=['ret', 'ret_comp'])
    diff = (r.ret - r.ret_comp).abs()
    crsp = {'calls': n_all, 'calls_on_a_primary_issue': len(hit),
            'in_sample_calls': n_in, 'in_sample_on_a_primary_issue': int(hit.in_sample.fillna(False).sum()),
            'day0_ret_pairs': len(r), 'day0_ret_corr_with_crsp': round(float(r.ret.corr(r.ret_comp)), 4),
            'share_within_10bp': round(float((diff < 0.001).mean()), 4),
            'median_abs_diff_bp': round(float(diff.median() * 1e4), 2)}
    out = hit.rename(columns={'sue': 'surprise_pct', 'ticker': 'ibes_ticker', 'anndats': 'announce_date'})
    out = out[['gvkey', 'iid', 'event_date', 'surprise_pct', 'ibes_ticker', 'announce_date', 'keydevid',
               'transcriptid']].drop_duplicates('keydevid')
    return out, crsp


def build(args):
    raw_dir, out = Path(args.raw_dir), Path(args.out_dir)
    guard(out)
    files = sorted(raw_dir.glob('comp_secd_*.parquet'))
    if not files:
        sys.exit(f'no comp_secd_*.parquet in {raw_dir}: run `pull` first')
    print(f'reading {len(files)} months...', flush=True)
    raw = normalize(pd.concat([pd.read_parquet(f) for f in files], ignore_index=True))
    head = normalize(pd.read_parquet(raw_dir / 'comp_security.parquet')).merge(
        normalize(pd.read_parquet(raw_dir / 'comp_company.parquet')), on='gvkey', how='left')[KEYS + ATTRS]
    head = head.drop_duplicates(KEYS)

    clean, drops = clean_rows(raw)
    del raw
    vg, vi = find_vti(clean, head)
    cal = pd.DatetimeIndex(sorted(clean.loc[clean.gvkey.eq(vg) & clean.iid.eq(vi), 'datadate'].unique()))
    off = ~clean.datadate.isin(cal)
    drops['dropped_not_vti_day'] = int(off.sum())
    clean = clean[~off]

    print(f'deriving {len(clean):,} rows on {len(cal)} trading days...', flush=True)
    hist = clean[HIST].reset_index(drop=True)
    d = derive(hist, cal)

    print('check 1: truncation...', flush=True)
    truncation = truncation_check(hist, cal, d)
    del hist

    px = d.merge(head, on=KEYS, how='left')
    px = px[KEYS + ['datadate', 'curcdd'] + BASE_FLOATS + FLOAT_DERIVED + EXACT_DERIVED + ATTRS]
    mk = px.loc[px.gvkey.eq(vg) & px.iid.eq(vi), ['datadate', 'ret']].rename(columns={'ret': 'mkt_ret'})
    mk = mk.assign(mkt_source='VTI').reset_index(drop=True)
    if mk.mkt_ret.iloc[1:].isna().any():
        sys.exit('VTI has missing returns inside the calendar')

    print('check 2: market...', flush=True)
    market = market_check(px, mk)
    print('check 3: CRSP day-0 returns...', flush=True)
    from llm_based_earnings_surprise_ntam.pipeline.config import load_config, paths
    ev, crsp = build_events(args.pipeline or paths(load_config())['final'], px)

    out.mkdir(parents=True, exist_ok=True)
    px.to_parquet(out / 'prices_clean.parquet', index=False)
    mk.to_parquet(out / 'market_ret.parquet', index=False)
    ev.to_parquet(out / 'events_baseline.parquet', index=False)

    q = px.ret.quantile([0.001, 0.01, 0.5, 0.99, 0.999])
    summary = {
        'source': 'WRDS comp.secd (+ comp.security, comp.company), rules of PIPELINE.md section 7.2',
        'raw_files': [f.name for f in files],
        'pull_log': json.loads((raw_dir / 'pull_log.json').read_text()) if (raw_dir / 'pull_log.json').exists()
        else None,
        'drops': drops,
        'panel': {'rows': len(px), 'securities': int(px.groupby(KEYS).ngroups), 'trading_days': len(cal),
                  'first': str(cal.min().date()), 'last': str(cal.max().date()),
                  'vti': f'gvkey {vg} iid {vi}', 'ret_src': px.ret_src.value_counts().to_dict(),
                  'abs_ret_gt_50pct': int(px.ret.abs().gt(0.5).sum()),
                  'ret_quantiles': {f'{100 * k:g}%': round(float(x), 4) for k, x in q.items()}},
        'events': crsp,
        'check_truncation': truncation,
        'check_market_vs_vti': market,
    }
    (out / 'cleaning_summary.json').write_text(json.dumps(summary, indent=2, default=str))
    (out / 'README.txt').write_text(README.format(first=cal.min().date(), last=cal.max().date(), days=len(cal),
                                                  rows=len(px), n_ev=len(ev)))
    print(json.dumps({k: v for k, v in summary.items() if k not in ('raw_files', 'pull_log')}, indent=2,
                     default=str))
    print(f'\nwrote {out}')


README = """Compustat daily price panel, {first} to {last} ({days} trading days, {rows:,} rows), built by
scripts/build_price_panel.py in the team repo with the rules of PIPELINE.md section 7.2 (the rules of Hazel's Q4
panel). events_baseline.parquet holds this pipeline's {n_ev:,} I/B/E/S-matched calls on their primary issue
(surprise_pct = the pipeline's sue, i.e. CE), not every I/B/E/S announcement as in Hazel's file.
cleaning_summary.json has the drops and the checks (truncation, market vs VTI, day-0 returns vs CRSP).

Licensed WRDS data, covered by the project NDA: share inside the team only, never commit.
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pull', help='download comp.secd (one parquet per month) and its headers from WRDS')
    p.add_argument('raw_dir')
    p.add_argument('--start', default='2024-11-01')
    p.add_argument('--end', default='2026-04-30')
    b = sub.add_parser('build', help='clean the download and write the panel folder')
    b.add_argument('raw_dir', help='folder written by `pull`')
    b.add_argument('out_dir', help='where to write the panel (outside the repo or under data/)')
    b.add_argument('--pipeline', help="the pipeline's final parquet (default: config.yaml's period)")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    pull_secd(args) if args.cmd == 'pull' else build(args)


if __name__ == '__main__':
    main()
