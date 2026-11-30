"""Time-series standardized unexpected earnings (`sue_ts`) for every call in the final dataset.

NTAM's proposal #1 uses three earnings-surprise legs: CE, SUE and CAR. CE, the consensus error of Chiang et al.
(2019), is actual EPS minus the analyst consensus: that is the pipeline's `sue` column (Koijen & Levy's surprise,
scaled by price). NTAM's SUE is the older time-series measure of Bernard & Thomas (1990), built here:

    d_t      = EPS_t - EPS_{t-4}                     (seasonal random walk: same fiscal quarter a year earlier)
    sue_ts_t = d_t / sd(d_{t-1}, ..., d_{t-8})       (the firm's own volatility of that change, prior 8 quarters)

EPS is Compustat quarterly basic EPS before extraordinary items (`comp.fundq.epspxq`, Bernard & Thomas's "primary
EPS before extraordinary items"), divided by the split factor `ajexq` so year-over-year changes are on the same
share basis. Only quarters before t enter the standard deviation, so the denominator is known before the
announcement; the numerator is what is announced on the event date. At least --min-hist of the 8 prior changes
are required, otherwise sue_ts is missing. Fiscal quarters are indexed by (fyearq, fqtr), so a missing quarter
leaves a gap rather than shifting the comparison.

A call is matched to its Compustat quarter by gvkey and fiscal period end: I/B/E/S `pends` against
`fundq.datadate`, within --match-days (52/53-week fiscal years end a few days from month-end).

Compustat values are as currently reported, not as first reported, so a later restatement can differ slightly
from what investors saw (a standard limitation of fundq).

Output: data/processed/sue_ts_<tag>.parquet, one row per call (`transcriptid`), with sue_ts, the EPS change, its
standard deviation, the number of prior changes used and the matched Compustat quarter. Join on transcriptid, or
pass it to llm_ead_r2.py with --extra.

Run (period from config.yaml):
    uv run python scripts/build_sue_ts.py
"""
import argparse

import numpy as np
import pandas as pd

from llm_based_earnings_surprise_ntam.pipeline.config import connect, load_config, path, paths

FUNDQ_SQL = """
    select gvkey, datadate, fyearq, fqtr, rdq, epspxq, ajexq
    from comp.fundq
    where indfmt = 'INDL' and datafmt = 'STD' and popsrc = 'D' and consol = 'C'
      and gvkey = any(%(g)s) and datadate between %(s)s and %(e)s
"""


def pull_fundq(cfg, gvkeys, start, end, refresh=False):
    cache = path(cfg, 'interim', f"fundq_{cfg['tag']}.parquet")
    if cache.exists() and not refresh:   # --refresh after the call sample or period changes
        return pd.read_parquet(cache)
    db = connect(cfg)
    try:
        fq = db.raw_sql(FUNDQ_SQL, params={'g': sorted(gvkeys), 's': start.date(), 'e': end.date()},
                        date_cols=['datadate', 'rdq'])
    finally:
        db.close()
    fq.to_parquet(cache, index=False)
    print(f'comp.fundq: {len(fq):,} firm-quarters, {fq.gvkey.nunique():,} firms, '
          f'{fq.datadate.min().date()} to {fq.datadate.max().date()} -> {cache}')
    return fq


def compute_sue_ts(fq, n_hist=8, min_hist=6):
    """One row per firm-quarter with d (seasonal EPS change), its trailing sd and sue_ts."""
    fq = fq.dropna(subset=['fyearq', 'fqtr']).copy()
    fq['eps'] = fq.epspxq / fq.ajexq.where(fq.ajexq > 0)
    fq['q'] = fq.fyearq.astype(int) * 4 + fq.fqtr.astype(int) - 1
    # one row per firm and fiscal quarter (a change of fiscal year-end can repeat one): keep the latest datadate
    fq = fq.sort_values(['gvkey', 'q', 'datadate']).drop_duplicates(['gvkey', 'q'], keep='last')

    out = []
    for g, x in fq.groupby('gvkey', sort=False):
        x = x.set_index('q').reindex(range(x.q.min(), x.q.max() + 1))   # gaps stay as NaN
        d = x.eps - x.eps.shift(4)
        hist = d.shift(1).rolling(n_hist, min_periods=min_hist)
        x = x.assign(gvkey=g, d=d, d_sd=hist.std(), n_hist=hist.count())
        out.append(x.dropna(subset=['datadate']).reset_index())
    fq = pd.concat(out, ignore_index=True)
    fq['sue_ts'] = fq.d / fq.d_sd.where(fq.d_sd > 0)
    return fq


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--n-hist', type=int, default=8, help='prior quarters for the standard deviation')
    ap.add_argument('--min-hist', type=int, default=6, help='minimum prior changes required')
    ap.add_argument('--match-days', type=int, default=15, help='max days between pends and fundq.datadate')
    ap.add_argument('--refresh', action='store_true', help='pull comp.fundq again even if cached')
    args = ap.parse_args()

    cfg = load_config()
    calls = pd.read_parquet(paths(cfg)['final'], columns=['transcriptid', 'gvkey', 'pends', 'in_sample', 'sue'])
    calls = calls.dropna(subset=['gvkey', 'pends'])
    calls['pends'] = pd.to_datetime(calls.pends).astype('datetime64[ns]')
    # EPS_t needs t-4, and the sd needs 8 more changes before that: 12 quarters plus slack
    start = calls.pends.min() - pd.DateOffset(years=3, months=6)
    fq = compute_sue_ts(pull_fundq(cfg, calls.gvkey.unique(), start, calls.pends.max() + pd.DateOffset(months=1),
                                   args.refresh), args.n_hist, args.min_hist)
    fq['datadate'] = fq.datadate.astype('datetime64[ns]')

    # match each call to the fundq quarter whose datadate is closest to pends (same gvkey)
    m = calls.merge(fq[['gvkey', 'datadate', 'fyearq', 'fqtr', 'rdq', 'eps', 'd', 'd_sd', 'n_hist', 'sue_ts']],
                    on='gvkey', how='left')
    m['gap'] = (m.datadate - m.pends).dt.days.abs()
    m = m[m.gap <= args.match_days].sort_values(['transcriptid', 'gap']).drop_duplicates('transcriptid')
    out = calls[['transcriptid', 'in_sample', 'sue']].merge(m.drop(columns=['in_sample', 'sue', 'pends']),
                                                            on='transcriptid', how='left')

    f = path(cfg, 'processed', f"sue_ts_{cfg['tag']}.parquet")
    cols = ['transcriptid', 'sue_ts', 'd', 'd_sd', 'n_hist', 'eps', 'gvkey', 'datadate', 'fyearq', 'fqtr', 'rdq']
    out[cols].rename(columns={'d': 'eps_change', 'd_sd': 'eps_change_sd', 'datadate': 'fundq_datadate'}) \
        .to_parquet(f, index=False)

    s = out[out.in_sample.fillna(False)]
    print(f'In-sample calls: {len(s):,} | matched to a fundq quarter {s.datadate.notna().sum():,} | '
          f'with sue_ts {s.sue_ts.notna().sum():,} ({s.sue_ts.notna().mean():.1%})')
    print(f'Missing sue_ts among matched: no EPS or split factor {s.datadate.notna().sum() - s.eps.notna().sum():,}, '
          f'fewer than {args.min_hist} prior changes {(s.eps.notna() & (s.n_hist.fillna(0) < args.min_hist)).sum():,}, '
          f'zero sd {((s.n_hist >= args.min_hist) & s.d.notna() & ~(s.d_sd > 0)).sum():,}')
    v = s.dropna(subset=['sue_ts', 'sue'])
    print(f'Rank correlation with CE (the pipeline\'s sue): {v.sue_ts.corr(v.sue, method="spearman"):.3f} '
          f'(N={len(v):,}); sue_ts quantiles 1/50/99%: '
          + ', '.join(f'{x:.2f}' for x in v.sue_ts.quantile([.01, .5, .99])))
    print(f'-> {f}')


if __name__ == '__main__':
    main()
