"""Bid-ask spreads for every stock and day, estimated from daily high, low and close prices.

Trading costs need each stock's spread on the day it is traded. Compustat has no quotes, but its daily security
file has the day's high (prchd) and low (prcld), which carry the spread: highs tend to be trades at the ask and lows
at the bid. Two standard estimators:

    Corwin and Schultz (2012)   from the high-low range of one day against that of two days: volatility grows with
                                the window, the spread does not. The overnight move is removed as in their paper
                                (section III.A). The two-day estimates are averaged first and the average is set to
                                zero if negative, rather than flooring each two-day estimate: on simulated trades
                                with known spreads, flooring first overstates a 5 bp spread by 30 to 130 bp, while
                                averaging first is close (rank correlation with the true spread 0.93 vs 0.77)
    Abdi and Ranaldo (2017)     from where the close sits against the high-low midpoints of the day and the next:
                                s^2 = 4 (c_t - eta_t)(c_t - eta_t+1), averaged over the window before the square root

Both use split-adjusted prices (divided by ajexdi) so a split between two days is not read as a spread. Both are
noisy for very liquid stocks, whose spread is small against the day's range: read large-cap costs from these
estimates as rough, and compare them with the fixed-cost and break-even views in scripts/long_only_costs.py.

Point in time: the spread known on day t is the mean over the two-day estimates that end on or before day t-1,
over the previous 21 (at least 10). A trade at the close of day t therefore never uses that day's prices.

The scripts/extend_compustat_prices.py and scripts/build_price_panel.py downloads have no high or low, so the
input is a WRDS web export of comp.secd with prchd and prcld (as for section 7.2's panel).

Run from the repository root; every path must be outside the repo (licensed WRDS data):
    uv run python scripts/estimate_spreads.py <out.parquet> --raw <export 1.csv> [<export 2.csv> ...]
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COLS = ['gvkey', 'iid', 'datadate', 'curcdd', 'prccd', 'prchd', 'prcld', 'ajexdi', 'cshoc']
K = 3 - 2 * np.sqrt(2)
WINDOW, MIN_OBS = 21, 10


def guard(path):
    p = Path(path).resolve()
    if p == ROOT or ROOT in p.parents:
        sys.exit(f'{p} is inside the repository; licensed WRDS data must stay outside it')


def read(paths, chunksize):
    out = []
    for k, p in enumerate(paths):
        n = 0
        for c in pd.read_csv(p, usecols=lambda x: x.lower() in COLS, dtype=str, chunksize=chunksize):
            c.columns = [x.lower() for x in c.columns]
            miss = [x for x in COLS if x not in c]
            if miss:
                sys.exit(f'{p} has no column(s) {miss}: the export needs prchd and prcld')
            c = c[c.curcdd.eq('USD')]
            c = pd.DataFrame({
                'gvkey': pd.to_numeric(c.gvkey, errors='coerce').astype('Int64'),
                'iid': c.iid.astype('string[pyarrow]'),
                'datadate': pd.to_datetime(c.datadate, errors='coerce'),
                **{x: pd.to_numeric(c[x], errors='coerce') for x in ['prccd', 'prchd', 'prcld', 'ajexdi', 'cshoc']},
                'file': np.int8(k)})
            n += len(c)
            out.append(c)
        print(f'  read {p}: {n:,} USD rows', flush=True)
    d = pd.concat(out, ignore_index=True).dropna(subset=['gvkey', 'iid', 'datadate'])
    d['gvkey'] = d.gvkey.astype('int64')
    d['iid'] = d.iid.astype(str)
    d = d.sort_values('file', kind='mergesort').drop_duplicates(['gvkey', 'iid', 'datadate'])
    return d.drop(columns='file').sort_values(['gvkey', 'iid', 'datadate'], kind='mergesort').reset_index(drop=True)


def two_day(d):
    """Corwin-Schultz and Abdi-Ranaldo two-day estimates, dated on the second day."""
    adj = d.ajexdi.where(d.ajexdi > 0, 1.0)
    H, L, C = d.prchd / adj, d.prcld / adj, d.prccd / adj
    ok = (H > 0) & (L > 0) & (C > 0) & (H >= L) & (H >= C * (1 - 1e-9)) & (L <= C * (1 + 1e-9))
    H, L, C = H.where(ok), L.where(ok), C.where(ok)
    same = (d.gvkey.eq(d.gvkey.shift()) & d.iid.eq(d.iid.shift())).fillna(False).astype(bool)
    gap = (d.datadate - d.datadate.shift()).dt.days
    pair = same & gap.le(4).fillna(False).astype(bool)   # consecutive trading days (weekend or one holiday between)
    H0, L0, C0 = H.shift().where(pair), L.shift().where(pair), C.shift().where(pair)
    H1, L1 = H.where(pair), L.where(pair)

    # Corwin-Schultz, with the overnight adjustment: shift day 2's range by any gap from day 1's close
    up = (L1 - C0).clip(lower=0)
    down = (C0 - H1).clip(lower=0)
    H1a, L1a = H1 - up + down, L1 - up + down
    beta = np.log(H0 / L0) ** 2 + np.log(H1a / L1a) ** 2
    gamma = np.log(np.maximum(H0, H1a) / np.minimum(L0, L1a)) ** 2
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / K - np.sqrt(gamma / K)
    cs = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))          # may be negative; floored after averaging

    # Abdi-Ranaldo: close of day 1 against the high-low midpoints of days 1 and 2 (in logs)
    eta0 = (np.log(H0) + np.log(L0)) / 2
    eta1 = (np.log(H1) + np.log(L1)) / 2
    ar2 = 4 * (np.log(C0) - eta0) * (np.log(C0) - eta1)
    return cs.where(pair), ar2.where(pair)


def point_in_time(d, x):
    """Mean of the previous WINDOW two-day estimates that end on or before the previous record."""
    g = x.groupby([d.gvkey, d.iid], sort=False)
    lag = g.shift(1)
    return (lag.groupby([d.gvkey, d.iid], sort=False).rolling(WINDOW, min_periods=MIN_OBS).mean()
            .reset_index(level=[0, 1], drop=True).sort_index())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('out')
    ap.add_argument('--raw', nargs='+', required=True)
    ap.add_argument('--chunksize', type=int, default=1_000_000)
    args = ap.parse_args()
    for p in [args.out] + args.raw:
        guard(p)

    d = read(args.raw, args.chunksize)
    print(f'{len(d):,} rows, {d.groupby(["gvkey", "iid"]).ngroups:,} securities, '
          f'{d.datadate.min().date()} to {d.datadate.max().date()}', flush=True)
    cs, ar2 = two_day(d)
    d['cs_spread'] = point_in_time(d, cs).clip(lower=0)
    d['ar_spread'] = np.sqrt(point_in_time(d, ar2).clip(lower=0))
    have = cs.notna().astype(float).groupby([d.gvkey, d.iid], sort=False).shift(1).fillna(0.0)
    d['n_obs'] = have.groupby([d.gvkey, d.iid], sort=False).rolling(WINDOW, min_periods=1).sum() \
        .reset_index(level=[0, 1], drop=True).sort_index().astype('int16')
    out = d[['gvkey', 'iid', 'datadate', 'cs_spread', 'ar_spread', 'n_obs']]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.out, index=False)

    # a sanity check by size: large stocks should have spreads of a few basis points, small ones far more
    mcap = d.prccd * d.cshoc
    size = pd.cut(mcap, [0, 2e9, 10e9, np.inf], labels=['< $2bn', '$2-10bn', '>= $10bn'])
    tab = d.assign(size=size).dropna(subset=['cs_spread']).groupby('size', observed=True)[['cs_spread', 'ar_spread']] \
        .median().mul(1e4).round(1)
    print('\nMedian spread by market cap, bp:')
    print(tab.to_string())
    print(f"\nshare of rows with an estimate: {out.cs_spread.notna().mean():.1%}; written to {args.out}")


if __name__ == '__main__':
    main()
