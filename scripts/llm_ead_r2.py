"""NTAM proposal #2: validate the LLM score on the earnings-announcement window (PIPELINE.md section 7.7).

Does the LLM score explain more of the announcement return than the baseline surprise measures alone? This is
a measurement check on returns over the same days as the news, not the alpha test (sections 6 and 7.5 and the
factor backtest trade after day 0).

Two return windows, both against VTI (permno 90878) as in step 5:
    day0    r_abn on the event date (the pipeline's own column, step 5)
    car3    sum of (ret - mkt_ret) over trading days t-1, t, t+1 around the event date (CRSP daily v2, pulled
            here and cached in data/interim/crsp_daily_<tag>.parquet)

Inside each quarter, the return, every baseline variable and the LLM score are turned into percentile ranks
(as in step 6 and section 7.6), and
    R² base       rank return on the baseline ranks (default: sue only)
    R² both       rank return on the baseline ranks plus the LLM rank
    ΔR²           R² both minus R² base, with a paired 99% bootstrap interval (events resampled with
                  replacement inside each quarter)
    ΔR² adj       the same with adjusted R²
for each quarter and for all quarters pooled. The sample of each run is the pipeline's estimation sample
(`in_sample`) with an LLM score and both returns, so the two windows use the same events.

The baseline is a list. The default, `sue`, is NTAM's CE (consensus error: actual minus the I/B/E/S consensus,
over price). NTAM's SUE, the time-series measure, comes from scripts/build_sue_ts.py as a parquet keyed on
transcriptid: pass it with --extra and run with --baseline sue sue_ts.

Scoring runs: the Qwen panel in llm_merged_<tag>.parquet (Sean's 2025 run) and every model / source / summary
author / prompt variant in llm_scores.parquet with at least --min-calls calls (pilots are skipped).

Run (period from config.yaml):
    uv run python scripts/llm_ead_r2.py out
    uv run python scripts/llm_ead_r2.py out --baseline sue sue_ts --extra data/processed/sue_ts_<tag>.parquet
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_based_earnings_surprise_ntam.pipeline.config import connect, load_config, path, paths

MARKET_PERMNO = 90878
WINDOWS = {'day0': 'r_abn', 'car3': 'car3'}
RET_SQL = """
    select permno::bigint as permno, dlycaldt as date, dlyret as ret
    from crsp.dsf_v2
    where permno = any(%(p)s) and dlycaldt between %(s)s and %(e)s
"""


# ---------- data ----------

def load_base(final, extra):
    cols = ['transcriptid', 'permno', 'event_date', 'event_quarter', 'in_sample', 'r_abn', 'sue']
    df = pd.read_parquet(final, columns=cols)
    df = df[df.in_sample.fillna(False)].drop(columns='in_sample')
    df['event_date'] = pd.to_datetime(df.event_date).astype('datetime64[ns]')
    for f in extra:
        df = df.merge(pd.read_parquet(f), on='transcriptid', how='left')
    return df


def crsp_daily(cfg, df, refresh=False):
    """Daily CRSP returns for every sample permno and VTI, a few weeks either side of the events (cached)."""
    cache = path(cfg, 'interim', f"crsp_daily_{cfg['tag']}.parquet")
    lo = df.event_date.min() - pd.Timedelta(days=15)
    hi = df.event_date.max() + pd.Timedelta(days=15)
    permnos = sorted({int(p) for p in df.permno.dropna()} | {MARKET_PERMNO})
    if cache.exists() and not refresh:
        ret = pd.read_parquet(cache)
        if set(permnos) <= set(ret.permno) and ret.date.min() <= lo and ret.date.max() >= df.event_date.max():
            return ret
    db = connect(cfg)
    try:
        ret = db.raw_sql(RET_SQL, params={'p': permnos, 's': lo.date(), 'e': hi.date()}, date_cols=['date'])
    finally:
        db.close()
    ret['date'] = ret.date.astype('datetime64[ns]')
    ret.to_parquet(cache, index=False)
    print(f'CRSP daily: {len(ret):,} rows, {ret.permno.nunique():,} permnos, '
          f'{ret.date.min().date()} to {ret.date.max().date()} -> {cache}')
    return ret


def add_car3(df, ret):
    """car3 = abnormal return summed over trading days t-1, t, t+1; missing if any of the three is missing."""
    mkt = ret[ret.permno.eq(MARKET_PERMNO)].set_index('date').ret.sort_index()
    cal = mkt.index
    pos = cal.searchsorted(df.event_date)
    ok = (pos > 0) & (pos < len(cal) - 1)
    ok[ok] = cal[pos[ok]] == df.event_date.to_numpy()[ok]   # event date must be a trading day
    abn = ret[ret.permno.ne(MARKET_PERMNO)].merge(mkt.rename('mkt'), left_on='date', right_index=True)
    abn = abn.assign(a=abn.ret - abn.mkt).set_index(['permno', 'date']).a
    car = np.zeros(len(df))
    for k in (-1, 0, 1):
        d = pd.DatetimeIndex(np.where(ok, cal[np.clip(pos + k, 0, len(cal) - 1)], np.datetime64('NaT', 'ns')))
        idx = pd.MultiIndex.from_arrays([df.permno.fillna(-1).astype('int64'), d])
        car = car + abn.reindex(idx).to_numpy()
    df = df.assign(car3=np.where(ok, car, np.nan))
    print(f'car3 for {df.car3.notna().sum():,} of {len(df):,} events '
          f'(CRSP daily ends {cal.max().date()}; events after {cal[-2].date()} have no t+1)')
    return df


def load_runs(cfg, min_calls):
    """{label: DataFrame[transcriptid, llm]} for every scoring run with at least min_calls calls."""
    proc = Path(paths(cfg)['final']).parent
    runs = {}
    scores = proc / 'llm_scores.parquet'
    if scores.exists():
        s = pd.read_parquet(scores)
        s['variant'] = s['variant'].fillna('plain') if 'variant' in s else 'plain'
        sm = s['summary_model'] if 'summary_model' in s else pd.Series(pd.NA, index=s.index)
        s['summary_model'] = sm.fillna(s['model'].where(s['source'] == 'summary')).fillna('-')
        s = s.dropna(subset=['prediction']).drop_duplicates(
            ['transcriptid', 'model', 'source', 'summary_model', 'variant'], keep='last')
        for (m, src, smod, var), g in s.groupby(['model', 'source', 'summary_model', 'variant']):
            if len(g) >= min_calls:
                runs[label(m, src, smod, var)] = g[['transcriptid', 'prediction']].rename(columns={'prediction': 'llm'})
    merged = proc / f"llm_merged_{cfg['tag']}.parquet"
    if merged.exists():
        q = pd.read_parquet(merged, columns=['transcriptid', 'prediction', 'score_model', 'score_source', 'sum_model'])
        for (m, src, smod), g in q.dropna(subset=['prediction']).groupby(['score_model', 'score_source', 'sum_model']):
            lab = label(m, src, smod, 'plain')
            if lab not in runs and len(g) >= min_calls:   # llm_scores.parquet wins if it has the same run
                runs[lab] = g[['transcriptid', 'prediction']].rename(columns={'prediction': 'llm'})
    return runs


def label(model, source, summary_model, variant):
    short = lambda m: str(m).split('/')[-1].split(':')[0]
    txt = source if source != 'summary' else ('own summaries' if summary_model == model
                                              else f'{short(summary_model)} summaries')
    return f"{short(model)} | {txt}" + ('' if variant == 'plain' else f' | {variant}')


# ---------- regressions ----------

def r2(y, X):
    X = np.column_stack([np.ones(len(y))] + X)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    e = y - X @ b
    return 1 - e.var() / y.var()


def adj(r, n, k):
    return 1 - (1 - r) * (n - 1) / (n - k - 1)


def stats(y, B, p, strata, resamples, rng):
    n, k = len(y), len(B)
    rb, rf = r2(y, B), r2(y, B + [p])
    out = dict(n=n, r2_base=rb, r2_llm=r2(y, [p]), r2_both=rf, delta_r2=rf - rb,
               delta_r2_adj=adj(rf, n, k + 1) - adj(rb, n, k))
    if resamples:
        groups = [np.flatnonzero(strata == s) for s in np.unique(strata)]
        boot = np.empty(resamples)
        for b in range(resamples):
            i = np.concatenate([rng.choice(g, len(g)) for g in groups])
            boot[b] = r2(y[i], [x[i] for x in B] + [p[i]]) - r2(y[i], [x[i] for x in B])
        out['delta_lo'], out['delta_hi'] = np.quantile(boot, [0.005, 0.995])
    return out


def run_one(d, baseline, resamples, rng):
    rows = []
    q = d.event_quarter.astype(str)
    for win, col in WINDOWS.items():
        rk = lambda c: d.groupby(q)[c].rank(pct=True).to_numpy()   # within-quarter ranks, as in step 6
        y, B, p = rk(col), [rk(c) for c in baseline], rk('llm')
        for grp in sorted(q.unique()) + ['Pooled']:
            m = np.ones(len(d), bool) if grp == 'Pooled' else (q == grp).to_numpy()
            rows.append(dict(window=win, group=grp,
                             **stats(y[m], [x[m] for x in B], p[m], q.to_numpy()[m], resamples, rng)))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('out_dir')
    ap.add_argument('--baseline', nargs='+', default=['sue'], help='baseline columns (default: sue)')
    ap.add_argument('--extra', nargs='*', default=[], help='parquets keyed on transcriptid with extra columns')
    ap.add_argument('--min-calls', type=int, default=500, help='skip scoring runs with fewer calls (pilots)')
    ap.add_argument('--min-quarter', type=int, default=1000,
                    help='leave out quarters where a run has fewer events (a run still in progress)')
    ap.add_argument('--resamples', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--refresh', action='store_true', help='pull CRSP daily again even if cached')
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    df = load_base(paths(cfg)['final'], args.extra)
    missing = [c for c in args.baseline if c not in df.columns]
    if missing:
        raise SystemExit(f'baseline columns not found: {missing}. Add them to the final dataset or pass --extra.')
    df = add_car3(df, crsp_daily(cfg, df, args.refresh))

    rng = np.random.default_rng(args.seed)
    rows = []
    for lab, sc in load_runs(cfg, args.min_calls).items():
        d = df.merge(sc, on='transcriptid').dropna(subset=['r_abn', 'car3', 'llm'] + args.baseline)
        n_q = d.event_quarter.astype(str).value_counts()
        thin = sorted(n_q[n_q < args.min_quarter].index)   # quarters a run is still filling in
        d = d[~d.event_quarter.astype(str).isin(thin)]
        if d.empty:
            print(f'\n=== {lab}: no quarter with {args.min_quarter} events yet, skipped ===')
            continue
        print(f'\n=== {lab} | baseline {" + ".join(args.baseline)} | {len(d):,} events'
              + (f' (left out, too few events: {", ".join(f"{q} {n_q[q]}" for q in thin)})' if thin else '') + ' ===')
        res = pd.DataFrame(run_one(d, args.baseline, args.resamples, rng)).assign(run=lab)
        for win, g in res.groupby('window', sort=False):
            print(f'  {win}')
            for r in g.itertuples():
                print(f'    {r.group:7s} N={r.n:5,d}  R2 base {r.r2_base:.3f}  both {r.r2_both:.3f}  '
                      f'dR2 {r.delta_r2:.3f} [{r.delta_lo:.3f}, {r.delta_hi:.3f}]  dR2 adj {r.delta_r2_adj:.3f}')
        rows.append(res)
    res = pd.concat(rows, ignore_index=True).assign(baseline=' + '.join(args.baseline))
    # one file per baseline, so a run with another baseline doesn't overwrite this one
    f = out / ('llm_ead_r2_results.csv' if args.baseline == ['sue']
               else f"llm_ead_r2_results_{'_'.join(args.baseline)}.csv")
    res[['run', 'baseline', 'window', 'group', 'n', 'r2_base', 'r2_llm', 'r2_both', 'delta_r2', 'delta_lo',
         'delta_hi', 'delta_r2_adj']].to_csv(f, index=False)
    print(f'\n-> {f}')


if __name__ == '__main__':
    main()
