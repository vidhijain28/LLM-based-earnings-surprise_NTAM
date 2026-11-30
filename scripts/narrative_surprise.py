"""NTAM proposal #1: the narrative surprise, i.e. the part of the LLM score the earnings numbers don't explain.

The LLM reads the call after the numbers are out, so part of its score can simply restate them. Inside each
quarter, the LLM score is regressed on what the market already has at the announcement:
    CE       consensus error, the pipeline's `sue` (actual minus I/B/E/S consensus, over price)
    sue_ts   time-series SUE (Bernard and Thomas 1990), from scripts/build_sue_ts.py
    car3     abnormal return over trading days t-1, t, t+1 against VTI (as in llm_ead_r2.py, CRSP daily)
and the residual is the narrative surprise. As everywhere in the pipeline, all variables are within-quarter
percentile ranks first (the LLM score is bounded and lumpy, the surprises are heavy-tailed), so

    rank(llm) = a_q + b_q' rank(controls) + narrative

with a separate fit per quarter, so only that quarter's events enter (no look-ahead across quarters). The
residual is mean zero inside each quarter. It feeds the Fama-MacBeth regressions at 1M/3M/6M: a slope on the
narrative surprise means the call carries information the announcement-window price didn't absorb. It is not
for section 7.7, where car3 is the left-hand side.

Every scoring run in llm_scores.parquet / llm_merged_<tag>.parquet with at least --min-calls calls is done
(same selection as llm_ead_r2.py). Events need the LLM score and every control; car3 is missing for the last
trading day of 2025 (CRSP daily ends 2025-12-31, so no t+1).

Output: data/processed/narrative_surprise_<tag>.parquet, long format, one row per call and run:
    transcriptid, keydevid, gvkey, permno, event_date, event_quarter, run,
    llm (raw score), llm_rank, narrative (the residual), the controls (raw) and their ranks (<name>_rank)
Pick one run with  df[df.run == '...'], then merge on transcriptid (or keydevid for the factor backtest).

Run (period from config.yaml; needs build_sue_ts.py first, and the CRSP cache from llm_ead_r2.py or WRDS):
    uv run python scripts/narrative_surprise.py
    uv run python scripts/narrative_surprise.py --controls sue sue_ts      # without the announcement return
"""
import argparse

import numpy as np
import pandas as pd

from llm_based_earnings_surprise_ntam.pipeline.config import load_config, path, paths
from llm_ead_r2 import add_car3, crsp_daily, load_base, load_runs   # same folder (scripts/)

ID_COLS = ['transcriptid', 'keydevid', 'gvkey', 'permno', 'event_date', 'event_quarter']


def residualize(d, controls):
    """Within-quarter ranks; per quarter, OLS of rank(llm) on the control ranks. Returns (d, R² by quarter)."""
    d = d.copy()
    q = d.event_quarter.astype(str)
    for c in ['llm'] + controls:
        d[f'{c}_rank'] = d.groupby(q)[c].rank(pct=True)
    d['narrative'] = np.nan
    fit = {}
    for grp, idx in d.groupby(q).groups.items():
        y = d.loc[idx, 'llm_rank'].to_numpy()
        X = np.column_stack([np.ones(len(idx))] + [d.loc[idx, f'{c}_rank'].to_numpy() for c in controls])
        b, *_ = np.linalg.lstsq(X, y, rcond=None)
        e = y - X @ b
        d.loc[idx, 'narrative'] = e
        fit[grp] = dict(n=len(idx), r2=1 - e.var() / y.var(), **{f'b_{c}': v for c, v in zip(controls, b[1:])})
    return d, pd.DataFrame(fit).T


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--controls', nargs='+', default=['sue', 'sue_ts', 'car3'],
                    help='what the LLM score is purged of (default: CE, sue_ts, car3)')
    ap.add_argument('--sue-ts', help='sue_ts parquet (default data/processed/sue_ts_<tag>.parquet)')
    ap.add_argument('--min-calls', type=int, default=500, help='skip scoring runs with fewer calls (pilots)')
    ap.add_argument('--min-quarter', type=int, default=1000, help='leave out quarters a run has barely covered')
    args = ap.parse_args()

    cfg = load_config()
    final = paths(cfg)['final']
    sue_ts = args.sue_ts or path(cfg, 'processed', f"sue_ts_{cfg['tag']}.parquet")
    df = load_base(final, [])
    df = df.merge(pd.read_parquet(sue_ts, columns=['transcriptid', 'sue_ts']), on='transcriptid', how='left')
    ids = pd.read_parquet(final, columns=['transcriptid', 'keydevid', 'gvkey'])
    df = df.merge(ids.drop_duplicates('transcriptid'), on='transcriptid', how='left')
    if 'car3' in args.controls:
        df = add_car3(df, crsp_daily(cfg, df))
    missing = [c for c in args.controls if c not in df.columns]
    if missing:
        raise SystemExit(f'control columns not found: {missing}')

    out = []
    for lab, sc in load_runs(cfg, args.min_calls).items():
        d = df.merge(sc, on='transcriptid').dropna(subset=['llm'] + args.controls)
        n_q = d.event_quarter.astype(str).value_counts()
        thin = sorted(n_q[n_q < args.min_quarter].index)
        d = d[~d.event_quarter.astype(str).isin(thin)]
        if d.empty:
            continue
        d, fit = residualize(d, args.controls)
        print(f'\n=== {lab} | {len(d):,} calls' + (f' (left out: {", ".join(thin)})' if thin else '') + ' ===')
        print('  share of rank(llm) explained by ' + ' + '.join(args.controls) + ', and slopes on the ranks:')
        for grp, r in fit.iterrows():
            print(f'    {grp}  N={int(r.n):5,d}  R2 {r.r2:.3f}  '
                  + '  '.join(f'{c} {r[f"b_{c}"]:+.3f}' for c in args.controls))
        print(f'  corr(narrative, llm_rank) {d.narrative.corr(d.llm_rank):.3f}')
        out.append(d.assign(run=lab))

    if not out:
        raise SystemExit('no scoring run with enough calls')
    res = pd.concat(out, ignore_index=True)
    cols = ID_COLS + ['run', 'llm', 'llm_rank', 'narrative'] + args.controls + [f'{c}_rank' for c in args.controls]
    f = path(cfg, 'processed', f"narrative_surprise_{cfg['tag']}.parquet")
    res[cols].to_parquet(f, index=False)
    print(f'\nRuns: {", ".join(res.run.unique())}\n-> {f}')


if __name__ == '__main__':
    main()
