"""NTAM proposal #1: Fama-MacBeth tests of the LLM score and the narrative surprise at 1, 3 and 6 months.

Does the LLM score, or the part of it the earnings numbers don't explain (scripts/narrative_surprise.py),
predict returns after the announcement once CE, sue_ts and the announcement return are controlled for?

The regressions are Xiao's fama_macbeth() from scripts/factor_backtest.py, unchanged: on each trading day, the
cross-section of daily returns of stocks that are a..b trading days after their call is regressed on the
standardized within-day ranks of the regressors plus log market cap (previous close); the daily slopes are
averaged and tested with a Newey-West t (5 lags). A slope is in basis points per day per 1 SD of the regressor's
rank. Entry is the day after the call (day 1), so the day-0 reaction is never earned.

Specifications, each on the same events per run:
    controls      sue (CE) + sue_ts + car3
    llm           llm alone
    llm+controls  llm + sue + sue_ts + car3
    narr          narrative alone
    narr+controls narrative + sue + sue_ts + car3
Windows (trading days after the call): 1-21 (1M), 1-63 (3M), 1-126 (6M), and 22-63, 64-126 to show when the
effect arrives. The price panel ends on 2026-04-30, so the longest windows of late-2025 calls are cut short: the
days that exist enter, and the event counts by window say how many calls reach the window's end.

Events: this pipeline's in_sample calls with a transcript by the day-0 close (as in factor_backtest.py) and every
regressor, on the company's primary issue, inside the protocol universe (US common stocks on NYSE, AMEX or
Nasdaq).

Inputs: the price panel folder from scripts/build_price_panel.py (or any folder with prices_clean,
market_ret and events_baseline), and data/processed/narrative_surprise_<tag>.parquet.

Run:
    uv run python scripts/llm_fama_macbeth.py data/processed_panel_2025 out
    uv run python scripts/llm_fama_macbeth.py data/processed_panel_2025 out --run "gemini-2.5-flash-lite | own"
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from factor_backtest import Panel, fama_macbeth, jitter   # same folder (scripts/)
from llm_based_earnings_surprise_ntam.pipeline.config import load_config, path, paths

CONTROLS = ['sue', 'sue_ts', 'car3']
SPECS = {'controls': CONTROLS, 'llm': ['llm'], 'llm+controls': ['llm'] + CONTROLS,
         'narr': ['narrative'], 'narr+controls': ['narrative'] + CONTROLS}
WINDOWS = {'1M (1-21)': (1, 21), '3M (1-63)': (1, 63), '6M (1-126)': (1, 126),
           'months 2-3 (22-63)': (22, 63), 'months 4-6 (64-126)': (64, 126)}


def events(panel, data_dir, final, by_close=True):
    """keydevid -> panel row (i) and event-day position (pos0), for in-sample calls inside the universe."""
    ev = pd.read_parquet(Path(data_dir) / 'events_baseline.parquet', columns=['keydevid', 'gvkey', 'iid', 'event_date'])
    ev['key'] = ev.gvkey.astype('int64').astype(str) + '|' + ev.iid.astype(str)
    ev['event_date'] = pd.to_datetime(ev.event_date).astype('datetime64[ns]')
    f = pd.read_parquet(final, columns=['keydevid', 'transcriptid', 'in_sample', 'transcript_by_event_close'])
    keep = f.in_sample.fillna(False).astype(bool)
    if by_close:
        keep &= f.transcript_by_event_close.fillna(False).astype(bool)
    ev = ev.merge(f.loc[keep, ['keydevid', 'transcriptid']], on='keydevid')
    ev['i'] = panel.keys.get_indexer(ev.key)
    ev['pos0'] = panel.cal.get_indexer(ev.event_date)
    ev = ev[(ev.i >= 0) & (ev.pos0 >= 0)]
    return ev[panel.universe[ev.i.to_numpy()]].drop_duplicates('transcriptid')


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('data_dir', help='price panel folder (prices_clean, market_ret, events_baseline)')
    ap.add_argument('out_dir')
    ap.add_argument('--narrative', help='default data/processed/narrative_surprise_<tag>.parquet')
    ap.add_argument('--pipeline', help="the pipeline's final parquet (default: config.yaml's period)")
    ap.add_argument('--run', nargs='*', help='only runs whose label contains one of these strings')
    ap.add_argument('--all-calls', action='store_true', help='keep calls whose transcript came after the day-0 close')
    args = ap.parse_args()
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)

    cfg = load_config()
    narr = pd.read_parquet(args.narrative or path(cfg, 'processed', f"narrative_surprise_{cfg['tag']}.parquet"))
    missing = [c for c in CONTROLS if c not in narr.columns]
    if missing:
        raise SystemExit(f'{missing} not in the narrative file: rerun narrative_surprise.py with the default controls')
    runs = narr.run.unique()
    if args.run:
        runs = [r for r in runs if any(s in r for s in args.run)]

    print('loading the price panel...', flush=True)
    panel = Panel(args.data_dir, None, shumway=False)
    print(f'panel: {len(panel.keys):,} securities, {panel.cal.min().date()} to {panel.cal.max().date()}')
    ev = events(panel, args.data_dir, args.pipeline or paths(cfg)['final'], by_close=not args.all_calls)
    last = len(panel.cal) - 1

    rows = []
    for run in runs:
        d = ev.merge(narr.loc[narr.run.eq(run), ['transcriptid', 'llm', 'narrative'] + CONTROLS], on='transcriptid')
        d = d.dropna(subset=['llm', 'narrative'] + CONTROLS).sort_values(['event_date', 'key']).reset_index(drop=True)
        for c in ['llm', 'narrative'] + CONTROLS:
            d[c + '_j'] = jitter(d[c])
        print(f'\n=== {run} | {len(d):,} calls, {d.event_date.min().date()} to {d.event_date.max().date()} ===')
        for win, (a, b) in WINDOWS.items():
            full = int((d.pos0 + b <= last).sum())
            print(f'  {win}: {full:,} calls reach day {b} before the panel ends')
            for spec, regs in SPECS.items():
                res, n_days = fama_macbeth(d, panel, regs, a, b)
                print(f'    {spec:14s} ' + '  '.join(f'{k} {v[0]:+.2f}bp (t {v[1]:+.2f})' for k, v in res.items()
                                                    if k != 'log size'))
                for reg, (slope, t) in res.items():
                    rows.append(dict(run=run, window=win, a=a, b=b, spec=spec, regressor=reg, slope_bp=slope, t=t,
                                     days=n_days, calls=len(d), calls_full_window=full))
    f = out / 'llm_fama_macbeth.csv'
    pd.DataFrame(rows).to_csv(f, index=False)
    print(f'\nSlopes: bp per day per 1 SD of the rank; |t| > 3 is the bar factor_backtest.py flags.\n-> {f}')


if __name__ == '__main__':
    main()
