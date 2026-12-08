"""Trading at the open (NTAM's Nov 30 suggestion: "don't wait for the next close, trade at the open").

The factor backtest enters at the close of the announcement day (day 0), so it never earns that day's return. For a
call whose transcript is out before day 0's open (by 9:00 New York time, half an hour to score it), a portfolio could
enter at the open instead and keep day 0's open-to-close move. This compares the two entries on the same calls, with
the factor backtest's events, fifths (NYSE breakpoints from the announcements so far) and per-event t-statistics
clustered by event date (dashboard section 3).

    uv run python scripts/open_entry.py pull ../data/raw/open_prices \
        --pipeline data/processed/earnings_calls_ibes_20251001_20251231_us.parquet
    uv run python scripts/open_entry.py run ../data/processed_extended ../data/raw/factor_inputs ../data/raw/open_prices \
        <out folder> --pipeline data/processed/earnings_calls_ibes_20251001_20251231_us.parquet \
        --llm data/processed/llm_scores.parquet --llm-qwen data/processed/llm_merged_20251001_20251231_us.parquet

`pull` downloads Compustat's daily open and close (comp.secd prcod, prccd) for the companies in the calls file and for
VTI, over the event dates (WRDS, Duo approval). The data are licensed, so the folder stays outside the repo.
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from factor_backtest import Panel, event_books, guard, load_events, momentum

VTI = '143851|01'  # Compustat gvkey | iid of the Vanguard Total Stock Market ETF, the backtest's market
CUTOFF_HOUR = 9    # the transcript must exist by 9:00 New York time on day 0, 30 minutes before the open
SIGNALS = {'SUE': 'sue', 'LLM (Gemini)': 'llm_gemini', 'LLM (Qwen)': 'llm_qwen', 'LLM beyond SUE': 'llm_resid'}


def pull(args):
    out = Path(args.out_dir)
    guard(out)
    out.mkdir(parents=True, exist_ok=True)
    calls = pd.read_parquet(args.pipeline, columns=['gvkey', 'event_date'])
    calls = calls.dropna()
    lo = (calls.event_date.min() - pd.Timedelta(days=7)).date()
    hi = (calls.event_date.max() + pd.Timedelta(days=7)).date()
    gv = sorted({f'{int(g):06d}' for g in pd.to_numeric(calls.gvkey)} | {VTI.split('|')[0]})
    from llm_based_earnings_surprise_ntam.pipeline.config import connect, load_config
    print(f'{len(gv):,} companies, {lo} to {hi}; connecting to WRDS (approve the Duo push)...', flush=True)
    db = connect(load_config())
    df = db.raw_sql("select gvkey, iid, datadate, curcdd, prcod, prccd from comp.secd "
                    f"where datadate between '{lo}' and '{hi}' and gvkey in ({', '.join(repr(g) for g in gv)})")
    db.close()
    df.to_parquet(out / 'comp_secd_open.parquet', index=False)
    (out / 'pull_log.json').write_text(json.dumps({'comp_secd_open': {
        'pulled_at': datetime.now().isoformat(timespec='seconds'), 'rows': len(df), 'first': str(lo), 'last': str(hi),
        'companies': len(gv), 'open_missing_share': float(df.prcod.isna().mean())}}, indent=2))
    print(f'comp.secd open/close: {len(df):,} rows, open price missing on {df.prcod.isna().mean():.1%}; done: {out}')


def open_to_close(open_dir):
    """Day-by-day open-to-close return by security, from the pulled open and close (same day, so no adjustment)."""
    df = pd.read_parquet(Path(open_dir) / 'comp_secd_open.parquet')
    for c in ('prcod', 'prccd'):
        df[c] = pd.to_numeric(df[c], errors='coerce').astype(float)
    df = df[df.curcdd.astype(str).eq('USD') & df.prcod.gt(0) & df.prccd.gt(0)]
    key = pd.to_numeric(df.gvkey).astype('int64').astype(str) + '|' + df.iid.astype(str).str.strip()
    return pd.Series((df.prccd / df.prcod - 1).to_numpy(),
                     index=pd.MultiIndex.from_arrays([key, pd.to_datetime(df.datadate).astype('datetime64[ns]')]))


def by_open_flags(pipeline, d):
    """True when the call's transcript existed by 9:00 New York time on its event date."""
    t = pd.read_parquet(pipeline, columns=['keydevid', 'created_utc'])
    t['keydevid'] = pd.to_numeric(t.keydevid).astype('int64')
    created = d.keydevid.map(t.drop_duplicates('keydevid').set_index('keydevid').created_utc)
    cut = {day: pd.Timestamp(day).replace(hour=CUTOFF_HOUR).tz_localize('America/New_York').tz_convert('UTC')
           .tz_localize(None) for day in d.event_date.unique()}
    return (created <= d.event_date.map(cut)).fillna(False).to_numpy(bool)


def spread(rows):
    """Top fifth minus bottom fifth of the per-event returns (winsorized 1%/99%), t clustered by event date."""
    import statsmodels.api as sm
    if len(rows) < 50:
        return {}
    side, r, day = (np.array(v) for v in zip(*rows))
    r = np.clip(r, *np.quantile(r, [0.01, 0.99]))
    fit = sm.OLS(r, sm.add_constant(side)).fit(cov_type='cluster', cov_kwds={'groups': day})
    return {'spread_pct': 100 * fit.params[1], 't': float(fit.tvalues[1]), 'top_pct': 100 * r[side == 1].mean(),
            'bottom_pct': 100 * r[side == 0].mean(), 'n_top': int(side.sum()), 'n_bottom': int((1 - side).sum()),
            'event_dates': int(len(np.unique(day)))}


def session_returns(d, panel, sessions=20):
    """Each call's abnormal return (vs VTI) in each of the first `sessions` trading sessions after its first chance
    to trade: day 0's open-to-close for a call whose transcript is out by 9:00 (entry at the open), else days 1, 2, ...
    (entry at the day-0 close). Returns an (events, sessions) array."""
    p, i, T = d.pos0.to_numpy(), d.i.to_numpy(), len(panel.cal)
    at_open = (d.by_open & d.ar_oc0.notna()).to_numpy()
    S = np.full((len(d), sessions), np.nan)
    for k in range(sessions):
        day = np.where(at_open, p + k, p + k + 1)  # session k+1: day k from the open, else day k+1
        ok = day < T
        S[ok, k] = panel.F[i[ok], day[ok]] - panel.market[day[ok]]
    S[at_open, 0] = d.ar_oc0.to_numpy()[at_open]
    return S


def run(args):
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    panel = Panel(args.data_dir, args.raw_dir, shumway=True, cap_pct=80.0)
    d = load_events(panel, args.data_dir, args.pipeline, args.llm, args.llm_qwen, momentum(args.raw_dir))[
        'pipeline calls']
    d = d.drop_duplicates(['i', 'pos0']).reset_index(drop=True)
    d['by_open'] = by_open_flags(args.pipeline, d)
    oc = open_to_close(args.open_dir)
    stock_oc = oc.reindex(pd.MultiIndex.from_arrays([panel.keys[d.i.to_numpy()], d.event_date])).to_numpy()
    vti_oc = oc.xs(VTI, level=0).reindex(d.event_date).to_numpy()
    d['ar_oc0'] = stock_oc - vti_oc                                   # day 0, open to close, vs VTI
    p, i, T = d.pos0.to_numpy(), d.i.to_numpy(), len(panel.cal)
    d['ar_day0'] = panel.F[i, p] - panel.market[p]                    # day 0, close to close (not tradeable)
    d['car_1_5'] = [(panel.F[a, x + 1:min(x + 5, T - 1) + 1] - panel.market[x + 1:min(x + 5, T - 1) + 1]).sum()
                    for a, x in zip(i, p)]                            # days 1-5: today's entry at the day-0 close
    d['car_oc0_5'] = d.ar_oc0 + d.car_1_5                             # enter at the day-0 open, hold to day 5
    have = d.by_open & d.ar_oc0.notna()
    print(f'{len(d):,} calls in the backtest (transcript by the day-0 close); {int(d.by_open.sum()):,} with the '
          f'transcript by 9:00 New York time on day 0 ({d.by_open.mean():.0%}); {int(have.sum()):,} of them with '
          'an open price', flush=True)

    measures = {'day 0, open to close (new entry)': 'ar_oc0', 'days 1-5 (entry at the day-0 close, as now)': 'car_1_5',
                'day 0 open to day 5 close (new entry, held a week)': 'car_oc0_5',
                'day 0, close to close (includes the overnight move)': 'ar_day0'}
    key_of = dict(zip(zip(i, p), range(len(d))))
    rows = []
    for label, sig in SIGNALS.items():
        need = ['llm_gemini', 'sue'] if sig == 'llm_resid' else [sig]
        if any(c not in d or d[c].notna().sum() < 100 for c in need):
            continue
        (longs, shorts), = event_books(d, sig, panel, 0, 0)[0]      # the dashboard's fifths, formed on all calls
        for sample, keep in (('transcript by the open', have.to_numpy()),
                             ('transcript during day 0', (~d.by_open).to_numpy()),
                             ('all calls', np.ones(len(d), bool))):
            for mlabel, col in measures.items():
                if sample != 'transcript by the open' and col not in ('car_1_5', 'ar_day0'):
                    continue
                vals = d[col].to_numpy()
                ev = [(side, vals[k], d.pos0.iat[k]) for side, pos in ((1.0, longs), (0.0, shorts))
                      for k in (key_of[(a, x)] for a, x, _ in pos) if keep[k] and not np.isnan(vals[k])]
                rows.append({'signal': label, 'sample': sample, 'measure': mlabel, **spread(ev)})
    res = pd.DataFrame(rows)
    res.to_csv(out / 'open_entry.csv', index=False)

    # the first chance to trade: enter at the open when the transcript is out by 9:00, else at the day-0 close, and
    # hold for 1, 5 or 20 sessions; split by entry, by quarter and by size (above or below that day's NYSE median cap)
    S = session_returns(d, panel)
    cum = {'session 1': S[:, :1].sum(1), 'sessions 2-5': S[:, 1:5].sum(1), 'sessions 1-5': S[:, :5].sum(1),
           'sessions 6-20': S[:, 5:20].sum(1), 'sessions 1-20': S[:, :20].sum(1)}
    nyse = panel.universe & (panel.exchg == '11')
    med = np.nanmedian(np.where(nyse[:, None], panel.M, np.nan), axis=0)
    large = panel.M[i, p] >= med[p]
    quarter = d.event_date.dt.to_period('Q').astype(str).to_numpy()
    groups = {'all calls': np.ones(len(d), bool), 'transcript by the open': have.to_numpy(),
              'transcript during day 0': (~d.by_open).to_numpy(), 'large caps (above NYSE median)': large,
              'small caps (below NYSE median)': ~large, **{q: quarter == q for q in sorted(set(quarter))}}
    first, paths = [], []
    for label, sig in SIGNALS.items():
        need = ['llm_gemini', 'sue'] if sig == 'llm_resid' else [sig]
        if any(c not in d or d[c].notna().sum() < 100 for c in need):
            continue
        (longs, shorts), = event_books(d, sig, panel, 0, 0)[0]
        legs = [(side, key_of[(a, x)]) for side, pos in ((1.0, longs), (0.0, shorts)) for a, x, _ in pos]
        for gname, keep in groups.items():
            for mlabel, vals in cum.items():
                ev = [(side, vals[k], d.pos0.iat[k]) for side, k in legs if keep[k] and not np.isnan(vals[k])]
                first.append({'signal': label, 'group': gname, 'measure': mlabel, **spread(ev)})
        for n in range(1, S.shape[1] + 1):  # cumulative path, all calls
            vals = S[:, :n].sum(1)
            ev = [(side, vals[k], d.pos0.iat[k]) for side, k in legs if not np.isnan(vals[k])]
            paths.append({'signal': label, 'sessions': n, **spread(ev)})
    pd.DataFrame(first).to_csv(out / 'first_chance.csv', index=False)
    pd.DataFrame(paths).to_csv(out / 'first_chance_path.csv', index=False)
    (out / 'open_entry_info.json').write_text(json.dumps({
        'calls': len(d), 'transcript_by_open': int(d.by_open.sum()), 'with_open_price': int(have.sum()),
        'cutoff': f'{CUTOFF_HOUR}:00 New York time on day 0', 'fifths': 'NYSE breakpoints from all calls so far',
        'returns': 'vs VTI; day 0 open to close from Compustat prcod/prccd', 'winsorized': '1%/99% per measure'},
        indent=2))
    with pd.option_context('display.width', 200, 'display.max_columns', 20):
        print(res.round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pull')
    p.add_argument('out_dir')
    p.add_argument('--pipeline', required=True)
    r = sub.add_parser('run')
    r.add_argument('data_dir')
    r.add_argument('raw_dir')
    r.add_argument('open_dir')
    r.add_argument('out_dir')
    r.add_argument('--pipeline', required=True)
    r.add_argument('--llm')
    r.add_argument('--llm-qwen')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    {'pull': pull, 'run': run}[args.cmd](args)


if __name__ == '__main__':
    main()
