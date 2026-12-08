"""Stage gate 2: Xiao's open-entry rule as a long-only trade, net of costs, call by call.

open_entry.py shows the LLM score pays in the first trading session after the transcript is out, and that the
trade is a one-session round trip: buy at the day-0 open when the transcript existed by 9:00 New York time, else at the
day-0 close, and sell at the close of that session. This puts a price on it. For each call in the top fifth of a signal
(the fifths of factor_backtest.event_books, formed on all calls) it takes the session-1 return, subtracts the mean
session-1 return of all calls in the same sample (every announcer, no selection; 1%/99% winsorized), and then the
round-trip cost of that call:
    fixed        2 x 25, 10 or 5 bp by market-cap band (< $2bn, $2-10bn, >= $10bn)
    estimated    2 x (half the bid-ask spread + daily volatility x sqrt(position / average dollar volume))
                 for a position of --positions dollars per name; spreads from estimate_spreads.py
The result is the average net edge per call, with a t-statistic clustered by event date, and the extra slippage
per side (bp) that would take the net to zero, a measure of how much an opening-auction fill can cost before the
edge is gone. It is equal-weighted and
per call, not a daily portfolio: session-1 trades come a few at a time outside earnings peaks, so a daily book
(factor_backtest's 30-name rule) would be live on only a few dozen days of 2025.

Open prices (prcod) and closes (prccd) come from the Compustat raw daily exports (the first file wins on shared days).

Run from the repository root:
    python scripts/open_entry_costs.py <folder with the panel> <raw folder> <output folder> \\
        --pipeline <pipeline parquet with keydevid and created_utc> --llm <llm_scores.parquet> \\
        --llm-qwen <llm parquet> --spreads <spreads.parquet> --raw-csv <trrqq csv> <omakcq csv>
Writes open_entry_costs.csv and open_entry_costs_info.json.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factor_backtest as fb  # noqa: E402
import long_only_costs as lc  # noqa: E402

CUTOFF_HOUR = 9
SIGNALS = {'SUE': 'sue', 'LLM (Gemini)': 'llm_gemini', 'Combo (LLM + SUE)': 'combo'}


def open_to_close(csvs):
    """Open-to-close return by (gvkey|iid, date) from the raw Compustat exports."""
    parts = []
    for f in csvs:
        for ch in pd.read_csv(f, usecols=['gvkey', 'iid', 'datadate', 'prcod', 'prccd', 'curcdd'], chunksize=500000,
                              dtype=str):
            parts.append(ch[ch.curcdd == 'USD'])
    raw = pd.concat(parts).drop_duplicates(['gvkey', 'iid', 'datadate'])
    for c in ('prcod', 'prccd'):
        raw[c] = pd.to_numeric(raw[c], errors='coerce')
    raw = raw[(raw.prcod > 0) & (raw.prccd > 0)]
    key = pd.to_numeric(raw.gvkey).astype('int64').astype(str) + '|' + raw.iid.str.strip()
    s = pd.Series((raw.prccd / raw.prcod - 1).to_numpy(),
                  index=pd.MultiIndex.from_arrays([key, pd.to_datetime(raw.datadate)]))
    return s[~s.index.duplicated()]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('data_dir')
    ap.add_argument('raw_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--pipeline', required=True)
    ap.add_argument('--llm')
    ap.add_argument('--llm-qwen')
    ap.add_argument('--spreads', required=True)
    ap.add_argument('--raw-csv', nargs='+', required=True)
    ap.add_argument('--positions', type=float, nargs='+', default=[1e5, 1e6], help='dollars per name')
    args = ap.parse_args()
    for p in (args.data_dir, args.raw_dir, args.out_dir, args.spreads, *args.raw_csv):
        fb.guard(p)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    panel = fb.Panel(args.data_dir, args.raw_dir)
    d = fb.load_events(panel, args.data_dir, args.pipeline, args.llm, args.llm_qwen, None)['pipeline calls']
    d = d.drop_duplicates(['i', 'pos0']).reset_index(drop=True)
    T = len(panel.cal)
    t = pd.read_parquet(args.pipeline, columns=['keydevid', 'created_utc'])
    t['keydevid'] = pd.to_numeric(t.keydevid).astype('int64')
    created = d.keydevid.map(t.drop_duplicates('keydevid').set_index('keydevid').created_utc)
    cut = {x: pd.Timestamp(x).replace(hour=CUTOFF_HOUR).tz_localize('America/New_York').tz_convert('UTC')
           .tz_localize(None) for x in d.event_date.unique()}
    d['by_open'] = (created <= d.event_date.map(cut)).fillna(False).to_numpy(bool)
    oc = open_to_close(args.raw_csv)
    d['oc0'] = oc.reindex(pd.MultiIndex.from_arrays([panel.keys[d.i.to_numpy()], d.event_date])).to_numpy()
    d['at_open'] = d.by_open & d.oc0.notna()
    d['sday'] = np.where(d.at_open, d.pos0, d.pos0 + 1)
    d['r1'] = np.where(d.at_open, d.oc0, panel.F[d.i.to_numpy(), np.minimum(d.pos0.to_numpy() + 1, T - 1)])
    d = d[(d.sday < T) & d.r1.notna()].copy()
    d['mcap0'] = panel.M[d.i.to_numpy(), d.pos0.to_numpy()]
    adv, vol, half = lc.inputs(panel, args.data_dir, args.spreads, 'cs', {})
    s, i = d.sday.to_numpy(), d.i.to_numpy()
    d['half'], d['vol'], d['adv'] = half[i, s], vol[i, s], adv[i, s]
    d['fixed_rt'] = 2 * np.array(lc.FIXED_BP)[lc.band(d.mcap0.to_numpy())] / 1e4
    print(f'{len(d):,} calls; {int(d.by_open.sum()):,} with the transcript by 9:00 New York '
          f'({d.by_open.mean():.0%}); {int(d.at_open.sum()):,} of them with an open price', flush=True)

    import statsmodels.api as sm
    rows = []
    for pos in args.positions:
        d['est_rt'] = 2 * (d.half + d.vol * np.sqrt(pos / d.adv))
        for uname, lo in lc.UNIVERSES.items():
            du = d[d.mcap0 >= lo] if lo else d
            for label, sig in SIGNALS.items():
                need = ['llm_gemini', 'sue'] if sig == 'combo' else [sig]
                if any(c not in du or du[c].notna().sum() < 100 for c in need):
                    continue
                (longs, _), = fb.event_books(d, sig, panel, 0, 0)[0]
                top = {(a, x) for a, x, _ in longs}
                for sample, keep in (('all calls', np.ones(len(du), bool)), ('by the open', du.at_open.to_numpy()),
                                     ('during day 0', (~du.by_open).to_numpy())):
                    u = du[keep]
                    istop = np.array([(a, x) in top for a, x in zip(u.i, u.pos0)])
                    if istop.sum() < 30:
                        continue
                    r = np.clip(u.r1.to_numpy(), *np.quantile(u.r1, [0.01, 0.99]))
                    for model, col in (('fixed', 'fixed_rt'), ('estimated', 'est_rt')):
                        cost = u[col].to_numpy()
                        z = np.where(istop, r - cost, 0.0) / istop.mean() - r      # mean(top, net) - mean(all)
                        fit = sm.OLS(z, np.ones(len(z))).fit(cov_type='cluster',
                                                             cov_kwds={'groups': u.event_date.to_numpy()})
                        rows.append(dict(universe=uname, signal=label, entry=sample, model=model,
                                         position_usd=pos if model == 'estimated' else np.nan, n_top=int(istop.sum()),
                                         gross_pct=100 * (r[istop].mean() - r.mean()),
                                         cost_pct=100 * cost[istop].mean(),
                                         net_pct=100 * (r[istop].mean() - r.mean() - cost[istop].mean()),
                                         breakeven_slippage_bp_side=1e4 * (r[istop].mean() - r.mean() - cost[istop].mean()) / 2,
                                         t_net=float(fit.tvalues[0])))
    res = pd.DataFrame(rows).drop_duplicates(['universe', 'signal', 'entry', 'model', 'position_usd'])
    res.to_csv(out / 'open_entry_costs.csv', index=False)
    (out / 'open_entry_costs_info.json').write_text(json.dumps({
        'calls': len(d), 'transcript_by_open': int(d.by_open.sum()), 'with_open_price': int(d.at_open.sum()),
        'cutoff': f'{CUTOFF_HOUR}:00 New York time on day 0', 'returns': 'session 1, winsorized 1%/99%, not vs VTI',
        'benchmark': 'all calls in the same universe and sample', 'positions_usd': args.positions}, indent=2))
    with pd.option_context('display.width', 200, 'display.max_rows', 200):
        print(res.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
