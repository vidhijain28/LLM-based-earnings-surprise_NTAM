"""Stage gate 2: can a different holding rule cut the trading costs of the long-only book?

long_only_costs.py shows the top-fifth book turns over about 0.28 of itself a day when it holds each call for days 1-5,
and that costs eat the gross edge. This tests two holding rules on the same book (top fifth, capped value weights,
30-name rule, all calls and calls >= $2bn), each against the announcers held the same way:

    buffer   A  hold days 1-5 (the baseline)
             B  hold days 1-10
             C  tiered buffer: the top tenth is held days 1-10, the rest of the top fifth days 1-5
    smooth   A  hold days 1-5, then sell
             S3, S5, S10  fade each position out over days 1-20 instead of selling on day 5: weight x 0.5^(k/h) on
                          holding day k, half-life h = 3, 5 or 10 days (the benchmark is faded the same way)

Costs as in long_only_costs.py (fixed 5/10/25 bp a side; or half the spread + sqrt-impact at --aum). Net = gross minus
cost, then minus the benchmark; the t-statistic is Newey-West with 5 lags over the days the book trades. Since a rule
changes how many days have 30 names, the table reports the number of days next to every net figure.

Run from the repository root:
    python scripts/holding_rules.py buffer|smooth <folder with the panel> <raw folder> <output csv> \\
        --pipeline <pipeline parquet> --llm <llm_scores.parquet> --llm-qwen <llm parquet> --spreads <spreads.parquet>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factor_backtest as fb  # noqa: E402
import long_only_costs as lc  # noqa: E402

SIGNALS = {'SUE': 'sue', 'LLM (Gemini)': 'llm_gemini', 'Combo': 'combo'}


def top_positions(d, sig, panel, a, b, n):
    """Positions (stock, first day, last day) of the top 1/n of the signal, held days a..b."""
    old = fb.split_legs
    fb.split_legs = lambda g, x, cond, n_=5: old(g, x, cond, n)
    try:
        books, _ = fb.event_books(d, sig, panel, a, b)
    finally:
        fb.split_legs = old
    return books[0][0]


def faded_book(panel, positions, decay):
    """lc.book with each position's weight multiplied by decay**k on its holding day k (decay 1 = plain book)."""
    T, P = len(panel.cal), len(positions)
    V, Rp, stock = np.zeros((P, T)), np.zeros((P, T)), np.full(P, -1)
    for p, (i, a, b) in enumerate(positions):
        b = min(b, T - 1)
        if a > b:
            continue
        w0 = min(panel.M[i, a], panel.cap[a])
        if not np.isfinite(w0) or w0 <= 0:
            continue
        r = panel.F[i, a:b + 1]
        V[p, a:b + 1] = w0 * np.concatenate(([1.0], np.cumprod(1 + r)[:-1])) * decay ** np.arange(b - a + 1)
        Rp[p, a:b + 1], stock[p] = r, i
    den = V.sum(0)
    cnt = (V > 1e-12 * max(den.max(), 1e-300)).sum(0)
    live = (den > 0) & (cnt >= fb.MIN_NAMES)
    safe = np.where(den > 0, den, 1.0)
    gross = np.where(live, (V * Rp).sum(0) / safe, np.nan)
    W = np.where(live[None, :], V / safe[None, :], 0.0)
    D = np.zeros_like(W)
    g_prev = np.where(np.isfinite(gross), gross, 0.0)
    D[:, 1:] = W[:, :-1] * (1 + Rp[:, :-1]) / (1 + g_prev[:-1])[None, :]
    return dict(gross=gross, live=live, names=np.where(live, cnt, np.nan), trade=W - D, stock=stock)


def designs_for(mode, d, sig, panel):
    """{name: (positions, benchmark positions, decay)}"""
    q5 = lc.positions(d, sig, panel, ('event', 1, 5), 'long')
    if mode == 'buffer':
        bench = lc.every(d, sig, panel, ('event', 1, 10))
        top = {(p[0], p[1]) for p in top_positions(d, sig, panel, 1, 10, 10)}
        return {'A days 1-5': (q5, bench, 1.0),
                'B days 1-10': (top_positions(d, sig, panel, 1, 10, 5), bench, 1.0),
                'C buffer (top tenth 1-10, rest 1-5)': ([p for p in q5 if (p[0], p[1]) not in top]
                                                        + top_positions(d, sig, panel, 1, 10, 10), bench, 1.0)}
    allp = lc.every(d, sig, panel, ('event', 1, 5))
    out = {'A days 1-5 (hold, then sell)': (q5, allp, 1.0)}
    for h in (3, 5, 10):
        out[f'S{h} fade, half-life {h}d'] = ([(i, a, a + 19) for i, a, b in q5], [(i, a, a + 19) for i, a, b in allp],
                                             0.5 ** (1 / h))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('mode', choices=['buffer', 'smooth'])
    ap.add_argument('data_dir')
    ap.add_argument('raw_dir')
    ap.add_argument('out_csv')
    ap.add_argument('--pipeline', required=True)
    ap.add_argument('--llm')
    ap.add_argument('--llm-qwen')
    ap.add_argument('--spreads', required=True)
    ap.add_argument('--aum', type=float, nargs='+', default=[1e7, 1e8])
    args = ap.parse_args()
    for p in (args.data_dir, args.raw_dir, args.out_csv, args.pipeline, args.spreads):
        fb.guard(p)
    panel = fb.Panel(args.data_dir, args.raw_dir)
    d_all = fb.load_events(panel, args.data_dir, args.pipeline, args.llm, args.llm_qwen, None)['pipeline calls']
    d_all = d_all.assign(mcap0=panel.M[d_all.i.to_numpy(), d_all.pos0.to_numpy()])
    adv, vol, half = lc.inputs(panel, args.data_dir, args.spreads, 'cs', {})
    rows = []
    for uname, lo in [('all', 0.0), ('>= $2bn', 2e9)]:
        d = d_all[d_all.mcap0 >= lo] if lo > 0 else d_all
        for label, sig in SIGNALS.items():
            need = ['llm_gemini', 'sue'] if sig == 'combo' else [sig]
            if any(d[c].notna().sum() < 100 for c in need):
                continue
            for dn, (pos, bpos, dc) in designs_for(args.mode, d, sig, panel).items():
                bench = faded_book(panel, bpos, dc)['gross']
                L = faded_book(panel, pos, dc)
                if not L['live'].any():
                    continue
                turnover = float(np.nanmean(np.where(L['live'], np.abs(L['trade']).sum(0) / 2, np.nan)))
                for model, aums in (('fixed', [np.nan]), ('estimated', args.aum)):
                    fixed = model == 'fixed'
                    SL, IL, traded, _ = lc.cost_terms(L, half, vol, adv, panel.M, fixed)
                    for aum in aums:
                        c = SL + (0 if fixed else np.sqrt(aum) * IL)
                        net = np.where(L['live'], L['gross'] - c, np.where(c > 0, -c, np.nan))
                        s = lc.summarize(net - np.where(L['live'], bench, 0.0), panel)
                        g = L['gross'] - bench
                        live = L['live'] & np.isfinite(g)
                        cap = np.nan
                        if not fixed:
                            G, S_, I_ = g[live].sum(), SL.sum(), IL.sum()
                            cap = ((G - S_) / I_) ** 2 / 1e6 if G > S_ and I_ > 0 else 0.0
                        rows.append(dict(universe=uname, signal=label, design=dn, model=model, aum=aum,
                                         names=np.nanmean(L['names']), turnover=turnover,
                                         cost_side=1e4 * c.sum() / max(traded.sum(), 1e-12),
                                         gross_bp=1e4 * np.nanmean(g), net_bp=s.get('mean_bp', np.nan),
                                         t=s.get('t', np.nan), days=s.get('days', np.nan), capacity_musd=cap))
            print(uname, label, 'done', flush=True)
    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out_csv, index=False)


if __name__ == '__main__':
    main()
