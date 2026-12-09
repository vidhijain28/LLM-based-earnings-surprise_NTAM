"""Stage gate 2: how sure are the net return, the capacity and the break-even cost?

long_only_costs.py reports each as one number. Capacity in particular is a ratio of sums over a few dozen trading days
and is very sensitive to the sample. This resamples the days the book trades (and the days its exits are sold), in moving blocks of --block days (the
days of one earnings season are correlated), and recomputes for each draw, for the headline cells (top fifth, days 1-5,
capped value weights, against every announcer, estimated costs at --aum):

    net            mean daily active return net of costs, bp
    capacity       fund size at which the net return is zero, $ millions ((gross - S) / I)^2; 0 when gross < S
    break-even     cost per side at which the net return is zero, bp (gross over the traded amount)

and reports the median and the 5th to 95th percentile of the draws, with the share of draws in which the capacity is
above zero. Universes: all stocks, >= $2bn, >= $10bn, and the cost screen of long_only_costs.py.

Run from the repository root (the inputs of long_only_costs.py):
    python scripts/capacity_bootstrap.py <panel folder> <raw folder> <output folder> --pipeline <parquet> \\
        --llm <llm_scores.parquet> --llm-qwen <llm parquet> --spreads <spreads.parquet>
Writes capacity_bootstrap.csv. The point estimates equal long_only_costs.csv's.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factor_backtest as fb  # noqa: E402
import long_only_costs as lc  # noqa: E402


def blocks(n, block, rng):
    """Indices 0..n-1 resampled in moving blocks."""
    starts = rng.integers(0, max(n - block + 1, 1), int(np.ceil(n / block)))
    return np.concatenate([np.arange(s, min(s + block, n)) for s in starts])[:n]


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('data_dir')
    ap.add_argument('raw_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--pipeline', required=True)
    ap.add_argument('--llm')
    ap.add_argument('--llm-qwen')
    ap.add_argument('--spreads', required=True)
    ap.add_argument('--aum', type=float, default=1e7)
    ap.add_argument('--block', type=int, default=5)
    ap.add_argument('--draws', type=int, default=2000)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--impact-k', type=float, default=1.0)
    ap.add_argument('--screen-cost-bp', type=float, default=15.0)
    ap.add_argument('--screen-aum', type=float, default=1e7)
    ap.add_argument('--screen-names', type=int, default=100)
    args = ap.parse_args()
    for p in (args.data_dir, args.raw_dir, args.out_dir, args.pipeline, args.spreads):
        fb.guard(p)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    panel = fb.Panel(args.data_dir, args.raw_dir)
    d_all = fb.load_events(panel, args.data_dir, args.pipeline, args.llm, args.llm_qwen, None)['pipeline calls']
    d_all = d_all.assign(mcap0=panel.M[d_all.i.to_numpy(), d_all.pos0.to_numpy()])
    adv, vol, half = lc.inputs(panel, args.data_dir, args.spreads, 'cs', {})
    i0, p0 = d_all.i.to_numpy(), d_all.pos0.to_numpy()
    cost0 = 1e4 * (half[i0, p0] + vol[i0, p0] * np.sqrt(args.screen_aum / args.screen_names / adv[i0, p0]))
    unis = {'all': d_all, '>= $2bn': d_all[d_all.mcap0 >= 2e9], '>= $10bn': d_all[d_all.mcap0 >= 10e9],
            f'cost <= {args.screen_cost_bp:g} bp': d_all[cost0 <= args.screen_cost_bp]}
    rng = np.random.default_rng(args.seed)
    rows = []
    for uname, d in unis.items():
        for label, sig in (('SUE', 'sue'), ('LLM (Gemini)', 'llm_gemini'), ('Combo (LLM + SUE)', 'combo')):
            need = ['llm_gemini', 'sue'] if sig == 'combo' else [sig]
            if any(c not in d or d[c].notna().sum() < 100 for c in need):
                continue
            hold = ('event', 1, 5)
            L = lc.book(panel, lc.positions(d, sig, panel, hold, 'long'), 'VWcap')
            E = lc.book(panel, lc.every(d, sig, panel, hold), 'VWcap')
            S, I, T, _ = lc.cost_terms(L, half, vol, adv, panel.M, False)
            g = L['gross'] - E['gross']
            on = L['live'] & np.isfinite(g)
            # the days of the main table: the days the leg trades, plus the days after it stops, when its exits are
            # sold into the benchmark (cost, no active return)
            days = np.where(on | (S + I > 0))[0]
            if on.sum() < 15:
                continue
            g, S, I, T = np.where(on, g, 0.0)[days], S[days], args.impact_k * I[days], T[days]
            live = days
            draws = []
            for _ in range(args.draws):
                k = blocks(len(live), args.block, rng)
                G, Ss, Ii, Tt = g[k].sum(), S[k].sum(), I[k].sum(), T[k].sum()
                net = 1e4 * (G - Ss - np.sqrt(args.aum) * Ii) / len(k)
                cap = ((G - Ss) / Ii) ** 2 / 1e6 if G > Ss and Ii > 0 else 0.0
                draws.append((net, cap, 1e4 * G / max(Tt, 1e-12)))
            x = np.array(draws)
            G, Ss, Ii, Tt = g.sum(), S.sum(), I.sum(), T.sum()
            q = lambda j, p: float(np.percentile(x[:, j], p))
            rows.append(dict(universe=uname, signal=label, days=len(live),
                             net_bp=1e4 * (G - Ss - np.sqrt(args.aum) * Ii) / len(live),
                             net_lo=q(0, 5), net_hi=q(0, 95),
                             capacity_musd=((G - Ss) / Ii) ** 2 / 1e6 if G > Ss and Ii > 0 else 0.0,
                             capacity_median=q(1, 50), capacity_lo=q(1, 5), capacity_hi=q(1, 95),
                             share_capacity_positive=float((x[:, 1] > 0).mean()),
                             breakeven_bp_side=1e4 * G / max(Tt, 1e-12), breakeven_lo=q(2, 5), breakeven_hi=q(2, 95)))
            print(uname, label, 'done', flush=True)
    res = pd.DataFrame(rows)
    res.to_csv(out / 'capacity_bootstrap.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 100):
        print(res.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
