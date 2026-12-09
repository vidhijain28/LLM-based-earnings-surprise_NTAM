"""Stage gate 2: the long-only portfolio net of realistic trading costs, and how much money it can take.

scripts/factor_backtest.py tests the signals as long-short factors, gross of costs. This keeps its universe, NYSE
point-in-time breakpoints, capped value weights, 30-name rule and transcript-timing filter, and adds:

    portfolio     the top fifth of the signal (long-only), held over event days 1-5 or 1-20, or for the month after
                  formation (monthly rebalance); the long-short (top minus bottom fifth) is reported alongside
    universes     all protocol stocks, or only stocks with a market cap of at least $2bn or $10bn the day before
                  the event, sorted into fifths inside that universe. Two cost screens, also applied before the
                  fifths: average dollar volume of at least --screen-adv-musd, or an estimated one-way cost at
                  --screen-aum (half the spread + impact for an equal share of the fund over --screen-names names)
                  of at most --screen-cost-bp. A screen is how a manager avoids names the signal cannot pay for
    trading       the book is fully invested in the leg on the days it trades (at least --min-names names) and in
                  the benchmark otherwise. Every trade between two days is counted: buying entrants, selling exits,
                  and trimming the rest so the leg stays fully invested; switching into the benchmark is free
    costs         per stock and trade, as a share of the traded amount:
                      half the bid-ask spread  +  k x daily volatility x sqrt(traded dollars / average dollar volume)
                  The spread is estimate_spreads.py's (Corwin-Schultz, or Abdi-Ranaldo with --spread ar), the
                  volatility the stock's last 21 daily returns, the dollar volume adv_lag1; all known before the
                  trade. The second term is the square-root market-impact model (k = --impact-k, 1 by default), so
                  the cost grows with the fund size; a 'fixed' model charges 5, 10 or 25 bp a side by size instead
    capacity      the fund size at which the net active return falls to zero: with costs S + sqrt(AUM) x I per day,
                  AUM* = ((gross - S) / I)^2
    breakeven     the cost per side at which the net active return is zero: gross active return over the traded
                  amount, which needs no cost model (columns breakeven_bp_side_vs_*)
    benchmarks    VTI; the capped value-weighted index of the same universe; and every announcer in the same
                  universe over the same window (no selection), which isolates what the sort adds

Statistics as in factor_backtest.py: mean daily return in bp with a Newey-West t (5 lags) over the days the leg
trades. A missing spread, volatility or dollar volume is filled with the day's median among stocks of the same size
band (< $2bn, $2-10bn, >= $10bn); the share filled is reported.

Run from the repository root (the inputs of factor_backtest.py run, plus the spreads):
    uv run python scripts/long_only_costs.py <folder with the panel> <raw folder> <output folder> \\
        --pipeline <pipeline final parquet> --llm <llm_scores.parquet> --llm-qwen <llm_merged parquet> \\
        --spreads <spreads.parquet>
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import factor_backtest as fb  # noqa: E402

SIGNALS = {'SUE': 'sue', 'LLM (Gemini)': 'llm_gemini', 'LLM (Qwen)': 'llm_qwen', 'LLM beyond SUE': 'llm_resid',
           'Combo (LLM + SUE)': 'combo'}
HOLDINGS = {'days 1-5': ('event', 1, 5), 'days 1-20': ('event', 1, 20), 'month 1': ('monthly', 1, None)}
UNIVERSES = {'all': 0.0, '>= $2bn': 2e9, '>= $10bn': 10e9}
FIXED_BP = (25.0, 10.0, 5.0)        # per side, < $2bn, $2-10bn, >= $10bn
BANDS = (2e9, 10e9)

_values = fb.values


def values(g, signal):
    """factor_backtest.values, plus 'combo': the mean of the LLM (Gemini) and SUE percentile ranks in g."""
    if signal != 'combo':
        return _values(g, signal)
    ok = (g.llm_gemini.notna() & g.sue.notna()).to_numpy()
    out = np.full(len(g), np.nan)
    if ok.sum() < 30:
        return out
    sub = g[ok]
    out[ok] = (sub.llm_gemini_j.rank(pct=True).to_numpy() + sub.sue_j.rank(pct=True).to_numpy()) / 2
    return out


fb.values = values


# ---------------------------------------------------------------------------------------------- stock-day inputs
def matrix(panel, df, col):
    """A key x day matrix of df[col] on the panel's keys and calendar."""
    key = df.gvkey.astype(str) + '|' + df.iid.astype(str)
    r, c = panel.keys.get_indexer(key), panel.cal.get_indexer(pd.to_datetime(df.datadate).astype('datetime64[ns]'))
    ok = (r >= 0) & (c >= 0)
    out = np.full((len(panel.keys), len(panel.cal)), np.nan)
    out[r[ok], c[ok]] = df[col].to_numpy(float)[ok]
    return out


def band(m):
    return np.where(m >= BANDS[1], 2, np.where(m >= BANDS[0], 1, 0))


def fill_by_band(x, M, name, report):
    """Fill missing values with the day's median among stocks of the same size band."""
    b = band(M)
    filled = x.copy()
    miss = np.isnan(x) & np.isfinite(M)
    for k in range(3):
        med = np.nanmedian(np.where((b == k) & np.isfinite(x), x, np.nan), axis=0)
        med = pd.Series(med).ffill().bfill().to_numpy()
        sel = miss & (b == k)
        filled[sel] = np.broadcast_to(med, x.shape)[sel]
    report[name] = float(miss.sum() / max(np.isfinite(M).sum(), 1))
    return filled


def inputs(panel, data_dir, spreads, which, report):
    px = pd.read_parquet(Path(data_dir) / 'prices_clean.parquet', columns=['gvkey', 'iid', 'datadate', 'adv_lag1'])
    adv = matrix(panel, px, 'adv_lag1')
    adv = np.where(adv > 0, adv, np.nan)
    vol = pd.DataFrame(panel.R).T.rolling(21, min_periods=10).std().shift(1).T.to_numpy()   # through the day before
    half = None
    if spreads is not None:
        sp = pd.read_parquet(spreads, columns=['gvkey', 'iid', 'datadate', f'{which}_spread'])
        s = matrix(panel, sp, f'{which}_spread')
        s = pd.DataFrame(s).ffill(axis=1, limit=10).to_numpy()   # last estimate, at most 10 trading days old
        half = fill_by_band(s, panel.M, 'spread_filled', report) / 2
    return (fill_by_band(adv, panel.M, 'adv_filled', report), fill_by_band(vol, panel.M, 'vol_filled', report),
            half)


def universe_index(panel, lo):
    """Capped value-weighted daily return of the protocol universe above a market cap (weights from the day before)."""
    keep = panel.universe[:, None] & (panel.M >= lo)
    W = np.minimum(np.where(keep, panel.M, np.nan), panel.cap[None, :])
    ok = np.isfinite(W) & np.isfinite(panel.R) & (W > 0)
    w = np.where(ok, W, 0.0)
    tot = w.sum(0)
    return np.where(tot > 0, (w * np.where(ok, panel.R, 0.0)).sum(0) / np.maximum(tot, 1e-300), np.nan)


# ---------------------------------------------------------------------------------------------- the book
def book(panel, positions, weight):
    """Buy-and-hold leg as in fb.leg, with every position's weight by day, so the trades can be counted."""
    T = len(panel.cal)
    P = len(positions)
    V, Rp = np.zeros((P, T)), np.zeros((P, T))
    stock = np.full(P, -1)
    for p, (i, a, b) in enumerate(positions):
        b = min(b, T - 1)
        if a > b:
            continue
        m = panel.M[i, a]
        w0 = 1.0 if weight == 'EW' else (min(m, panel.cap[a]) if weight == 'VWcap' else m)
        if not np.isfinite(w0) or w0 <= 0:
            continue
        r = panel.F[i, a:b + 1]
        V[p, a:b + 1] = w0 * np.concatenate(([1.0], np.cumprod(1 + r)[:-1]))
        Rp[p, a:b + 1] = r
        stock[p] = i
    den = V.sum(0)
    cnt = (V > 0).sum(0)
    live = (den > 0) & (cnt >= fb.MIN_NAMES)
    safe = np.where(den > 0, den, 1.0)
    gross = np.where(live, (V * Rp).sum(0) / safe, np.nan)
    W = np.where(live[None, :], V / safe[None, :], 0.0)          # weights held over day t (after trading)
    # weights before trading into day t: last day's weights drifted by last day's returns
    D = np.zeros_like(W)
    g_prev = np.where(np.isfinite(gross), gross, 0.0)
    D[:, 1:] = W[:, :-1] * (1 + Rp[:, :-1]) / (1 + g_prev[:-1])[None, :]
    trade = W - D                                                  # traded at the close of day t-1, as a share
    return dict(gross=gross, live=live, names=np.where(live, cnt, np.nan), trade=trade, stock=stock)


def cost_terms(bk, half, vol, adv, M, fixed):
    """Per day: the spread cost S and the impact coefficient I, so that cost(AUM) = S + sqrt(AUM) x I, booked on
    the day the trade's return starts (or the day after the leg stops, when it sells into the benchmark)."""
    T = bk['trade'].shape[1]
    tr = np.abs(bk['trade'])
    i = np.clip(bk['stock'], 0, None)
    valid = bk['stock'] >= 0
    S, I, traded = np.zeros(T), np.zeros(T), np.zeros(T)
    over5, over10 = [], []
    for t in range(T):
        x = tr[:, t] * valid
        if not x.any():
            continue
        k = np.nonzero(x)[0]
        s = i[k]
        if fixed:
            S[t] = (x[k] * np.array(FIXED_BP)[band(M[s, t])] / 1e4).sum()
        else:
            S[t] = (x[k] * half[s, t]).sum()
            I[t] = (x[k] ** 1.5 * vol[s, t] / np.sqrt(adv[s, t])).sum()
        traded[t] = x[k].sum()
        over5.append((t, k, s))
    return S, I, traded, over5


def summarize(series, panel):
    s = fb.stats(series, panel, pd.DataFrame(columns=fb.FACTORS, dtype=float))
    return {k: s.get(k, np.nan) for k in ('days', 'mean_bp', 't', 'cum_ret')}   # < 15 days: only 'days'


def participation(over, tr, adv, aum):
    """Share of traded dollars in trades above 5% and 10% of the stock's average daily dollar volume."""
    tot = a5 = a10 = 0.0
    for t, k, s in over:
        dollars = tr[k, t] * aum
        part = dollars / adv[s, t]
        tot += dollars.sum()
        a5 += dollars[part > 0.05].sum()
        a10 += dollars[part > 0.10].sum()
    return (a5 / tot, a10 / tot) if tot > 0 else (np.nan, np.nan)


def positions(d, sig, panel, hold, side):
    kind, a, b = hold
    if kind == 'event':
        books, _ = fb.event_books(d, sig, panel, a, b)
    else:
        books, _ = fb.monthly_books(d, sig, panel, a)
    return [p for bk in books for p in bk[0 if side == 'long' else 1]]


def every(d, sig, panel, hold):
    kind, a, b = hold
    x = values(d, sig)
    d = d[~np.isnan(x)]
    if kind == 'event':
        return [(i, p + a, p + b) for i, p in zip(d.i.to_numpy(), d.pos0.to_numpy())]
    per = panel.cal.to_period('M')
    out = []
    for m, g in d.groupby('month'):
        held = np.where(per == m + a)[0]
        if len(held):
            out += [(i, held[0], held[-1]) for i in g.i.to_numpy()]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('data_dir')
    ap.add_argument('raw_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--pipeline', required=True)
    ap.add_argument('--llm')
    ap.add_argument('--llm-qwen')
    ap.add_argument('--spreads', help="estimate_spreads.py output; without it only the 'fixed' model runs")
    ap.add_argument('--spread', default='cs', choices=['cs', 'ar'])
    ap.add_argument('--impact-k', type=float, default=1.0)
    ap.add_argument('--spread-mult', type=float, default=1.0,
                    help='stress: multiply the estimated spread (event-day spreads are wider than the pre-event ones)')
    ap.add_argument('--aum', type=float, nargs='+', default=[1e7, 1e8, 1e9, 1e10])
    ap.add_argument('--weights', nargs='+', default=['VWcap'], choices=['VWcap', 'VW', 'EW'])
    ap.add_argument('--min-names', type=int, default=30)
    ap.add_argument('--screen-adv-musd', type=float, default=20.0)
    ap.add_argument('--screen-cost-bp', type=float, default=15.0)
    ap.add_argument('--screen-aum', type=float, default=1e7)
    ap.add_argument('--screen-names', type=int, default=100)
    ap.add_argument('--borrow-bp', type=float, default=0.0, help='annual stock-borrow fee on the short leg, bp')
    args = ap.parse_args()
    fb.MIN_NAMES = args.min_names
    for p in (args.data_dir, args.raw_dir, args.out_dir, args.pipeline, args.spreads):
        if p:
            fb.guard(p)                     # licensed data and results stay outside the public repo
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    panel = fb.Panel(args.data_dir, args.raw_dir)
    d_all = fb.load_events(panel, args.data_dir, args.pipeline, args.llm, args.llm_qwen, None)['pipeline calls']
    d_all = d_all.assign(mcap0=panel.M[d_all.i.to_numpy(), d_all.pos0.to_numpy()])
    filled = {}
    adv, vol, half = inputs(panel, args.data_dir, args.spreads, args.spread, filled)
    if half is not None:
        half = half * args.spread_mult
    models = (['estimated', 'fixed'] if half is not None else ['fixed'])
    print(f'{len(d_all):,} calls; models {models}; filled shares {filled}', flush=True)
    vti = panel.market
    borrow = args.borrow_bp / 1e4 / 252

    i0, p0 = d_all.i.to_numpy(), d_all.pos0.to_numpy()
    adv0 = adv[i0, p0]
    screens = {f'ADV >= ${args.screen_adv_musd:g}M': adv0 >= args.screen_adv_musd * 1e6}
    if half is not None:
        cost0 = 1e4 * (half[i0, p0] + vol[i0, p0] * np.sqrt(args.screen_aum / args.screen_names / adv0))
        screens[f'cost <= {args.screen_cost_bp:g} bp'] = cost0 <= args.screen_cost_bp
    universes = {k: (v, None) for k, v in UNIVERSES.items()}
    universes.update({k: (0.0, m) for k, m in screens.items()})
    rows, daily = [], {}
    for uname, (lo, keep) in universes.items():
        d = d_all[d_all.mcap0 >= lo] if lo > 0 else d_all
        if keep is not None:
            d = d_all[keep]
        uni = universe_index(panel, lo)
        for label, sig in SIGNALS.items():
            need = ['llm_gemini', 'sue'] if sig in ('llm_resid', 'combo') else [sig]
            if any(c not in d or d[c].notna().sum() < 100 for c in need):
                continue
            for hname, hold in HOLDINGS.items():
                for w in args.weights:
                    L = book(panel, positions(d, sig, panel, hold, 'long'), w)
                    Sh = book(panel, positions(d, sig, panel, hold, 'short'), w)
                    E = book(panel, every(d, sig, panel, hold), w)
                    if not L['live'].any():
                        continue
                    base = dict(universe=uname, signal=label, holding=hname, weight=w,
                                events=len(d), names_long=float(np.nanmean(L['names'])),
                                turnover_per_day=float(np.nanmean(np.where(L['live'], np.abs(L['trade']).sum(0) / 2,
                                                                           np.nan))))
                    for model in models:
                        fixed = model == 'fixed'
                        SL, IL, tl, ovL = cost_terms(L, half, vol, adv, panel.M, fixed)
                        SS, IS, ts, _ = cost_terms(Sh, half, vol, adv, panel.M, fixed)
                        for aum in (args.aum if not fixed else [np.nan]):
                            a = 0.0 if fixed else aum
                            cL = SL + args.impact_k * np.sqrt(a) * IL
                            cS = SS + args.impact_k * np.sqrt(a) * IS
                            net = np.where(L['live'], L['gross'] - cL, np.where(cL > 0, -cL, np.nan))
                            row = dict(base, cost_model=model, aum=aum,
                                       cost_bp_per_side=1e4 * cL.sum() / max(tl.sum(), 1e-12))
                            for bname, bench in (('vti', vti), ('universe', uni), ('announcers', E['gross'])):
                                act_g = L['gross'] - bench
                                act_n = net - np.where(L['live'], bench, 0.0)
                                for k, v in summarize(act_n, panel).items():
                                    row[f'net_vs_{bname}_{k}'] = v
                                row[f'gross_vs_{bname}_mean_bp'] = 1e4 * np.nanmean(act_g)
                                live = L['live'] & np.isfinite(act_g)
                                row[f'breakeven_bp_side_vs_{bname}'] = 1e4 * act_g[live].sum() / max(tl.sum(), 1e-12)
                                if not fixed:   # capacity: fund size at which gross active = all trading costs
                                    G, Ssum, Isum = act_g[live].sum(), SL.sum(), args.impact_k * IL.sum()
                                    row[f'capacity_vs_{bname}_musd'] = (((G - Ssum) / Isum) ** 2 / 1e6
                                                                        if G > Ssum and Isum > 0 else 0.0)
                            ls_g = L['gross'] - Sh['gross']
                            ls_n = ls_g - cL - cS - np.where(Sh['live'], borrow, 0.0)
                            for k, v in summarize(np.where(L['live'] & Sh['live'], ls_n, np.nan), panel).items():
                                row[f'long_short_net_{k}'] = v
                            row['long_short_gross_mean_bp'] = 1e4 * np.nanmean(ls_g)
                            if not fixed:
                                row['trades_over_5pct_adv'], row['trades_over_10pct_adv'] = participation(
                                    ovL, np.abs(L['trade']), adv, aum)
                            rows.append(row)
                            if w == 'VWcap':
                                daily[f'{uname} | {label} | {hname} | {model} | {aum:.0e} | net vs universe'] = \
                                    net - np.where(L['live'], uni, 0.0)
                print(f'  {uname} | {label} | {hname}: done', flush=True)

    r = pd.DataFrame(rows)
    r.to_csv(out / 'long_only_costs.csv', index=False)
    pd.DataFrame(daily, index=panel.cal).to_csv(out / 'long_only_costs_daily.csv')
    pd.Series(filled).to_csv(out / 'inputs_filled.csv')
    show = r[r.weight.eq('VWcap') & r.holding.eq('days 1-5')]
    cols = ['universe', 'signal', 'cost_model', 'aum', 'names_long', 'turnover_per_day', 'cost_bp_per_side',
            'gross_vs_universe_mean_bp', 'net_vs_universe_mean_bp', 'net_vs_universe_t', 'capacity_vs_universe_musd',
            'gross_vs_announcers_mean_bp', 'net_vs_announcers_mean_bp', 'net_vs_announcers_t',
            'capacity_vs_announcers_musd', 'trades_over_10pct_adv']
    with pd.option_context('display.width', 300, 'display.max_columns', 40, 'display.max_rows', 300):
        print('\nDays 1-5, capped value weights. bp per day (Newey-West t); capacity in $ millions:')
        print(show[[c for c in cols if c in show]].round(3).to_string(index=False))
    print(f'\nWritten to {out}')


if __name__ == '__main__':
    main()
