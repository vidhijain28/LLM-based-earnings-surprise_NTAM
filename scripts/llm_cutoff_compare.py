"""Section 8.0: does Gemini 2.5 Flash-Lite look better on calls from its training period?

Gemini's training data runs to 2025-01-31 (OpenRouter `knowledge_cutoff`), so for calls from 2023-2024 it may
have read how the stock moved afterwards. If it remembers, its score should line up with returns better before
the cutoff than after it, and most of all with returns the call itself could not predict (days 21-60).

Sample: the pipeline's estimation sample (`in_sample`) of each year, scored by Gemini on its own summaries
(plain prompt), with CE (`sue`) and the day-0 return. Periods:
    before   2023 Q3 - 2024 Q4   (Q3 2023 only partly scored: the latest calls of the quarter)
    after    2025-02-01 - 2025-12-31
    January 2025 calls are on the cutoff and are left out of both pooled periods (kept in the per-quarter chart,
    and in the `after_incl_jan` rows of the CSV)

Returns, all against VTI (permno 90878), from CRSP daily (`crsp.dsf_v2`, pulled once per year and cached in
data/interim/crsp_daily_cutoff_<year>.parquet):
    day0     r_abn (step 5)
    car3     trading days -1 .. +1
    d1_20    days +1 .. +20      (after the announcement)
    d21_60   days +21 .. +60     (news that came out after the call)
A window that runs past CRSP's last day (2025-12-31) is missing, so late-2025 calls drop out of d1_20 / d21_60.

Measures (ranks are percentile ranks inside each calendar quarter, as in step 6 and section 7.7):
    dR2        R2(return ~ CE + LLM) - R2(return ~ CE), on ranks
    IC         rank correlation of the LLM score with the return
    partial IC the same, with the LLM rank first residualized on the CE and car3 ranks (the part of the score
               the numbers and the announcement reaction do not explain)
    long-short mean return of the top fifth of the score minus the bottom fifth (fifths inside each quarter;
               returns winsorized at 1/99% per window), in %
Intervals: 95% bootstrap, resampling reporting weeks inside each quarter (calls of one week share market moves), and the after-minus-before difference.

Run (from the repo root; needs the yearly datasets built by doit, and WRDS once for CRSP):
    uv run python scripts/llm_cutoff_compare.py out
Writes out/llm_cutoff_compare.csv and docs/cutoff/*.png.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from llm_based_earnings_surprise_ntam.pipeline.config import connect, load_config, path, paths

MODEL = "google/gemini-2.5-flash-lite"
CUTOFF = pd.Timestamp("2025-01-31")
MARKET = 90878
WINDOWS = {"day0": None, "car3": (-1, 1), "d1_20": (1, 20), "d21_60": (21, 60)}
WIN_LABEL = {"day0": "Day 0", "car3": "Days −1 to +1", "d1_20": "Days +1 to +20", "d21_60": "Days +21 to +60"}
RET_SQL = """select permno::bigint as permno, dlycaldt as date, dlyret as ret from crsp.dsf_v2
             where permno = any(%(p)s) and dlycaldt between %(s)s and %(e)s"""

# chart roles (reference palette, light mode): before = slot 1, after = slot 2, benchmark = neutral
BEFORE, AFTER, NEUTRAL = "#257de0", "#f47230", "#b4b4b4"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


# ---------- data ----------

def load_year(year):
    cfg = load_config(start=f"{year}-01-01", end=f"{year}-12-31")
    f = Path(paths(cfg)["final"])
    if not f.exists():
        return None, cfg
    d = pd.read_parquet(f, columns=["transcriptid", "permno", "event_date", "event_quarter", "in_sample",
                                    "r_abn", "sue"])
    d = d[d.in_sample.fillna(False)].drop(columns="in_sample")
    d["event_date"] = pd.to_datetime(d.event_date).astype("datetime64[ns]")
    return d, cfg


def gemini_scores(proc):
    s = pd.read_parquet(proc / "llm_scores.parquet")
    s["variant"] = s["variant"].fillna("plain")
    s["summary_model"] = s["summary_model"].fillna(s["model"])
    s = s[(s.model == MODEL) & (s.source == "summary") & (s.summary_model == MODEL) & (s.variant == "plain")]
    s = s.dropna(subset=["prediction"]).drop_duplicates("transcriptid", keep="last")
    return s[["transcriptid", "prediction"]].rename(columns={"prediction": "llm"})


def crsp(cfg, year, d, refresh):
    """Daily CRSP returns of the year's permnos and VTI, from 15 days before the first call to ~100 after the last."""
    cache = path(cfg, "interim", f"crsp_daily_cutoff_{year}.parquet")
    lo, hi = d.event_date.min() - pd.Timedelta(days=15), d.event_date.max() + pd.Timedelta(days=100)
    permnos = sorted({int(p) for p in d.permno.dropna()} | {MARKET})
    if cache.exists() and not refresh:
        r = pd.read_parquet(cache)
        if set(permnos) <= set(r.permno):
            return r
    db = connect(cfg)
    try:
        r = db.raw_sql(RET_SQL, params={"p": permnos, "s": lo.date(), "e": hi.date()}, date_cols=["date"])
    finally:
        db.close()
    r["date"] = r.date.astype("datetime64[ns]")
    r.to_parquet(cache, index=False)
    print(f"CRSP {year}: {len(r):,} rows, {r.date.min().date()} to {r.date.max().date()} -> {cache.name}")
    return r


def add_cars(d, ret):
    """CAR over each window in trading days relative to the event date; missing if any day is missing."""
    ret = ret.drop_duplicates(["permno", "date"]).astype({"ret": "float64"})
    mkt = ret[ret.permno == MARKET].set_index("date").ret.sort_index()
    wide = ret[ret.permno != MARKET].pivot(index="date", columns="permno", values="ret").reindex(mkt.index)
    abn = wide.sub(mkt, axis=0)
    cum = np.vstack([np.zeros(abn.shape[1]), np.nancumsum(abn.to_numpy(), axis=0)])     # cum[k] = sum of rows < k
    cnt = np.vstack([np.zeros(abn.shape[1]), np.cumsum(abn.notna().to_numpy(), axis=0)])
    cal, col = abn.index, {p: j for j, p in enumerate(abn.columns)}
    pos = cal.searchsorted(d.event_date.to_numpy())
    on_day = (pos < len(cal)) & (cal[np.minimum(pos, len(cal) - 1)] == d.event_date.to_numpy())
    j = np.array([col.get(int(p), -1) if pd.notna(p) else -1 for p in d.permno])
    ok0 = on_day & (j >= 0)
    for name, w in WINDOWS.items():
        if w is None:
            continue
        a, b = pos + w[0], pos + w[1]
        ok = ok0 & (a >= 0) & (b < len(cal))
        out = np.full(len(d), np.nan)
        i = np.flatnonzero(ok)
        s = cum[b[i] + 1, j[i]] - cum[a[i], j[i]]
        full = (cnt[b[i] + 1, j[i]] - cnt[a[i], j[i]]) == (w[1] - w[0] + 1)
        out[i[full]] = s[full]
        d[name] = out
    d["day0"] = d["r_abn"]
    return d


# ---------- measures ----------

def r2(y, X):
    X = np.column_stack([np.ones(len(y))] + X)
    e = y - X @ np.linalg.lstsq(X, y, rcond=None)[0]
    return 1 - e.var() / y.var()


def resid(y, X):
    X = np.column_stack([np.ones(len(y))] + X)
    return y - X @ np.linalg.lstsq(X, y, rcond=None)[0]


def prep(g, win):
    """Ranks inside quarter for one window's sample (events with the return)."""
    g = g.dropna(subset=[win, "sue", "llm", "car3"]).copy()
    lo, hi = g[win].quantile([0.01, 0.99])
    g["w"] = g[win].clip(lo, hi) * 100
    rk = lambda c: g.groupby("q")[c].rank(pct=True).to_numpy()
    g["ry"], g["rce"], g["rllm"], g["rcar"] = rk(win), rk("sue"), rk("llm"), rk("car3")
    g["fifth"] = np.ceil(g["rllm"] * 5).clip(1, 5)
    return g


def measures(g, i=None):
    y, ce, llm, car = (g[c].to_numpy() for c in ("ry", "rce", "rllm", "rcar"))
    w, f = g["w"].to_numpy(), g["fifth"].to_numpy()
    if i is not None:
        y, ce, llm, car, w, f = y[i], ce[i], llm[i], car[i], w[i], f[i]
    part = resid(llm, [ce, car])
    return {"r2_ce": r2(y, [ce]), "dR2": r2(y, [ce, llm]) - r2(y, [ce]),
            "IC": np.corrcoef(llm, y)[0, 1], "partial_IC": np.corrcoef(part, y)[0, 1],
            "long_short": w[f == 5].mean() - w[f == 1].mean()}


def boot_idx(g, rng):
    """Resample whole reporting weeks inside each quarter: calls of the same week share market moves, so
    resampling single calls would make the intervals too narrow (most of all for the d1_20 / d21_60 windows)."""
    if "_weeks" not in g.attrs:
        wk = g.event_date.dt.to_period("W").astype(str).to_numpy()
        pos = np.arange(len(g))
        g.attrs["_weeks"] = [[pos[(g.q.to_numpy() == q) & (wk == w)] for w in np.unique(wk[g.q.to_numpy() == q])]
                             for q in np.unique(g.q)]
    out = []
    for weeks in g.attrs["_weeks"]:
        out += [weeks[k] for k in rng.integers(0, len(weeks), len(weeks))]
    return np.concatenate(out)


def compare(d, win, resamples, rng):
    """Pooled before / after (and after incl. January) with 95% intervals, plus the after-minus-before gap."""
    rows, draws = [], {}
    for period in ("before", "after", "after_incl_jan"):
        sel = d.period.eq("before") if period == "before" else (
            d.period.eq("after") | (d.period.eq("january") if period == "after_incl_jan" else False))
        g = prep(d[sel], win)
        point = measures(g)
        bs = pd.DataFrame([measures(g, boot_idx(g, rng)) for _ in range(resamples)])
        draws[period] = bs
        for k, v in point.items():
            lo, hi = bs[k].quantile([0.025, 0.975])
            rows.append(dict(window=win, group=period, measure=k, value=v, lo=lo, hi=hi, n=len(g)))
    gap = draws["after"] - draws["before"]
    for k in gap:
        v = next(r["value"] for r in rows if r["group"] == "after" and r["measure"] == k) - \
            next(r["value"] for r in rows if r["group"] == "before" and r["measure"] == k)
        lo, hi = gap[k].quantile([0.025, 0.975])
        rows.append(dict(window=win, group="after_minus_before", measure=k, value=v, lo=lo, hi=hi, n=np.nan))
    return rows


def by_quarter(d, resamples, rng):
    rows = []
    for q, g0 in d.groupby("q"):
        for win in ("day0", "d1_20", "d21_60"):
            g = prep(g0, win)
            if len(g) < 300:
                continue
            point = measures(g)
            bs = pd.DataFrame([measures(g, boot_idx(g, rng)) for _ in range(resamples)])
            for k in ("r2_ce", "dR2", "IC", "long_short"):
                lo, hi = bs[k].quantile([0.025, 0.975])
                rows.append(dict(window=win, group=q, measure=k, value=point[k], lo=lo, hi=hi, n=len(g)))
    return rows


# ---------- charts ----------

def style(plt):
    plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10, "axes.edgecolor": GRID,
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "axes.grid.axis": "y", "grid.color": GRID, "grid.linewidth": 0.8,
                         "axes.axisbelow": True, "legend.frameon": False})


def chart_quarters(res, out, plt):
    q = res[(res.window == "day0") & res.measure.isin(["r2_ce", "dR2"])]
    quarters = sorted(q.group.unique())
    x = np.arange(len(quarters))
    fig, ax = plt.subplots(figsize=(9.5, 4.2), dpi=150)
    ce = q[q.measure == "r2_ce"].set_index("group").reindex(quarters)
    dr = q[q.measure == "dR2"].set_index("group").reindex(quarters)
    colors = [BEFORE if qq < "2025Q1" else AFTER for qq in quarters]
    ax.bar(x - 0.19, ce.value, 0.36, color=NEUTRAL, edgecolor="white", linewidth=1.5, label="R² of CE alone")
    ax.bar(x + 0.19, dr.value, 0.36, color=colors, edgecolor="white", linewidth=1.5)
    ax.errorbar(x + 0.19, dr.value, yerr=[dr.value - dr.lo, dr.hi - dr.value], fmt="none", ecolor=INK2,
                elinewidth=1, capsize=2.5)
    for xi, v in zip(x, dr.value):
        ax.text(xi + 0.19 + 0.03, 0.003, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, color="white")
    cut = quarters.index("2025Q1") - 0.5
    ax.axvline(cut, color=INK2, lw=1, ls="--")
    ax.text(cut + 0.06, ax.get_ylim()[1] * 0.97, "training cutoff\n(2025-01-31, inside Q1)", fontsize=8,
            color=INK2, va="top")
    ax.set_xticks(x, [f"{qq[:4]} {qq[4:]}" + ("*" if qq == "2023Q3" else "") for qq in quarters])
    ax.set_ylabel("R² (ranks within quarter)")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=NEUTRAL, label="R² of CE alone (benchmark)"),
                       Patch(color=BEFORE, label="LLM's added R² — training period"),
                       Patch(color=AFTER, label="LLM's added R² — after cutoff")],
              loc="upper left", fontsize=8.5, ncol=3, bbox_to_anchor=(0, 1.13))
    ax.set_title("Day-0 return: what Gemini adds to CE, by quarter (95% intervals)", loc="left",
                 fontsize=11.5, color=INK, pad=30)
    fig.text(0.01, 0.005, "* Q3 2023 is partly scored (latest 1,372 calls).", fontsize=7.5, color=INK2)
    fig.tight_layout()
    fig.savefig(out / "cutoff_by_quarter.png", facecolor="white")
    plt.close(fig)


def chart_pooled(res, out, plt):
    panels = [("dR2", "Added R² over CE", ["day0", "car3"], "{:.3f}"),
              ("IC", "Rank correlation with the return", list(WINDOWS), "{:.3f}"),
              ("partial_IC", "…with CE and the day −1…+1 reaction removed", ["d1_20", "d21_60"], "{:.3f}"),
              ("long_short", "Top minus bottom fifth of the score (%)", list(WINDOWS), "{:.2f}")]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.4), dpi=150)
    for ax, (m, title, wins, fmt) in zip(axes.flat, panels):
        x = np.arange(len(wins))
        for k, (grp, col, lab) in enumerate([("before", BEFORE, "Training period (2023 Q3 – 2024 Q4)"),
                                             ("after", AFTER, "After cutoff (Feb – Dec 2025)")]):
            r = res[(res.group == grp) & (res.measure == m)].set_index("window").reindex(wins)
            xs = x + (k - 0.5) * 0.38
            ax.bar(xs, r.value, 0.36, color=col, edgecolor="white", linewidth=1.5, label=lab)
            ax.errorbar(xs, r.value, yerr=[r.value - r.lo, r.hi - r.value], fmt="none", ecolor=INK2,
                        elinewidth=1, capsize=2.5)
            for xi, v, hi, lo in zip(xs, r.value, r.hi, r.lo):
                ax.text(xi, (hi if v >= 0 else lo) + (0.004 if m != "long_short" else 0.05) * (1 if v >= 0 else -1),
                        fmt.format(v), ha="center", va="bottom" if v >= 0 else "top", fontsize=7.5, color=INK2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xticks(x, [WIN_LABEL[w] for w in wins])
        ax.set_title(title, loc="left", fontsize=10.5, color=INK)
        ax.margins(y=0.15)
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.suptitle("Gemini 2.5 Flash-Lite before vs. after its training cutoff (95% intervals)", x=0.01, y=0.99,
                 ha="left", fontsize=12.5, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.legend(h, l, loc="upper left", ncol=2, fontsize=9, bbox_to_anchor=(0.01, 0.96))
    fig.savefig(out / "cutoff_before_after.png", facecolor="white")
    plt.close(fig)


def chart_drift_quarters(res, out, plt):
    """IC of the score with the after-announcement windows, by quarter: how noisy one quarter is."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9), dpi=150, sharey=True)
    for ax, win in zip(axes, ("d1_20", "d21_60")):
        r = res[(res.window == win) & (res.measure == "IC")].sort_values("group")
        x = np.arange(len(r))
        cols = [BEFORE if g < "2025Q1" else AFTER for g in r.group]
        ax.bar(x, r.value, 0.6, color=cols, edgecolor="white", linewidth=1.5)
        ax.errorbar(x, r.value, yerr=[r.value - r.lo, r.hi - r.value], fmt="none", ecolor=INK2, elinewidth=1,
                    capsize=2.5)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.axvline(list(r.group).index("2025Q1") - 0.5, color=INK2, lw=1, ls="--")
        ax.set_xticks(x, [f"{g[2:4]} {g[4:]}" for g in r.group], fontsize=8.5)
        ax.set_title(f"{WIN_LABEL[win]}", loc="left", fontsize=10.5, color=INK)
    axes[0].set_ylabel("Rank correlation, score vs. return")
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(color=BEFORE, label="Training period"), Patch(color=AFTER, label="After cutoff")],
               loc="upper right", ncol=2, fontsize=9, bbox_to_anchor=(0.99, 0.99))
    fig.suptitle("After-announcement returns: Gemini's correlation by quarter (95% intervals)", x=0.01, y=0.99,
                 ha="left", fontsize=12, color=INK)
    fig.text(0.01, 0.005, "Days +21 to +60 of Q4 2025 run past CRSP's last day (2025-12-31) and are left out.",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(out / "cutoff_drift_by_quarter.png", facecolor="white")
    plt.close(fig)


def chart_scores(d, out, plt):
    # Gemini answers on a 0.05 grid and uses about a dozen values: one pair of bars per value used
    fig, ax = plt.subplots(figsize=(9, 3.8), dpi=150)
    val = (d.llm * 20).round() / 20
    share = pd.crosstab(val, d.period, normalize="columns")[["before", "after"]] * 100
    share = share[share.max(axis=1) >= 0.5]
    x = np.arange(len(share))
    for k, (grp, col, lab) in enumerate([("before", BEFORE, "Training period"), ("after", AFTER, "After cutoff")]):
        p = d.loc[d.period == grp, "llm"]
        ax.bar(x + (k - 0.5) * 0.38, share[grp], 0.36, color=col, edgecolor="white", linewidth=1.5,
               label=f"{lab}: mean {p.mean():.2f}, {100 * (p > 0.5).mean():.0f}% above 0.5")
    ax.axvline(np.searchsorted(share.index.to_numpy(), 0.5) - 0.5, color=INK2, lw=0.8, ls="--")
    ax.set_xticks(x, [f"{v:.2f}" for v in share.index])
    ax.set_xlabel("Gemini prediction (0 = worst reaction, 1 = best; values used by at least 0.5% of calls)")
    ax.set_ylabel("% of calls")
    ax.legend(loc="upper left", fontsize=8.5)
    ax.set_title("How Gemini scores calls, before vs. after its cutoff", loc="left", fontsize=11.5, color=INK)
    fig.tight_layout()
    fig.savefig(out / "cutoff_scores.png", facecolor="white")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out_dir")
    ap.add_argument("--charts", default="docs/cutoff")
    ap.add_argument("--years", type=int, nargs="+", default=[2023, 2024, 2025])
    ap.add_argument("--resamples", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--refresh", action="store_true", help="pull CRSP again even if cached")
    args = ap.parse_args()
    out, charts = Path(args.out_dir), Path(args.charts)
    out.mkdir(parents=True, exist_ok=True)
    charts.mkdir(parents=True, exist_ok=True)

    parts, rets, proc = [], [], None
    for y in args.years:
        d, cfg = load_year(y)
        if d is None:
            print(f"{y}: no dataset, skipped")
            continue
        proc = Path(paths(cfg)["final"]).parent
        parts.append(d)
        rets.append(crsp(cfg, y, d, args.refresh))
    d = pd.concat(parts).drop_duplicates("transcriptid")
    d = d.merge(gemini_scores(proc), on="transcriptid").dropna(subset=["llm", "sue", "r_abn"])
    d = add_cars(d.reset_index(drop=True), pd.concat(rets))
    d["q"] = d.event_quarter.astype(str)
    d["period"] = np.where(d.event_date < "2025-01-01", "before",
                           np.where(d.event_date <= CUTOFF, "january", "after"))
    print(f"{len(d):,} Gemini-scored calls: " + ", ".join(f"{k} {v:,}" for k, v in d.period.value_counts().items()))
    print("events with each window: " + ", ".join(f"{w} {d[w].notna().sum():,}" for w in WINDOWS))

    rng = np.random.default_rng(args.seed)
    rows = [r for w in WINDOWS for r in compare(d, w, args.resamples, rng)]
    qrows = by_quarter(d, args.resamples, rng)
    res = pd.DataFrame(rows)
    pd.concat([res.assign(level="pooled"), pd.DataFrame(qrows).assign(level="quarter")]).to_csv(
        out / "llm_cutoff_compare.csv", index=False)

    pd.set_option("display.width", 160)
    show = res[res.group.isin(["before", "after", "after_minus_before"])].copy()
    show["cell"] = show.apply(lambda r: f"{r.value:+.3f} [{r.lo:+.3f}, {r.hi:+.3f}]", axis=1)
    print(show.pivot_table(index=["measure", "window"], columns="group", values="cell", aggfunc="first")
          [["before", "after", "after_minus_before"]].to_string())
    s = d.groupby("period").llm.agg(["count", "mean", "std", lambda x: (x > 0.5).mean()])
    print("\nscores by period (count, mean, sd, share > 0.5):\n", s.round(3).to_string())

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style(plt)
    chart_quarters(pd.DataFrame(qrows), charts, plt)
    chart_pooled(res, charts, plt)
    chart_scores(d, charts, plt)
    chart_drift_quarters(pd.DataFrame(qrows), charts, plt)
    print(f"\n-> {out / 'llm_cutoff_compare.csv'}, {charts}/cutoff_*.png")


if __name__ == "__main__":
    main()
