"""Where does the LLM help on day 0, over all of 2025? Section 7.6 on the full-year sample.

Section 7.6 splits the LLM's incremental R² by Fama-French 12 industry on Q4 2025 (llm_industry_r2.py). This runs the
same split on every in-sample 2025 call, with Austin's full-year panel and scores, and adds the split by quarter for
the three industries the Q4 conclusions rest on.

In each group the day-0 abnormal return (the pipeline's CRSP `r_abn`), the surprise (`sue`) and the LLM score are
turned into percentile ranks inside that group, and
    R² surprise   rank return on rank surprise
    ΔR²           R²(rank return on surprise and score) minus R²(surprise alone), with a paired 99% bootstrap
                  interval (events resampled with replacement inside the group; none by quarter)
Industry is the panel's SIC on the event date, mapped with signals/ff12.py (section 7.3). Two scoring runs: Qwen3-30B
and Gemini 2.5 Flash-Lite, each on its own summaries. No transcript-timing filter, since day 0 is not traded.

Inputs (licensed WRDS data and scores: keep them outside the repo):
    scores    the pipeline file with the Qwen scores: gvkey, keydevid, event_date, r_abn, sue, prediction, in_sample
    gemini    the Gemini score file: keydevid, prediction, summary_model (rows scored on Gemini's own summaries)
    data_dir  the folder with the full-year prices_clean.parquet (for sic)

Run from the repository root:
    python scripts/llm_industry_r2_2025.py <scores parquet> <gemini scores parquet> <folder with prices_clean> <output folder>
Writes llm_industry_r2_2025.csv (one row per run, industry and quarter).
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / 'src'))
from factor_backtest import guard  # noqa: E402
from llm_industry_r2 import group_r2  # noqa: E402
from llm_based_earnings_surprise_ntam.signals.ff12 import ff12_name  # noqa: E402

KEY_INDUSTRIES = ['BusEq', 'Hlth', 'Money']


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('scores')
    ap.add_argument('gemini')
    ap.add_argument('data_dir')
    ap.add_argument('out_dir')
    ap.add_argument('--resamples', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()
    for p in (args.scores, args.gemini, args.data_dir, args.out_dir):
        guard(p)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    q = pd.read_parquet(args.scores, columns=['keydevid', 'gvkey', 'event_date', 'r_abn', 'sue', 'prediction',
                                              'in_sample'])
    q = q[q.in_sample.fillna(False).astype(bool)].copy()
    q['gvkey'] = pd.to_numeric(q.gvkey)
    q['event_date'] = pd.to_datetime(q.event_date)
    g = pd.read_parquet(args.gemini, columns=['keydevid', 'prediction', 'summary_model'])
    g = g[g.summary_model.str.contains('gemini')].drop_duplicates('keydevid').rename(columns={'prediction': 'gemini'})
    q = q.merge(g[['keydevid', 'gemini']], on='keydevid', how='left')
    px = pd.read_parquet(Path(args.data_dir) / 'prices_clean.parquet', columns=['gvkey', 'datadate', 'sic'])
    px = px.dropna(subset=['sic']).assign(datadate=lambda x: pd.to_datetime(x.datadate))
    px = px.drop_duplicates(['gvkey', 'datadate']).rename(columns={'datadate': 'event_date'})
    q = q.merge(px, on=['gvkey', 'event_date'], how='left')
    q['industry'] = ff12_name(q['sic'])
    q['quarter'] = q.event_date.dt.to_period('Q').astype(str)
    q = q.drop_duplicates(['gvkey', 'event_date']).dropna(subset=['r_abn', 'sue', 'industry'])
    print(f'{len(q):,} in-sample events with an industry; Gemini scores on {q.gemini.notna().sum():,}', flush=True)

    rng = np.random.default_rng(args.seed)
    rows = []
    for spec, col in (('Qwen, own summaries', 'prediction'), ('Gemini, own summaries', 'gemini')):
        d = q.dropna(subset=[col])
        for name, gg in [('ALL', d)] + sorted(d.groupby('industry'), key=lambda t: -len(t[1])):
            rows.append(dict(spec=spec, industry=name, quarter='2025',
                             **group_r2(gg.r_abn.to_numpy(float), gg.sue.to_numpy(float), gg[col].to_numpy(float),
                                        args.resamples, rng)))
        for qt, dq in d.groupby('quarter'):
            for name in ['ALL'] + KEY_INDUSTRIES:
                gg = dq if name == 'ALL' else dq[dq.industry == name]
                if len(gg) >= 50:
                    rows.append(dict(spec=spec, industry=name, quarter=qt,
                                     **group_r2(gg.r_abn.to_numpy(float), gg.sue.to_numpy(float),
                                                gg[col].to_numpy(float), 0, rng)))
    res = pd.DataFrame(rows)
    res.to_csv(out / 'llm_industry_r2_2025.csv', index=False)
    with pd.option_context('display.width', 250, 'display.max_rows', 200):
        print(res.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
