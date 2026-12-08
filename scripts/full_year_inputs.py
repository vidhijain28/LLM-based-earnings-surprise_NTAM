"""Inputs to rerun the factor backtest, the decay analysis and the open-entry test on every 2025 call, not only Q4.

Austin's full-2025 panel (scripts/build_price_panel.py) already has the prices, VTI's returns and the calls
(events_baseline: gvkey, iid, event_date, CE as surprise_pct, I/B/E/S ticker and date, keydevid, transcriptid).
Three things are missing, and `pull` gets them from WRDS in one connection (one Duo push):

  1. when each call's transcript was created (CIQ), so a call is used only if its transcript existed by the day-0
     close, as the pipeline's `transcript_by_event_close` does, or by 9:00 New York time for the open-entry test;
  2. Compustat daily prices for 12-1 momentum, every month from 2023-12 to 2025-11 in one go (the files and log that
     `factor_backtest.py pull` writes), plus each security's deletion date and reason (Shumway delistings);
  3. Compustat's daily open and close for the calls' companies and VTI (the file `open_entry.py pull` writes).

`build` then writes the calls file that factor_backtest.py and open_entry.py read as --pipeline, and the
announcement dates that `factor_backtest.py decay` reads as --ibes (each call expires at its company's next
announcement). From the repo root (the data are licensed, so the folders stay outside the repo):

    uv run python scripts/full_year_inputs.py pull ../data/processed_2025 ../data/raw/factor_inputs_2025 \
        ../data/raw/open_prices_2025
    uv run python scripts/full_year_inputs.py build ../data/processed_2025 ../data/raw/factor_inputs_2025
"""
import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from factor_backtest import SECD_COLS, french_daily, FF_URLS, guard
from open_entry import CUTOFF_HOUR, VTI

CREATED_SQL = """
    select transcriptid::bigint as transcriptid,
           transcriptcreationdate_utc + coalesce(transcriptcreationtime_utc, '00:00'::time) as created_utc
    from ciq_transcripts.wrds_transcript_detail
    where transcriptid = any(%(ids)s)
"""


def now():
    return datetime.now().isoformat(timespec='seconds')


def pull(args):
    data, raw, opn = Path(args.data_dir), Path(args.raw_dir), Path(args.open_dir)
    for p in (raw, opn):
        guard(p)
        p.mkdir(parents=True, exist_ok=True)
    ev = pd.read_parquet(data / 'events_baseline.parquet', columns=['gvkey', 'event_date', 'transcriptid'])
    ev['event_date'] = pd.to_datetime(ev.event_date).astype('datetime64[ns]')
    log_f = raw / 'pull_log.json'
    log = json.loads(log_f.read_text()) if log_f.exists() else {}

    # Fama-French daily factors: public; reuse the earlier download if it reaches the end of the panel
    ff_f = raw / 'ff_daily.csv'
    old = Path(args.ff_from) / 'ff_daily.csv' if args.ff_from else None
    if not ff_f.exists():
        if old is not None and old.exists():
            shutil.copy2(old, ff_f)
            log['ff_daily'] = {'copied_from': str(old.resolve()), 'copied_at': now()}
        else:
            ff = french_daily(FF_URLS['ff5']).join(french_daily(FF_URLS['mom']), how='inner').rename(
                columns={'mom': 'umd'})
            ff.index.name = 'date'
            ff.to_csv(ff_f)
            log['ff_daily'] = {'pulled_at': now(), 'rows': len(ff), 'source': FF_URLS}
        log_f.write_text(json.dumps(log, indent=2, default=str))

    from llm_based_earnings_surprise_ntam.pipeline.config import connect, load_config
    print(f'{len(ev):,} calls; connecting to WRDS (approve the Duo push)...', flush=True)
    db = connect(load_config())

    # 1. transcript creation times (small, so first)
    created_f = raw / 'ciq_transcript_created.parquet'
    if not created_f.exists():
        ids = sorted({int(x) for x in ev.transcriptid.dropna()})
        parts = [db.raw_sql(CREATED_SQL, params={'ids': ids[i:i + 5000]}, date_cols=['created_utc'])
                 for i in range(0, len(ids), 5000)]
        t = pd.concat(parts, ignore_index=True)
        t.to_parquet(created_f, index=False)
        log['ciq_transcript_created'] = {'pulled_at': now(), 'transcripts': len(ids), 'rows': len(t),
                                         'missing_time': float(t.created_utc.isna().mean())}
        log_f.write_text(json.dumps(log, indent=2, default=str))
        print(f'CIQ creation times: {len(t):,} of {len(ids):,} transcripts', flush=True)

    # 3. open and close around the calls (before the long momentum pull, so a dropped connection loses less)
    open_f = opn / 'comp_secd_open.parquet'
    if not open_f.exists():
        lo = (ev.event_date.min() - pd.Timedelta(days=7)).date()
        hi = (ev.event_date.max() + pd.Timedelta(days=7)).date()
        gv = sorted({f'{int(g):06d}' for g in pd.to_numeric(ev.gvkey)} | {VTI.split('|')[0]})
        df = db.raw_sql("select gvkey, iid, datadate, curcdd, prcod, prccd from comp.secd "
                        f"where datadate between '{lo}' and '{hi}' and gvkey in ({', '.join(repr(g) for g in gv)})")
        df.to_parquet(open_f, index=False)
        (opn / 'pull_log.json').write_text(json.dumps({'comp_secd_open': {
            'pulled_at': now(), 'rows': len(df), 'first': str(lo), 'last': str(hi), 'companies': len(gv),
            'open_missing_share': float(df.prcod.isna().mean())}}, indent=2))
        print(f'comp.secd open/close: {len(df):,} rows, {lo} to {hi}', flush=True)

    # 2. deletions, then every momentum month in one go
    if not (raw / 'comp_deletions.parquet').exists():
        sec = db.raw_sql('select gvkey, iid, dldtei, dlrsni, secstat, exchg from comp.security')
        co = db.raw_sql('select gvkey, dldte, dlrsn from comp.company')
        sec.merge(co, on='gvkey', how='left').to_parquet(raw / 'comp_deletions.parquet', index=False)
        log['comp_deletions'] = {'pulled_at': now(), 'rows': len(sec)}
        log_f.write_text(json.dumps(log, indent=2, default=str))
        print(f'deletions: {len(sec):,} securities', flush=True)
    for m in pd.period_range(args.start, args.end, freq='M'):
        f = raw / f'comp_secd_{m}.parquet'
        if f.exists():
            continue
        df = db.raw_sql(f"select {', '.join(SECD_COLS)} from comp.secd "
                        f"where datadate between '{m.start_time.date()}' and '{m.end_time.date()}'")
        df.to_parquet(f, index=False)
        log.setdefault('comp_secd', {})[str(m)] = {'pulled_at': now(), 'rows': len(df)}
        log_f.write_text(json.dumps(log, indent=2, default=str))
        print(f'comp.secd {m}: {len(df):,} rows', flush=True)
    db.close()
    print('done')


def build(args):
    data, raw = Path(args.data_dir), Path(args.raw_dir)
    ev = pd.read_parquet(data / 'events_baseline.parquet')
    ev['event_date'] = pd.to_datetime(ev.event_date).astype('datetime64[ns]')
    t = pd.read_parquet(raw / 'ciq_transcript_created.parquet')
    # a few transcripts have more than one detail row: take the earliest time, as the pipeline's point-in-time rule
    t = t.groupby('transcriptid', as_index=False).created_utc.min()
    ev = ev.merge(t, on='transcriptid', how='left')
    # the pipeline's rule (pipeline/merge.py): was the transcript out by 16:00 New York time on the event date?
    close_utc = (ev.event_date + pd.Timedelta(hours=16)).dt.tz_localize(
        'America/New_York', nonexistent='NaT', ambiguous='NaT').dt.tz_convert(None)
    ev['transcript_by_event_close'] = (ev.created_utc <= close_utc).astype('boolean').mask(ev.event_date.isna())
    # in_sample as in pipeline/sample.py: a CE and a day-0 return (the panel's, standing in for CRSP's)
    px = pd.read_parquet(data / 'prices_clean.parquet', columns=['gvkey', 'iid', 'datadate', 'ret'])
    px['datadate'] = pd.to_datetime(px.datadate).astype('datetime64[ns]')
    day0 = ev.merge(px.rename(columns={'datadate': 'event_date'}), on=['gvkey', 'iid', 'event_date'], how='left')
    ev['in_sample'] = ev.surprise_pct.notna().to_numpy() & day0.ret.notna().to_numpy()
    out = ev.rename(columns={'surprise_pct': 'sue', 'ibes_ticker': 'ticker', 'announce_date': 'anndats'})[
        ['keydevid', 'transcriptid', 'gvkey', 'event_date', 'sue', 'in_sample', 'transcript_by_event_close',
         'ticker', 'anndats', 'created_utc']]
    f = data / 'pipeline_calls_2025.parquet'
    out.to_parquet(f, index=False)
    # announcement dates for the decay step's expiry (a call is held until the day before its company's next
    # announcement): every call here, plus the I/B/E/S file's dates, which run from late 2025 to mid-2026
    ann = ev[['ibes_ticker', 'announce_date']].set_axis(['TICKER', 'ANNDATS_ACT'], axis=1)
    if args.ibes and Path(args.ibes).exists():
        later = pd.read_csv(args.ibes, usecols=['TICKER', 'FISCALP', 'ANNDATS_ACT'], low_memory=False)
        ann = pd.concat([ann, later.loc[later.FISCALP.eq('QTR'), ['TICKER', 'ANNDATS_ACT']]])
    ann['ANNDATS_ACT'] = pd.to_datetime(ann.ANNDATS_ACT, errors='coerce')
    ann = ann.dropna().drop_duplicates().assign(FISCALP='QTR')
    ann.to_csv(data / 'announcement_dates.csv', index=False)
    print(f'announcement dates: {len(ann):,} for {ann.TICKER.nunique():,} tickers, '
          f'{ann.ANNDATS_ACT.min().date()} to {ann.ANNDATS_ACT.max().date()}')
    cut9 = (out.event_date + pd.Timedelta(hours=CUTOFF_HOUR)).dt.tz_localize(
        'America/New_York', nonexistent='NaT', ambiguous='NaT').dt.tz_convert(None)
    q = out.assign(quarter=out.event_date.dt.to_period('Q'), by_open=out.created_utc <= cut9)
    print(q.groupby('quarter').agg(calls=('keydevid', 'size'), in_sample=('in_sample', 'sum'),
                                   by_close=('transcript_by_event_close', 'sum'), by_open=('by_open', 'sum'),
                                   no_time=('created_utc', lambda x: int(x.isna().sum()))).to_string())
    print(f'wrote {f}')


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('pull')
    p.add_argument('data_dir', help="Austin's full-2025 panel folder (events_baseline, prices_clean, market_ret)")
    p.add_argument('raw_dir', help='folder for the factor inputs (momentum months, deletions, Fama-French, CIQ times)')
    p.add_argument('open_dir', help='folder for the open and close prices')
    p.add_argument('--start', default='2023-12', help='first momentum month (default 2023-12: events from Dec 2024)')
    p.add_argument('--end', default='2025-11', help='last momentum month (default 2025-11)')
    p.add_argument('--ff-from', default=str(Path(__file__).resolve().parents[2] / 'data' / 'raw' / 'factor_inputs'),
                   help='copy ff_daily.csv from this folder instead of downloading it again')
    b = sub.add_parser('build')
    b.add_argument('data_dir')
    b.add_argument('raw_dir')
    b.add_argument('--ibes', default=str(Path(__file__).resolve().parents[2] / 'data' / 'raw' / 'ibes_summary_stats_raw.csv'),
                   help='the I/B/E/S summary pull, for announcement dates after the last call')
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding='utf-8')
    {'pull': pull, 'build': build}[args.cmd](args)


if __name__ == '__main__':
    main()
