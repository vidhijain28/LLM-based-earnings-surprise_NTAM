# Data pipeline: CIQ earnings-call transcripts + I/B/E/S earnings surprise

The pipeline builds the dataset the LLM work starts from: **one row per earnings call**, with the transcript text as it was available at the time, matched to its I/B/E/S earnings announcement (actual EPS, the analyst consensus before the release, the earnings surprise / SUE, and the trading day the market reacts on).

It runs on WRDS through [doit](https://pydoit.org). The tasks are in `dodo.py`, the code is in `src/llm_based_earnings_surprise_ntam/pipeline/`, and the settings are in `config.yaml`. The data checks behind each decision are in `notebooks/ibes_transcripts_link_eda.ipynb` (HTML version: `docs/ibes_transcripts_link_eda.html`).

---

## 1. How to run it

**One-time setup**
1. You need a WRDS account with access to Capital IQ Transcripts, I/B/E/S, Compustat and CRSP. Save your credentials in a `.pgpass` file; the first `wrds.Connection()` in Python offers to create it.
2. Install the environment from the repo root: `uv sync`

**Run**
```bash
uv run doit                                      # everything, using config.yaml (default: Q4 2025, US firms)
uv run doit start=2024-01-01 end=2024-12-31      # choose the call-date period (inclusive)
uv run doit universe=global                      # all countries instead of US only
uv run doit config=my_config.yaml                # use a different config file
```
`start`, `end` and `universe` on the command line override `config.yaml`. To change anything else, edit `config.yaml` (each option is commented there).

**Useful commands**
```bash
uv run doit list                       # list the tasks
uv run doit info merge                 # explain why a task would (or would not) rerun
uv run doit forget transcripts:2025-12 # re-pull a month that was still incomplete when first pulled
uv run doit clean                      # delete the outputs of the current period
```
The run is incremental. Each task reruns only when its inputs or its part of the config change. Monthly transcript pulls are cached in `data/raw` and reused when you change the period. One quarter of US calls takes about 30 seconds.

**Outputs** (in `data/`, which is not tracked by git)

| File | Contents |
|---|---|
| `processed/earnings_calls_ibes_<start>_<end>_<universe>.parquet` | **The final dataset** (one row per call) |
| `processed/..._report.json` | Match statistics for the run, plus the config used |
| `interim/calls_*.parquet`, `interim/transcript_text_*.parquet` | Cleaned transcript metadata and text |
| `interim/ibes_announcements_*.parquet` | IBES announcements with actual EPS and consensus |
| `interim/ibes_links_*.parquet` | Candidate IBES tickers for each call |
| `interim/matched_*.parquet` | Calls matched to IBES, with event date (before SUE) |
| `interim/prices_*.parquet` | Close on the trading day before each event date |
| `raw/ciq_transcripts_<universe>_<rule>_<YYYY-MM>.parquet` | Monthly WRDS pulls (cache) |

Read the final file with `pd.read_parquet(path)`. Filter on `matched` and/or `sue.notna()` for the estimation sample.

---

## 2. The process

```
  CIQ transcripts (WRDS)           I/B/E/S (WRDS)                   Link tables (WRDS)
          |                              |                                 |
  transcripts:YYYY-MM              ibes                             links
  earnings calls, one version      announcements, actual EPS,       CIQ company -> candidate
  per call, full text              pre-release consensus            IBES tickers (4 routes)
          |                              |                                 |
  transcripts_clean                      |                                 |
  period, length, duplicates             |                                 |
          \______________________________|_________________________________/
                                         |
                                       merge
                          match call <-> announcement, event date
                                         |
                                      prices
                        close on the trading day before the event date
                                         |
                                       final
                          SUE, within-quarter ranks, transcript text
                                         |
                         earnings_calls_ibes_<period>.parquet
```

### Step 1. Transcripts (`transcripts:YYYY-MM`, `transcripts_clean`)

**Source:** S&P Capital IQ Transcripts on WRDS (`ciq_transcripts`).

| Decision | What we do | Why |
|---|---|---|
| Which events | **Earnings calls only** (CIQ event type 48) | Other event types (M&A calls, investor days, conferences) are out of scope. |
| Which countries | `universe: us` keeps US-headquartered companies (CIQ company country). `global` keeps all. | The paper's sample is US. Outside the US, coverage of the surprise is much thinner. |
| Which version of the transcript | **Point-in-time (`version_rule: pit`): the first version created** for each call | A call has 2-4 versions (Preliminary, then Final edits, sometimes weeks later). A backtest must use the text that existed at the time. In Q4 2025 the chosen version appeared a median of about 1.3 hours after the call, and 98% within a day. `version_rule: final` picks the cleanest late version instead. |
| Text | Full text plus separate **prepared remarks** and **Q&A** sections. Each speaker turn is prefixed with name and role ("Jane Doe (Executive): ...") | The paper uses the full transcript. The sections allow separate prompts or features. |
| Period | Keep calls with call date in `[start, end]` | Set in config / on the command line. |
| Short transcripts | **Drop** if under 500 words (`min_words`) | Empty or truncated text. |
| Duplicate events | **Drop**: when CIQ lists the same company and date under two event IDs, keep the longer transcript | About 1% of calls are duplicated in CIQ. |
| Late transcripts | **Kept** by default. `max_lag_days: N` drops calls whose chosen version appeared more than N days after the call. | Old history was often backfilled years later. Whether to drop it depends on the backtest. |

### Step 2. I/B/E/S (`ibes`)

**Source:** I/B/E/S on WRDS: the US file, plus the international file for `global`. All tables are the **unadjusted** versions (`actu_`, `statsumu_`, `detu_`, `stopu_`), so actual and consensus are on the same per-share basis on the announcement date. Split-adjusted values are rounded and distort small surprises.

The defaults follow Koijen & Levy: the **mean** consensus **right before the release**, scaled by the **price just before the announcement**.

| Decision | What we do | Why |
|---|---|---|
| Unit of observation | One row per **announcement** (IBES ticker x announcement date) | A release can carry several actuals: a Q4 release also reports the annual figure. |
| Which actual | **Quarterly** EPS if present, else semi-annual, else annual | The consensus and SUE are quarterly. Semi-annual reporters (mostly Europe and Asia) are kept, but get no SUE. |
| Measure | IBES "street" EPS | It is on the same basis analysts forecast, so actual and consensus are comparable (not GAAP). |
| Consensus | Default `detail`: built from **individual analyst estimates** for the quarter. For each analyst, take the latest estimate that was (1) **made before the release** (an earlier day, or the release day before the release time), (2) **made or last confirmed within 90 days** (`detail_window_days`), and (3) **not stopped** by the broker before the release. Then take the mean (`consensus_stat`). Option `summary`: the last monthly IBES consensus snapshot before the release day. | The paper uses the consensus right before the release. The monthly snapshot is a median of about 20 days old and misses late revisions; in Q4 2025, using it instead changes beat/miss for about 9.5% of events. The detail rule drops estimates nobody has confirmed for 90+ days, which the monthly snapshot keeps, so it covers slightly fewer events (mostly 1-2-analyst firms). |
| Consensus currency | Dropped if the estimates are in a different currency than the actual | Not comparable. |

### Step 3. Linking companies (`links`)

CIQ has no IBES identifier, so each call gets **candidate IBES tickers** from four routes, each checked as of the call date:

| Route | Path | Mainly finds |
|---|---|---|
| CUSIP | CIQ CUSIP (first 8 characters) to IBES CUSIP | US and Canada (finds about 98% of US calls) |
| CCM | CIQ, then Compustat gvkey, then CRSP permno, then the WRDS IBES-CRSP link | US-listed stocks |
| Compustat `ibtic` | gvkey to Compustat's IBES ticker field | US and non-US |
| SEDOL (`global` only) | gvkey to Compustat SEDOL, matched to the IBES international identifier | Non-US |

When two routes both find a ticker, they agree 94-98% of the time. About 99% of calls get at least one candidate. The announcement date decides which candidate is correct (Step 4).

### Step 4. Matching, price and final dataset (`merge`, `prices`, `final`)

| Decision | What we do | Why |
|---|---|---|
| Match window | Accept an announcement if **call date minus announcement date is between -1 and +3 days** | 70% of calls are on the announcement day and 25% the next day (release after the close, call the next morning). The -1 / +2 / +3 days absorb time-zone differences. |
| Several candidates | Prefer: closest date (day-after over day-before), then the IBES record for the company's home market (home listing over a US ADR, or the reverse for US firms), then the strongest route | 0.4% of US matches have a tie; about 10% globally (ADRs). |
| One call per announcement | If two calls match the same announcement, keep the closer one, then the longer transcript | Leftover CIQ duplicates. |
| Unmatched calls | **Kept**, with `matched = False` and empty IBES fields | Lets you see coverage, and keeps the text for uses that do not need IBES. |
| Event date | The **release day if released by 16:00 ET on a trading day, otherwise the next trading day** (NYSE calendar). US companies only. | The paper's rule. This is the day of the return you would explain. It equals the call date only about 64% of the time. |
| Price | **Close on the trading day before the event date** (the t-1 close), from Compustat daily prices (`comp.secd`), primary US share line, unadjusted. If unavailable, fall back to the last IBES price snapshot. `price_source` records which was used. `ibes.price_source: ibes` uses the IBES price throughout. | The paper scales by the price just before the announcement. For a release after the close this is that day's close; for a pre-market release, the previous day's close. In Q4 2025, 99.8% of SUEs use the t-1 close. |
| SUE | `(actual - consensus) / price` | The paper's surprise; the baseline the LLM signal must beat. |
| SUE left missing | No consensus, price below $1 (`min_price`), or the price is in a different currency than the actual | Penny-stock prices make SUE explode. |
| Transcript availability | `transcript_by_event_close`: was the chosen version created by 16:00 ET on the event date? | 90% are. Filter on it if the text must be available by the close. |
| SUE rank | `sue_pct`: percentile of SUE within the event quarter | The paper ranks surprises within the quarter. |

---

## 3. What the data looks like (Q4 2025, US, default config)

**Flow of calls**

| Stage | Calls |
|---|---|
| US earnings calls in CIQ, Oct-Dec 2025 (one version each) | 3,009 |
| after dropping transcripts < 500 words | 3,008 |
| after dropping duplicate CIQ events | 2,998 |
| after keeping one call per IBES announcement | **2,995** (final rows) |
| matched to an IBES announcement | 2,864 (95.6%) |
| with a SUE | 2,602 (86.9%) |

**Why some rows have no SUE:** 131 calls have no IBES announcement in the window. Among matched calls, the gaps overlap, so the counts don't add up: 210 have no consensus (no analyst estimate made or confirmed in the 90 days before the release), 107 have no reported actual, 73 have a price below $1, and 2 have no price.

**Typical values:** a transcript has a median of 6.3k words. A consensus has a median of 5 analysts, and the most recent estimate in it was made a median of 24 days before the release (older estimates count if they were confirmed since). The chosen transcript appeared a median of about 1.3 hours after the call, and 98% within a day. The event date is the call date 64% of the time and the next trading day 35% of the time.

**Columns of the final file (57)**

| Group | Columns |
|---|---|
| Call identifiers | `keydevid` (CIQ event), `transcriptid` (chosen version), `companyid`, `gvkey` (Compustat), `companyname`, `headline`, `country` |
| Call timing | `call_date`, `call_time_utc`, `call_datetime_utc` |
| Transcript version | `presentation_type` (Preliminary / Final), `collection_type`, `created_utc`, `transcript_lag_days`, `n_versions`, `first_created_utc` |
| Transcript text | `full_text`, `presentation_text`, `qa_text` (set `output.include_text: false` to drop them) |
| Transcript stats | `n_words`, `n_words_presentation`, `n_words_qa`, `n_components`, `n_questions`, `n_analysts`, `audio_sec` |
| Link | `matched`, `ticker` (IBES), `link_route`, `routes`, `ibes_file` (US / Intl), `match_gap_days`, `ticker_tie` |
| Announcement | `anndats`, `anntims` (ET), `pdicity` (QTR / SAN / ANN), `pends` (fiscal period end) |
| Earnings | `actual`, `curr_act`, `consensus` (the configured statistic), `consensus_mean`, `consensus_median`, `consensus_std`, `n_estimates`, `consensus_date` (most recent estimate, or the snapshot date for `summary`), `consensus_age_days` |
| Surprise | `surprise` (actual - consensus), `price`, `price_date`, `price_source` (t-1 close or IBES snapshot), `price_ibes`, `price_ibes_date`, `sue`, `sue_pct`, `event_quarter` |
| Event | `event_date`, `transcript_by_event_close` |

A quarter of US calls with text is about 120 MB as parquet.

---

## 4. Known limitations

- **IBES on WRDS lags by about 7 weeks** (monthly refresh; currently through 2026-08-20). Calls after that date cannot match, and the run prints a warning. This suits historical work but not the paper's live design.
- **The latest month can be incomplete.** CIQ keeps adding transcripts for recent calls. Re-pull with `doit forget transcripts:YYYY-MM`.
- **Some misses are data disagreements, not bugs.** Examples: an IBES date set by a preliminary release a week before the call (Skyworks, Q4 2025), or a company whose identifiers changed after a merger (fuboTV). We do not fuzzy-match on names or tickers, to avoid wrong matches.
- **Non-US (`universe: global`):** about 90% of calls match, but only about half get a SUE (semi-annual reporters, thin analyst coverage), and `event_date` is left empty (NYSE calendar only).
- **The consensus vendor differs from the paper.** The paper's main source is Benzinga; IBES is the paper's own robustness source. The consensus rule here is as close as IBES allows, but small differences remain (which analysts count, and how long an estimate stays valid).
- **Returns are not included yet.** Abnormal returns on `event_date` (e.g. from Compustat daily prices, as used for the SUE price) are the next step.

---

## 5. Extension: event-date abnormal return and explanatory-power baseline check

Two tasks added on top of the pipeline above (`returns`, `sample`). They produce the dependent variable the LLM work needs — the abnormal return around the announcement — and check that the dataset is aligned before any LLM money is spent. This supersedes the last bullet of section 4 ("Returns are not included yet").

Nothing in the existing pipeline code changed: the steps are two new modules (`pipeline/returns.py`, `pipeline/sample.py`) wired in through `dodo.py`, with their settings in the new `returns:` and `sample:` sections of `config.yaml`.

### How to run it

`doit` now runs through `sample` by default, so the usual command does everything:

```bash
uv run doit                      # transcripts -> ... -> final -> returns -> sample
uv run doit returns              # just the returns step
uv run doit sample               # just the sample step (re-runs `final` first if needed)
```

Both steps are incremental like the rest: `returns` reruns when `matched`/`prices` or the `returns:` config change; `sample` reruns when the returns file or the `sample:` config change, **or when the columns it adds are missing from the final parquet** (which happens whenever `final` rewrites it).

### Step 5. Abnormal return (`returns`)

**Source:** CRSP daily v2 (`crsp.dsf_v2`), column `dlyret` — total return, dividends included.

| Decision | What we do | Why |
|---|---|---|
| Return table | `crsp.dsf_v2`, not `crsp.dsf` | The classic CRSP daily files (`crsp.dsf`, `crsp.dsi`, `crsp.dsix`) **stop at 2024-12-31** on WRDS and cannot cover recent quarters. The v2 file runs to 2025-12-31. |
| Market proxy | **VTI** (CRSP permno 90878), `returns.market_permno` | The ETF Koijen & Levy use. CRSP's own value-weighted index (`vwretd`) would be the usual substitute, but its daily file ends in 2024. |
| Abnormal return | `r_abn = ret − mkt_ret` on `event_date` | The paper's market-adjusted return, a one-day window. Using CRSP's `ret` rather than differencing the unadjusted Compustat closes keeps dividends and splits handled. |
| gvkey → permno | `crsp.ccmxpf_lnkhist`, primary links only (`linktype LU/LC`, `linkprim P/C`), valid **on the event date**; `P` preferred, lowest permno breaks ties | Same link the `ccm` route uses, but it is re-derived here so `links.py` is untouched. `n_permno_candidates` records how many permnos the call had. |
| Which calls | Matched calls with an `event_date` and a `gvkey` | Without an event date there is no day to measure, and non-US calls have no event date (section 4). |
| Sanity check | Compares `close / price − 1` (event-day close over the t−1 close already used for the SUE) with `dlyret`, and prints how many differ by more than 1pp | Catches a misaligned event date, a wrong permno, or a split/dividend on the event day. |

Output: `interim/returns_<period>.parquet` — `keydevid, permno, event_date, ret, mkt_ret, r_abn, n_permno_candidates`.

### Step 6. Estimation sample and baseline check (`sample`)

Adds seven columns **to the existing final parquet, in place** (row order and existing columns untouched; a rerun replaces these columns rather than duplicating them):

| Column | Meaning |
|---|---|
| `permno`, `ret`, `mkt_ret`, `r_abn` | from the returns step |
| `in_sample` | passes every filter below — the rows to estimate on |
| `r_abn_pct` | percentile rank of `r_abn` within `event_quarter`, over `in_sample` rows only |
| `sue_pct_sample` | percentile rank of `sue` within `event_quarter`, **re-ranked over `in_sample` rows** (the pipeline's own `sue_pct` is ranked over all rows of the file, so it is not the right regressor once rows are dropped) |

Sample filters, printed as a chain so you can see where rows go:

| Filter | Setting |
|---|---|
| `matched` | fixed |
| `sue` present | fixed |
| `r_abn` present | fixed |
| `transcript_by_event_close` | `sample.require_transcript_by_event_close` (default `false`) |

**The baseline check.** The task then runs the surprise-only regression that the LLM has to beat:

```
PRank(r_abn) = a + b * PRank(sue)
```

and prints `N`, `b`, its t-statistic and the R². Koijen & Levy report **b = 0.219 and R² = 5.0%** for this regression (Table 2, column 1). The R² is a single check on the event date, the ticker match, the consensus and the returns at once: if any of them is misaligned, it collapses toward zero.

When the R² falls below `sample.baseline_r2_warn` (default 0.05) the task prints a **WARNING**. Treat it as "look before going further", not as a hard failure — a value a little under 5% is expected, since this sample is not the paper's (I/B/E/S instead of Benzinga, a different market proxy, and about 2,600 calls against their 1,849).

### Current run (Q4 2025, US, default config)

**Where the rows go.** The two steps print two different chains, so their counts do not line up row for row:

| Rows | Filter | Step | Note |
|---|---|---|---|
| 2,995 | all calls in the final file | — | unmatched calls included |
| 2,865 | `matched` | `sample` | 95.6% of calls. `matched` means the call was successfully paired with an IBES earnings announcement (step 4). |
| 2,864 | `matched` & `event_date` & `gvkey` | `returns` | the one call dropped here has no `gvkey`, so there is no security to price. No US call lacks an event date; that only bites with `universe: global`. |
| 2,827 | of those, CRSP had a return | `returns` | 98.7%; a permno was found for 98.8% |
| 2,603 | `matched` & `sue` | `sample` | a SUE also needs a consensus and a price >= `ibes.min_price` |
| **2,586** | **`in_sample`** — also has `r_abn` | `sample` | the 17 calls lost here have a SUE but no permno (firms absent from CRSP: recent IPOs, foreign private issuers, trusts) |

The two chains overlap but are not nested: `r_abn` exists for 2,827 matched calls, more than the 2,603 with a SUE, because a return only needs a permno while a SUE also needs a consensus and a valid price.

| Other checks | |
|---|---|
| Price cross-check beyond 1pp | 2 of 2,826 |
| Abnormal return | mean 0.07%, SD 11.0% (paper's Table 1: SD 11%) |
| **Baseline regression** | b = 0.217 (t = 11.3), **R² = 4.7%** on N = 2,586 |

The slope is within 0.002 of the paper's 0.219 and the R² within 0.3pp of its 5.0%, on a different quarter and a different consensus vendor — the dataset lines up.

An independent rebuild of this regression from Compustat prices and the monthly I/B/E/S snapshot, and a test that the surprise explains returns best on the event day itself, are in [section 7.1](#71-independent-baseline-and-event-date-alignment).

### Known limitations of the extension

- **CRSP daily v2 ends 2025-12-31** on WRDS. Calls with a later event date get no return; the task warns when that happens.
- **Non-US calls get no return**, because they have no `event_date` (NYSE calendar only, section 4).
- **One-day window only.** The project's longer horizons (1, 4, 12 weeks) would need cumulative returns, which these tasks do not compute.
- **VTI is an ETF, not an index.** Its return includes a tracking difference and its own dividend timing. The effect on a one-day market-adjusted return is small, but it is not identical to a value-weighted market return.
- **The `price` column is still the t−1 close** used for the SUE; the event-day close is not stored as a column, only used inside the cross-check.

---

## 6. Stage gate 1: the surprise as a long-short at 1, 4 and 12 weeks

Section 5 checks the surprise on the event day only ("one-day window only"). Stage gate 1 of our proposal asks for "long short results with a focus on cumulative abnormal returns over 1 week, 4 week, 12 week horizons". This section runs that test on the plain earnings surprise, before any LLM signal: a post-earnings-announcement drift (PEAD) test of how much of the surprise is still tradable after the event day. That is the bar an LLM long-short has to clear.

**Result (Q4 2025):** most of the surprise is priced on the event day. After the day-0 close, the top fifth beats the bottom fifth by about **1% in the first week**, then nothing measurable. **US large caps are the exception: +2.4% in week one (t 5.2), still +2.2% at four weeks.** It is one quarter, so interesting, not proven.

The method is in `src/llm_based_earnings_surprise_ntam/signals/long_short.py` (it takes any signal that ranks events), and this run is `scripts/long_short_q4_2025.py`. It is a script, not a `doit` task yet.

### How to run it

```bash
uv run doit                                    # the pipeline (needed for --pipeline)
uv run python scripts/long_short_q4_2025.py ../data/processed <output folder> \
    --pipeline data/processed/earnings_calls_ibes_20251001_20251231_us.parquet
```

The first argument is the folder with Hazel's cleaned Q4 2025 files (`events_baseline.parquet`, `prices_clean.parquet`, `market_ret.parquet`). They are licensed WRDS data, so they stay outside the repo; how they are built and checked is in [section 7.2](#72-the-compustat-price-panel-behind-section-6). `--pipeline` adds the same test on this pipeline's `in_sample` calls. A run takes about a minute and writes `long_short_results.csv` (one row per check and window), `long_short_large_cap_stress.csv`, `long_short_path.csv` (the charts' numbers) and the charts.

### The trade

<img src="docs/long_short/trade_timeline.png" width="520" alt="The trade in trading days: the day −1 close scales the surprise; day 0 is the reaction, not traded; enter at the day-0 close; CARs to days 5, 20 and 60">

| Decision | What we do | Why |
|---|---|---|
| Events | **3,632** Q4 2025 I/B/E/S announcements with Compustat daily prices (Hazel's cleaned files). Check: this pipeline's **2,585** `in_sample` calls, on the same prices | CRSP daily v2 ends 2025-12-31 (section 5), too early for 4- and 12-week windows on Q4 events. Compustat runs to 2026-01-30. |
| Signal | **Surprise ÷ the close before the event date**, sorted into **fifths within the quarter**. Hazel's surprise uses the mean of the last monthly I/B/E/S consensus before the release; the pipeline check uses `sue` (analyst-level consensus, step 2) | The paper's surprise. Two consensus rules, so the check also tests the consensus. |
| Portfolio | **Long the top fifth, short the bottom fifth, equal-weighted**: 727 names per side | Value weights are unreliable in this file (see the limitations). |
| Entry | **The close of `event_date` (day 0)** | The day-0 reaction comes before a signal built on the release can trade, so it is reported but not traded. 90% of transcripts exist by 16:00 ET on the event date (step 4), so an LLM signal can trade at the same close. |
| Return | Daily stock return **minus VTI**, summed over days 1–5, 1–20 and 1–60: the **CAR** at 1, 4 and 12 weeks. Buy-and-hold as a check | The market adjustment of step 5, over the brief's horizons. |
| Missing daily returns | Set to VTI's return (no abnormal return that day) | 1,182 of about 202,000 daily returns inside the windows. |
| Outliers | Window returns winsorized at 1% and 99% | Compustat has some bad daily prints (57 daily moves beyond ±50%). |
| t-statistics | Window return regressed on a top-fifth dummy (top and bottom fifths only), **standard errors clustered by event date** (59 dates) | Events on the same day share market and industry shocks. |

### Results (Q4 2025)

<img src="docs/long_short/long_short_chart.png" width="600" alt="Top-minus-bottom-fifth CAR after the day-0 close: about 1% for all events, 2 to 2.5% for US large caps">

Top fifth minus bottom fifth, abnormal return vs VTI, % (t-statistic):

| Window | All events (3,632) | US large caps (630) | Pipeline calls (2,585) | Pipeline large caps (600) |
|---|---|---|---|---|
| Day 0 (reaction, not traded) | +5.7 (12.0) | +4.6 (5.7) | +5.7 (7.8) | +3.8 (3.7) |
| **1 week** (days 1–5) | **+1.1 (2.0)** | **+2.4 (5.2)** | **+1.5 (2.4)** | **+3.2 (8.9)** |
| 4 weeks (days 1–20) | +1.0 (0.9) | +2.2 (2.4) | +0.8 (0.7) | +3.3 (3.5) |
| 12 weeks (days 1–60)\* | +1.0 (0.3) | +4.3 (1.6) | +3.9 (1.7) | +6.0 (2.4) |

Large caps: US-incorporated, market cap ≥ $10bn the day before the event. Each sample is sorted into its own fifths. \*Only events up to 2025-11-03 have 60 trading days of prices (1,339 / 374 / 1,011 / 358 events): [12-week chart](docs/long_short/long_short_chart_12w.png).

- **Most of it is priced on day 0.** The surprise explains 5.7% of day-0 returns but 0.3% of week one (rank R², the regression of step 6). The week-one gain builds over days 2–5 (+1.0%), not on day 1 (+0.1%).
- **Large caps drift more, and for longer**, on both datasets. It is not a few names: dropping the 10 best and 10 worst per side still gives +2.3%, the median spread is +2.05%, and it is positive in each of the four busiest reporting weeks (+2.1%, +2.1%, +2.8%, +2.9%). It is a top-end effect: +1.2% for all US-incorporated firms, +1.1% at $2bn and up, +2.4% at $10bn and up.
- **Why we don't believe it yet:** the literature says large-cap drift is gone. [Martineau (2022)](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3111607), "Rest in Peace Post-Earnings Announcement Drift", finds none in large caps since 2006: prices react fully on the announcement day. It is not an industry bet ([section 7.4](#74-is-the-stage-gate-1-spread-an-industry-bet)), but one quarter could still be factor exposure, so it needs characteristic adjustment and more quarters.

### Robustness

| Check: top − bottom fifth, % (t) | 1 week | 4 weeks |
|---|---|---|
| Main: all 3,632 events | +1.1 (2.0) | +1.0 (0.9) |
| Fifths from earlier events only (3,237) | +1.2 (2.4) | +1.1 (1.2) |
| Buy-and-hold returns | +1.1 (2.0) | +0.9 (0.7) |
| No winsorizing | +1.1 (2.0) | +0.8 (0.5) |
| Clustered by reporting week | +1.1 (2.2) | +1.0 (0.6) |
| Deciles: top − bottom tenth | +1.1 (2.0) | +2.0 (1.3) |
| Price ≥ $5 (3,022) | +1.1 (1.8) | +0.9 (1.1) |
| 2+ analysts (3,201) | +1.3 (2.1) | +1.6 (1.5) |

"Fifths from earlier events only" ranks each event against the surprises announced before it (from the 251st event on), which is what a live signal could do. Subsamples are re-sorted into fifths.

### Known limitations

- **One quarter:** 59 event dates, with 86% of events in four weeks. Overlapping windows make the 4- and 12-week t-statistics optimistic. More quarters and calendar-time portfolios fix both.
- **12 weeks covers only early reporters** (up to Nov 3), which are bigger (median price $44 vs $15).
- **Market-adjusted only:** no size or characteristic adjustment yet. [Section 7.4](#74-is-the-stage-gate-1-spread-an-industry-bet) redoes the test industry-neutral, using the mapping in [section 7.3](#73-fama-french-12-industries).
- **Gross returns:** no commissions, spreads, borrow fees or market impact, and every trade fills at the day-0 close. Break-even is about **0.27% per trade** for all events (the 1.1% one-week spread over four trades: buy, sell, short, cover) and about **0.6%** for large caps. Costs and a realistic simulation are stage gate 2 ([section 9](#9-stage-gate-2-costs-and-capacity)).
- **Compustat, not CRSP:** no dividend factor for about 40% of stocks (price return only). On day 0 the sources agree: on this pipeline's calls the rank R² is 4.8% with Compustat and 4.7% with CRSP (step 6).
- **No value weights:** Compustat's market cap is wrong for some ADRs (LATAM comes out at about $27 trillion: the local share count times the ADR price), so size cuts use US-incorporated firms.
- **Not a `doit` task yet:** it runs on Hazel's files. The next version runs on the CRSP returns of step 5.

### What it means for the LLM signal

- **The bar:** an LLM long-short has to beat about **1% at one week (2–3% in large caps)**, after controlling for the surprise.
- **Same code, new signal:** the functions take any score that ranks events, so the LLM score from the LLM step ([LLM_README.md](LLM_README.md)) drops in directly, then a double sort on `sue`. The LLM step's incremental R² covers day 0; this covers 1, 4 and 12 weeks.

  ```python
  from llm_based_earnings_surprise_ntam.signals.long_short import event_paths, long_short, quantile
  # returns: daily returns, one row per security and one column per trading day; market: VTI on the same days
  stock, mkt, _ = event_paths(keys, event_dates, returns, market)     # days 0-60 after each event
  long_short(stock, mkt, quantile(score), event_dates, signal=score)  # one row per window
  ```

- **Done for the LLM score** in [section 7.5](#75-the-llm-score-as-a-long-short-after-day-0), with the double sort on `sue`.
- **Next:** CRSP for 2024–25 through this pipeline (about 8 quarters instead of 1), size and characteristic adjustment, calendar-time portfolios. Then stage gate 2: costs, turnover, long-only.
- **Open question:** for stage gate 1, should we focus on one week in large caps, or on 4–12 weeks?

---

## 7. Replication checks and industry mapping

Additions that sit next to the pipeline. Sections 7.1 to 7.4 come from an independent replication built on Compustat prices; 7.5 and 7.6 run the LLM scores through the same prices. 7.7 uses the pipeline's own sample and CRSP returns for all four quarters of 2025.

### 7.1 Independent baseline and event-date alignment

The same surprise-only regression as section 5, rebuilt from different sources:

| | Section 5 (this pipeline) | Independent check |
|---|---|---|
| Events | 2,586 `in_sample` calls (a transcript is required) | 3,632 I/B/E/S announcements (no transcript requirement) |
| Returns | CRSP `dlyret` | Compustat daily prices: total return where the dividend factor exists, otherwise price return |
| Consensus | analyst-level, built right before the release | last monthly I/B/E/S snapshot (median about 19 days old) |
| Surprise-only R² | 4.7% (b = 0.217) | **5.7%** (b = 0.239; 99% bootstrap interval 3.7% to 7.7%) |

The paper reports 5.0% (b = 0.219). Three things differ at once (returns, consensus, sample), so agreement is a consistency check, not a like-for-like replication. The independent R² stays between 5.4% and 6.3% when the sample is restricted to two or more analysts, a price of at least $5, or both.

**Alignment test.** If the event date, the time zone and the returns line up, the surprise should explain abnormal returns best on the event day and little on the days around it. R² of the abnormal-return rank on the surprise rank, by trading-day offset from `event_date`:

| Offset (trading days) | −2 | −1 | **0** | +1 | +2 |
|---|---|---|---|---|---|
| R² | 0.002 | 0.001 | **0.057** | 0.001 | 0.001 |

The two release-time groups are tested separately, because a wrong event-date rule can hurt one group and hide in the pooled result. Announcements at or before 16:00 ET peak on day 0 (R² 0.068) and so do those after 16:00 (0.050). I/B/E/S announcement times are U.S. Eastern clock times.

### 7.2 The Compustat price panel behind section 6

Section 6 needs returns after 2025-12-31, where CRSP daily v2 ends (section 5), so it uses a cleaned Compustat panel. The files are `events_baseline.parquet`, `prices_clean.parquet` and `market_ret.parquet`.

| Step | What |
|---|---|
| Source | Compustat daily security file (WRDS export), 2025-09-02 to 2026-01-30: 105 trading days, the days VTI traded |
| Filter | Drop rows with a missing or non-positive close, and non-USD securities: 2.17M rows become 1.79M |
| Return | Close to close. Total return (dividend factor) where it exists on both days, otherwise split-adjusted price return: 62% and 38% of returns. A return needs the previous record to be the previous trading day and the previous close to be at least $0.01. Nothing is imputed |
| Market | VTI, from the same file |

Checks:
- A market built from the panel's own stock returns (cap-weighted, U.S. common stocks) correlates 0.998 with VTI; cumulative return 7.3% against 8.4%.
- **Truncation test.** The features are recomputed with all data after a cutoff date removed. Everything up to the cutoff is identical (0 mismatches in 38,555 rows), while a deliberately leaky feature is detected, so the test can see leakage.
- On this pipeline's calls the day-0 rank R² is 4.8% with Compustat returns and 4.7% with CRSP (section 6).

Limits: the panel ends 2026-01-30, so 12-week windows exist only for early reporters (section 6). It is licensed data and stays outside the repo. The cleaning notebooks are not in the repo yet.

### 7.3 Fama-French 12 industries

`src/llm_based_earnings_surprise_ntam/signals/ff12.py` maps a SIC code to one of Kenneth French's 12 industries (NoDur, Durbl, Manuf, Enrgy, Chems, BusEq, Telcm, Utils, Shops, Hlth, Money, Other). The paper reports its sample by this classification (Table 1). It is the first step of the industry adjustment that section 6 lists as missing.

```python
from llm_based_earnings_surprise_ntam.signals.ff12 import ff12_name
df["industry"] = ff12_name(df["sic"])     # a missing or invalid SIC gives NaN
```

```bash
uv run python -m llm_based_earnings_surprise_ntam.signals.ff12     # self-test: 20 spot checks, no overlapping ranges
```

- **The pipeline's final file has no SIC column.** It is available as `sic` in the Compustat panel above, or from Compustat by `gvkey`.
- **SIC is the value at the download date**, not on each event date. That is fine for grouping, but it is not point-in-time.
- The SIC ranges come from a public copy of French's definition file. They were later checked against French's own `Siccodes12.txt` for every SIC code from 0 to 9999: no differences.

### 7.4 Is the stage gate 1 spread an industry bet?

Section 6 sorts every event into one pool, so a leg can end up overweight one industry. It is: Health is 35.9% of the top fifth and 25.3% of the bottom, against 19.5% of all events. This check repeats the test two more ways, using the industries of section 7.3.

| Variant | Fifths formed | Return measured against |
|---|---|---|
| As in section 6 | one pool | VTI |
| Industry-neutral | inside each industry, legs pooled afterwards | VTI |
| Industry-adjusted | one pool | the industry's own equal-weighted return |

Top fifth minus bottom fifth after the day-0 close, % (t-statistic):

| Variant | All events, 1 week | All events, 4 weeks | US large caps, 1 week | US large caps, 4 weeks |
|---|---|---|---|---|
| As in section 6 | +1.1 (2.0) | +1.0 (0.9) | **+2.4 (5.2)** | +2.2 (2.4) |
| Industry-neutral | +0.6 (1.8) | +0.5 (0.6) | **+2.7 (3.5)** | +2.8 (1.8) |
| Industry-adjusted | +1.1 (1.8) | +1.3 (0.9) | **+2.5 (5.7)** | +1.7 (1.6) |

- **The large-cap spread is not an industry bet.** One week survives both variants (+2.7% and +2.5% against +2.4%).
- **Part of the all-events spread is.** Sorting inside industries halves one week, from +1.1% to +0.6%.
- **Day 0 is unchanged** by either variant: the surprise-only rank R² is 5.7%, 5.6% and 5.5%. This matches the paper's remark that the earnings surprise explains returns about equally well across industries.

The paper reports industry heterogeneity in how well an LLM explains same-day returns and forms no portfolios, so these numbers have no counterpart in it.

```bash
uv run python scripts/industry_neutral_long_short.py <folder with the cleaned files> out
```

Also writes `industry_neutral_results.csv` (every variant and window) and `industry_concentration.csv` (each industry's share of each leg).

**Limits**, on top of section 6's (one quarter, gross returns, no size or characteristic adjustment): the industry-neutral variant drops industries with too few events (303 of 3,632 events for all events; the threshold is a command-line option), so its sample is not identical to the other two rows. 12-week windows are left out: with 60 trading days of prices only for early reporters, the industry-neutral legs fall to about 60 events a side. The industry benchmark is the equal-weighted return of the panel's investable US common stocks in that industry, which the script checks against VTI (its daily mean is within 0.1pp), because the raw panel includes placeholder prices that make the mean meaningless. SIC is the value at the download date, as in section 7.3.

### 7.5 The LLM score as a long-short after day 0

Section 6 asks whether the surprise is still tradable after the event day. This section asks the same of the LLM score. The LLM step shows the score explains the day-0 reaction, an incremental R² of 0.055 to 0.065 over the surprise depending on the run ([`llm_results.ipynb`](src/llm_based_earnings_surprise_ntam/further_study/llm_results.ipynb)), but a signal built from the call cannot trade day 0. The stage gate 1 question is what is left after the day-0 close, and whether it is more than the surprise.

**Result (Q4 2025):** after the day-0 close, the LLM's top fifth beats its bottom fifth by **1.0% to 1.3% in the first week** for all events, about what the surprise earns on the same events, and by **1.5% to 2.5% in US large caps**, less than the surprise there (+3.0%). It is not an industry or size bet, and the surprise does not absorb it. **Then it reverses: over 12 weeks the spread is −2.5% to −5.9% for all events** (t −3.0 to −4.9), as the worst-scored events rebound, and part of that is an industry rotation. In large caps the 12-week LLM result is noise, while the surprise keeps drifting to +6.9% (t 3.8). The LLM looks like a one-week signal; the surprise in large caps, a longer one.

| Decision | What we do |
|---|---|
| Scores | The three runs of the LLM step: Gemini 2.5 Flash-Lite on its own summaries, Gemini on Qwen's summaries, Qwen3-30B on its own summaries |
| Events | Scored events matched to section 6's Compustat panel, kept only if the transcript existed by 16:00 ET on the event date (`transcript_by_event_close`): **2,292** of 2,517 (2,293 of 2,518 for Qwen), of which **580** are US large caps (US-incorporated, market cap ≥ $10bn the day before, as in section 6). The score has to exist before the entry price |
| Prices | Section 7.2's panel extended to 2026-04-30 with Xiao's `scripts/extend_compustat_prices.py` (on the `xiao` branch), so every event has 60 trading days. The extension keeps all 1.79M original rows unchanged (checked cell by cell, and VTI on all 105 original days) |
| Trade | As in section 6: fifths in one pool, equal weights, enter at the day-0 close, CAR against VTI over days 1–5, 1–20 and 1–60, winsorized at 1% and 99%, t-statistics clustered by event date |
| Benchmark | The surprise (`sue`) sorted the same way on the same events |

Top fifth minus bottom fifth after the day-0 close, % (t-statistic):

| Run | All events, 1 week | All events, 4 weeks | All events, 12 weeks | US large caps, 1 week | US large caps, 4 weeks | US large caps, 12 weeks |
|---|---|---|---|---|---|---|
| Gemini, own summaries | +1.3 (2.9) | +0.5 (0.5) | **−2.5 (−3.0)** | **+2.5 (4.3)** | +2.4 (2.7) | +1.1 (0.6) |
| Gemini, Qwen's summaries | +1.3 (2.5) | −0.2 (−0.2) | **−4.3 (−3.2)** | +1.5 (2.7) | −0.2 (−0.2) | −4.9 (−2.3) |
| Qwen, own summaries | +1.0 (2.0) | −0.9 (−1.1) | **−5.9 (−4.9)** | **+2.3 (3.8)** | +1.4 (1.2) | −2.3 (−1.2) |
| Surprise (`sue`), same events | +1.2 (2.0) | +0.7 (0.7) | +0.5 (0.3) | **+3.0 (7.7)** | +3.0 (2.9) | **+6.9 (3.8)** |

- **About as good as the surprise for all events in week one, weaker in large caps.** The surprise rows are from Gemini's events; the other two event sets give the same values within 0.1pp at one and twelve weeks.
- **Day 0 is larger but not tradable:** +8.7% to +9.6% for the LLM against +5.7% for the surprise (large caps +4.4% to +5.1% against +3.9%).
- **Nothing reliable at four weeks.** Only Gemini on its own summaries is positive in large caps (+2.4%), and it falls to +0.6% (t 0.5) industry-neutral.
- **At twelve weeks the LLM spread reverses for all events, and the bottom fifth drives it:** the LLM's worst-scored events beat VTI by 3.0% to 5.4% over the 12 weeks, its best-scored by −0.6% to +0.5%. The surprise is flat (+0.5%).
- **In large caps the 12-week LLM spread is noise** (+1.1% to −4.9%, t 0.6 to −2.3), but **the surprise keeps drifting**: +6.9% (t 3.8), more than twice its one-week spread.
- **The summary writer matters in large caps:** Gemini scoring Qwen's summaries earns +1.5% in week one, against +2.3% to +2.5% for each model on its own summaries. For all events the three runs are within 0.4pp.

**Robustness.** The variants of section 7.4, plus size and the double sorts:

| Variant | Fifths formed |
|---|---|
| Industry-neutral, industry-adjusted | As in section 7.4 |
| Size-neutral | Inside each tertile of the sample's market cap the day before the event, legs pooled afterwards |
| Size and industry neutral | Inside each industry and size-tertile cell |
| LLM within surprise quintiles | The LLM score inside each quintile of the surprise: what the LLM adds holding the surprise roughly fixed |
| Surprise within LLM quintiles | The reverse |

One week, % (t-statistic):

| Variant | All events: Gemini, own | All events: Gemini, Qwen's | All events: Qwen, own | US large caps: Gemini, own | US large caps: Gemini, Qwen's | US large caps: Qwen, own |
|---|---|---|---|---|---|---|
| As in section 6 | +1.3 (2.9) | +1.3 (2.5) | +1.0 (2.0) | +2.5 (4.3) | +1.5 (2.7) | +2.3 (3.8) |
| Industry-neutral | +1.1 (2.0) | +1.5 (2.8) | +1.1 (2.2) | +2.4 (3.7) | +2.3 (4.0) | +2.8 (3.4) |
| Industry-adjusted | +1.2 (2.7) | +1.4 (2.4) | +0.9 (1.5) | +2.6 (4.2) | +1.4 (2.8) | +2.0 (3.4) |
| Size-neutral | +1.8 (3.8) | +1.6 (2.8) | +1.0 (2.2) | +2.7 (4.5) | +1.8 (3.3) | +1.8 (3.2) |
| Size and industry neutral | +1.1 (2.4) | +1.5 (2.5) | +1.1 (2.0) | +3.2 (3.4) | +2.7 (2.9) | +3.2 (2.8) |
| LLM within surprise quintiles | +1.3 (2.3) | +1.3 (2.3) | +1.2 (2.0) | **+2.7 (5.2)** | +1.8 (3.9) | **+2.4 (4.1)** |
| Surprise within LLM quintiles | +1.5 (2.8) | +1.4 (2.8) | +1.5 (3.0) | **+3.4 (7.9)** | +3.4 (8.9) | +3.5 (8.7) |

- **Not an industry or size bet.** Across the four neutral variants one week stays between +0.9% and +1.8% for all events and between +1.4% and +3.2% for large caps.
- **The LLM and the surprise carry different information.** Holding the surprise fixed, the LLM still earns about what it earns alone; holding the LLM fixed, so does the surprise. Neither absorbs the other, so a combined signal is the obvious next test. In large caps the surprise is the stronger of the two.

Twelve weeks, % (t-statistic):

| Variant | All events: Gemini, own | All events: Gemini, Qwen's | All events: Qwen, own | US large caps: Gemini, own | US large caps: Gemini, Qwen's | US large caps: Qwen, own |
|---|---|---|---|---|---|---|
| As in section 6 | −2.5 (−3.0) | −4.3 (−3.2) | −5.9 (−4.9) | +1.1 (0.6) | −4.9 (−2.3) | −2.3 (−1.2) |
| Industry-neutral | −1.1 (−0.8) | −2.6 (−1.9) | −3.6 (−2.4) | +2.1 (1.0) | −2.6 (−1.4) | −1.5 (−0.7) |
| Industry-adjusted | −1.2 (−1.3) | −2.8 (−2.5) | −4.3 (−2.9) | +2.4 (1.5) | −2.5 (−1.3) | +0.2 (0.1) |
| Size-neutral | −2.2 (−2.3) | −4.7 (−3.9) | −5.3 (−4.2) | +0.6 (0.3) | −5.1 (−2.7) | −3.8 (−1.9) |
| Size and industry neutral | −1.1 (−1.1) | −2.8 (−2.2) | −3.0 (−2.0) | +6.1 (1.7) | +1.8 (0.5) | +2.6 (0.7) |
| LLM within surprise quintiles | −3.0 (−2.8) | −3.1 (−2.6) | −4.3 (−3.3) | −0.7 (−0.4) | −3.9 (−1.9) | −4.4 (−2.0) |
| Surprise within LLM quintiles | +1.6 (1.1) | +1.5 (0.9) | +1.3 (0.9) | +7.3 (3.5) | +8.7 (4.2) | +6.1 (2.8) |

- **Part of the 12-week reversal is an industry rotation.** For each model on its own summaries, the top fifth leans to business equipment (25% to 28% of the leg against 19% of events), whose reporters trailed VTI by 7.5% on average over their 12 weeks; the bottom fifth leans to manufacturing, chemicals, durables and non-durables, which beat VTI by 7.5% to 10.8%. Sorting inside industries cuts the spread by about 40% to 55%; sorting by size does not.
- **The rest is not the surprise:** the reversal holds inside surprise quintiles (−3.0% to −4.3% for all events), while the surprise inside LLM quintiles is flat for all events and +6.1% to +8.7% in large caps.
- **Checks:** for the two runs on Qwen's summaries, the all-events reversal holds without winsorizing, with buy-and-hold returns and without the week of Nov 10 (t −2.7 to −4.4). For Gemini on its own summaries it halves without winsorizing (−1.3%, t −1.2).

**Transcript timing.** Without the 16:00 ET filter, one week is higher for all events and about unchanged for large caps, whose transcripts come out fast:

| Run | All events: all scored → transcript by the close | US large caps: all scored → transcript by the close |
|---|---|---|
| Gemini, own summaries | +1.6 → +1.3 | +2.4 → +2.5 |
| Gemini, Qwen's summaries | +1.5 → +1.3 | +1.4 → +1.5 |
| Qwen, own summaries | +1.4 → +1.0 | +2.4 → +2.3 |

Requiring the transcript cuts the all-events spread by 10% to 30%. A backtest that skips the filter overstates what is tradable.

**Decay.** Two event-time views of the same fifths. First, the cumulative spread from day 1: in large caps most of the gain is in by day 5 (+2.5% and +2.3% for Gemini and Qwen on their own summaries) and then fades, to +1.1% and −2.3% by day 60; for all events it peaks around day 5 to 10 and is negative by day 60. Second, what a holder gets over 20 days when entering with a signal that is already k days old, a rough proxy for a monthly rebalance, which holds signals of every age from 0 to about 20 days:

| Signal age at entry (days held) | Large caps: Gemini, own | Large caps: Qwen, own | Large caps: surprise | All events: Gemini, own | All events: Qwen, own | All events: surprise |
|---|---|---|---|---|---|---|
| 0 (days 1–20) | +2.4 (2.7) | +1.4 (1.2) | +3.0 (2.9) | +0.5 (0.5) | −0.9 (−1.1) | +0.7 (0.7) |
| 5 (days 6–25) | +0.3 (0.3) | −0.6 (−0.6) | +0.2 (0.2) | −1.0 (−1.4) | −2.1 (−3.0) | −0.1 (−0.1) |
| 10 (days 11–30) | −0.5 (−0.6) | −1.3 (−1.1) | +0.3 (0.4) | −1.3 (−2.4) | −1.6 (−2.1) | +0.4 (0.4) |
| 20 (days 21–40) | −0.8 (−0.9) | −2.3 (−1.9) | +2.2 (2.2) | −1.0 (−1.1) | −1.3 (−1.6) | −0.5 (−0.7) |
| 40 (days 41–60) | −0.2 (−0.1) | −1.1 (−0.9) | +1.8 (1.1) | −1.9 (−2.5) | −3.5 (−3.9) | +0.6 (0.6) |

Every event has 60 trading days of prices, so each row uses the full sample.

- **For all events the spread turns negative after the first week.** Entering with a 10-day-old signal loses 1.3% to 1.6% over the next 20 days in all three runs (t −2.1 to −2.4), and days 41–60 lose another 1.9% to 3.5% for each model on its own summaries. The age-10 result holds without the week of Nov 10, in which the runs disagree in sign, and with buy-and-hold returns; for Gemini on its own summaries it disappears without winsorizing.
- **In large caps the sign is the same but not significant** (−0.5% to −1.4% at age 10, t −0.6 to −1.4).
- **The surprise does not reverse,** and in large caps it keeps drifting: +5.1% (t 4.9) from day 1 to day 40 and +6.9% (t 3.8) to day 60.
- **Monthly rebalancing:** from about 5 days old the LLM signal earns about nothing or loses, so a monthly rebalance would capture little of it. With one quarter there are only three or four month-ends, so this is an event-time proxy, not a calendar-time test.

**Long leg alone (for stage gate 2).** The mean abnormal return of the top fifth over one week, against VTI and against the average event in the same sample, %:

| Run | All events: vs VTI | All events: vs the average event | US large caps: vs VTI | US large caps: vs the average event |
|---|---|---|---|---|
| Gemini, own summaries | −0.43 | +0.40 | +0.85 | +1.50 |
| Gemini, Qwen's summaries | −0.43 | +0.40 | −0.01 | +0.64 |
| Qwen, own summaries | −0.56 | +0.27 | +0.66 | +1.31 |
| Surprise (`sue`) | −0.31 | +0.52 | +0.98 | +1.63 |

- **For all events most of the spread is the short leg.** The top fifth trails VTI because the average reporting firm does (−0.83% over the week); it beats the average event by +0.3% to +0.4%.
- **In US large caps the top fifth beats VTI** for each model on its own summaries (+0.7% to +0.9%).
- **The benchmark decides the long-only answer.** The average reporting firm against VTI moves from −0.83% at one week to +1.44% at four weeks and +2.48% at twelve, a common swing of equal-weighted reporting firms against a cap-weighted index. Stage gate 2 needs the benchmark fixed first.
- **Break-even**, on section 6's four trades: 0.24% to 0.33% per trade for all events and 0.39% to 0.63% for large caps (the surprise: 0.31% and 0.76%).

```bash
uv run python scripts/llm_long_short.py <folder with the extended files> out --require-available
uv run python scripts/llm_decay.py <folder with the extended files> out
```

The folder holds the extended `events_baseline.parquet`, `prices_clean.parquet` and `market_ret.parquet` plus `llm_merged_*.parquet` and `llm_scores.parquet` from the LLM step. `llm_long_short.py` writes `llm_long_short_results.csv`: every run, sample, variant and window, with the mean of each fifth (`Q1` to `Q5`), the sample mean (`all`) and `long_minus_all`. Without `--require-available` it uses every scored event. `llm_decay.py` writes `llm_decay.csv` (both views) and `llm_decay_by_week.csv` (the stale windows by reporting week). On section 7.2's unextended panel the 1- and 4-week results are the same (apart from the one industry-adjusted event in the limits below), and 12-week windows cover only the 943 early reporters.

**Limits**, on top of section 6's (one quarter, overlapping windows, gross returns, market-adjusted, equal weights):

- **The 12-week t-statistics are the most optimistic.** The 52 event dates (45 for large caps) share most of the same 60 trading days, so the windows overlap far more than at one week.
- **Market conditions in the 12-week windows are not examined.** The windows run from 2025-10-02 to 2026-03-30, and the industry tilt above suggests a sector rotation in that period drives part of the reversal; one quarter cannot separate a signal from a market episode.
- **Many tests on one quarter:** three runs, two samples, seven variants and three windows. The large-cap one-week spreads of Gemini and Qwen on their own summaries (t 4.3 and 3.8) and the all-events 12-week reversal of the two runs on Qwen's summaries (t −3.2 and −4.9) clear |t| = 3. Gemini on its own summaries at 12 weeks is just short (t −2.99), and the all-events one-week spreads (t 2.0 to 2.9) do not.
- **Neutral variants drop small cells**, so their samples differ: industry-neutral keeps 1,920 events (475 large caps), size and industry neutral 1,871 (276). Cells need 100 events for all events and 50 for large caps (50 and 25 for size and industry cells); these are command-line options.
- **The industry-adjusted sample depends on the whole panel:** an event gets an industry benchmark only if its security is in the investable panel on some day, including after the event. The extension adds one such event (2,229 to 2,230 for Gemini), which moves the one-week spread by 0.01pp.
- **Ten events are counted twice:** a second share class of the same company on the same day.
- **Size tertiles use Compustat market cap**, which is wrong for some ADRs (section 6). The large-cap sample is limited to US-incorporated firms; the all-events size tertiles are not.

### 7.6 Which industries the LLM helps on day 0

The LLM step reports one incremental R² for the quarter. This splits it by the industries of section 7.3. Inside each group, the day-0 abnormal return (CRSP, step 5), the surprise (`sue`) and the LLM score are turned into percentile ranks, and ΔR² is the R² of the return rank on both minus the R² on the surprise alone, with a paired 99% bootstrap interval (1,000 resamples of the group's events). The sample is every scored event in the Compustat panel (2,518 for Qwen, 2,517 for Gemini), with no transcript-timing filter, since day 0 is not traded.

| Industry | Events | Surprise R² | ΔR² Qwen, own summaries | ΔR² Gemini, own summaries | ΔR² Gemini, Qwen's summaries |
|---|---|---|---|---|---|
| All | 2,518 | 0.050 | 0.053 [0.033, 0.077] | 0.061 [0.040, 0.086] | 0.059 [0.037, 0.084] |
| Money | 553 | 0.101 | **0.006** [0.000, 0.035] | **0.008** [0.000, 0.041] | **0.006** [0.000, 0.033] |
| BusEq | 474 | 0.051 | **0.106** [0.050, 0.185] | **0.132** [0.068, 0.224] | **0.133** [0.064, 0.208] |
| Hlth | 344 | 0.009 | **0.088** [0.026, 0.181] | **0.076** [0.025, 0.169] | **0.097** [0.034, 0.186] |
| Other | 319 | 0.033 | 0.087 [0.027, 0.163] | 0.092 [0.032, 0.170] | 0.117 [0.048, 0.220] |
| Manuf | 213 | 0.073 | 0.085 [0.020, 0.184] | 0.070 [0.010, 0.165] | 0.067 [0.013, 0.165] |
| Shops | 202 | 0.086 | 0.031 [0.000, 0.125] | 0.068 [0.007, 0.166] | 0.030 [0.000, 0.117] |
| NoDur | 103 | 0.043 | 0.025 [0.000, 0.139] | 0.042 [0.000, 0.170] | 0.011 [0.000, 0.106] |
| Enrgy | 86 | 0.138 | 0.007 [0.000, 0.114] | 0.001 [0.000, 0.099] | 0.000 [0.000, 0.100] |
| Utils | 62 | 0.034 | 0.042 [0.000, 0.231] | 0.200 [0.023, 0.469] | 0.055 [0.000, 0.275] |
| Chems | 60 | 0.057 | 0.029 [0.000, 0.205] | 0.003 [0.000, 0.189] | 0.044 [0.000, 0.255] |
| Durbl | 59 | 0.097 | 0.036 [0.000, 0.237] | 0.158 [0.005, 0.381] | 0.149 [0.007, 0.440] |
| Telcm | 43 | 0.050 | 0.003 [0.000, 0.176] | 0.013 [0.000, 0.231] | 0.036 [0.000, 0.276] |

Events and surprise R² are Qwen's sample; Gemini's differs by one event.

- **Business equipment (mostly tech) and health carry the gain:** ΔR² 0.106 to 0.133 and 0.076 to 0.097, with intervals above 0 in all three runs. In health the surprise explains almost nothing (0.009), so nearly all the explained variation comes from the LLM.
- **In financials the LLM adds nothing.** Money is the largest industry: the surprise explains 0.101 and the LLM adds 0.006 to 0.008, with upper bounds of 0.033 to 0.041, below the lower bounds for business equipment.
- **Energy is also near zero** (0.000 to 0.007), but with 86 events its interval reaches about 0.1.
- **Industries under about 100 events are noise:** Utils, Chems, Durbl and Telcm have intervals from 0 to between 0.18 and 0.47 (for example Gemini's 0.200 for utilities on 62 events).
- **The All row** is below the 0.055 that [`llm_results.ipynb`](src/llm_based_earnings_surprise_ntam/further_study/llm_results.ipynb) reports for Qwen (0.053 here) because the sample is limited to events in the Compustat panel; ranking the LLM score instead of using it raw changes it by less than 0.001.

The paper reports industry heterogeneity in how well an LLM explains same-day returns ([section 7.4](#74-is-the-stage-gate-1-spread-an-industry-bet)); these numbers are our own, not a replication of its table.

```bash
uv run python scripts/llm_industry_r2.py <folder with the cleaned files> out
```

Writes `llm_industry_r2.csv`, one row per run and group, with the interval. Same folder as section 7.5.

**Limits:** one quarter; SIC is the value at the download date (section 7.3); the ten second share classes of section 7.5 are in the sample.

### 7.7 Announcement-window validation 

*"Validate the measurement on the EAD window first. Does LLM + CE explain more of the t−1…t+1 CAR than CE alone? Incremental adj. R² on the announcement return."* Sections 6, 7.5 and the factor backtest ask whether the score can be traded after day 0; this asks whether it measures the news at all, on the days the news comes out. It is also the **first result on all four quarters of 2025** (Sean's Qwen run); everything above is Q4 2025 only.

**CE is the pipeline's `sue`.** NTAM's CE is the consensus error of Chiang, Dai, Fan, Hong and Tu (2019): actual EPS minus the analyst consensus, which is how step 4 builds `sue` (actual minus the I/B/E/S mean forecast, over the price before the release). So the tables below already answer NTAM's "LLM + CE vs. CE". NTAM's other surprise, **SUE**, is the time-series measure of Bernard and Thomas (1990): EPS minus EPS four quarters earlier, over the standard deviation of that change in the prior 8 quarters. It is built as `sue_ts` by `scripts/build_sue_ts.py` and enters as a second baseline (proposal #1).

| Decision | What we do |
|---|---|
| Events | The pipeline's estimation sample (`in_sample`, step 6) for 2025, with an LLM score and both returns: **10,298** for Qwen (2,491 / 2,631 / 2,593 / 2,583 by quarter), **10,303** for Gemini (2,492 / 2,632 / 2,593 / 2,586) |
| Returns | **day 0:** `r_abn` (step 5). **t−1…t+1:** the stock's CRSP daily return minus VTI's, summed over the trading day before, the event date and the day after (`crsp.dsf_v2`, as in step 5). Same events in both windows |
| Baseline | **CE (`sue`).** The script takes the baseline as a list, so time-series SUE is added with `--baseline sue sue_ts` without changing anything else |
| Regressions | Inside each quarter, the return, the baseline and the LLM score are turned into percentile ranks (as in step 6). R² base: return on the baseline; R² both: return on the baseline and the LLM score; ΔR² = R² both − R² base. Pooled: the four quarters stacked, ranks still within quarter |
| Interval | Paired 99% bootstrap of ΔR², 1,000 resamples of events with replacement inside each quarter |
| Adjusted R² | Reported next to ΔR²; with about 2,500 events a quarter and one added regressor it differs from ΔR² by at most 0.001 |

**Qwen, own summaries** (baseline: CE):

| Window | | 2025 Q1 | 2025 Q2 | 2025 Q3 | 2025 Q4 | Pooled |
|---|---|---|---|---|---|---|
| Day 0 | R² CE | 0.055 | 0.106 | 0.082 | 0.048 | 0.071 |
| | R² CE + LLM | 0.081 | 0.154 | 0.132 | 0.102 | 0.115 |
| | **ΔR² [99% CI]** | 0.026 [0.012, 0.044] | 0.048 [0.029, 0.068] | 0.050 [0.030, 0.074] | 0.054 [0.034, 0.077] | **0.044** [0.035, 0.056] |
| t−1…t+1 | R² CE | 0.043 | 0.115 | 0.070 | 0.045 | 0.066 |
| | R² CE + LLM | 0.070 | 0.166 | 0.130 | 0.105 | 0.115 |
| | **ΔR² [99% CI]** | 0.027 [0.012, 0.044] | 0.050 [0.031, 0.074] | 0.060 [0.039, 0.084] | 0.060 [0.039, 0.085] | **0.049** [0.039, 0.059] |

**Gemini 2.5 Flash-Lite, own summaries** (baseline: CE):

| Window | | 2025 Q1 | 2025 Q2 | 2025 Q3 | 2025 Q4 | Pooled |
|---|---|---|---|---|---|---|
| Day 0 | R² CE | 0.054 | 0.106 | 0.082 | 0.047 | 0.071 |
| | R² CE + LLM | 0.100 | 0.156 | 0.155 | 0.110 | 0.129 |
| | **ΔR² [99% CI]** | 0.046 [0.027, 0.069] | 0.050 [0.031, 0.071] | 0.072 [0.050, 0.100] | 0.063 [0.042, 0.085] | **0.058** [0.046, 0.069] |
| t−1…t+1 | R² CE | 0.043 | 0.116 | 0.070 | 0.045 | 0.066 |
| | R² CE + LLM | 0.089 | 0.167 | 0.156 | 0.111 | 0.128 |
| | **ΔR² [99% CI]** | 0.046 [0.028, 0.070] | 0.051 [0.034, 0.075] | 0.085 [0.059, 0.113] | 0.066 [0.042, 0.093] | **0.062** [0.050, 0.075] |

Gemini scoring Qwen's summaries (Q4 only, 2,583 events): ΔR² 0.062 [0.039, 0.090] on day 0 and 0.064 [0.042, 0.092] over t−1…t+1.

**Baseline CE + SUE** (`--baseline sue sue_ts`): the events with time-series SUE, **10,084** for Gemini and 10,080 for Qwen (2,440 to 2,564 a quarter). ΔR² [99% CI]:

| Model | Window | 2025 Q1 | 2025 Q2 | 2025 Q3 | 2025 Q4 | Pooled |
|---|---|---|---|---|---|---|
| Gemini | R² CE + SUE, day 0 | 0.060 | 0.111 | 0.087 | 0.054 | 0.076 |
| | **ΔR², day 0** | 0.041 [0.024, 0.067] | 0.046 [0.028, 0.068] | 0.069 [0.046, 0.097] | 0.060 [0.040, 0.087] | **0.054** [0.044, 0.066] |
| | **ΔR², t−1…t+1** | 0.042 [0.026, 0.066] | 0.050 [0.031, 0.073] | 0.080 [0.055, 0.109] | 0.064 [0.041, 0.089] | **0.058** [0.048, 0.070] |
| Qwen | R² CE + SUE, day 0 | 0.060 | 0.111 | 0.086 | 0.054 | 0.076 |
| | **ΔR², day 0** | 0.021 [0.009, 0.036] | 0.043 [0.026, 0.064] | 0.047 [0.028, 0.069] | 0.050 [0.032, 0.075] | **0.040** [0.030, 0.050] |
| | **ΔR², t−1…t+1** | 0.021 [0.009, 0.037] | 0.047 [0.030, 0.071] | 0.054 [0.035, 0.079] | 0.057 [0.037, 0.080] | **0.044** [0.033, 0.054] |

Gemini scoring Qwen's summaries (Q4, 2,537 events): 0.059 [0.038, 0.082] on day 0 and 0.062 [0.040, 0.087] over t−1…t+1.

- **The LLM still adds with both surprises in.** Adding SUE to CE raises the baseline R² by about 0.005 (0.071 to 0.076 on day 0, pooled) and lowers the LLM's ΔR² by about the same: Gemini 0.058 to 0.054, Qwen 0.044 to 0.040 on day 0; 0.062 to 0.058 and 0.049 to 0.044 over t−1…t+1. Every interval, in every quarter and window, is still above 0. Part of the small drop is the sample: the 2% of calls without SUE are left out.

- **The measurement holds in every quarter, for both models.** The LLM adds to CE in all four quarters and both windows, and every 99% interval is above 0. Pooled, Qwen adds 0.044 on day 0 and 0.049 over t−1…t+1; Gemini adds 0.058 and 0.062.
- **Gemini is ahead of Qwen in every quarter and window,** by 0.002 to 0.025. The pooled gap (0.014 on day 0, 0.013 over t−1…t+1) is about the width of half an interval, so it is suggestive rather than settled. Most of it is Q1 (0.046 against 0.026) and Q3 (0.072 against 0.050).
- **The three-day window gives the same answer as day 0,** slightly larger (by 0.001 to 0.010 per quarter). So the day-0 result is not an artifact of event-date timing: widening the window to catch releases dated a day early or late does not lose the effect.
- **Q1 is weaker for Qwen:** ΔR² 0.026 to 0.027, about half of Q2 to Q4, with an interval that still excludes 0. Gemini's Q1 (0.046) is close to its other quarters, so the Q1 dip is mostly Qwen's. For Qwen, Q4, the quarter all earlier sections use, is the strongest; for Gemini it is Q3.
- **Check against earlier sections:** Qwen's Q4 day-0 ΔR² is 0.054, against 0.055 in [`llm_results.ipynb`](src/llm_based_earnings_surprise_ntam/further_study/llm_results.ipynb) (raw score instead of its rank) and 0.053 in section 7.6 (Compustat-panel sample). Gemini's 0.063 compares with 0.061 there.

```bash
uv run python scripts/llm_ead_r2.py out                                   # baseline: CE (sue)
uv run python scripts/build_sue_ts.py                                     # time-series SUE (WRDS, once)
uv run python scripts/llm_ead_r2.py out --baseline sue sue_ts \
    --extra data/processed/sue_ts_20250101_20251231_us.parquet            # baseline: CE + SUE
```

Reads the final dataset and the LLM files for the period in `config.yaml` (set to 2025-01-01 to 2025-12-31 for the table above): `llm_merged_<period>.parquet` for Sean's Qwen run and every run in `llm_scores.parquet` with at least 500 calls. Pulls CRSP daily returns once and caches them in `data/interim/crsp_daily_<period>.parquet`. Writes `out/llm_ead_r2_results.csv` (baseline CE; another baseline writes `out/llm_ead_r2_results_<baseline>.csv`, e.g. `_sue_sue_ts`), one row per run, window and quarter (plus pooled), with the interval. Quarters where a run has fewer than 1,000 events (a run still in progress) are left out (`--min-quarter`).

**Limits:**
- **The CE + SUE baseline drops the 2.1% of calls without time-series SUE** (fewer than 6 of the 8 prior seasonal EPS changes in Compustat, or no match), so its sample is not exactly the CE-only sample.
- **Qwen's sample is Sean's run joined to this pipeline build:** 7 in-sample calls have no Qwen score and 6 Qwen calls are not in this build's sample (the joint-call company assignment of step 1 picks differently between pulls).
- **CRSP daily ends 2025-12-31,** so an event on that date would have no t+1. No event in the sample is dated that late (the last is 2025-12-24).

### 7.8 Narrative surprise and Fama-MacBeth at 1, 3 and 6 months (NTAM proposal #1)

*Does the LLM score, or the part of it the earnings numbers don't explain, predict returns after the announcement, once CE, SUE and the announcement return are controlled for?* Section 7.7 asks whether the score measures the news on the announcement days; this asks whether anything is left to earn afterwards. All four quarters of 2025.

**Three inputs, built for this test:**

| Input | What | Script |
|---|---|---|
| SUE (`sue_ts`) | Bernard and Thomas (1990): (EPS − EPS four quarters earlier) / standard deviation of that change over the prior 8 quarters. Compustat `fundq` basic EPS before extraordinary items, split-adjusted; at least 6 of the 8 prior changes required; only past quarters in the denominator. Matched to calls by gvkey and fiscal period end (within 15 days). **97.9%** of the 10,305 in-sample calls (97.4% to 98.2% by quarter); rank correlation **0.25** with CE; median 0.12, 1st/99th percentiles −6.5 / 4.5 | `build_sue_ts.py` |
| Narrative surprise | Inside each quarter, rank(LLM) regressed on rank(CE), rank(SUE) and rank(CAR t−1…t+1); the residual. A separate fit per quarter, so no later quarter enters. The three explain **15%** of the LLM score's rank variance (Gemini 14.6%, Qwen 14.8%; 10% in Q1 to 18% in Q3); SUE and the CAR correlate more with the score (0.22 to 0.34) than CE does (0.15 to 0.21) | `narrative_surprise.py` |
| Price panel | Section 7.2's Compustat panel rebuilt from scratch for **2024-11-01 to 2026-04-30** (373 trading days, 6.28M rows, 21,371 securities), with section 7.2's rules and code, because Hazel's panel starts 2025-09-02. Checks: truncation test 0 mismatches in 350,993 rows (leaky control caught); own cap-weighted market vs VTI correlation **0.998**; day-0 returns of the calls vs CRSP correlation **0.999**, 99.9% within 10 bp | `build_price_panel.py` |

**Regressions:** Xiao's `fama_macbeth()` from `scripts/factor_backtest.py`, unchanged. On each trading day, the daily returns of stocks that are *a*…*b* trading days after their call are regressed on standardized within-day ranks of the regressors plus log market cap; the slopes are averaged over days, with Newey-West t (5 lags). Entry is day 1, so the day-0 reaction is never earned. Events: in-sample calls with a transcript by the day-0 close, US common stocks on NYSE, AMEX or Nasdaq, with every regressor: **8,940** for Gemini, 8,937 for Qwen. The panel ends 2026-04-30, so 7,147 of them reach day 126.

**Gemini 2.5 Flash-Lite, own summaries.** Slope in bp per day per 1 SD of the rank (Newey-West t):

| Model | Slope on | 1M (days 1–21) | 3M (1–63) | 6M (1–126) | Months 2–3 (22–63) | Months 4–6 (64–126) |
|---|---|---|---|---|---|---|
| LLM | LLM | +1.05 (+0.52) | +1.50 (+1.02) | +0.53 (+0.42) | +1.12 (+0.75) | +0.19 (+0.15) |
| LLM + CE + SUE + CAR | LLM | +0.11 (+0.05) | +0.59 (+0.42) | +0.06 (+0.05) | +0.89 (+0.63) | −0.02 (−0.01) |
| Narrative | narrative | −0.12 (−0.06) | +0.57 (+0.41) | −0.07 (−0.06) | +0.87 (+0.64) | −0.22 (−0.20) |
| Narrative + CE + SUE + CAR | narrative | −0.02 (−0.01) | +0.42 (+0.32) | −0.09 (−0.08) | +0.74 (+0.56) | −0.24 (−0.21) |
| | CE | −0.10 (−0.07) | −1.78 (−1.57) | −0.62 (−0.88) | −1.89 (−1.46) | −0.05 (−0.05) |
| | SUE | −0.76 (−0.51) | +1.40 (+1.14) | +0.22 (+0.26) | +1.23 (+0.95) | +0.25 (+0.29) |
| | CAR t−1…t+1 | +4.73 (+2.56) | **+3.27 (+3.01)** | +1.95 (+2.53) | +0.84 (+0.76) | +0.62 (+0.81) |

**Qwen, own summaries:** LLM alone +0.86 (+0.52) at 3M; with the controls, the LLM's slope is between −0.95 and −0.03 and the narrative's between −0.98 and −0.05 at every horizon, all |t| < 0.6. The controls' slopes are within 0.3 bp of Gemini's.

- **Nothing in the LLM score predicts returns after day 1, at any horizon.** For both models, the raw score and the narrative surprise have |t| ≤ 1.1 in every window, alone or with the controls, and the slopes are close to zero (at most 1.5 bp a day). The score's information is in the announcement-day price (section 7.7), not after it.
- **The announcement return is the one variable that drifts:** stocks with a higher CAR t−1…t+1 keep outperforming, +4.7 bp a day over month 1 (t 2.6) and +3.3 over months 1–3 (t 3.0, the only |t| ≥ 3). The drift is in month 1; months 2–3 and 4–6 are insignificant. CE and SUE add nothing once the CAR is in (|t| ≤ 1.7).
- **This matches the Q4 factor backtest** (`docs/factor_backtest`, section 8), where the LLM's slope was small and insignificant once SUE (= CE) was in, now on four quarters and with SUE and the CAR as well.
- Gemini scoring Qwen's summaries covers Q4 only (2,234 calls, 60 to 134 daily cross-sections) and is in the CSV, not here: too few days for these windows.

```bash
uv run python scripts/build_sue_ts.py                                          # SUE (WRDS, once)
uv run python scripts/narrative_surprise.py                                    # narrative surprise
uv run python scripts/build_price_panel.py pull data/raw/comp_secd_2025        # WRDS, once
uv run python scripts/build_price_panel.py build data/raw/comp_secd_2025 data/processed_panel_2025
uv run python scripts/llm_fama_macbeth.py data/processed_panel_2025 out
```

Writes `data/processed/sue_ts_<period>.parquet`, `data/processed/narrative_surprise_<period>.parquet` (one row per call and scoring run), the panel folder (licensed, under the ignored `data/`), and `out/llm_fama_macbeth.csv` (every run, window, model and regressor).

**Limits:**
- **One year, 248 to 322 daily cross-sections per window,** most of them in the four reporting seasons. Insignificant here is not the same as zero, but the point estimates are also small.
- **Daily cross-sections mix stocks at different points of their window,** as in the factor backtest; the per-event view (CAR paths by fifth of the score) is in the factor backtest's section 3, for Q4.
- **Compustat `fundq` is as currently reported,** so a restated EPS can differ slightly from what investors saw at the time.
- **The panel's `events_baseline`** holds this pipeline's matched calls, not every I/B/E/S announcement as in Hazel's file; this test only uses the calls.

#### Full 2025

Section 7.6 is one quarter. This repeats it on every in-sample 2025 call, with Austin's full-year panel and scores (10,304 events for Qwen, 10,296 for Gemini; each on its own summaries, no transcript-timing filter, industry from the panel's SIC on the event date).

**Result (all of 2025):** the pattern holds, more softly. Business equipment, health and manufacturing gain the most from the LLM (ΔR² 0.085 for Gemini in health, 0.084 in business equipment), and **financials the least of the large industries (0.022, intervals 0.010 to 0.039)**, the largest industry; a few small industries are lower still (telecom 0.006 on 164 events, with a wide interval). Financials are not zero, though, and the Q4 reading that in health nearly all the explained variation came from the LLM does not survive.

| Industry | Events | Surprise R² | ΔR² Qwen, own summaries | ΔR² Gemini, own summaries |
|---|---|---|---|---|
| All | 10,304 | 0.071 | 0.044 [0.034, 0.055] | 0.058 [0.048, 0.069] |
| Money | 2,254 | 0.108 | **0.015** [0.004, 0.031] | **0.022** [0.010, 0.039] |
| BusEq | 1,921 | 0.044 | **0.055** [0.032, 0.083] | **0.084** [0.057, 0.116] |
| Hlth | 1,403 | 0.062 | **0.077** [0.046, 0.111] | **0.085** [0.053, 0.124] |
| Other | 1,324 | 0.064 | 0.062 [0.036, 0.097] | 0.080 [0.047, 0.120] |
| Manuf | 848 | 0.131 | 0.067 [0.032, 0.110] | 0.083 [0.039, 0.142] |
| Shops | 842 | 0.109 | 0.024 [0.005, 0.056] | 0.034 [0.011, 0.071] |
| NoDur | 416 | 0.090 | 0.044 [0.010, 0.106] | 0.060 [0.017, 0.121] |
| Enrgy | 379 | 0.092 | 0.037 [0.005, 0.090] | 0.039 [0.007, 0.097] |
| Utils | 267 | 0.039 | 0.050 [0.004, 0.128] | 0.061 [0.010, 0.153] |
| Chems | 251 | 0.073 | 0.030 [0.001, 0.094] | 0.030 [0.000, 0.105] |
| Durbl | 235 | 0.085 | 0.057 [0.007, 0.164] | 0.080 [0.016, 0.193] |
| Telcm | 164 | 0.024 | 0.000 [0.000, 0.043] | 0.006 [0.000, 0.076] |

Events and surprise R² are Qwen's sample; Gemini's differs by up to eight events. Paired 99% bootstrap intervals, 1,000 resamples.

ΔR² by quarter, the three industries Q4 rested on (no intervals: 330 to 570 events each):

| Run | Industry | 2025 Q1 | 2025 Q2 | 2025 Q3 | 2025 Q4 |
|---|---|---|---|---|---|
| Qwen, own summaries | Business equipment | 0.040 | 0.027 | 0.057 | 0.112 |
| Qwen, own summaries | Health | 0.024 | 0.103 | 0.100 | 0.079 |
| Qwen, own summaries | Money | 0.012 | 0.015 | 0.030 | 0.005 |
| Gemini, own summaries | Business equipment | 0.071 | 0.054 | 0.091 | 0.133 |
| Gemini, own summaries | Health | 0.037 | 0.083 | 0.125 | 0.074 |
| Gemini, own summaries | Money | 0.028 | 0.014 | 0.043 | 0.010 |

- **Financials are the weakest large industry, and business equipment and health the strongest.** Gemini's financials interval (0.010 to 0.039) is below the lower bounds of business equipment (0.057) and health (0.053); Qwen's (0.004 to 0.031) is below health's (0.046).
- **In every quarter and for both models, business equipment and health are above financials.** The ordering of the two high industries moves around: for Qwen business equipment is 0.027 in Q2 and 0.112 in Q4, health 0.024 in Q1.
- **Two Q4 readings change.** Financials are small but not zero (0.015 for Qwen, 0.022 for Gemini), and in health the surprise explains 0.062 of day-0 returns over the year, not the 0.009 of Q4, so the LLM is not the only source of explained variation there.
- **Business equipment is weaker over the year for both runs:** Qwen 0.055 against 0.106 in Q4, Gemini 0.084 against 0.132. The Q4 gain in this industry was partly the quarter.
- **This is day 0 only, and not tradable.** It says where the LLM explains the announcement reaction better than the surprise, not where it earns after the call; the tradable test is in [`full_year_results.md`](docs/factor_backtest/full_year_results.md) and section 9.

```bash
python scripts/llm_industry_r2_2025.py <scores parquet> <gemini scores parquet> <folder with prices_clean> out
```

Writes `llm_industry_r2_2025.csv`, one row per run, industry and quarter. Inputs are Austin's full-year `prices_clean.parquet`, Sean's Qwen scores (with `r_abn`, `sue` and `gvkey`) and Austin's Gemini scores, outside the repo.

**Limits:** SIC is the panel's value on the event date, not checked to be point-in-time; the industries under about 400 events have wide intervals; Gemini on Qwen's summaries is not scored for the full year, so only the two own-summary runs appear.

## 8. Look-ahead checks

### 8.0 Gemini before vs. after its training cutoff

*Does Gemini 2.5 Flash-Lite look better on calls from its training period?* Gemini's training data runs to **2025-01-31** (OpenRouter's `knowledge_cutoff` for `google/gemini-2.5-flash-lite`). For calls in 2023-2024 it may have read how the stock moved afterwards, even with the anonymized text (section 5 of `LLM_README.md`). If it remembers, its score should line up with returns better before the cutoff than after, and most of all with returns the call could not have predicted: days +21 to +60. Gemini only, on its own summaries (plain prompt). The requests had no web search: no `:online` model, `web` plugin or tools (see `llm_common.chat`).

| Decision | What we do |
|---|---|
| Events | The estimation sample (`in_sample`) of the 2023, 2024 and 2025 datasets, scored by Gemini: **24,806** calls. **Before:** 2023 Q3 – 2024 Q4, **14,503** (Q3 2023 is the latest 1,372 calls of the quarter, where the backfill budget ran out). **After:** 2025-02-01 – 2025-12-31, **9,853**. The **450** January 2025 calls sit on the cutoff and are left out of both pooled periods (kept in the per-quarter charts; with them, the after-cutoff R² and correlations move by at most 0.002 and the long-short spreads by at most 0.17 points) |
| Returns | Against VTI. **Day 0:** `r_abn` (step 5). **Days −1…+1, +1…+20, +21…+60:** CRSP daily (`crsp.dsf_v2`) minus VTI, summed over trading days; missing if any day is missing. CRSP ends 2025-12-31, so the late-2025 calls drop out of the later windows: days +21…+60 have 14,480 events before and 7,255 after (no Q4 2025) |
| Measures | Percentile ranks inside each calendar quarter, as in step 6 and section 7.7. **Added R²:** R²(return ~ CE + LLM) − R²(return ~ CE). **Rank correlation (IC)** of the score with the return. **Partial IC:** the same after the score's rank is residualized on the CE and days −1…+1 ranks (the part of the score the numbers and the announcement reaction don't explain). **Long-short:** mean return of the top fifth of the score minus the bottom fifth (fifths inside each quarter, returns winsorized at 1/99%), in % |
| Interval | 95% bootstrap, 500 resamples of **reporting weeks** inside each quarter (calls of one week share market moves, so resampling single calls would make the intervals too narrow), and the same for the after-minus-before gap |
| Benchmark | CE's own R², in the same chart: if the market rewards news differently in one year, CE moves too |

![Day-0 added R² by quarter](docs/cutoff/cutoff_by_quarter.png)

![Before vs. after, pooled](docs/cutoff/cutoff_before_after.png)

![After-announcement correlation by quarter](docs/cutoff/cutoff_drift_by_quarter.png)

![Score distribution](docs/cutoff/cutoff_scores.png)

**Pooled, before → after, and the gap [95% interval]:**

| Measure | Window | Before | After | After − before |
|---|---|---|---|---|
| Added R² over CE | Day 0 | 0.064 | 0.058 | −0.006 [−0.019, +0.008] |
| | Days −1…+1 | 0.071 | 0.063 | −0.008 [−0.024, +0.007] |
| R² of CE alone | Day 0 | 0.086 | 0.070 | −0.016 [−0.036, +0.001] |
| Rank correlation | Day 0 | 0.309 | 0.286 | −0.023 [−0.055, +0.006] |
| | Days +1…+20 | 0.068 | 0.027 | **−0.041 [−0.088, −0.003]** |
| | Days +21…+60 | 0.063 | 0.039 | −0.024 [−0.071, +0.017] |
| Partial rank correlation | Days +1…+20 | 0.022 | −0.011 | −0.033 [−0.078, +0.004] |
| | Days +21…+60 | 0.046 | 0.043 | −0.003 [−0.046, +0.039] |
| Top − bottom fifth (%) | Day 0 | 9.04 | 9.75 | +0.71 [−0.65, +1.81] |
| | Days +1…+20 | 1.96 | 1.15 | −0.81 [−2.24, +0.41] |
| | Days +21…+60 | 2.43 | 1.07 | −1.36 [−3.13, +0.47] |

- **On the announcement, Gemini is as good after its cutoff as before.** Its added R² over CE is 0.064 before and 0.058 after (gap −0.006, interval across 0), and the long-short spread on day 0 is slightly *larger* after (9.75% vs 9.04%). By quarter, the after-cutoff values (0.046 to 0.072) overlap the before-cutoff range (0.052 to 0.090); only 2025 Q1, the quarter with the cutoff in it, is below it. CE's own R² falls by more (0.086 to 0.070), so the small dip is the market, not the model. The 2025 results of sections 7.7 and 7.8 are not flattered by look-ahead.
- **No sign of memorized outcomes in days +21…+60,** the window the call can't explain. With CE and the announcement reaction taken out, the score's correlation with days +21…+60 is the same before and after (0.046 vs 0.043, gap −0.003). A model recalling later returns would show it before the cutoff only.
- **The one gap is days +1…+20:** correlation 0.068 before and 0.027 after, the only interval that excludes 0, and only just (upper end −0.003). By quarter it is noisy on both sides (2023 Q4 −0.04, 2025 Q2 +0.08), and once CE and the announcement reaction are removed the gap is no longer significant (−0.033 [−0.078, +0.004]). It fits a weaker post-announcement drift in 2025 as well as memory; with four after-cutoff quarters it can't be told apart. Worth re-checking once 2026 calls are scored.
- **Scores are calibrated alike.** The mean prediction is 0.55 before and 0.58 after, with 63% vs 67% of calls above 0.5. Gemini answers on a 0.05 grid and uses the same dozen values in both periods. It isn't more confident, or more extreme, on calls it may have seen.
- **A difference from section 7.8:** here the score's residual has a positive correlation with days +21…+60 in both periods (0.04 to 0.05), while 7.8's Fama-MacBeth slopes are insignificant. They measure different things: this is an equal-weighted rank correlation in event time, while 7.8 uses daily calendar-time cross-sections with log market cap and the day 1-21 window. Small stocks and the clustering of reporting weeks can drive the event-time number. Since it's present after the cutoff too, it isn't look-ahead either way.

```bash
uv run doit start=2024-01-01 end=2024-12-31                 # yearly datasets (WRDS)
uv run doit start=2023-01-01 end=2023-12-31
uv run python scripts/llm_backfill.py                       # Gemini summaries + scores, newest first, within budget
uv run python scripts/llm_cutoff_compare.py out             # CRSP daily once per year, then the charts
```

Writes `out/llm_cutoff_compare.csv` (every measure, window and period, plus each quarter, with intervals; the `after_incl_jan` rows keep January 2025) and `docs/cutoff/cutoff_*.png`. CRSP daily is cached in `data/interim/crsp_daily_cutoff_<year>.parquet`.

**Limits:**
- **Market conditions differ between the periods,** so not every difference is look-ahead. The test reads the LLM's edge *relative to CE* in each period, and the per-quarter spread of the before-cutoff values, as the yardstick.
- **Anonymization stays on in both periods,** so this tests what gets through it. It doesn't show what Gemini would do with company names and dates in the text.
- **Four after-cutoff quarters, and three for days +21…+60.** The intervals on the after-announcement windows are wide; a gap of about 0.04 in correlation is the smallest this sample can detect.
- **Q3 2023 is only partly scored** (its latest calls), so its per-quarter bar is not a full quarter.

## 9. Stage gate 2: costs and capacity

Sections 6 and 7 are gross of costs: every return above assumes a fill at the close and no spread. Stage gate 2 asks what is left of the long-only book after trading costs, and how much money it can take. This section runs the top fifth of each signal as a long-only portfolio on the engine of `scripts/factor_backtest.py`, charges a bid-ask spread and a market-impact cost on every trade, and finds the fund size at which the net return falls to zero. It uses the full-2025 sample of [`full_year_results.md`](docs/factor_backtest/full_year_results.md) and the Q4 2025 sample of the dashboard.

**Result:** net of costs the long-only book earns about nothing over 2025. Held for days 1–5 and compared with every announcer, it is −6.7 bp a day for the surprise, +0.7 for Gemini and −7.2 for the combination across all stocks (|t| ≤ 1.1), and +1.1, −2.7 and −4.3 at $2bn and above. **Q4 alone looks tradable (+21.0 bp a day, t 3.2, for the combination), but it is the strongest quarter of the year.** Under the estimated cost model (spread plus square-root impact) the capacity is zero in every 2025 cell at $2bn and up, and about $11–21M at $10bn and up, on very few days. Xiao's open-entry rule has the best gross edge but costs as much as it earns ([open entry](#open-entry-xiaos-first-chance-rule-call-by-call)). The break-even cost, which needs no cost model, is above the costs only at $10bn and up in 2025; a cost screen helps the surprise a little; and the bootstrap intervals on the capacity are wide ([break-even and intervals](#break-even-cost-cost-screens-and-uncertainty)).

The method is in `scripts/long_only_costs.py`, with the spreads from `scripts/estimate_spreads.py`, the open-entry test in `scripts/open_entry_costs.py`, the holding-rule tests in `scripts/holding_rules.py` and the intervals in `scripts/capacity_bootstrap.py`.

### How to run it

```bash
python scripts/estimate_spreads.py <spreads.parquet> --raw <trrqq csv> <omakcq csv>          # once; the first file wins on shared days
python scripts/long_only_costs.py <panel> <raw folder> <out> --pipeline <pipeline parquet> \
    --llm <llm_scores.parquet> --llm-qwen <llm parquet> --spreads <spreads.parquet>
python scripts/long_only_costs.py ... --impact-k 0.5      # and 2; and --spread ar for Abdi-Ranaldo
python scripts/open_entry_costs.py <panel> <raw folder> <out> --pipeline ... --spreads ... --raw-csv <trrqq csv> <omakcq csv>
python scripts/holding_rules.py buffer|smooth <panel> <raw folder> <out csv> --pipeline ... --spreads ...
python scripts/capacity_bootstrap.py <panel> <raw folder> <out> --pipeline ... --spreads ...          # intervals
python scripts/long_only_costs.py ... --spread-mult 1.5     # and 2: wider spreads at the call
```

The inputs are the ones of `factor_backtest.py`, plus the spreads. The panel and the two raw Compustat daily exports (the only files with daily high, low and open) are licensed WRDS data, so they stay outside the repo; the scripts refuse paths inside it. Austin's full-2025 panel and Gemini scores, and Sean's Qwen scores, are the inputs of the full-year run; Hazel's Q4 panel is the input of the Q4 run.

### The trade

| Decision | What we do | Why |
|---|---|---|
| Portfolio | **Long the top fifth** of the signal, capped value weights (NYSE 80th percentile), at least 30 names a day, held over event days 1–5, 1–20, or for the month after formation. The long-short is written alongside | The engine of factor_backtest.py, so the gross numbers match it. A fund long-only is the case NTAM asked about |
| Universes | All protocol stocks, or only a market cap of at least **$2bn** or **$10bn** the day before the event, sorted into fifths inside that universe | Small stocks carry the gross edge and the cost |
| Benchmarks | **Every announcer** in the same universe over the same window (no selection); also VTI and the capped value-weighted index of the universe | The announcer benchmark isolates what the sort adds. Costs are charged to the book only: the benchmarks are gross |
| Trades | Every change of weight between two days: entrants bought, exits sold, the rest trimmed so the leg stays fully invested. Moving into the benchmark is free | Turnover is the source of the cost |
| Fixed costs | **5 / 10 / 25 bp a side** for ≥ $10bn / $2–10bn / < $2bn | A flat assumption NTAM can replace |
| Estimated costs | Per stock and trade: **half the bid-ask spread + k × daily volatility × √(traded dollars ÷ average dollar volume)**, k = 1 | The square-root impact law: the cost per dollar rises with the fund size. Spread, volatility (last 21 days) and volume (`adv_lag1`) are all known before the trade |
| Spreads | **Corwin-Schultz** from Compustat daily high and low (Abdi-Ranaldo as a check), as a point-in-time estimate from the previous 21 two-day windows (at least 10); filled with the day's median in the same size band when missing, and carried forward at most 10 days | No quote data in the files. The share filled is reported by the script |
| Capacity | The fund size at which the net active return is zero: (gross − S) ÷ I, squared, where cost = S + √AUM × I | Zero when the gross edge is below the spread cost |
| Statistics | Mean daily active return in bp, Newey-West t with 5 lags, over the days the leg trades | As factor_backtest.py |

**Spreads, as a check.** Median Corwin-Schultz and Abdi-Ranaldo spread on the event day of the 9,084 calls of the 2025 backtest, by size band:

| Size band | Calls | Corwin-Schultz (bp) | Abdi-Ranaldo (bp) | Missing, Corwin-Schultz |
|---|---|---|---|---|
| < $2bn | 4,112 | 34.1 | 82.2 | 0.0% |
| $2–10bn | 2,663 | 18.9 | 54.7 | 0.0% |
| ≥ $10bn | 2,309 | 13.9 | 43.6 | 0.0% |

The bands are in the expected order, but both estimators run high for large caps, where quoted spreads are a few bp: Corwin-Schultz is biased up on event days, and Abdi-Ranaldo is wider still. The script's own summary table covers every security in the raw files, including stocks outside the protocol universe, so the table above uses the backtest's calls only.

### Results: full 2025

Long-only top fifth minus every announcer, net of **fixed** costs, bp a day (t-statistic):

| Signal | Hold | All stocks | ≥ $2bn | ≥ $10bn |
|---|---|---|---|---|
| SUE | days 1–5 | −6.7 (−1.1) | +1.1 (0.2) | +9.1 (0.9) |
| SUE | days 1–20 | +5.5 (1.5) | +1.0 (0.4) | +2.7 (1.1) |
| SUE | month | +0.2 (0.0) | +7.0 (3.5) | +3.6 (1.6) |
| LLM (Gemini) | days 1–5 | +0.7 (0.1) | −2.7 (−0.5) | +7.4 (2.5) |
| LLM (Gemini) | days 1–20 | +0.1 (0.0) | −1.9 (−0.6) | +2.2 (0.6) |
| LLM (Gemini) | month | +0.9 (0.3) | +0.1 (0.0) | −1.5 (−0.4) |
| LLM (Qwen) | days 1–5 | −7.6 (−1.5) | −1.3 (−0.3) | +3.2 (1.0) |
| LLM (Qwen) | days 1–20 | −1.1 (−0.4) | −1.3 (−0.5) | +0.7 (0.2) |
| LLM (Qwen) | month | +1.6 (0.5) | −0.9 (−0.4) | −0.5 (−0.2) |
| LLM beyond SUE | days 1–5 | +1.1 (0.2) | −1.4 (−0.3) | +9.6 (4.1) |
| LLM beyond SUE | days 1–20 | +0.3 (0.1) | −1.8 (−0.6) | +2.0 (0.5) |
| LLM beyond SUE | month | +0.3 (0.1) | −0.9 (−0.3) | −0.9 (−0.3) |
| Combo (LLM + SUE) | days 1–5 | −7.2 (−1.1) | −4.3 (−0.8) | +7.8 (1.5) |
| Combo (LLM + SUE) | days 1–20 | −0.6 (−0.2) | −0.7 (−0.2) | +2.0 (0.7) |
| Combo (LLM + SUE) | month | +1.5 (0.5) | +0.8 (0.4) | −1.2 (−0.5) |

The leg trades only on days with at least 30 names. For days 1–5 that is 98 days of 2025 in all stocks, 72 at $2bn and up and 21 at $10bn and up (SUE), so the ≥ $10bn cells rest on very few days. The significant cell is **+7.0 (3.5)**: the surprise held a month at $2bn and up.

**Q4 2025**, days 1–5 and the month, same measure:

| Signal | Hold | All stocks | ≥ $2bn | ≥ $10bn |
|---|---|---|---|---|
| SUE | days 1–5 | +19.6 (2.5) | +12.8 (1.7) | n/a |
| SUE | month | −10.1 (−1.0) | +10.8 (3.6) | +11.8 (3.4) |
| LLM (Gemini) | days 1–5 | +13.4 (2.2) | +8.0 (1.3) | n/a |
| LLM (Gemini) | month | −0.5 (−0.1) | −0.3 (−0.1) | +1.0 (0.2) |
| LLM (Qwen) | days 1–5 | −0.7 (−0.1) | n/a | n/a |
| LLM (Qwen) | month | +0.5 (0.1) | +1.4 (0.3) | +2.3 (0.4) |
| LLM beyond SUE | days 1–5 | +15.4 (2.2) | +6.5 (1.1) | n/a |
| LLM beyond SUE | month | −5.9 (−1.4) | −0.1 (−0.0) | +2.3 (0.5) |
| Combo (LLM + SUE) | days 1–5 | +21.0 (3.2) | +19.6 (5.4) | n/a |
| Combo (LLM + SUE) | month | −2.2 (−0.4) | +3.8 (1.4) | +5.1 (1.3) |

n/a: fewer than 15 days with 30 names, so no t-statistic.

### Costs, turnover and capacity

Days 1–5, long-only top fifth vs announcers. Cost is per side and includes impact at $10M; capacity is the fund size in $M at which the net active return reaches zero:

| | | All stocks | ≥ $2bn | ≥ $10bn |
|---|---|---|---|---|
| 2025 | SUE: cost bp, net bp, capacity $M | 36 / −20.7 / 0 | 22 / −6.5 / 0 | 18 / +1.9 / 21 |
| 2025 | LLM (Gemini): cost bp, net bp, capacity $M | 20 / −6.5 / 0 | 18 / −8.9 / 0 | 18 / +0.1 / 11 |
| 2025 | LLM (Qwen): cost bp, net bp, capacity $M | 18 / −14.1 / 0 | 18 / −7.3 / 0 | 16 / −2.6 / 0 |
| 2025 | LLM beyond SUE: cost bp, net bp, capacity $M | 20 / −6.2 / 0 | 18 / −7.7 / 0 | 19 / +1.6 / 20 |
| 2025 | Combo (LLM + SUE): cost bp, net bp, capacity $M | 28 / −18.4 / 0 | 19 / −10.9 / 0 | 18 / +1.2 / 18 |
| Q4 | SUE: cost bp, net bp, capacity $M | 34 / +6.3 / 22 | 19 / +6.3 / 51 | 17 / n/a / n/a |
| Q4 | LLM (Gemini): cost bp, net bp, capacity $M | 21 / +5.6 / 38 | 17 / +2.2 / 28 | 19 / n/a / n/a |
| Q4 | LLM (Qwen): cost bp, net bp, capacity $M | 17 / −6.7 / 0 | 17 / n/a / n/a | 17 / n/a / n/a |
| Q4 | LLM beyond SUE: cost bp, net bp, capacity $M | 21 / +7.4 / 48 | 18 / +0.5 / 13 | 19 / n/a / n/a |
| Q4 | Combo (LLM + SUE): cost bp, net bp, capacity $M | 33 / +5.7 / 19 | 18 / +13.6 / 213 | 19 / n/a / n/a |

The book turns over **0.28** of itself a day in all stocks (0.25 at $2bn and up). The estimated cost per side is 36 bp for the surprise in all stocks and about 19 bp at $2bn and up at $10M, against 5 to 25 bp in the fixed model.

**Sensitivity of the capacity** (days 1–5, $M; zero where the gross edge does not cover the spread):

| Sample | Universe | Signal | Base (k = 1, Corwin-Schultz) | k = 0.5 | k = 2 | Abdi-Ranaldo |
|---|---|---|---|---|---|---|
| 2025 | ≥ $2bn | SUE | 0 | 0 | 0 | 0 |
| 2025 | ≥ $2bn | LLM (Gemini) | 0 | 0 | 0 | 0 |
| 2025 | ≥ $2bn | LLM (Qwen) | 0 | 0 | 0 | 0 |
| 2025 | ≥ $2bn | LLM beyond SUE | 0 | 0 | 0 | 0 |
| 2025 | ≥ $2bn | Combo (LLM + SUE) | 0 | 0 | 0 | 0 |
| 2025 | ≥ $10bn | SUE | 21 | 84 | 5 | 0 |
| 2025 | ≥ $10bn | LLM (Gemini) | 11 | 42 | 3 | 0 |
| 2025 | ≥ $10bn | LLM (Qwen) | 0 | 2 | 0 | 0 |
| 2025 | ≥ $10bn | LLM beyond SUE | 20 | 78 | 5 | 0 |
| 2025 | ≥ $10bn | Combo (LLM + SUE) | 18 | 73 | 5 | 0 |
| Q4 | ≥ $2bn | SUE | 51 | 203 | 13 | 1 |
| Q4 | ≥ $2bn | LLM (Gemini) | 28 | 113 | 7 | 0 |
| Q4 | ≥ $2bn | LLM (Qwen) | 0 | 0 | 0 | 0 |
| Q4 | ≥ $2bn | LLM beyond SUE | 13 | 53 | 3 | 0 |
| Q4 | ≥ $2bn | Combo (LLM + SUE) | 213 | 851 | 53 | 42 |

Capacity falls roughly with 1/k², as the formula says. Abdi-Ranaldo, which gives wider spreads here, takes it to zero in most cells.

### Break-even cost, cost screens and uncertainty

**Break-even cost.** The cost per side at which the net active return is zero (gross active return over the traded amount) needs no cost model. Days 1–5, long-only top fifth vs announcers, bp per side:

| Sample | Signal | Universe | Break-even | Fixed model | Estimated, $10M |
|---|---|---|---|---|---|
| 2025 | SUE | All stocks | 0.0 | 11.7 | 36.1 |
| 2025 | SUE | ≥ $2bn | 9.3 | 7.3 | 21.5 |
| 2025 | SUE | ≥ $10bn | 21.7 | 5.1 | 18.2 |
| 2025 | LLM (Gemini) | All stocks | 8.6 | 7.4 | 20.0 |
| 2025 | LLM (Gemini) | ≥ $2bn | 1.2 | 6.3 | 17.9 |
| 2025 | LLM (Gemini) | ≥ $10bn | 18.7 | 5.0 | 18.5 |
| 2025 | Combo (LLM + SUE) | All stocks | −3.4 | 9.1 | 28.2 |
| 2025 | Combo (LLM + SUE) | ≥ $2bn | −1.6 | 6.7 | 19.2 |
| 2025 | Combo (LLM + SUE) | ≥ $10bn | 20.0 | 5.0 | 17.6 |
| Q4 | SUE | All stocks | 44.1 | 11.6 | 33.7 |
| Q4 | SUE | ≥ $2bn | 30.0 | 6.8 | 18.6 |
| Q4 | SUE | ≥ $10bn | 75.7 | 5.1 | 17.1 |
| Q4 | LLM (Gemini) | All stocks | 30.1 | 7.3 | 20.5 |
| Q4 | LLM (Gemini) | ≥ $2bn | 21.3 | 6.0 | 17.2 |
| Q4 | LLM (Gemini) | ≥ $10bn | 47.2 | 5.0 | 18.8 |
| Q4 | Combo (LLM + SUE) | All stocks | 41.7 | 9.3 | 32.9 |
| Q4 | Combo (LLM + SUE) | ≥ $2bn | 45.3 | 6.3 | 18.3 |
| Q4 | Combo (LLM + SUE) | ≥ $10bn | 62.3 | 5.0 | 18.8 |

A signal is worth trading only where its break-even is above the cost. In 2025 that holds under both cost models only at $10bn and up (Gemini: 19 bp against 5 fixed and 18 estimated), where the book is live on 46 days, and there only just under the estimated model. In all stocks the break-even for Gemini is 8.6 bp, between the fixed cost (7.4) and the estimated one (20). In Q4 the break-even is well above both models in every cell.

**Cost screens.** A manager would not buy names the signal cannot pay for. Two screens, applied before the fifths are formed (as the size cuts are): average dollar volume of at least $20M, and an estimated one-way cost of at most 15 bp (half the spread plus impact for an equal share of a $10M fund across 100 names). Days 1–5, vs announcers:

| Sample | Universe | Signal | Calls | Net, fixed (t), days | Net, estimated $10M | Capacity $M |
|---|---|---|---|---|---|---|
| 2025 | All stocks | SUE | 9,084 | −6.7 (−1.1), 98d | −20.7 | 0 |
| 2025 | All stocks | LLM (Gemini) | 9,084 | +0.7 (0.1), 92d | −6.5 | 0 |
| 2025 | All stocks | Combo (LLM + SUE) | 9,084 | −7.2 (−1.1), 97d | −18.4 | 0 |
| 2025 | ADV ≥ $20M | SUE | 5,154 | −0.6 (−0.1), 70d | −8.0 | 0 |
| 2025 | ADV ≥ $20M | LLM (Gemini) | 5,154 | −3.0 (−0.6), 76d | −9.1 | 0 |
| 2025 | ADV ≥ $20M | Combo (LLM + SUE) | 5,154 | −4.0 (−0.7), 74d | −10.8 | 0 |
| 2025 | cost ≤ 15 bp | SUE | 2,562 | +6.8 (1.2), 33d | +3.9 | 31 |
| 2025 | cost ≤ 15 bp | LLM (Gemini) | 2,562 | −2.1 (−0.5), 48d | −4.4 | 0 |
| 2025 | cost ≤ 15 bp | Combo (LLM + SUE) | 2,562 | +4.3 (0.7), 41d | +1.6 | 18 |
| Q4 | All stocks | SUE | 2,262 | +19.6 (2.5), 21d | +6.3 | 22 |
| Q4 | All stocks | LLM (Gemini) | 2,262 | +13.4 (2.2), 19d | +5.6 | 38 |
| Q4 | All stocks | Combo (LLM + SUE) | 2,262 | +21.0 (3.2), 21d | +5.7 | 19 |
| Q4 | ADV ≥ $20M | SUE | 1,310 | +13.6 (2.3), 16d | +7.7 | 70 |
| Q4 | ADV ≥ $20M | LLM (Gemini) | 1,310 | +19.6 (2.6), 17d | +12.7 | 159 |
| Q4 | ADV ≥ $20M | Combo (LLM + SUE) | 1,310 | +15.1 (3.4), 16d | +8.3 | 79 |
| Q4 | cost ≤ 15 bp | SUE | 635 | n/a | n/a | n/a |
| Q4 | cost ≤ 15 bp | LLM (Gemini) | 635 | n/a | n/a | n/a |
| Q4 | cost ≤ 15 bp | Combo (LLM + SUE) | 635 | n/a | n/a | n/a |

- **The cost screen helps the surprise, not the LLM.** In 2025 the surprise screened to calls with an estimated cost of at most 15 bp earns +6.8 (1.2) at the fixed costs, +3.9 bp at $10M under the estimated model, with a capacity of 31 $M, on 33 days. Gemini does not improve (−2.1 bp fixed). The dollar-volume screen alone does little.
- **A screen is one more cut.** It keeps about 28% of calls and the book trades on fewer days, so the result is not significant and is one of many we tried.

**How sure are these numbers?** The days the book trades are resampled in 5-day blocks (2,000 draws, `scripts/capacity_bootstrap.py`); the point estimates equal the main table's. Estimated costs at $10M, days 1–5, vs announcers; capacity in $M with its 5th to 95th percentile, and the share of draws with a positive capacity:

| Sample | Universe | Signal | Days | Net, bp [5th, 95th] | Capacity $M [5th, 95th] | Draws with capacity > 0 | Break-even bp [5th, 95th] |
|---|---|---|---|---|---|---|---|
| 2025 | All stocks | SUE | 98 | −20.7 [−32.5, −8.8] | 0 [0, 0] | 10% | 0.0 [−18.9, 16.0] |
| 2025 | All stocks | LLM (Gemini) | 92 | −6.5 [−17.2, +2.9] | 0 [0, 24] | 42% | 8.6 [−11.6, 26.1] |
| 2025 | All stocks | Combo (LLM + SUE) | 97 | −18.4 [−30.2, −7.7] | 0 [0, 0] | 6% | −3.4 [−24.3, 12.7] |
| 2025 | ≥ $2bn | SUE | 72 | −6.5 [−14.2, +2.1] | 0 [0, 20] | 49% | 9.3 [−5.2, 25.5] |
| 2025 | ≥ $2bn | LLM (Gemini) | 76 | −8.9 [−18.9, −2.6] | 0 [0, 1] | 7% | 1.2 [−18.8, 12.3] |
| 2025 | ≥ $2bn | Combo (LLM + SUE) | 74 | −10.9 [−19.4, −2.6] | 0 [0, 1] | 9% | −1.6 [−19.6, 13.5] |
| 2025 | ≥ $10bn | SUE | 21 | +1.9 [−14.7, +22.5] | 21 [0, 689] | 72% | 21.7 [−8.4, 64.2] |
| 2025 | ≥ $10bn | LLM (Gemini) | 46 | +0.1 [−4.4, +6.2] | 11 [0, 91] | 94% | 18.7 [11.8, 29.8] |
| 2025 | ≥ $10bn | Combo (LLM + SUE) | 37 | +1.2 [−8.0, +11.5] | 18 [0, 247] | 81% | 20.0 [3.8, 38.4] |
| 2025 | cost ≤ 15 bp | SUE | 33 | +3.9 [−1.5, +15.1] | 31 [5, 197] | 99% | 19.6 [9.3, 41.9] |
| 2025 | cost ≤ 15 bp | LLM (Gemini) | 48 | −4.4 [−12.4, +3.9] | 0 [0, 50] | 42% | 1.9 [−13.9, 17.9] |
| 2025 | cost ≤ 15 bp | Combo (LLM + SUE) | 41 | +1.6 [−7.1, +12.0] | 18 [0, 175] | 89% | 14.3 [−1.1, 34.6] |
| Q4 | All stocks | SUE | 21 | +6.3 [−8.9, +28.2] | 22 [3, 662] | 100% | 44.1 [26.3, 78.8] |
| Q4 | All stocks | LLM (Gemini) | 19 | +5.6 [−3.1, +11.5] | 38 [0, 159] | 95% | 30.1 [12.2, 38.6] |
| Q4 | All stocks | Combo (LLM + SUE) | 21 | +5.7 [−7.6, +18.5] | 19 [3, 386] | 100% | 41.7 [19.7, 58.4] |
| Q4 | ≥ $2bn | SUE | 16 | +6.3 [+4.8, +23.2] | 51 [39, 802] | 100% | 30.0 [27.0, 72.2] |
| Q4 | ≥ $2bn | LLM (Gemini) | 16 | +2.2 [−2.4, +14.9] | 28 [0, 388] | 96% | 21.3 [12.9, 46.1] |

The table omits cells with fewer than 15 trading days.

- **In 2025 the capacity is zero in most draws for all stocks and at $2bn and up:** 51% to 94% of draws have no positive capacity.
- **The capacity intervals are very wide where it is positive,** from zero to tens or hundreds of millions, because a ratio of sums over a few dozen days is unstable. Quote one number only with its interval.

**Wider spreads at the call.** The model charges the spread known before the event, and spreads at the call are probably wider. A stress multiplies the estimated spread (`--spread-mult`); net bp a day at $10M and capacity in $M, days 1–5, vs announcers:

| Sample | Universe | Signal | Spread × 1 | Spread × 1.5 | Spread × 2 |
|---|---|---|---|---|---|
| 2025 | ≥ $2bn | SUE | −6.5 / 0 | −9.4 / 0 | −12.4 / 0 |
| 2025 | ≥ $2bn | LLM (Gemini) | −8.9 / 0 | −11.6 / 0 | −14.4 / 0 |
| 2025 | ≥ $2bn | Combo (LLM + SUE) | −10.9 / 0 | −13.6 / 0 | −16.4 / 0 |
| 2025 | ≥ $10bn | SUE | +1.9 / 21 | −1.0 / 6 | −4.0 / 0 |
| 2025 | ≥ $10bn | LLM (Gemini) | +0.1 / 11 | −3.1 / 0 | −6.3 / 0 |
| 2025 | ≥ $10bn | Combo (LLM + SUE) | +1.2 / 18 | −1.6 / 3 | −4.5 / 0 |
| Q4 | ≥ $2bn | SUE | +6.3 / 51 | +3.6 / 30 | +1.0 / 14 |
| Q4 | ≥ $2bn | LLM (Gemini) | +2.2 / 28 | −0.7 / 6 | −3.6 / 0 |
| Q4 | ≥ $2bn | Combo (LLM + SUE) | +13.6 / 213 | +10.9 / 151 | +8.1 / 100 |
| Q4 | ≥ $10bn | SUE | n/a / n/a | n/a / n/a | n/a / n/a |
| Q4 | ≥ $10bn | LLM (Gemini) | n/a / n/a | n/a / n/a | n/a / n/a |
| Q4 | ≥ $10bn | Combo (LLM + SUE) | n/a / n/a | n/a / n/a | n/a / n/a |

Each cell is net bp / capacity $M.

- **Wider spreads erase the 2025 large-cap capacity.** At 1.5 times the spread the $10bn-and-up capacity falls from 21 to 6 $M for the surprise, from 11 to 0 for Gemini; at 2 times it is 0 for all three. In Q4, which has a larger gross edge, capacity falls but stays positive at $2bn and up for the surprise and the combination.

### Open entry: Xiao's first-chance rule, call by call

[`docs/factor_backtest/full_year_results.md`](docs/factor_backtest/full_year_results.md) finds that the LLM score pays in the first session after the transcript is out, and recommends buying at the open when the transcript existed by 9:00 New York time, else at the close. That is a one-session round trip, so it is priced call by call (`scripts/open_entry_costs.py`): for each call in the top fifth, the session-1 return minus the mean session-1 return of all calls in the same sample, minus the round-trip cost. Equal-weighted, 1%/99% winsorized, t clustered by event date. The rule applies to the 38% of calls whose transcript is out by 9:00 (the same share as in Xiao's table).

Full 2025, % per call, gross edge and net of costs (t):

| Universe | Signal | Open: gross | Open: fixed net | Open: estimated net, $100K | Open: slippage to break even, fixed | Close: gross | Close: fixed net | Close: estimated net, $100K |
|---|---|---|---|---|---|---|---|---|
| All stocks | SUE | +0.17 | −0.25 (−1.0) | −2.11 (−6.4) | −12.7 bp | +0.11 | −0.26 (−2.4) | −1.38 (−8.7) |
| All stocks | LLM (Gemini) | +0.68 | +0.38 (1.8) | −0.52 (−2.2) | 19.2 bp | +0.23 | −0.04 (−0.4) | −0.58 (−5.0) |
| All stocks | Combo (LLM + SUE) | +0.91 | +0.56 (3.0) | −0.66 (−3.0) | 28.1 bp | +0.30 | −0.01 (−0.1) | −0.80 (−5.9) |
| ≥ $2bn | SUE | +0.40 | +0.23 (0.6) | −0.13 (−0.3) | 11.3 bp | +0.39 | +0.22 (1.7) | −0.11 (−0.8) |
| ≥ $2bn | LLM (Gemini) | +0.12 | −0.03 (−0.1) | −0.33 (−1.4) | −1.5 bp | +0.12 | −0.03 (−0.3) | −0.28 (−3.0) |
| ≥ $2bn | Combo (LLM + SUE) | +0.41 | +0.25 (1.1) | −0.07 (−0.3) | 12.5 bp | +0.32 | +0.16 (1.8) | −0.13 (−1.3) |

"Open" is the calls entered at the day-0 open (transcript by 9:00), "close" the calls entered at the day-0 close.

- **Open entry has the better gross edge:** +0.68% a call for Gemini against +0.23% when entered at the close, in line with Xiao's finding.
- **Slippage room.** At the open in all stocks the net edge at the fixed costs is zero only if the fill is 19 bp per side worse than the official open for Gemini (28 bp for the combination). We cannot measure opening-auction slippage from daily data; that is the room it has.
- **Against the surprise alone, the LLM adds edge in all stocks, not at $2bn and up.** In all stocks at the open the gross edge is +0.17% for the surprise, +0.68% for Gemini and +0.91% for the combination. At $2bn and up the combination (+0.41%) is no better than the surprise (+0.40%) and Gemini alone is lower (+0.12%). The estimated-cost net is better for Gemini than for the surprise in all stocks, but that is a cheaper set of stocks, not a stronger signal.
- **It is about break-even at the fixed costs and negative at the estimated ones.** At the open in all stocks the net is +0.38 (1.8) for Gemini and +0.56 (3.0) for the combination at the fixed costs. At $100K a name the estimated cost is 1.19% a call, and the net is −0.52 (−2.2).
- **Not a daily portfolio.** Outside earnings peaks a session day has a few top-fifth calls, so the 30-name daily book is live on a few dozen days; the per-call average is the more reliable measure.

### Holding rules: buffer and smoothing

Turnover is where the cost comes from, so two rules that trade less were tried on the same book (`scripts/holding_rules.py`), each against the announcers held the same way. The rules are ours, not a published implementation. A **buffer**: every call held to day 10 (B), or only the top tenth held to day 10 and the rest of the top fifth to day 5 (C). **Smoothing**: instead of selling on day 5, fade each position out over days 1–20 with a half-life of 3, 5 or 10 days. Fixed costs, bp a day (t), and the number of days with 30 names:

Buffer (A days 1–5, B days 1–10, C tiered):

| Sample | Universe | Signal | A | B | C |
|---|---|---|---|---|---|
| 2025 | All stocks | SUE | −8.6 (−1.2), 98d | −3.9 (−0.6), 125d | −6.0 (−0.9), 118d |
| 2025 | All stocks | LLM (Gemini) | −2.4 (−0.3), 92d | −4.7 (−1.2), 141d | −3.6 (−0.7), 122d |
| 2025 | All stocks | Combo | −7.7 (−1.2), 97d | −4.5 (−1.3), 142d | −4.8 (−1.0), 119d |
| 2025 | ≥ $2bn | SUE | −1.1 (−0.2), 72d | +1.7 (0.4), 94d | −0.8 (−0.2), 87d |
| 2025 | ≥ $2bn | LLM (Gemini) | −4.5 (−0.8), 76d | −3.0 (−0.7), 104d | −0.2 (−0.0), 95d |
| 2025 | ≥ $2bn | Combo | −6.7 (−1.1), 74d | −1.8 (−0.4), 99d | −3.6 (−0.7), 93d |
| Q4 | All stocks | SUE | +17.5 (2.9), 21d | +17.3 (1.7), 27d | +20.7 (2.8), 26d |
| Q4 | All stocks | LLM (Gemini) | +10.2 (1.2), 19d | +2.3 (0.5), 24d | −5.3 (−0.7), 22d |
| Q4 | All stocks | Combo | +18.9 (2.4), 21d | +15.7 (3.1), 26d | +11.3 (1.7), 26d |
| Q4 | ≥ $2bn | SUE | +7.9 (1.0), 16d | +8.9 (2.1), 21d | +9.8 (2.2), 20d |
| Q4 | ≥ $2bn | LLM (Gemini) | +0.9 (0.1), 16d | +3.1 (0.7), 22d | +7.2 (1.3), 20d |
| Q4 | ≥ $2bn | Combo | +12.7 (2.1), 15d | +11.4 (3.4), 20d | +6.7 (0.8), 20d |

Smoothing (A days 1–5; S3, S5, S10 half-lives):

| Sample | Universe | Signal | A | S3 | S5 | S10 |
|---|---|---|---|---|---|---|
| 2025 | All stocks | SUE | −6.7 (−1.1), 98d | +5.9 (0.9), 198d | +6.0 (1.2), 198d | +5.8 (1.5), 198d |
| 2025 | All stocks | LLM (Gemini) | +0.7 (0.1), 92d | +1.5 (0.3), 207d | +1.2 (0.3), 207d | +0.8 (0.2), 207d |
| 2025 | All stocks | Combo | −7.2 (−1.1), 97d | +4.3 (0.7), 208d | +2.7 (0.5), 208d | +1.1 (0.3), 208d |
| 2025 | ≥ $2bn | SUE | +1.1 (0.2), 72d | −2.3 (−0.6), 135d | +0.0 (0.0), 135d | +0.9 (0.3), 135d |
| 2025 | ≥ $2bn | LLM (Gemini) | −2.7 (−0.5), 76d | −1.4 (−0.3), 171d | −1.3 (−0.3), 171d | −1.5 (−0.4), 171d |
| 2025 | ≥ $2bn | Combo | −4.3 (−0.8), 74d | −2.8 (−0.6), 153d | −1.6 (−0.4), 153d | −1.0 (−0.3), 153d |
| Q4 | All stocks | SUE | +19.6 (2.5), 21d | +35.7 (2.0), 50d | +29.3 (2.3), 50d | +21.5 (2.3), 50d |
| Q4 | All stocks | LLM (Gemini) | +13.4 (2.2), 19d | +8.1 (0.9), 45d | +5.0 (0.8), 45d | +2.1 (0.4), 45d |
| Q4 | All stocks | Combo | +21.0 (3.2), 21d | +30.6 (2.3), 49d | +20.5 (2.2), 49d | +13.5 (1.9), 49d |
| Q4 | ≥ $2bn | SUE | +12.8 (1.7), 16d | +8.2 (1.2), 31d | +6.6 (1.3), 31d | +4.4 (0.8), 31d |
| Q4 | ≥ $2bn | LLM (Gemini) | +8.0 (1.3), 16d | +11.0 (2.3), 32d | +7.8 (2.0), 32d | +5.4 (1.6), 32d |
| Q4 | ≥ $2bn | Combo | +19.6 (5.4), 15d | +22.2 (3.5), 31d | +16.0 (3.4), 31d | +11.4 (3.2), 31d |

- **Both rules cut turnover but not the cost per trade.** For the combination in all stocks the one-way turnover falls from 0.28 a day to 0.19 (B) and 0.13 (S5, smoothing); the cost per side moves from 9.1 bp to 8.1 bp (B) and 7.6 bp (S5). The trades are smaller, but in the same stocks.
- **The buffer is not worth it.** In the full year B improves most cells by a few bp, and none is significant. In Q4 it is mixed: it helps nothing for Gemini in all stocks, where the net falls. The tiered version (C) is no better than simply holding longer (B). In the buffer table every column is measured against the announcers held days 1–10, so its A column differs from the smoothing table's.
- **Smoothing helps in the full year in all stocks, not at $2bn and up.** The full-year net for all stocks turns from negative to slightly positive for the surprise and the combination, with no cell significant at 5%, and no cell at $2bn and up is positive and significant. In Q4 it helps the surprise and hurts Gemini in all stocks.
- **Part of the apparent gain is a larger sample, not a better rule.** The baseline has 30 names on about 95 days of 2025; a faded book holds more names and has about 200 (the day counts in the table). A check by days since the call, run outside these scripts, suggests that in the full year the surprise's top fifth keeps beating the announcers after day 5, while in Q4 the edge is concentrated in days 1–5; that would explain why smoothing helps in one sample and not the other, but it is not a tested result.

### Known limitations

- **Gross edge is thin and period-dependent.** Q4 2025 is the strongest quarter of 2025 in the gross long-short (checked outside these scripts), so the Q4 net results are the optimistic case. We tried many cells (three signals, three holds, three universes, two cost models, two holding rules), so single t-statistics should be discounted.
- **The cost model is an assumption.** Half-spread plus square-root impact with k = 1 is a common but unvalidated choice; k = 0.5 or 2, or the Abdi-Ranaldo spread, move the capacity by an order of magnitude (table above). We have no trade data or quotes to calibrate it.
- **Spreads at the call are not measured.** The model uses the spread known the day before. Reading the Corwin-Schultz estimate on the windows around the call does not work: the announcement range is read as volatility and the estimate falls instead of rising, so quotes (TAQ) are the only way to measure it. The spread stress above covers it.
- **Spreads are estimates from daily high and low.** Corwin-Schultz is noisy and biased on days with news, which includes earnings days; Abdi-Ranaldo gives wider spreads here. Spreads at ≥ $10bn are the least reliable.
- **No short side.** The long-short rows are in the output but have no borrow fee (`--borrow-bp` is 0).
- **Delistings:** the Shumway delisting return is skipped here, because the `comp_deletions` files are not in the folder.
- **Open entry assumes the fill at the open price**, with no auction impact beyond the model, and uses the 9:00 rule of `open_entry.py` (the transcript has to exist half an hour before the open).
- **Event counts.** The Q4 run has 2,262 calls, the same as Xiao's rebuild of Q4. The 2025 run has 9,084 against his 9,103; the 19 calls are not yet explained.
- **Not a `doit` task.** The scripts run on files outside the repo.

### What it means for the LLM signal

- **The gross edge is thin, and net it is about zero.** The LLM's point estimate is above the surprise's in all stocks, mostly when entered at the open (the difference is not tested), but not at $2bn and up, which is where the money can be invested.
- **Capacity is small.** At $2bn and up it is zero in every 2025 cell. At $10bn and up it is 0 to 21 $M for 5 of 5 signals, and those cells rest on only 21 days (the surprise).
- **Questions for NTAM:** which long-only benchmark do they want the book measured against (the announcers, the universe index or VTI), and do they have a cost model or assumptions they want used in place of ours?
