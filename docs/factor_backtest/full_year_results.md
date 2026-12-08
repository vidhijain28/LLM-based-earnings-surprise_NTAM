# Full-year results: when the LLM signal pays, and how to trade it

*All 2025 earnings calls: 9,103 in the backtest, four times the Q4 sample of the [factor dashboard](factor_dashboard.md).
Prepared for the final meeting on Dec 9, 2026. Every number comes from the output files of the commands in section
7. The data are licensed, so they stay outside the repo.*

## The answer

- **Stage gate 1, as the brief sets it** (buy at the day-0 close, hold 1, 4 or 12 weeks):
    - **CE drifts a little:** +0.68% at 1 week (t 2.6), +1.20% at 4 weeks (t 2.6), and +0.16% at 12 weeks.
    - **The LLM score isn't significant at any horizon:** +0.47%, +0.86% and +0.95% (|t| ≤ 1.8).
- **The LLM score pays in the first trading session after the call, then stops.** Measured from the first chance to
  trade, its top fifth beats its bottom fifth by **+1.13% in session 1 (t 6.2)**. Sessions 2–5 add +0.07% (t 0.3), and
  sessions 6–20 add +0.35% (t 0.9).
- **It holds in every quarter of 2025:** +0.83% to +1.41% in session 1, with t from 2.4 to 3.5.
- **The return comes from what the LLM adds beyond the consensus miss.** The part of the score that CE doesn't explain
  earns +1.10% in session 1 (t 5.9).
- **CE behaves the other way.** It is priced overnight: +0.17% in session 1 (t 0.8). Then it drifts slowly: +0.49% over
  sessions 2–5 (t 2.0).
- **How to trade it:**
    - If the transcript is out before the open (38% of calls), buy at the open: +1.90% by the day-0 close (t 4.8).
      Waiting for the close loses it: days 1–5 then give −0.43% (t −1.1).
    - If it comes out during the day, buy at the day-0 close: +0.68% on day 1 (t 3.8).
- **Capacity:**
    - The return is stronger in small caps: +1.58% in session 1 (t 6.1).
    - In large caps it is +0.54% (t 2.5).
    - Large caps here are those above that day's NYSE median market cap.
- **Slower books earn nothing on the full year:**
    - monthly rebalancing: +2.3 bp a day (t 0.4);
    - smoothed signal-weighted books: |t| ≤ 1.3.

"First chance to trade" is the day-0 open if CIQ created the transcript by 9:00 New York time. Otherwise it is the
day-0 close. Session 1 is the first full trading session after that entry. All returns are before costs.

## 0. Stage gate 1: bought at the day-0 close

Cumulative top minus bottom fifth, % per call vs VTI (t clustered by event date).

| From the day-0 close | 1 week (days 1–5) | 4 weeks (days 1–20) | 12 weeks (days 1–60) |
|---|---|---|---|
| CE | +0.68% (+2.6) | +1.20% (+2.6) | +0.16% (+0.2) |
| LLM (Gemini) | +0.47% (+1.8) | +0.86% (+1.8) | +0.95% (+1.3) |
| LLM beyond CE | +0.38% (+1.3) | +0.59% (+1.2) | +0.88% (+1.3) |

Calendar time gives the same answer. Daily portfolios use capped value weights, entering after the close and held
1–5, 6–20, 21–60, 1–20 or 1–60 days, or rebalanced monthly. None of them is significant for the LLM, and neither
are their Fama-French 5 + momentum alphas (|t| ≤ 1.5).

## 1. From the first chance to trade, all calls

Top minus bottom fifth, % per call vs VTI (t clustered by event date).

| | Session 1 | Sessions 2–5 | Sessions 6–20 | Sessions 1–20 |
|---|---|---|---|---|
| LLM (Gemini) | **+1.13% (+6.2)** | +0.07% (+0.3) | +0.35% (+0.9) | +1.64% (+3.5) |
| LLM beyond CE | **+1.10% (+5.9)** | −0.04% (−0.2) | +0.24% (+0.7) | +1.30% (+2.9) |
| CE | +0.17% (+0.8) | +0.49% (+2.0) | +0.49% (+1.4) | +1.28% (+2.6) |

## 2. Session 1 by entry, size and quarter

| Session 1 | LLM (Gemini) | LLM beyond CE | CE | Calls, top / bottom (LLM) |
|---|---|---|---|---|
| Transcript by the open (enter at the open) | **+1.90% (+4.8)** | **+1.75% (+4.2)** | +0.13% (+0.3) | 967 / 704 |
| Transcript during day 0 (enter at the close) | **+0.68% (+3.8)** | **+0.73% (+3.9)** | +0.23% (+1.4) | 1,241 / 1,215 |
| Large caps (above the NYSE median) | +0.54% (+2.5) | +0.42% (+1.9) | +0.28% (+1.3) | 1,180 / 674 |
| Small caps (below the NYSE median) | **+1.58% (+6.1)** | **+1.66% (+6.0)** | +0.15% (+0.6) | 1,028 / 1,245 |
| 2025 Q1 | +1.41% (+3.0) | +1.32% (+2.5) | −0.01% (−0.0) | 451 / 520 |
| 2025 Q2 | **+1.21% (+3.5)** | **+1.11% (+3.5)** | +0.88% (+1.9) | 457 / 537 |
| 2025 Q3 | +0.83% (+2.4) | **+1.05% (+3.3)** | +0.64% (+1.9) | 700 / 437 |
| 2025 Q4 | **+1.00% (+3.1)** | +0.93% (+2.5) | −0.84% (−1.9) | 600 / 425 |

Bold: |t| ≥ 3.

## 3. Entering at the day-0 close, as in the dashboard: full year vs. Q4

| From the day-0 close | Days 1–5 | Days 6–20 | Days 21–60 |
|---|---|---|---|
| LLM (Gemini) | +0.47% (+1.8) · Q4 +1.29% (+2.6) | +0.34% (+0.9) · Q4 −0.79% (−1.3) | +0.17% (+0.3) · Q4 −3.27% (−2.8) |
| LLM beyond CE | +0.38% (+1.3) · Q4 +1.10% (+2.2) | +0.27% (+0.7) · Q4 −0.96% (−1.7) | +0.39% (+0.6) · Q4 −2.95% (−3.2) |
| CE | +0.68% (+2.6) · Q4 +1.48% (+2.5) | +0.53% (+1.5) · Q4 −0.49% (−0.8) | −1.02% (−1.5) · Q4 −0.75% (−0.8) |

Days 21–60 by quarter:

| Days 21–60 | Q1 | Q2 | Q3 | Q4 |
|---|---|---|---|---|
| LLM (Gemini) | +3.93% (+3.8) | −3.14% (−2.3) | +3.35% (+2.7) | −2.84% (−2.9) |
| LLM beyond CE | +4.12% (+3.7) | −2.50% (−1.9) | +3.34% (+3.1) | −2.76% (−2.6) |
| CE | −0.89% (−0.6) | −2.19% (−3.0) | −0.91% (−0.5) | −0.19% (−0.2) |

**Entering at the day-0 close is too late for 38% of calls:** they are priced during day 0. So days 1–5 average
those calls (−0.43%) with the ones whose transcript came out during the day (+1.07%).

**The weeks 5–12 reversal that Q4 showed is not a property of the signal.** It changes sign from quarter to quarter.

## 4. What changed from Q4

| Q4 result (Nov 11 – Dec 3) | All of 2025 |
|---|---|
| LLM week one +1.29% (t 2.6) | +0.47% (t 1.8) from the close, but +1.13% (t 6.2) from the first chance to trade |
| LLM reversal in weeks 5–12, −3.27% (t −2.8) | Changes sign by quarter. Pooled +0.17% (t 0.3) |
| Entering at the open adds +1.2% (t 1.5, not significant) | +1.90% (t 4.8) |
| Calls whose transcript comes out during the day drift +2.4% over days 1–5 (t 5.4) | +1.07% (t 3.2) |
| CE's smoothed books work at every half-life (t 2.7 to 3.9) | t 1.8 at most |
| IC half-life 2.5 trading days | Measured from the day-0 close, the IC is too flat to fit a half-life. The first-session result is the sharper measure |

## 5. Method

- **Data:**
    - Austin's full-2025 Compustat panel (`scripts/build_price_panel.py`), which has prices from 2024-11-01 to
      2026-04-30 and VTI as the market.
    - The pipeline's 11,613 I/B/E/S-matched calls.
    - Gemini 2.5 Flash-Lite scores of its own summaries (Austin's Q3 2023 – 2025 run).
    - From WRDS (`scripts/full_year_inputs.py`): CIQ transcript creation times, Compustat daily open prices, and 12-1
      momentum.
- **Calls:** a call is in the backtest only if its transcript existed by the day-0 close (the pipeline's
  `transcript_by_event_close`), so the LLM could have scored it. That leaves 9,103 calls on US common stocks.
- **The check:** rebuilding Q4 this way reproduces the dashboard: the same 2,262 calls, and Gemini's week one at +1.30%
  (t 2.6) against +1.29% (t 2.6).
- **Fifths and returns:**
    - The fifths use NYSE breakpoints from the calls so far, the same fifths as the dashboard.
    - Returns are per call against VTI, winsorized at 1% and 99%, with t clustered by event date.
    - "LLM beyond CE" is the part of the LLM rank that CE's rank doesn't explain.

## 6. Limits and next steps

- **Before costs.** Each call is a round trip, so trading costs and capacity decide the net. Stage gate 2 (long-only,
  with costs) measures that.
- **Per call, not yet a daily portfolio.** The next step is a calendar-time book that trades session 1, with costs.
- **Gemini only.** Sean's Qwen scores for 2023–2025 are on OneDrive. On Q4 alone, Qwen gave the same picture at the
  open (+1.1%).
- **One year, 2025.** Gemini's scores go back to Q3 2023. Adding 2024 needs a price panel for 2023–24 (Austin's
  `build_price_panel.py`) and the 2024 calls.

## 7. Reproduce

From the repo root (licensed data stays in `../data`):

```
uv run python scripts/full_year_inputs.py pull ../data/processed_2025 ../data/raw/factor_inputs_2025 ../data/raw/open_prices_2025
uv run python scripts/full_year_inputs.py build ../data/processed_2025 ../data/raw/factor_inputs_2025
uv run python scripts/factor_backtest.py run ../data/processed_2025 ../data/raw/factor_inputs_2025 <out>/cap_80 --pipeline ../data/processed_2025/pipeline_calls_2025.parquet --llm ../data/processed_2025/llm_scores_2023q3_2025.parquet
uv run python scripts/factor_backtest.py decay ../data/processed_2025 ../data/raw/factor_inputs_2025 <out>/cap_80 --pipeline ../data/processed_2025/pipeline_calls_2025.parquet --llm ../data/processed_2025/llm_scores_2023q3_2025.parquet --ibes ../data/processed_2025/announcement_dates.csv
cd scripts && uv run python open_entry.py run ../../data/processed_2025 ../../data/raw/factor_inputs_2025 ../../data/raw/open_prices_2025 <out>/open_entry --pipeline ../../data/processed_2025/pipeline_calls_2025.parquet --llm ../../data/processed_2025/llm_scores_2023q3_2025.parquet
```
