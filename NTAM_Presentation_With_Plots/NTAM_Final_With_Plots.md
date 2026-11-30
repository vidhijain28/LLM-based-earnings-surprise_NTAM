# Cross-model agreement and earnings signal reliability
**NTAM Project Lab | November 30, 2026 | Q4 2025 empirical study**

## 1. Research question and executive summary

Can agreement between Gemini and Qwen serve as a proxy for the reliability of LLM-generated earnings-call signals? Does agreement help determine how long a signal should be held?

- **Consistency:** 2,346 matched earnings events; cross-model Spearman correlation 0.760; directional agreement 84.05%.
- **Short-term performance:** High-agreement ensemble IC is 0.1083 versus 0.0509 for low agreement. The difference is not statistically significant (bootstrap p = 0.3173).
- **Signal reversal:** High-agreement ensemble IC falls to −0.1354 over days 21–60, versus +0.0148 for low agreement. The winsorized IC difference is −0.1503 (bootstrap p = 0.0035).
- **Model selection:** High-agreement Gemini produces a first-week top-minus-bottom quintile spread of +3.02%, or +2.83% after winsorization.
- **Conclusion:** Agreement is a promising conditioning variable for signal decay and holding-period research, not yet a validated confidence measure or incremental alpha source.

## 2. Data and methodology

| Sample construction | Events |
|---|---:|
| Q4 earnings-call records | 2,995 |
| In-sample, transcript available by event close | 2,348 |
| Gemini scores available | 2,346 |
| Qwen scores available | 2,347 |
| Common sample | 2,346 (99.91% of eligible events) |

Gemini 2.5 Flash-Lite scores its own summaries; Qwen scores come from the team's Qwen merged output. Match on `keydevid`. Scores range from zero to one. The comparison is between end-to-end pipelines, not an isolated test of scorer architecture.

- Rank each model's scores within the quarter: G and Q.
- Ensemble E = (G + Q)/2.
- Disagreement D = |G − Q|.
- Form disagreement terciles; **low disagreement means high agreement**. Ties lead to unequal group sizes (800 high, 787 medium, 759 low agreement).
- Directional agreement means both raw scores are above 0.5 or both below 0.5; exclude neutral scores.
- Consensus earnings surprise is the existing `sue` field (CE), not a separately estimated historical time-series SUE.

### Forward returns

Retrieve Compustat daily returns through the team's daily-return module and use VTI as the benchmark. CAR is the sum of daily stock returns minus VTI returns over trading days strictly after the event date. Missing abnormal returns are set to zero when at least one observation exists in the window.

| Window | Valid CARs | Mean daily coverage |
|---|---:|---:|
| D1–5 | 2,346 | 100% |
| D6–20 | 2,346 | 100% |
| D21–60 | 2,346 | 99.90% |

IC is the pooled cross-sectional Spearman correlation of signal and forward CAR. Long-short spread is the difference in mean event CAR between the top and bottom signal quintiles within each agreement group. These are event-level spreads, not calendar-time portfolio returns. Spread and regression t-statistics cluster by event date.

## 3. What drives agreement?

Overall Pearson correlation = 0.7603; Spearman = 0.7595; mean absolute percentile-rank gap = 0.1505; mean raw score gap = 0.1021. Directional agreement = 84.05% among 2,338 non-neutral pairs.

![scores](NTAM_figures/scores.png)

### Analyst coverage (number of estimates)

| Coverage | N | Spearman | Mean rank gap | Directional agreement |
|---|---:|---:|---:|---:|
| Low | 840 | 0.7401 | 0.1543 | 79.78% |
| Medium | 754 | 0.7515 | 0.1493 | 86.57% |
| High | 752 | 0.7641 | 0.1474 | 86.27% |

High coverage has 6.48 percentage points greater directional agreement than low coverage. This is descriptive; size, sector and transcript characteristics may confound the relationship. The number of estimates is not necessarily the number of distinct analysts.

![coverage](NTAM_figures/coverage.png)

### Absolute consensus surprise

| Surprise magnitude | N | Spearman | Mean rank gap | Directional agreement |
|---|---:|---:|---:|---:|
| Low | 782 | 0.7732 | 0.1469 | 85.38% |
| Medium | 782 | 0.7460 | 0.1528 | 85.62% |
| High | 782 | 0.7424 | 0.1518 | 81.13% |

Large absolute surprises are associated with lower directional agreement and score correlation. This is not evidence of a causal relationship.

![surprise](NTAM_figures/surprise.png)

## 4. Predictive performance and signal decay

### Ensemble information coefficient

| Agreement | D1–5 | D6–20 | D21–60 |
|---|---:|---:|---:|
| High | **0.1083** | −0.0763 | **−0.1354** |
| Medium | 0.0509 | −0.0235 | −0.0311 |
| Low | 0.0509 | −0.0178 | +0.0148 |
| All | 0.0719 | −0.0491 | −0.0667 |

High agreement has approximately 2.13 times the low-agreement first-week IC, but a much stronger subsequent reversal. The windows are disjoint horizons, not cumulative IC estimates.

![ic 1 5](NTAM_figures/ic_1_5.png)
![ic 6 20](NTAM_figures/ic_6_20.png)
![ic 21 60](NTAM_figures/ic_21_60.png)

### Ensemble long-short CAR spread (event-level)

| Agreement | D1–5 | D6–20 | D21–60 |
|---|---:|---:|---:|
| High | +1.71% | −2.30% | −5.44% |
| Medium | +1.41% | +0.77% | −1.02% |
| Low | +1.13% | −2.18% | −1.58% |
| All | +1.46% | −0.90% | −3.39% |

| Agreement | D1–5 t | D6–20 t | D21–60 t |
|---|---:|---:|---:|
| High | 2.004 | −1.571 | −3.495 |
| Medium | 1.600 | 0.842 | −0.324 |
| Low | 1.448 | −1.761 | −0.736 |
| All | 2.882 | −1.135 | −2.622 |

### First-week model comparison

| Signal | All IC | All spread | High-agreement IC | High-agreement spread |
|---|---:|---:|---:|---:|
| Gemini | 0.0792 | +1.67% | 0.1154 | +3.02% |
| Qwen | 0.0573 | +1.04% | 0.0980 | +1.28% |
| Ensemble | 0.0719 | +1.46% | 0.1083 | +1.71% |
| CE | 0.0643 | +1.50% | 0.0442 | +1.01% |

Gemini with Qwen confirmation is a candidate for future testing, rather than a proven improvement over equal weighting. No formal test of the Gemini-versus-ensemble difference was performed.

## 5. Robustness and statistical inference

### Winsorization

Cap CARs at the full-sample 1st and 99th percentiles for each horizon. This retains all events and reduces extreme-return influence. The raw D6–20 maximum CAR was 381.73%.

| Metric | Raw | Winsorized |
|---|---:|---:|
| High-agreement ensemble D1–5 IC | 0.1083 | 0.1083 |
| High-agreement ensemble D1–5 spread | +1.71% | +1.64% |
| High-agreement ensemble D1–5 t | 2.004 | 2.053 |
| High-agreement Gemini D1–5 spread | +3.02% | +2.83% |
| High-agreement Gemini D1–5 t | 2.393 | 2.449 |
| High-agreement ensemble D21–60 IC | −0.1354 | −0.1355 |
| High-agreement ensemble D21–60 spread | −5.44% | −5.19% |
| High-agreement ensemble D21–60 t | −3.495 | −3.213 |

Main short-term and long-term patterns survive capping. Rank-based IC is naturally less sensitive to extreme return magnitudes than spreads.

![robustness](NTAM_figures/robustness.png)

### Bootstrap: high minus low agreement ensemble IC

Resample event dates with replacement, retaining all events on each sampled date. Use 2,000 replications, seed 42, winsorized returns, fixed ranks and agreement groups. Report percentile confidence intervals and approximate centered two-sided bootstrap p-values.

| Horizon | IC difference | Bootstrap SE | 95% CI | p-value |
|---|---:|---:|---|---:|
| D1–5 | +0.0574 | 0.0592 | [−0.0616, +0.1715] | 0.3173 |
| D6–20 | −0.0586 | 0.0415 | [−0.1358, +0.0229] | 0.1564 |
| D21–60 | **−0.1503** | 0.0475 | **[−0.2471, −0.0613]** | **0.0035** |

The first-week improvement is suggestive, not significant. The strongest statistical result is the more negative longer-horizon IC in high-agreement events, conditional on this bootstrap design. Overlapping return windows may induce dependence across dates not captured by this procedure.

![bootstrap ci](NTAM_figures/bootstrap_ci.png)

### Interaction regression controlling for CE

CAR = intercept + b1 CE + b2 (E − 0.5) + b3 D + b4 (E − 0.5) × D + error.

| Horizon | Raw b4 | Raw p | Winsorized b4 | Winsorized p |
|---|---:|---:|---:|---:|
| D1–5 | −0.0261 | 0.6931 | −0.0248 | 0.7052 |
| D6–20 | −0.0759 | 0.5517 | +0.0693 | 0.2882 |
| D21–60 | +0.3748 | 0.1082 | +0.3446 | 0.1355 |

No interaction is significant at 5%; the middle-window coefficient changes sign after winsorization. The bootstrap compares unconditional subgroup rank correlations, whereas the regression tests a continuous linear interaction conditional on CE. The tests address different hypotheses. We cannot claim incremental predictive value beyond CE.

## 6. Implications, limitations and next steps

**Implication for NTAM:** Investigate agreement as a conditioning variable for holding-period selection, and test Gemini as a primary signal with Qwen confirmation. Do not infer a profitable reversal strategy from negative IC alone.

Limitations:

- Single-quarter exploratory study; no independent out-of-sample validation.
- Full-quarter ranks and terciles are retrospective, not point-in-time trading rules. Actual score availability by event close has not been verified merely by filtering transcript availability.
- Event-date clustering and resampling do not fully account for overlapping return windows; multiple comparisons are exploratory.
- Current primary US issue selection and market-return imputation differ from a fully point-in-time, delisting-adjusted backtest.
- No transaction costs, portfolio turnover, or calendar-time risk-adjusted performance.
- Agreement is not calibrated confidence; both models can agree and be wrong. Industry conditioning was skipped because an FF12 mapping was unavailable; summary-versus-scorer decomposition was not performed.

Next steps (not required for this update): validate across additional quarters using pre-specified point-in-time thresholds, block-based inference and industry/size controls; test confirmation-based portfolio construction with costs; isolate summary and scorer sensitivity using matched runs.

## 7. Closing statement

Cross-model agreement appears to identify earnings signals with a stronger initial response and a more pronounced subsequent reversal. The patterns survive winsorization, but the first-week IC advantage and CE-controlled interaction are not statistically significant. The longer-horizon IC difference is significant under our date-clustered bootstrap. The most promising next step is therefore to investigate agreement-conditioned signal decay and holding periods in an independent sample.

---
Source: executed `11_llm_confidence_and_model_agreement(5).ipynb`, cells 4–9 (sample and agreement), 20–24 (forward returns and performance), 25–27 (robustness and bootstrap). Figures and statistics are based on saved notebook outputs, not an independent rerun of the underlying data.

## Appendix: bootstrap distributions

![Bootstrap 1_5](NTAM_figures/bootstrap_1_5.png)

![Bootstrap 6_20](NTAM_figures/bootstrap_6_20.png)

![Bootstrap 21_60](NTAM_figures/bootstrap_21_60.png)

Plot provenance: notebook figures extracted from saved outputs; robustness and confidence interval charts redrawn from rounded report values. In original notebook IC plots, group labels refer to disagreement (Low = high agreement).
