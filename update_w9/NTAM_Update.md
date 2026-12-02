# NTAM | Cross-model agreement: from reliability to signal construction
**Research update — December 3, 2026 | Q4 2025 discovery sample**

## 1. Objective and progression
Last meeting: investigated Gemini–Qwen agreement as a proxy for scoring confidence (NTAM to-do #2), and conditional IC decay (#4). This update asks whether agreement can improve alpha construction and whether the result survives a fair comparison at equal selection breadth.

## 2. Data and scope
2,346 matched Q4 earnings events; 2,045 eligible for prior-only signal comparison across 37 event dates. Q1–Q3 metadata exists (7,100 eligible events), but matched model scores and daily returns are missing locally. FF12 mapping and historical time-series SUE are also missing. This is not full-year validation.

## 3. Methodology
Rank Gemini and Qwen scores against strictly earlier event dates (minimum 100 prior matched events). Same-day scores enter history only after the date. Define disagreement D = |G − Q|, where G and Q are prior-only percentile ranks.

| Signal | Definition |
|---|---|
| Gemini baseline | G − 0.5 |
| Ensemble | (G + Q)/2 − 0.5 |
| Soft weighting | (G − 0.5)(1 − D) |
| Hard filter | G − 0.5 only if D is below the prior disagreement tercile threshold (inclusive) |

CAR is the sum of daily stock minus VTI returns over D1–5, D6–20 and D21–60. Windows require at least 80% observed stock returns; missing stock days are assigned zero abnormal return. IC is Spearman correlation. Event-level spreads are not calendar-time portfolio returns.

## 4. Prior-only signal results
| Signal | D1–5 IC | D1–5 spread | Selected events | D21–60 IC |
|---|---:|---:|---:|---:|
| Gemini | .0704 | 1.4722% | 860 | −.0558 |
| Ensemble | .0675 | 1.4880% | 792 | −.0682 |
| Soft weighting | .0705 | 1.8463% | 678 | −.0600 |
| Hard filter | .1152 | 1.6617% | 563 | −.1381 |

Fixed thresholds ±0.3 produce unequal breadth. Soft weighting improves the observed spread by 37.41 bps, but selects fewer events. Hard-filter IC is measured on a smaller eligible sample, not a like-for-like IC comparison.

## 5. Equal-breadth robustness — main new result
Select 204 events per leg for each signal from the common Q4 evaluation universe (hard filter restricts eligibility). Full-sample tail selection is retrospective, even though underlying ranks use prior observations.

| Signal | D1–5 spread | D6–20 spread | D21–60 spread | D1–5 improvement |
|---|---:|---:|---:|---:|
| Gemini | 1.9359% | .0322% | .0130% | — |
| Ensemble | 1.9054% | −2.8729% | −4.3676% | −3.05 bps |
| Soft weighting | 2.1922% | −1.7376% | −3.2145% | +25.64 bps |
| Hard filter | 2.0985% | −1.8510% | −5.0781% | +16.27 bps |

![Equal-breadth spreads](figures/equal_breadth.png)

Soft weighting retains a 13.2% relative first-week spread improvement at equal breadth. This is descriptive evidence, not proven incremental alpha.

## 6. Paired statistical test
2,000 moving-block bootstrap draws, five observed event dates per block; identical sampled dates across strategies; original selections held fixed.

| Signal | Improvement (bps) | 95% percentile CI (bps) | Centered bootstrap p |
|---|---:|---:|---:|
| Ensemble | −3.05 | [−144.67, 288.36] | .9510 |
| Soft weighting | +25.64 | [−66.79, 394.39] | .5972 |
| Hard filter | +16.27 | [−146.29, 241.25] | .7866 |

![Paired bootstrap](figures/paired_bootstrap.png)

All intervals include zero. The asymmetric intervals and limited 37-date sample warrant caution; the bootstrap conditions on fixed selections rather than re-estimating the strategy.

## 7. Agreement and signal decay
Retrospective quarter-ranked ensemble IC:

| Agreement | D1–5 | D6–20 | D21–60 |
|---|---:|---:|---:|
| High | .1083 | −.0764 | −.1355 |
| Low | .0509 | −.0177 | .0173 |

![Long-horizon conditional IC](figures/ic_21_60.png)

| Horizon | High minus low IC | 95% CI | Reported p |
|---|---:|---:|---:|
| D1–5 | .0574 | [−.0634,.1537] | .2517 |
| D6–20 | −.0586 | [−.1390,.0571] | .2258 |
| D21–60 | −.1528 | [−.2576,−.0865] | .0070 |

![Decay bootstrap](figures/decay_bootstrap.png)

The five-date block bootstrap supports stronger long-horizon reversal under its assumptions. It cannot fully capture overlapping 60-day return dependence. Prior-only hard-filter IC also shows stronger reversal, descriptively.

## 8. Incremental regression extension
Pooled OLS with event-date clustered errors: winsorized forward CAR on centered ensemble rank, disagreement, their interaction, consensus surprise and announcement CAR (D−1 to D+1). First forward window starts D2 to avoid overlap. Historical SUE is unavailable.

| Horizon | Interaction | t | p |
|---|---:|---:|---:|
| D2–5 | −.0266 | −.4768 | .6335 |
| D6–20 | .0690 | 1.0375 | .2995 |
| D21–60 | .4007 | 1.7622 | .0780 |

Long-horizon interaction is suggestive at 10%, not significant at 5%. No established incremental short-term predictive power.

## 9. Conclusion and next steps
- Agreement weighting retains a positive first-week spread difference at equal breadth, but statistical evidence is insufficient.
- The more compelling finding remains agreement-conditioned signal decay and reversal.
- Extend to Q1–Q3, add FF12 and historical SUE, verify score availability timestamps, and test in the team's calendar-time portfolio framework with costs and dependence-aware inference.
- To-do #2 remains partially addressed: agreement is not calibrated confidence; industry analysis pending. To-do #4 is extended through conditional decay analysis.

## Suggested closing remarks
“Last meeting I examined whether cross-model agreement was informative about signal reliability. This week I incorporated agreement into prior-event-only signal construction and tested whether the improvement survived equal selection breadth. Soft weighting retained about 26 basis points of first-week spread improvement, but the paired bootstrap did not establish statistical significance. The stronger evidence remains the relationship between agreement and longer-term reversal. I would therefore prioritize validating this across quarters and integrating agreement into holding-period research rather than claiming a new alpha factor.”

*Source: final executed Notebook 12, saved outputs. No independent rerun of underlying WRDS data. Figures extracted directly from notebook.*
