# NCHU_5090_A02-R7 summary

Label: EXPLORATORY_POST_HOC_AFTER_SIMULATED_REVIEW. Minutes unless stated. The primary endpoint is unchanged.

## A. Estimate from recording length only

Nightly MAE of M2: 31.0 (221 nights).

| Length | Nightly MAE | MAE(W3_len) | W3_len - E3 | Upper < 15 | W3_len - W3 M2 | W3_len - constant |
|---|---|---|---|---|---|---|
| window length (existing S4) | 32.2 | 55.3 (42.9 to 68.8) | -3.2 (-15.7 to 8.3) | True | 2.2 (-5.2 to 9.3) | 10.8 (-5.0 to 26.1) |
| L1_T02 | 34.2 | 58.7 (46.6 to 71.9) | 0.2 (-9.6 to 9.9) | True | 5.6 (-4.7 to 16.2) | 14.2 (1.2 to 27.3) |
| L2_T02 | 29.9 | 53.8 (42.9 to 66.1) | -4.8 (-12.8 to 3.2) | True | 0.6 (-8.6 to 10.7) | 9.2 (-3.6 to 22.0) |
| L1_Q3 | 34.3 | 58.9 (46.8 to 71.8) | 0.3 (-9.5 to 10.0) | True | 5.7 (-4.6 to 16.2) | 14.3 (1.4 to 27.3) |
| L2_Q3 | 30.0 | 54.0 (43.2 to 66.2) | -4.5 (-12.7 to 3.4) | True | 0.9 (-8.3 to 10.9) | 9.4 (-3.4 to 22.3) |

| Length | Nights within 16 h: n, length MAE, M2 MAE | Nights beyond 16 h: n, length MAE, M2 MAE |
|---|---|---|
| L1_T02 | 170, 34.5, 32.8 | 51, 33.2, 25.0 |
| L2_T02 | 170, 32.1, 32.8 | 51, 22.5, 25.0 |
| L1_Q3 | 170, 34.5, 32.8 | 51, 33.4, 25.0 |
| L2_Q3 | 170, 32.2, 32.8 | 51, 22.8, 25.0 |

## B. Split-half check of the error model

Rule: FAIL (pooled coverage 0.879, sign rule FAIL).

| Quantity | Inside 95% PI | Sign correct | Median predicted | Median observed | PI excludes 0 |
|---|---|---|---|---|---|
| W3 | 1.000 | | 53.8 | 53.2 | |
| E3 | 0.828 | | 47.5 | 58.6 | |
| constant | 0.968 | | 44.3 | 44.1 | |
| W3_shrunk | 0.965 | | 42.4 | 44.9 | |
| E3_shrunk | 0.910 | | 39.5 | 44.9 | |
| W3_calibrated | 0.948 | | 42.3 | 45.6 | |
| E3_calibrated | 0.892 | | 39.5 | 44.8 | |
| W3 - E3 | 0.598 | 0.237 | 6.4 | -5.4 | 0.000 |
| W3 - constant | 0.988 | 0.912 | 9.6 | 9.0 | 0.007 |
| E3 - constant | 0.840 | 0.802 | 3.0 | 14.5 | 0.000 |
| W3_shrunk - constant | 0.905 | 0.407 | -1.5 | 0.3 | 0.000 |
| E3_shrunk - constant | 0.780 | 0.497 | -4.7 | 0.0 | 0.000 |
| W3_calibrated - constant | 0.848 | 0.405 | -1.6 | 0.4 | 0.000 |
| E3_calibrated - constant | 0.833 | 0.555 | -4.7 | -0.4 | 0.000 |

## C. Within-person covariance in the device equation

| Covariance | Group | Predicted W3 MAE (PI) | Predicted W3 - E3 (PI) | Observed W3 - E3 | Inside PI, both groups |
|---|---|---|---|---|---|
| without_cov | main_41 | 53.5 (40.5 to 69.4) | 6.3 (-3.6 to 17.7) | -5.4 | 19/20; outside: main_41: W3 - E3 |
| without_cov | ge6_eligible_nights | 48.8 (33.0 to 67.8) | 6.5 (-7.0 to 21.3) | 0.9 | 19/20; outside: main_41: W3 - E3 |
| with_cov | main_41 | 49.2 (37.4 to 63.7) | 2.0 (-7.9 to 13.0) | -5.4 | 20/20; outside: none |
| with_cov | ge6_eligible_nights | 44.1 (29.9 to 61.5) | 1.8 (-11.6 to 16.4) | 0.9 | 20/20; outside: none |

## D. Participants needed (upper 95% limit < 15, power 80%, k = 3)

| Case | Expected W3 - E3 | SD of paired difference | n | n with 1e6 draws |
|---|---|---|---|---|
| i_none_SD65 | 8.84 | 29.7 | 183 | 185 |
| ii_trend_bias_SD65 | 6.64 | 30.9 | 108 | 109 |
| iii_trend_bias_cov_SD65 | 2.15 | 30.8 | 46 | 46 |
| i_none_SD69.4 | 8.38 | 30.0 | 162 | 163 |
| ii_trend_bias_SD69.4 | 6.32 | 31.2 | 102 | 103 |
| iii_trend_bias_cov_SD69.4 | 2.04 | 31.1 | 46 | 46 |

## E. Sex

NOT_AVAILABLE: The local BIDSleep v1.0.1 release has no participant-level sex field.

## Decisions
- A: search_start_utc in outputs/T02/windows_bidsleep.csv (the file named in the order) is the start from before the Q3 correction, which was tied to the label grid. The run therefore reports two anchors: T02 (as ordered) and Q3 (outputs/Q3/S1/watch_windows.csv, watch-only start, the one behind the primary result).
- A: c is the mean over training participants of their mean nightly EEG TST/L, over all 47 participants with eligible nights (errors are scored in the 41). This is the rule of the existing training-scaled window length (T03 baseline_nights), whose stored result is replayed first. A c averaged over nights instead of people is a sensitivity analysis.
- A: L1 and L2 use all finite motion rows with search_start <= t < search_start + 16 h. Neither the maximum nor the set of occupied 5-s bins depends on row order, so time reversals need no re-sorting; they are counted.
- A: additions to the order: contrast with the constant, a length-capped count, and a nightly MAE split by whether the recording reaches the 16-h limit.
- B: all 47 participants are halved; estimators for half B are trained on half A only. Parameter bootstrap 200, cohort simulations 2000 per evaluation.
- C: the covariance is the pooled within-person covariance on trend-removed EEG, re-estimated in every bootstrap draw. It also enters the shrinkage and calibration coefficients of the watch.
- D: the order does not state a total SD. 65 min (the grid value) is the main case and 69.4 min (estimated 34.4 and 60.3) a sensitivity case. m is drawn with probabilities 12, 8, 14 and 7 out of 41. The between-person covariance of TST and device error cancels in W3-E3 and has no effect.
