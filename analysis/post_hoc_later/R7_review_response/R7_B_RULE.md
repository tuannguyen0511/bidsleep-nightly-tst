# R7-B pass/fail rule (written before any R7-B computation)

ORDER_ID: NCHU_5090_A02-R7. LABEL: EXPLORATORY_POST_HOC_AFTER_SIMULATED_REVIEW.

Design: 200 random halvings of the 47 participants (23 and 24; seed 20261222), each used in both directions, 400 evaluations.
Half A supplies the night-order trend, the variance components, the parameter bootstrap, and the constant, shrinkage and calibration coefficients.
Half B supplies the observed errors (participants with at least 4 eligible nights).

Quantities (14): MAE of W3, E3, constant, W3 shrunk, E3 shrunk, W3 calibrated, E3 calibrated;
contrasts W3-E3, W3-constant, E3-constant, W3 shrunk-constant, E3 shrunk-constant, W3 calibrated-constant, E3 calibrated-constant.

- COVERAGE passes if the pooled share of observed values inside the 95% prediction interval (with parameter uncertainty) is >= 0.80. The threshold is the one of R5C. The nominal value is 0.95, and the share is reported beside it for every quantity.
- SIGN passes if, for EACH of the six contrasts with the constant, the predicted and observed signs agree in >= 0.80 of the evaluations.
- R7-B PASSES only if both pass. W3-E3 is reported, but it is not in the sign rule because the order does not list it.

The 400 evaluations reuse the same 47 people and are not independent. No confidence interval or p-value is attached to the shares.
The rule is not changed after the run.
