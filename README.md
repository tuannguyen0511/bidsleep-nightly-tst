# Three nights of smartwatch or headband EEG data and later sleep time

Code, configurations and aggregate result tables for the study
"Three nights of smartwatch or headband EEG data for estimating later total sleep time:
a comparison on shared held-out nights" (Q.T. Nguyen Diep, H.N. Huynh, C.T.S. Ching).

## Recompute the main numbers

```
python -m pip install -r requirements.lock.txt
python reproduce.py --bidsleep <folder that holds Bidslab00, Bidslab01, ...> --eesm19 <folder of ds005185>
```

The command reads the raw files of BIDSleep and EESM19 and nothing else. It repeats night eligibility, the sleep window,
the features, model selection in nested folds, the prediction of sleep time and the endpoints, and compares the result with
the values printed in the paper (`configs/paper_values.json`): the primary difference, the one-night error, the constants, the
recording-length estimates, the calibrated estimates, all of these except the calibrated ones in the night-spacing
subsets and in the subset with at least three target nights, the variance components of the error model and
the EESM19 replication. It exits with an error if a printed value differs. With 16 processes and Python 3.11.9 on Windows it
takes 16 to 21 minutes. The report of the run made for this version, with the SHA-256 of every code file that was loaded, is
`results/reproduction/reproduction_report.json`.

Not covered: the prediction intervals and external tests of the error model, the staging network, the Walch and gradient
boosting classifiers, Sleep-Accel, EESM23, UESTC, and the remaining sensitivity and post hoc analyses.

## What is here

| Folder | Content |
|---|---|
| `reproduce.py` | Recomputes the main numbers from raw data (see above) |
| `src/` | BIDSleep and Sleep-Accel pipelines. `src/q3/` is the corrected analysis that the manuscript reports; the `t01`-`t03c` modules are imported by it and also hold the earlier, superseded runs |
| `external_datasets/` | Code delivered for the EESM19, EESM23 and UESTC analyses, one folder per accepted stage |
| `analysis/post_hoc_a1_a2.py`, `analysis/make_figures.py` | Post hoc comparison with a scaled window length and fold-local model choice; figure script of version 1.0.0 |
| `analysis/post_hoc_later/` | Later post hoc analyses, new in version 1.1.0 (see below) |
| `analysis/figures/` | Current figure script with its aggregate source data |
| `configs/`, `requirements.lock.txt` | Settings, participant fold assignment and package versions (Python 3.11.9) |
| `results/` | Aggregate tables. No per-night or per-participant outcome values; the Sleep-Accel selection files also list the public participant IDs with their fold numbers |
| `tests/` | Unit and regression tests used during development |

## Post hoc analyses added in versions 1.1.0 and 1.2.0

`R8_ci_subgroups` was added in version 1.2.0, the others in version 1.1.0. All were
run after the primary result was known. Tables are in `results/post_hoc_later/` under the same folder names.

| Folder | Content |
|---|---|
| `R4_posthoc_comparators` | Constant, shifted and shrunk estimates; all choices of three nights |
| `R5A_information_test` | Calibration to the target, correlations, Holm adjustment |
| `R5B_consecutive_nights` | Night-spacing subsets, calendar-time trend, intention to measure |
| `R5C_A1_framework` | Error model for few-night estimates, comparison with observed errors, sample size grid |
| `R5D_spacing_itm_corr` | Interval as a continuous variable, failed-window scenarios, difference of correlations |
| `R5E_long_records` | Window search without the 16-h limit |
| `R6A_slamss`, `R6B_slamss_tst` | Retraining of the staging network and its sleep time endpoints |
| `R7_review_response` | Recording-length estimates, split-half check of the error model (its rule was not met), within-person covariance, participants needed |
| `R8_ci_subgroups` | Intervals for the numbers of nights and participants, constants and recording length in the spacing subsets, expert against automatic labels |

The scripts are the files that were run, unedited. They were written for `outputs/<folder>/` in the project layout.
Labels in them such as `AFTER_EXTERNAL_REVIEW` and `AFTER_SIMULATED_REVIEW` refer to informal checks before submission, not to journal peer review.

The further night-spacing subsets added after version 1.2.1 (other limits, participants with a longer interval before night 4, and
short intervals between all of nights 1 to 4) have no folder of their own. `reproduce.py` computes them.

To draw the figures: `python analysis/figures/make_figures.py`. Figure 3 is skipped because it needs per-participant values.

## Data

No data are redistributed. Obtain them from the original sources:

- BIDSleep 1.0.1, PhysioNet, https://doi.org/10.13026/rees-1092
- Sleep-Accel 1.0.0, PhysioNet, https://doi.org/10.13026/hmhs-py35
- EESM19 1.0.2, OpenNeuro, https://doi.org/10.18112/openneuro.ds005185.v1.0.2
- EESM23 1.0.0, OpenNeuro, https://doi.org/10.18112/openneuro.ds005178.v1.0.0
- UESTC multi-night EEG sleep database, OSF, https://doi.org/10.17605/OSF.IO/GX36M

The Walch comparator calls the upstream code of Walch et al. (https://github.com/ojwalch/sleep_classifiers),
which is not bundled; the commit used is recorded in `configs/t03c_config.json`.

The staging network uses the model file and training notebook of https://github.com/BIDSLabUMass/SLAMSS-IFS
(BSD 3-Clause), which are not bundled. `R6A_slamss` expects them beside its scripts. Trained weights are not distributed.

## Limits of this release

- Apart from `reproduce.py` and `analysis/figures/make_figures.py`, which have been run from a fresh clone, the scripts
  expect the project folder layout and check SHA-256 values of earlier artefacts. They will not run end to end without
  rebuilding those artefacts.
- `external_datasets/` holds the delivered files. The run records did not store a hash of the processing code,
  so these files cannot be shown to be identical to the code that produced the stored results. For EESM19, `reproduce.py`
  runs these files on the raw data and gives the published values; the EESM23 and UESTC results have not been rerun.
- Rows of the `R5B_consecutive_nights` table that belong to groups naming a participant were left out, and the JSON results of
  `R5B`, `R5D`, `R5E` and `R6B` (endpoint stage) are not included because they list participants or nights.
- The protocol was not deposited in a public registry.
- 3 rows naming single recording sessions were left out of `results/external/p2_results_master.csv`.
- Source paths inside result tables refer to the private project layout.

## Declaration of AI use

During the preparation of this work, the authors used Claude (Anthropic) to support coding and to improve the
readability of the manuscript. The authors reviewed and edited the output and take full responsibility for the
content of the published article.

## Licence

MIT for the code in this repository (see `LICENSE`). The datasets and third-party code keep their own terms.
`SHA256SUMS.txt` lists the hash of every released file.
