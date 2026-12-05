# Three watch nights versus three EEG nights for later-night sleep time

Code, configurations and aggregate result tables for the study
"Three nights of smartwatch data versus three nights of headband EEG for predicting total sleep time on
later EEG nights" (Q.T. Nguyen Diep, H.N. Huynh, C.T.S. Ching, and co-authors).

## What is here

| Folder | Content |
|---|---|
| `src/` | BIDSleep and Sleep-Accel pipelines. `src/q3/` is the corrected analysis that the manuscript reports; the `t01`-`t03c` modules are imported by it and also hold the earlier, superseded runs |
| `external_datasets/` | Code delivered for the EESM19, EESM23 and UESTC analyses, one folder per accepted stage |
| `analysis/` | Post hoc comparison with a scaled window length and fold-local model choice; figure script |
| `configs/`, `requirements.lock.txt` | Settings, participant fold assignment and package versions (Python 3.11.9) |
| `results/` | Aggregate tables. No per-night or per-participant outcome values; the Sleep-Accel selection files also list the public participant IDs with their fold numbers |
| `tests/` | Unit and regression tests used during development |

## Data

No data are redistributed. Obtain them from the original sources:

- BIDSleep 1.0.1, PhysioNet, https://doi.org/10.13026/rees-1092
- Sleep-Accel 1.0.0, PhysioNet, https://doi.org/10.13026/hmhs-py35
- EESM19 1.0.2, OpenNeuro, https://doi.org/10.18112/openneuro.ds005185.v1.0.2
- EESM23 1.0.0, OpenNeuro, https://doi.org/10.18112/openneuro.ds005178.v1.0.0
- UESTC multi-night EEG sleep database, OSF, https://doi.org/10.17605/OSF.IO/GX36M

The Walch comparator calls the upstream code of Walch et al. (https://github.com/ojwalch/sleep_classifiers),
which is not bundled; the commit used is recorded in `configs/t03c_config.json`.

## Limits of this release

- The scripts expect the project folder layout and check SHA-256 values of earlier artefacts, so they will not
  run end to end from a fresh clone without rebuilding those artefacts. A fresh-clone run has not been tested.
- `external_datasets/` holds the delivered files. The run records did not store a hash of the processing code,
  so these files cannot be shown to be identical to the code that produced the stored results.
- The protocol was not deposited in a public registry.
- 3 rows naming single recording sessions were left out of `results/external/p2_results_master.csv`.
- Source paths inside result tables refer to the private project layout.

## Licence

MIT for the code in this repository (see `LICENSE`). The datasets and third-party code keep their own terms.
`SHA256SUMS.txt` lists the hash of every released file.
