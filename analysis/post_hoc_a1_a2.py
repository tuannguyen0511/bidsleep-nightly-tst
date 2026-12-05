"""R1 revision analyses (EXPLORATORY, post hoc), Director order D03/D06.

A1: paired MAE difference, M2 minus the training-scaled window length, n=41.
A2: apply the frozen model-family rule inside each outer fold and compare.
Reads stored result tables only. Nothing is refitted.
"""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
S2 = P / 'outputs' / 'Q3' / 'S2'
SEED, NBOOT, TOL = 20261121, 2000, 1e-6
inputs = {}


def rows(path):
    inputs[path.relative_to(P).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(cond, what):
    if not cond:
        raise SystemExit('CHECK_FAILED: ' + what)


nights = rows(S2 / 'per_night_errors.csv')
people = rows(S2 / 'per_person_errors.csv')
split = rows(P / 'outputs' / 'T02' / 'split_manifest.csv')
fold = {r['participant_id']: int(r['outer_fold']) for r in split if r['outer_role'] == 'TEST'}

by = {}
for r in nights:
    by.setdefault(r['participant_id'], []).append(r)
for v in by.values():
    v.sort(key=lambda r: int(r['night_index']))

# Training-scaled window length: mean over training participants of the
# per-participant mean EEG TST / window length (same rule as T03 baseline_nights).
factor = {}
for k in range(5):
    train = sorted(p for p in by if fold[p] != k)
    factor[k] = float(np.mean([np.mean([float(r['TST_EEG_min']) / float(r['window_length_min'])
                                        for r in by[p]]) for p in train]))

ids = [r['participant_id'] for r in people]
check(ids == sorted(ids) and len(ids) == 41, 'participant order')
ref = np.array([float(r['Ref']) for r in people])
w3 = np.array([float(r['W3']) for r in people])
base3 = np.array([np.mean([float(r['window_length_min']) * factor[fold[p]] for r in by[p][:3]])
                  for p in ids])
err_m2 = np.abs(w3 - ref)
err_base = np.abs(base3 - ref)

rng = np.random.default_rng(SEED)
idx = np.array([rng.integers(0, 41, size=41) for _ in range(NBOOT)])
boot_m2 = err_m2[idx].mean(axis=1)
boot_base = err_base[idx].mean(axis=1)

# Reproduce the stored point values and draws before reporting anything new.
for name, mine in (('bootstrap_draws_primary.csv', boot_m2),
                   ('bootstrap_S4_BASELINE_OUTERTRAIN.csv', boot_base)):
    stored = np.array([float(r['MAE_W3']) for r in rows(S2 / name)])
    check(len(stored) == NBOOT and np.max(np.abs(stored - mine)) < TOL, 'draws ' + name)
sens = {(r['analysis'], r['endpoint']): float(r['value_min']) for r in rows(S2 / 'sensitivity.csv')}
check(abs(err_base.mean() - sens[('S4_BASELINE_OUTERTRAIN', 'MAE_W3')]) < TOL, 'baseline MAE')

diff = err_m2 - err_base
draws = diff[idx].mean(axis=1)
lo, hi = np.percentile(draws, [2.5, 97.5])
a1 = {
    'label': 'EXPLORATORY_POST_HOC',
    'contrast': 'MAE_W3(M2) minus MAE_W3(training-scaled window length); negative favours M2',
    'n_participants': 41,
    'bootstrap_replicates': NBOOT,
    'seed': SEED,
    'MAE_M2_min': float(err_m2.mean()),
    'MAE_baseline_min': float(err_base.mean()),
    'difference_min': float(diff.mean()),
    'ci_low_min': float(lo),
    'ci_high_min': float(hi),
    'ci_includes_zero': bool(lo <= 0 <= hi),
    'participants_M2_smaller_error': int(np.sum(diff < 0)),
    'participants_baseline_smaller_error': int(np.sum(diff > 0)),
    'fold_factor': factor,
}

# A2: frozen rule = first model in order B0, M1, M2 whose mean inner macro-F1 is
# the best or within a strict 0.005 of the best, applied to one fold at a time.
cfg_path = P / 'configs' / 't02_a6_config.json'
margin = json.loads(cfg_path.read_text(encoding='utf-8'))['simpler_model_margin_strict']
inputs[cfg_path.relative_to(P).as_posix()] = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
inner = {(int(r['outer_fold']), r['model']): float(r['mean_macro_f1'])
         for r in rows(S2 / 'model_selection_inner.csv') if r['row_kind'] == 'INNER_MEAN'}
a2 = []
for k in range(5):
    m = {name: inner[(k, name)] for name in ('B0', 'M1', 'M2')}
    best = max(m.values())
    chosen = next(name for name in ('B0', 'M1', 'M2') if m[name] >= best or best - m[name] < margin)
    a2.append({'outer_fold': k, 'B0': m['B0'], 'M1': m['M1'], 'M2': m['M2'],
               'M2_minus_M1': m['M2'] - m['M1'], 'rule_margin': margin, 'fold_local_choice': chosen})
all_m2 = all(r['fold_local_choice'] == 'M2' for r in a2)

with (HERE / 'a1_result.json').open('x', encoding='utf-8') as f:
    json.dump(a1, f, indent=2)
with (HERE / 'a1_per_person.csv').open('x', encoding='utf-8', newline='') as f:
    w = csv.writer(f)
    w.writerow(['participant_id', 'outer_fold', 'Ref', 'W3_M2', 'W3_window_baseline',
                'abs_error_M2', 'abs_error_baseline'])
    for i, p in enumerate(ids):
        w.writerow([p, fold[p], ref[i], w3[i], base3[i], err_m2[i], err_base[i]])
with (HERE / 'a2_fold_selection.csv').open('x', encoding='utf-8', newline='') as f:
    w = csv.DictWriter(f, list(a2[0]))
    w.writeheader()
    w.writerows(a2)
with (HERE / 'run_record.json').open('x', encoding='utf-8') as f:
    json.dump({'label': 'EXPLORATORY_POST_HOC', 'numpy': np.__version__,
               'replay_checks': 'PASS (primary draws, S4 draws, S4 MAE; tolerance 1e-6)',
               'a2_all_folds_choose_M2': all_m2,
               'a2_note': ('Fold-local choice equals M2 in every fold, so the fold-local '
                           'predictions are the stored M2 predictions.' if all_m2 else
                           'At least one fold chooses another family.'),
               'input_sha256': inputs}, f, indent=2)
print(json.dumps(a1, indent=2))
for r in a2:
    print(r)
print('all_M2', all_m2)
