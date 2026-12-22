"""R4 (EXPLORATORY, post hoc, after external review): null and recalibrated comparators, night-order check.

Reads stored per-night and per-person tables only. Nothing is refitted except training-fold means and
variance components of nightly TST. Every comparator for participant i uses only participants outside
the outer fold of i. Bootstrap: same participant resamples as the primary endpoint (replayed first).
Writes new files next to this script and stops if they exist.
"""
import csv
import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
P = HERE.parents[1]
S2 = P / 'outputs' / 'Q3' / 'S2'
SEED, NBOOT, TOL, MARGIN = 20261121, 2000, 1e-6, 15.0
inputs = {}


def rows(path):
    inputs[path.relative_to(P).as_posix()] = hashlib.sha256(path.read_bytes()).hexdigest()
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def check(cond, what):
    if not cond:
        raise SystemExit('CHECK_FAILED: ' + what)


by = {}
for r in rows(S2 / 'per_night_errors.csv'):
    check(r['model'] == 'M2' and r['window_type'] == 'watch_primary' and r['label_source'] == 'expert_label', 'row type')
    by.setdefault(r['participant_id'], []).append(r)
E, W = {}, {}
for p, v in by.items():
    v.sort(key=lambda r: int(r['night_index']))
    E[p] = np.array([float(r['TST_EEG_min']) for r in v])
    W[p] = np.array([float(r['TST_watch_min']) for r in v])
fold = {r['participant_id']: int(r['outer_fold'])
        for r in rows(P / 'outputs' / 'T02' / 'split_manifest.csv') if r['outer_role'] == 'TEST'}
check(len(by) == 47 and sum(len(v) for v in by.values()) == 237 and set(by) <= set(fold), 'cohort')

people = rows(S2 / 'per_person_errors.csv')
ids = [r['participant_id'] for r in people]
check(ids == sorted(ids) == sorted(p for p in by if len(E[p]) >= 4) and len(ids) == 41, 'main cohort')
ref = np.array([E[p][3:].mean() for p in ids])
w3 = np.array([W[p][:3].mean() for p in ids])
e3 = np.array([E[p][:3].mean() for p in ids])
for key, mine in (('Ref', ref), ('W3', w3), ('E3', e3)):
    check(np.max(np.abs(mine - np.array([float(r[key]) for r in people]))) < TOL, 'stored ' + key)


def draws(n):
    rng = np.random.default_rng(SEED)
    return np.array([rng.integers(0, n, size=n) for _ in range(NBOOT)])


IDX = draws(41)
stored = np.array([float(r['MAE_W3']) for r in rows(S2 / 'bootstrap_draws_primary.csv')])
check(np.max(np.abs(stored - np.abs(w3 - ref)[IDX].mean(axis=1))) < TOL, 'primary draws')


def contrast(a, b, idx):
    """MAE(a) - MAE(b) from absolute errors, with percentile 95% CI."""
    d = a - b
    lo, hi = np.percentile(d[idx].mean(axis=1), [2.5, 97.5])
    return {'diff': float(d.mean()), 'lo': float(lo), 'hi': float(hi), 'upper_below_15': bool(hi < MARGIN)}


def variance_components(arrays):
    """One-way random effects, ANOVA estimator for unbalanced groups: (between, within)."""
    n = np.array([len(a) for a in arrays], float)
    total = np.concatenate(arrays)
    grand = total.mean()
    msb = sum(len(a) * (a.mean() - grand) ** 2 for a in arrays) / (len(arrays) - 1)
    msw = sum(((a - a.mean()) ** 2).sum() for a in arrays) / (len(total) - len(arrays))
    n0 = (n.sum() - (n ** 2).sum() / n.sum()) / (len(arrays) - 1)
    return max((msb - msw) / n0, 0.0), msw


# Training-fold quantities. "main" = training participants with at least four eligible nights.
train = {}
for k in range(5):
    all_p = sorted(p for p in by if fold[p] != k)
    main = [p for p in all_p if len(E[p]) >= 4]
    t = {'mu_target': np.mean([E[p][3:].mean() for p in main]),
         'mu_E3': np.mean([E[p][:3].mean() for p in main]),
         'mu_W3': np.mean([W[p][:3].mean() for p in main]),
         'mu_allnights': np.mean([E[p].mean() for p in all_p])}
    for name, data in (('E', E), ('W', W)):
        tau2, s2 = variance_components([data[p] for p in all_p])
        t['lambda_' + name] = tau2 / (tau2 + s2 / 3)
        t['tau2_' + name], t['s2_' + name] = tau2, s2
    train[k] = t


def tr(key):
    return np.array([train[fold[p]][key] for p in ids])


pred = {
    'W3': w3,
    'E3': e3,
    'NULL_target_mean': tr('mu_target'),
    'NULL_nights123_mean': tr('mu_E3'),
    'NULL_allnights_mean': tr('mu_allnights'),
    'E3_offset': e3 - tr('mu_E3') + tr('mu_target'),
    'W3_offset': w3 - tr('mu_W3') + tr('mu_target'),
    'E3_shrunk': tr('mu_target') + tr('lambda_E') * (e3 - tr('mu_E3')),
    'W3_shrunk': tr('mu_target') + tr('lambda_W') * (w3 - tr('mu_W3')),
}
err = {k: np.abs(v - ref) for k, v in pred.items()}
mae = {}
for k, a in err.items():
    lo, hi = np.percentile(a[IDX].mean(axis=1), [2.5, 97.5])
    mae[k] = {'MAE': float(a.mean()), 'lo': float(lo), 'hi': float(hi),
              'mean_signed': float((pred[k] - ref).mean())}
pairs = [('W3', 'E3'), ('W3', 'NULL_target_mean'), ('E3', 'NULL_target_mean'),
         ('W3', 'NULL_nights123_mean'), ('E3', 'NULL_nights123_mean'),
         ('W3', 'NULL_allnights_mean'), ('E3', 'NULL_allnights_mean'),
         ('NULL_target_mean', 'E3'), ('NULL_nights123_mean', 'E3'), ('NULL_allnights_mean', 'E3'),
         ('W3_offset', 'E3_offset'), ('W3_shrunk', 'E3_shrunk'),
         ('W3', 'E3_shrunk'), ('E3_shrunk', 'NULL_target_mean'), ('W3_shrunk', 'NULL_target_mean')]
contrasts = {f'{a} - {b}': contrast(err[a], err[b], IDX) for a, b in pairs}


def all_subsets(min_nights):
    """Every choice of three predictor nights; target = mean of the other nights; average per person."""
    sel = sorted(p for p in by if len(E[p]) >= min_nights)
    ew, ee = [], []
    for p in sel:
        n = len(E[p])
        a, b = [], []
        for c in combinations(range(n), 3):
            c = list(c)
            rest = [i for i in range(n) if i not in c]
            target = E[p][rest].mean()
            a.append(abs(W[p][c].mean() - target))
            b.append(abs(E[p][c].mean() - target))
        ew.append(np.mean(a))
        ee.append(np.mean(b))
    ew, ee = np.array(ew), np.array(ee)
    return {'n': len(sel), 'MAE_W3': float(ew.mean()), 'MAE_E3': float(ee.mean()),
            **contrast(ew, ee, draws(len(sel)))}


order = {f'all_3_night_subsets_ge{m}': all_subsets(m) for m in (4, 5)}


def later_targets(min_nights):
    sel = [i for i, p in enumerate(ids) if len(E[p]) >= min_nights]
    return {'n': len(sel), 'MAE_W3': float(err['W3'][sel].mean()), 'MAE_E3': float(err['E3'][sel].mean()),
            'MAE_NULL_target_mean': float(err['NULL_target_mean'][sel].mean()),
            'W3_minus_E3': contrast(err['W3'][sel], err['E3'][sel], draws(len(sel))),
            'W3_minus_NULL': contrast(err['W3'][sel], err['NULL_target_mean'][sel], draws(len(sel)))}


subsets = {f'target_nights_ge{m - 3}': later_targets(m) for m in (5, 6)}

result = {
    'label': 'EXPLORATORY_POST_HOC_AFTER_EXTERNAL_REVIEW',
    'n_participants': 41, 'bootstrap_replicates': NBOOT, 'seed': SEED,
    'replay_checks': 'PASS (Ref, W3, E3, primary bootstrap draws; tolerance 1e-6)',
    'mae': mae, 'contrasts': contrasts, 'night_order': order, 'more_target_nights': subsets,
    'training_quantities_by_fold': {k: {a: float(b) for a, b in v.items()} for k, v in train.items()},
    'numpy': np.__version__, 'input_sha256': inputs,
}
with (HERE / 'r4_result.json').open('x', encoding='utf-8') as f:
    json.dump(result, f, indent=2)
for k, v in mae.items():
    print(f"MAE {k:22s} {v['MAE']:6.2f} ({v['lo']:.2f} to {v['hi']:.2f}) signed {v['mean_signed']:6.2f}")
for k, v in contrasts.items():
    print(f"D   {k:40s} {v['diff']:7.2f} ({v['lo']:.2f} to {v['hi']:.2f}) below15={v['upper_below_15']}")
print(json.dumps({'order': order, 'subsets': subsets}, indent=1))
for k, v in train.items():
    print(k, {a: round(float(b), 3) for a, b in v.items()})
