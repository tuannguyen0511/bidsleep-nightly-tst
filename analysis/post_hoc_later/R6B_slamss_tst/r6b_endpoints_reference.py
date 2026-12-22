import sys, json, hashlib, importlib.util
from pathlib import Path
import numpy as np
ROOT = Path(sys.argv[1])
def load_r5a():
    f = ROOT/'outputs/R5A_information_test/r5a.py'
    spec = importlib.util.spec_from_file_location('r5a_accepted', f)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    m.np = np            # r5a.py imports numpy only under __main__
    return m
R5 = load_r5a()
ns = R5.replay({R5.R4_CODE: hashlib.sha256((ROOT/R5.R4_CODE).read_bytes()).hexdigest()})

def endpoints(W_new):
    """W_new: {participant_id: nightly TST in night_index order}, same nights as ns['W']."""
    ids, ref, e3, idx = ns['ids'], ns['ref'], ns['e3'], ns['IDX']
    by, E, fold = ns['by'], ns['E'], ns['fold']
    assert set(W_new) == set(by) and all(len(W_new[p]) == len(E[p]) for p in by)
    w3 = np.array([W_new[p][:3].mean() for p in ids])
    null, mu, lam = ns['pred']['NULL_target_mean'], {}, {}
    for k in range(5):                                   # R4 shrinkage, training folds only
        tr = sorted(p for p in by if fold[p] != k)
        mu[k] = np.mean([W_new[p][:3].mean() for p in tr if len(E[p]) >= 4])
        t2, s2 = ns['variance_components']([W_new[p] for p in tr])
        lam[k] = t2 / (t2 + s2 / 3)
    M = np.array([mu[fold[p]] for p in ids]); L = np.array([lam[fold[p]] for p in ids])
    cal, _, coef = R5.fit_oof(w3, ref, np.array([fold[p] for p in ids]))   # R5A calibration
    pred = {'W3_S': w3, 'W3_S_shrunk': null + L * (w3 - M), 'W3_S_calibrated': cal,
            'E3': e3, 'W3_M2': ns['w3'], 'CONST': null}
    err = {k: np.abs(v - ref) for k, v in pred.items()}
    sel6 = np.array([i for i, p in enumerate(ids) if len(E[p]) >= 6])
    out = {'MAE': {k: R5.abs_stats(v, idx)[0] for k, v in err.items()}}
    pairs = [('W3_S','E3'), ('W3_S','W3_M2'), ('W3_S','CONST'), ('W3_S_shrunk','CONST'), ('W3_S_calibrated','CONST')]
    out['contrasts'] = R5.paired(err, pairs, idx)[0]
    for name, s, ix in (('main_41', np.arange(41), idx), ('ge3_target_nights_21', sel6, ns['draws'](len(sel6)))):
        out[name] = {'R2_calibrated': R5.r2(cal[s], ref[s], null[s], ix),
                     'r_raw': R5.corr(w3[s], ref[s], ix, 'Pearson')}
    old = ns['W']
    try:
        ns['W'] = W_new                                  # all_subsets() reads this global
        out['all_subsets_ge4'] = ns['all_subsets'](4)
    finally:
        ns['W'] = old
    return out

if __name__ == '__main__':
    r = endpoints(ns['W'])     # M2 in place of SLAMSS: must reproduce R4 and R5A
    a = json.loads((ROOT/'outputs/R4_posthoc_comparators/r4_result.json').read_text())
    b = json.loads((ROOT/'outputs/R5A_information_test/r5a_result.json').read_text())['cohorts']
    T = []
    def eq(x, y): T.append(abs(x - y) < 1e-6)
    for s, k in (('W3_S','W3'), ('W3_S_shrunk','W3_shrunk')):
        for q, z in (('estimate','MAE'), ('lo','lo'), ('hi','hi')): eq(r['MAE'][s][q], a['mae'][k][z])
    for s, k in (('W3_S - E3','W3 - E3'), ('W3_S - CONST','W3 - NULL_target_mean'), ('W3_S_shrunk - CONST','W3_shrunk - NULL_target_mean')):
        for q, z in (('estimate','diff'), ('lo','lo'), ('hi','hi')): eq(r['contrasts'][s][q], a['contrasts'][k][z])
    for c, d in (('main_41','main_41'), ('ge3_target_nights_21','ge6_eligible_nights')):
        for q in ('estimate','lo','hi'):
            eq(r[c]['R2_calibrated'][q], b[d]['r2_against_NULL_target_mean']['W3_calibrated'][q])
            eq(r[c]['r_raw'][q], b[d]['correlations']['W3-Ref']['Pearson'][q])
    for q in ('estimate','lo','hi'): eq(r['contrasts']['W3_S_calibrated - CONST'][q], b['main_41']['contrasts']['W3_calibrated - NULL_target_mean'][q])
    for q in ('diff','lo','hi','MAE_W3','MAE_E3'): eq(r['all_subsets_ge4'][q], a['night_order']['all_3_night_subsets_ge4'][q])
    print(f'SKELETON_REPLAY={sum(T)}/{len(T)}')
