"""NCHU_5090_A02-R7. Exploratory, post hoc after a simulated review. Reads existing data only.

Writes one new directory (default outputs/R7_review_response) and refuses to overwrite it.
Outputs hold aggregate values only.
"""
import argparse, csv, hashlib, importlib.util, json, math, os, sys, time, traceback
from pathlib import Path
for _k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '1'
from concurrent.futures import ProcessPoolExecutor

PROJECT, ORDER = 'NCHU_5090_A02', 'NCHU_5090_A02-R7'
LABEL = 'EXPLORATORY_POST_HOC_AFTER_SIMULATED_REVIEW'
SEED_B, NSPLIT, NBOOT_B, NSIM_B = 20261222, 200, 200, 2000
HERE = Path(__file__).resolve().parent
RULE = HERE / 'R7_B_RULE.md'
RULE_SHA = '5fc73c793f8317f96d1447f3ae9ce52c810967e1c1afd503ad2baaca9cb97913'
R5C = 'outputs/R5C_A1_framework/r5c.py'
RAW = 'Shared_Data/raw/BIDSleep_v1.0.1/extracted'
INPUTS = {
    'outputs/Q3/S2/per_night_errors.csv': '68b3d126959ac44ffd7aa352bd57d55b8db7df0e4d5d4804b5e282bb59d3a2d8',
    'outputs/Q3/S2/per_person_errors.csv': '398e20a0bca3d2012328eb93e2160f554944be1ff92edac1167d3fbb62fad697',
    'outputs/T02/windows_bidsleep.csv': 'dd60beb1bda3eb9ad0f184db40e277163aa75b98b5aaad12c5a73f35f0a8063c',
    'outputs/T02/split_manifest.csv': '8a7310d61d950c89fdafe7b14cf781d39836ba62ee65319b6806208857d86ecd',
    'outputs/R6B_slamss_tst/S2A/s2a_nights.csv': 'ce9fbb3e61d1fd7d52be5f73d107c031fda244c5a3cb31075b64ccc806671340',
    'outputs/T02/epoch_build_manifest.csv': 'ea8cc5fc28ac11be97ffed2494147534168cae5bc80d7594ce2387d21fa9d601',
    # Not in the order's list; needed for the reasons in DECISIONS.
    'outputs/Q3/S1/watch_windows.csv': '012e990e84b8c49f0154aefda251e27c55b9210c9b7f0a7022884883d119dcff',
    R5C: '06f2879bd74b0c2e88f1bfce2965bc7af3bca88ac76831b521d6c5f1bd973cb3',
    'outputs/R5C_A1_framework/r5c_result.json': 'f187c3fbf49663a66ecbe9e0bb9521650524f0baf033de455b18fec813c828ec',
    'outputs/R5C_A1_framework/grid.csv': 'e9e8e22c2459dc8091b3faf840d6b1effb0a711de51d33219231d3b6c66863e8',
}
DECISIONS = [
    'A: search_start_utc in outputs/T02/windows_bidsleep.csv (the file named in the order) is the start from before the Q3 correction, which was tied to the label grid. The run therefore reports two anchors: T02 (as ordered) and Q3 (outputs/Q3/S1/watch_windows.csv, watch-only start, the one behind the primary result).',
    'A: c is the mean over training participants of their mean nightly EEG TST/L, over all 47 participants with eligible nights (errors are scored in the 41). This is the rule of the existing training-scaled window length (T03 baseline_nights), whose stored result is replayed first. A c averaged over nights instead of people is a sensitivity analysis.',
    'A: L1 and L2 use all finite motion rows with search_start <= t < search_start + 16 h. Neither the maximum nor the set of occupied 5-s bins depends on row order, so time reversals need no re-sorting; they are counted.',
    'A: additions to the order: contrast with the constant, a length-capped count, and a nightly MAE split by whether the recording reaches the 16-h limit.',
    'B: all 47 participants are halved; estimators for half B are trained on half A only. Parameter bootstrap 200, cohort simulations 2000 per evaluation.',
    'C: the covariance is the pooled within-person covariance on trend-removed EEG, re-estimated in every bootstrap draw. It also enters the shrinkage and calibration coefficients of the watch.',
    'D: the order does not state a total SD. 65 min (the grid value) is the main case and 69.4 min (estimated 34.4 and 60.3) a sensitivity case. m is drawn with probabilities 12, 8, 14 and 7 out of 41. The between-person covariance of TST and device error cancels in W3-E3 and has no effect.',
]
NAMES = ['W3', 'E3', 'NULL_target_mean', 'W3_shrunk', 'E3_shrunk', 'W3_calibrated', 'E3_calibrated']
CON = 'NULL_target_mean'
SIGN = [a + ' - ' + CON for a in NAMES if a != CON]
QB = NAMES + ['W3 - E3'] + SIGN


def need(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def load(root):
    """Import the accepted R5C module from the project, after its hash check."""
    global R, np, pd
    p = Path(root) / R5C
    need(sha(p) == INPUTS[R5C], 'R5C_SHA')
    spec = importlib.util.spec_from_file_location('r5c_accepted', p)
    R = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(R)
    R.modules()
    import numpy as np
    import pandas as pd
    np, pd = R.np, R.pd


# ---------------------------------------------------------------- A
def scan(job):
    """Length measures of one raw motion file for each anchor. Reader identical to hdcza._iter_motion_chunks."""
    import numpy as np
    import pandas as pd
    key, path, anchors = job
    last = {a: -math.inf for a in anchors}
    bins = {a: np.zeros(11520, bool) for a in anchors}
    rev, prev, end = 0, -math.inf, -math.inf
    for ch in pd.read_csv(path, header=None, names=['t', 'x', 'y', 'z'], sep=',', dtype=str,
                          chunksize=180000, encoding='utf-8-sig'):
        v = ch.apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
        t = v[np.isfinite(v).all(axis=1), 0]
        if not len(t):
            continue
        rev += int((np.diff(t) < 0).sum()) + int(t[0] < prev)
        prev = t[-1]
        end = max(end, float(t.max()))
        for a, s in anchors.items():
            u = t[(t >= s) & (t < s + 57600)]
            if len(u):
                last[a] = max(last[a], float(u.max()))
                bins[a][np.minimum(np.floor((u - s) / 5).astype(int), 11519)] = True
    return key, {a: ((last[a] - s) / 60, bins[a].sum() * 5 / 60, (end - s) / 60) for a, s in anchors.items()}, rev


def ci(x):
    return [float(v) for v in np.percentile(x, [2.5, 97.5])]


def est(d, idx):
    lo, hi = ci(d[idx].mean(axis=1))
    return {'estimate': float(d.mean()), 'lo': lo, 'hi': hi}


def factor(L, E, fold, people, k, by_night=False):
    r = [E[p] / L[p] for p in people if fold[p] != k]
    return float(np.concatenate(r).mean() if by_night else np.mean([x.mean() for x in r]))


def part_a(root, g, jobs):
    P = Path(root)
    d = pd.read_csv(P / 'outputs/Q3/S2/per_night_errors.csv').sort_values(['participant_id', 'night_index'])
    t02 = pd.read_csv(P / 'outputs/T02/windows_bidsleep.csv').set_index(['participant_id', 'night_index'])
    q3 = pd.read_csv(P / 'outputs/Q3/S1/watch_windows.csv').set_index(['participant_id', 'night_index'])
    src = pd.read_csv(P / 'outputs/T02/epoch_build_manifest.csv', dtype={'source_folder': str}).set_index(['participant_id', 'night_index'])
    m2 = pd.read_csv(P / 'outputs/R6B_slamss_tst/S2A/s2a_nights.csv').set_index(['participant_id', 'night_index'])
    keys = list(zip(d.participant_id, d.night_index))
    need(np.allclose(m2.loc[keys, 'TST_M2_min'], d.TST_watch_min, atol=1e-6)
         and np.allclose(m2.loc[keys, 'TST_EEG_min'], d.TST_EEG_min, atol=1e-6), 'S2A_TABLE_DISAGREES')
    sec = lambda s: pd.Timestamp(s).timestamp()
    work = [(k, str(P.parent / RAW / k[0] / src.loc[k, 'source_folder'] / 'motion.csv'),
             {'T02': sec(t02.loc[k, 'search_start_utc']), 'Q3': sec(q3.loc[k, 'search_start_utc'])}) for k in keys]
    got, rev = {}, 0
    with ProcessPoolExecutor(jobs) as ex:
        for i, (k, v, r) in enumerate(ex.map(scan, work), 1):
            got[k] = v
            rev += r > 0
            if i % 40 == 0 or i == len(work):
                print(f'A_RAW={i}/{len(work)}', flush=True)
    ids, E, W, fold, idx = g['ids'], g['E'], g['W'], g['fold'], g['IDX']
    ref, eE, eW, eC = g['ref'], g['err']['E3'], g['err']['W3'], g['err'][CON]
    by = {p: [k for k in keys if k[0] == p] for p in g['by']}

    def evaluate(L, by_night=False):
        c = {k: factor(L, E, fold, sorted(by), k, by_night) for k in range(5)}
        T = {p: c[fold[p]] * L[p] for p in ids}
        e = np.abs(np.array([T[p][:3].mean() for p in ids]) - ref)
        d3 = est(e - eE, idx)
        return T, {'c_by_fold': list(c.values()), 'MAE_W3_len': est(e, idx), 'delta3_len': d3,
                   'upper_below_15': d3['hi'] < 15, 'W3_len - W3_M2': est(e - eW, idx),
                   'W3_len - constant': est(e - eC, idx),
                   'nightly_MAE': float(np.abs(np.concatenate([T[p] - E[p] for p in ids])).mean())}

    win = {p: d[d.participant_id == p].window_length_min.to_numpy(float) for p in by}
    _, base = evaluate(win)
    s4 = pd.read_csv(P / 'outputs/Q3/S2/bootstrap_S4_BASELINE_OUTERTRAIN.csv')
    col = [c for c in s4 if c == 'MAE_W3']
    need(len(col) == 1, 'S4_COLUMN')
    e = np.abs(np.array([np.mean(base['c_by_fold'][fold[p]] * win[p][:3]) for p in ids]) - ref)
    need(np.allclose(e[idx].mean(axis=1), s4.MAE_W3, atol=1e-6), 'S4_REPLAY')
    print('A_REPLAY_S4_WINDOW_LENGTH=PASS', flush=True)
    m2_err = np.abs(np.concatenate([W[p] - E[p] for p in ids]))
    out = {'n_participants': len(ids), 'n_nights_main': len(m2_err), 'n_nights_read': len(keys),
           'files_with_time_reversals': rev, 'nightly_MAE_M2': float(m2_err.mean()),
           'window_length_baseline': base, 'lengths': {}}
    for a in ('T02', 'Q3'):
        for j, name in enumerate(('L1', 'L2')):
            L = {p: np.array([got[k][a][j] for k in by[p]]) for p in by}
            need(all((v > 0).all() for v in L.values()), 'EMPTY_LENGTH')
            T, r = evaluate(L)
            _, r['sensitivity_night_weighted_c'] = evaluate(L, True)
            over = np.concatenate([[got[k][a][2] > 960 for k in by[p]] for p in ids])
            le = np.abs(np.concatenate([T[p] - E[p] for p in ids]))
            flat = np.concatenate([L[p] for p in ids])
            r.update(length_quartiles_min=[float(x) for x in np.percentile(flat, [25, 50, 75])],
                     nights_file_beyond_16h=int(over.sum()),
                     nightly_MAE_file_within_16h={'n': int((~over).sum()), 'length': float(le[~over].mean()), 'M2': float(m2_err[~over].mean())},
                     nightly_MAE_file_beyond_16h={'n': int(over.sum()), 'length': float(le[over].mean()), 'M2': float(m2_err[over].mean())} if over.any() else None)
            out['lengths'][name + '_' + a] = r
    return out


# ---------------------------------------------------------------- C (also used by B with C = 0)
def coef(p, k):
    return R.coefficients({**p, 'D': p['D'] + 2 * p['C']}, k)


def analytic(p, k, m, shift):
    q = {**p, 'D': p['D'] + 2 * p['C']}  # only the sum W + D + 2C (or D + 2C beside W) enters
    return R.analytic(q, k, m, shift)


def simulate(p, k, m, shift, z):
    B, W, U, D, c, C, beta = [p[x] for x in ('B', 'W', 'U', 'D', 'c', 'C', 'beta')]
    le, lw, cw = coef(p, k)
    div = lambda a, b: np.divide(a, b, out=np.zeros_like(np.asarray(b, dtype=float)), where=b > 0)
    b = np.sqrt(B) * z[..., 0]
    a = div(c, np.sqrt(B))
    u = a * z[..., 0] + np.sqrt(np.maximum(U - a * a, 0)) * z[..., 1]
    ep, et = np.sqrt(W / k) * z[..., 2], np.sqrt(W / m) * z[..., 3]
    r = div(C, np.sqrt(W))
    d = (r * z[..., 2] + np.sqrt(np.maximum(D - r * r, 0)) * z[..., 4]) / np.sqrt(k)
    x, t = b + ep, b + et
    w = x + u + d
    return np.abs(np.stack(np.broadcast_arrays(shift + beta + w - t, shift + x - t, -t, lw * w - t, le * x - t,
                                               cw * w - t, le * x - t), axis=-1))


def contrasts(v):
    """7 MAEs -> the 14 quantities of QB."""
    i = NAMES.index
    ds = [v[..., i('W3')] - v[..., i('E3')]] + [v[..., i(a)] - v[..., i(CON)] for a in NAMES if a != CON]
    return np.concatenate([v, np.stack(ds, axis=-1)], axis=-1)


def fit_params(gs):
    s = R.profile([x[:, 0] for x in gs], True)[2]
    q = R.moment(gs, s)
    q['C'] = q['within_cov']
    return q


def self_test():
    rng = np.random.default_rng(1)
    worst = 0.
    for _ in range(8):
        B, W, U, D = rng.uniform(400, 3500, 4)
        p = dict(B=B, W=W, U=U, D=D, c=rng.uniform(-.7, .7) * math.sqrt(B * U), C=rng.uniform(-.7, .7) * math.sqrt(W * D), beta=rng.uniform(-15, 15))
        k, m, s = int(rng.integers(1, 7)), int(rng.integers(1, 5)), rng.uniform(-20, 20)
        o = simulate(p, k, m, s, rng.normal(size=(1000000, 5))).mean(0)
        worst = max(worst, float(np.max(np.abs(o / analytic(p, k, m, s) - 1))))
        z = rng.normal(size=(500, 5))
        p0 = {**p, 'C': 0.}
        need(np.allclose(simulate(p0, k, m, s, z), R.simulate(p0, k, m, s, z), atol=1e-9), 'SELFTEST_C0')
    need(worst < .005, f'SELFTEST_ANALYTIC {worst}')
    # Night-level simulation, independent of the closed form, for the covariance term in W3.
    n, k, m = 400000, 3, 2
    W, D, C = 3600., 2350., -1020.
    L = np.linalg.cholesky([[W, C], [C, D]])
    ed = rng.normal(size=(n, k, 2)) @ L.T
    e = ed.sum(2).mean(1) + rng.normal(0, 21.7, n) - 9.3 - rng.normal(0, 60, (n, m)).mean(1)
    a = analytic(dict(B=1186., W=W, U=21.7 ** 2, D=D, c=0., C=C, beta=-9.3), k, m, 0.)[0]
    need(abs(np.abs(e).mean() / a - 1) < .005, 'SELFTEST_NIGHT_LEVEL')
    print(f'SELF_TEST=PASS worst_relative_error={worst:.5f}', flush=True)
    return {'status': 'PASS', 'worst_relative_error': worst}


def part_c(g, gs, r5a, stored):
    point = fit_params(gs)
    old = stored['B']['BIDSleep']['point']
    need(all(abs(point[k] - old[k]) < 1e-3 * max(1, abs(old[k])) for k in ('B', 'W', 'U', 'D', 'c', 'beta', 'slope', 'within_cov')), 'COMPONENT_REPLAY')
    slope = old['slope']
    point = {**R.moment(gs, slope), }
    point['C'] = point['within_cov']
    bs = [fit_params([gs[i] for i in ix]) for ix in R.indices(len(gs))]
    pick = np.random.default_rng(R.SEED).integers(0, len(bs), R.NS)
    boot = {k: np.array([bs[i][k] for i in pick])[:, None] for k in ('B', 'W', 'U', 'D', 'c', 'beta', 'slope', 'C')}
    n = np.array([len(g['E'][p]) for p in g['ids']])
    res = {'components': {k: float(point[k]) for k in ('B', 'W', 'U', 'D', 'c', 'C', 'beta', 'slope')},
           'within_cov_ci': ci(np.array([b['C'] for b in bs])),
           'within_corr': float(point['C'] / math.sqrt(point['W'] * point['D']))}
    for tag in ('without_cov', 'with_cov'):
        p, b = dict(point), dict(boot)
        if tag == 'without_cov':
            p['C'], b['C'] = 0., np.zeros_like(boot['C'])
        out, inside, outside, total = {}, 0, [], 0
        for name, mask in (('main_41', n >= 4), ('ge6_eligible_nights', n >= 6)):
            ns = n[mask]
            z = np.random.default_rng(R.SEED).normal(size=(R.NS, len(ns), 5))
            a = R.withdiff(analytic(p, 3, ns - 3, -slope * ns / 2.).mean(0))
            f = R.withdiff(simulate(p, 3, ns - 3, -slope * ns / 2., z).mean(1))
            u = R.withdiff(simulate(b, 3, ns - 3, -b['slope'] * ns / 2., z).mean(1))
            ob = R.obs_for(g, r5a, mask, name)
            out[name] = {'n': int(mask.sum())}
            for i, q in enumerate(R.QUANT):
                v = R.compare(a[i], f[:, i], u[:, i], *ob[q])
                out[name][q] = v
                total += 1
                inside += v['inside_param_interval']
                if not v['inside_param_interval']:
                    outside.append(name + ': ' + q)
                if tag == 'without_cov':
                    s = stored['C'][name]['metrics'][q]
                    need(abs(v['estimate'] - s['estimate']) < 1e-6 and abs(v['lo'] - s['lo']) < 1e-6
                         and abs(v['param_lo'] - s['param_lo']) < .05 and abs(v['param_hi'] - s['param_hi']) < .05, 'R5C_REPLAY ' + q)
        out.update(inside=inside, total=total, outside=outside)
        res[tag] = out
    need(res['without_cov']['inside'] == stored['C']['criterion']['inside'], 'R5C_REPLAY_COUNT')
    print('C_REPLAY_R5C=PASS', flush=True)
    return res


# ---------------------------------------------------------------- B
def init_b(root, data):
    global DATA
    load(root)
    DATA = data


def half(train, test, rng):
    """Predict and observe test-half errors with everything estimated on the training half."""
    tr, te = [DATA[i] for i in train], [DATA[i] for i in test]
    main = [x for x in tr if len(x) >= 4]
    te = [x for x in te if len(x) >= 4]
    s3 = lambda xs, j: np.array([(x[:3, 0] + (x[:3, 1] if j else 0)).mean() for x in xs])
    tgt = lambda xs: np.array([x[3:, 0].mean() for x in xs])
    y, mu = tgt(te), tgt(main).mean()
    pred = {CON: np.full(len(te), mu)}
    for j, nm in ((1, 'W3'), (0, 'E3')):
        x, xm = s3(te, j), s3(main, j)
        b, w = R.anova([v[:, 0] + (v[:, 1] if j else 0) for v in tr])
        sl = np.cov(xm, tgt(main))[0, 1] / xm.var(ddof=1)
        pred[nm] = x
        pred[nm + '_shrunk'] = mu + b / (b + w / 3) * (x - xm.mean())
        pred[nm + '_calibrated'] = mu + sl * (x - xm.mean())
    obs = contrasts(np.array([np.abs(pred[q] - y).mean() for q in NAMES]))
    ns = np.array([len(x) for x in te])
    p = fit_params(tr)
    p['C'] = 0.
    a = contrasts(analytic(p, 3, ns - 3, -p['slope'] * ns / 2.).mean(0))
    bs = [fit_params([tr[i] for i in rng.integers(0, len(tr), len(tr))]) for _ in range(NBOOT_B)]
    pick = rng.integers(0, NBOOT_B, NSIM_B)
    b = {k: np.array([bs[i][k] for i in pick])[:, None] for k in ('B', 'W', 'U', 'D', 'c', 'beta', 'slope')}
    b['C'] = np.zeros((NSIM_B, 1))
    v = contrasts(simulate(b, 3, ns - 3, -b['slope'] * ns / 2., rng.normal(size=(NSIM_B, len(ns), 5))).mean(1))
    lo, hi = np.percentile(v, [2.5, 97.5], axis=0)
    return np.stack([a, obs, lo, hi]), len(te)


def split(i):
    rng = np.random.default_rng([SEED_B, i])
    o = rng.permutation(len(DATA))
    h = len(DATA) // 2
    return [half(o[:h], o[h:], rng), half(o[h:], o[:h], rng)]


def part_b(root, gs, jobs):
    rows, sizes = [], []
    with ProcessPoolExecutor(jobs, initializer=init_b, initargs=(str(root), gs)) as ex:
        for i, r in enumerate(ex.map(split, range(NSPLIT)), 1):
            for v, n in r:
                rows.append(v)
                sizes.append(n)
            if i % 50 == 0:
                print(f'B_SPLITS={i}/{NSPLIT}', flush=True)
    v = np.array(rows)  # evaluation x (pred, obs, lo, hi) x quantity
    ins = (v[:, 1] >= v[:, 2]) & (v[:, 1] <= v[:, 3])
    sg = np.sign(v[:, 0]) == np.sign(v[:, 1])
    out = {'evaluations': len(v), 'test_n_range': [min(sizes), max(sizes)], 'quantities': {}}
    for j, q in enumerate(QB):
        o = {'coverage': float(ins[:, j].mean()), 'median_predicted': float(np.median(v[:, 0, j])), 'median_observed': float(np.median(v[:, 1, j])),
             'median_PI_width': float(np.median(v[:, 3, j] - v[:, 2, j]))}
        if ' - ' in q:
            o.update(sign_correct=float(sg[:, j].mean()), predicted_negative=float((v[:, 0, j] < 0).mean()), observed_negative=float((v[:, 1, j] < 0).mean()),
                     PI_excludes_zero=float(((v[:, 2, j] > 0) | (v[:, 3, j] < 0)).mean()))
        out['quantities'][q] = o
    cov = float(ins.mean())
    signs = {q: out['quantities'][q]['sign_correct'] for q in SIGN}
    out['rule'] = {'pooled_coverage': cov, 'coverage_pass': cov >= .80, 'signs': signs, 'sign_pass': all(x >= .80 for x in signs.values())}
    out['rule']['PASS'] = out['rule']['coverage_pass'] and out['rule']['sign_pass']
    return out


# ---------------------------------------------------------------- D
def need_n(delta, s):
    zc = float(R.norm.ppf(.975) + R.norm.ppf(.8))
    return max(2, math.ceil((zc * s / (15 - delta)) ** 2)) if delta < 15 else None


def part_d(root):
    grid = pd.read_csv(Path(root) / 'outputs/R5C_A1_framework/grid.csv', dtype={'n_needed': str})

    def case(sd, su, sdn, rho, beta, slope, C, ms, probs, ndraw, seed):
        p = dict(B=rho * sd ** 2, W=(1 - rho) * sd ** 2, U=su ** 2, D=sdn ** 2, c=0., C=C, beta=beta)
        rng = np.random.default_rng(seed)
        a = analytic(p, 3, np.array(ms), -slope * (3 + np.array(ms)) / 2.)
        dl = float(np.dot(a[:, 0] - a[:, 1], probs))
        m = rng.choice(ms, size=ndraw, p=probs)
        v = simulate(p, 3, m, -slope * (3 + m) / 2., rng.normal(size=(ndraw, 5)))
        s = float(np.std(v[:, 0] - v[:, 1], ddof=1))
        return {'delta3': dl, 'SD_paired_difference': s, 'n_needed': need_n(dl, s)}

    # Replay grid cells (total SD 65, k 3, m 3): same formula, independent draws, so 5% tolerance.
    chk = []
    for rho, sdn in ((.1, 30), (.25, 30), (.5, 30), (.25, 60)):
        g = grid[(grid.rho == rho) & (grid.total_SD == 65) & (grid.k == 3) & (grid.m == 3) & (grid.sigma_D == sdn) & (grid.sigma_U == 20) & (grid.beta == 0)]
        need(len(g) == 1, 'GRID_CELL')
        mine = case(65., 20., float(sdn), rho, 0., 0., 0., [3], [1.], 1000000, 7)
        want = int(g.n_needed.iloc[0])
        need(abs(mine['delta3'] - g.delta.iloc[0]) < 1e-6 and abs(mine['n_needed'] / want - 1) < .05, 'GRID_REPLAY')
        chk.append({'rho': rho, 'sigma_D': sdn, 'grid_n': want, 'replayed_n': mine['n_needed']})
    print('D_REPLAY_GRID=PASS', flush=True)
    ms, pr = [1, 2, 3, 4], np.array([12, 8, 14, 7]) / 41
    out = {'grid_replay': chk, 'cases': {}}
    for sd in (65., 69.4):
        for name, beta, slope, C in (('i_none', 0., 0., 0.), ('ii_trend_bias', -9.3, -6.8, 0.), ('iii_trend_bias_cov', -9.3, -6.8, -1020.)):
            r = case(sd, 21.7, 48.5, .25, beta, slope, C, ms, pr, 20000, 20261121)
            r['n_needed_1e6_draws'] = case(sd, 21.7, 48.5, .25, beta, slope, C, ms, pr, 1000000, 20261121)['n_needed']
            out['cases'][f'{name}_SD{sd:g}'] = r
    return out


# ---------------------------------------------------------------- E
def part_e(root):
    base = Path(root).parent / RAW
    other = sorted({f.name for d in base.iterdir() for f in ([d] if d.is_file() else d.rglob('*'))
                    if f.is_file() and f.name not in ('motion.csv', 'hr.csv', 'labels.mat')})
    from scipy.io import whosmat
    fields = sorted({v[0] for f in base.glob('*/*/labels.mat') for v in whosmat(f)})
    import re
    hit = [n for n in other if re.search(r'\b(sex|gender|female|male)\b', (base / n).read_text(encoding='utf-8-sig', errors='replace'), re.I)] if all((base / n).is_file() for n in other) else ['UNEXPECTED_FILES']
    need(not hit and set(fields) <= {'dreem_label', 'expert_label', 'recStart'}, f'E_NEEDS_MANUAL_CHECK {hit} {fields}')
    return {'status': 'NOT_AVAILABLE', 'reason': 'The local BIDSleep v1.0.1 release has no participant-level sex field.',
            'other_files_checked': other, 'label_file_fields': fields}


# ---------------------------------------------------------------- run
def flatten(x, path=''):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from flatten(v, f'{path}/{k}' if path else str(k))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield from flatten(v, f'{path}/{i}')
    else:
        yield path, x


def summary(r):
    f = lambda v: f"{v['estimate']:.1f} ({v['lo']:.1f} to {v['hi']:.1f})"
    o = [f'# {ORDER} summary', '', f'Label: {LABEL}. Minutes unless stated. The primary endpoint is unchanged.', '']
    failed = {k: v for k, v in r['sections'].items() if v.get('status') == 'NOT_RUN'}
    for k, v in failed.items():
        o.append(f"- Section {k} NOT_RUN: {v['reason']}")
    s = r['sections']
    if 'A' not in failed:
        a = s['A']
        o += ['## A. Estimate from recording length only', '', f"Nightly MAE of M2: {a['nightly_MAE_M2']:.1f} ({a['n_nights_main']} nights).", '',
              '| Length | Nightly MAE | MAE(W3_len) | W3_len - E3 | Upper < 15 | W3_len - W3 M2 | W3_len - constant |', '|---|---|---|---|---|---|---|']
        for k, v in [('window length (existing S4)', a['window_length_baseline'])] + list(a['lengths'].items()):
            o.append(f"| {k} | {v['nightly_MAE']:.1f} | {f(v['MAE_W3_len'])} | {f(v['delta3_len'])} | {v['upper_below_15']} | {f(v['W3_len - W3_M2'])} | {f(v['W3_len - constant'])} |")
        o += ['', '| Length | Nights within 16 h: n, length MAE, M2 MAE | Nights beyond 16 h: n, length MAE, M2 MAE |', '|---|---|---|']
        for k, v in a['lengths'].items():
            c = lambda q: 'none' if q is None else f"{q['n']}, {q['length']:.1f}, {q['M2']:.1f}"
            o.append(f"| {k} | {c(v['nightly_MAE_file_within_16h'])} | {c(v['nightly_MAE_file_beyond_16h'])} |")
        o.append('')
    if 'B' not in failed:
        b = s['B']
        o += ['## B. Split-half check of the error model', '', f"Rule: {'PASS' if b['rule']['PASS'] else 'FAIL'} (pooled coverage {b['rule']['pooled_coverage']:.3f}, sign rule {'PASS' if b['rule']['sign_pass'] else 'FAIL'}).", '',
              '| Quantity | Inside 95% PI | Sign correct | Median predicted | Median observed | PI excludes 0 |', '|---|---|---|---|---|---|']
        for q, v in b['quantities'].items():
            o.append(f"| {q.replace(CON, 'constant')} | {v['coverage']:.3f} | {v['sign_correct']:.3f} | {v['median_predicted']:.1f} | {v['median_observed']:.1f} | {v['PI_excludes_zero']:.3f} |" if 'sign_correct' in v
                     else f"| {q.replace(CON, 'constant')} | {v['coverage']:.3f} | | {v['median_predicted']:.1f} | {v['median_observed']:.1f} | |")
        o.append('')
    if 'C' not in failed:
        c = s['C']
        o += ['## C. Within-person covariance in the device equation', '', '| Covariance | Group | Predicted W3 MAE (PI) | Predicted W3 - E3 (PI) | Observed W3 - E3 | Inside PI, both groups |', '|---|---|---|---|---|---|']
        for t in ('without_cov', 'with_cov'):
            for n in ('main_41', 'ge6_eligible_nights'):
                w, d = c[t][n]['W3'], c[t][n]['W3 - E3']
                pi = lambda v: f"{v['estimate']:.1f} ({v['param_lo']:.1f} to {v['param_hi']:.1f})"
                o.append(f"| {t} | {n} | {pi(w)} | {pi(d)} | {d['observed']:.1f} | {c[t]['inside']}/{c[t]['total']}; outside: {', '.join(c[t]['outside']) or 'none'} |")
        o.append('')
    if 'D' not in failed:
        o += ['## D. Participants needed (upper 95% limit < 15, power 80%, k = 3)', '', '| Case | Expected W3 - E3 | SD of paired difference | n | n with 1e6 draws |', '|---|---|---|---|---|']
        for k, v in s['D']['cases'].items():
            o.append(f"| {k} | {v['delta3']:.2f} | {v['SD_paired_difference']:.1f} | {v['n_needed']} | {v['n_needed_1e6_draws']} |")
        o.append('')
    if 'E' not in failed:
        o += ['## E. Sex', '', f"{s['E']['status']}: {s['E']['reason']}", '']
    return '\n'.join(o + ['## Decisions'] + ['- ' + x for x in DECISIONS]) + '\n'


class Tee:
    def __init__(self, f):
        self.f, self.o = f, sys.stdout

    def write(self, s):
        self.o.write(s)
        self.f.write(s)

    def flush(self):
        self.o.flush()
        self.f.flush()


def preflight(root):
    need(root.name == PROJECT, 'PROJECT_FOLDER_NAME')
    need(sys.version_info[:2] == (3, 11), 'PYTHON_3_11_REQUIRED')
    need(sha(RULE) == RULE_SHA, 'RULE_FILE_CHANGED')
    have = {}
    for rel, want in INPUTS.items():
        need((root / rel).is_file(), 'MISSING ' + rel)
        have[rel] = sha(root / rel)
        need(have[rel] == want, 'SHA_MISMATCH ' + rel)
    load(root)
    for rel, want in R.EXPECTED.items():
        if rel.startswith(('outputs/Q3/', 'outputs/R4', 'outputs/R5A', 'src/t03/')):
            have[rel] = sha(root / rel)
            need(have[rel] == want, 'SHA_MISMATCH ' + rel)
    import scipy, statsmodels
    ver = {'python': sys.version.split()[0], 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__, 'statsmodels': statsmodels.__version__}
    print(f'PREFLIGHT=PASS files={len(have)} {json.dumps(ver)}', flush=True)
    return have, ver


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--project', required=True, type=Path)
    ap.add_argument('--out', type=Path, help='trial runs only; default outputs/R7_review_response')
    ap.add_argument('--jobs', type=int, default=8)
    a = ap.parse_args()
    root = a.project.resolve()
    out = (a.out or root / 'outputs/R7_review_response').resolve()
    need(not out.exists(), 'OUTPUT_EXISTS ' + str(out))
    have, ver = preflight(root)
    out.mkdir()
    with (out / 'R7_B_RULE.md').open('xb') as f:
        f.write(RULE.read_bytes())
    log = (out / 'r7.log').open('x', encoding='utf-8', newline='\n')
    sys.stdout = Tee(log)
    print(f'{ORDER} {LABEL}\nRULE_SHA256={RULE_SHA} written before computation', flush=True)
    test = self_test()
    g, _ = R.replay()
    c = g['contrasts']['W3 - E3']
    prim = [round(g['mae']['W3']['MAE'], 1), round(g['mae']['E3']['MAE'], 1), round(c['diff'], 1)]
    need(prim == [53.2, 58.6, -5.4], 'PRIMARY_REPLAY ' + str(prim))
    print(f"PRIMARY_REPLAY=PASS W3={prim[0]} E3={prim[1]} D3={prim[2]} ({c['lo']:.1f} to {c['hi']:.1f})", flush=True)
    d = pd.read_csv(root / 'outputs/Q3/S2/per_night_errors.csv').sort_values(['participant_id', 'night_index'])
    gs = [x[['TST_EEG_min', 'error_min']].to_numpy(float) for _, x in d.groupby('participant_id', sort=True)]
    need(len(gs) == 47 and sum(map(len, gs)) == 237, 'COHORT')
    r5a = R.js('outputs/R5A_information_test/r5a_result.json')
    stored = R.js('outputs/R5C_A1_framework/r5c_result.json')
    sec, bad = {}, 0
    for k, fn in (('A', lambda: part_a(root, g, a.jobs)), ('C', lambda: part_c(g, gs, r5a, stored)),
                  ('D', lambda: part_d(root)), ('E', lambda: part_e(root)), ('B', lambda: part_b(root, gs, a.jobs))):
        t = time.time()
        try:
            sec[k] = fn()
            print(f'SECTION_{k}=DONE seconds={time.time() - t:.0f}', flush=True)
        except Exception as e:
            bad += 1
            sec[k] = {'status': 'NOT_RUN', 'reason': f'{type(e).__name__}: {e}'}
            print(f'SECTION_{k}=NOT_RUN\n' + traceback.format_exc(), flush=True)
    for rel, h in have.items():
        need(sha(root / rel) == h, 'INPUT_CHANGED ' + rel)
    res = {'project_id': PROJECT, 'order_id': ORDER, 'label': LABEL, 'versions': ver, 'input_sha256': have, 'rule_sha256': RULE_SHA, 'self_test': test,
           'primary_replay': {'MAE_W3': g['mae']['W3'], 'MAE_E3': g['mae']['E3'], 'delta3': c}, 'sections': dict(sorted(sec.items())), 'decisions': DECISIONS}
    res = R.clean(res)
    with (out / 'r7_result.json').open('x', encoding='utf-8', newline='\n') as f:
        json.dump(res, f, indent=2, sort_keys=True, allow_nan=False)
    with (out / 'r7_tables.csv').open('x', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['section', 'quantity', 'value'])
        for k, v in res['sections'].items():
            w.writerows([k, p, x] for p, x in flatten(v))
    with (out / 'r7_summary.md').open('x', encoding='utf-8', newline='\n') as f:
        f.write(summary(res))
    print(f"R7={'PASS' if not bad else 'PARTIAL'} sections_not_run={bad} OUTPUT={out}", flush=True)
    sys.stdout = sys.stdout.o
    log.close()
    return 0 if not bad else 1


if __name__ == '__main__':
    try:
        sys.exit(main())
    except RuntimeError as e:
        print('R7=FAIL ' + str(e), flush=True)
        sys.exit(1)
