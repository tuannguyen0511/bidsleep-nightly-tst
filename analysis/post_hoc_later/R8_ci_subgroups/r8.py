"""NCHU_5090_A02-R8. Exploratory, post hoc after a simulated review. Reads existing data only.

Reuses the accepted R4, R5C and R7 code. Writes aggregate values next to this script and stops if they exist.
"""
import csv, hashlib, json, math, os, sys, time
from pathlib import Path
sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parents[2]
R7DIR = ROOT / 'release_v1_1/bidsleep-nightly-tst/analysis/post_hoc_later/R7_review_response'
sys.path.insert(0, str(R7DIR))
import r7
from concurrent.futures import ProcessPoolExecutor

ORDER, LABEL = 'NCHU_5090_A02-R8', 'EXPLORATORY_POST_HOC_AFTER_SIMULATED_REVIEW'
PINS = {
    'release_v1_1/bidsleep-nightly-tst/analysis/post_hoc_later/R7_review_response/r7.py': '38f9474a7ec8c7e99fa3f473aab93177febff39c9dd7a6a3755596cd86266a84',
    'outputs/R7_review_response/r7_result.json': '4fc28fcbeadfa3a942b0e7becf4b19ca13a405aff43ec9796fadb954da1f7640',
    'outputs/R5B_consecutive_nights/gaps_by_participant.csv': '657110771dfe799efb6a1f79a92e095532ed53c1f238723a90d6d8a6755de508',
    'outputs/R5B_consecutive_nights/r5b_result.json': '30d9da557a8ee7d70b6e6580ec92d8da99f52f58c776b5cfe10a0d09ac63f1e9',
}
DECISIONS = [
    'Written before any new number was seen.',
    'A: 2000 person resamples of the 47 participants (the R5C/R7 index matrix). All variance components, the bias, the trend and the within-person covariance are re-estimated together in each resample.',
    'A: a resample in which no number of nights (or no sample size) satisfies the condition counts as infinite and stays in the percentiles. Quantiles use the inverted CDF when infinite values are present.',
    'A: sample sizes use the estimated components, total nightly SD 69.4 min, so the point values to compare with are the SD69.4 cases of R7-D (162, 102, 46). The SD65 cases (183, 108, 46) are replayed as well. 20 000 simulated persons per resample with common random numbers. The distribution of target nights (12, 8, 14 and 7 of 41) is held fixed.',
    'B: training constants and length factors are those of the 41-participant analysis, by outer fold. Only the evaluated participants change. The restricted target changes the target only.',
    'B: search start is the Q3 anchor (watch only), the one behind 54.0 and 58.9 min.',
    'C: nights valid for both label sets. TST on epochs with a valid label in both sets is the main result; TST of each set on its own valid epochs is a second result. The mean over nights uses a bootstrap over participants.',
    'C: both label sets come from the same EEG recording, so this is not an error against polysomnography.',
]
need, sha = r7.need, r7.sha


def ci(x):
    return R.ci(x)


def nights(p, mode):
    """Smallest k (continuous) at which the watch mean has the lower expected squared error."""
    num = p['D'] + p['W'] + (2 * p['C'] if mode == 'iii' else 0)
    den = p['B'] - p['U'] - (p['beta'] ** 2 if mode != 'i' else 0)
    return max(num, 0.) / den if den > 0 else math.inf


def part_a(g, gs, old):
    pt = old['C']['components']
    fit = [r7.fit_params([gs[i] for i in ix]) for ix in R.indices(len(gs))]
    need(np.allclose(ci(np.array([b['C'] for b in fit])), old['C']['within_cov_ci'], atol=1e-6), 'WITHIN_COV_REPLAY')
    out = {'draws': len(fit), 'share_sigmaU_ge_sigmaB': float(np.mean([b['U'] >= b['B'] for b in fit])), 'nights': {}, 'participants': {}}
    for m in ('i', 'ii', 'iii'):
        v = np.array([nights(b, m) for b in fit])
        q = np.quantile(v, [.025, .25, .5, .75, .975], method='inverted_cdf')
        out['nights'][m] = {'point': nights(pt, m), 'q2_5': q[0], 'q25': q[1], 'median': q[2], 'q75': q[3], 'q97_5': q[4],
                            'share_no_finite_number': float(np.isinf(v).mean()), 'share_above_14': float((v > 14).mean()), 'share_at_most_3': float((v <= 3).mean())}
    ms, pr = np.array([1, 2, 3, 4]), np.array([12, 8, 14, 7]) / 41

    def size(p, mode, z, m):
        q = dict(B=p['B'], W=p['W'], U=p['U'], D=p['D'], c=0., C=p['C'] if mode == 'iii' else 0., beta=0. if mode == 'i' else p['beta'])
        s = 0. if mode == 'i' else p['slope']
        a = r7.analytic(q, 3, ms, -s * (3 + ms) / 2.)
        dl = float(np.dot(a[:, 0] - a[:, 1], pr))
        v = r7.simulate(q, 3, m, -s * (3 + m) / 2., z)
        n = r7.need_n(dl, float(np.std(v[:, 0] - v[:, 1], ddof=1)))
        return math.inf if n is None else n
    rng = np.random.default_rng(20261121)
    m = rng.choice(ms, size=20000, p=pr)
    z = rng.normal(size=(20000, 5))
    for mode, name in (('i', 'i_none'), ('ii', 'ii_trend_bias'), ('iii', 'iii_trend_bias_cov')):
        want = {sd: old['D']['cases'][f'{name}_SD{sd}']['n_needed'] for sd in ('65', '69.4')}
        for sd, w in want.items():
            t = float(sd) ** 2
            q = dict(B=.25 * t, W=.75 * t, U=21.7 ** 2, D=48.5 ** 2, C=-1020., beta=-9.3, slope=-6.8)
            need(size(q, mode, z, m) == w, f'R7D_REPLAY {name} {sd}')
        v = np.array([size(b, mode, z, m) for b in fit], float)
        q = np.quantile(v, [.025, .25, .5, .75, .975], method='inverted_cdf')
        out['participants'][name] = {'R7_SD65': want['65'], 'R7_SD69.4': want['69.4'], 'point_unrounded_components': size(pt, mode, z, m),
                                     'q2_5': q[0], 'q25': q[1], 'median': q[2], 'q75': q[3], 'q97_5': q[4], 'share_no_finite_number': float(np.isinf(v).mean())}
        print(f'A_{name}=DONE', flush=True)
    return out


def lengths(g, jobs):
    """Recording-length estimates per person, as in R7-A with the Q3 anchor."""
    d = pd.read_csv(ROOT / 'outputs/Q3/S2/per_night_errors.csv').sort_values(['participant_id', 'night_index'])
    q3 = pd.read_csv(ROOT / 'outputs/Q3/S1/watch_windows.csv').set_index(['participant_id', 'night_index'])
    src = pd.read_csv(ROOT / 'outputs/T02/epoch_build_manifest.csv', dtype={'source_folder': str}).set_index(['participant_id', 'night_index'])
    keys = list(zip(d.participant_id, d.night_index))
    work = [(k, str(ROOT.parent / r7.RAW / k[0] / src.loc[k, 'source_folder'] / 'motion.csv'),
             {'Q3': pd.Timestamp(q3.loc[k, 'search_start_utc']).timestamp()}) for k in keys]
    with ProcessPoolExecutor(jobs) as ex:
        got = {k: v['Q3'] for k, v, _ in ex.map(r7.scan, work)}
    by = {p: [k for k in keys if k[0] == p] for p in g['by']}
    res = {}
    for j, name in ((0, 'length_last_sample'), (1, 'length_motion_data')):
        L = {p: np.array([got[k][j] for k in by[p]]) for p in by}
        c = {k: r7.factor(L, g['E'], g['fold'], sorted(by), k) for k in range(5)}
        res[name] = np.array([(c[g['fold'][p]] * L[p][:3]).mean() for p in g['ids']])
    return res


def part_bd(g, old, jobs):
    ids, ref, E = g['ids'], g['ref'], g['E']
    pred = {k: g['pred'][k] for k in ('W3', 'E3', 'NULL_target_mean', 'NULL_nights123_mean')}
    pred.update(lengths(g, jobs))
    full = {}
    for name, key in (('length_last_sample', 'L1_Q3'), ('length_motion_data', 'L2_Q3')):
        x = pred[name] - ref
        o = old['A']['lengths'][key]
        e = r7.est(np.abs(x), g['IDX'])
        need(all(abs(e[k] - o['MAE_W3_len'][k]) < 1e-6 for k in e), 'R7A_REPLAY ' + name)
        full[name] = {'MAE': e, 'median_absolute_error': float(np.median(np.abs(x))), 'mean_difference': r7.est(x, g['IDX'])}
    for name in ('W3', 'E3', 'NULL_target_mean', 'NULL_nights123_mean'):
        x = pred[name] - ref
        full[name] = {'median_absolute_error': float(np.median(np.abs(x))), 'mean_difference': r7.est(x, g['IDX'])}
    gp = pd.read_csv(ROOT / 'outputs/R5B_consecutive_nights/gaps_by_participant.csv')
    start = {p: [pd.Timestamp(s) for s in v.sort_values('night_index').start_utc] for p, v in gp.groupby('participant_id')}
    day = lambda a, b: (b - a).total_seconds() / 86400
    n = np.array([len(E[p]) for p in ids])
    close = np.array([day(start[p][2], start[p][3]) <= 2. for p in ids])
    ref7 = np.array([np.mean([E[p][i] for i in range(3, len(E[p])) if day(start[p][2], start[p][i]) <= 7.]) if c else np.nan for p, c in zip(ids, close)])
    need((n >= 6).sum() == 21 and close.sum() == 22, 'SUBGROUP_SIZES')
    rb = R.js('outputs/R5B_consecutive_nights/r5b_result.json')['subsets']
    out = {}
    for tag, mask, target in (('ge3_target_nights', n >= 6, ref), ('interval_le2d', close, ref), ('interval_le2d_target_le7d', close, ref7)):
        ix = g['draws'](int(mask.sum()))
        e = {k: np.abs(v[mask] - target[mask]) for k, v in pred.items()}
        o = {'n': int(mask.sum()), 'MAE': {k: r7.est(v, ix) for k, v in e.items()}, 'minus_E3': {}}
        for k in e:
            if k != 'E3':
                d = r7.est(e[k] - e['E3'], ix)
                d['upper_below_15'] = bool(d['hi'] < 15)
                o['minus_E3'][k] = d
        if tag != 'ge3_target_nights':
            s = rb['G2' if tag == 'interval_le2d' else 'G2_target_within7']
            for a, b in [(o['MAE'][k], s['mae'][k]) for k in ('W3', 'E3', 'NULL_target_mean')] + [(o['minus_E3']['W3'], s['contrasts']['W3 - E3'])]:
                need(all(abs(a[x] - b[x]) < 1e-6 for x in ('estimate', 'lo', 'hi')), 'R5B_REPLAY ' + tag)
        out[tag] = o
    print('B_REPLAY=PASS', flush=True)
    return out, full


def part_c():
    man = pd.read_csv(ROOT / 'outputs/T01/night_manifest_bidsleep.csv')
    cm = pd.read_csv(ROOT / 'outputs/T02/epoch_build_manifest.csv').set_index(['participant_id', 'night_index'])
    pn = pd.read_csv(ROOT / 'outputs/Q3/S2/per_night_errors.csv').set_index(['participant_id', 'night_index'])
    rows, checked = [], 0
    for r in man[(man.valid_expert == 'YES') & (man.valid_dreem == 'YES')].itertuples():
        k = (r.participant_id, r.night_index)
        p = ROOT / 'outputs/T02/cache' / cm.loc[k, 'cache_file']
        need(sha(p) == cm.loc[k, 'cache_sha256'], 'CACHE_SHA')
        with np.load(p, allow_pickle=False) as z:
            a, b = np.asarray(z['expert_label']).astype(int), np.asarray(z['dreem_label']).astype(int)
        need(len(a) == len(b) and np.isin(a, [-1, 0, 1]).all() and np.isin(b, [-1, 0, 1]).all(), 'LABEL_CODES')
        ok = (a >= 0) & (b >= 0)
        if k in pn.index:
            need(abs((a == 1).sum() * .5 - pn.loc[k, 'TST_EEG_min']) < 1e-6, 'EXPERT_TST_REPLAY')
            checked += 1
        rows.append((k[0], k in pn.index, (b[ok] == 1).sum() * .5 - (a[ok] == 1).sum() * .5, ((b == 1).sum() - (a == 1).sum()) * .5,
                     float((a[ok] == b[ok]).mean()), ok.sum() * .5))
    d = pd.DataFrame(rows, columns=['p', 'eligible', 'common', 'own', 'agree', 'minutes'])
    print(f'C_EXPERT_TST_REPLAY=PASS n={checked}', flush=True)

    def rep(x, col):
        gr = [v[col].to_numpy() for _, v in x.groupby('p', sort=True)]
        b = R.indices(len(gr))
        cat = [np.concatenate([gr[i] for i in ix]) for ix in b]
        v = x[col].to_numpy()
        st = lambda f: {'estimate': float(f(v)), 'lo': ci([f(c) for c in cat])[0], 'hi': ci([f(c) for c in cat])[1]}
        return {'mean_dreem_minus_expert': st(np.mean), 'MAE': st(lambda c: np.abs(c).mean()), 'SD': float(v.std(ddof=1)),
                'median_absolute': float(np.median(np.abs(v))), 'share_above_15': float((np.abs(v) > 15).mean()), 'share_above_30': float((np.abs(v) > 30).mean()),
                'person_mean_SD': float(np.std([w.mean() for w in gr], ddof=1))}
    out = {}
    for tag, x in (('all_valid_nights', d), ('eligible_nights', d[d.eligible])):
        out[tag] = {'nights': len(x), 'participants': int(x.p.nunique()), 'epoch_agreement_mean': float(x.agree.mean()),
                    'median_common_minutes': float(x.minutes.median()), 'common_epochs': rep(x, 'common'), 'own_epochs': rep(x, 'own')}
    return out


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.generic):
        x = x.item()
    return 'infinite' if isinstance(x, float) and math.isinf(x) else x


def main():
    global R, np, pd
    here = Path(__file__).resolve().parent
    names = ['r8_result.json', 'r8_tables.csv', 'r8_summary.md', 'r8.log']
    need(not any((here / n).exists() for n in names), 'OUTPUT_EXISTS')
    pins = {k: sha(ROOT / k) for k in PINS}
    need(pins == PINS, 'PIN_MISMATCH')
    have, ver = r7.preflight(ROOT)
    R, np, pd = r7.R, r7.np, r7.pd
    have.update(pins)
    log = (here / 'r8.log').open('x', encoding='utf-8', newline='\n')
    sys.stdout = r7.Tee(log)
    print(f'{ORDER} {LABEL}', flush=True)
    old = R.js('outputs/R7_review_response/r7_result.json')['sections']
    g, _ = R.replay()
    c = g['contrasts']['W3 - E3']
    need([round(g['mae']['W3']['MAE'], 1), round(g['mae']['E3']['MAE'], 1), round(c['diff'], 1), round(c['lo'], 1), round(c['hi'], 1)] == [53.2, 58.6, -5.4, -19.2, 6.2], 'PRIMARY_REPLAY')
    print('PRIMARY_REPLAY=PASS', flush=True)
    d = pd.read_csv(ROOT / 'outputs/Q3/S2/per_night_errors.csv').sort_values(['participant_id', 'night_index'])
    gs = [x[['TST_EEG_min', 'error_min']].to_numpy(float) for _, x in d.groupby('participant_id', sort=True)]
    t = time.time()
    sec = {'A': part_a(g, gs, old)}
    print(f'A seconds={time.time() - t:.0f}', flush=True)
    sec['B'], sec['D'] = part_bd(g, old, 8)
    sec['C'] = part_c()
    for rel, h in have.items():
        need(sha(ROOT / rel) == h, 'INPUT_CHANGED ' + rel)
    res = clean({'project_id': 'NCHU_5090_A02', 'order_id': ORDER, 'label': LABEL, 'versions': ver, 'input_sha256': have, 'sections': sec, 'decisions': DECISIONS})
    with (here / names[0]).open('x', encoding='utf-8', newline='\n') as f:
        json.dump(res, f, indent=2, sort_keys=True, allow_nan=False)
    flat = [(k, p, x) for k, v in sorted(res['sections'].items()) for p, x in r7.flatten(v)]
    with (here / names[1]).open('x', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['section', 'quantity', 'value'])
        w.writerows(flat)
    with (here / names[2]).open('x', encoding='utf-8', newline='\n') as f:
        f.write(f'# {ORDER}\n\nLabel: {LABEL}. The primary endpoint is unchanged.\n\n| Section | Quantity | Value |\n|---|---|---|\n')
        f.writelines(f'| {a} | {b} | {x:.3f} |\n' if isinstance(x, float) else f'| {a} | {b} | {x} |\n' for a, b, x in flat)
        f.write('\n## Decisions\n' + ''.join(f'- {x}\n' for x in DECISIONS))
    print('R8=PASS sections_not_run=0', flush=True)
    sys.stdout = sys.stdout.o
    log.close()


if __name__ == '__main__':
    main()
