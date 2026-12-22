"""NCHU_5090_A02-R5E-S2: summaries by night set, endpoint, T7. Reads S1 only.
r5e_s2.py [--selftest <S1 dir> <S2 dir>]   |   internal: --worker <S1 dir> <file>
"""
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r5e_common as c
SEED, NBOOT, LABEL = 20261121, 2000, 'UNBOUNDED_WINDOW_EXPLORATORY'


def ci(point, sample):
    lo, hi = np.percentile(sample, [2.5, 97.5]); return dict(estimate=float(point), lo=float(lo), hi=float(hi))


def draws(n):
    rng = np.random.default_rng(SEED); return np.array([rng.integers(0, n, size=n) for _ in range(NBOOT)])


def night_set(rr):
    """Night-level errors; participants are resampled and their nights pooled."""
    use = [r for r in rr if r['TST_unbounded_min'] != '']
    f = lambda k: np.array([float(r[k]) for r in use])
    b, u, o = f('TST_bounded_min') - f('TST_EEG_min'), f('TST_unbounded_min') - f('TST_EEG_min'), f('unbounded_outside_dreem_min')
    ids = sorted({r['participant_id'] for r in use}); who = np.array([ids.index(r['participant_id']) for r in use])
    m = np.bincount(who, minlength=len(ids)); ix = draws(len(ids)); tot = m[ix].sum(1)
    boot = lambda v: ci(v.mean(), np.bincount(who, weights=v, minlength=len(ids))[ix].sum(1) / tot)
    return dict(n_nights=len(rr), n_with_window=len(use), n_participants=len(ids), n_changed=sum(r['same_window'] == '0' for r in rr),
                outside_dreem_median=float(np.median(o)), outside_dreem_p95=float(np.percentile(o, 95)),
                bounded_outside_dreem_median=float(np.median(f('bounded_outside_dreem_min'))),
                mean_error_bounded=boot(b), mean_error_unbounded=boot(u), mean_error_difference=boot(u - b),
                MAE_bounded=boot(abs(b)), MAE_unbounded=boot(abs(u)), MAE_difference=boot(abs(u) - abs(b)))


def rule_row(nights, fold, col, flag):
    """Accepted eligibility: first three eligible nights, target = mean of the rest, constant from the training folds."""
    E, W = {}, {}
    for r in sorted(nights, key=lambda r: (r['participant_id'], int(r['night_index']))):
        if flag and r['eligible_unbounded'] != '1': continue
        E.setdefault(r['participant_id'], []).append(float(r['TST_EEG_min'])); W.setdefault(r['participant_id'], []).append(float(r[col]))
    ids = sorted(p for p in E if len(E[p]) >= 4); t = np.array([np.mean(E[p][3:]) for p in ids])
    w, e = np.array([np.mean(W[p][:3]) for p in ids]), np.array([np.mean(E[p][:3]) for p in ids])
    k = np.array([fold[p] for p in ids]); con = np.array([t[k != x].mean() for x in k]); ix = draws(len(ids))
    a, b, n = abs(w - t), abs(e - t), abs(con - t); s = lambda v: ci(v.mean(), v[ix].mean(1))
    return dict(label=LABEL, n_participants=len(ids), n_nights=sum(map(len, E.values())), MAE_W3=s(a), MAE_E3=s(b), MAE_constant=s(n), delta3=s(a - b), W3_minus_constant=s(a - n), delta3_upper_below_15=bool(s(a - b)['hi'] < 15))


def calculate(src):
    s1 = json.loads((src / 's1_result.json').read_text(encoding='utf-8')); c.need(s1['status'] == 'PASS' and s1['project'] == c.PROJECT and s1['order'] == c.ORDER + '-S1', 'S1_GATE')
    c.need(c.sha(src / 'r5e_nights.csv') == s1['nights_sha256'], 'S1_NIGHTS_SHA'); nights = c.rows(src / 'r5e_nights.csv'); c.need(len(nights) == 237, 'NIGHTS')
    fold = {r['participant_id']: int(r['outer_fold']) for r in c.rows(c.ROOT / 'outputs/T02/split_manifest.csv') if r['outer_role'] == 'TEST'}
    ref = c.load('plan/task_orders/r6b_endpoints_reference.py', 'r6b_reference')
    base = rule_row(nights, fold, 'TST_bounded_min', False); old = json.loads((c.ROOT / 'outputs/R4_posthoc_comparators/r4_result.json').read_text())
    d = old['contrasts']['W3 - E3']; h = old['contrasts']['W3 - NULL_target_mean']
    c.need(all(abs(x - y) < 1e-6 for x, y in [(base['delta3']['estimate'], d['diff']), (base['delta3']['lo'], d['lo']), (base['delta3']['hi'], d['hi']), (base['W3_minus_constant']['estimate'], h['diff']), (base['W3_minus_constant']['lo'], h['lo']), (base['W3_minus_constant']['hi'], h['hi'])]), 'R4_REPLAY')
    fixed = dict(label=LABEL, status='NOT_AVAILABLE')
    if all(r['TST_unbounded_min'] != '' for r in nights):
        W = {}
        for r in sorted(nights, key=lambda r: (r['participant_id'], int(r['night_index']))): W.setdefault(r['participant_id'], []).append(float(r['TST_unbounded_min']))
        fixed = rule_row(nights, fold, 'TST_unbounded_min', False); x = ref.endpoints({p: np.array(v) for p, v in W.items()})['contrasts']
        c.need(all(abs(x[a][q] - fixed[b][q]) < 1e-9 for a, b in (('W3_S - E3', 'delta3'), ('W3_S - CONST', 'W3_minus_constant')) for q in ('estimate', 'lo', 'hi')), 'REFERENCE_AGREEMENT'); fixed['status'] = 'AVAILABLE'
    g = {k: night_set([r for r in nights if r['group'] == k]) for k in ('GT16H', 'GT60MIN_LE16H', 'LE60MIN')}; g['ALL_237'] = night_set(nights)
    return dict(project=c.PROJECT, order=c.ORDER + '-S2', classification=c.CLASS, label=LABEL, selftest=s1['selftest'], seed=SEED, replicates=NBOOT, R4_replay='PASS', night_sets=g,
                accepted_bounded=dict(base, label='ACCEPTED_BOUNDED_REPLAY'), ACCEPTED_RULE=rule_row(nights, fold, 'TST_unbounded_min', True), FIXED_COHORT=fixed, no_longer_eligible=s1['no_longer_eligible'],
                S1_sha256={p.name: c.sha(p) for p in sorted(src.iterdir()) if p.is_file()},
                DECISIONS_TAKEN=['Night sets include every night with an unbounded window, whatever its eligibility.', 'Mean signed error intervals and the pooled set of 237 nights added for description.', 'FIXED_COHORT was specified in ADD2 before any unbounded result was seen.'])


def main(src, dest):
    c.need(not dest.exists(), 'OUTPUT_EXISTS ' + str(dest)); before = c.snapshot(); seal = {p.name: c.sha(p) for p in src.iterdir()}
    with tempfile.TemporaryDirectory() as tmp:
        for s in ('1', '12345'):   # no -I here: isolated mode would ignore PYTHONHASHSEED
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker', str(src), str(Path(tmp) / s)], check=True, stdout=subprocess.DEVNULL, env={**os.environ, 'PYTHONHASHSEED': s})
        a, b = (Path(tmp) / '1').read_bytes(), (Path(tmp) / '12345').read_bytes()
    c.need(a == b, 'T7_MISMATCH'); r = json.loads(a)
    c.need(before == c.snapshot() and seal == {p.name: c.sha(p) for p in src.iterdir()}, 'PROTECTED_CHANGED')
    f = lambda x: f"{x['estimate']:.4f}[{x['lo']:.4f};{x['hi']:.4f}]"; G = r['night_sets']['GT16H']; A = r['ACCEPTED_RULE']; F = r['FIXED_COHORT']
    line = (f"R5E=PASS REPLAY=PASS N_GT16H={G['n_nights']} CHANGED_GT16H={G['n_changed']} OUTSIDE_MED_GT16H={G['outside_dreem_median']:.2f} ERR_BOUNDED_GT16H={G['MAE_bounded']['estimate']:.4f} "
            f"ERR_UNBOUNDED_GT16H={G['MAE_unbounded']['estimate']:.4f} DIFF={f(G['MAE_difference'])} D3_UNBOUNDED={f(A['delta3'])} ELIG_CHANGES={len(r['no_longer_eligible'])} T7=2/2 PROTECTED={len(before)}/{len(before)} "
            f"N_RULE={A['n_participants']} D3_FIXED={f(F['delta3']) if F['status'] == 'AVAILABLE' else 'NOT_AVAILABLE'}")
    if r['selftest']: line = 'SELFTEST_BOUNDED_ONLY ' + line
    tab = []
    for sec in ('night_sets', 'accepted_bounded', 'ACCEPTED_RULE', 'FIXED_COHORT'):
        for name, d in (r[sec].items() if sec == 'night_sets' else [(sec, r[sec])]):
            for k, v in d.items(): tab.append(dict(section=name, quantity=k, estimate=v['estimate'] if isinstance(v, dict) else v, lo=v['lo'] if isinstance(v, dict) else '', hi=v['hi'] if isinstance(v, dict) else ''))
    dest.mkdir(parents=True)
    with (dest / 'r5e_result.json').open('xb') as h: h.write(a)
    c.write_csv(dest / 'r5e_tables.csv', tab)
    c.write(dest / 'r5e_summary.md', f'PROJECT={c.PROJECT}\nORDER={c.ORDER}-S2\n{c.CLASS}\n{line}\n\n| section | quantity | estimate | lo | hi |\n|---|---|---|---|---|\n' + ''.join('| ' + ' | '.join(str(x) for x in t.values()) + ' |\n' for t in tab) + '\nDECISIONS_TAKEN\n' + ''.join(f'- {x}\n' for x in r['DECISIONS_TAKEN']))
    print(line, flush=True)


if __name__ == '__main__':
    a = sys.argv[1:]
    if a and a[0] == '--worker': c.write(a[2], c.js(calculate(Path(a[1]))))
    elif a and a[0] == '--selftest': main(Path(a[1]), Path(a[2]))
    else: main(c.ROOT / c.OUT / 'S1', c.ROOT / c.OUT / 'S2')
