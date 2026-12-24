"""Recompute the main numbers of the paper from the public raw data, in one command.

    python reproduce.py --bidsleep <folder with Bidslab00, Bidslab01, ...> --eesm19 <folder of ds005185> --out outputs/reproduction

Only raw files of the two datasets are read. No intermediate file of the original analysis is needed.
The scientific functions are imported unchanged from src/ and external_datasets/. The script ends with a
comparison against the values printed in the paper and writes reproduction_report.json (aggregate values and
the SHA-256 of every code file that was loaded). Night-level values stay in <out>/cache, on this machine.
Requires Python 3.11 and requirements.lock.txt. Use --only bidsleep or --only eesm19 for one dataset.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, pickle, platform, sys, tempfile, time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(v, '1')
ROOT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT), str(ROOT / 'external_datasets/final_evidence_and_anchor_check')]
import numpy as np
import pandas as pd
from src.q3 import q3_s1 as watch
from src.t01_audit import pipeline as audit
from src.t02_pipeline import a4, a4_models as mm
from src.t03 import a2, runner as t03
watch.apis(ROOT)

SEED, NBOOT, SEARCH = 20261121, 2000, 57600
CFG = json.loads((ROOT / 'configs/t02_a6_config.json').read_text(encoding='utf-8'))
PAPER = json.loads((ROOT / 'configs/paper_values.json').read_text(encoding='utf-8'))


def say(*x): print(time.strftime('%H:%M:%S'), *x, flush=True)


def cached(path, fn):
    """Reuse a finished step of an interrupted run. The files are written by this script only."""
    if path.exists():
        with path.open('rb') as f: return pickle.load(f)
    x = fn(); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_suffix('.tmp')
    with tmp.open('wb') as f: pickle.dump(x, f)
    os.replace(tmp, path); return x


def pool_run(fn, jobs, n, what):
    out = []
    with ProcessPoolExecutor(n) as ex:
        fut = [ex.submit(fn, *j) for j in jobs]
        for i, f in enumerate(as_completed(fut), 1):
            out.append(f.result())
            if i % 20 == 0 or i == len(fut): say(f'{what} {i}/{len(fut)}')
    return out


def boot(d):
    """Mean of person-level values with a percentile 95% interval over 2000 resamples of participants."""
    d = np.asarray(d, float); rng = np.random.default_rng(SEED)
    lo, hi = np.percentile(np.array([d[rng.integers(0, len(d), size=len(d))].mean() for _ in range(NBOOT)]), [2.5, 97.5])
    return [float(d.mean()), float(lo), float(hi)]


def tune_job(records, inner, model, k, test): return k, model, mm.tune(records, inner, model, CFG, k, test)


# ------------------------------------------------------------------ BIDSleep
def bids_night(folder, cache):
    def work():
        hr, hi = audit.read_numeric(folder / 'hr.csv', 2); acc, ai = audit.read_numeric(folder / 'motion.csv', 4)
        rec, labels, _ = audit.read_labels(folder / 'labels.mat'); start, _ = audit.recstart_to_utc(rec, hr, acc)
        valid = audit.decide_valid(audit.epoch_metrics(labels.get('expert_label'), start, hr, acc, hi, ai)) == 'YES'
        code = np.asarray(labels['expert_label'], float).ravel()          # 0 wake, 1-4 sleep, 5 unknown
        y = np.where(code == 0, 0, np.where(np.isin(code, [1, 2, 3, 4]), 1, -1)).astype(np.int8)
        bounds, prepared = watch.watch_inputs(folder); t0 = bounds['t0']; lengths = None
        if t0 is not None:
            u = acc[(acc >= t0) & (acc < t0 + SEARCH)]
            lengths = (float(u.max() - t0) / 60, len(np.unique(np.minimum(np.floor((u - t0) / 5), 11519))) * 5 / 60)
        return dict(pid=folder.parent.name, start=start, valid=valid, y=y, bounds=bounds, prepared=prepared, lengths=lengths)
    return cached(cache / f'{folder.parent.name}_{folder.name}.pkl', work)


def bidsleep(raw, cache, jobs):
    folders = sorted({p.parent for p in raw.rglob('labels.mat')}); assert folders, f'no labels.mat below {raw}'
    nights = pool_run(bids_night, [(f, cache / 'nights') for f in folders], jobs, 'BIDSleep nights')
    by = defaultdict(list)
    for n in nights: by[n['pid']].append(n)
    windows, info = [], {}
    for pid in sorted(by):
        for i, n in enumerate(sorted(by[pid], key=lambda n: n['start']), 1):
            w, packet = watch.watch_packet(None, pid, i, (n['bounds'], n['prepared'])); windows.append(w); info[pid, i] = (n, w, packet)
    watch.overlap(windows)
    rec = []
    for (pid, i), (n, w, packet) in sorted(info.items()):
        if not n['valid'] or w['no_window'] or w['window_overlap']: continue
        _, y, inside = watch.join(packet['primary_epoch'], n['start'], n['y'])
        rec.append(dict(packet, pid=pid, night_index=i, primary_y=y, masked=inside & (y == -1), eeg=.5 * int((n['y'] == 1).sum()),
                        t=w['window_start'], length=n['lengths'], sensitivity_X=np.empty((0, 20)), sensitivity_epoch=np.empty(0)))
    count = dict(sorted(Counter(r['pid'] for r in rec).items())); folds = mm.participant_folds(count, CFG)
    say(f'BIDSleep eligible: {len(rec)} nights, {len(count)} participants')
    small = [{k: r[k] for k in ('pid', 'primary_X', 'primary_y', 'primary_act')} for r in rec]
    work = []
    for k in range(5):
        test = {p for p in folds if folds[p] == k}; inner = mm.inner_participant_folds(set(folds) - test, k, CFG)
        work += [([r for r in small if r['pid'] not in test], inner, m, k, test) for m in mm.MODELS]
    tuned = cached(cache / 'tuning.pkl', lambda: pool_run(tune_job, work, jobs, 'BIDSleep model selection'))
    chosen, _ = mm.choose_model([r for *_, r in tuned], CFG); par = {(k, m): r['params'] for k, m, r in tuned}
    tst = {m: {} for m in mm.MODELS}
    for k in range(5):
        tr = [r for r in rec if folds[r['pid']] != k]; te = [r for r in rec if folds[r['pid']] == k]
        for m in mm.MODELS:
            f = a4.fitted_predict(tr, te, m, par[k, m])
            for (p, i), g in f.groupby(['participant_id', 'night_index'], sort=False): tst[m][str(p), int(i)] = g['pred_sleep'].to_numpy()
    E, W, L, T = {}, {m: {} for m in mm.MODELS}, [{}, {}], {}
    for p in count:
        q = [r for r in rec if r['pid'] == p]; E[p] = np.array([r['eeg'] for r in q]); T[p] = np.array([r['t'] for r in q]) / 86400
        for m in mm.MODELS: W[m][p] = np.array([.5 * int(((tst[m][p, r['night_index']] == 1) & ~r['masked']).sum()) for r in q])
        for j in (0, 1): L[j][p] = np.array([r['length'][j] for r in q])
    return dict(released=len(info), chosen=chosen, E=E, W=W, L=L, T=T, folds=folds)


def bids_numbers(d):
    E, fold = d['E'], d['folds']; W = d['W'][d['chosen']]; ids = [p for p in E if len(E[p]) >= 4]
    ref = np.array([E[p][3:].mean() for p in ids]); w3 = np.array([W[p][:3].mean() for p in ids]); e3 = np.array([E[p][:3].mean() for p in ids])
    k = np.array([fold[p] for p in ids]); allf = np.array([fold[p] for p in E])
    main = lambda v: np.array([v[k != x].mean() for x in k])
    est = {'W3': w3, 'E3': e3, 'constant_later_nights': main(ref), 'constant_nights_1_3': main(e3),
           'constant_all_nights': np.array([np.mean([E[p].mean() for p in E if fold[p] != x]) for x in k])}
    nightly = {}
    for j, name in enumerate(('length_last_sample', 'length_motion_data')):
        L = d['L'][j]; r = np.array([(E[p] / L[p]).mean() for p in E]); factor = {p: r[allf != fold[p]].mean() for p in ids}
        est[name] = np.array([factor[p] * L[p][:3].mean() for p in ids])
        nightly[name] = float(np.concatenate([abs(factor[p] * L[p] - E[p]) for p in ids]).mean())
    for name, x in (('W3_calibrated', w3), ('E3_calibrated', e3)):
        c = {j: np.polyfit(x[k != j], ref[k != j], 1) for j in range(5)}; est[name] = np.array([np.polyval(c[a], b) for a, b in zip(k, x)])
    err = {n: abs(v - ref) for n, v in est.items()}
    out = {'released_nights': d['released'], 'eligible_nights': sum(map(len, E.values())), 'eligible_participants': len(E),
           'main_participants': len(ids), 'main_nights': sum(len(E[p]) for p in ids), 'selected_model': d['chosen']}
    for n, v in err.items(): out['MAE ' + n] = boot(v)
    for n in ('W3', 'constant_later_nights', 'constant_nights_1_3', 'length_last_sample', 'length_motion_data'): out[f'{n} minus E3'] = boot(err[n] - err['E3'])
    out['W3 minus constant_later_nights'] = boot(err['W3'] - err['constant_later_nights'])
    for m in ('M1', 'B0'): out[f'W3 by {m} minus E3'] = boot(abs(np.array([d['W'][m][p][:3].mean() for p in ids]) - ref) - err['E3'])
    w1 = abs(np.array([W[p][0] for p in ids]) - ref); out['MAE W1'] = boot(w1); rng = np.random.default_rng(SEED)
    q = [err['W3'][i].mean() / w1[i].mean() for i in (rng.integers(0, len(ids), size=len(ids)) for _ in range(NBOOT))]
    out['MAE W3 over MAE W1'] = [float(err['W3'].mean() / w1.mean()), *map(float, np.percentile(q, [2.5, 97.5]))]
    out['nightly MAE M2, all eligible nights'] = float(np.concatenate([abs(W[p] - E[p]) for p in E]).mean())
    out['nightly MAE M2, main cohort'] = float(np.concatenate([abs(W[p] - E[p]) for p in ids]).mean())
    out.update({'nightly MAE ' + n + ', main cohort': v for n, v in nightly.items()})
    gap = np.array([d['T'][p][3] - d['T'][p][2] for p in ids]); near = np.flatnonzero(gap <= 2)
    out['spacing n'] = len(near); out['spacing W3 minus E3'] = boot((err['W3'] - err['E3'])[near])
    r7 = np.array([E[ids[i]][3:][(d['T'][ids[i]][3:] - d['T'][ids[i]][2]) <= 7].mean() for i in near])
    out['spacing, targets within 7 days, W3 minus E3'] = boot(abs(w3[near] - r7) - abs(e3[near] - r7))
    gaps = np.array([np.diff(d['T'][p][:4]) for p in ids]); longest = gaps.max(1); early = gaps[:, :2].max(1)
    out['nights 1 to 3 more than 2.05 days apart'] = [int((early[near] > 2.05).sum()), int((early > 2.05).sum())]
    out['nights 1 to 3 more than 7 days apart'] = [int((early[near] > 7).sum()), int((early > 7).sum())]
    out['longest interval among nights 1 to 3'] = [float(early[near].max()), float(early.max())]
    out['nights 1 to 4 at most 2.05 days apart: night 4 within 2 days, later'] = [int(((longest <= 2.05) & (gap <= 2)).sum()), int(((longest <= 2.05) & (gap > 2)).sum())]
    delta = err['W3'] - err['E3']; is_near = gap <= 2; x, y = delta[is_near], delta[~is_near]; rng = np.random.default_rng(SEED)
    q = x[rng.integers(0, len(x), (NBOOT, len(x)))].mean(1) - y[rng.integers(0, len(y), (NBOOT, len(y)))].mean(1); diff = x.mean() - y.mean()
    out['W3 minus E3, night 4 within 2 days minus later'] = [float(diff), *map(float, np.percentile(q, [2.5, 97.5]))]
    q = np.array([delta[z].mean() - delta[~z].mean() for z in (rng.permutation(is_near) for _ in range(20000))])
    out['W3 minus E3, night 4 within 2 days minus later: permutation p'] = float((1 + (abs(q) >= abs(diff) - 1e-9).sum()) / 20001)
    short = np.flatnonzero(longest <= 2.05); s7 = np.array([E[ids[i]][3:][(d['T'][ids[i]][3:] - d['T'][ids[i]][2]) <= 7].mean() for i in short])
    more = [(f'night 4 within {t} days', np.flatnonzero(gap <= t)) for t in (2.05, 2.5, 3)] + [('night 4 after more than 2 days', np.flatnonzero(gap > 2))]
    more += [(f'nights 1 to 4 at most {t} days apart', np.flatnonzero(longest <= t)) for t in (2, 2.05, 2.5, 3)]
    late = np.array([i for i, p in enumerate(ids) if len(E[p]) >= 6])
    for tag, i, y in (('spacing', near, ref[near]), ('spacing, targets within 7 days', near, r7), ('3+ target nights', late, ref[late]),
                      ('nights 1 to 4 at most 2.05 days apart, targets within 7 days', short, s7), *((t, i, ref[i]) for t, i in more)):
        a = {n: abs(est[n][i] - y) for n in ('W3', 'E3', 'constant_later_nights', 'constant_nights_1_3', 'length_motion_data', 'length_last_sample')}
        out[tag + ': n'] = len(i)
        for n, v in a.items():
            out[f'{tag}: MAE {n}'] = boot(v)
            if n != 'E3': out[f'{tag}: {n} minus E3'] = boot(v - a['E3'])
            if n not in ('W3', 'E3'): out[f'{tag}: W3 minus {n}'] = boot(a['W3'] - v)
    df = pd.DataFrame([(p, y, j + 1) for p in E for j, y in enumerate(E[p])], columns=['participant_id', 'y', 'rank'])
    slope = a2.fit_lmm(df, 'y ~ 1 + rank')['rank_coef']; out['trend per night'] = float(slope)

    def anova(g):
        n = np.array([len(x) for x in g], float); m = np.array([x.mean() for x in g]); s2 = sum(((x - x.mean()) ** 2).sum() for x in g) / (n.sum() - len(n))
        msb = (n * (m - np.average(m, weights=n)) ** 2).sum() / (len(n) - 1); return max((msb - s2) / ((n.sum() - (n ** 2).sum() / n.sum()) / (len(n) - 1)), 0), s2
    B, V = anova([E[p] - slope * np.arange(len(E[p])) for p in E]); U, D = anova([W[p] - E[p] for p in E])
    out.update({'ICC detrended': B / (B + V), 'k*': V / B, 'nights for the watch mean': (D + V) / (B - U), 'night bias': float(np.concatenate([W[p] - E[p] for p in E]).mean())})
    return out


# ------------------------------------------------------------------ EESM19
def eesm_night(root, sub, ses, cache):
    import s1d, r1_m1 as r1
    def work():
        base = root / f'sub-{sub}' / f'ses-{ses}'; one = lambda pat: sorted(base.rglob(pat))
        s1, s2, ac, di = (one(x) for x in ('*acq-scoring1*.tsv', '*acq-scoring2*.tsv', '*acti*.tsv.gz', '*diary*.tsv'))
        if min(len(s1), len(s2), len(ac)) != 1: return dict(sub=sub, ses=ses, ok=False, why='files')
        a = s1d.acti(root, ac[0]); q = s1d.scoring(root, s1[0], 1); t, why = s1d.anchor(di, a)
        if t is None: return dict(sub=sub, ses=ses, ok=False, why=why['anchor_failure_reason'])
        lo, hi = t + q['lo'] / 86400, t + q['hi'] / 86400; share = max(0, min(hi, a['hi']) - max(lo, a['lo'])) / (hi - lo)
        if share < .8: return dict(sub=sub, ses=ses, ok=False, why='overlap')
        rel = lambda p: p.relative_to(root).as_posix()
        row = dict(subject=sub, session=ses, acti_files=rel(ac[0]), scorer1_files=rel(s1[0]), scorer2_files=rel(s2[0]), scoring_anchor=s1d.dn_iso(t))
        with tempfile.TemporaryDirectory(dir=cache) as tmp: return dict(sub=sub, ses=ses, ok=True, rec=r1.packet(row, root, Path(tmp), r1.api(ROOT, verify=False)))
    return cached(cache / f'{sub}_{ses}.pkl', work)


def eesm19(root, cache, jobs):
    import r1_m1 as r1
    subs = [r['participant_id'].removeprefix('sub-') for r in csv.DictReader((root / 'participants.tsv').open(encoding='utf-8-sig'), delimiter='\t')]
    (cache / 'nights').mkdir(parents=True, exist_ok=True)
    got = pool_run(eesm_night, [(root, s, f'{i:03d}', cache / 'nights') for s in subs for i in range(1, 5)], jobs, 'EESM19 nights')
    ok = Counter(g['sub'] for g in got if g['ok']); left = dict(Counter(g['why'] for g in got if not g['ok']))
    recs = sorted((g['rec'] for g in got if g['ok'] and ok[g['sub']] == 4), key=lambda r: (r['pid'], r['night'])); mods = r1.api(ROOT, verify=False)
    rs = [r1.record(r) for r in recs]; folds = mm.participant_folds(dict(sorted(Counter(r['pid'] for r in rs).items())), CFG); work = []
    for k in sorted(set(folds.values())):
        test = {p for p in folds if folds[p] == k}; work.append(([r for r in rs if r['pid'] not in test], mm.inner_participant_folds(set(folds) - test, k, CFG), 'M1', k, test))
    preds = []
    for k, _, sel in cached(cache / 'tuning.pkl', lambda: pool_run(tune_job, work, jobs, 'EESM19 model selection')):
        p = sel['params']; tr = [r for r in rs if folds[r['pid']] != k]; model = mm.fit_lr(*mm.training_xy(tr, 'M1'), 'M1', p['C'])
        for r in rs:
            if folds[r['pid']] == k: preds.append(dict(pid=r['pid'], night=r['night'], pred=mm.smooth(mm.predict_lr(model, r['primary_X']) >= p['threshold'], p['smoothing']).tolist()))
    e = r1.endpoints(recs, preds, mods); v = {x['endpoint']: [x['value_min'], x['ci_lower_min'], x['ci_upper_min']] for x in e['endpoints']}
    return {'participants': len(e['people']), 'nights': len(e['nights']), 'nights_without_alignment': left, 'W3 minus E3': v['DELTA3'], 'MAE W3': v['MAE_W3'], 'MAE E3': v['MAE_E3'],
            'mean nightly watch minus EEG': float(np.mean([n['error_min'] for n in e['nights']])), 'kappa': e['metrics']['kappa']}


def compare(got, want):
    """Each printed value must agree with the recomputed one after rounding to the printed decimals."""
    rows = []
    for name, w in want.items():
        g = got[name]
        for a, b in zip(g if isinstance(g, list) else [g], w if isinstance(w, list) else [w]):
            dec = len(str(b).split('.')[1]) if isinstance(b, float) else 0
            rows.append(dict(quantity=name, paper=b, recomputed=a, agrees=a == b if isinstance(b, (str, int)) else abs(a - b) <= .5 * 10 ** -dec + 1e-9))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--bidsleep', type=Path); p.add_argument('--eesm19', type=Path); p.add_argument('--out', type=Path, default=Path('outputs/reproduction'))
    p.add_argument('--jobs', type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2))); p.add_argument('--only', choices=('bidsleep', 'eesm19'))
    o = p.parse_args(); t = time.time(); out = o.out.resolve(); out.mkdir(parents=True, exist_ok=True); res, rows = {}, []
    if o.only != 'eesm19': res['BIDSleep'] = bids_numbers(cached(out / 'cache/bidsleep/nights_tst.pkl', lambda: bidsleep(o.bidsleep.resolve(), out / 'cache/bidsleep', o.jobs)))
    if o.only != 'bidsleep': res['EESM19'] = eesm19(o.eesm19.resolve(), out / 'cache/eesm19', o.jobs)
    for d in res: rows += [dict(dataset=d, **r) for r in compare(res[d], PAPER[d])]
    code = sorted({Path(m.__file__).resolve() for m in list(sys.modules.values()) if getattr(m, '__file__', None) and Path(m.__file__).resolve().is_relative_to(ROOT) and Path(m.__file__).suffix == '.py'} | {ROOT / 'reproduce.py', ROOT / 'configs/t02_a6_config.json', ROOT / 'configs/paper_values.json'})
    bad = [r for r in rows if not r['agrees']]
    from importlib.metadata import version
    rep = dict(status='AGREES' if not bad else 'DIFFERS', values_compared=len(rows), values_differing=len(bad), results=res, comparison=rows, seconds=round(time.time() - t),
               python=platform.python_version(), packages={x: version(x) for x in ('numpy', 'pandas', 'scipy', 'scikit-learn', 'statsmodels')},
               code_sha256={c.relative_to(ROOT).as_posix(): hashlib.sha256(c.read_bytes()).hexdigest() for c in code if '.venv' not in c.parts})
    name = 'reproduction_report.json' if not o.only else f'reproduction_report_{o.only}.json'
    (out / name).write_text(json.dumps(rep, indent=1, default=float) + '\n', encoding='utf-8')
    for r in rows: print(f"{'ok  ' if r['agrees'] else 'DIFF'} {r['dataset']:9s} {r['quantity']:48s} paper {r['paper']}  recomputed {r['recomputed'] if isinstance(r['recomputed'], (str, int)) else round(r['recomputed'], 3)}")
    say(f"{rep['status']}: {len(rows) - len(bad)}/{len(rows)} values agree, report {out / name}")
    return 1 if bad else 0


if __name__ == '__main__': sys.exit(main())
