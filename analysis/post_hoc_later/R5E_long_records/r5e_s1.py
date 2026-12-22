"""NCHU_5090_A02-R5E-S1: replay, bounded adapter check, unbounded window per night.
--selftest <dir>: the same code with the BOUNDED search in place of the unbounded one; output goes to <dir>.
"""
import os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import r5e_common as c
_R = None


def ref():
    global _R
    if _R is None: _R = c.load('plan/task_orders/r5e_reference.py', 'r5e_reference')
    return _R


def job(kind, folder, pid, night, bounded, hashes):
    """Verify the two raw files, then return the window and features of one night."""
    for name, h in hashes.items(): c.need(c.sha(Path(folder) / name) == h, f'RAW_SHA {pid} {night} {name}')
    return (kind, pid, night, *ref().packet(Path(folder), pid, night, bounded))


def synthetic():
    R = ref(); S = R.synthetic_window; mm = R.mm; n = 0
    ab, a2 = [(0, 8), (30, 39)], [(0, 8), (30, 36)]
    c.need((S(ab, 40, True), S(ab, 40, False)) == ((0., 8.), (30., 39.)), 'SYNTH_A'); n += 1
    c.need((S(a2, 40, True), S(a2, 40, False)) == ((0., 8.), (0., 8.)), 'SYNTH_A2'); n += 1
    c.need(S([(1, 8)], 10, True) == S([(1, 8)], 10, False) == (1., 8.), 'SYNTH_B'); n += 1
    rng = np.random.default_rng(20261121)
    rec = [dict(pid=f'S{k}', primary_X=rng.normal(size=(200, 20)), primary_y=np.tile([0, 1], 100).astype(np.int8)) for k in range(5)]
    fit = lambda rr, k: mm.fit_lr(*mm.training_xy([r for i, r in enumerate(rr) if i != k], 'M2'), 'M2', .1)[2].coef_
    for k in range(5):
        alt = [dict(r, primary_X=r['primary_X'] + 99, primary_y=1 - r['primary_y']) if i == k else r for i, r in enumerate(rec)]
        c.need(np.array_equal(fit(rec, k), fit(alt, k)) and not np.array_equal(fit(rec, k), fit(alt, (k + 1) % 5)), 'SYNTH_C')
    return n + 1


def main(dest, selftest):
    t = time.time(); c.need(c.ROOT.name == c.PROJECT, 'ROOT'); c.need(not dest.exists(), 'OUTPUT_EXISTS ' + str(dest))
    before = c.snapshot(); print(f'PROTECTED_BEFORE={len(before)}', flush=True)
    R = ref(); s1, sec = R.s1, R.s1.sec
    syn = synthetic(); print(f'SYNTH={syn}/4', flush=True)
    inputs = {p: c.sha(c.ROOT / p) for p in ('outputs/Q3/S1/cache_manifest.csv', 'outputs/Q3/S1/watch_windows.csv', 'outputs/Q3/S2/per_night_errors.csv', 'outputs/Q3/S2/selection.json',
              'outputs/Q3/S4B/C/corrected/bidsleep_window_geometry.csv', 'outputs/T02/split_manifest.csv', 'plan/task_orders/r5e_reference.py', 'src/q3/q3_s1.py', 'src/q3/q3_s2.py', 'src/t02_pipeline/hdcza.py', 'src/t02_pipeline/a4_features.py')}
    c.need(inputs['outputs/Q3/S2/selection.json'] == (c.ROOT / 'outputs/Q3/S2/selection.sha256').read_text().strip(), 'SELECTION_SHA')
    data = R.q.load_data(c.ROOT, True); records, folds, _, _, labels, _, _ = data
    stored = {s1.key(r): r for r in c.rows(c.ROOT / 'outputs/Q3/S2/per_night_errors.csv')}
    geo = {s1.key(r): r for r in c.rows(c.ROOT / 'outputs/Q3/S4B/C/corrected/bidsleep_window_geometry.csv')}
    cache = {s1.key(r): r for r in c.rows(c.ROOT / 'outputs/Q3/S1/cache_manifest.csv')}
    win = {s1.key(r): r for r in c.rows(c.ROOT / 'outputs/Q3/S1/watch_windows.csv')}
    rec = {(x['pid'], x['night_index']): x for x in records}; keys = sorted(rec)
    c.need(len(keys) == 237 and set(keys) == set(stored) and len(win) == 253, 'COHORT')
    excess = {k: float(geo[k]['raw_recording_outside_dreem_min']) for k in keys}
    group = {k: 'GT16H' if excess[k] > 960 else 'GT60MIN_LE16H' if excess[k] > 60 else 'LE60MIN' for k in keys}
    count = {g: sum(v == g for v in group.values()) for g in ('GT16H', 'GT60MIN_LE16H', 'LE60MIN')}
    c.need(count == {'GT16H': 54, 'GT60MIN_LE16H': 9, 'LE60MIN': 174}, f'GEOMETRY_COUNTS {count}')
    models = R.fit_folds(data); value = {k: float(stored[k]['TST_watch_min']) for k in keys}
    night_tst = lambda k, g, X: R.tst(models[folds[k[0]]], g, X, labels[k])
    replay = sum(abs(night_tst(k, rec[k]['primary_epoch'], rec[k]['primary_X']) - value[k]) <= 1e-6 for k in keys)
    print(f'REPLAY={replay}/237', flush=True); c.need(replay == 237, 'REFIT_REPLAY')

    where = R.folders(); raw = {k: {'motion.csv': cache[k]['raw_motion_sha256'], 'hr.csv': cache[k]['raw_hr_sha256']} for k in keys}
    jobs = [('BOUNDED', k) for k in keys if group[k] == 'LE60MIN'] + [('UNBOUNDED', k) for k in keys]
    got, bounded = {}, 0
    with ProcessPoolExecutor(max_workers=min(8, max(1, (os.cpu_count() or 2) // 2))) as ex:
        fut = [ex.submit(job, kind, str(where[k][0]), *k, kind == 'BOUNDED' or selftest, raw[k]) for kind, k in jobs]
        for i, f in enumerate(as_completed(fut), 1):
            kind, pid, night, w, g, X = f.result(); k = (pid, night)
            if kind == 'BOUNDED':
                x = rec[k]; ok = g is not None and np.array_equal(g, x['primary_epoch']) and np.array_equal(X, x['primary_X'], equal_nan=True) and abs(night_tst(k, g, X) - value[k]) <= 1e-6
                c.need(ok, f'BOUNDED_ADAPTER_MISMATCH {k}'); bounded += 1
            else: got[k] = (w, None if g is None or not len(g) else night_tst(k, g, X))
            if i % 25 == 0 or i == len(fut): print(f'NIGHT_JOBS={i}/{len(fut)} seconds={time.time() - t:.0f}', flush=True)
    c.need(bounded == 174 and len(got) == 237, 'NIGHT_COVERAGE')

    ws = [dict(participant_id=k[0], night_index=k[1], **({x: got[k][0][x] for x in ('window_start', 'window_end')} if k in got else dict(window_start=sec(win[k]['window_start_utc']), window_end=sec(win[k]['window_end_utc'])))) for k in sorted(win)]
    over = {s1.key(w): w['window_overlap'] for w in s1.overlap(ws)}
    nights = []
    for k in keys:
        w, new = got[k]; a, b = w['window_start'], w['window_end']; a0, b0 = sec(win[k]['window_start_utc']), sec(win[k]['window_end_utc'])
        d0, d1 = sec(geo[k]['dreem_native_start_utc']), sec(geo[k]['dreem_native_end_utc']); none = new is None
        inside = lambda l, r: max(0., min(r, d1) - max(l, d0)) / 60
        nights.append(dict(participant_id=k[0], night_index=k[1], group=group[k], excess_min=excess[k], search_hours=(w['search_end'] - w['t0']) / 3600,
            bounded_start_utc=s1.stamp(a0), bounded_end_utc=s1.stamp(b0), unbounded_start_utc=s1.stamp(a), unbounded_end_utc=s1.stamp(b),
            same_window=int(not none and abs(a - a0) <= 30.000001 and abs(b - b0) <= 30.000001),
            bounded_window_min=(b0 - a0) / 60, unbounded_window_min='' if none else (b - a) / 60,
            bounded_outside_dreem_min=(b0 - a0) / 60 - inside(a0, b0), unbounded_overlap_dreem_min='' if none else inside(a, b), unbounded_outside_dreem_min='' if none else (b - a) / 60 - inside(a, b),
            TST_EEG_min=float(stored[k]['TST_EEG_min']), TST_bounded_min=value[k], TST_unbounded_min='' if none else new, eligible_unbounded=int(not none and not over[k])))
    changed = {g: sum(r['group'] == g and not r['same_window'] for r in nights) for g in count}
    elig = [[r['participant_id'], r['night_index']] for r in nights if not r['eligible_unbounded']]
    after = c.snapshot(); c.need(before == after, 'PROTECTED_CHANGED')
    line = (f"R5E_S1=PASS REPLAY={replay}/237 BOUNDED={bounded}/174 SYNTH={syn}/4 N_GT16H=54 CHANGED_GT16H={changed['GT16H']} CHANGED_9={changed['GT60MIN_LE16H']} "
            f"CHANGED_174={changed['LE60MIN']} ELIG_CHANGES={len(elig)} PROTECTED={len(before)}/{len(before)}")
    if selftest: line = 'SELFTEST_BOUNDED_ONLY ' + line
    dest.mkdir(parents=True); c.write_csv(dest / 'r5e_nights.csv', nights)
    c.write(dest / 's1_result.json', c.js(dict(project=c.PROJECT, order=c.ORDER + '-S1', status='PASS', selftest=selftest, classification=c.CLASS, counts=count, changed=changed, no_longer_eligible=elig,
            nights_without_window=sum(r['TST_unbounded_min'] == '' for r in nights), input_sha256=inputs, nights_sha256=c.sha(dest / 'r5e_nights.csv'), protected_sha256=before, final_line=line,
            DECISIONS_TAKEN=['Scripts written by the Director at the request of the Executor.', 'Search end: the 30-s grid is extended to include the last motion or heart-rate timestamp.',
                             'Same window: start and end both within 30 s.', 'Overlap rule: unbounded windows for the 237 nights, accepted windows for the other 16.', 'Raw SHA-256 verified per night before use.'])))
    c.write(dest / 'input_sha256.txt', ''.join(f'{h}  {p}\n' for p, h in sorted(inputs.items())))
    c.write(dest / 's1_summary.md', f'PROJECT={c.PROJECT}\nORDER={c.ORDER}-S1\n{c.CLASS}\n{line}\nNO_LONGER_ELIGIBLE={elig}\n')
    print(line, flush=True)


if __name__ == '__main__':
    st = len(sys.argv) == 3 and sys.argv[1] == '--selftest'
    main(Path(sys.argv[2]) if st else c.ROOT / c.OUT / 'S1', st)
