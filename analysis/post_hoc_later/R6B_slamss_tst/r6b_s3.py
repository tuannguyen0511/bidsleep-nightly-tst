"""NCHU_5090_A02-R6B-S3 (written by the Director, replay only). Reruns the unchanged S2A and S2B code under two hash seeds
and requires every output file to equal the stored one byte for byte. The protected map of each rerun is restricted to the
files known at that stage, because later orders added new files; those earlier files must be unchanged."""
import importlib.util, json, os, subprocess, sys, tempfile
from pathlib import Path
B = Path(__file__).resolve().parent; ROOT = B.parents[1]


def load(p, n):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def need(ok, m):
    if not ok: raise SystemExit('R6B_S3=FAIL ' + m)


def worker(tmp):
    need(not sys.flags.ignore_environment and os.environ['PYTHONHASHSEED'] == tmp.name, 'HASHSEED_NOT_ACTIVE')
    for script, fn, stored, args in (('r6b_s2a.py', 'load_module', 'S2A/s2a_result.json', (tmp / 'S2A',)), ('r6b_s2b.py', 'load', 'S2B/r6b_result.json', (tmp / 'S2B', tmp / 'S2A'))):
        known = set(json.loads((B / stored).read_text(encoding='utf-8'))['protected_sha256']); m = load(B / script, script[:-3]); old = getattr(m, fn)
        def wrapped(p, n, old=old, known=known):
            x = old(p, n)
            if Path(p).name == 'r6b_s1.py':
                snap = x.snapshot; x.snapshot = lambda r: (lambda s: ({k: v for k, v in s[0].items() if k in known}, s[1]))(snap(r))
            return x
        setattr(m, fn, wrapped); m.run(ROOT, *args)


def main():
    need(not (B / 'S3').exists(), 'OUTPUT_EXISTS'); s1 = load(B / 'r6b_s1.py', 's1'); first = json.loads((B / 'S1/s1_result.json').read_text(encoding='utf-8'))['protected_sha256']
    now = s1.snapshot(ROOT)[0]; bad = [k for k, h in first.items() if now.get(k) != h]; need(not bad, 'PROTECTED ' + str(bad[:5]))
    stages = {d + '/' + p.name: s1.sha(p) for d in ('S1', 'S2A', 'S2B') for p in sorted((B / d).iterdir())}; same = {}
    with tempfile.TemporaryDirectory() as t:
        for seed in ('1', '12345'):
            w = Path(t) / seed; w.mkdir()
            subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), '--worker', str(w)], cwd=ROOT, check=True, env={**os.environ, 'PYTHONHASHSEED': seed})
            for k in stages:
                if not k.startswith('S1/'): same[seed + ':' + k] = (w / k).read_bytes() == (B / k).read_bytes()
    need(all(same.values()), 'T7_DIFFERENCE ' + str([k for k, v in same.items() if not v]))
    need(stages == {d + '/' + p.name: s1.sha(p) for d in ('S1', 'S2A', 'S2B') for p in sorted((B / d).iterdir())}, 'STAGE_FILES_CHANGED')
    after = s1.snapshot(ROOT)[0]; need(all(after.get(k) == h for k, h in first.items()), 'PROTECTED_AFTER')
    r = json.loads((B / 'S2B/r6b_result.json').read_text(encoding='utf-8')); a = json.loads((B / 'S2A/s2a_result.json').read_text(encoding='utf-8'))
    line = r['final_line'].split(' PROTECTED=')[0].replace('R6B_S2B=PASS REPLAY=35/35', 'R6B=PASS REPLAY=PASS SW_KAPPA_WIN=' + str(a['epoch']['WIN']['all_common']['kappa'])) + f' T7=2/2 PROTECTED={len(first)}/{len(first)}'
    (B / 'S3').mkdir()
    with (B / 'S3/r6b_s3_result.json').open('x', encoding='utf-8') as f: json.dump(dict(project='NCHU_5090_A02', order='NCHU_5090_A02-R6B-S3', status='PASS', byte_identical=same, stage_sha256=stages, protected_checked=len(first), final_line=line), f, sort_keys=True, indent=2)
    with (B / 'S3/r6b_final.md').open('x', encoding='utf-8') as f: f.write('PROJECT=NCHU_5090_A02\nORDER=NCHU_5090_A02-R6B-S3\nSINGLE_TRAINING_SEED\n' + '\n'.join(json.loads((B / p).read_text(encoding='utf-8'))['final_line'] for p in ('S1/s1_result.json', 'S2A/s2a_result.json', 'S2B/r6b_result.json')) + '\n' + line + '\nDECISIONS_TAKEN: S3 written and run by the Director as a replay check; rerun protected maps restricted to the files known at each stage.\n')
    print(line)


if __name__ == '__main__': worker(Path(sys.argv[2])) if sys.argv[1:2] == ['--worker'] else main()
