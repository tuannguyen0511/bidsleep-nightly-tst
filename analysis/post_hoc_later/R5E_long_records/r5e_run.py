"""NCHU_5090_A02-R5E: run S1 then S2 and keep a log. Optional: --selftest <dir> (bounded search only)."""
import os, subprocess, sys, time
from pathlib import Path
H = Path(__file__).resolve().parent; ROOT = H.parents[1]
if Path(sys.executable).resolve() != (ROOT / '.venv_t02/Scripts/python.exe').resolve(): sys.exit('WRONG_PYTHON: use .venv_t02')
env = {**os.environ, **{k: '1' for k in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'PYTHONDONTWRITEBYTECODE')}, 'PYTHONIOENCODING': 'utf-8'}
st = Path(sys.argv[2]).resolve() if len(sys.argv) == 3 and sys.argv[1] == '--selftest' else None
base = st or H; log = base / time.strftime('R5E_%Y%m%d_%H%M%S.log')
steps = [('S1', 'r5e_s1.py', ['--selftest', str(st / 'S1')] if st else []), ('S2', 'r5e_s2.py', ['--selftest', str(st / 'S1'), str(st / 'S2')] if st else [])]
with log.open('x', encoding='utf-8') as f:
    def say(x): print(x, end='', flush=True); f.write(x); f.flush()
    say('PROJECT=NCHU_5090_A02 ORDER=NCHU_5090_A02-R5E\n')
    for name, script, args in steps:
        if (base / name / ('s1_result.json' if name == 'S1' else 'r5e_result.json')).exists(): say(f'{name}=ALREADY_DONE\n'); continue
        p = subprocess.Popen([sys.executable, '-I', '-B', str(H / script), *args], cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        for x in p.stdout: say(x)
        if p.wait(): say(f'R5E_{name}=FAIL exit={p.returncode}\n'); sys.exit(1)
    say(f'LOG={log}\n')
