"""NCHU_5090_A02-R5E shared helpers. Loads the Director reference and accepted modules; no scientific rule is defined here."""
import csv, hashlib, importlib.util, json, sys
from pathlib import Path
PROJECT, ORDER = 'NCHU_5090_A02', 'NCHU_5090_A02-R5E'
ROOT = Path(__file__).resolve().parents[2]
OUT = 'outputs/R5E_long_records'
CLASS = 'EXPLORATORY_POST_HOC_AFTER_EXTERNAL_REVIEW'


def need(ok, msg):
    if not ok: raise RuntimeError(msg)


def sha(p):
    with Path(p).open('rb') as f: return hashlib.file_digest(f, 'sha256').hexdigest()


def rows(p):
    with Path(p).open(encoding='utf-8-sig', newline='') as f: return list(csv.DictReader(f))


def load(rel, name):
    """Import an accepted file by path; the two reference files read the project root from argv[1]."""
    old, sys.argv = sys.argv, [rel, str(ROOT)]
    try:
        spec = importlib.util.spec_from_file_location(name, ROOT / rel); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    finally: sys.argv = old
    return m


def snapshot():
    """Accepted R6B-S1 protected scope, without this order's own output folder."""
    s = load('outputs/R6B_slamss_tst/r6b_s1.py', 'r6b_s1').snapshot(ROOT)[0]
    return {k: v for k, v in s.items() if not k.startswith(OUT + '/')}


def write_csv(p, rr):
    with Path(p).open('x', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rr[0]), lineterminator='\n'); w.writeheader(); w.writerows(rr)


def write(p, text):
    with Path(p).open('x', encoding='utf-8', newline='\n') as f: f.write(text)


def js(x): return json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + '\n'
