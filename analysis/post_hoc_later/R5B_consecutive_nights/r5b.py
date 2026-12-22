"""NCHU_5090_A02-R5B / ADD1. Exploratory read-only replay and sensitivity analyses."""
import argparse
import ast
import csv
import datetime as dt
import hashlib
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import traceback

PROJECT='NCHU_5090_A02'
ORDER='NCHU_5090_A02-R5B'
ADDENDUM=ORDER+'-ADD1'
LABEL='EXPLORATORY_POST_HOC_AFTER_EXTERNAL_REVIEW'
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
SEED=20261121
NBOOT=2000
TOL=1e-6
THREADS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')
R5A='outputs/R5A_information_test/r5a.py'
S2='outputs/Q3/S2/'
S1='outputs/Q3/S1/'
PROTECTED_GROUPS=('R1_revision','T0*','Q3','P2','R4','R5A','plan/PROTOCOL_A02_v*','manuscript/SleepMed_v1..v9','review_v1..v7','release')
# Pinned context inputs follow.
EXPECTED = {'outputs/Q3/S1/joins/Bidslab00_night01.npz': '1822fccae1e38a3734a671d77c009de68cb67930ec115acc8ec5c5b8c973e30e', 'outputs/Q3/S1/joins/Bidslab00_night02.npz': 'b26bcb0373566b94c2bddd4001a026d9c4280da6659423b4b0502a2f90ee90b5', 'outputs/Q3/S1/joins/Bidslab00_night03.npz': 'cd07324ea2f4f11cd4882a6d2033c6678e73736a960781ed2a56ced79a4bc85f', 'outputs/Q3/S1/joins/Bidslab00_night04.npz': 'ea4edff9f1737c047bf2d259605bb77ac246361e8796b03bb5d8e41e38319b1e', 'outputs/Q3/S1/joins/Bidslab00_night05.npz': 'd2fee63b4551268a1bcd5047e18411b5765f3ac2f934e920ebbb7f151d839ca2', 'outputs/Q3/S1/joins/Bidslab00_night06.npz': '2194c1efb2ffc379ea3f53b83fbeeda6ad4bf8c316f77e2658e0854efa2dc3ee', 'outputs/Q3/S1/joins/Bidslab01_night01.npz': '809109a0ddf73c01bf85865644615cd784d1fb187822e1669eea02b7c91b52b2', 'outputs/Q3/S1/joins/Bidslab01_night02.npz': '8a6a83a6a418c3bb9666d67c870840f13aec93cad25902e3d89f77c7ecd4c6c5', 'outputs/Q3/S1/joins/Bidslab01_night03.npz': 'f2a6c875ea83f1c43effa9a6c6e95280d38e14d6dc6be3f6a20ef697cafe2362', 'outputs/Q3/S1/joins/Bidslab02_night01.npz': '45f1b1c6e03ac1ff2475a24d883dbf6f1a067032ea5b55edb4b2d49bd2e84673', 'outputs/Q3/S1/joins/Bidslab02_night02.npz': '3136d6bb762180de89e47fa78818f2c51746216e18251610910d2e0f96cf8ffe', 'outputs/Q3/S1/joins/Bidslab02_night03.npz': '66ee03a91deb3ea11755efa98ad6d7381d45cd6e4f880f2de3d476f28b1d4b6f', 'outputs/Q3/S1/joins/Bidslab06_night01.npz': 'ecfe503534a9c970396c11bddfef8d4221f13f8cd114d1229b418d713ff7eced', 'outputs/Q3/S1/joins/Bidslab06_night02.npz': '0d7adb4a1a46739584f78c7eec58673f479dd3ba8ecdf9c94e9995fd5c4b186a', 'outputs/Q3/S1/joins/Bidslab06_night03.npz': '443769866cd553435a0fe1c4925c92ee9678a362af234f9954d2368250791d4f', 'outputs/Q3/S1/joins/Bidslab07_night01.npz': '60ff8469ece64f8ab795134c36d0bc4dc4fc9bf6bda255bbd26d955721ba5797', 'outputs/Q3/S1/joins/Bidslab07_night02.npz': '44d9f33994e1784db5ac4bc6942eab6fb0bae610339786593dff723238cbe760', 'outputs/Q3/S1/joins/Bidslab07_night03.npz': '4792e5b0b831652ba450686ee525590f9315f8a5f4773355f5c6cb985d5953e8', 'outputs/Q3/S1/joins/Bidslab08_night01.npz': '249b5c449ded78b0339d1b215ecba89a27bc661cc6aea9634d3fedc38f7bb7c6', 'outputs/Q3/S1/joins/Bidslab08_night02.npz': '87952feb21ba67f233d4599d2da2ff7123b1a0cb458daa2ccfe3896d9c61a52a', 'outputs/Q3/S1/joins/Bidslab17_night03.npz': '8903fa2dd975474e7d9fae21229d1a7b069e5ff99398a23974dfa8d7f02df260', 'outputs/Q3/S1/joins/Bidslab31_night03.npz': '1a6ce6a2601f047f299169006a78feb8ab4c62834c509aa988b7f41521aaf09b', 'outputs/Q3/S1/joins/Bidslab31_night05.npz': '9022d3159e194bc6bce41e10e15544393c50d7e247e214607cc38e923de12ecc', 'outputs/Q3/S1/joins/Bidslab41_night04.npz': '96a2d67292097e3f8685b1e268f92d52032ad6240b10dbd773ac03f28236ca13', 'outputs/Q3/S1/joins/Bidslab56_night04.npz': '1be971e10a59c5362fd5028b06b823eac8f49a454544036bb164415da55f9a61', 'outputs/Q3/S1/old_new_nights.csv': 'd6f187f4a9d439442f3947bb4bf95934603a4e5536cdce9f2c764569f78f7c50', 'outputs/Q3/S2/bootstrap_draws_primary.csv': '228293354f9bc8641e0d5e4ecbbeee65b60a653e157708a3dc26cd619cc1df6c', 'outputs/Q3/S2/exploratory_A1.csv': '974dd64d617555ccafb1b3e562daa7ef2c315ef3256d7adee995d83169f576c6', 'outputs/Q3/S2/per_night_errors.csv': '68b3d126959ac44ffd7aa352bd57d55b8db7df0e4d5d4804b5e282bb59d3a2d8', 'outputs/Q3/S2/per_person_errors.csv': '398e20a0bca3d2012328eb93e2160f554944be1ff92edac1167d3fbb62fad697', 'outputs/R4_posthoc_comparators/r4.py': 'f6aae6900c1dd6cdd54143059ff64e47a564f3557c05a35682e49f914fe83fb6', 'outputs/R4_posthoc_comparators/r4_result.json': 'ed7c0bac061c85325b77aeb86713aef8794b94c4bd98a377b62a072cc78b9b57', 'outputs/R5A_information_test/r5a.py': '9e257deeb2b525c3ba5530bc9fa2d126953ecab780ad3be54a775230293df25e', 'outputs/R5A_information_test/r5a_result.json': '2cb67bd5380cb53d12ec4c59cf7e19f504bdd79d784b3e0fb3abd0f4b7627fe8', 'outputs/T02/split_manifest.csv': '8a7310d61d950c89fdafe7b14cf781d39836ba62ee65319b6806208857d86ecd', 'plan/task_orders/NCHU_5090_A02-R5B-ADD1_SOURCES_AND_GAP_REPLAY.md': '5e6c17d65d05f41374f57e71ceb5e0e1f8c511b7ae365cf306b6b1d705db0c99', 'plan/task_orders/NCHU_5090_A02-R5B_CONSECUTIVE_NIGHTS_AND_ITM.md': 'f6f17942e050a0dc7b692acf7487b072c1ae58ec90bed656437140f92a316e84', 'plan/task_orders/NCHU_5090_A02-T03-A2_LMM_ACCEPTANCE_RULE.md': '27b71970c4a63e6f1ae9d46e0b9a55fa5f2a2ea31910c9fbbd2e3c95db94d573', 'src/q3/__init__.py': '7ba9d1fa066ac2f2fca5936930fd03f71dd794443a7f882833ddbdd5df78ef59', 'src/q3/q3_s1.py': 'cd202fae507d157ecfebf2fdd0814eeb94dc4b3cb75d63671013e12dec61006f', 'src/q3/q3_s2.py': 'beff33fef7cf78eb554fab0bddbe314408ae9405d1d57827e34afa34feb5f569', 'src/q3/q3_s3.py': 'afdbb81143eaa002cbd69021df36c8230dcbb9375e6313c288c8a94da9db4a4f', 'src/q3/q3_s4a.py': '3acbb888be3f7ed28a17eb98d2ddb4e03777a06d879731ab33c5ef32c02a1fd7', 'src/q3/q3_s4b.py': 'bcb724b5a1d93c330026fd34fdd1d7e62539123e18dc2b46c5adb4746a8a1d18', 'src/t02_pipeline/__init__.py': '3831b158bd2d3975316a35959b851ef51113f57b2b25436ecbe1eab97614374d', 'src/t02_pipeline/a4.py': 'eda01b2cfd1b387ed482d33383fac9ed4bf3d74ad71b6d7bb6df1d30692a3f28', 'src/t02_pipeline/a4_features.py': 'd169366bbf3b705feebf275d87af09671ea5b55c4ae7010965c764a0134bf36c', 'src/t02_pipeline/a4_models.py': '5aec9f509eef3904c0452614bb2d0220072ca9eea057e4bbabb016fc9b4e8973', 'src/t02_pipeline/a6.py': '861fc5a0c501489b5630cd6efd484991e8c2fd98bb52b7b191f6d3ac57db72f0', 'src/t02_pipeline/axis_e1.py': '975ddfe70bfa8dc6261d2de493b13b86ff505567575ea9adefcc7ee67d82daa1', 'src/t02_pipeline/hdcza.py': '495c8b8d91abcf50614a3698a6bc44cdd0e1f1b9b08d8cfe67c0a7c8a18d6272', 'src/t02_pipeline/models.py': '9258cbd43b48cd82ae702fdd1c0ef25e928fd7e235b306f01c4ba6390c04d74e', 'src/t02_pipeline/p6_a5.py': '826efe7ce7e765d3f290566b57bdaa3bed6ac018ab8d5715a4b9588b97b32ccc', 'src/t02_pipeline/qc_v2.py': 'b147a846a4cde7ae312f9af0333af34117b6585ecadcedacde243cf0e865e838', 'src/t02_pipeline/runner_a1.py': '47351cee33becc180b637f34b80d069c0c42e98eedefa3e0c33d3bbbc678f1e8', 'src/t02_pipeline/stage1.py': 'f7797fc84c7f57931f75823b97dc9018e413819819faa78b70ffb5adadf498fd', 'src/t03/__init__.py': 'bf16820a10fae5b0c052438bca1ee2cb328d58c2a419f54c05b46541f0acffab', 'src/t03/a1.py': 'abbde8dcdca745497ede0ddb12a214f63611efaf0a3485ad516acb8b00ab33cd', 'src/t03/a2.py': '3755d834131796b5cbe0ca62fa4848f35da6482d757804c794fd6fb91e0f22d2', 'src/t03/inputs.py': 'c39d53fec7aec4196ed1c38ae0624bcca13a45fdec2f8b05472a714501ab76b3', 'src/t03/runner.py': 'd509ea230b93fb71901e697366b9e26b006dc56232c2d1bf944c3b3a7a662b72', 'src/t03/statistics.py': '1fb344e45b1b780316b99b21a49c79c2d482c690ae722e6ea8d1ad88b08d4c6d'}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)



def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()



def write_text(path, text):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        f.write(text)



def json_text(obj):
    return json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + '\n'



def write_json(path, obj):
    write_text(path, json_text(obj))



def groups_for(path):
    parts = path.lower().split('/')
    groups = set()
    # Scope covers both top-level and nested output/release locations.
    for part in parts:
        if part.startswith('r1_revision'): groups.add('R1_revision')
        if re.match(r'^t0', part): groups.add('T0*')
        if re.match(r'^q3(?:$|[_-])', part): groups.add('Q3')
        if re.match(r'^p2(?:$|[_-])', part): groups.add('P2')
        if re.match(r'^r4(?:$|[_-])', part): groups.add('R4')
        if re.match(r'^r5a(?:$|[_-])', part): groups.add('R5A')
        if re.match(r'^review_v[1-7](?!\d)', part): groups.add('review_v1..v7')
        if part in ('release','releases','releases_context'): groups.add('release')
    if parts[0] == 'plan' and any(p.startswith('protocol_a02_v') for p in parts[1:]):
        groups.add('plan/PROTOCOL_A02_v*')
    if 'manuscript' in parts and any(re.match(r'^sleepmed_v[1-9](?!\d)', p) for p in parts):
        groups.add('manuscript/SleepMed_v1..v9')
    return groups



def snapshot():
    result, coverage = {}, {g: 0 for g in PROTECTED_GROUPS}
    for base, dirs, files in os.walk(ROOT, topdown=True, followlinks=False):
        b = Path(base)
        dirs[:] = sorted(d for d in dirs if not (b / d == HERE or d.startswith('.') or d == '__pycache__'))
        for d in dirs:
            p = b / d
            if p.is_symlink() and groups_for(p.relative_to(ROOT).as_posix()):
                raise RuntimeError('protected symlink directory: ' + str(p))
        for name in sorted(files):
            p = b / name
            rel = p.relative_to(ROOT).as_posix()
            g = groups_for(rel)
            if g:
                require(not p.is_symlink() and p.is_file(), 'protected non-regular file: ' + rel)
                result[rel] = sha(p)
                for key in g: coverage[key] += 1
    return dict(sorted(result.items())), coverage



def first_diff(a, b, path=''):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k not in a or k not in b:
                return f'{path}/{k}: missing key (actual={k in a}, expected={k in b})'
            diff = first_diff(a[k], b[k], f'{path}/{k}')
            if diff: return diff
        return None
    if isinstance(a, bool) or isinstance(b, bool):
        ok = type(a) == type(b) and a == b
    elif isinstance(a, (int,float)) and isinstance(b, (int,float)):
        ok = math.isfinite(a) and math.isfinite(b) and abs(a-b) <= TOL
    else:
        ok = a == b
    return None if ok else f'{path}: actual={a!r}; expected={b!r}'


def preflight(local):
    require(HERE.name=='R5B_consecutive_nights' and HERE.parent.name=='outputs','output location')
    require(local or ROOT.name==PROJECT,'PROJECT_ID mismatch')
    require(sys.dont_write_bytecode,'requires -B')
    if not local:
        require(Path(sys.executable).resolve()==(ROOT/'.venv_t02/Scripts/python.exe').resolve(),'wrong Python executable')
    for k in THREADS: require(os.environ.get(k)=='1','environment not pinned: '+k)
    hashes={}
    for rel,want in EXPECTED.items():
        p=ROOT/rel
        # Orders are pinned by the delivery itself; absence on PC is explicitly logged.
        if rel.startswith('plan/task_orders/') and not p.exists():
            print('ORDER_FILE_ABSENT_ON_PC='+rel,flush=True);continue
        require(p.is_file() and not p.is_symlink(),'MISSING_INPUT='+rel)
        got=sha(p);require(got==want,f'INPUT_SHA_MISMATCH={rel} expected={want} actual={got}')
        hashes[rel]=got
    require(not (ROOT/'src/__init__.py').exists(),'UNPINNED_SOURCE=src/__init__.py')
    print(f'PREFLIGHT=PASS PROJECT_ID={PROJECT} ORDER_ID={ORDER} INPUT_SHA={len(hashes)}/{len(hashes)}',flush=True)
    return hashes


def modules():
    # No user site or current-directory implicit import. Add only the verified workspace.
    sys.path.append(str(ROOT))
    global np,pd,a2,runner,q3s2,r5a
    import numpy as np
    import pandas as pd
    from src.t03 import a2,runner
    from src.q3 import q3_s2 as q3s2
    spec=importlib.util.spec_from_file_location('r5a_verified',ROOT/R5A)
    r5a=importlib.util.module_from_spec(spec);spec.loader.exec_module(r5a)
    for name,mod in sorted(sys.modules.items()):
        if name=='src' or name.startswith('src.'):
            path=getattr(mod,'__file__',None)
            if path:
                rel=Path(path).resolve().relative_to(ROOT).as_posix()
                require(rel in EXPECTED and sha(ROOT/rel)==EXPECTED[rel],'UNPINNED_IMPORTED_SOURCE='+rel)
    import statsmodels
    print(f'ENV PYTHON={sys.version.split()[0]} NUMPY={np.__version__} PANDAS={pd.__version__} STATSMODELS={statsmodels.__version__}',flush=True)


def rows(rel):
    with (ROOT/rel).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def key(r):return (r['participant_id'],int(r['night_index']))

def stamp(s):
    v=dt.datetime.fromisoformat(s.replace('Z','+00:00'));require(v.utcoffset()==dt.timedelta(0),'non-UTC timestamp');return v

def elapsed(a,b):return (b-a).total_seconds()/86400

def gap_flags(x):return x<=2.,x<=7.5

def draws(n):
    rng=np.random.default_rng(SEED)
    return np.array([rng.integers(0,n,size=n) for _ in range(NBOOT)])

def stats(e,idx,ci=True):
    d={'estimate':float(np.mean(e)),'lo':None,'hi':None}
    if ci:d['lo'],d['hi']=map(float,np.percentile(np.mean(e[idx],axis=1),[2.5,97.5]))
    return d


def evaluate(w,e,null,ref,contrast_ci=True):
    n=len(ref);require(n>0,'empty evaluation set');idx=draws(n)
    err={k:np.abs(np.asarray(v)-ref) for k,v in [('W3',w),('E3',e),('NULL_target_mean',null)]}
    require(all(len(v)==n and np.isfinite(v).all() for v in err.values()),'invalid evaluation arrays')
    pairs=[('W3','E3'),('W3','NULL_target_mean'),('E3','NULL_target_mean')]
    return {'n':n,'mae':{k:stats(v,idx) for k,v in err.items()},'contrasts':{a+' - '+b:stats(err[a]-err[b],idx,contrast_ci) for a,b in pairs}}


def training_watch(nightly,fold,k):
    # Night-weighted mean, using only the original observed eligible nights, never imputed values.
    v=[float(r['TST_watch_min']) for r in nightly if fold[r['participant_id']]!=k]
    require(v and np.isfinite(v).all(),'empty/nonfinite training watch values')
    return float(np.mean(v)),len(v)


def extend_fit():
    """Instrument accepted A2 function in memory to expose all fixed effects; no optimizer/gate changes."""
    s=inspect.getsource(a2.fit_lmm)
    replacements=[
      ('rank_coef=None;rank_se=None;fit=None','rank_coef=None;rank_se=None;fit=None;fixed_effects={}'),
      ("                if 'rank' in formula:","                fixed_effects={str(k): {'coef':finite_or_none(fit.fe_params[k]), 'se':finite_or_none(fit.bse[k])} for k in fit.fe_params.index}\n                if 'rank' in formula:"),
      ("'exception_type':err,'rank_coef':rank_coef,'rank_se':rank_se}","'exception_type':err,'rank_coef':rank_coef,'rank_se':rank_se,'fixed_effects':fixed_effects}"),
      ("'rank_coef':winner['rank_coef'],'rank_se':winner['rank_se']}","'rank_coef':winner['rank_coef'],'rank_se':winner['rank_se'],'fixed_effects':winner['fixed_effects']}"),
      ("'rank_coef':None,'rank_se':None}","'rank_coef':None,'rank_se':None,'fixed_effects':{} }")]
    for old,new in replacements:
        require(s.count(old)==1,'A2 source instrumentation boundary mismatch');s=s.replace(old,new)
    ns=dict(vars(a2));exec(compile(s,'<verified A2 fixed-effect instrumentation>','exec'),ns)
    return ns['fit_lmm']


def trend_result(fit,terms,n,p):
    gate='PASS' if fit['converged'] else 'LMM_NOT_CONVERGED'
    fixed=fit.get('fixed_effects',{'rank':{'coef':fit['rank_coef'],'se':fit['rank_se']}})
    if gate=='PASS' and any(t not in fixed or fixed[t]['coef'] is None or fixed[t]['se'] is None or fixed[t]['se']<0 for t in terms):gate='TREND_WALD_INVALID'
    effects={}
    for t in terms:
        if gate=='PASS':
            c,s=fixed[t]['coef'],fixed[t]['se'];effects[t]={'estimate':c,'se':s,'lo':c-1.959963984540054*s,'hi':c+1.959963984540054*s}
        else:effects[t]={'estimate':None,'se':None,'lo':None,'hi':None}
    # Failed models expose diagnostics, not slopes (strip coefficient fields in failed fits).
    diagnostics=[]
    for a in fit['attempts']:
        diagnostics.append({k:v for k,v in a.items() if k not in ('rank_coef','rank_se','fixed_effects')})
    return {'n_nights':n,'n_participants':p,'gate':gate,'method':fit['method'],'llf':fit['llf'],'valid_method_count':fit['valid_method_count'],'max_valid_icc_difference':fit['max_valid_icc_difference'],'effects':effects,'attempts':diagnostics}


def synthetic(fit_ext):
    t=dt.datetime(2020,1,1,tzinfo=dt.timezone.utc)
    for x in (1,2,7.5,213):require(elapsed(t,t+dt.timedelta(days=x))==x,'SYNTH gap')
    require(gap_flags(7.5)==(False,True) and gap_flags(2.)==(True,True) and gap_flags(7.50001)==(False,False),'SYNTH thresholds')
    # Independent synthetic full-set expected values; actual R4 full-set check follows replay.
    a=evaluate(np.array([1.,4.,8.]),np.array([0.,3.,6.]),np.array([2.,2.,2.]),np.array([2.,3.,5.]))
    require(abs(a['mae']['W3']['estimate']-5/3)<TOL and abs(a['contrasts']['W3 - E3']['estimate']-2/3)<TOL,'SYNTH subset')
    # Irregular spacing; conditional rank effect exactly zero by construction. Residuals
    # orthogonal to both fixed effects within groups, with nonzero random-intercept variance.
    records=[]
    rng=np.random.default_rng(2718)
    for i in range(12):
        ranks=np.arange(1,7,dtype=float);days=np.r_[0,np.cumsum(rng.integers(1,15,size=5))].astype(float)
        design=np.column_stack([np.ones(6),ranks,days]);z=rng.normal(size=6);z=z-design@np.linalg.lstsq(design,z,rcond=None)[0]
        y=350+(i-5.5)*6+2.5*days+z*4
        for r,d,v in zip(ranks,days,y):records.append({'participant_id':str(i),'rank':r,'days':d,'y':v})
    df=pd.DataFrame(records)
    f2=trend_result(fit_ext(df,'y ~ 1 + days'),['days'],72,12)
    f3=trend_result(fit_ext(df,'y ~ 1 + rank + days'),['rank','days'],72,12)
    # m2 can have finite-sample between-person intercept/calendar imbalance; check tight recovery.
    require(f2['gate']=='PASS' and abs(f2['effects']['days']['estimate']-2.5)<.05,'SYNTH calendar slope m2')
    require(f3['gate']=='PASS' and abs(f3['effects']['rank']['estimate'])<.1 and abs(f3['effects']['days']['estimate']-2.5)<.05,'SYNTH conditional order slope m3')
    f={'a':0,'b':1,'c':0};n=[{'participant_id':p,'TST_watch_min':v} for p,v in [('a',100),('b',20),('b',40),('c',500)]]
    before=training_watch(n,f,0);n[0]['TST_watch_min']=99999;n[-1]['TST_watch_min']=-99999
    require(before==training_watch(n,f,0)==(30.,2),'SYNTH fold leakage')
    print('SYNTHETIC=PASS REQUIRED=4/4 (R4 full-set integration check follows replay)',flush=True)


def calculate(hashes):
    fit_ext=extend_fit();synthetic(fit_ext)
    ns=r5a.replay(hashes)
    ids=ns['ids'];by=ns['by'];E=ns['E'];W=ns['W'];fold=ns['fold'];pred=ns['pred'];ref=ns['ref']
    nightly=rows(S2+'per_night_errors.csv');nk={key(r):r for r in nightly}
    compare=rows(S1+'old_new_nights.csv');ck={key(r):r for r in compare}
    require(len(ck)==len(compare) and len(nk)==237,'duplicate night keys')
    eligible={key(r) for r in compare if r['new_eligible_expert']=='1'}
    require(eligible==set(nk),'GAP_REPLAY eligibility mismatch')
    for k,r in ck.items():
        require(q3s2.eligible({'valid_expert':r['valid_expert'],'no_window':r['new_no_window'],'window_overlap':r['new_window_overlap']})==(k in eligible),'eligibility rule mismatch '+str(k))
    times={p:[stamp(ck[key(r)]['new_window_start_utc']) for r in by[p]] for p in sorted(by)}
    require(all(all(elapsed(a,b)>0 for a,b in zip(t,t[1:])) for t in times.values()),'non-increasing eligible times')
    gaps={p:elapsed(times[p][2],times[p][3]) for p in ids};gv=list(gaps.values())
    g={'median':float(np.median(gv)),'minimum':float(min(gv)),'maximum':float(max(gv)),'gt7_5':sum(x>7.5 for x in gv),'n':len(gv),'released':{'median':2.,'minimum':1.,'maximum':213.,'gt7_5':10},'near_thresholds':{str(t):[{'participant_id':p,'gap_days':x} for p,x in gaps.items() if abs(x-t)<=.05] for t in (2.,7.5)}}
    print('GAP_REPLAY_VALUES='+json_text(g).strip().replace('\n',' '),flush=True)
    require(round(g['median'],1)==2. and round(g['minimum'],1)==1. and abs(g['maximum']-213.)<=.1 and g['gt7_5']==10 and g['n']==41,'GAP_REPLAY_FAIL ADD1')
    df=a2.group_data(nightly,'EEG_TST')
    f1=a2.fit_lmm(df,'y ~ 1 + rank');m1=trend_result(f1,['rank'],len(df),df.participant_id.nunique())
    old=[r for r in rows(S2+'exploratory_A1.csv') if r['metric']=='EEG_TST_rank_slope'];require(len(old)==1,'TREND_REPLAY stored slope missing')
    require(m1['gate']=='PASS','TREND_REPLAY '+m1['gate'])
    actual=m1['effects']['rank']['estimate'];expected=float(old[0]['value'])
    require(abs(actual-expected)<=TOL,f'TREND_REPLAY_FIRST_DIFFERENCE actual={actual:.17g} expected={expected:.17g}')
    # Verify generic fixed-effect instrumentation is numerically identical for the accepted model.
    f1x=fit_ext(df,'y ~ 1 + rank')
    require(f1x['method']==f1['method'] and abs(f1x['rank_coef']-actual)<=TOL and abs(f1x['llf']-f1['llf'])<=TOL,'A2 extended replay mismatch')
    print(f'REPLAY=PASS R4=PASS GAP=PASS TREND=PASS SLOPE={actual:.17g}',flush=True)
    full=evaluate(pred['W3'],pred['E3'],pred['NULL_target_mean'],ref)
    for k,v in full['mae'].items():
        for a,b in [('estimate','MAE'),('lo','lo'),('hi','hi')]:require(abs(v[a]-ns['mae'][k][b])<=TOL,'FULL_SET_R4_MAE '+k+' '+a)
    for k,v in full['contrasts'].items():
        for a,b in [('estimate','diff'),('lo','lo'),('hi','hi')]:require(abs(v[a]-ns['contrasts'][k][b])<=TOL,'FULL_SET_R4_CONTRAST '+k+' '+a)
    print('SYNTH_SUBSET_FULL_R4=PASS',flush=True)
    selections={'G2':[p for p in ids if gap_flags(gaps[p])[0]],'G7':[p for p in ids if gap_flags(gaps[p])[1]],'GT7_5':[p for p in ids if not gap_flags(gaps[p])[1]]}
    ix={p:i for i,p in enumerate(ids)};sub={}
    for k,ps in selections.items():
        i=[ix[p] for p in ps];sub[k]=evaluate(pred['W3'][i],pred['E3'][i],pred['NULL_target_mean'][i],ref[i],k!='GT7_5' or len(i)>=8)
    ps=[];refs=[];counts={}
    for p in selections['G2']:
        inds=[i for i in range(3,len(times[p])) if 0<elapsed(times[p][2],times[p][i])<=7.]
        if inds:ps.append(p);refs.append(float(E[p][inds].mean()));counts[p]=len(inds)
    i=[ix[p] for p in ps];sub['G2_target_within7']=evaluate(pred['W3'][i],pred['E3'][i],pred['NULL_target_mean'][i],np.array(refs));sub['G2_target_within7']['dropped']=len(selections['G2'])-len(ps);sub['G2_target_within7']['target_nights']=sum(counts.values())
    # Keep original R4 null predictions fixed in every B subset, including restricted targets.
    df['days']=[elapsed(times[p][0],times[p][int(r)-1]) for p,r in zip(df.participant_id,df['rank'])]
    models={'m1':m1,'m2':trend_result(fit_ext(df,'y ~ 1 + days'),['days'],237,47),'m3':trend_result(fit_ext(df,'y ~ 1 + rank + days'),['rank','days'],237,47)}
    # D1: accepted EEG rule, call exact tst_pair with empty dummy watch arrays (EEG term independent of watch).
    def eeg_tst(rel):
        with np.load(ROOT/rel,allow_pickle=False) as z:v=z['native_expert_label']
        require(v.ndim==1 and len(v)>0 and np.isin(v,[-1,0,1]).all(),'NPZ expert label schema '+rel)
        return runner.tst_pair({'expert_label':{'values':v}},{'idx':np.array([],dtype=np.int64),'pred':np.array([],dtype=np.int8)},'expert_label')[1]
    def join_rel(k):return S1+f'joins/{k[0]}_night{k[1]:02d}.npz'
    missing={('Bidslab17',3),('Bidslab31',3),('Bidslab31',5),('Bidslab41',4),('Bidslab56',4)}
    actual_missing={k for k,r in ck.items() if r['new_no_window']=='1' and r['valid_expert']=='YES'}
    require(actual_missing==missing and not missing&eligible,'ITM no-window list mismatch')
    require(ck[('Bidslab42',3)]['valid_expert']=='NO' and ck[('Bidslab42',3)]['new_no_window']=='1','ITM excluded night mismatch')
    require(all(q3s2.eligible({'valid_expert':ck[k]['valid_expert'],'no_window':'0','window_overlap':ck[k]['new_window_overlap']}) for k in missing),'ITM other eligibility rule failed')
    valid=[k for k in sorted(eligible) if join_rel(k) in hashes];require(len(valid)>=20,'ITM_REPLAY requires >=20 pinned eligible NPZs')
    for k in valid:
        x=eeg_tst(join_rel(k));y=float(nk[k]['TST_EEG_min']);require(abs(x-y)<=TOL,f'ITM_REPLAY_FIRST_DIFFERENCE {k} actual={x} expected={y}')
    print(f'ITM_EEG_REPLAY=PASS N={len(valid)} TOL={TOL}',flush=True)
    imputed=[];itm=[dict(r) for r in nightly]
    for k in sorted(missing):
        p,n=k;w,training_n=training_watch(nightly,fold,fold[p]);e=eeg_tst(join_rel(k))
        imputed.append({'participant_id':p,'night_index':n,'outer_fold':fold[p],'training_observed_nights':training_n,'TST_watch_min':w,'TST_EEG_min':e})
        itm.append({'participant_id':p,'night_index':str(n),'TST_watch_min':w,'TST_EEG_min':e})
    ib={}
    for r in itm:ib.setdefault(r['participant_id'],[]).append(r)
    require(len(itm)==242 and len(ib)==47,'ITM coverage')
    iw={};ie={};ir={}
    for p,v in sorted(ib.items()):
        v.sort(key=lambda r:int(r['night_index']));require(len({key(r) for r in v})==len(v),'ITM duplicate')
        if len(v)>=4:
            iw[p]=float(np.mean([float(r['TST_watch_min']) for r in v[:3]]));ie[p]=float(np.mean([float(r['TST_EEG_min']) for r in v[:3]]));ir[p]=float(np.mean([float(r['TST_EEG_min']) for r in v[3:]]))
    ip=list(ir);inn={p:float(np.mean([ir[q] for q in ip if fold[q]!=fold[p]])) for p in ip}
    itme=evaluate(np.array([iw[p] for p in ip]),np.array([ie[p] for p in ip]),np.array([inn[p] for p in ip]),np.array([ir[p] for p in ip]))
    person=[]
    for p in sorted(ib):
        original=p in ix;new=p in ir
        row={'participant_id':p,'old_n':len(by.get(p,[])),'itm_n':len(ib[p]),'old_main':original,'itm_main':new}
        for name,vals,newvals in [('W3',pred['W3'],iw),('E3',pred['E3'],ie),('Ref',ref,ir),('NULL_target_mean',pred['NULL_target_mean'],inn)]:
            row['old_'+name]=float(vals[ix[p]]) if original else None;row['itm_'+name]=newvals.get(p)
        row['W3_changed']=original and new and abs(row['old_W3']-row['itm_W3'])>TOL
        row['Ref_changed']=original and new and abs(row['old_Ref']-row['itm_Ref'])>TOL
        person.append(row)
    itme.update({'n_nights':len(itm),'n_all_participants':len(ib),'eeg_replay_n':len(valid),'imputed':imputed,'entered':sorted(set(ip)-set(ids)),'left':sorted(set(ids)-set(ip)),'W3_changed':[r['participant_id'] for r in person if r['W3_changed']],'Ref_changed':[r['participant_id'] for r in person if r['Ref_changed']],'participants':person})
    gap_rows=[]
    for p in sorted(by):
        for j,(r,t) in enumerate(zip(by[p],times[p])):
            gap_rows.append({'participant_id':p,'night_index':int(r['night_index']),'eligible_rank':j+1,'start_utc':ck[key(r)]['new_window_start_utc'],'gap_from_previous_days':elapsed(times[p][j-1],t) if j else None,'gap_3_to_4_days':gaps.get(p) if j==3 else None})
    return {'project_id':PROJECT,'order_id':ORDER,'addendum':ADDENDUM,'classification':LABEL,'seed':SEED,'bootstrap_replicates':NBOOT,'replay':{'R4':'PASS','gap':'PASS','trend':'PASS','trend_stored':expected,'trend_recomputed':actual,'subset_full_R4':'PASS'},'gaps':g,'subsets':sub,'models':models,'ITM':itme,'input_sha256':hashes},gap_rows


def emit_csv(path,records,fields):
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(records)


def write_outputs(dest,result,gap_rows):
    dest.mkdir(exist_ok=False)
    write_json(dest/'r5b_result.json',result)
    emit_csv(dest/'gaps_by_participant.csv',gap_rows,list(gap_rows[0]))
    # Tidy scalar records: one metric per row, with explicit path and optional CI.
    records=[]
    def walk(v,path):
        if isinstance(v,dict) and 'estimate' in v and 'lo' in v and 'hi' in v:
            records.append({'section':path[0],'group':'/'.join(path[1:-1]),'metric':path[-1],'value':v['estimate'],'ci_low':v['lo'],'ci_high':v['hi']})
            for k in sorted(set(v)-{'estimate','lo','hi'}):walk(v[k],path+[k])
        elif isinstance(v,dict):
            for k in sorted(v):walk(v[k],path+[str(k)])
        elif isinstance(v,list):
            for i,x in enumerate(v):walk(x,path+[str(i+1)])
        else:records.append({'section':path[0],'group':'/'.join(path[1:-1]),'metric':path[-1],'value':v,'ci_low':None,'ci_high':None})
    for k in ('replay','gaps','subsets','models','ITM'):walk(result[k],[k])
    emit_csv(dest/'r5b_tables.csv',records,['section','group','metric','value','ci_low','ci_high'])
    lines=[f'# {PROJECT} / {ORDER} / ADD1',f'Classification: {LABEL}',f'Seed: {SEED}; bootstrap: {NBOOT}','','| Section | Group | Metric | Value | CI low | CI high |','|---|---|---|---|---|---|']
    for r in records:
        if r['value'] is None:continue
        if isinstance(r['value'],(bool,int,float)) or r['metric'] in ('gate','method','participant_id','W3_changed','Ref_changed','entered','left'):
            lines.append('| '+' | '.join('' if r[k] is None else str(r[k]) for k in ['section','group','metric','value','ci_low','ci_high'])+' |')
    write_text(dest/'r5b_summary.md','\n'.join(lines)+'\n')
    write_text(dest/'input_sha256.txt',''.join(f'{v}  {k}\n' for k,v in sorted(result['input_sha256'].items())))


def seed_check(seed):
    probes={'1':(7843235101144486910,7408949535631366513),'12345':(-6865108591882903346,-8557841863100854239)}
    require(os.environ.get('PYTHONHASHSEED')==seed and not sys.flags.ignore_environment and not sys.flags.isolated,'T7 hash environment not effective')
    require(sys.hash_info.algorithm=='siphash13' and sys.hash_info.width==64 and sys.hash_info.cutoff==0 and sys.hash_info.seed_bits==128,'T7 unsupported CPython hash implementation')
    require(sys.implementation.name=='cpython','T7 requires CPython')
    got=(hash(ORDER),hash('R5B-fixed-seed-probe'))
    require(got==probes[seed],f'T7 effective hash seed probe mismatch: {got} != {probes[seed]}')
    print(f'T7_EFFECTIVE_FIXED_SEED={seed} HASH_PROBES={got} VERIFIED=YES',flush=True)


def worker(seed,local):
    seed_check(seed)
    hashes=preflight(local);modules()
    result,gap_rows=calculate(hashes)
    for rel,want in hashes.items():require(sha(ROOT/rel)==want,'input changed during worker '+rel)
    write_outputs(HERE/('t7_seed_'+seed),result,gap_rows)
    print('WORKER=PASS SEED='+seed,flush=True)


def fmt(v):
    if v is None or v['estimate'] is None:return 'NA'
    if v['lo'] is None:return str(v['estimate'])+'[NA;NA]'
    return f"{v['estimate']:.17g}[{v['lo']:.17g};{v['hi']:.17g}]"


def run(local):
    require(sys.flags.isolated and sys.dont_write_bytecode,'controller requires -I -B')
    require(local or ROOT.name==PROJECT,'PROJECT_ID mismatch')
    before,coverage=snapshot()
    write_json(HERE/'protected_before.json',{'sha256':before,'coverage':coverage})
    print('PROTECTED_BEFORE='+str(len(before))+' COVERAGE='+json.dumps(coverage,sort_keys=True),flush=True)
    absent=[k for k,v in coverage.items() if not v]
    print('PROTECTED_SCOPE_ABSENT='+(','.join(absent) if absent else 'NONE'),flush=True)
    err=None;result=None;replay='FAIL';done=0;stable=0;total=len(before)
    files=['r5b_result.json','r5b_tables.csv','gaps_by_participant.csv','r5b_summary.md','input_sha256.txt']
    try:
        require(local or not absent,'missing protected scope: '+repr(absent))
        preflight(local)
        for seed in ('1','12345'):
            # ADD1 permits non-isolated workers. Remove inherited PYTHON* settings;
            # -P avoids unsafe sys.path injection, -s disables user-site, neither ignores seed.
            env={k:v for k,v in os.environ.items() if not k.upper().startswith('PYTHON')}
            env.update({k:'1' for k in THREADS});env['PYTHONHASHSEED']=seed
            cmd=[sys.executable,'-B','-P','-s',str(Path(__file__).resolve()),'--worker',seed]+(['--local-context'] if local else [])
            proc=subprocess.run(cmd,env=env,cwd=HERE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            print(proc.stdout,end='',flush=True);write_text(HERE/f't7_seed_{seed}.log',proc.stdout)
            require(proc.returncode==0,f'worker {seed} returned {proc.returncode}')
            require(f'T7_EFFECTIVE_FIXED_SEED={seed} ' in proc.stdout and 'REPLAY=PASS R4=PASS GAP=PASS TREND=PASS' in proc.stdout,'worker verification missing')
            done+=1
        replay='PASS'
        for name in files:
            a,b=HERE/'t7_seed_1'/name,HERE/'t7_seed_12345'/name
            require(a.read_bytes()==b.read_bytes(),'T7_BYTE_MISMATCH='+name)
        print('T7_BYTES=PASS JSON_SHA256='+sha(HERE/'t7_seed_1/r5b_result.json'),flush=True)
        result=json.loads((HERE/'t7_seed_1/r5b_result.json').read_text(encoding='utf-8'))
    except BaseException as exc:
        err=f'{type(exc).__name__}: {exc}';print('ERROR='+err,flush=True)
    finally:
        try:
            after,cov=snapshot();write_json(HERE/'protected_after.json',{'sha256':after,'coverage':cov})
            keys=set(before)|set(after);total=len(keys);changed=sorted(k for k in keys if before.get(k)!=after.get(k));stable=total-len(changed)
            require(not changed and cov==coverage,'protected mismatch '+repr(changed[:10]))
            if not err and result is not None:
                for name in files:
                    with (HERE/name).open('xb') as f:f.write((HERE/'t7_seed_1'/name).read_bytes())
        except BaseException as exc:
            err=(err+'; ' if err else '')+f'{type(exc).__name__}: {exc}';print('ERROR='+err,flush=True)
    print(f'PROTECTED={stable}/{total}',flush=True)
    print('VALIDATION_SCOPE='+('LOCAL_CONTEXT' if local else 'REAL_PC'),flush=True)
    passed=not err and done==2 and result is not None and stable==total
    r=result if passed else None
    def m(model,term):
        if r is None:return 'NA'
        x=r['models'][model]['effects'][term]['estimate'];return 'NA' if x is None else f'{x:.17g}'
    if r:
        g=r['gaps'];s=r['subsets'];itm=r['ITM']
        line=f"GAP_MED={g['median']:.17g} GAP_MAX={g['maximum']:.17g} GAP_GT75={g['gt7_5']}/41 N_G2={s['G2']['n']} D3_G2={fmt(s['G2']['contrasts']['W3 - E3'])} N_G7={s['G7']['n']} D3_G7={fmt(s['G7']['contrasts']['W3 - E3'])} SLOPE_ORDER={m('m1','rank')} SLOPE_DAYS={m('m2','days')} ITM_N={itm['n']} ITM_D3={fmt(itm['contrasts']['W3 - E3'])}"
    else:line='GAP_MED=NA GAP_MAX=NA GAP_GT75=NA/41 N_G2=NA D3_G2=NA N_G7=NA D3_G7=NA SLOPE_ORDER=NA SLOPE_DAYS=NA ITM_N=NA ITM_D3=NA'
    write_json(HERE/'r5b_validation.json',{'project_id':PROJECT,'order_id':ORDER,'scope':'LOCAL_CONTEXT' if local else 'REAL_PC','status':'PASS' if passed else 'FAIL','replay':replay,'T7_completed':done,'T7_bytes':'PASS' if passed else 'NOT_CERTIFIED','protected_stable':stable,'protected_total':total,'protected_coverage':coverage,'error':err})
    print(f"R5B={'PASS' if passed else 'FAIL'} REPLAY={replay} {line} T7={done}/2 PROTECTED={stable}/{total}",flush=True)
    return 0 if passed else 1


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',choices=('1','12345'));p.add_argument('--local-context',action='store_true');a=p.parse_args()
    print(f'PROJECT_ID={PROJECT} ORDER_ID={ORDER} ADDENDUM={ADDENDUM}',flush=True)
    try:
        if a.worker:worker(a.worker,a.local_context)
        else:sys.exit(run(a.local_context))
    except Exception:
        traceback.print_exc();sys.exit(1)
