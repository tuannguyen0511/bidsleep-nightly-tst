"""NCHU_5090_A02 / NCHU_5090_A02-R5A. Read-only R4 replay and exploratory information test."""
import argparse
import ast
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import traceback

PROJECT = 'NCHU_5090_A02'
ORDER = 'NCHU_5090_A02-R5A'
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SEED, NBOOT, TOL = 20261121, 2000, 1e-6
LABEL = 'EXPLORATORY_POST_HOC_AFTER_EXTERNAL_REVIEW'
REFERENCE_NOTE = 'NULL_target_mean was selected as the reference after R4 was seen; NULL_allnights_mean is reported alongside it.'
HOLM_NOTE = 'DESCRIPTIVE; unadjusted percentile CIs; family 1 = 15 R4 contrasts, family 2 = five main-cohort B2 contrasts. B5 repeats B2-B4, not C.'
T7_NOTE = 'Both complete worker runs use -I -B with requested PYTHONHASHSEED environment values. CPython -I ignores PYTHONHASHSEED; byte equality is tested, but effective fixed hash seeds 1 and 12345 cannot be certified under the required isolation.'
EXPECTED = {
 'outputs/Q3/S2/bootstrap_draws_primary.csv': '228293354f9bc8641e0d5e4ecbbeee65b60a653e157708a3dc26cd619cc1df6c',
 'outputs/Q3/S2/per_night_errors.csv': '68b3d126959ac44ffd7aa352bd57d55b8db7df0e4d5d4804b5e282bb59d3a2d8',
 'outputs/Q3/S2/per_person_errors.csv': '398e20a0bca3d2012328eb93e2160f554944be1ff92edac1167d3fbb62fad697',
 'outputs/R4_posthoc_comparators/r4.py': 'f6aae6900c1dd6cdd54143059ff64e47a564f3557c05a35682e49f914fe83fb6',
 'outputs/R4_posthoc_comparators/r4_result.json': 'ed7c0bac061c85325b77aeb86713aef8794b94c4bd98a377b62a072cc78b9b57',
 'outputs/T02/split_manifest.csv': '8a7310d61d950c89fdafe7b14cf781d39836ba62ee65319b6806208857d86ecd',
 'plan/task_orders/NCHU_5090_A02-R5A_INFORMATION_TEST_HOLM.md': '38b2eed2e0931399f5a0f91bb14cddbaa04903efc05268b5bf95b0b1776dbe0b',
}
R4_CODE = 'outputs/R4_posthoc_comparators/r4.py'
R4_JSON = 'outputs/R4_posthoc_comparators/r4_result.json'
PROTECTED_GROUPS = ('R1_revision','T0*','Q3','P2','R4','plan/PROTOCOL_A02_v*','manuscript/SleepMed_v1..v9','review_v1..v7','release')
METRICS = ('W3','E3','NULL_target_mean','W3_shrunk','E3_shrunk','W3_calibrated','E3_calibrated')
NEW_PAIRS = (('W3_calibrated','NULL_target_mean'),('E3_calibrated','NULL_target_mean'),('W3_calibrated','W3'),('E3_calibrated','E3'),('W3_calibrated','E3_calibrated'))
THREADS = ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')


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


def preflight(local):
    require(sys.flags.isolated and sys.dont_write_bytecode, 'requires Python -I -B')
    require(HERE.name == 'R5A_information_test' and HERE.parent.name == 'outputs', 'unexpected output location')
    require(local or ROOT.name == PROJECT, 'PROJECT_ID mismatch: ' + str(ROOT))
    if not local:
        require(Path(sys.executable).resolve() == (ROOT / '.venv_t02/Scripts/python.exe').resolve(), 'wrong Python executable')
    for key in THREADS:
        require(os.environ.get(key) == '1', 'environment variable not 1: ' + key)
    found = {}
    for rel, want in EXPECTED.items():
        p = ROOT / rel
        # The standalone order is also included in the context; if absent on PC,
        # the six scientific inputs remain mandatory. Never install a protected plan file.
        if rel.startswith('plan/task_orders/') and not p.exists():
            print('PREFLIGHT_ORDER_FILE=ABSENT_ON_PC; package carries pinned order identity', flush=True)
            continue
        require(p.is_file(), 'missing input: ' + rel)
        got = sha(p)
        require(got == want, f'input SHA mismatch: {rel}; expected={want}; actual={got}')
        found[rel] = got
    print(f'PREFLIGHT=PASS PROJECT_ID={PROJECT} ORDER_ID={ORDER} INPUT_SHA={len(found)}/{len(found)} PYTHON={sys.version.split()[0]} NUMPY={np.__version__}', flush=True)
    return found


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


def replay(input_hashes):
    source = (ROOT / R4_CODE).read_bytes()
    require(hashlib.sha256(source).hexdigest() == input_hashes[R4_CODE], 'R4 source changed before replay')
    tree = ast.parse(source, filename=R4_CODE)
    # Execute the exact original computation through assignment of result.
    # The pinned source contains no writes before the following with/open block.
    stops = [i for i, node in enumerate(tree.body) if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'result' for t in node.targets)]
    require(len(stops) == 1 and isinstance(tree.body[stops[0]+1], ast.With), 'R4 replay source boundary changed')
    tree.body = tree.body[:stops[0]+1]
    ns = {'__file__': str(ROOT / R4_CODE), '__name__': '__r4_readonly_replay__'}
    exec(compile(tree, str(ROOT / R4_CODE), 'exec'), ns)
    expected = json.loads((ROOT / R4_JSON).read_text(encoding='utf-8'))
    for key in ('mae','contrasts','night_order','more_target_nights'):
        diff = first_diff(ns['result'][key], expected[key], key)
        require(diff is None, 'REPLAY_FIRST_DIFFERENCE=' + str(diff))
    for key in ('seed','bootstrap_replicates','n_participants','training_quantities_by_fold'):
        actual = json.loads(json.dumps(ns['result'][key]))
        diff = first_diff(actual, expected[key], key)
        require(diff is None, 'REPLAY_FIRST_DIFFERENCE=' + str(diff))
    require(ns['inputs'] == expected['input_sha256'], 'REPLAY_FIRST_DIFFERENCE=input_sha256')
    require(ns['SEED'] == SEED and ns['NBOOT'] == NBOOT and ns['IDX'].shape == (2000,41), 'replay bootstrap shape/seed')
    print('REPLAY=PASS SECTIONS=4/4 PRIMARY_DRAWS=PASS TOL=1e-6', flush=True)
    return ns


def draws(n):
    rng = np.random.default_rng(SEED)
    return np.array([rng.integers(0,n,size=n) for _ in range(NBOOT)])


def ols(x,y):
    xc = x - x.mean()
    denom = np.dot(xc,xc)
    require(len(x) >= 2 and denom > 0, 'OLS training predictor is constant or insufficient')
    b = np.dot(xc,y-y.mean()) / denom
    a = y.mean() - b*x.mean()
    return float(a), float(b)


def fit_oof(x,y,fold):
    require(np.isfinite(x).all() and np.isfinite(y).all(), 'nonfinite OLS input')
    pred, null = np.full(len(x), np.nan), np.full(len(x), np.nan)
    coefficients = {}
    for k in sorted(set(fold.tolist())):
        test = fold == k
        tr = ~test
        a,b = ols(x[tr],y[tr])
        pred[test] = a+b*x[test]
        null[test] = y[tr].mean()
        coefficients[str(k)] = {'a':a,'b':b,'n_train':int(tr.sum()),'n_test':int(test.sum())}
    require(np.isfinite(pred).all() and np.isfinite(null).all(), 'incomplete OOF predictions')
    return pred, null, coefficients


def stat(point, samples, count_undefined=False):
    samples = np.asarray(samples,float)
    finite = samples[np.isfinite(samples)]
    require(len(samples) == NBOOT, 'wrong bootstrap sample count')
    lo,hi = np.percentile(finite,[2.5,97.5]) if len(finite) else (None,None)
    result = {'estimate':float(point) if np.isfinite(point) else None,
              'lo':float(lo) if lo is not None else None,'hi':float(hi) if hi is not None else None}
    if count_undefined:
        result['undefined_draws'] = int(NBOOT-len(finite))
    else:
        require(len(finite) == NBOOT and result['estimate'] is not None, 'nonfinite bootstrap metric')
    return result


def abs_stats(e,idx):
    return stat(e.mean(), e[idx].mean(axis=1)), stat(np.median(e), np.median(e[idx],axis=1))


def r2(pred,ref,null,idx):
    num,den = (pred-ref)**2,(null-ref)**2
    dn = den[idx].sum(axis=1)
    sample = np.full(NBOOT,np.nan)
    valid = dn>0
    sample[valid] = 1-num[idx].sum(axis=1)[valid]/dn[valid]
    point = 1-num.sum()/den.sum() if den.sum()>0 else np.nan
    return stat(point,sample,True)


def ranks(a):
    # Average ranks within each row, including ties introduced by bootstrap draws.
    return 1 + (a[:,:,None] > a[:,None,:]).sum(axis=2) + 0.5*((a[:,:,None] == a[:,None,:]).sum(axis=2)-1)


def pearson_rows(x,y):
    x,y = x-x.mean(axis=1,keepdims=True), y-y.mean(axis=1,keepdims=True)
    den = np.sqrt((x*x).sum(axis=1)*(y*y).sum(axis=1))
    # Exact constant rows must remain undefined even if floating mean rounds.
    out = np.full(len(x),np.nan)
    valid = (den>0) & (np.ptp(x,axis=1)>0) & (np.ptp(y,axis=1)>0)
    out[valid] = np.clip((x*y).sum(axis=1)[valid]/den[valid],-1,1)
    return out


def corr(x,y,idx,method):
    a,b = np.vstack((x[None,:],x[idx])),np.vstack((y[None,:],y[idx]))
    if method == 'Spearman': a,b = ranks(a),ranks(b)
    val = pearson_rows(a,b)
    return stat(val[0],val[1:],True)


def p_boot(samples):
    require(len(samples)==NBOOT and np.isfinite(samples).all(), 'invalid p bootstrap draws')
    return min(1.0,2*(min(int((samples<=0).sum()),int((samples>=0).sum()))+1)/(NBOOT+1))


def holm(p):
    require(all(0<=v<=1 for v in p), 'invalid p value')
    order = sorted(range(len(p)),key=lambda i:(p[i],i))
    result,prev = [0.0]*len(p),0.0
    for j,i in enumerate(order):
        prev = max(prev,min(1.0,(len(p)-j)*p[i]))
        result[i] = prev
    return result


def synthetic():
    x = np.arange(30,dtype=float)
    f = np.arange(30)%5
    y = 2*x+3
    pred,null,c = fit_oof(x,y,f)
    require(all(abs(z['a']-3)<1e-12 and abs(z['b']-2)<1e-12 for z in c.values()), 'synthetic A coefficients')
    require(np.allclose(pred,y,rtol=0,atol=1e-12) and abs(r2(pred,y,null,draws(len(x)))['estimate']-1)<1e-12, 'synthetic A R2')
    rng = np.random.default_rng(20261121)
    x,y = rng.normal(size=100),rng.normal(size=100)
    pred,null,_ = fit_oof(x,y,np.arange(100)%5)
    ix = draws(len(x))
    for method in ('Pearson','Spearman'):
        v = corr(x,y,ix,method)
        require(v['lo']<=0<=v['hi'], 'synthetic B '+method)
    require(r2(pred,y,null,ix)['estimate']<=0, 'synthetic B R2')
    require(np.allclose(holm([.01,.04,.03]),[.03,.06,.06],rtol=0,atol=1e-15), 'synthetic C Holm')
    require(p_boot(np.tile([-1.,1.],1000))==1, 'synthetic D symmetric')
    require(p_boot(np.ones(NBOOT))==2/(NBOOT+1), 'synthetic D one-sided edge')
    require(np.array_equal(ranks(np.array([[3.,1.,1.,2.]])),[[4.,1.5,1.5,3.]]), 'synthetic tie ranks')
    require(corr(np.ones(5),np.arange(5),draws(5),'Pearson')['undefined_draws']==NBOOT, 'synthetic undefined correlation')
    require(first_diff({'x':1.0},{'x':1.00001},'test') is not None, 'synthetic replay mismatch gate')
    print('SYNTHETIC=PASS REQUIRED=4/4 ADDITIONAL_EDGE_CHECKS=4/4', flush=True)


def paired(errors,pairs,idx):
    out,samples = {},{}
    for a,b in pairs:
        key = f'{a} - {b}'
        d = errors[a]-errors[b]
        samples[key] = d[idx].mean(axis=1)
        out[key] = stat(d.mean(),samples[key])
    return out,samples


def family(contrasts,samples):
    keys = list(contrasts)
    p = [p_boot(samples[k]) for k in keys]
    h = holm(p)
    return {k:{**contrasts[k],'p_raw':p[i],'p_holm':h[i],'holm_reject_0_05':h[i]<=.05} for i,k in enumerate(keys)}


def calculate(ns, hashes):
    ids,ref = ns['ids'],ns['ref']
    fold = np.array([ns['fold'][p] for p in ids])
    require(set(fold)==set(range(5)), 'unexpected fold set')
    pred = dict(ns['pred'])
    coefficients = {}
    for name,x in [('W3',ns['w3']),('E3',ns['e3'])]:
        p,n,c = fit_oof(x,ref,fold)
        require(np.max(np.abs(n-pred['NULL_target_mean']))<TOL, 'calibration null differs from R4')
        pred[name+'_calibrated'] = p
        coefficients[name+'_calibrated'] = c
    idx = ns['IDX']
    sel6 = np.array([i for i,p in enumerate(ids) if len(ns['E'][p])>=6],dtype=int)
    require(len(sel6)==ns['subsets']['target_nights_ge3']['n']==21, 'six-night cohort mismatch')
    ix6 = ns['draws'](len(sel6))
    scopes = [('main_41',np.arange(len(ids)),idx),('ge6_eligible_nights',sel6,ix6)]
    cohorts = {}
    main_contrasts = main_samples = None
    for label,sel,ix in scopes:
        r = ref[sel]
        p = {k:v[sel] for k,v in pred.items()}
        errors = {k:np.abs(v-r) for k,v in p.items()}
        metrics = {}
        for k in METRICS:
            m,med = abs_stats(errors[k],ix)
            metrics[k] = {'n':len(sel),'MAE':m,'median_absolute_error':med}
        # Reference comparator requested alongside target mean; no extra median endpoint.
        metrics['NULL_allnights_mean'] = {'n':len(sel),'MAE':stat(errors['NULL_allnights_mean'].mean(),errors['NULL_allnights_mean'][ix].mean(axis=1))}
        contrasts,samples = paired(errors,NEW_PAIRS,ix)
        if label=='main_41': main_contrasts,main_samples = contrasts,samples
        correlations = {}
        for key,x,y in [('W3-Ref',p['W3'],r),('E3-Ref',p['E3'],r),('W3-E3',p['W3'],p['E3'])]:
            correlations[key] = {method:corr(x,y,ix,method) for method in ('Pearson','Spearman')}
        cohorts[label] = {'n':len(sel),'metrics':metrics,'contrasts':contrasts,
                          'r2_against_NULL_target_mean':{k:r2(p[k],r,p['NULL_target_mean'],ix) for k in ('W3_calibrated','E3_calibrated')},
                          'correlations':correlations}
    r4_contrasts,r4_samples = paired(ns['err'],ns['pairs'],idx)
    require(len(r4_contrasts)==15 and len(main_contrasts)==5,'Holm family sizes')
    return {'project_id':PROJECT,'order_id':ORDER,'classification':LABEL,'review_date':'2026-12-07',
            'seed':SEED,'bootstrap_replicates':NBOOT,'replay':'PASS','replay_tolerance':TOL,
            'numpy':np.__version__,'input_sha256':hashes,'reference_note':REFERENCE_NOTE,'holm_note':HOLM_NOTE,
            'replay_sections':['mae','contrasts','night_order','more_target_nights'],'t7_isolation_note':T7_NOTE,
            'coefficients_by_fold':coefficients,'cohorts':cohorts,
            'multiplicity':{'label':'DESCRIPTIVE','family1_R4_main':family(r4_contrasts,r4_samples),'family2_B2_main':family(main_contrasts,main_samples)}}


def table_rows(result):
    out=[]
    def add(section,cohort,metric,name,n,values,**extra):
        out.append({'section':section,'cohort':cohort,'metric':metric,'name':name,'n':n,**values,**extra})
    for predictor,fs in result['coefficients_by_fold'].items():
        for fold,v in fs.items():
            for coef in ('a','b'):
                add('B1','main_41','OLS_'+coef,predictor,v['n_train'],{'estimate':v[coef]},fold=fold,n_test=v['n_test'])
    for cohort,c in result['cohorts'].items():
        for name,m in c['metrics'].items():
            add('B2/D' if name in METRICS else 'C_reference',cohort,'MAE_min',name,c['n'],m['MAE'])
            if 'median_absolute_error' in m: add('D',cohort,'median_absolute_error_min',name,c['n'],m['median_absolute_error'])
        for name,v in c['contrasts'].items(): add('B2',cohort,'paired_MAE_difference_min',name,c['n'],v)
        for name,v in c['r2_against_NULL_target_mean'].items(): add('B3',cohort,'R2',name,c['n'],v)
        for name,methods in c['correlations'].items():
            for method,v in methods.items(): add('B4',cohort,method,name,c['n'],v)
    for f in ('family1_R4_main','family2_B2_main'):
        for name,v in result['multiplicity'][f].items(): add('C_DESCRIPTIVE','main_41','paired_MAE_difference_min',name,41,v,family=f)
    return out


def write_outputs(dest,result):
    write_json(dest/'r5a_result.json',result)
    rows = table_rows(result)
    fields = ['section','cohort','metric','name','n','estimate','lo','hi','undefined_draws','fold','n_test','family','p_raw','p_holm','holm_reject_0_05']
    with (dest/'r5a_tables.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n'); w.writeheader(); w.writerows(rows)
    summary = [f'# {PROJECT} | {ORDER}',LABEL,REFERENCE_NOTE,HOLM_NOTE,'REPLAY=PASS','', '| '+' | '.join(fields)+' |','|'+'|'.join(['---']*len(fields))+'|']
    for row in rows:
        summary.append('| '+' | '.join(str(row.get(k,'')) if row.get(k) is not None else 'NA' for k in fields)+' |')
    write_text(dest/'r5a_summary.md','\n'.join(summary)+'\n')
    write_text(dest/'input_sha256.txt',''.join(f'{h}  {rel}\n' for rel,h in sorted(result['input_sha256'].items())))


def worker(seed,local):
    require(os.environ.get('PYTHONHASHSEED')==seed,'requested seed environment mismatch')
    require(sys.flags.ignore_environment,'isolated environment flag missing')
    print(f'T7_REQUESTED_SEED={seed} HASH_PROBE={hash(ORDER)} EFFECTIVE_FIXED_SEED=NOT_CERTIFIED',flush=True)
    synthetic()
    hashes = preflight(local)
    ns = replay(hashes)
    result = calculate(ns,hashes)
    for rel,expected in hashes.items(): require(sha(ROOT/rel)==expected,'input changed during worker: '+rel)
    dest=HERE/('t7_seed_'+seed)
    dest.mkdir(exist_ok=False)
    write_outputs(dest,result)
    print('WORKER=PASS SEED_ENV='+seed,flush=True)


def fmt(v):
    return f"{v['estimate']:.17g}[{v['lo']:.17g};{v['hi']:.17g}]"


def run(local):
    require(sys.flags.isolated and sys.dont_write_bytecode, 'requires Python -I -B')
    require(local or ROOT.name == PROJECT, 'PROJECT_ID mismatch')
    before,coverage = snapshot()
    write_json(HERE/'protected_before.json',{'sha256':before,'coverage':coverage})
    print('PROTECTED_BEFORE='+str(len(before))+' COVERAGE='+json.dumps(coverage,sort_keys=True),flush=True)
    missing=[k for k,v in coverage.items() if not v]
    print('PROTECTED_SCOPE_ABSENT='+(','.join(missing) if missing else 'NONE'),flush=True)
    replay_status='NOT_RUN'; t7=0; err=None; result=None; probes=[]
    try:
        preflight(local)
        # All scientific work, including R4 replay, runs independently in both workers.
        for seed in ('1','12345'):
            env=os.environ.copy(); env.update({k:'1' for k in THREADS}); env['PYTHONHASHSEED']=seed
            cmd=[sys.executable,'-I','-B',str(Path(__file__).resolve()),'--worker',seed]+(['--local-context'] if local else [])
            proc=subprocess.run(cmd,env=env,cwd=ROOT,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
            print(proc.stdout,end='',flush=True)
            write_text(HERE/f't7_seed_{seed}.log',proc.stdout)
            if 'REPLAY=PASS ' in proc.stdout: replay_status='PASS'
            elif 'REPLAY_FIRST_DIFFERENCE' in proc.stdout or 'CHECK_FAILED' in proc.stdout: replay_status='FAIL'
            require(proc.returncode==0,f'worker {seed} returned {proc.returncode}')
            matches=re.findall(r'HASH_PROBE=(-?\d+)',proc.stdout)
            require(len(matches)==1,'missing/ambiguous worker hash probe')
            probes.append(int(matches[0]))
        files = ['r5a_result.json','r5a_tables.csv','r5a_summary.md','input_sha256.txt']
        for name in files:
            a,b=HERE/'t7_seed_1'/name,HERE/'t7_seed_12345'/name
            require(a.read_bytes()==b.read_bytes(),'T7 byte mismatch: '+name)
        require(len(set(probes))==2,'isolated worker hash probes did not differ')
        t7=2
        print('T7_HASH_PROBES_DISTINCT=PASS FIXED_SEEDS_CERTIFIED=NO',flush=True)
        print('T7_BYTES=PASS JSON_SHA256='+sha(HERE/'t7_seed_1/r5a_result.json'),flush=True)
        print('T7_LIMITATION='+T7_NOTE,flush=True)
        result=json.loads((HERE/'t7_seed_1/r5a_result.json').read_text(encoding='utf-8'))
    except BaseException as exc:
        err=f'{type(exc).__name__}: {exc}'
        print('ERROR='+err,flush=True)
    finally:
        after,cov_after=snapshot()
        write_json(HERE/'protected_after.json',{'sha256':after,'coverage':cov_after})
        keys=set(before)|set(after)
        changed=sorted(k for k in keys if before.get(k)!=after.get(k))
        stable=len(keys)-len(changed)
        if changed or coverage!=cov_after: err=(err+'; ' if err else '')+'protected files changed: '+repr(changed[:10])
        if not err and result is not None:
            try:
                for name in files:
                    require(not (HERE/name).exists(),'final output already exists: '+name)
                for name in files:
                    with (HERE/name).open('xb') as f: f.write((HERE/'t7_seed_1'/name).read_bytes())
            except Exception as exc:
                err='final output publication failed: '+str(exc)
        audit={'project_id':PROJECT,'order_id':ORDER,'validation_scope':'LOCAL_CONTEXT' if local else 'REAL_PC',
               'protected_stable':stable,'protected_total':len(keys),'protected_changed':changed,'coverage_before':coverage,'coverage_after':cov_after,
               't7_byte_identical_runs':t7,'t7_hash_probes':probes,'t7_requested_seeds':[1,12345],'t7_effective_fixed_seeds_certified':False,'t7_note':T7_NOTE,
               'error':err,'replay':replay_status}
        write_json(HERE/'r5a_validation.json',audit)
        print('PROTECTED='+f'{stable}/{len(keys)}',flush=True)
        print('VALIDATION_SCOPE='+audit['validation_scope'],flush=True)
        if err or result is None:
            print(f'R5A=FAIL REPLAY={replay_status if replay_status in ("PASS","FAIL") else "FAIL"} W3CAL_MAE=NA E3CAL_MAE=NA NULL_MAE=NA W3CAL_R2=NA E3CAL_R2=NA R_W3REF=NA R_E3REF=NA N6=NA HOLM_SIG_FAMILY1=NA/15 T7={t7}/2 PROTECTED={stable}/{len(keys)}',flush=True)
            return 1
        c=result['cohorts']['main_41']; m=c['metrics']; r=c['r2_against_NULL_target_mean']; co=c['correlations']; n6=result['cohorts']['ge6_eligible_nights']['n']
        sig=sum(v['holm_reject_0_05'] for v in result['multiplicity']['family1_R4_main'].values())
        print(f"R5A=PASS REPLAY=PASS W3CAL_MAE={fmt(m['W3_calibrated']['MAE'])} E3CAL_MAE={fmt(m['E3_calibrated']['MAE'])} NULL_MAE={m['NULL_target_mean']['MAE']['estimate']:.17g} W3CAL_R2={fmt(r['W3_calibrated'])} E3CAL_R2={fmt(r['E3_calibrated'])} R_W3REF={fmt(co['W3-Ref']['Pearson'])} R_E3REF={fmt(co['E3-Ref']['Pearson'])} N6={n6} HOLM_SIG_FAMILY1={sig}/15 T7={t7}/2 PROTECTED={stable}/{len(keys)}",flush=True)
        return 0


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',choices=['1','12345'])
    parser.add_argument('--local-context',action='store_true')
    args=parser.parse_args()
    print(f'PROJECT_ID={PROJECT} ORDER_ID={ORDER}',flush=True)
    try:
        import numpy as np
        if args.worker: worker(args.worker,args.local_context)
        else: sys.exit(run(args.local_context))
    except Exception:
        traceback.print_exc()
        if not args.worker:
            print('R5A=FAIL REPLAY=FAIL W3CAL_MAE=NA E3CAL_MAE=NA NULL_MAE=NA W3CAL_R2=NA E3CAL_R2=NA R_W3REF=NA R_E3REF=NA N6=NA HOLM_SIG_FAMILY1=NA/15 T7=0/2 PROTECTED=NA/NA',flush=True)
        sys.exit(1)
