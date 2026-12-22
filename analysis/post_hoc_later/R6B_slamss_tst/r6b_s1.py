import os, sys, csv, json, hashlib, re, traceback
from pathlib import Path
import numpy as np
PROJECT='NCHU_5090_A02'; ORDER=PROJECT+'-R6B-S1'
A='outputs/R6A_slamss/'; Q='outputs/Q3/S2/'
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def jr(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def tst(p,m): return .5*np.count_nonzero((p>0)&m)
def cf(y,p): return np.bincount(2*y.astype(int)+p.astype(int),minlength=4).reshape(2,2)
def metrics(a):
    n=int(a.sum()); acc=float(np.trace(a)/n); pe=float(a.sum(0)@a.sum(1))/n**2
    return dict(n_epochs=n,accuracy=acc,kappa=(acc-pe)/(1-pe),confusion=a.tolist(),sensitivity=float(a[1,1]/a[1].sum()),specificity=float(a[0,0]/a[0].sum()))
def replay(root,night_values=None):
    r=jr(root/'outputs/R4_posthoc_comparators/r4_result.json'); by={}
    for x in rows(root/(Q+'per_night_errors.csv')):
        need((x['model'],x['window_type'],x['label_source'])==('M2','watch_primary','expert_label'),'ROW_TYPE'); by.setdefault(x['participant_id'],[]).append(x)
    E={}; W={}
    for p,v in by.items():
        v.sort(key=lambda x:int(x['night_index'])); E[p]=np.array([float(x['TST_EEG_min']) for x in v]); W[p]=np.array([float(x['TST_watch_min']) if night_values is None else night_values[p,int(x['night_index'])] for x in v])
    fold={x['participant_id']:int(x['outer_fold']) for x in rows(root/'outputs/T02/split_manifest.csv') if x['outer_role']=='TEST'}
    people=rows(root/(Q+'per_person_errors.csv')); ids=[x['participant_id'] for x in people]; need(len(by)==47 and sum(map(len,E.values()))==237 and set(by)==set(fold) and ids==sorted(p for p in by if len(E[p])>=4) and len(ids)==41,'COHORT')
    ref=np.array([E[p][3:].mean() for p in ids]); w=np.array([W[p][:3].mean() for p in ids]); e=np.array([E[p][:3].mean() for p in ids]); c=np.array([np.mean([E[q][3:].mean() for q in ids if fold[q]!=fold[p]]) for p in ids]);
    for k,v in [('Ref',ref),('W3',w),('E3',e)]: need(np.max(abs(v-np.array([float(x[k]) for x in people])))<1e-6,'R4_STORED_'+k)
    rng=np.random.default_rng(20261121); idx=np.array([rng.integers(0,41,size=41) for _ in range(2000)]); ew=abs(w-ref); ee=abs(e-ref); ec=abs(c-ref); d=ew-ee
    need(np.max(abs(ew[idx].mean(1)-np.array([float(x['MAE_W3']) for x in rows(root/(Q+'bootstrap_draws_primary.csv'))])))<1e-6,'R4_DRAWS')
    actual=[float(x.mean()) for x in (ew,ee,ec,d)]; expected=[r['mae'][k]['MAE'] for k in ('W3','E3','NULL_target_mean')]+[r['contrasts']['W3 - E3']['diff']]; need(np.allclose(actual,expected,atol=1e-10,rtol=0) and np.allclose(actual,[53.1758,58.5620,44.5883,-5.3862],atol=5e-5,rtol=0),'R4_REPLAY'); ci=np.percentile(d[idx].mean(1),[2.5,97.5]); need(np.allclose(ci,[r['contrasts']['W3 - E3'][k] for k in ('lo','hi')],atol=1e-10,rtol=0),'R4_CI'); return actual,ci.tolist(),fold,by
def groups(rel):
    parts=rel.lower().split('/'); g=set()
    for x in parts:
        if x.startswith('r1_revision'): g.add('R1_revision')
        if x.startswith('t0'): g.add('T0*')
        for y in ('Q3','P2','R4','R5A','R5B','R5C','R5D','R5E','R6A'):
            if re.match('^'+y.lower()+r'($|[_-])',x): g.add(y)
        if re.match(r'^review_v[1-7](?!\d)',x): g.add('review')
        if x in ('release','releases','releases_context'): g.add('release')
    if parts[0]=='plan' and any(x.startswith('protocol_a02_v') for x in parts[1:]): g.add('protocol')
    if 'manuscript' in parts and any(re.match(r'^sleepmed_v(?:1[01]|[1-9])(?!\d)',x) for x in parts): g.add('manuscript')
    if parts[0] in ('src','configs') or rel=='logs/DEVIATION_LOG.md': g.add('source_config')
    return g
def snapshot(root):
    out={}; cov={}
    for base,ds,fs in os.walk(root,followlinks=False):
        b=Path(base); ds[:]=sorted(x for x in ds if not x.startswith('.') and x!='__pycache__')
        for f in ds:
            p=b/f; need(not(p.is_symlink() and groups(p.relative_to(root).as_posix())),'PROTECTED_SYMLINK_DIR')
        for f in sorted(fs):
            p=b/f; rel=p.relative_to(root).as_posix(); g=groups(rel)
            if g:
                need(p.is_file() and not p.is_symlink(),'PROTECTED_UNSAFE '+rel); out[rel]=sha(p)
                for k in g: cov[k]=cov.get(k,0)+1
    need(all(cov.get(k,0)>0 for k in ('R1_revision','T0*','Q3','P2','R4','protocol','manuscript','release','review')),'PROTECTED_SCOPE_INCOMPLETE '+str(cov)); return out,cov
def run(root):
    need(root.name==PROJECT,'ROOT'); dest=root/'outputs/R6B_slamss_tst/S1'; need(not dest.exists(),'OUTPUT_EXISTS'); manifest=jr(Path(__file__).with_name('context_hashes.json'))
    a=jr(root/(A+'r6a_result.json')); need(a['gate']==a['GATE']=='PASS' and a['project']==PROJECT,'R6A_GATE'); before,cov=snapshot(root); hashes={}
    def verify(rel,h):
        p=root/rel; need(p.is_file() and sha(p)==h,'HASH '+rel); hashes[rel]=h; return p
    for rel,h in manifest.items(): verify(rel,h)
    actual,ci,fold,by=replay(root); expected={(p,int(x['night_index'])):float(x['TST_watch_min']) for p,v in by.items() for x in v}; seen={v:set() for v in ('WIN','LAB')}; replayed={}; cm=np.zeros((2,2),np.int64); mm=cm.copy(); count=0
    ck=jr(root/(A+'m2_export/check.json'))
    for k in range(5):
        ids={p for p in fold if fold[p]==k}; keys={key for key in expected if key[0] in ids}; f=ck['folds'][str(k)]; mp=verify(A+'m2_export/'+f['npz'],f['npz_sha256']); verify(f['source'],f['source_sha256'])
        with np.load(mp,allow_pickle=False) as z: m={n:z[n] for n in z.files}
        need(set(m['participant_id'])==ids and np.isin(m['pred_sleep'],[0,1]).all(),'M2_FOLD');
        for v in ('WIN','LAB'):
            rel=A+f'predictions/{v}/fold{k}'; p=verify(rel+'.npz',jr(root/(rel+'.json'))['sha256'])
            with np.load(p,allow_pickle=False) as z: d={n:z[n] for n in z.files}
            n=len(d['participant_id']); need(all(len(x)==n for x in d.values()) and d['probabilities'].shape==(n,4) and np.isfinite(d['probabilities']).all(),'SCHEMA'); need(set(d['participant_id'])==ids,'OUTER_FOLD'); got=set(zip(d['participant_id'].tolist(),d['night_index'].tolist())); need(got==keys and not seen[v]&got,'NIGHT_COVERAGE'); seen[v]|=got; count+=1
            for pid,night in sorted(got):
                ix=np.flatnonzero((d['participant_id']==pid)&(d['night_index']==night)); ix=ix[np.argsort(d['epoch_index'][ix])]; need(np.array_equal(d['epoch_index'][ix],np.arange(len(ix))),'EPOCH_INDEX'); t=d['epoch_utc'][ix]; need(np.isfinite(t).all() and np.all(np.diff(t)>0),'TIME_GRID'); mask=d['label_mask'][ix].astype(bool); tm=d['tst_count_mask'][ix].astype(bool); need(np.array_equal(tm,~d['native_inside'][ix].astype(bool)|mask),'TST_MASK'); need(np.isin(d['label'][ix][mask],range(4)).all(),'LABEL')
                if v=='WIN':
                    j=np.flatnonzero((m['participant_id']==pid)&(m['night_index']==night)&(m['window_type']=='watch_primary')); j=j[np.argsort(m['epoch_utc'][j])]; need(len(j)==len(ix) and np.allclose(m['epoch_utc'][j],t,atol=1e-6,rtol=0),'WIN_GRID'); pred=m['pred_sleep'][j]; val=tst(pred,tm); need(abs(val-expected[pid,night])<=1e-6,'M2_TST_REPLAY'); replayed[pid,night]=val; y=d['label'][ix][mask]>0; cm+=cf(y,d['probabilities'][ix][mask].argmax(1)>0); mm+=cf(y,pred[mask])
            print(f'FOLD={k} VARIANT={v} INPUT_PASS',flush=True)
    need(count==10 and all(s==set(expected) for s in seen.values()) and set(replayed)==set(expected),'COVERAGE'); result={}
    for name,mat in [('all_common',cm),('all_m2',mm)]:
        got=metrics(mat); want=a['aggregate']['WIN'][name]; need(got['confusion']==want['confusion'] and all(abs(got[k]-want[k])<=1e-9 for k in got if k!='confusion'),'EPOCH_AGREE '+name); result[name]=got
    need(tst(np.array([1,1,1,0,2]),np.array([1,1,0,1,1],bool))==1.5,'SYNTH_A'); replay(root,replayed); after,_=snapshot(root); need(before==after,'PROTECTED_CHANGED'); line=f'R6B_S1=PASS INPUTS=10/10 M2_TST=237/237 R4_REPLAY=4/4 EPOCH_AGREE=PASS SYNTH=2/2 PROTECTED={len(before)}/{len(before)}'; dest.mkdir(parents=True,exist_ok=False)
    payload=dict(project=PROJECT,order=ORDER,status='PASS',R4_replay=actual,R4_CI=ci,epoch_agreement=result,protected_sha256=before,input_sha256=hashes,final_line=line,DECISIONS_TAKEN=['Read sealed NPZ on PC; no torch. Synthetic B uses actual replayed M2 nightly TST with R4 draws. Full protected R6A scope included.'],training_seed='SINGLE_TRAINING_SEED')
    with (dest/'s1_result.json').open('x',encoding='utf-8') as f: json.dump(payload,f,sort_keys=True,indent=2)
    with (dest/'input_sha256.txt').open('x',encoding='utf-8') as f: f.writelines(f'{h}  {p}\n' for p,h in sorted(hashes.items()))
    with (dest/'s1_summary.md').open('x',encoding='utf-8') as f: f.write(f'PROJECT={PROJECT}\nORDER={ORDER}\n{line}\nR4={actual}\nCI={ci}\nSINGLE_TRAINING_SEED\n')
    print(line,flush=True)
if __name__=='__main__':
    try:
        if len(sys.argv)==3 and sys.argv[1]=='--local-check':
            need(tst(np.array([1,1,1,0,2]),np.array([1,1,0,1,1],bool))==1.5,'SYNTH_A'); print('LOCAL_R4',replay(Path(sys.argv[2]))[:2]); print('LOCAL_CHECK_PASS')
        else:
            root=Path.cwd().resolve(); need(Path(sys.executable).resolve()==(root/'.venv_t02/Scripts/python.exe').resolve(),'INTERPRETER'); need(sys.dont_write_bytecode and all(os.environ.get(k)=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')),'ENV'); run(root)
    except Exception:
        traceback.print_exc(); print('R6B_S1=FAIL',flush=True); sys.exit(1)
