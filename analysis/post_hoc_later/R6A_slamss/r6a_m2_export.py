"""PROJECT=NCHU_5090_A02 ORDER=NCHU_5090_A02-R6A ADDENDUM=R6A-ADD2.
Lossless M2 transfer, no pickle, no training, writes confined to m2_export.
"""
import hashlib, json, os, sys, re
from pathlib import Path
import numpy as np
import pandas as pd
PROJECT='NCHU_5090_A02'; ORDER=PROJECT+'-R6A'; ADDENDUM=ORDER+'-ADD2'
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]; BASE='outputs/R6A_slamss'
COLS=('participant_id','night_index','epoch_utc','window_type','p_sleep','pred_sleep')
PIN='94dee4c2e858a7c31cb3e90a3787d02d49616276f38ae07c2090edee824fac7f'
PIN_SEAL='d9d71dbd2738aeb3f02e17216f5ffa29b3b9827bd0e4191e9eb4a47c4065212b'
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    need(p.is_file() and not p.is_symlink(),'MISSING_OR_UNSAFE '+str(p))
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(4194304),b''): h.update(b)
    return h.hexdigest()
def check(p,h):
    got=sha(p); need(got==h,'SHA_MISMATCH '+str(p)); return got
def jr(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def put(p,obj):
    with p.open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def sources(root):
    b=root/'outputs/Q3/S2'; mf=b/'prediction_manifest.csv'; seal=b/'prediction_manifest.sha256'
    check(mf,PIN); check(seal,PIN_SEAL); need(seal.read_text(encoding='utf-8-sig').strip()==PIN,'M2_MANIFEST_SEAL')
    a=pd.read_csv(mf,keep_default_na=False); a=a[a.model=='M2']; need(len(a)==5 and set(a.outer_fold)==set(range(5)),'M2_MANIFEST_FOLDS')
    rows={}
    for r in a.itertuples(index=False):
        k=int(r.outer_fold); rel=f'predictions/pred_M2_fold{k}.parquet'; need(r.path==rel,'M2_PATH'); p=b/rel; check(p,r.sha256); rows[k]=(p,r.sha256,int(r.rows))
    return rows

def arrays(df):
    need(len(df)>0 and set(df)==set(COLS),'M2_SCHEMA'); out={}
    for k in COLS:
        a=df[k].to_numpy(); need(a.ndim==1 and not df[k].isna().any(),'M2_NULL_OR_SHAPE '+k)
        if k in ('participant_id','window_type'):
            need(all(isinstance(v,str) for v in a),'M2_STRING '+k); a=np.asarray(a,dtype=str)
        else:
            need(a.dtype.kind in 'iufb' and np.isfinite(a).all(),'M2_NUMERIC '+k)
        need(np.array_equal(a,df[k].to_numpy()),'M2_CONVERSION '+k); out[k]=a
    need(np.isin(out['pred_sleep'],[0,1]).all(),'M2_CLASS'); need(np.isin(out['window_type'],['watch_primary','dreem_sensitivity']).all(),'M2_WINDOW_TYPE')
    return out

def describe(a):
    need(set(a)==set(COLS) and all(x.ndim==1 and len(x)==len(a['epoch_utc']) for x in a.values()),'M2_NPZ_SCHEMA')
    d=pd.DataFrame(a); nights=[]
    for (pid,night,v),g in d.groupby(['participant_id','night_index','window_type'],sort=True):
        t=g.epoch_utc.to_numpy(); need(len(np.unique(t))==len(t),'M2_DUPLICATE_EPOCH'); nights.append({'participant_id':str(pid),'night_index':int(night),'window_type':str(v),'rows':len(g),'epoch_utc_min':float(t.min()),'epoch_utc_max':float(t.max()),'pred_sleep_count':int((g.pred_sleep==1).sum())})
    return {'rows':len(d),'columns':list(COLS),'participant_ids':sorted(set(a['participant_id'].tolist())),'nights':nights,'labels':'NOT_PRESENT_IN_ACCEPTED_PARQUET; reference labels supplied by unchanged LAB/WIN input pipeline','predictions':['p_sleep','pred_sleep'],'arrays':{k:{'dtype':v.dtype.str,'shape':list(v.shape),'sha256':hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()} for k,v in a.items()}}

def read_npz(p):
    with np.load(p,allow_pickle=False) as z:
        need(set(z.files)==set(COLS),'M2_NPZ_COLUMNS'); return {k:z[k] for k in COLS}

def validate(root,out,rows=None):
    if rows is None: rows=sources(root)
    ck=jr(out/'check.json'); need(ck['project']==PROJECT and ck['order']==ORDER and ck['addendum']==ADDENDUM and ck['manifest_sha256']==PIN,'M2_EXPORT_ID'); need(set(ck['folds'])==set(map(str,range(5))),'M2_EXPORT_FOLDS'); result={}
    for k,(source,h,n) in sorted(rows.items()):
        v=ck['folds'][str(k)]; p=out/f'pred_M2_fold{k}.npz'; need(v['source']==source.relative_to(root).as_posix() and v['source_sha256']==h and v['npz']==p.name,'M2_EXPORT_SOURCE'); check(p,v['npz_sha256']); a=read_npz(p); need(describe(a)==v['content'] and len(a['epoch_utc'])==n,'M2_EXPORT_CONTENT'); result[k]=pd.DataFrame(a)
    return ck,result

def export(root,out):
    import pyarrow
    need(pyarrow.__version__=='19.0.1' and pd.__version__=='2.2.3','EXPORT_PACKAGE_VERSION')
    rows=sources(root); out.mkdir(exist_ok=True)
    need(not out.is_symlink(),'UNSAFE_EXPORT_DIR')
    if (out/'check.json').exists():
        ck,loaded=validate(root,out,rows)
        for k,(p,h,n) in sorted(rows.items()):
            df=pd.read_parquet(p,engine='pyarrow'); a=arrays(df); need(all(np.array_equal(a[c],loaded[k][c].to_numpy()) for c in COLS),'M2_RESUME_SOURCE_VALUES')
        print('M2_EXPORT=PASS REUSED=5/5',flush=True); return
    need(not any(out.iterdir()),'PARTIAL_M2_EXPORT_STOP')
    ck={'project':PROJECT,'order':ORDER,'addendum':ADDENDUM,'manifest_sha256':PIN,'manifest_seal_sha256':PIN_SEAL,'environment':{'python':sys.version,'pandas':pd.__version__,'pyarrow':pyarrow.__version__},'folds':{}}
    for k,(source,h,n) in sorted(rows.items()):
        df=pd.read_parquet(source,engine='pyarrow'); need(len(df)==n,'M2_ROW_COUNT'); a=arrays(df); p=out/f'pred_M2_fold{k}.npz'
        with p.open('xb') as f: np.savez_compressed(f,**a)
        b=read_npz(p); need(all(a[c].dtype==b[c].dtype and np.array_equal(a[c],b[c]) for c in COLS),'M2_ROUNDTRIP'); ck['folds'][str(k)]={'source':source.relative_to(root).as_posix(),'source_sha256':h,'npz':p.name,'npz_sha256':sha(p),'content':describe(b)}; print(f'M2_EXPORT_FOLD={k} ROWS={n} ROUNDTRIP=PASS',flush=True)
    sources(root); put(out/'check.json',ck); validate(root,out,rows); print('M2_EXPORT=PASS FOLDS=5/5',flush=True)

def groups(rel):
    parts=rel.lower().split('/'); g=set()
    for x in parts:
        if x.startswith('r1_revision'): g.add('R1_revision')
        if x.startswith('t0'): g.add('T0*')
        for y in ('Q3','P2','R4','R5A','R5B','R5C','R5D','R5E'):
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
        b=Path(base); ds[:]=sorted(x for x in ds if b/x!=HERE and not x.startswith('.') and x!='__pycache__')
        for f in ds:
            p=b/f; need(not(p.is_symlink() and groups(p.relative_to(root).as_posix())),'PROTECTED_SYMLINK_DIR')
        for f in sorted(fs):
            p=b/f; rel=p.relative_to(root).as_posix(); g=groups(rel)
            if g:
                need(p.is_file() and not p.is_symlink(),'PROTECTED_UNSAFE '+rel); out[rel]=sha(p)
                for k in g: cov[k]=cov.get(k,0)+1
    need(all(cov.get(k,0)>0 for k in ('R1_revision','T0*','Q3','P2','R4','protocol','manuscript','release','review')),'PROTECTED_SCOPE_INCOMPLETE '+str(cov)); return out,cov
def synthetic():
    import io
    d=pd.DataFrame({'participant_id':['Bidslab00','Bidslab00','Bidslab01'],'night_index':np.array([1,1,2],dtype=np.int64),'epoch_utc':np.array([1700000000.125,1700000030.125,1700000060.125]),'window_type':['watch_primary','watch_primary','dreem_sensitivity'],'p_sleep':np.array([.123456789123,.876543219876,.5]),'pred_sleep':np.array([0,1,1],dtype=np.int8)})
    a=arrays(d); f=io.BytesIO(); np.savez_compressed(f,**a); f.seek(0)
    with np.load(f,allow_pickle=False) as z: need(all(z[c].dtype==a[c].dtype and np.array_equal(z[c],a[c]) for c in COLS),'SYNTH_EXPORT_ROUNDTRIP')
    bad=d.copy(); bad.loc[0,'pred_sleep']=2; failed=False
    try: arrays(bad)
    except RuntimeError: failed=True
    need(failed,'SYNTH_EXPORT_BAD_CLASS_NOT_REJECTED'); bad=d.copy(); bad.loc[1,'epoch_utc']=bad.loc[0,'epoch_utc']; failed=False
    try: describe(arrays(bad))
    except RuntimeError: failed=True
    need(failed,'SYNTH_EXPORT_DUPLICATE_NOT_REJECTED'); print('M2_EXPORT_SYNTHETIC=PASS 3/3',flush=True)

def save_snapshot(p,obj):
    if p.exists(): need(jr(p)==obj,'EXPORT_PROTECTED_RESUME_CONFLICT '+str(p))
    else: put(p,obj)

def main():
    need(ROOT.name==PROJECT and HERE==ROOT/BASE and Path.cwd().resolve()==ROOT,'ROOT'); need(Path(sys.executable).resolve()==(ROOT/'.venv_t02/Scripts/python.exe').resolve(),'EXPORT_INTERPRETER'); need(sys.flags.isolated and sys.dont_write_bytecode,'ISOLATION')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE'): need(os.environ.get(k)=='1','ENV '+k)
    need(not (HERE/'r6a_result.json').exists(),'R6A_ALREADY_COMPLETE'); print(f'PROJECT={PROJECT} ORDER={ORDER} ADDENDUM={ADDENDUM}',flush=True); synthetic()
    before,cov=snapshot(ROOT); save_snapshot(HERE/'protected_export_before.json',before)
    try: export(ROOT,HERE/'m2_export')
    finally:
        after,_=snapshot(ROOT); need(before==after,'EXPORT_PROTECTED_CHANGED'); save_snapshot(HERE/'protected_export_after.json',after); print(f'M2_EXPORT_PROTECTED=PASS {len(before)}/{len(before)}',flush=True)
if __name__=='__main__':
    try: main()
    except Exception as e:
        print(f'M2_EXPORT=FAIL STOP_AND_REPORT PROJECT={PROJECT} ORDER={ORDER} ERROR={e}',flush=True); raise
