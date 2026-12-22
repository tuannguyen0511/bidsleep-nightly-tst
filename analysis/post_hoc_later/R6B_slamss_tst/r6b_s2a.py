import os,sys,json,csv,traceback,importlib.util,hashlib
from pathlib import Path
import numpy as np
PROJECT='NCHU_5090_A02'; ORDER=PROJECT+'-R6B-S2A'
BASE='outputs/R6B_slamss_tst'; A='outputs/R6A_slamss/'
def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def load_module(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def match(t,g,p,mask,v):
    if v=='WIN':
        need(len(t)==len(g) and np.allclose(t,g,atol=1e-6,rtol=0),'WIN_GRID'); ix=np.arange(len(g))
    else:
        ix=np.floor((t+15-g[0])/30).astype(int); keep=(ix>=0)&(ix<len(g)); ix=ix[keep]; p=p[keep]; need(len(np.unique(ix))==len(ix),'LAB_NATIVE_DUPLICATE')
    keep=mask[ix]; return ix[keep],p[keep]
def agreement(x):
    x=np.asarray(x,float); mu=float(x.mean()); sd=float(x.std(ddof=1)); return dict(n=len(x),mean_error=mu,MAE=float(abs(x).mean()),sd=sd,loa_lower=mu-1.96*sd,loa_upper=mu+1.96*sd)
def run(root,dest):
    base=root/BASE
    def sha(p):
        with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
    need(sha(base/'r6b_s1.py')=='99afa67d6238796e9af4d3ed92c94031573532fb35adafb4d3cf1247beba634a','S1_CODE_HASH')
    s1=load_module(base/'r6b_s1.py','accepted_s1')
    need(sha(base/'S1/input_sha256.txt')=='0e2b03ffee0466edbe6f506fc0771cb5949c17a53cd0295131b3ad4a75a267b7','S1_MANIFEST_HASH')
    prior=s1.jr(base/'S1/s1_result.json'); need(prior['status']=='PASS' and prior['project']==PROJECT and prior['order']==PROJECT+'-R6B-S1','S1_GATE')
    hashes=dict((p,h) for h,p in (line.split('  ',1) for line in (base/'S1/input_sha256.txt').read_text().splitlines())); need(hashes==prior['input_sha256'],'S1_MANIFEST_MISMATCH')
    before,_=s1.snapshot(root); need(all(before.get(k)==h for k,h in prior['protected_sha256'].items()),'S1_PROTECTED_CHANGED'); sealed={p.name:sha(p) for p in (base/'S1').iterdir() if p.is_file()}
    for rel,h in hashes.items(): need(sha(root/rel)==h,'INPUT_HASH '+rel)
    stat=load_module(root/'src/t03/statistics.py','accepted_statistics'); a=s1.jr(root/(A+'r6a_result.json')); need(a['gate']==a['GATE']=='PASS','R6A_GATE')
    ref={}
    for x in s1.rows(root/'outputs/Q3/S2/per_night_errors.csv'):
        key=x['participant_id'],int(x['night_index']); need(key not in ref,'DUPLICATE_NIGHT'); ref[key]=(float(x['TST_EEG_min']),float(x['TST_watch_min']))
    need(len(ref)==237 and len({p for p,n in ref})==47,'COHORT'); vals={v:{} for v in ('WIN','LAB')}; cm={v:{k:np.zeros((2,2),np.int64) for k in ('all_common','all_m2')} for v in vals}
    for k in range(5):
        with np.load(root/(A+f'm2_export/pred_M2_fold{k}.npz'),allow_pickle=False) as z: m={n:z[n] for n in z.files}
        for v in vals:
            with np.load(root/(A+f'predictions/{v}/fold{k}.npz'),allow_pickle=False) as z: d={n:z[n] for n in z.files}
            typ='watch_primary' if v=='WIN' else 'dreem_sensitivity'
            for pid,night in sorted(set(zip(d['participant_id'].tolist(),d['night_index'].tolist()))):
                key=pid,night; need(key in ref and key not in vals[v],'NIGHT_KEY'); ix=np.flatnonzero((d['participant_id']==pid)&(d['night_index']==night)); ix=ix[np.argsort(d['epoch_index'][ix])]; g=d['epoch_utc'][ix]; pred=d['probabilities'][ix].argmax(1); mask=d['label_mask'][ix].astype(bool); tm=d['tst_count_mask'][ix].astype(bool); need(np.array_equal(tm,~d['native_inside'][ix].astype(bool)|mask),'TST_MASK'); vals[v][key]=float(s1.tst(pred,tm))
                j=np.flatnonzero((m['participant_id']==pid)&(m['night_index']==night)&(m['window_type']==typ)); j=j[np.argsort(m['epoch_utc'][j])]; need(len(j)>0,'M2_NIGHT'); mp=m['pred_sleep'][j]; ii,pp=match(m['epoch_utc'][j],g,mp,mask,v); y=d['label'][ix][ii]>0; cm[v]['all_common']+=s1.cf(y,pred[ii]>0); cm[v]['all_m2']+=s1.cf(y,pp)
                if v=='WIN': need(abs(s1.tst(mp,tm)-ref[key][1])<=1e-6,'M2_TST')
            print(f'FOLD={k} VARIANT={v} COMPLETE',flush=True)
    need(all(set(x)==set(ref) for x in vals.values()),'NIGHT_COVERAGE'); epoch={}
    for v in vals:
        epoch[v]={}
        for name,mat in cm[v].items():
            got=s1.metrics(mat); want=a['aggregate'][v][name]; need(got['confusion']==want['confusion'] and all(abs(got[k]-want[k])<=1e-9 for k in got if k!='confusion'),'EPOCH_AGREE '+v+' '+name); got['WSS_band']=stat.kappa_wss(got['kappa']); epoch[v][name]=got
    nights=[(p,n,*ref[p,n],vals['WIN'][p,n],vals['LAB'][p,n]) for p,n in sorted(ref)]; arr=np.array([x[2:] for x in nights]); nightly={v:agreement(arr[:,i]-arr[:,0]) for v,i in [('M2',1),('WIN',2),('LAB',3)]}
    after,_=s1.snapshot(root); need(before==after,'PROTECTED_CHANGED'); need(sealed=={p.name:sha(p) for p in (base/'S1').iterdir() if p.is_file()},'S1_CHANGED'); line=f"R6B_S2A=PASS NIGHTS=237/237 EPOCH_AGREE=PASS SW_KAPPA_WIN={epoch['WIN']['all_common']['kappa']} NIGHT_MAE_WIN={nightly['WIN']['MAE']} NIGHT_MAE_LAB={nightly['LAB']['MAE']} NIGHT_MAE_M2={nightly['M2']['MAE']} PROTECTED={len(before)}/{len(before)}"
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'s2a_nights.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f); w.writerow(['participant_id','night_index','TST_EEG_min','TST_M2_min','TST_SLAMSS_WIN_min','TST_SLAMSS_LAB_min']); w.writerows(nights)
    payload=dict(project=PROJECT,order=ORDER,status='PASS',nightly=nightly,epoch=epoch,S1_sha256=sealed,protected_sha256=before,night_csv_sha256=sha(dest/'s2a_nights.csv'),final_line=line,DECISIONS_TAKEN=['LAB matching uses dreem_sensitivity and the accepted R6A floor mapping. WSS bands use accepted src/t03/statistics.py. Protected baseline allows new files but requires all S1 protected files unchanged.'],training_seed='SINGLE_TRAINING_SEED')
    with (dest/'s2a_result.json').open('x',encoding='utf-8') as f: json.dump(payload,f,sort_keys=True,indent=2,allow_nan=False)
    with (dest/'s2a_summary.md').open('x',encoding='utf-8') as f: f.write(f'PROJECT={PROJECT}\nORDER={ORDER}\n{line}\nSINGLE_TRAINING_SEED\n'+json.dumps(dict(nightly=nightly,epoch=epoch),sort_keys=True,indent=2)+'\n')
    print(line,flush=True)
if __name__=='__main__':
    try:
        root=Path.cwd().resolve(); need(root.name==PROJECT,'ROOT'); need(Path(sys.executable).resolve()==(root/'.venv_t02/Scripts/python.exe').resolve(),'INTERPRETER'); need(sys.dont_write_bytecode and all(os.environ.get(k)=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')),'ENV'); dest=root/BASE/'S2A'; need(not dest.exists(),'OUTPUT_EXISTS'); run(root,dest)
    except Exception:
        traceback.print_exc(); print('R6B_S2A=FAIL',flush=True); sys.exit(1)
