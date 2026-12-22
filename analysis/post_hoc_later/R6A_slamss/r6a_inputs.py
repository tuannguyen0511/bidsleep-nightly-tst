"""R6A input construction; no training, no writes outside the R6A output."""
import csv, datetime as dt, hashlib, json, math, re
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat, savemat

PROJECT='NCHU_5090_A02'; ORDER=PROJECT+'-R6A'; SEED=20261121
BASE='outputs/R6A_slamss'
MAP=np.array([0,1,1,2,3,0],dtype=np.int8)

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def read(p): return pd.read_csv(p,keep_default_na=False)
def put(p,obj):
    with Path(p).open('x',encoding='utf-8',newline='\n') as f:
        json.dump(obj,f,indent=2,sort_keys=True,allow_nan=False); f.write('\n')
def check(p,h):
    need(p.is_file() and not p.is_symlink(),'MISSING_OR_UNSAFE '+str(p)); g=sha(p); need(g==h,'SHA_MISMATCH '+str(p)); return g
def seconds(s):
    t=dt.datetime.fromisoformat(s.replace('Z','+00:00')); need(t.tzinfo is not None,'TIMEZONE_MISSING'); return t.timestamp()
def keys(df): return set(zip(df.participant_id,df.night_index.astype(int)))
def keyed(df):
    need(len(keys(df))==len(df),'DUPLICATE_NIGHT_KEY'); return {(r.participant_id,int(r.night_index)):r for r in df.itertuples(index=False)}
def lattice(t0,left,right):
    lo=math.ceil((left-t0-1e-6)/30); hi=math.floor((right-t0+1e-6)/30)-1
    return t0+30*np.arange(lo,hi+1,dtype=np.float64)
def validate_codes(y):
    y=np.asarray(y).ravel(); need(np.isfinite(y).all() and np.isin(y,np.arange(6)).all(),'UNKNOWN_RAW_LABEL_CODE'); return y.astype(np.int8)
def map_labels(raw):
    y=validate_codes(raw); return MAP[y],y<5

def raw_series(path,cols,left,right):
    chunks=[]
    for df in pd.read_csv(path,header=None,encoding='utf-8-sig',dtype=str,chunksize=180000):
        need(df.shape[1]==cols,'RAW_SCHEMA '+str(path)); a=df.apply(pd.to_numeric,errors='coerce').to_numpy(float)
        a=a[np.isfinite(a).all(axis=1)&(a[:,0]>=left)&(a[:,0]<right)]
        if len(a): chunks.append(a)
    need(bool(chunks),'EMPTY_RAW_INTERVAL '+str(path)); a=np.concatenate(chunks)
    return a[np.argsort(a[:,0],kind='stable')]

def interpolate(t,v,g):
    t=np.asarray(t,dtype=float); v=np.asarray(v,dtype=float); need(len(t)>0 and len(t)==len(v),'EMPTY_SENSOR')
    mean=v.mean(); sd=v.std(); keep=np.ones(len(v),dtype=bool) if sd==0 else np.abs((v-mean)/sd)<=3
    t=t[keep]; v=v[keep]; need(len(t)>0,'ALL_OUTLIERS'); u,ix,count=np.unique(t,return_index=True,return_counts=True)
    vv=np.add.reduceat(v,ix)/count
    # Linear interpolation inside support; nearest observed endpoint outside it.
    return np.interp(g,u,vv),int((~keep).sum())

def sensor_arrays(hr,mo,grid):
    n=len(grid); need(n>0,'EMPTY_GRID'); left=float(grid[0]); right=float(grid[-1]+30)
    h=hr[(hr[:,0]>=left)&(hr[:,0]<right)]; a=mo[(mo[:,0]>=left)&(mo[:,0]<right)]
    need(len(h)>0 and len(a)>0,'NO_SENSOR_IN_VARIANT')
    g=left+np.arange(n*30,dtype=float)
    ih,removed_h=interpolate(h[:,0],h[:,1],g)
    axes=[]; removed_a=[]
    for j in range(1,4):
        z,k=interpolate(a[:,0],a[:,j],g); axes.append(z); removed_a.append(k)
    act=np.sqrt(np.sum(np.square(axes),axis=0))
    idx=np.floor((h[:,0]-left)/30).astype(int); need(np.all((idx>=0)&(idx<n)),'HR_BIN_RANGE')
    count=np.bincount(idx,minlength=n); sums=np.bincount(idx,weights=h[:,1],minlength=n); squares=np.bincount(idx,weights=h[:,1]**2,minlength=n)
    # hz and hr2 use all finite raw IHR, before outlier rejection/interpolation.
    # For empty raw epochs use zero placeholders, hz=0 identifies them.
    means=np.divide(sums,count,out=np.zeros(n),where=count>0); var=np.divide(squares,count,out=np.zeros(n),where=count>0)-means**2
    hr2=np.stack([means,np.sqrt(np.maximum(var,0))]); hz=count/30.0
    local=pd.to_datetime(grid+15,unit='s',utc=True).tz_convert('America/New_York')
    hours=local.hour.to_numpy()+local.minute.to_numpy()/60+local.second.to_numpy()/3600+local.microsecond.to_numpy()/3.6e9
    return {'hr':ih,'act':act,'hz':hz,'clock':np.cos(2*np.pi*hours/24),'time':np.arange(n)/1440.,'hr2':hr2}, {'hr_outliers':removed_h,'axis_outliers':removed_a,'zero_ihr_epochs':int((count==0).sum())}

def make_packet(hr,mo,grid,raw,origin):
    a,info=sensor_arrays(hr,mo,grid); idx=np.floor((grid+15-origin)/30).astype(np.int64); inside=(idx>=0)&(idx<len(raw)); y=np.full(len(grid),5,dtype=np.int8); y[inside]=raw[idx[inside]]
    a.update(stg_cor_cln=y,epoch_utc=grid,native_inside=inside.astype(np.uint8),native_index=np.where(inside,idx,-1),tst_count_mask=(~inside|(y!=5)).astype(np.uint8))
    validate_packet(a); return a,info

def validate_packet(a):
    y=validate_codes(a['stg_cor_cln']); n=len(y); need(n>0,'EMPTY_PACKET')
    for name in ('hr','act'): need(np.asarray(a[name]).size==30*n,'SIGNAL_SHAPE '+name)
    for name in ('hz','clock','time','epoch_utc','native_inside','native_index','tst_count_mask'): need(np.asarray(a[name]).size==n,'EPOCH_SHAPE '+name)
    need(np.asarray(a['hr2']).shape==(2,n),'HR2_SHAPE')
    for name in ('hr','act','hz','clock','time','hr2','epoch_utc'): need(np.isfinite(a[name]).all(),'NONFINITE '+name)
    inside=np.asarray(a['native_inside']).ravel().astype(bool); need(np.array_equal(np.asarray(a['tst_count_mask']).ravel().astype(bool),~inside|(y!=5)),'TST_MASK')

def save_mat(path,a):
    with path.open('xb') as f: savemat(f,a,appendmat=False,do_compression=True)
def load_packet(path):
    a=loadmat(path); validate_packet(a); return a

def folds(split):
    out={}; participants=set(split.participant_id)
    for k in range(5):
        d=split[split.outer_fold==k]; need(len(d)==len(participants) and set(d.participant_id)==participants,'FOLD_COVERAGE'); need(set(d.outer_role)=={'TRAIN','TEST'},'FOLD_ROLE'); test=sorted(d[d.outer_role=='TEST'].participant_id); pool=sorted(d[d.outer_role=='TRAIN'].participant_id)
        # Deterministic spacing: floor(n_train/5); fold number is zero-based start.
        stride=len(pool)//5; val=[pool[k+i*stride] for i in range(5)]; train=sorted(set(pool)-set(val)); need(len(val)==5 and len(set(val))==5 and not(set(train)&set(test)) and not(set(val)&set(test)) and not(set(train)&set(val)),'FOLD_LEAK'); out[k]=(train,val,test)
    need(sorted(p for _,_,t in out.values() for p in t)==sorted(participants),'TEST_FOLD_PARTITION'); return out

def registry(path):
    d={}
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip(): continue
        m=re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?(.*)',line.strip()); need(m is not None,'RAW_SHA_FORMAT'); rel=m[2].replace('\\','/');
        while rel.startswith('./'): rel=rel[2:]
        need(rel and not rel.startswith('/') and ':' not in rel and all(v not in ('','.','..') for v in rel.split('/')),'RAW_SHA_UNSAFE'); need(rel.casefold() not in {v.casefold() for v in d},'RAW_SHA_DUPLICATE'); d[rel]=m[1].lower()
    return d

def prepare(root,out,hashes):
    ns=read(root/'outputs/Q3/S2/per_night_errors.csv'); ns=ns[(ns.model=='M2')&(ns.window_type=='watch_primary')]; by=keyed(ns); need(len(by)==237 and len({k[0] for k in by})==47,'COHORT_MISMATCH')
    nm=keyed(read(root/'outputs/T01/night_manifest_bidsleep.csv')); wm=keyed(read(root/'outputs/Q3/S1/watch_windows.csv')); gm=keyed(read(root/'outputs/Q3/S4B/C/corrected/bidsleep_window_geometry.csv')); mp=read(root/'outputs/T01/label_mapping_bidsleep.csv')
    for source in ('expert_label','dreem_label'):
        z=mp[mp.label_source==source]; need(dict(zip(z.raw_code.astype(int),z.mapped_category))==dict(enumerate(['Wake','Sleep(N1)','Sleep(N2)','Sleep(N3)','Sleep(REM)','Unknown'])),'LABEL_MAPPING_MISMATCH')
    split=folds(read(root/'outputs/T02/split_manifest.csv')); need([len(split[k][2]) for k in range(5)]==[10,10,9,9,9],'FOLD_COUNTS')
    rawroot=root.parent/'Shared_Data/raw/BIDSleep_v1.0.1'; sr=root/'outputs/Q3/S1/input_manifest.json'; need(sr.is_file(),'MISSING_ACCEPTED_S1_RAW_MANIFEST '+str(sr)); hashes[str(sr.relative_to(root))]=sha(sr); accepted_doc=json.loads(sr.read_text(encoding='utf-8-sig')); accepted=accepted_doc['raw_sha256']; need(len(accepted)==759,'ACCEPTED_RAW_COUNT');
    for f,h in accepted_doc['t01_sha256'].items(): hashes['outputs/T01/'+f]=check(root/'outputs/T01'/f,h)
    reg=rawroot/'SHA256SUMS.txt'; hashes['../Shared_Data/raw/BIDSleep_v1.0.1/SHA256SUMS.txt']=sha(reg); sums=registry(reg)
    for qi,k in enumerate(sorted(by),1):
        p,night=k; m=nm[k]; w=wm[k]; geo=gm[k]; need(re.fullmatch(r'Bidslab\d+',p) and re.fullmatch(r'\d+',str(m.source_night_folder)),'UNSAFE_NIGHT_PATH'); prefix=f'{p}/{m.source_night_folder}/'; need(int(w.no_window)==0 and int(w.window_overlap)==0 and m.valid_expert=='YES','ELIGIBILITY_MISMATCH')
        for f in ('hr.csv','motion.csv','labels.mat'):
            rel=prefix+f; need(accepted.get(rel)==sums.get(rel) and rel in accepted,'RAW_REGISTRY_MISMATCH '+rel); h=check(rawroot/'extracted'/rel,accepted[rel]); hashes['../Shared_Data/raw/BIDSleep_v1.0.1/extracted/'+rel]=h
        need(accepted[prefix+'motion.csv']==geo.raw_motion_sha256,'GEOMETRY_RAW_SHA');
        if qi%10==0 or qi==237: print(f'RAW_SHA_NIGHTS={qi}/237',flush=True)
    # All inputs verified before writing any .mat.
    stats=[]; all_freq={'LAB':[],'WIN':[]}; class_counts=np.zeros(4,dtype=int); matched=0
    for j,k in enumerate(sorted(by),1):
        p,night=k; m=nm[k]; w=wm[k]; ref=by[k]; f=rawroot/'extracted'/p/str(m.source_night_folder); origin=seconds(m.labels_start_utc); source=ref.label_source; need(source in ('expert_label','dreem_label'),'LABEL_SOURCE')
        raw=validate_codes(loadmat(f/'labels.mat',variable_names=[source])[source]); end=seconds(getattr(m,'labels_end_expert_utc' if source=='expert_label' else 'labels_end_dreem_utc')); need(abs(end-origin-30*len(raw))<=1e-6,'NATIVE_LABEL_SPAN_MISMATCH '+str(k)); eeg=float(np.count_nonzero((raw>=1)&(raw<=4))*.5); need(abs(eeg-float(ref.TST_EEG_min))<=.5,'LAB_TST_REPLAY_FAIL '+str(k)+f' got={eeg} expected={ref.TST_EEG_min}'); matched+=1
        lab=origin+30*np.arange(len(raw)); win=lattice(seconds(w.search_start_utc),seconds(w.window_start_utc),seconds(w.window_end_utc)); need(len(lab)>=600 and len(win)>0,'GRID_LENGTH'); lo=min(lab[0],win[0]); hi=max(lab[-1],win[-1])+30
        stem=f'{p}_night{night:02d}.mat'; paths={v:out/'inputs'/v/stem for v in ('LAB','WIN')}
        if not all(x.exists() for x in paths.values()):
            hr=raw_series(f/'hr.csv',2,lo,hi); mo=raw_series(f/'motion.csv',4,lo,hi)
        for v,g in [('LAB',lab),('WIN',win)]:
            path=paths[v]; side=path.with_suffix('.json'); token=hashlib.sha256(json.dumps({x:hashes[x] for x in hashes if x.endswith('/'+p+'/'+str(m.source_night_folder)+'/hr.csv') or x.endswith('/'+p+'/'+str(m.source_night_folder)+'/motion.csv') or x.endswith('/'+p+'/'+str(m.source_night_folder)+'/labels.mat')},sort_keys=True).encode()+g.tobytes()).hexdigest()
            if path.exists():
                need(side.is_file(),'INCOMPLETE_INPUT_CHECKPOINT '+str(path)); ck=json.loads(side.read_text()); need(ck['token']==token,'INPUT_CHECKPOINT_TOKEN'); check(path,ck['sha256']); a=load_packet(path); info=ck['info']
            else:
                need(not side.exists(),'ORPHAN_INPUT_CHECKPOINT'); a,info=make_packet(hr,mo,g,raw,origin); save_mat(path,a); put(side,{'token':token,'sha256':sha(path),'info':info})
            need(np.array_equal(np.asarray(a['epoch_utc']).ravel(),g),'GRID_REPLAY'); expected=np.floor((g+15-origin)/30).astype(int); inside=(expected>=0)&(expected<len(raw)); expected_y=np.full(len(g),5,dtype=np.int8); expected_y[inside]=raw[expected[inside]]; need(np.array_equal(np.asarray(a['stg_cor_cln']).ravel(),expected_y),'LABEL_REPLAY')
            if v=='LAB':
                y,mask=map_labels(a['stg_cor_cln']); class_counts+=np.bincount(y[mask],minlength=4)
            all_freq[v].append(np.asarray(a['hz']).ravel()); stats.append({'variant':v,'participant':p,'night':night,'n_epochs':len(g),'native_TST_min':eeg,**info})
        if j%10==0 or j==237: print(f'INPUT_BUILD={j}/237',flush=True)
    counts={v:{'n_epochs':int(len(np.concatenate(a))),'zero_ihr_share':float(np.mean(np.concatenate(a)==0)),'freq_p05_med_p95':np.percentile(np.concatenate(a),[5,50,95]).tolist(),'short_nights':sum(s['n_epochs']<600 for s in stats if s['variant']==v)} for v,a in all_freq.items()}
    counts['LAB']['class_counts']=class_counts.tolist(); counts['LAB']['class_fraction']=(class_counts/class_counts.sum()).tolist(); counts['LAB']['released_notebook_weight_reference_fraction']=[.0878,.4636,.1940,.2548]; counts['LAB']['fraction_difference_vs_notebook_weight_reference']=(class_counts/class_counts.sum()-np.array([.0878,.4636,.1940,.2548])).tolist()
    return by,split,stats,counts,matched

if __name__=='__main__':
    raise SystemExit('Use r6a_train.py controller.')
