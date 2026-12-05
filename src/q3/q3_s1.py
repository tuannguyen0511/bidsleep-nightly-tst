from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, io, json, math, os, shutil, subprocess, sys, tempfile, traceback
from collections import Counter, defaultdict
from pathlib import Path

HERE=Path(__file__).resolve().parent
TASK='NCHU_5090_A02-Q3-S1'
SPEC='Q3_CORRECTION_SPEC.md'
MARKER='Q3-S1_C1_M1_CORRECTION'
N=253

def need(ok,msg):
    if not ok: raise RuntimeError(msg)
def log(s): print(s,flush=True)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def digest(b): return hashlib.sha256(b).hexdigest()
def jb(x): return (json.dumps(x,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode('utf8')
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def cb(r,fields=None):
    f=io.StringIO(newline=''); w=csv.DictWriter(f,fieldnames=fields or list(r[0]),lineterminator='\n');w.writeheader();w.writerows(r);return f.getvalue().encode('utf8')
def put(p,b):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);need(not p.is_symlink(),'UNSAFE_WRITE '+str(p))
    if p.exists(): need(p.is_file() and p.read_bytes()==b,'EXISTING_OUTPUT_CONFLICT '+str(p));return
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        tmp=Path(f.name);f.write(b);f.flush();os.fsync(f.fileno())
    try: os.replace(tmp,p)
    finally:
        if tmp.exists():tmp.unlink()
def inventory(root):
    return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file()}
def checked(p,h=None):
    need(p.is_file() and not p.is_symlink(),'MISSING_OR_UNSAFE_FILE '+str(p));got=sha(p)
    if h is not None:need(got==h,'SHA_MISMATCH '+str(p)+' expected='+h+' actual='+got)
    return got
def key(r): return (r['participant_id'],int(r['night_index']))
def stamp(x):
    return '' if x is None else dt.datetime.fromtimestamp(float(x),dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
def sec(s): return dt.datetime.fromisoformat(s.replace('Z','+00:00')).timestamp() if s else None

def apis(p):
    global np,pd,ft,hd,s1,qc,loadmat,savemat
    sys.path.insert(0,str(p));import numpy as np;import pandas as pd
    from src.t02_pipeline import a4_features as ft,hdcza as hd,stage1 as s1,qc_v2 as qc
    from scipy.io import loadmat,savemat

def historical(p):
    refs=sorted((p/'logs').glob('NCHU_5090_A02-T03CA1_HF1_protected_*.json'))
    need(bool(refs),'MISSING logs/NCHU_5090_A02-T03CA1_HF1_protected_*.json')
    a=read(refs[0]);need(len(a)==2233 and all(read(x)==a for x in refs),'HISTORICAL_MANIFEST_CONFLICT')
    for r,h in sorted(a.items()): checked(p/r,h)
    return a

def snapshot(p):
    # Protect all existing prior artifacts, not just historical T03CA1.
    out={}
    for d in ('src','outputs','plan','configs','audit','reports','logs'):
        root=p/d;need(root.is_dir(),'MISSING_DIRECTORY '+d)
        for f in sorted(root.rglob('*')):
            if not (f.is_file() or f.is_symlink()):continue
            rel=f.relative_to(p).as_posix()
            if rel.startswith(('src/q3/','outputs/Q3/')) or rel in ('plan/'+SPEC,'logs/DEVIATION_LOG.md') or '__pycache__' in f.parts:continue
            out[rel]=checked(f)
    out['PROJECT_STATE.md']=checked(p/'PROJECT_STATE.md')
    return out

def lock(p,bundle):
    b=(bundle/SPEC).read_bytes();h=digest(b);put(p/'plan'/SPEC,b)
    out=p/'outputs/Q3/S1';put(out/'spec.sha256',(h+'  plan/'+SPEC+'\n').encode())
    f=p/'logs/DEVIATION_LOG.md';checked(f);raw=f.read_bytes();lines=[x for x in raw.decode('utf-8-sig').splitlines() if MARKER in x]
    detail=f'SHA-256 {h}; C1/M1 only; Q3-ADD1; after original outcomes, before corrected data processing'
    if lines:need(len(lines)==1 and detail in lines[0] and '| POST_OUTCOME_CORRECTION |' in lines[0],'DEVIATION_LOG_CONFLICT')
    else:
        line=f'| {dt.datetime.now(dt.timezone.utc).date()} | {MARKER} | {detail} | Director Q3-S1 + Q3-ADD1 | post-outcome, before Q3 S1 | Director | POST_OUTCOME_CORRECTION |\n'
        with f.open('ab') as fp:fp.write((b'' if raw.endswith(b'\n') else b'\n')+line.encode());fp.flush();os.fsync(fp.fileno())
    log('Q3_SPEC_SHA256='+h);return h,sha(f)

def sensor_bounds(path,ncol):
    first=math.inf;last=-math.inf
    try:
        for chunk in pd.read_csv(path,header=None,dtype=str,encoding='utf-8-sig',chunksize=180000):
            need(chunk.shape[1]==ncol,'RAW_SCHEMA '+str(path))
            a=chunk.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float);a=a[np.isfinite(a).all(axis=1)]
            if len(a):first=min(first,float(a[:,0].min()));last=max(last,float(a[:,0].max()))
    except pd.errors.EmptyDataError:pass
    return (None,None) if not math.isfinite(first) else (first,last)

def lattice(t0,left,right):
    # Full 30 s intervals, matching A4 feature_packet. Fixed phase t0.
    if t0 is None or left is None or right is None or right<=left:return np.empty(0,dtype=np.float64)
    lo=math.ceil((left-t0-1e-6)/30);hi=math.floor((right-t0+1e-6)/30)-1
    if hi<lo:return np.empty(0,dtype=np.float64)
    need(hi-lo+1<=100000,'GRID_LENGTH_INVALID')
    return t0+30.*np.arange(lo,hi+1,dtype=np.float64)

def watch_inputs(folder):
    mo=folder/'motion.csv';hr=folder/'hr.csv';mf,ml=sensor_bounds(mo,4);hf,hl=sensor_bounds(hr,2)
    t0=max(mf,hf) if mf is not None and hf is not None and max(mf,hf)<=min(ml,hl) else None
    base=dict(hr_first=hf,hr_last=hl,accel_first=mf,accel_last=ml,t0=t0)
    if t0 is None:return base,None
    # Unchanged HDCZA; all 16 h, no reference-derived bounds.
    angle,present=hd.raw_xyz_to_5s(mo,t0,t0+57600)
    n=1920;ts=t0+30.*np.arange(n,dtype=float)
    act=ft.epoch_enmo(mo,t0,n);dz=ft.epoch_dz(mo,t0,n);bpm=ft.epoch_hr_mean(hr,t0,n)
    return base,dict(angle=angle,present=present,ts=ts,act=act,dz=dz,hr=bpm)

def empty_packet():
    return dict(primary_epoch=np.empty(0,dtype=float),primary_X=np.empty((0,20),dtype=float),primary_act=np.empty(0,dtype=float),primary_dz=np.empty(0,dtype=float),primary_hr=np.empty(0,dtype=float),primary_hr_baseline=np.asarray(np.nan,dtype=float))

def watch_packet(folder,pid,night,prepared=None):
    # This interface never reads labels.mat, labels_start_utc, validity, or label length.
    bounds,a=watch_inputs(folder) if prepared is None else prepared
    t0=bounds['t0'];w=dict(participant_id=pid,night_index=night,**bounds,search_end=None if t0 is None else t0+57600,window_start=None,window_end=None,no_window=1,threshold_flag='NONE',threshold_raw=None,threshold_used=None,real_valid_hours=0.)
    packet=empty_packet()
    if a is None:return w,packet
    c=hd.classify_window(a['angle'],a['present'],pid,night);support=qc.support_duration(a['present'])
    w.update(no_window=int(c['no_window']),threshold_flag=c['clamp'],threshold_raw=c['threshold_raw'],threshold_used=c['threshold'],real_valid_hours=support['real_valid_hours'])
    if not c['no_window']:
        left=t0+5*c['start_bin'];right=t0+5*c['end_bin'];need(t0<=left<right<=t0+57600,'WINDOW_OUT_OF_RANGE')
        w.update(window_start=left,window_end=right)
        g,X,base,ix=ft.feature_packet(a['ts'],a['act'],a['dz'],a['hr'],left,right)
        expected=lattice(t0,left,right);need(np.array_equal(g,expected) and len(g)>0,'FULL_PRIMARY_GRID_MISMATCH')
        packet=dict(primary_epoch=g,primary_X=X,primary_act=a['act'][ix],primary_dz=a['dz'][ix],primary_hr=a['hr'][ix],primary_hr_baseline=np.asarray(base,dtype=float))
    return w,packet

def npzb(a):
    f=io.BytesIO();np.savez_compressed(f,**a);return f.getvalue()
def bytes_watch(w,a):return jb(w),npzb(a)

def join(g,origin,v):
    # Midpoint overlap rule. Distinguish absent label from native Mask.
    mid=g+15.;ix=np.floor((mid-origin)/30.).astype(np.int64);inside=(ix>=0)&(ix<len(v));idx=np.where(inside,ix,-1)
    y=np.full(len(g),-1,dtype=np.int8);y[inside]=v[ix[inside]]
    return idx,y,inside

def conditional(folder,w,packet,origin,dr):
    # Old runner_a1.available_sensitivity: first through last valid Dreem epoch.
    ix=np.flatnonzero(dr>=0); t0=w['t0'];out=dict(sensitivity_epoch=np.empty(0),sensitivity_X=np.empty((0,20)),sensitivity_act=np.empty(0),sensitivity_dz=np.empty(0),sensitivity_hr=np.empty(0))
    left=origin+30*int(ix[0]) if len(ix) else None;right=origin+30*(int(ix[-1])+1) if len(ix) else None
    g=lattice(t0,left,right)
    if not len(g) or w['no_window']:return left,right,out
    # Use the same feature phase even if conditional interval is outside primary search.
    # dz needs the preceding 5 s bin; include one preceding 30 s epoch except at t0.
    n=len(g);mo=folder/'motion.csv';hr=folder/'hr.csv';a=np.empty(n);z=np.empty(n);b=np.empty(n)
    for i in range(0,n,1919):
        k=min(1919,n-i);start=float(g[i]);a[i:i+k]=ft.epoch_enmo(mo,start,k);b[i:i+k]=ft.epoch_hr_mean(hr,start,k)
        # Preserve the original zero-history boundary at t0 when it is the first grid epoch.
        pre=int(start!=t0);v=ft.epoch_dz(mo,start-30*pre,k+pre);z[i:i+k]=v[pre:]
    t,X,_,sel=ft.feature_packet(g,a,z,b,left,right,baseline=float(packet['primary_hr_baseline']))
    need(np.array_equal(g,t),'FULL_CONDITIONAL_GRID_MISMATCH')
    return left,right,dict(sensitivity_epoch=t,sensitivity_X=X,sensitivity_act=a[sel],sensitivity_dz=z[sel],sensitivity_hr=b[sel])

def overlap(ws):
    by=defaultdict(list)
    for w in ws: w['window_overlap']=0;by[w['participant_id']].append(w)
    for pid,seq in sorted(by.items()):
        seq=sorted(seq,key=key)
        for a,b in zip(seq,seq[1:]):
            if a['window_end'] is not None and b['window_start'] is not None and a['window_end']>b['window_start']:a['window_overlap']=1;b['window_overlap']=1
    return ws

def mutate_label(lab,kind,d,origin):
    if lab.exists():lab.unlink()
    if kind=='deleted':return
    payload={k:d[k] for k in ('expert_label','dreem_label','recStart')}
    if kind=='shifted':payload['recStart']=np.asarray([[origin+3600.]])
    elif kind=='truncated':
        for k in ('expert_label','dreem_label'):
            a=np.asarray(payload[k]).ravel();payload[k]=a[:len(a)//2]
    else:raise RuntimeError('INVALID_MUTATION '+kind)
    savemat(lab,payload,appendmat=False)

def prepared_under_mutation(folder,origin,workspace,kind):
    # Independent full raw aggregation under physical perturbation for seed 12345.
    d=loadmat(folder/'labels.mat',variable_names=['expert_label','dreem_label','recStart'])
    need(all(k in d for k in ('expert_label','dreem_label','recStart')),'LABEL_TEST_SOURCE_SCHEMA')
    with tempfile.TemporaryDirectory(prefix='raw_mutation_',dir=workspace) as x:
        t=Path(x)
        for f in ('hr.csv','motion.csv'):os.link(folder/f,t/f)
        mutate_label(t/'labels.mat',kind,d,origin)
        return watch_inputs(t)

def real_test(folder,pid,night,prepared,expected,origin,workspace,full=False):
    # Actual MAT mutations in isolated directory. Original source is untouched.
    d=loadmat(folder/'labels.mat',variable_names=['expert_label','dreem_label','recStart']);need(all(k in d for k in ('expert_label','dreem_label','recStart')),'LABEL_TEST_SOURCE_SCHEMA')
    with tempfile.TemporaryDirectory(prefix='invariance_',dir=workspace) as x:
        t=Path(x)
        for f in ('hr.csv','motion.csv'):os.link(folder/f,t/f)
        lab=t/'labels.mat';shutil.copyfile(folder/'labels.mat',lab)
        variants={}
        for name in ('deleted','shifted','truncated'):
            mutate_label(lab,name,d,origin)
            got=bytes_watch(*watch_packet(t,pid,night,None if full else prepared))
            need(got==expected,'LABEL_INVARIANCE_FAIL '+pid+' '+str(night)+' '+name)
            variants[name]='PASS'
        return variants

def synthetic(work):
    work.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as x:
        t=Path(x);base=1600000000.
        # irregular starts, unsorted rows, non-grid label phase, >30 min rest
        ts=base+np.arange(0,4000,1.);mo=np.column_stack([ts,np.ones(len(ts)),np.zeros(len(ts)),np.zeros(len(ts))]);hr=np.column_stack([ts[3::7],np.full(len(ts[3::7]),60.)]);np.savetxt(t/'motion.csv',mo[::-1],delimiter=',',fmt='%.17g');np.savetxt(t/'hr.csv',hr,delimiter=',',fmt='%.17g')
        savemat(t/'labels.mat',dict(recStart=base+17,expert_label=np.tile([0,1,5],60),dreem_label=np.tile([0,1,5],60)))
        p=watch_inputs(t);w,a=watch_packet(t,'SYN',1,p);need(w['t0']==base+3 and not w['no_window'] and len(a['primary_epoch'])>0,'SYN_C1')
        need(np.array_equal(a['primary_epoch'],lattice(w['t0'],w['window_start'],w['window_end'])),'SYN_M1')
        real_test(t,'SYN',1,p,bytes_watch(w,a),base+17,work,full=True)
        idx,y,inside=join(np.array([base-30,base,base+30,base+60,base+90]),base+15,np.array([0,-1,1],dtype=np.int8));need(idx.tolist()==[-1,0,1,2,-1] and y.tolist()==[-1,0,-1,1,-1] and inside.tolist()==[False,True,True,True,False],'SYN_JOIN')
        l,r,b=conditional(t,w,a,base-17,np.array([-1,0,1,0,-1]));need(l==base+13 and r==base+103 and np.array_equal(b['sensitivity_epoch'],lattice(w['t0'],l,r)),'SYN_S3')
        need(len(lattice(base,base+5,base+95))==2,'SYN_FULL_EPOCHS')
        # Old lattice is truncated at reference bounds; corrected lattice is not.
        old={'window_start_utc':stamp(base+3),'window_end_utc':stamp(base+123),'search_start_utc':stamp(base+17),'no_window':'0','window_overlap':'0'}
        nw={'t0':base+3,'window_start':base+3,'window_end':base+123,'no_window':0,'window_overlap':0}
        row={'participant_id':'SYN','night_index':'1','source_night_folder':'1','valid_expert':'YES','valid_dreem':'YES'}
        rr=compare(row,nw,old,np.array([base+17,base+47]),{'primary_epoch':lattice(base+3,base+3,base+123)})
        need(rr['old_missing_epochs']==1 and rr['new_missing_epochs']==0 and rr['new_grid_epochs']==4,'SYN_OLD_NEW_COVERAGE')
        # Cross-seed raw replay under every physical mutation, not a cached final feature comparison.
        for mutation in ('deleted','shifted','truncated'):
            prep=prepared_under_mutation(t,base+17,work,mutation);need(bytes_watch(*watch_packet(t,'SYN',1,prep))==bytes_watch(w,a),'SYN_RAW_REPLAY_'+mutation)
        # Checkpoint reuse is permitted only with the exact token and byte hash.
        ck=t/'checkpoint';ck.mkdir();put(ck/'a.bin',b'a');record_checkpoint(ck,ck/'complete.json','token',['a.bin']);need(checkpoint_ok(ck,ck/'complete.json','token',['a.bin']),'SYN_CHECKPOINT_REUSE')
        try:checkpoint_ok(ck,ck/'complete.json','wrong',['a.bin'])
        except RuntimeError:pass
        else:raise RuntimeError('SYN_CHECKPOINT_BAD_TOKEN_ACCEPTED')
        v=overlap([{'participant_id':'P','night_index':1,'window_start':0,'window_end':100},{'participant_id':'P','night_index':2,'window_start':99,'window_end':200}]);need(all(i['window_overlap']==1 for i in v),'SYN_OVERLAP')
    log('Q3_S1_SYNTHETIC=PASS C1 M1 LABEL_DELETE_SHIFT_TRUNCATE JOIN S3 OVERLAP OLD_NEW_COVERAGE RAW_REPLAY CHECKPOINT')

def preflight(p,bundle):
    need(p.name=='NCHU_5090_A02' and p==Path.cwd().resolve(),'WORKSPACE_MISMATCH '+str(p))
    for rel,h in read(bundle/'context_sha256.json').items():checked(p/rel,h)
    for rel,h in read(bundle/'accepted_locks.json').items():checked(p/rel,h)
    for rel in ('outputs/T01/night_manifest_bidsleep.csv','outputs/T01/label_mapping_bidsleep.csv','outputs/T01/label_mapping_sleepaccel.csv','logs/DEVIATION_LOG.md','outputs/T02/p0_verified_sources_a1.json'):
        checked(p/rel)
    # Only hash legacy outputs; never decode seals.
    a=historical(p);log('Q3_HISTORICAL_PROTECTED_PREFLIGHT=PASS files='+str(len(a)))
    return a

def sources(p):
    shared=p.parent/'Shared_Data';rs,mapping=s1.check_t01(p);rs=sorted(rs,key=key)
    old,_=qc.load_windows(p/'outputs/T02/windows_bidsleep.csv');old={key(r):r for r in old}
    cm={key(r):r for r in rows(p/'outputs/T02/epoch_build_manifest.csv')};need(len(cm)==N and set(cm)==set(old)=={key(r) for r in rs},'ACCEPTED_KEYS_MISMATCH')
    reg=s1.get_raw_files(shared,rs);p0=read(p/'outputs/T02/p0_verified_sources_a1.json');out={}
    for rel,(f,h) in sorted(reg.items()):
        need(rel in p0 and p0[rel]['sha256']==h,'ACCEPTED_P0_RAW_HASH_MISMATCH '+rel)
        out[rel]=checked(f,h)
    log('Q3_RAW_SHA=PASS files='+str(len(out)))
    for r in rs:
        k=key(r);w=old[k];c=cm[k];need(c['source_folder']==r['source_night_folder'] and w['valid_expert']==r['valid_expert'] and w['valid_dreem']==r['valid_dreem'],'T01_P1_P2_IDENTITY '+str(k));need(c['cache_file']==f'{k[0]}_night{k[1]:02d}.npz','P1_CACHE_NAME '+str(k));checked(p/'outputs/T02/cache'/c['cache_file'],c['cache_sha256'])
    need(len(rs)==N and len({r['participant_id'] for r in rs})==47,'BIDSLEEP_COUNTS')
    return rs,mapping,old,cm,out

def stem(r):return f'{r["participant_id"]}_night{int(r["night_index"]):02d}'
def folder_for(p,r):return p.parent/'Shared_Data/raw/BIDSleep_v1.0.1/extracted'/r['participant_id']/r['source_night_folder']
def read_npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def checkpoint_ok(root,marker,token,files):
    if not marker.exists():return False
    d=read(marker);need(d['token']==token and set(d['files'])==set(files),'CHECKPOINT_TOKEN_CONFLICT '+str(marker))
    for f,h in d['files'].items():checked(root/f,h)
    return True

def record_checkpoint(root,marker,token,files):put(marker,jb({'token':token,'files':{f:sha(root/f) for f in files}}))

def watch_rows(ws):
    out=[]
    for w in ws:
        a={k:v for k,v in w.items() if k not in ('t0','search_end','window_start','window_end','hr_first','hr_last','accel_first','accel_last')}
        a.update(search_start_utc=stamp(w['t0']),search_end_utc=stamp(w['search_end']),window_start_utc=stamp(w['window_start']),window_end_utc=stamp(w['window_end']),hr_first_utc=stamp(w['hr_first']),hr_last_utc=stamp(w['hr_last']),accel_first_utc=stamp(w['accel_first']),accel_last_utc=stamp(w['accel_last']),window_hours='' if w['no_window'] else (w['window_end']-w['window_start'])/3600.)
        out.append(a)
    return out

def compare(r,w,old,oldts,packet):
    oldleft=sec(old['window_start_utc']);oldright=sec(old['window_end_utc']);oldt0=sec(old['search_start_utc']);newleft=w['window_start'];newright=w['window_end'];newt0=w['t0']
    need(len(oldts)>0 and np.all(np.diff(oldts)==30),'OLD_P1_GRID_INVALID '+stem(r))
    oldg=oldts[(oldts>=oldleft-1e-6)&(oldts+30<=oldright+1e-6)] if oldleft is not None else np.empty(0)
    oldexpected=lattice(float(oldts[0]),oldleft,oldright);newexpected=lattice(newt0,newleft,newright);newg=packet['primary_epoch'];need(np.array_equal(newg,newexpected),'NEW_GRID_MISSING '+stem(r))
    def diff(a,b):return None if a is None or b is None else b-a
    ds=diff(oldleft,newleft);de=diff(oldright,newright);dt0=diff(oldt0,newt0)
    olddur=None if oldleft is None else oldright-oldleft;newdur=None if newleft is None else newright-newleft
    dd=diff(olddur,newdur);changed=(oldleft is None)!=(newleft is None) or any(x is not None and abs(x)>60 for x in (ds,de,dd))
    oldflag=bool(int(old['no_window']) or int(old['window_overlap']));newflag=bool(w['no_window'] or w['window_overlap'])
    oe=r['valid_expert']=='YES' and not oldflag;ne=r['valid_expert']=='YES' and not newflag;od=oe and r['valid_dreem']=='YES';nd=ne and r['valid_dreem']=='YES'
    return dict(participant_id=r['participant_id'],night_index=int(r['night_index']),source_night_folder=r['source_night_folder'],old_t0_utc=stamp(oldt0),new_t0_utc=stamp(newt0),t0_change_s=dt0,old_window_start_utc=stamp(oldleft),new_window_start_utc=stamp(newleft),start_change_s=ds,old_window_end_utc=stamp(oldright),new_window_end_utc=stamp(newright),end_change_s=de,old_duration_s=olddur,new_duration_s=newdur,duration_change_s=dd,old_grid_phase_utc=stamp(oldts[0]),new_grid_phase_utc=stamp(newt0),old_grid_epochs=len(oldg),old_expected_full_epochs=len(oldexpected),old_missing_epochs=len(oldexpected)-len(oldg),new_grid_epochs=len(newg),new_expected_full_epochs=len(newexpected),new_missing_epochs=0,new_partial_edge_s=None if newdur is None else newdur-30*len(newg),old_no_window=int(old['no_window']),new_no_window=w['no_window'],old_window_overlap=int(old['window_overlap']),new_window_overlap=w['window_overlap'],valid_expert=r['valid_expert'],valid_dreem=r['valid_dreem'],old_eligible_expert=int(oe),new_eligible_expert=int(ne),old_eligible_dreem=int(od),new_eligible_dreem=int(nd),eligibility_changed=int(oe!=ne or od!=nd),window_changed_gt60s=int(changed),t0_changed_gt60s=int(dt0 is not None and abs(dt0)>60))

def cohorts(rr):
    result={}
    for tag,source,minn in [('ALL_EXPERT','expert',1),('MAIN','expert',4),('S1_EXPERT_GE5','expert',5),('S2_DREEM_GE4','dreem',4),('M3','expert',4),('S3_DREEM_WINDOW','expert',4)]:
        sets={}
        for prefix in ('old','new'):
            selected=[r for r in rr if r[f'{prefix}_eligible_{source}']];counts=Counter(r['participant_id'] for r in selected);people={k for k,v in counts.items() if v>=minn};nights={(r['participant_id'],r['night_index']) for r in selected if r['participant_id'] in people};sets[prefix]=(people,nights)
        op,on=sets['old'];nppl,nn=sets['new'];result[tag]={'old_people':len(op),'old_nights':len(on),'new_people':len(nppl),'new_nights':len(nn),'people_added':sorted(nppl-op),'people_removed':sorted(op-nppl),'nights_added':[list(k) for k in sorted(nn-on)],'nights_removed':[list(k) for k in sorted(on-nn)],'label':'REFERENCE_CONDITIONAL_SENSITIVITY' if tag=='S3_DREEM_WINDOW' else 'POST_OUTCOME_SENSITIVITY' if tag=='M3' else 'POST_OUTCOME_CORRECTION'}
    need((result['ALL_EXPERT']['old_people'],result['ALL_EXPERT']['old_nights'])==(47,237),'OLD_ALL_COHORT_MISMATCH');need((result['MAIN']['old_people'],result['MAIN']['old_nights'])==(41,221),'OLD_MAIN_COHORT_MISMATCH');need((result['S1_EXPERT_GE5']['old_people'],result['S1_EXPERT_GE5']['old_nights'])==(29,173),'OLD_S1_COHORT_MISMATCH')
    return result

def stage(p,bundle,out,runkey):
    apis(p);s1.check_environment();rs,mapping,old,cm,raw=sources(p)
    need(runkey==make_key(p,bundle,raw),'STAGE_RUN_KEY_MISMATCH');root=out/'publish';work=out/'work';work.mkdir(parents=True,exist_ok=True);root.mkdir(parents=True,exist_ok=True)
    synthetic(work);ws=[];evidence=[];reused=0
    # Phase 1: watch-only packets and label-invariance tests; no join or conditional features.
    for i,r in enumerate(rs,1):
        pid,night=key(r);st=stem(r);folder=folder_for(p,r);rel=f'{pid}/{r["source_night_folder"]}/';token=digest(jb({'run':runkey,'night':[pid,night],'watch_sha':[raw[rel+'hr.csv'],raw[rel+'motion.csv']],'label_test_sha':raw[rel+'labels.mat']}));names=[f'watch/{st}.json',f'watch/{st}.npz',f'invariance/{st}.json'];mark=work/(st+'_watch_complete.json')
        if checkpoint_ok(root,mark,token,names):reused+=1;w=read(root/names[0]);ev=read(root/names[2]);need(all(ev['variants'][k]=='PASS' for k in ('deleted','shifted','truncated')),'CHECKPOINT_INVARIANCE_FAIL')
        else:
            origin=sec(r['labels_start_utc']);mode=os.environ.get('PYTHONHASHSEED')
            need(mode in ('1','12345'),'INVALID_T7_SEED')
            prepared=watch_inputs(folder) if mode=='1' else prepared_under_mutation(folder,origin,work,('deleted','shifted','truncated')[(i-1)%3])
            w,a=watch_packet(folder,pid,night,prepared);blobs=bytes_watch(w,a)
            # All nights replay the same numerical window/grid/feature kernel under each physical MAT mutation.
            # First night also independently reloads raw watch CSVs for all three mutations (no primitive reuse).
            ev={'participant_id':pid,'night_index':night,'variants':real_test(folder,pid,night,prepared,blobs,sec(r['labels_start_utc']),work,full=(i==1)), 'raw_pipeline_reloaded_for_each_mutation':i==1,'window_sha256':digest(blobs[0]),'feature_sha256':digest(blobs[1])}
            put(root/names[0],blobs[0]);put(root/names[1],blobs[1]);put(root/names[2],jb(ev));record_checkpoint(root,mark,token,names)
        ws.append(w);evidence.append(ev)
        if i%10==0 or i==N:log(f'Q3_S1_WATCH={i}/{N} reused={reused}')
    need(len(evidence)==N and sum(e['raw_pipeline_reloaded_for_each_mutation'] for e in evidence)==1,'REAL_INVARIANCE_COVERAGE');log('Q3_S1_LABEL_INVARIANCE=PASS nights=253 mutations=759 full_raw_replay_nights=1')
    ws=overlap(ws);by={key(w):w for w in ws};put(root/'watch_windows.csv',cb(watch_rows(ws)))
    put(root/'label_invariance.json',jb({'status':'PASS','nights':N,'mutation_count':3*N,'full_raw_replay_nights':1,'synthetic':'PASS','tests':evidence,'scope':'watch primary geometry/grid/features, same watch cache used by S1/S2; S3 excluded per ADD1','cross_seed_raw_test':'seed 1 original raw folder; seed 12345 raw sensor links with deleted/shifted/truncated labels assigned cyclically by fixed sorted night ordinal; T7 must match all watch outputs'}))
    # Phase 2: independent reference joins; primary watch files never changed.
    compare_rows=[];cond_rows=[];cache_manifest=[];reused=0
    for i,r in enumerate(rs,1):
        pid,night=key(r);st=stem(r);w=by[(pid,night)];folder=folder_for(p,r);packet=read_npz(root/f'watch/{st}.npz');p1=cm[(pid,night)];oldpath=p/'outputs/T02/cache'/p1['cache_file'];oldw=old[(pid,night)];rel=f'{pid}/{r["source_night_folder"]}/';token=digest(jb({'run':runkey,'watch_sha':sha(root/f'watch/{st}.npz'),'label_sha':raw[rel+'labels.mat'],'p1_sha':p1['cache_sha256']}));names=[f'joins/{st}.npz',f'conditional/{st}.npz',f'conditional/{st}.json',f'comparison/{st}.json'];mark=work/(st+'_join_complete.json')
        if checkpoint_ok(root,mark,token,names):reused+=1;co=read(root/names[2]);rr=read(root/names[3])
        else:
            labelmat=loadmat(folder/'labels.mat',variable_names=['expert_label','dreem_label']);origin=sec(r['labels_start_utc']);need(origin is not None,'T01_LABEL_START_MISSING '+st)
            native={}
            with np.load(oldpath,allow_pickle=False) as z:
                oldts=z['epoch_start_utc'].copy();need(abs(float(oldts[0])-origin)<=1e-6,'T01_P1_ORIGIN_MISMATCH '+st)
                for name in ('expert_label','dreem_label'):
                    v=s1.map_labels(np.asarray(labelmat[name],dtype=float).ravel(),mapping,name);prev=z[name];need(len(v)<=len(prev) and np.array_equal(v,prev[:len(v)]) and np.all(prev[len(v):]==-1),'NATIVE_REFERENCE_MISMATCH '+st+' '+name);native[name]=v
            rr=compare(r,w,oldw,oldts,packet)
            if rr['old_eligible_expert']:
                actual=p/'outputs/T02/cache/a4_features'/(st+'.npz');meta=p/'outputs/T02/cache/a4_features'/(st+'.json');checked(actual,read(meta)['output_sha256']);
                with np.load(actual,allow_pickle=False) as z:
                    left=sec(oldw['window_start_utc']);right=sec(oldw['window_end_utc']);need(np.array_equal(z['primary_epoch'],oldts[(oldts>=left-1e-6)&(oldts+30<=right+1e-6)]),'ACCEPTED_A4_GRID_MISMATCH '+st)
            left,right,cond=conditional(folder,w,packet,origin,native['dreem_label'])
            need((left is None)==(not bool(oldw['sensitivity_start_utc'])) and (right is None)==(not bool(oldw['sensitivity_end_utc'])),'DREEM_WINDOW_EXISTENCE_CHANGED '+st)
            if left is not None:need(abs(left-sec(oldw['sensitivity_start_utc']))<=1e-6 and abs(right-sec(oldw['sensitivity_end_utc']))<=1e-6,'DREEM_WINDOW_DEFINITION_CHANGED '+st)
            joined={'label_origin_utc':np.asarray(origin,dtype=float)}
            for name,v in native.items():
                joined['native_'+name]=v
                for typ,g in [('primary',packet['primary_epoch']),('sensitivity',cond['sensitivity_epoch'])]:
                    ix,y,inside=join(g,origin,v);joined[f'{typ}_{name}_index']=ix;joined[f'{typ}_{name}_y']=y;joined[f'{typ}_{name}_in_native_span']=inside
            co={'participant_id':pid,'night_index':night,'label':'REFERENCE_CONDITIONAL_SENSITIVITY','sensitivity_start_utc':stamp(left),'sensitivity_end_utc':stamp(right),'epochs':len(cond['sensitivity_epoch']),'expected_full_epochs':len(lattice(w['t0'],left,right)) if not w['no_window'] else 0,'primary_baseline_source':'watch primary only','eligible_expert':rr['new_eligible_expert']}
            need(co['epochs']==co['expected_full_epochs'],'S3_GRID_INCOMPLETE '+st);need(not rr['new_eligible_expert'] or co['epochs']>0,'S3_ELIGIBLE_WINDOW_MISSING '+st)
            put(root/names[0],npzb(joined));put(root/names[1],npzb(cond));put(root/names[2],jb(co));put(root/names[3],jb(rr));record_checkpoint(root,mark,token,names)
        compare_rows.append(rr);cond_rows.append(co);cache_manifest.append({'participant_id':pid,'night_index':night,'watch_npz':f'watch/{st}.npz','watch_sha256':sha(root/f'watch/{st}.npz'),'watch_json_sha256':sha(root/f'watch/{st}.json'),'reference_join_npz':names[0],'reference_join_sha256':sha(root/names[0]),'conditional_npz':names[1],'conditional_sha256':sha(root/names[1]),'raw_hr_sha256':raw[rel+'hr.csv'],'raw_motion_sha256':raw[rel+'motion.csv'],'raw_labels_sha256':raw[rel+'labels.mat']})
        if i%10==0 or i==N:log(f'Q3_S1_REFERENCE_JOIN={i}/{N} reused={reused}')
    need(all(r['old_missing_epochs']>=0 and r['new_missing_epochs']==0 for r in compare_rows),'GRID_COUNT_CONFLICT')
    eligible_old=[r for r in compare_rows if r['old_eligible_expert']];oldmissing=[r for r in eligible_old if r['old_missing_epochs']];need(len(oldmissing)==27 and sum(r['old_missing_epochs'] for r in eligible_old)==1437,'Q2_OLD_MISSING_EPOCH_REPRODUCTION_MISMATCH')
    ch=[r for r in compare_rows if r['window_changed_gt60s']];ec=[r for r in compare_rows if r['eligibility_changed']];cs=cohorts(compare_rows)
    counts_old=Counter(r['participant_id'] for r in compare_rows if r['old_eligible_expert']);counts_new=Counter(r['participant_id'] for r in compare_rows if r['new_eligible_expert'])
    for r in compare_rows:
        r['old_main_cohort_night']=int(r['old_eligible_expert'] and counts_old[r['participant_id']]>=4);r['new_main_cohort_night']=int(r['new_eligible_expert'] and counts_new[r['participant_id']]>=4)
    put(root/'t0_changed_gt60s.csv',cb([r for r in compare_rows if r['t0_changed_gt60s']],list(compare_rows[0])))
    put(root/'main_membership_changed.csv',cb([r for r in compare_rows if r['old_main_cohort_night']!=r['new_main_cohort_night']],list(compare_rows[0])))
    put(root/'old_new_nights.csv',cb(compare_rows));put(root/'nights_changed_gt60s.csv',cb(ch,list(compare_rows[0])));put(root/'eligibility_changed.csv',cb(ec,list(compare_rows[0])));put(root/'conditional_windows.csv',cb(cond_rows));put(root/'cache_manifest.csv',cb(cache_manifest));put(root/'cohort_changes.json',jb(cs))
    # Preserve old QC gates: clamp and near-full descriptive only; stop on other violations.
    valid=[w for w in ws if old[key(w)]['valid_expert']=='YES'];flag=sum(bool(w['no_window'] or w['window_overlap']) for w in valid);short=sum(w['real_valid_hours']<3 for w in valid);gates=[]
    if flag/len(valid)>.10:gates.append('WINDOW_FLAG_RATE_EXCEEDS_10_PERCENT')
    if cs['MAIN']['new_people']<25:gates.append('MAIN_COHORT_GE4_BELOW_25')
    if short/len(valid)>.10:gates.append('REAL_VALID_LT3H_RATE_EXCEEDS_10_PERCENT')
    summary={'status':'FAIL' if gates else 'PASS','nights':N,'nights_changed':len(ch),'eligibility_changed':len(ec),'label_invariance':'PASS','old_eligible_missing_nights':len(oldmissing),'old_eligible_missing_epochs':1437,'new_missing_epochs':0,'old_qc_gates_failed':gates,'valid_expert_nights':len(valid),'window_flagged_valid_expert':flag,'short_support_valid_expert':short,'cohort_main':cs['MAIN'],'scope':'S1 only; no training/prediction/endpoint computation; M3/S3 models deferred','run_key':runkey}
    put(root/'summary.json',jb(summary));put(out/'complete.json',jb(inventory(root)));log('Q3_S1_STAGE_COMPLETE='+summary['status'])

def make_key(p,bundle,raw):
    return digest(jb({'code':sha(bundle/'src/q3/q3_s1.py'),'spec':sha(bundle/SPEC),'context':sha(bundle/'context_sha256.json'),'locks':sha(bundle/'accepted_locks.json'),'raw':raw,'t01':{f:sha(p/'outputs/T01'/f) for f in ('night_manifest_bidsleep.csv','label_mapping_bidsleep.csv')},'p1':sha(p/'outputs/T02/epoch_build_manifest.csv')}))

def execute(p,bundle):
    before=None;hist=None;raw=None;raw_registry_hash=None;prot='0/NA';status='FAIL';n=0;ch='NA';ec='NA';inv='FAIL';t7='NOT_RUN';loghash=None
    try:
        hist=preflight(p,bundle);before=snapshot(p);prot=f'{len(before)}/{len(before)}';out=p/'outputs/Q3/S1';out.mkdir(parents=True,exist_ok=True)
        put(out/'protected_before.json',jb(before));h,loghash=lock(p,bundle)
        for rel in ('__init__.py','q3_s1.py'):put(p/'src/q3'/rel,(bundle/'src/q3'/rel).read_bytes())
        apis(p);s1.check_environment();synthetic(out/'selftest');raw_registry_hash=checked(p.parent/'Shared_Data/raw/BIDSleep_v1.0.1/SHA256SUMS.txt');rs,mp,old,cm,raw=sources(p);rk=make_key(p,bundle,raw);put(out/'input_manifest.json',jb({'run_key':rk,'raw_sha256':raw,'context_sha256':read(bundle/'context_sha256.json'),'accepted_locks':read(bundle/'accepted_locks.json'),'spec_sha256':h,'t01_sha256':{f:sha(p/'outputs/T01'/f) for f in ('night_manifest_bidsleep.csv','label_mapping_bidsleep.csv')}}))
        roots=[]
        for seed in (1,12345):
            st=out/'_staging'/rk[:20]/f'seed_{seed}';st.mkdir(parents=True,exist_ok=True);done=st/'complete.json'
            if done.exists():need(read(done)==inventory(st/'publish'),'STAGE_REUSE_SHA_MISMATCH '+str(seed));log('Q3_S1_SEED_REUSED='+str(seed))
            else:subprocess.run([sys.executable,str(p/'src/q3/q3_s1.py'),'--project',str(p),'--bundle',str(bundle),'--stage',str(st),'--runkey',rk],cwd=p,env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1'},check=True)
            roots.append(st/'publish')
        a,b=map(inventory,roots);need(a and a==b,'T7_BYTE_MISMATCH '+str(sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k))[:20]));t7=f'{len(a)}/{len(a)}';log('Q3_S1_T7=PASS files='+t7)
        summary=read(roots[0]/'summary.json');n=summary['nights'];ch=summary['nights_changed'];ec=summary['eligibility_changed'];inv=summary['label_invariance'];need(snapshot(p)==before,'PROTECTED_CHANGED_PREPUBLICATION');need(sha(p/'plan'/SPEC)==h and sha(p/'logs/DEVIATION_LOG.md')==loghash,'LOCK_OR_LOG_CHANGED')
        for rel in sorted(a):put(out/rel,(roots[0]/rel).read_bytes())
        put(out/'t7_manifest.json',jb({'seeds':[1,12345],'byte_identical':True,'files':a}));status=summary['status']
    except Exception as e:traceback.print_exc();log('Q3_S1_ERROR='+str(e))
    finally:
        if before is not None:
            try:
                after=snapshot(p);same=sum(after.get(k)==v for k,v in before.items());prot=f'{same}/{len(before)}';need(after==before,'PROTECTED_POST_MISMATCH');need(historical(p)==hist,'HISTORICAL_POST_MISMATCH');put(p/'outputs/Q3/S1/protected_after.json',jb(after));log('Q3_PROTECTED_POST=PASS files='+prot)
                if loghash is not None:need(sha(p/'logs/DEVIATION_LOG.md')==loghash,'DEVIATION_LOG_CHANGED')
                if raw is not None:
                    rawbase=p.parent/'Shared_Data/raw/BIDSleep_v1.0.1';checked(rawbase/'SHA256SUMS.txt',raw_registry_hash)
                    for rel,hh in sorted(raw.items()):checked(rawbase/'extracted'/rel,hh)
                    log('Q3_RAW_POST=PASS files='+str(len(raw)))
            except Exception as e:log('Q3_POST_ERROR='+str(e));status='FAIL'
        log('TRAINING=NONE PREDICTIONS=NONE TST_DELTA3=NOT_COMPUTED DOWNLOAD=NONE')
        log(f'Q3_S1={status} NIGHTS={n} NIGHTS_CHANGED={ch} ELIGIBILITY_CHANGED={ec} LABEL_INVARIANCE_TEST={inv} T7={t7} PROTECTED={prot}')
    return 0 if status=='PASS' else 40

def main():
    a=argparse.ArgumentParser();a.add_argument('--project',required=True,type=Path);a.add_argument('--bundle',required=True,type=Path);a.add_argument('--stage',type=Path);a.add_argument('--runkey');a.add_argument('--self-test',action='store_true');args=a.parse_args();p=args.project.resolve();bundle=args.bundle.resolve()
    if args.self_test:
        apis(p)
        with tempfile.TemporaryDirectory() as t:synthetic(Path(t))
        return 0
    if args.stage:stage(p,bundle,args.stage.resolve(),args.runkey);return 0
    return execute(p,bundle)
if __name__=='__main__':sys.exit(main())
