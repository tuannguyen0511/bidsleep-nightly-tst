"""R6A: source-faithful SLAMSS-IFS architecture, ADD1 inference policy."""
import hashlib,json,os,random,re,subprocess,sys,time,traceback,importlib.util
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
def sibling(name):
    spec=importlib.util.spec_from_file_location(name,HERE/(name+'.py')); m=importlib.util.module_from_spec(spec); sys.modules[name]=m; spec.loader.exec_module(m); return m
I=sibling('r6a_inputs'); M=sibling('SLAMSS_IFS_Model'); X=sibling('r6a_m2_export')
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from r6a_inputs import need,sha,put,check,SEED,PROJECT,ORDER,BASE
SEQ=1200; BATCH=20; EPOCHS=500; LR=.00015

def jr(p): return json.loads(p.read_text(encoding='utf-8-sig'))
def same(p,x):
    if p.exists(): need(jr(p)==x,'RESUME_CONFLICT '+str(p))
    else: put(p,x)
def text(p,s):
    if p.exists(): need(p.read_text(encoding='utf-8')==s,'RESUME_TEXT_CONFLICT '+str(p))
    else:
        with p.open('x',encoding='utf-8',newline='\n') as f: f.write(s)
def csvout(p,rows):
    with p.open('x',encoding='utf-8',newline='') as f: pd.DataFrame(rows).to_csv(f,index=False,lineterminator='\n')
def seed():
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
def configure():
    torch.set_num_threads(1); torch.backends.cudnn.deterministic=True; torch.backends.cudnn.benchmark=False; torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False; torch.use_deterministic_algorithms(True,warn_only=True)
def model(device):
    a=M.Attention(96,96); e=M.Encoder(2,2,96,96,0.); d=M.Decoder(4,4,96,96,0.,a)
    return M.CNN().to(device),M.Seq2Seq(e,d,str(device)).to(device)
def norm(v):
    v=np.asarray(v,dtype=float).ravel(); s=v.std(); return np.zeros_like(v) if s==0 else (v-v.mean())/s
def load(path):
    a=I.load_packet(path); y,mask=I.map_labels(a['stg_cor_cln']); x=np.column_stack([norm(a['hr']/60),norm(a['act'])]).astype(np.float32); aux=np.column_stack([np.asarray(a[k]).ravel() for k in ('hz','clock','time')]+[a['hr2'][j]/60 for j in range(2)]).astype(np.float32); need(np.isfinite(x).all() and np.isfinite(aux).all(),'NORMALIZATION_NONFINITE'); return x,aux,y,mask,a
def crop(data,n=SEQ):
    x,a,y,m,_=data; l=min(len(y),n); xx=np.zeros((n*30,2),np.float32); aa=np.zeros((n,5),np.float32); yy=np.zeros(n,np.int64); mm=np.zeros(n,bool); xx[:l*30]=x[:l*30]; aa[:l]=a[:l]; yy[:l]=y[:l]; mm[:l]=m[:l]; return xx,aa,yy,mm

def lossfun(logits,y,mask):
    # Notebook RCCLoss weights, signs, CE + 0.01*RW, and sum reduction.
    fr=[.0878,.4636,.1940,.2548]; co=[16433.,63668.,25685.,32015.]; l=logits.reshape(-1,4); y=y.reshape(-1); mask=mask.reshape(-1); kw=dict(device=l.device,dtype=l.dtype)
    fn=torch.diag(torch.tensor([1/x for x in fr],**kw)); fp=torch.tensor([[0. if i==j else (co[i]/co[j])**.5*(1. if i==0 else .5) for j in range(4)] for i in range(4)],**kw); p=l.softmax(1).clamp(1e-5,1-1e-5); oh=F.one_hot(y,4).to(l.dtype); rw=.25*(oh@fn)*p.log()+.5*(oh@fp)*(1-p).log(); return (F.cross_entropy(l,y,reduction='none')*mask).sum()-.01*(rw*mask[:,None]).sum()
def tensor(a,d,t): return torch.as_tensor(a,device=d,dtype=t).unsqueeze(0)
def forward(c,m,x,a,y,d,reference):
    xx=tensor(x,d,torch.float32); aa=tensor(a,d,torch.float32); dummy=y if reference else np.zeros(len(y),dtype=np.int64); trg=F.one_hot(tensor(dummy,d,torch.long),4).float(); return m(c(xx,aa),xx,trg,0.0)
def step(c,m,arrays,d):
    x,a,y,mask=arrays; z=forward(c,m,x,a,y,d,True); loss=lossfun(z,tensor(y,d,torch.long),tensor(mask,d,torch.bool)); need(bool(torch.isfinite(loss)),'NONFINITE_LOSS'); loss.backward(); return float(loss.detach().cpu())
def step_batch(c,m,arrays,d):
    x,a,y,mask=map(np.stack,zip(*arrays)); xx=torch.as_tensor(x,device=d,dtype=torch.float32); aa=torch.as_tensor(a,device=d,dtype=torch.float32); yy=torch.as_tensor(y,device=d,dtype=torch.long); mm=torch.as_tensor(mask,device=d,dtype=torch.bool); trg=F.one_hot(yy,4).float(); logits=m(c(xx,aa),xx,trg,0.0); loss=lossfun(logits,yy,mm); need(bool(torch.isfinite(loss)),'NONFINITE_BATCH_LOSS'); loss.backward(); return float(loss.detach().cpu())
def probe_microbatch(d,preferred=None):
    # Same 1200-epoch graph and backward pass as training; no real data, no weights reused.
    import gc
    for b in ([preferred] if preferred is not None else [4,2,1]):
        seed(); c=m=None; success=False
        try:
            c,m=model(d); c.train(); m.train(); r=np.random.default_rng(SEED); z=[(r.normal(size=(SEQ*30,2)).astype(np.float32),r.normal(size=(SEQ,5)).astype(np.float32),np.arange(SEQ)%4,np.ones(SEQ,bool)) for _ in range(b)]; torch.cuda.reset_peak_memory_stats(d); value=step_batch(c,m,z,d); torch.cuda.synchronize(d); peak=torch.cuda.max_memory_allocated(d); success=True; print(f'GPU_FULL_LENGTH_PROBE=PASS MICRO_BATCH={b} LOSS={value} PEAK_MIB={peak/2**20:.2f}',flush=True)
        except torch.cuda.OutOfMemoryError:
            print(f'GPU_FULL_LENGTH_PROBE=OOM MICRO_BATCH={b}',flush=True)
        finally:
            del c,m; gc.collect(); torch.cuda.empty_cache()
        if success: return b
    raise RuntimeError('FULL_LENGTH_GPU_BACKWARD_PROBE_FAILED')
def predict(c,m,data,d,reference=False):
    x,a,y,_,_=data; n=len(y)
    def sub(lo,hi):
        p=forward(c,m,x[lo*30:hi*30],a[lo:hi],y[lo:hi],d,reference).softmax(-1)[0].cpu().numpy(); need(p.shape==(hi-lo,4) and np.isfinite(p).all(),'PRED_NONFINITE'); return p
    with torch.no_grad():
        try: return sub(0,n),False
        except (RuntimeError,ValueError) as e:
            if n<=SEQ: raise
            print('FULL_LENGTH_FALLBACK='+str(e)[:250],flush=True)
        if d.type=='cuda': torch.cuda.empty_cache()
        need(n<=2*SEQ,'CHUNK_COVERAGE'); p=np.zeros((n,4)); count=np.zeros(n)
        for lo in (0,n-SEQ): p[lo:lo+SEQ]+=sub(lo,lo+SEQ); count[lo:lo+SEQ]+=1
        need((count>0).all(),'CHUNK_COVERAGE'); return (p/count[:,None]).astype(np.float32),True

def cf(y,p,k):
    y=np.asarray(y,dtype=int); p=np.asarray(p,dtype=int); need(len(y)==len(p) and np.isin(y,range(k)).all() and np.isin(p,range(k)).all(),'METRIC_CLASS'); return np.bincount(k*y+p,minlength=k*k).reshape(k,k)
def metrics(a):
    a=np.asarray(a,dtype=np.int64); n=int(a.sum()); need(n>0,'NO_SCORED_EPOCHS'); acc=float(np.trace(a)/n); pe=float(a.sum(0)@a.sum(1))/n**2; out={'n_epochs':n,'accuracy':acc,'kappa':(acc-pe)/(1-pe) if pe!=1 else None,'confusion':a.tolist()}
    if len(a)==2: out.update(sensitivity=float(a[1,1]/a[1].sum()) if a[1].sum() else None,specificity=float(a[0,0]/a[0].sum()) if a[0].sum() else None)
    return out
def collapse(a): return np.array([[a[0,0],a[0,1:].sum()],[a[1:,0].sum(),a[1:,1:].sum()]])
def cpu(m): return {k:v.detach().cpu().clone() for k,v in m.state_dict().items()}
def save_state(p,s):
    with p.open('xb') as f: torch.save(s,f); f.flush(); os.fsync(f.fileno())
    put(p.with_suffix('.pt.json'),{'sha256':sha(p)})
def state(p):
    check(p,jr(p.with_suffix('.pt.json'))['sha256']); return torch.load(p,map_location='cpu',weights_only=False)
def validate(c,m,paths,d):
    c.eval(); m.eval(); a=np.zeros((4,4),np.int64)
    for p in paths:
        z=load(p); pr,_=predict(c,m,z,d); y,mask=z[2:4]; a+=cf(y[mask],pr.argmax(1)[mask],4)
    return metrics(a)['accuracy']
def train_fold(k,fold,paths,d,micro):
    tr=[p for p in paths if p.stem.split('_night')[0] in fold[0]]; va=[p for p in paths if p.stem.split('_night')[0] in fold[1]]; need(len(tr)>=BATCH and va,'TRAIN_VAL_COUNTS'); seed(); c,m=model(d); out=HERE/'checkpoints'; final=out/f'fold{k}.pt'; work=out/f'fold{k}_progress'; work.mkdir(exist_ok=True)
    if final.exists():
        s=state(final); need(s['fold']==k and s['epoch_completed']==EPOCHS and s['microbatch']==micro,'FINAL_CHECKPOINT_CONFLICT'); c.load_state_dict(s['cnn']); m.load_state_dict(s['model']); return c,m,s['best_accuracy'],s['best_epoch']
    start=0; best=-1.; be=0; bs=None; good=sorted(p for p in work.glob('epoch*.pt') if p.with_suffix('.pt.json').is_file())
    if good:
        s=state(good[-1]); need(s['fold']==k and s['microbatch']==micro,'RESUME_FOLD'); start=s['epoch']; c.load_state_dict(s['cnn']); m.load_state_dict(s['model']); best=s['best_accuracy']; be=s['best_epoch']; bs=s['best_state']; random.setstate(s['py_rng']); np.random.set_state(s['np_rng']); torch.set_rng_state(s['torch_rng']); torch.cuda.set_rng_state_all(s['cuda_rng']); print(f'FOLD={k} RESUME_EPOCH={start}',flush=True)
    for e in range(start,EPOCHS):
        c.train(); m.train(); o1=torch.optim.Adam(c.parameters(),lr=LR); o2=torch.optim.Adam(m.parameters(),lr=LR); perm=torch.randperm(len(tr)).tolist(); loss=0.
        for j in range(len(tr)//BATCH):
            o1.zero_grad(set_to_none=True); o2.zero_grad(set_to_none=True)
            # Effective batch=20, summed gradients, PC-probed microbatch.
            ids=perm[j*BATCH:(j+1)*BATCH]
            for offset in range(0,BATCH,micro): loss+=step_batch(c,m,[crop(load(tr[i])) for i in ids[offset:offset+micro]],d)
            o1.step(); o2.step()
        a=validate(c,m,va,d)
        if a>best: best=a; be=e+1; bs={'cnn':cpu(c),'model':cpu(m)}
        s={'fold':k,'microbatch':micro,'epoch':e+1,'cnn':cpu(c),'model':cpu(m),'best_accuracy':best,'best_epoch':be,'best_state':bs,'py_rng':random.getstate(),'np_rng':np.random.get_state(),'torch_rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all()}; i=0; p=work/f'epoch{e+1:04d}_{i:03d}.pt'
        while p.exists() or p.with_suffix('.pt.json').exists(): i+=1; p=work/f'epoch{e+1:04d}_{i:03d}.pt'
        save_state(p,s); check(p,jr(p.with_suffix('.pt.json'))['sha256'])
        for old in good: old.unlink(); old.with_suffix('.pt.json').unlink()
        good=[p]; print(f'FOLD={k} EPOCH={e+1}/500 LOSS_SUM={loss:.8g} VAL_ACC={a:.8f} BEST={best:.8f}',flush=True)
    need(bs is not None,'NO_BEST'); s={'fold':k,'microbatch':micro,'epoch_completed':EPOCHS,'best_accuracy':best,'best_epoch':be,**bs}; save_state(final,s); c.load_state_dict(s['cnn']); m.load_state_dict(s['model']); return c,m,best,be
def m2_frames(root,by,split,hashes):
    ck,frames=X.validate(root,HERE/'m2_export'); result={}
    hashes[BASE+'/m2_export/check.json']=sha(HERE/'m2_export/check.json')
    for k,d in sorted(frames.items()):
        v=ck['folds'][str(k)]; hashes[v['source']]=v['source_sha256']; hashes[BASE+'/m2_export/'+v['npz']]=v['npz_sha256']
        need(set(d.participant_id)==set(split[k][2]) and np.isin(d.pred_sleep,[0,1]).all(),'M2_FOLD_CLASS')
        for (pid,night,v),g in d.groupby(['participant_id','night_index','window_type'],sort=True):
            key=(pid,int(night),v); need(key not in result and key[:2] in by,'M2_EXTRA_NIGHT'); g=g.sort_values('epoch_utc'); t=g.epoch_utc.to_numpy(float); need(np.all(np.diff(t)>0),'M2_DUPLICATE_EPOCH'); result[key]=(t,g.pred_sleep.to_numpy(int))
    need(set(result)=={(*key,v) for key in by for v in ('watch_primary','dreem_sensitivity')},'M2_COVERAGE'); return result

def matched(data,m2,v):
    _,_,y,mask,a=data; g=a['epoch_utc'].ravel(); t,p=m2
    if v=='WIN': need(len(t)==len(g) and np.allclose(t,g,atol=1e-6,rtol=0),'WIN_GRID'); ix=np.arange(len(g))
    else:
        ix=np.floor((t+15-g[0])/30).astype(int); keep=(ix>=0)&(ix<len(g)); ix=ix[keep]; p=p[keep]; need(len(np.unique(ix))==len(ix),'LAB_NATIVE_DUPLICATE')
    keep=mask[ix]; return ix[keep],p[keep]
def m2_replay(by,m2):
    for (pid,night),r in by.items():
        data=load(HERE/'inputs/WIN'/f'{pid}_night{night:02d}.mat'); matched(data,m2[(pid,night,'watch_primary')],'WIN'); tm=data[4]['tst_count_mask'].ravel().astype(bool); p=m2[(pid,night,'watch_primary')][1]; val=np.count_nonzero((p==1)&tm)*.5; need(abs(val-float(r.TST_watch_min))<=1e-6,'M2_TST_REPLAY '+str((pid,night))+f' actual={val} expected={r.TST_watch_min}')
    print('M2_TST_REPLAY=PASS 237/237',flush=True)
def emit(k,v,c,m,paths,d,by,m2,split):
    fields={x:[] for x in ('participant_id','night_index','epoch_index','epoch_utc','probabilities','label','label_mask','native_inside','native_index','tst_count_mask')}; chunk=[]; short=0; tables={key:np.zeros((4,4) if key.startswith('cf4') else (2,2),np.int64) for key in ('cf4','cf4_ge5h','common','common_ge5h','m2','m2_ge5h')}; released=np.zeros((4,4),np.int64)
    for path in paths:
        pid,night=path.stem.split('_night'); night=int(night); need(pid in split[k][2],'TEST_LEAK'); z=load(path); y,mask,a=z[2:]; p,used=predict(c,m,z,d); n=len(y); pr=p.argmax(1); isshort=n<600; short+=int(isshort)
        if used: chunk.append(path.stem)
        typ='watch_primary' if v=='WIN' else 'dreem_sensitivity'; ix,mp=matched(z,m2[(pid,night,typ)],v); cs={'cf4':cf(y[mask],pr[mask],4),'common':cf(y[ix]>0,pr[ix]>0,2),'m2':cf(y[ix]>0,mp,2)}
        for key,x in cs.items():
            tables[key]+=x
            if not isshort: tables[key+'_ge5h']+=x
        if k==0 and v=='LAB':
            rp,_=predict(c,m,z,d,True); released+=cf(y[mask],rp.argmax(1)[mask],4)
        vals={'participant_id':np.full(n,pid,dtype='U32'),'night_index':np.full(n,night,dtype=np.int16),'epoch_index':np.arange(n,dtype=np.int32),'epoch_utc':a['epoch_utc'].ravel(),'probabilities':p,'label':y.astype(np.int8),'label_mask':mask,'native_inside':a['native_inside'].ravel().astype(bool),'native_index':a['native_index'].ravel().astype(np.int32),'tst_count_mask':a['tst_count_mask'].ravel().astype(bool)}
        for key,x in vals.items(): fields[key].append(x)
    out=HERE/'predictions'/v/f'fold{k}.npz'; payload={key:np.concatenate(x) for key,x in fields.items()}; info={'n_nights':len(paths),'short_nights':short,'chunked_nights':chunk,'released_cf4':released.tolist(),**{key:x.tolist() for key,x in tables.items()}}
    with out.open('xb') as f: np.savez_compressed(f,**payload)
    put(out.with_suffix('.json'),{'sha256':sha(out),'info':info}); return info

def selftest(d,folder):
    t=np.array([0,2,5,8,11,14,17,20,23,26,29,15],float); h=np.column_stack([t,np.r_[np.full(11,60.),600.]]); h=h[np.argsort(h[:,0])]; mo=np.column_stack([np.arange(60.),np.ones(60),np.zeros(60),np.zeros(60)]); hr=np.vstack([h,[31,60],[33,60]])
    a,info=I.sensor_arrays(hr,mo,np.array([0.,30.])); need(info['hr_outliers']==1 and np.allclose(a['hr'],60) and np.allclose(a['hz'],[12/30,2/30]) and np.allclose(a['hr2'][:,0],[105.,np.std(np.r_[np.full(11,60.),600.])]),'SYNTH_A'); zz,_=I.interpolate(np.array([0.,2.,5.]),np.array([50.,54.,60.]),np.arange(6)); need(np.array_equal(zz,np.arange(50,62,2)),'SYNTH_LINEAR')
    n=6; yy=np.arange(6,dtype=np.int8); a={'hr':np.arange(n*30)+50.,'act':np.arange(n*30)+1.,'hr2':np.ones((2,n))*60,'hz':np.ones(n)*.2,'clock':np.ones(n),'time':np.arange(n)/1440,'stg_cor_cln':yy,'epoch_utc':np.arange(n)*30.,'native_inside':np.ones(n,dtype=np.uint8),'native_index':np.arange(n),'tst_count_mask':(yy!=5).astype(np.uint8)}; p=folder/'synthetic.mat'; I.save_mat(p,a); z=load(p); need(np.array_equal(z[2],[0,1,1,2,3,0]) and np.array_equal(z[3],[1,1,1,1,1,0]) and not crop(z,8)[3][-2:].any(),'SYNTH_B')
    # Extra test: outside-native epochs count for TST, unknown inside does not.
    g=np.arange(-30,120,30,dtype=float); t=np.arange(-30,120,dtype=float); hh=np.column_stack([t,np.full(len(t),60.)]); aa=np.column_stack([t,np.ones(len(t)),np.zeros(len(t)),np.zeros(len(t))]); pkt,_=I.make_packet(hh,aa,g,np.array([1,5,0]),0.); need(np.array_equal(pkt['native_inside'],[0,1,1,1,0]) and np.array_equal(pkt['tst_count_mask'],[1,1,0,1,1]) and np.array_equal(pkt['stg_cor_cln'],[5,1,5,0,5]),'SYNTH_TST_MASK')
    # Execute only the pinned released notebook loader class (no notebook training or hard-coded paths).
    import scipy, torch.utils.data as Data
    nb=jr(HERE/'SLAMSS_IFS_Training_Example.ipynb'); source=''.join(nb['cells'][5]['source']); need('class features_dataset' in source,'NOTEBOOK_LOADER_MISSING'); ns={'Data':Data,'np':np,'torch':torch,'scipy':scipy,'random':random}; exec(compile(source,'released_notebook_loader','exec'),ns); cls=ns['features_dataset']; original=object.__new__(cls); original.night=[str(p)]; original.mode=2; ox,oy,oh,on,om,oa=original[0]; need(on==6 and np.array_equal(oy[:6,0].numpy(),z[2]) and np.array_equal(om[:6,0].numpy(),z[3]) and np.allclose(ox[:180].numpy(),z[0]) and np.allclose(oa[:6].numpy(),z[1]),'NOTEBOOK_LOADER_ROUNDTRIP'); original.mode=1; tx,ty,th,tm,ta=original[0]; need(np.array_equal(ty[:6,0].numpy(),z[2]) and np.array_equal(tm[:6,0].numpy(),z[3]),'NOTEBOOK_TRAIN_LOADER_ROUNDTRIP')
    people=[f'P{i:02d}' for i in range(47)]; tab=pd.DataFrame([{'participant_id':p,'outer_fold':k,'outer_role':'TEST' if i%5==k else 'TRAIN'} for k in range(5) for i,p in enumerate(people)]); sp=I.folds(tab); need([len(sp[k][2]) for k in range(5)]==[10,10,9,9,9],'SYNTH_C'); bad=tab.copy(); bad.loc[0,'outer_role']='TRAIN'; failed=False
    try: I.folds(bad)
    except RuntimeError: failed=True
    need(failed,'SYNTH_C_NEGATIVE')
    seed(); c,m=model(d); r=np.random.default_rng(SEED); nights=[(r.normal(size=(240,2)).astype(np.float32),r.normal(size=(8,5)).astype(np.float32),np.arange(8)%4,np.ones(8,bool)) for _ in range(3)]; losses=[]
    for e in range(2):
        c.train(); m.train(); o1=torch.optim.Adam(c.parameters(),lr=LR); o2=torch.optim.Adam(m.parameters(),lr=LR); o1.zero_grad(); o2.zero_grad(); losses.extend(step(c,m,z,d) for z in nights); o1.step(); o2.step()
    c.train(); m.train(); o1.zero_grad(); o2.zero_grad(); batched_loss=step_batch(c,m,nights[:2],d); need(np.isfinite(batched_loss),'SYNTH_BATCH'); c.eval(); m.eval(); x,a,y,mask=nights[0]; p,_=predict(c,m,(x,a,y,mask,None),d); q,_=predict(c,m,(x,a,(y+1)%4,mask,None),d); need(np.array_equal(p,q) and np.isfinite(losses).all(),'SYNTH_D_OR_DUMMY_LEAK'); print(f'SYNTHETIC=PASS A=PASS B=PASS C=PASS D_{d.type.upper()}=PASS LOSSES={losses}',flush=True)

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
def listing(path):
    out={}
    for b,ds,fs in os.walk(path,followlinks=False):
        for n in sorted(ds+fs):
            p=Path(b)/n; st=p.lstat(); out[p.relative_to(path).as_posix()]=[st.st_size,st.st_mtime_ns,p.is_dir(),p.is_symlink()]
    return out

def preflight():
    need(ROOT.name==PROJECT and HERE==ROOT/BASE and Path.cwd().resolve()==ROOT,'ROOT'); env=ROOT.parent/'NCHU_5090_A03/.venv_t04'; need(Path(sys.executable).resolve()==(env/'Scripts/python.exe').resolve(),'INTERPRETER'); need(sys.dont_write_bytecode and sys.flags.isolated,'ISOLATION')
    for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE'): need(os.environ.get(k)=='1','ENV '+k)
    import scipy
    export_check,_=X.validate(ROOT,HERE/'m2_export')
    need(sys.version_info[:3]==(3,11,9),'PYTHON_VERSION'); need(torch.__version__=='2.11.0+cu128','TORCH_VERSION '+torch.__version__); need(torch.cuda.is_available(),'GPU_UNAVAILABLE'); d=torch.device('cuda:0'); name=torch.cuda.get_device_name(d); need('5090' in name,'GPU_NOT_RTX5090 '+name)
    driver=subprocess.check_output(['nvidia-smi','--query-gpu=name,driver_version,memory.total','--format=csv,noheader'],text=True).strip(); info={'python':sys.version,'torch':torch.__version__,'cuda':torch.version.cuda,'cudnn':torch.backends.cudnn.version(),'numpy':np.__version__,'pandas':pd.__version__,'scipy':scipy.__version__,'m2_export_environment':export_check['environment'],'gpu':name,'driver':driver}
    expected=jr(HERE/'context_hashes.json'); hashes={r:check(ROOT/r,h) for r,h in expected.items()}
    for n in ('r6a_inputs.py','r6a_train.py','r6a_train_add2.py','r6a_m2_export.py','SLAMSS_IFS_Model.py','SLAMSS_IFS_Training_Example.ipynb','LICENSE','context_hashes.json'): hashes[BASE+'/'+n]=sha(HERE/n)
    print(f'PREFLIGHT=PASS INPUT_SHA={len(expected)}/{len(expected)} GPU={name}',flush=True); return env,d,info,hashes
DECISIONS=[
'ADD2: A02 .venv_t02 exports six unchanged M2 parquet columns to sealed NPZ; A03 .venv_t04 validates NPZ and uses unchanged matching/TST replay. Parquet has no reference label column; labels remain from accepted LAB/WIN. No installs.',
'DEPARTURE_FROM_RELEASED_INFERENCE: fixed Wake dummy prevents reference initialization during validation and test; fold 0 LAB reference-init comparison uses the same checkpoint.',
'Actual notebook mode=1 takes leading 1200 epochs, despite crop comment. Padding loss mask zero. Adam reinitialized every epoch, drop_last=True.',
'Effective batch 20 using GPU-probed microbatch 4, 2 or 1 and summed gradients; dropout random sequence differs from original DataParallel; no architecture changes. Resume locks selected microbatch.',
'Validation stride=floor(outer-training count/5), zero-based fold number as start, five sorted IDs; no test IDs.',
'LAB uses native expert lattice, WIN uses accepted watch lattice and midpoint join. Native Unknown and outside-span masks are separate. M2 LAB comparison uses midpoint mapping of sensitivity epochs; WIN uses exact timestamp grid.',
'Z-score outliers computed per variant and sensor axis; finite pre-interpolation raw IHR including outliers used for hz/hr2. Empty epochs use zero hr2 with hz=0. Population SD. Linear interpolation inside support, endpoint hold outside; duplicate timestamps averaged.',
'Clock uses America/New_York, DST-aware, accepted ET_RESOLVED UTC origin; time=elapsed hours/12. Zero SD signal normalized to zeros.',
'Full-length inference first; authorized start/end 1200 fallback averages overlapping probabilities. Best validation ties keep earliest epoch.',
'Paper class frequencies not supplied in Director summary; LAB distribution compared descriptively with released notebook weighting fractions, not claimed as published prevalence.',
'GPU microbatch probe uses synthetic full-length forward/backward, never changes effective batch=20 or selects hyperparameters.',
'FP32; cuDNN deterministic, deterministic algorithms warn_only. No cross-device byte reproducibility claim. A03 venv listing protected.',
'Progress checkpoints contain RNG and best weights; prior complete scratch checkpoints pruned after successful verified replacement. Wall time is current invocation only.'
]
def run():
    need(not (HERE/'r6a_result.json').exists(),'R6A_ALREADY_COMPLETE'); start=time.monotonic(); print(f'PROJECT_ID={PROJECT} ORDER_ID={ORDER} ADDENDUM=R6A-ADD1,R6A-ADD2',flush=True); configure(); env,d,info,hashes=preflight(); before,cov=snapshot(ROOT); need(before==jr(HERE/'protected_export_before.json')==jr(HERE/'protected_export_after.json'),'ADD2_PROTECTED_CHAIN_MISMATCH'); vb=listing(env); print(f'PROTECTED_BEFORE={len(before)} COVERAGE={json.dumps(cov,sort_keys=True)} A03_VENV_LISTING={len(vb)}',flush=True); same(HERE/'protected_before.json',before); same(HERE/'a03_venv_before.json',vb); text(HERE/'env.txt',json.dumps(info,indent=2,sort_keys=True)+'\n'); n=0; match=0; inp='FAIL'; result=None; tables=None
    try:
        for name in ('inputs/LAB','inputs/WIN','predictions/LAB','predictions/WIN','checkpoints','selftest'):(HERE/name).mkdir(parents=True,exist_ok=True)
        for dev in (torch.device('cpu'),d):
            i=0; f=HERE/'selftest'/f'{dev.type}_{i:03d}'
            while f.exists(): i+=1; f=HERE/'selftest'/f'{dev.type}_{i:03d}'
            f.mkdir(); selftest(dev,f)
        micro_path=HERE/'microbatch.json'; micro=probe_microbatch(d,jr(micro_path)['microbatch'] if micro_path.exists() else None); same(micro_path,{'microbatch':micro,'effective_batch':20});
        by,split,stats,counts,match=I.prepare(ROOT,HERE,hashes); n=len(by); m2=m2_frames(ROOT,by,split,hashes); m2_replay(by,m2); inp='PASS'; text(HERE/'input_sha256.txt',''.join(f'{h}  {p}\n' for p,h in sorted(hashes.items()))); print(f'INPUTS=PASS NIGHTS={n} TST_LAB_MATCH={match}/{n} FREQ={json.dumps(counts)}',flush=True)
        path=HERE/'input_nights.csv'
        if not path.exists(): csvout(path,stats)
        else: need(len(pd.read_csv(path))==len(stats),'INPUT_STATS_RESUME')
        paths=sorted((HERE/'inputs/LAB').glob('*.mat')); need(len(paths)==237,'LAB_PATH_COUNT'); foldrows=[]; allinfo={v:[] for v in ('LAB','WIN')}
        for k in range(5):
            c,m,best,ep=train_fold(k,split[k],paths,d,micro); c.eval(); m.eval(); row={'fold':k,'train_participants':len(split[k][0]),'validation_participants':len(split[k][1]),'heldout_participants':len(split[k][2]),'best_epoch':ep,'best_validation_accuracy':best}
            for v in ('LAB','WIN'):
                pp=sorted(p for p in (HERE/'inputs'/v).glob('*.mat') if p.stem.split('_night')[0] in split[k][2]); out=HERE/'predictions'/v/f'fold{k}.npz'
                if out.exists(): ck=jr(out.with_suffix('.json')); check(out,ck['sha256']); z=ck['info']; need(z['n_nights']==len(pp),'PRED_RESUME_COUNT')
                else: z=emit(k,v,c,m,pp,d,by,m2,split)
                allinfo[v].append(z); row[v+'_accuracy4']=metrics(z['cf4'])['accuracy']; print(f'FOLD={k} VARIANT={v} ACC4={row[v+"_accuracy4"]:.8f}',flush=True)
            foldrows.append(row); del c,m; torch.cuda.empty_cache()
        agg={}; tables=[]
        for v,rows in allinfo.items():
            agg[v]={}
            for subset,suffix in [('all',''),('ge5h','_ge5h')]:
                for key in ('cf4','common','m2'):
                    aa=[np.asarray(z[key+suffix]) for z in rows]; aa.append(np.sum(aa,axis=0))
                    for k,a in enumerate(aa):
                        for nm,b in [(key,a)]+([('sw',collapse(a))] if key=='cf4' else []):
                            mt=metrics(b); tables.append({'variant':v,'subset':subset,'fold':k if k<5 else 'pooled','metric_set':nm,**{k:x for k,x in mt.items() if k!='confusion'}})
                            if k==5: agg[v][subset+'_'+nm]=mt
        acc=[r['LAB_accuracy4'] for r in foldrows]; mean=float(np.mean(acc)); gate='PASS' if mean>=.65 else 'BELOW_PUBLISHED'; ref=metrics(allinfo['LAB'][0]['released_cf4']); dummy=metrics(allinfo['LAB'][0]['cf4']); wall=(time.monotonic()-start)/60
        result={'project':PROJECT,'order':ORDER,'addendum':'R6A-ADD2','prior_addendum':'R6A-ADD1','classification':'EXPLORATORY_POST_HOC_AFTER_EXTERNAL_REVIEW','status':'PASS','gate':gate,'GATE':gate,'n_nights':n,'n_participants':47,'TST_LAB_MATCH':match,'sequence_length':SEQ,'effective_batch':20,'microbatch':micro,'fold_accuracy':acc,'mean_fold_accuracy':mean,'folds':foldrows,'aggregate':agg,'input_summary':counts,'fold0_reference_init':ref,'fold0_dummy_init':dummy,'fold0_accuracy_difference':ref['accuracy']-dummy['accuracy'],'chunked_nights':{v:{str(k):z['chunked_nights'] for k,z in enumerate(rows)} for v,rows in allinfo.items()},'m2_tst_replay':237,'wall_min_current_invocation':wall,'environment':info,'decisions_taken':DECISIONS}
    finally:
        after,acov=snapshot(ROOT); va=listing(env); same(HERE/'protected_after.json',after); same(HERE/'a03_venv_after.json',va); unchanged=sum(after.get(k)==h for k,h in before.items()); need(before==after and va==vb,'PROTECTED_CHANGED'); print(f'PROTECTED={unchanged}/{len(before)} A03_VENV_LISTING=PASS',flush=True)
        if result is None: print(f'R6A=FAIL INPUTS={inp} NIGHTS={n} TST_LAB_MATCH={match}/{n} GATE=NOT_RUN PROTECTED={unchanged}/{len(before)}',flush=True)
    # Final outputs only after protection check passes.
    X.validate(ROOT,HERE/'m2_export')
    csvout(HERE/'r6a_tables.csv',tables); put(HERE/'r6a_result.json',result); text(HERE/'r6a_summary.md','\n'.join([f'NIGHTS={n}',f'TST_LAB_MATCH={match}/{n}',f'FOLD_ACC={acc}',f'MEAN_ACC={mean}',f'GATE={gate}',f'FOLD0_REFERENCE_ACC={ref["accuracy"]}',f'FOLD0_DUMMY_ACC={dummy["accuracy"]}',f'CHUNKED_LAB={sum(len(z["chunked_nights"]) for z in allinfo["LAB"])}',f'CHUNKED_WIN={sum(len(z["chunked_nights"]) for z in allinfo["WIN"])}',f'WALL_MIN_CURRENT_INVOCATION={wall}',json.dumps(counts,sort_keys=True),json.dumps(agg,sort_keys=True),'DECISIONS_TAKEN',*DECISIONS])+'\n'); print('R6A=PASS INPUTS=PASS NIGHTS='+str(n)+' TST_LAB_MATCH='+str(match)+'/'+str(n)+' FOLD_ACC='+','.join(map(str,acc))+' MEAN_ACC='+str(mean)+' KAPPA4='+str(agg['LAB']['all_cf4']['kappa'])+' SW_KAPPA='+str(agg['LAB']['all_sw']['kappa'])+' GATE='+gate+' SEQ_LEN=1200 GPU='+info['gpu'].replace(' ','_')+' WALL_MIN='+str(wall)+f' PROTECTED={unchanged}/{len(before)}',flush=True)
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='--local-smoke':
        configure(); f=Path(sys.argv[2]); f.mkdir(); selftest(torch.device('cpu'),f)
    else:
        try: run()
        except Exception:
            traceback.print_exc(); print('STOP_AND_REPORT PROJECT_ID='+PROJECT+' ORDER_ID='+ORDER,flush=True); print('R6A=FAIL SEE_ERROR_ABOVE=YES',flush=True); raise SystemExit(1)
