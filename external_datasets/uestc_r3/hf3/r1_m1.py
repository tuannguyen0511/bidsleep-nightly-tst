"""P2-S2A. R1 only; use locked source, never refit BIDSleep or use PSG HR."""
from __future__ import annotations
import argparse,csv,datetime as dt,gzip,hashlib,importlib,io,json,math,os,re,shutil,subprocess,sys,tempfile,traceback
from pathlib import Path
from collections import Counter
import numpy as np
import pandas as pd
import s1d as a
import r1_preflight as pre
HERE=Path(__file__).resolve().parent
COHORT='d3cbb96e3c9a7708801e6e6e9450f35c8c38cc11423caffc2608c214ab77fa27'
SEED=20261121
PLAN_V11='704037618fcc5771523bc8f2ecf8d40f60dd69ba94f016d6ef4afa0a5031bc9a'
HF1_KEY='4045ad5dd537acb29c2802c0681d4dd9182a8912f3919cec52b9658a093a5607'
DIAG_SHA='f9ca503a15f51c8c1703a7985a8cceff7edd4dd85d7956d440d0d0395cd27f68'

need=pre.need; sha=pre.sha; log=pre.log; once=pre.once

def api(root,verify=True):
    sys.path.insert(0,str(root))
    names=['t02_pipeline.a4_features','t02_pipeline.a4_models','t02_pipeline.hdcza','t02_pipeline.p6_a5','t03.runner','t03.statistics','t03.a2','t03.inputs','t03b.core']
    if verify:
        for mod in names+['t02_pipeline.a4','t02_pipeline.a6','t02_pipeline.stage1','t02_pipeline.qc_v2']:
            rel='src/'+mod.replace('.','/')+'.py';need(sha(root/rel)==sha(HERE/'reference'/rel),'LOCKED_MODULE_MISMATCH '+rel)
    return tuple(importlib.import_module('src.'+x) for x in names)

def enc(x):return a.jsonb(x)
def read(p):return a.read_json(p)
def put(p,x):once(p,enc(x))
def table(p,rows):
    need(bool(rows),'EMPTY_TABLE '+str(p));cols=sorted(rows[0]);once(p,a.csvb(rows,cols))
def token(*values):return hashlib.sha256(enc(list(values))).hexdigest()
def cache(p,key,fn):
    if p.exists():
        d=read(p);need(d['token']==key and d['payload_sha256']==token(d['data']),'CACHE_CONFLICT '+str(p));return d['data']
    d=fn();put(p,{'token':key,'payload_sha256':token(d),'data':d});return d

def check_plan_v11(p):
    target=p/'plan/P2_REPLICATION_PLAN_v1.1.md'
    need(target.is_file() and target.read_bytes()==(HERE/target.name).read_bytes(),'AMENDMENT_BYTES_CHANGED')
    return PLAN_V11

def lock(p):
    old=a.plan_check(p);h=check_plan_v11(p)
    lp=p/'logs/DEVIATION_LOG.md';raw=lp.read_bytes();lines=raw.decode('utf-8-sig').splitlines()
    entries=[x for x in lines if 'P2-S2A_M1_PRE_OUTCOME_AMENDMENT' in x]
    need(len(entries)==1 and old in entries[0] and h in entries[0] and 'PRE_OUTCOME_AMENDMENT' in entries[0],'AMENDMENT_LOG_CONFLICT')
    marker='P2-S2A-HF3_SCORER2_OVERLAP_CORRECTION'
    detail=f'75/76 common phase; sub-005/ses-003 scorer 2 phase -7.0000022649765 s; native grids; maximum temporal overlap strictly >15 s; native scorer-2 TST unchanged; diagnostic SHA-256 {DIAG_SHA}; original amendment SHA-256 {h}; primary and cohort unchanged'
    matches=[x for x in lines if marker in x]
    if matches:need(len(matches)==1 and detail in matches[0] and '| CORRECTION |' in matches[0],'HF3_CORRECTION_LOG_CONFLICT')
    else:
        line=f'| {dt.datetime.now(dt.timezone.utc).date()} | {marker} | {detail} | Director HF3 approved | scorer-2 sensitivity only | Director | CORRECTION |\n'
        with lp.open('ab') as f:f.write((b'' if raw.endswith(b'\n') else b'\n')+line.encode());f.flush();os.fsync(f.fileno())
    log('P2_S2A_PLAN_V11_REUSED=YES recorded_sha256='+h);log('P2_S2A_HF3_CORRECTION_ROW=PASS');return h

# OpenNeuro ds005185 task-sleep_events.json, both Scoring1 and Scoring2.
# Source verified against the public dataset metadata; on-PC metadata must agree.
STAGE_NAMES={'1':'wake','2':'rem','3':'n1','4':'n2','5':'n3','6':'a','7':'artefact','8':'unscored'}
STAGE_BINARY={'wake':0,'rem':1,'n1':1,'n2':1,'n3':1,'a':-1,'artefact':-1,'unscored':-1}

def numeric_stage_key(value):
    v=str(value).strip().casefold()
    match=re.fullmatch(r's?([0-9]+)(?:\.0+)?',v)
    return str(int(match.group(1))) if match else None

def stage_name(value):
    v=str(value).strip().casefold()
    aliases={'w':'wake','awake':'wake','wakefulness':'wake','r':'rem','rapid eye movement':'rem','artifact':'artefact','not scored':'unscored','unknown':'unscored','not available':'unscored','missing':'unscored','nan':'unscored','n/a':'unscored','na':'unscored','none':'unscored','null':'unscored','':'unscored'}
    return aliases.get(v,v)

def validated_stage_schema(schema):
    need(isinstance(schema,dict),'SCORING_SCHEMA_INVALID')
    result={}
    for key,desc in schema.items():
        code=numeric_stage_key(key);name=stage_name(desc)
        need(code in STAGE_NAMES and name==STAGE_NAMES[code],f'SCORING_SCHEMA_CONFLICT key={key!r} description={desc!r}')
        need(code not in result or result[code]==name,'SCORING_SCHEMA_DUPLICATE_CONFLICT')
        result[code]=name
    need(result==STAGE_NAMES,'SCORING_SCHEMA_INCOMPLETE '+repr(result))
    return result

def normalized_stage(value,schema):
    code=numeric_stage_key(value)
    if code is not None:
        need(code in schema,'SCORING_STAGE_UNVERIFIED value='+repr(value))
        name=schema[code]
    else:name=stage_name(value)
    need(name in STAGE_BINARY,'SCORING_STAGE_UNVERIFIED value='+repr(value))
    return STAGE_BINARY[name]

def scoring_schema(raw,p,scorer):
    m,used=a.sidecar(raw,p,'score');entry=next((v for k,v in m.items() if k.lower()==f'scoring{scorer}'),{})
    schema=validated_stage_schema(entry.get('levels',entry.get('Levels',{})))
    return schema,used

def verify_scoring_metadata(raw,cohort):
    with cohort.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
    checked={}
    for row in rows:
        for scorer in (1,2):
            rel=row[f'scorer{scorer}_files'];p=pre.safe(raw,rel);schema,used=scoring_schema(raw,p,scorer)
            need(used,'SCORING_METADATA_MISSING '+rel)
            for q in used:checked[q]=sha(pre.safe(raw,q))
    log('P2_S2A_SCORING_SCHEMA=PASS nights='+str(len(rows))+' scorers=2 mapping='+json.dumps(STAGE_NAMES,sort_keys=True))
    log('P2_S2A_SCORING_METADATA_SHA256='+json.dumps(checked,sort_keys=True))

def scoring(raw,rel,scorer):
    p=pre.safe(raw,rel);schema,_=scoring_schema(raw,p,scorer)
    rows=[]
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,delimiter='\t');keys={k.lower().strip():k for k in reader.fieldnames or []}
        for row in reader:
            t=float(row[keys['onset']]);d=float(row[keys['duration']]);need(math.isfinite(t) and abs(d-30)<1e-6,'SCORING_NOT_30S');rows.append((t,normalized_stage(row[keys[f'scoring{scorer}']],schema)))
    need(bool(rows) and all(b[0]>aa[0] for aa,b in zip(rows,rows[1:])),'SCORING_ORDER');return rows

def preprocess(raw,rel,anchor,work,mods):
    ft,mm,h,af,*_=mods;p=pre.safe(raw,rel);m,_=a.sidecar(raw,p,'acti');cols=[str(x).strip().lower() for x in m['Columns']];hz=float(m['SamplingFrequency']);need(hz==100,'GENEACTIV_NOT_100HZ')
    ti=next(i for i,x in enumerate(cols) if 'datenum' in x or x in ('time','times','timestamp'));ix=[ti]+[cols.index(x) for x in ('xacc','yacc','zacc')]
    with gzip.open(p,'rt',encoding='utf-8-sig') as f:first=f.readline().rstrip('\r\n').split('\t')
    header=0 if a.finite(first[ti]) is None else None
    need(len(first)==len(cols),'ACTI_COLUMNS');need(header is None or [x.strip().lower() for x in first]==cols,'ACTI_HEADER')
    anchor_dn=a.iso_dn(dt.datetime.fromisoformat(anchor));source=work/'source.csv';norm=work/'norm.csv'
    with source.open('w',encoding='utf8',newline='') as f:
        for chunk in pd.read_csv(p,sep='\t',header=header,usecols=sorted(ix),dtype=float,chunksize=250000,float_precision='round_trip'):
            v=chunk.to_numpy()[:,[sorted(ix).index(i) for i in ix]];v[:,0]=(v[:,0]-anchor_dn)*86400
            np.savetxt(f,v,delimiter=',',fmt='%.17g')
    v,qc=af.read_filtered(source,4,',',lower=-np.inf,upper=np.inf);need(len(v)>1,'ACTI_EMPTY_AFTER_A5')
    # Rest proxy: lowest quartile of within-5s norm MAD, >= half nominal samples.
    # No labels or outcomes enter unit QC. Use all eligible blocks at cutoff.
    bins=np.floor((v[:,0]-v[0,0])/5).astype(int);mag=np.linalg.norm(v[:,1:],axis=1);edges=np.r_[0,np.flatnonzero(np.diff(bins))+1,len(v)];rest=[]
    for l,r in zip(edges[:-1],edges[1:]):
        if r-l>=250:
            x=mag[l:r];med=float(np.median(x));rest.append((float(np.median(abs(x-med))),med))
    need(bool(rest),'UNIT_QC_NO_REST_BLOCKS');cut=float(np.percentile([x[0] for x in rest],25));g=float(np.median([med for mad,med in rest if mad<=cut]));scale=1. if .9<=g<=1.1 else 9.81 if .9<=g/9.81<=1.1 else None
    need(scale is not None,'HANDOFF_ACCEL_UNITS_UNKNOWN rest_norm='+str(g));v[:,1:]/=scale
    # A4 applies timestamp-based 5s/30s aggregation, not fixed raw-rate resampling.
    np.savetxt(norm,v,delimiter=',',fmt='%.17g');source.unlink()
    qc.update(rest_norm_native=g,unit_divisor=scale,rest_norm_g=g/scale,sampling_hz=hz,raw_resample_factor=1,rest_proxy='lowest quartile 5s norm MAD, >=250 samples',start_s=float(v[0,0]),end_s=float(v[-1,0]))
    return norm,qc

def feature_grid(path,pid,night,start,end,phase,mods):
    ft,mm,h,*_=mods
    # Window start derives exclusively from first motion sample; not scoring onset.
    start=float(start);end=min(float(end)+.01,start+57600)
    a5,present=h.raw_xyz_to_5s(path,start,end);w=h.classify_window(a5,present,pid,night);need(not w['no_window'],'NO_HDCZA_WINDOW '+pid+'/'+str(night));left=start+5*w['start_bin'];right=min(end,start+5*w['end_bin'])
    # Aligned 30s grid, retain only whole epochs in watch window.
    grid0=phase+30*math.floor((start-phase)/30);n=int(math.floor((end-grid0)/30+1e-8));need(n>0,'EMPTY_FULL_GRID');full=grid0+30*np.arange(n)
    select=(full>=left-1e-6)&(full+30<=right+1e-6);t=full[select];need(len(t)>0,'EMPTY_WATCH_EPOCHS')
    act=ft.epoch_enmo(path,grid0,n)[select];dz=ft.epoch_dz(path,grid0,n)[select]
    X=np.column_stack([col for width in (11,31) for s in (act,dz) for col in ft.centered_statistics(s,width)])
    need(X.shape==(len(t),12),'M1_FEATURE_COUNT');return t,X,dict(w,window_start_s=left,window_end_s=right,window_length_min=(right-left)/60)

def lookup(times,labels,shift=0):
    m={round((t+shift),6):y for t,y in labels};return np.asarray([m.get(round(float(t),6),-1) for t in times],dtype=np.int8)
def validate_native_grid(labels):
    need(bool(labels),'EMPTY_SCORER_GRID')
    t=np.asarray([x[0] for x in labels],dtype=float)
    need(np.isfinite(t).all() and np.all(np.diff(t)>0),'SCORER_GRID_ORDER')
    steps=(t-t[0])/30
    need(np.all(np.abs(steps-np.rint(steps))<1e-6),'SCORER_NATIVE_GRID_MISALIGNMENT')
    need(all(y in (-1,0,1) for _,y in labels),'SCORER_BINARY_LABEL_INVALID')
    return t

def phase_difference(one,two):
    x=validate_native_grid(one);y=validate_native_grid(two)
    delta=float(y[0]-x[0]);return float(delta-30*round(delta/30))

def overlap_match(times,labels,shift=0):
    starts=validate_native_grid(labels)+shift
    values=np.asarray([y for _,y in labels],dtype=np.int8)
    times=np.asarray(times,dtype=float)
    pos=np.searchsorted(starts,times,side='right')
    best=np.zeros(times.shape,dtype=float);match=np.full(times.shape,-1,dtype=int)
    for cand in (pos-1,pos):
        idx=np.clip(cand,0,len(starts)-1)
        ov=np.maximum(0.,np.minimum(times+30,starts[idx]+30)-np.maximum(times,starts[idx]))
        take=(cand>=0)&(cand<len(starts))&(ov>best)
        match[take]=idx[take];best[take]=ov[take]
    valid=best>15.;match[~valid]=-1
    result=np.full(times.shape,-1,dtype=np.int8);result[valid]=values[match[valid]]
    return result,match,best

def packet(row,raw,work,mods):
    with tempfile.TemporaryDirectory(dir=work) as td:
        path,qc=preprocess(raw,row['acti_files'],row['scoring_anchor'],Path(td),mods)
        one=scoring(raw,row['scorer1_files'],1);two=scoring(raw,row['scorer2_files'],2)
        phase_difference(one,two)
        t,X,w=feature_grid(path,row['subject'],int(row['session']),qc['start_s'],qc['end_s'],one[0][0],mods)
    return dict(pid=row['subject'],night=int(row['session']),time=t.tolist(),X=[[float(x) if np.isfinite(x) else None for x in rr] for rr in X],labels1=one,labels2=two,qc=qc,window=w)

def valid_feature_checkpoint(p,key,row,raw):
    d=read(p);need(d['token']==key and d['payload_sha256']==token(d['data']),'FEATURE_CACHE_SHA_MISMATCH')
    r=d['data'];need(r['pid']==row['subject'] and r['night']==int(row['session']),'FEATURE_CACHE_NIGHT_MISMATCH')
    for scorer in (1,2):
        actual=scoring(raw,row[f'scorer{scorer}_files'],scorer)
        need(enc(r[f'labels{scorer}'])==enc(actual),'FEATURE_CACHE_SCORING_MISMATCH')
    phase_difference(r['labels1'],r['labels2'])
    t=np.asarray(r['time'],dtype=float);X=np.asarray(r['X'],dtype=float)
    need(t.ndim==1 and len(t)>0 and X.shape==(len(t),12) and np.isfinite(t).all() and np.all(np.diff(t)>0),'FEATURE_CACHE_GEOMETRY')
    need(np.all(np.abs((t-r['labels1'][0][0])/30-np.rint((t-r['labels1'][0][0])/30))<1e-6),'FEATURE_CACHE_PRIMARY_GRID')
    need(not np.isinf(X).any() and isinstance(r['qc'],dict) and isinstance(r['window'],dict),'FEATURE_CACHE_PAYLOAD_INVALID')
    return r

def feature_cache(p,key,legacy,legacy_key,row,raw,build):
    for source,sourcekey in ((p,key),(legacy,legacy_key)):
        if source is None or not source.exists():continue
        try:r=valid_feature_checkpoint(source,sourcekey,row,raw)
        except Exception as ex:
            log('P2_S2A_HF3_FEATURE_CACHE_REBUILD='+row['subject']+'/'+row['session']+' reason='+str(ex))
            if source==p:
                q=p.with_name(p.name+'.invalid.'+sha(p));once(q,p.read_bytes());p.unlink()
            continue
        if source!=p:put(p,{'token':key,'payload_sha256':token(r),'data':r})
        log('P2_S2A_HF3_FEATURE_CACHE_VERIFIED='+row['subject']+'/'+row['session']+' source='+('HF1' if source!=p else 'HF3'))
        return r
    r=build();put(p,{'token':key,'payload_sha256':token(r),'data':r});return r

def record(r):
    t=np.asarray(r['time']);X=np.asarray(r['X'],dtype=float);return {'pid':r['pid'],'night':r['night'],'primary_X':X,'primary_y':lookup(t,r['labels1'])}

def fit_predict(records,cfg,mods,work=None,key='synthetic',test_mode=False):
    ft,mm,*_=mods;rs=[record(r) for r in records];counts=Counter(r['pid'] for r in rs)
    if test_mode=='two':folds={p:i for i,p in enumerate(sorted(counts))}
    else:folds=mm.participant_folds(counts,cfg)
    out=[];selections=[]
    for fold in sorted(set(folds.values())):
        test={p for p in folds if folds[p]==fold};tr=[r for r in rs if r['pid'] not in test];va=[r for r in rs if r['pid'] in test]
        def one():
            if test_mode=='two':sel={'params':{'C':.1,'threshold':.5,'smoothing':1},'mean_macro_f1':None,'inner_rows':[]}
            else:sel=mm.tune(tr,mm.inner_participant_folds(set(folds)-test,fold,cfg),'M1',cfg,fold,test)
            pp=sel['params'];x,y=mm.training_xy(tr,'M1');model=mm.fit_lr(x,y,'M1',pp['C']);pred=[]
            for r in va:
                probs=mm.predict_lr(model,r['primary_X']);pred.append(dict(pid=r['pid'],night=r['night'],fold=fold,p=probs.tolist(),pred=mm.smooth(probs>=pp['threshold'],pp['smoothing']).tolist()))
            return {'selection':sel,'predictions':pred}
        result=cache(work/f'fold_{fold}.json',token(key,fold),one) if work else one();out.extend(result['predictions']);selections.append(result['selection']);log(f'P2_S2A_FOLD={fold} complete')
    need(len(out)==len(records) and len({(r['pid'],r['night']) for r in out})==len(records),'OOF_COVERAGE');return sorted(out,key=lambda r:(r['pid'],r['night'])),selections,folds

def endpoints(records,preds,mods,scorer=1,shift=0,nboot=2000):
    _,mm,_,_,t03,st,*_=mods;predmap={(p['pid'],p['night']):p for p in preds};nights=[];ys=[];ps=[]
    for r in records:
        p=np.asarray(predmap[r['pid'],r['night']]['pred']);t=np.asarray(r['time']);labels=r['labels'+str(scorer)]
        if scorer==2:
            valid,matched,_=overlap_match(t,labels,shift)
            mask=(matched>=0)&(valid<0)
        else:
            valid=lookup(t,labels,shift);masked={round(float(k+shift),6) for k,y in labels if y<0};mask=np.asarray([round(float(v),6) in masked for v in t])
        # Match T03: masked native epochs excluded; outside native span retained.
        lo=labels[0][0]+shift;hi=labels[-1][0]+shift+30;mask|=(t>=lo)&(t<hi)&(valid<0)
        wat=float(np.count_nonzero((p==1)&~mask)*.5);eeg=float(sum(y==1 for _,y in labels)*.5);wl=r['window']['window_length_min'];ys.extend(valid[valid>=0].tolist());ps.extend(p[valid>=0].tolist());nights.append(dict(participant_id=r['pid'],night_index=r['night'],TST_watch_min=wat,TST_EEG_min=eeg,error_min=wat-eeg,SE_watch=wat/wl,window_length_min=wl,unscored_share=sum(y<0 for _,y in labels)/len(labels)))
    people=t03.aggregate_people(nights,4);need(len(people)==len(records)//4,'ENDPOINT_COHORT_CHANGED');est,draws=t03.endpoint_primary(people,nboot,SEED);metrics=mm.metrics(ys,ps);return dict(endpoints=est,metrics=metrics,nights=nights,people=people,scorer=scorer,shift_s=shift,label='PRESPECIFIED' if shift==0 else 'EXPLORATORY_PRESPECIFIED')

def variance(nights,mods,work,nboot=2000):
    *_,a2,io3,core=mods;fits={};boots={};work.mkdir(parents=True,exist_ok=True)
    for sig in ('error_min','TST_watch_min','TST_EEG_min'):
        df=pd.DataFrame([{'participant_id':r['participant_id'],'y':r[sig]} for r in nights]);fit=a2.fit_lmm(df);need(fit['converged'],'LMM_NOT_CONVERGED '+sig);fits[sig]=fit
        if sig=='error_min':need(abs(fit['icc_lmm']-a2.anova_icc_oneway(df)['icc_anova'])<=.10,'ICC_ANOVA_GATE')
        if nboot:boots[sig],_=a2.boot_lmm(df,'p2_r1_'+sig,work/(sig+'.json'),n=nboot,seed=SEED,progress=lambda i,n:log(f'P2_S2A_LMM_{sig}={i}/{n}'))
    e,w,g=(fits[x] for x in ('error_min','TST_watch_min','TST_EEG_min'));bias=float(np.mean([r['error_min'] for r in nights]));point=core.curve_from_variances(bias,e['variance_person'],w['variance_residual'],g['variance_residual']);result={'point':point,'error_ICC':e['icc_lmm'],'fits':fits}
    if nboot:
        # T03B grouping has a dataset-specific 47/237 assertion. Preserve its sorted grouping but validate the frozen EESM19 geometry instead.
        by={pid:sorted([r for r in nights if r['participant_id']==pid],key=lambda r:r['night_index']) for pid in sorted({r['participant_id'] for r in nights})};need(all(len(v)==4 and len({r['night_index'] for r in v})==4 for v in by.values()),'B2_COHORT_GEOMETRY');ids=sorted(by);rng=np.random.default_rng(SEED);pool=[];icc=[]
        for j in range(nboot):
            sample=rng.integers(0,len(ids),size=len(ids));b=float(np.mean([r['error_min'] for i in sample for r in by[ids[int(i)]]]));ee,ww,gg=(boots[x][j] for x in ('error_min','TST_watch_min','TST_EEG_min'))
            if ee['converged']:icc.append(ee['icc'])
            if all(x['converged'] for x in (ee,ww,gg)):pool.append(core.curve_from_variances(b,ee['variance_person'],ww['variance_residual'],gg['variance_residual']))
        need(len(pool)>=.95*nboot,'B2_BOOTSTRAP_VALID_BELOW_95');result['bootstrap_valid']=len(pool);result['error_ICC_CI95']=np.percentile(icc,[2.5,97.5]).tolist()
        for field in ('floor_rmse_min','kstar_e_to_w3','bias_min','rmse_watch','rmse_eeg'):
            vals=[x[field] for x in pool if x[field] is not None];result[field+'_CI95']=np.percentile(vals,[2.5,97.5],axis=0).tolist() if len(vals)>=.95*nboot else None
    return result

def bidsleep(project,mods):
    *_,t03,st,a2,io3,core=mods
    out=project/'outputs/T02';mf=out/'sealed_manifest.csv'
    if not mf.exists():return {'status':'NOT_RUN_NO_OOF'}
    rows=io3.rows(mf);m1=[r for r in rows if r['model']=='M1']
    if not m1:return {'status':'NOT_RUN_NO_OOF'}
    need(len(m1)==5,'INCOMPLETE_M1_OOF');manifests,_=io3.preflight(project,read(project/'configs/t03_config.json'))
    # Use existing sealed BIDSleep predictions only. The T03 indexer validates all model/fold geometry.
    frames={}
    for r in manifests['sealed_manifest.csv']:
        pp=io3.safe_path(out,r['path']);frame=pd.read_parquet(pp,engine='pyarrow');need(len(frame)==int(r['rows']),'OOF_ROW_COUNT');frames[(r['model'],int(r['outer_fold']))]=frame
    windows=io3.rows(out/'windows_bidsleep.csv');labels=io3.load_p1_labels(project,project.parent/'Shared_Data',windows,io3.rows(out/'epoch_build_manifest.csv'));cat,eligible,fold,wmap=t03.index_predictions(project,{'BIDSleep':frames},io3.rows(out/'split_manifest.csv'),windows,labels)
    nights=t03.night_measurements(cat,eligible,wmap,labels,'M1');people=t03.aggregate_people(nights,4);need(len(people)==41,'BIDSLEEP_M1_COHORT');ep,draws=t03.endpoint_primary(people,2000,SEED)
    return {'status':'COMPLETED','analysis':'SENSITIVITY_FOR_POOLING','model':'M1','n':len(people),'endpoints':ep,'source_manifest_sha256':sha(mf),'refit':False,'people':people}

def transfer_status(project):
    # Locked A6 source fits models in memory and seals predictions, not fitted estimators.
    # Only accept a Director-authorized sealed fitted artifact with an established loader/schema;
    # never reinterpret an OOF prediction file as a transferable model or refit it.
    candidates=[p.relative_to(project).as_posix() for p in sorted((project/'outputs/T02').rglob('*')) if p.is_file() and p.suffix.lower() in ('.pkl','.pickle','.joblib','.skops','.onnx')]
    return {'status':'NOT_RUN_NO_SEALED_M1_MODEL' if not candidates else 'NOT_RUN_NO_VERIFIED_M1_MODEL_SCHEMA','candidate_model_files':candidates,'refit':False}

def stage(project,folder,runkey):
    mods=api(project);cfg=read(project/'configs/t02_a6_config.json');out=project/'outputs/P2';raw=project.parent/'Shared_Data/raw/EESM19_ds005185';cohort=out/'EESM19/r1_cohort.csv';need(sha(cohort)==COHORT,'COHORT_HASH_CHANGED');check_plan_v11(project)
    work=folder/'cache';dest=folder/'publish';work.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    rows=list(csv.DictReader(cohort.open(encoding='utf-8-sig',newline='')));records=[]
    for i,r in enumerate(rows,1):
        name=r['subject']+'_'+r['session'];legacy=project/'.p2_s2a_staging'/HF1_KEY[:20]/'seed_1'/'cache'/(name+'.json') if folder.name=='seed_1' else None
        rr=feature_cache(work/(name+'.json'),token(runkey,name),legacy,token(HF1_KEY,name),r,raw,lambda:packet(r,raw,work,mods));records.append(rr);log(f'P2_S2A_FEATURES={i}/76')
    phases=[]
    for r in records:
        phase=phase_difference(r['labels1'],r['labels2'])
        if abs(phase)>30e-6:phases.append({'subject':'sub-'+r['pid'],'session':f"ses-{r['night']:03d}",'phase_s':phase,'scorer1_first_s':r['labels1'][0][0],'scorer2_first_s':r['labels2'][0][0]})
    need(len(phases)==1 and phases[0]['subject']=='sub-005' and phases[0]['session']=='ses-003' and abs(phases[0]['phase_s']+7.0000022649765)<1e-6,'HF2_DIAGNOSTIC_GEOMETRY_CHANGED')
    log('P2_S2A_HF3_PHASE_NIGHTS='+json.dumps(phases,sort_keys=True))
    for pid in sorted({r['pid'] for r in records}):
        group=sorted((r for r in records if r['pid']==pid),key=lambda r:r['night']);bounds=[]
        for r in group:
            orig=next(x for x in rows if x['subject']==pid and int(x['session'])==r['night']);base=(dt.datetime.fromisoformat(orig['scoring_anchor'])-dt.datetime(1970,1,1)).total_seconds();bounds.append((base+r['window']['window_start_s'],base+r['window']['window_end_s']))
        need(all(b[0]>=x[1] for x,b in zip(bounds,bounds[1:])),'WATCH_WINDOWS_OVERLAP '+pid)
    table(dest/'r1_input_qc.csv',[{'subject':r['pid'],'night':r['night'],**r['qc'],**r['window']} for r in records]);pred,sel,folds=fit_predict(records,cfg,mods,work,runkey)
    put(dest/'r1_cv_selection.json',{'folds':folds,'selection':sel,'model':'M1','features':mods[0].FEATURES[:12]});put(dest/'r1_oof.json',pred)
    main=cache(work/'endpoint_primary.json',token(runkey,'primary'),lambda:endpoints(records,pred,mods));put(dest/'r1_primary.json',main);table(dest/'r1_nights.csv',[{'analysis':'PRESPECIFIED','model':'M1',**r} for r in main['nights']]);table(dest/'r1_people.csv',[{'analysis':'PRESPECIFIED','model':'M1',**r} for r in main['people']])
    v=cache(work/'variance.json',token(runkey,'variance'),lambda:variance(main['nights'],mods,work/'lmm'));put(dest/'r1_variance.json',v)
    curve=v['point'];table(dest/'r1_nights_curve.csv',[{'analysis':'PRESPECIFIED','model':'M1','k':k,'RMSE_W_min':curve['rmse_watch'][i],'RMSE_E_min':curve['rmse_eeg'][i],'floor_min':curve['floor_rmse_min']} for i,k in enumerate(curve['ks'])])
    sens=[]
    for s,shift in [(2,0),(1,-120),(1,-60),(1,60),(1,120)]:
        d=cache(work/f'endpoint_{s}_{shift}.json',token(runkey,s,shift),lambda:endpoints(records,pred,mods,s,shift));put(dest/f'r1_endpoint_s{s}_{shift}.json',d);sens.append({'scorer':s,'shift_s':shift,'analysis':d['label'],**d['endpoints'][0]})
    table(dest/'r1_sensitivity.csv',sens)
    b=cache(work/'bidsleep_m1.json',token(runkey,'A8b'),lambda:bidsleep(project,mods));put(dest/'bidsleep_m1_pooling.json',b);tr=transfer_status(project);put(dest/'r1_transfer.json',tr)
    delta=main['endpoints'][0];summary={'analysis':'PRESPECIFIED','model':'M1','N':19,'n_nights':76,'delta3':delta,'primary':main['endpoints'],'metrics':main['metrics'],'R1_REPLICATES':'YES' if delta['ci_upper_min']<15 else 'NO','margin_10':mods[5].compare_bounds(delta['ci_lower_min'],delta['ci_upper_min'],10),'margin_15':mods[5].compare_bounds(delta['ci_lower_min'],delta['ci_upper_min'],15),'margin_20':mods[5].compare_bounds(delta['ci_lower_min'],delta['ci_upper_min'],20),'margin_30':mods[5].compare_bounds(delta['ci_lower_min'],delta['ci_upper_min'],30),'floor_min':curve['floor_rmse_min'],'kstar':curve['kstar_e_to_w3'],'error_icc':v['error_ICC'],'bias_min':curve['bias_min'],'transfer':tr['status'],'BIDSLEEP_M1_DELTA3':b['endpoints'][0]['value_min'] if b['status']=='COMPLETED' else 'NOT_RUN','R3':'NOT_RUN','shift_method':'fixed primary OOF predictions, shift scorer-1 reference epoch onsets; no refit','cohort_sha256':COHORT,'plan_sha256':check_plan_v11(project),'SCORER2_PHASE_NIGHTS':len(phases),'scorer2_phase_nights':phases,'scorer2_matching':'maximum temporal overlap strictly >15 s; native reference TST; no rounding or refit','implementation_choices':{'raw_resample_factor':1,'unit_QC':'lowest quartile of 5s magnitude MAD, >=250 samples; unit conversion before feature aggregation','HDCZA':'first finite motion sample, max 16h, locked A4 HDCZA','A4_features':'5s and 30s timestamp aggregation at native 100Hz, then window-restricted 11/31 epoch centered statistics','T7':'two independent seed stages, byte comparison excluding private caches','B2':'same A2 fits and T03B equations, grouping generalized to 19x4','transfer':'no refit; only a verified sealed fitted M1 with matching feature schema could be transferred'}}
    put(dest/'r1_summary.json',summary);log('P2_S2A_STAGE_COMPLETE=PASS')

def synthetic(root):
    mods=api(root,verify=False);cfg=read(HERE/'reference/t02_a6_config.json');ft=mods[0];mm=mods[1];records=[]
    # Exercise raw HDCZA and feature grid for two subjects x four nights.
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'motion.csv'
        for i in range(2):
            for j in range(4):
                t=np.arange(0,2400,.5);mag=1+.01*np.sin(t/35+i)+.015*np.sin(t/10+j);angle=.1*np.sin(t/500);x=mag*np.cos(angle);z=mag*np.sin(angle)
                np.savetxt(p,np.c_[t,x,np.zeros(len(t)),z],delimiter=',',fmt='%.17g');tt,X,w=feature_grid(p,str(i),j+1,0,float(t[-1]),0,mods);lab=[(float(q),int((k+i+j)%5!=0)) for k,q in enumerate(tt)];records.append(dict(pid=str(i),night=j+1,time=tt.tolist(),X=X.tolist(),labels1=lab,labels2=lab,window=w,qc={}))
        pred,_,_=fit_predict(records,cfg,mods,test_mode='two');ep=endpoints(records,pred,mods,nboot=2000);need(len(ep['people'])==2,'SYNTHETIC_ENDPOINT');need(len(endpoints(records,pred,mods,shift=60)['people'])==2,'SYNTHETIC_SHIFT')
        # Verify exact A5 reader/GENEActiv adapter with raw 100 Hz fixtures, g and m/s2.
        temp=Path(td);raw=temp/'raw';raw.mkdir();stamp='2020-01-01T00:00:00.000';base=a.iso_dn(dt.datetime.fromisoformat(stamp));t100=np.arange(1000)/100
        for multiplier in (1.,9.81):
            src=raw/'acti.tsv.gz';m=raw/'acti.json';m.write_text(json.dumps({'SamplingFrequency':100,'Columns':['Times','xAcc','yAcc','zAcc','buttonPress'],'Times':{'Description':'MATLAB datenum'}}),encoding='utf8')
            v=np.c_[base+t100/86400,np.full(len(t100),multiplier),np.zeros((len(t100),3))]
            with gzip.open(src,'wt') as f:np.savetxt(f,v,delimiter='\t',fmt='%.17g')
            pp,qc=preprocess(raw,src.name,stamp,temp,mods);need(qc['unit_divisor']==multiplier and abs(qc['rest_norm_g']-1)<1e-10,'SYNTHETIC_UNIT_CONVERSION');pp.unlink()
        # Regression reproduces the real inherited metadata and numeric TSV mismatch.
        levels={'s'+k:v for k,v in STAGE_NAMES.items()};meta={'Scoring1':{'levels':levels},'Scoring2':{'levels':levels}}
        (raw/'task-sleep_events.json').write_text(json.dumps(meta),encoding='utf8')
        (raw/'task-sleep_acq-scoring_events.json').write_text(json.dumps({'trial_type':{'levels':{'Sync':'sync'}}}),encoding='utf8')
        expected=[0,1,1,1,1,-1,-1,-1]
        for scorer in (1,2):
            sc=raw/f'scoring{scorer}.tsv';sc.write_text(f'onset\tduration\tScoring{scorer}\n'+''.join(f'{j*30}\t30\t{k}\n' for j,k in enumerate(STAGE_NAMES)),encoding='utf8')
            need(scoring(raw,sc.name,scorer)==[(float(j*30),v) for j,v in enumerate(expected)],'SYNTHETIC_SCORING_ADAPTER')
        schema=validated_stage_schema(levels)
        for k,want in zip(STAGE_NAMES,expected):
            for form in (k,'s'+k,'S'+k,k+'.0',STAGE_NAMES[k]):need(normalized_stage(form,schema)==want,'SYNTHETIC_STAGE_FORM '+form)
        for bad in ('0','9','s9','unrecognized'):
            try:normalized_stage(bad,schema)
            except Exception:pass
            else:raise AssertionError('UNKNOWN_CODE_ACCEPTED '+bad)
        for bad in ({},dict(levels,s1='N1')):
            try:validated_stage_schema(bad)
            except Exception:pass
            else:raise AssertionError('INVALID_SCHEMA_ACCEPTED')
        log('P2_S2A_HF1_LABEL_REGRESSION=PASS codes=8 scorers=2 unknown_rejected=YES conflicting_schema_rejected=YES')
        # HF3: real phase, missing epoch, unscored epoch, exact half, native TST.
        phase=7.0000022649765
        native=[(0.,1),(30.,-1),(60.,0),(120.,1)]
        vals,idx,ov=overlap_match(np.array([phase,30+phase,60+phase,90+phase,120+phase]),native)
        need(vals.tolist()==[1,-1,0,-1,1] and idx.tolist()==[0,1,2,-1,3],'HF3_PHASE_GAP_MASK')
        need(abs(ov[0]-(30-phase))<1e-10,'HF3_PHASE_OVERLAP')
        vals,idx,_=overlap_match([15.],[(0.,1),(30.,0)]);need(idx.tolist()==[-1],'HF3_STRICT_HALF_REJECT')
        vals,idx,_=overlap_match([-7.,23.,53.],[(0.,-1),(30.,1),(60.,0)]);need(vals.tolist()==[-1,1,0] and idx.tolist()==[0,1,2],'HF3_BOUNDARY_UNSCORED')
        same=[(0.,1),(30.,0),(60.,-1)];need(np.array_equal(overlap_match([0.,30.,60.,90.],same)[0],lookup([0.,30.,60.,90.],same)),'HF3_COMMON_GRID_EQUIVALENCE')
        try:validate_native_grid([(0.,0),(31.,1)])
        except RuntimeError:pass
        else:raise AssertionError('HF3_BAD_NATIVE_GRID_ACCEPTED')
        fixture=[];predfixture=[]
        for i in range(2):
            for j in range(4):
                fixture.append(dict(pid=str(i),night=j+1,time=[phase,30+phase,60+phase],labels1=[(phase,1),(30+phase,0),(60+phase,1)],labels2=[(0.,1),(30.,-1),(60.,0),(90.,1),(120.,1)],window={'window_length_min':1.5}))
                predfixture.append(dict(pid=str(i),night=j+1,pred=[1,1,1]))
        q=endpoints(fixture,predfixture,mods,scorer=2,nboot=20)
        need(all(r['TST_EEG_min']==1.5 and r['TST_watch_min']==1. for r in q['nights']),'HF3_NATIVE_TST_AND_MASK')
        row={'subject':'001','session':'001','scorer1_files':'scoring1.tsv','scorer2_files':'scoring2.tsv'}
        payload=dict(pid='001',night=1,time=[0.,30.,60.],X=[[0.]*12]*3,labels1=scoring(raw,row['scorer1_files'],1),labels2=scoring(raw,row['scorer2_files'],2),qc={},window={})
        oldp=temp/'old.json';newp=temp/'new.json';put(oldp,{'token':'old','payload_sha256':token(payload),'data':payload})
        need(enc(feature_cache(newp,'new',oldp,'old',row,raw,lambda:(_ for _ in ()).throw(AssertionError('VALID_CACHE_REBUILT'))))==enc(payload),'HF3_CACHE_MIGRATION')
        bad=read(oldp);bad['payload_sha256']='bad';oldp.write_bytes(enc(bad));newp.unlink();badbytes=oldp.read_bytes()
        need(enc(feature_cache(newp,'new',oldp,'old',row,raw,lambda:payload))==enc(payload) and oldp.read_bytes()==badbytes,'HF3_CORRUPT_LEGACY_REBUILD')
        bad=read(newp);bad['payload_sha256']='bad';newp.write_bytes(enc(bad));need(enc(feature_cache(newp,'new',None,'old',row,raw,lambda:payload))==enc(payload),'HF3_CORRUPT_CURRENT_REBUILD')
        log('P2_S2A_HF3_REGRESSION=PASS phase=7s strict_majority=YES native_TST=YES missing_unscored=YES cache_migrate_rebuild=YES')
        # Two participants cannot satisfy 5x4 nested CV; supplement with 10 fake people.
        recs=[]
        for i in range(10):
            for j in range(4):
                t=np.arange(24)*30.;y=((np.arange(24)+j+i)%5!=0).astype(int);act=np.where(y,.01,.15)+.001*np.sin(t/10+i);dz=np.where(y,.1,3.)+.01*np.cos(t/30+j);X=np.column_stack([c for k in (11,31) for s in (act,dz) for c in ft.centered_statistics(s,k)]);lab=list(zip(t.tolist(),y.tolist()));recs.append(dict(pid=f'p{i:02}',night=j+1,time=t.tolist(),X=X.tolist(),labels1=lab,labels2=lab,window={'window_length_min':12}))
        small={**cfg,'logreg_C':[.1],'probability_thresholds':[.4,.5],'smoothing_epochs':[1,3]};pr,ss,ff=fit_predict(recs,small,mods,Path(td),'nested');pr2,ss2,ff2=fit_predict(recs,small,mods,Path(td),'nested');need(enc([pr,ss,ff])==enc([pr2,ss2,ff2]) and len(ss)==5,'SYNTHETIC_NESTED_RESUME');need(len(endpoints(recs,pr,mods)['people'])==10,'SYNTHETIC_NESTED_ENDPOINT')
        # Separate nondegenerate synthetic variance control using locked A2 fits.
        rng=np.random.default_rng(20261121);ns=[]
        for i in range(10):
            person=rng.normal(0,12);err=rng.normal(0,6)
            for j in range(4):
                e=float(400+person+rng.normal(0,10));w=float(e+err+rng.normal(0,5));ns.append({'participant_id':str(i),'night_index':j+1,'TST_EEG_min':e,'TST_watch_min':w,'error_min':w-e})
        vv=variance(ns,mods,Path(td)/'variance_test',nboot=4);need(vv['point']['floor_rmse_min']>=0 and 0<=vv['error_ICC']<=1 and vv['bootstrap_valid']==4,'SYNTHETIC_VARIANCE');log('P2_S2A_SYNTHETIC_OUTPUT_SHA256='+token(ep,pr,ss,ff,vv))
    need(normalized_stage('1',STAGE_NAMES)==0 and normalized_stage('4',STAGE_NAMES)==1 and normalized_stage('A',STAGE_NAMES)==-1,'SYNTHETIC_LABELS');log('P2_S2A_SYNTHETIC=PASS subjects=2 nights=8 nested_control_subjects=10')

def inventory(root):return {p.relative_to(root).as_posix():sha(p) for p in sorted(root.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.suffix!='.pyc'}

def execute(project):
    before=old=None;summary=None;rc=40;k='NOT_RUN';why='TECHNICAL_FAILURE'
    try:
        api(project);synthetic(project);before=a.preflight(project);out=project/'outputs/P2';raw=project.parent/'Shared_Data/raw/EESM19_ds005185';old=a.hashes(project,out,raw);old.update(pre.accepted_c(project));add=project/'plan/P2_ADDENDUM_ANCHOR.md';need(add.read_bytes()==a.ADDENDUM_V11,'ANCHOR_ADDENDUM_CHANGED');old[add]=sha(add)
        for filename,digest in [('eesm19_audit_v4.csv',pre.V4CSV),('eesm19_audit_v4.json',pre.V4JSON),('EESM19/r1_cohort.csv',COHORT)]:
            p=out/filename;need(sha(p)==digest,'FROZEN_HASH_MISMATCH '+filename);old[p]=digest
        need(sha(project/'configs/t02_a6_config.json')==pre.CFG,'A6_CONFIG_CHANGED');objects=a.raw_check(raw,out);need(len(objects)==326,'RAW_COUNT');need(shutil.disk_usage(project).free>=4*1024**3,'INSUFFICIENT_WORKSPACE_DISK_4_GIB');h=lock(project)
        verify_scoring_metadata(raw,out/'EESM19/r1_cohort.csv')
        code=inventory(HERE);runkey=token(h,COHORT,pre.V4JSON,code);base=project/'.p2_s2a_staging'/runkey[:20];stages=[]
        for seed in (1,12345):
            stagepath=base/f'seed_{seed}';stagepath.mkdir(parents=True,exist_ok=True);done=stagepath/'complete.json';publish=stagepath/'publish'
            if done.exists():need(read(done)==inventory(publish),'STAGE_MANIFEST_CONFLICT');log(f'P2_S2A_STAGE_REUSED={seed}')
            else:
                env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};cmd=[sys.executable,str(HERE/'r1_m1.py'),'--project',str(project),'--stage',str(stagepath),'--runkey',runkey];subprocess.run(cmd,cwd=project,env=env,check=True);put(done,inventory(publish))
            stages.append(publish)
        i1,i2=map(inventory,stages);need(i1==i2 and bool(i1),'T7_BYTE_MISMATCH');k=f'{len(i1)}/{len(i1)}';log('P2_S2A_T7=PASS files='+k)
        check_plan_v11(project);need(a.protected(project)==before and all(sha(p)==v for p,v in old.items()),'PROTECTED_PREPUBLICATION_CHANGED');dest=out/'EESM19/R1';
        for rel,digest in i1.items():
            target=dest/rel;need(not target.exists() or sha(target)==digest,'PUBLICATION_CONFLICT '+rel)
        for rel in i1:once(dest/rel,(stages[0]/rel).read_bytes())
        put(dest/'r1_t7_manifest.json',{'seeds':[1,12345],'files':i1,'byte_identical':True});summary=read(dest/'r1_summary.json');rc=0;why='NONE'
    except Exception as ex:
        traceback.print_exc();why=str(ex);rc=30 if 'HANDOFF_ACCEL_UNITS' in why else 40
    finally:
        if before is not None:
            try:check_plan_v11(project);need(a.protected(project)==before and (old is None or all(sha(p)==v for p,v in old.items())),'PROTECTED_POST_CHANGED');log('P2_PROTECTED_POST=PASS files=2233')
            except Exception:traceback.print_exc();rc=40
        log('R3=NOT_RUN');log('P2_DOWNLOAD=NONE');log('EXIT_CODE='+str(rc))
        if rc==0 and summary:
            d=summary['delta3'];log(f"P2_S2A=PASS N=19 DELTA3_M1={d['value_min']} [{d['ci_lower_min']}; {d['ci_upper_min']}] R1_REPLICATES={summary['R1_REPLICATES']} TRANSFER=NOT_RUN BIDSLEEP_M1_DELTA3={summary['BIDSLEEP_M1_DELTA3']} T7={k}")
        else:log(f'P2_S2A=FAIL N=19 DELTA3_M1=NOT_PUBLISHED [NA; NA] R1_REPLICATES=NOT_RUN TRANSFER=NOT_RUN BIDSLEEP_M1_DELTA3=NOT_RUN T7={k} REASON={why}')
    return rc

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--stage',type=Path);p.add_argument('--runkey');p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:synthetic(HERE/'reference');sys.exit(0)
    if args.stage:stage(args.project.resolve(),args.stage.resolve(),args.runkey);sys.exit(0)
    sys.exit(execute(args.project.resolve()))
