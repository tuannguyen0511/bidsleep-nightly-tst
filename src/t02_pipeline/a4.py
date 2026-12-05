"""NCHU_5090_A02-T02-A4: nested watch-only models and one-way sealing.

The output sidecar records a hash at creation. This code never loads previously
sealed parquet files and never computes metrics on outer test participants.
"""
from __future__ import annotations
import argparse,csv,hashlib,json,os,re,sys,datetime as dt
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from . import stage1 as s1
from . import qc_v2
from . import a4_features as ft
from . import a4_models as mm

TASK='NCHU_5090_A02-T02-A4'
EXPECTED_P1='ea8cc5fc28ac11be97ffed2494147534168cae5bc80d7594ce2387d21fa9d601'
BANNED=re.compile(r'TST|efficiency|WASO|MAE|ICC|bias|Bland',re.I)
CONFIG_SHA_PLACEHOLDER='c1eb7c67006c6ffee9f3e07dcbda9e2ccfdb574bf62430fadd8a3142ee4e7afb'


def read_csv(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def require(condition,message):
    if not condition:raise s1.Blocked(message)


def load_context(project,shared):
    proto=s1.check_protocol(project)
    configpath=project/'configs'/'t02_a4_config.json'
    require(configpath.is_file() and not configpath.is_symlink(),'A4_FROZEN_CONFIG_NOT_FOUND')
    cfg_hash=s1.sha256(configpath)
    require(cfg_hash==CONFIG_SHA_PLACEHOLDER,'A4_CONFIG_HASH_MISMATCH: '+cfg_hash)
    cfg=json.loads(configpath.read_text(encoding='utf-8'))
    require(cfg['protocol_sha256']==proto,'A4_CONFIG_PROTOCOL_CONFLICT')
    p1=project/'outputs/T02/epoch_build_manifest.csv'
    require(p1.is_file() and s1.sha256(p1)==EXPECTED_P1,'A4_P1_MANIFEST_CHANGED')
    windows,win_hash=qc_v2.load_windows(project/'outputs/T02/windows_bidsleep.csv')
    qc_path=project/'outputs/T02/window_qc_v2.csv'
    require(qc_path.is_file(),'A4_QC_V2_NOT_FOUND')
    qcs=read_csv(qc_path)
    stats,gates,c4,c5=qc_v2.aggregate(qcs)
    require(not gates,'A4_QC_V2_GATE: '+ ';'.join(gates))
    # Verify the accepted Director-observed gate conditions before using windows.
    expected={'all_nights':253,'eligible_nights':242,'window_flagged_eligible':5,
              'near_full_eligible':154,'cohort_ge4_participants':41,
              'cohort_ge5_participants':29,'cohort_ge4_eligible_nights':221,
              'real_valid_lt3h_eligible':0}
    for k,v in expected.items():require(stats.get(k)==v,'A4_ACCEPTED_QC_CONFLICT: '+k)
    rows,_=s1.check_t01(project)
    wkeys={(w['participant_id'],int(w['night_index'])) for w in windows}
    qkeys={(w['participant_id'],int(w['night_index'])) for w in qcs}
    require(wkeys==qkeys,'A4_QC_KEYS_MISMATCH')
    return cfg,cfg_hash,windows,win_hash,rows,qc_path,stats


def source_location(shared,nightrow):
    pid=nightrow['participant_id'];folder=nightrow['source_night_folder']
    base=shared/'raw/BIDSleep_v1.0.1/extracted'/pid/folder
    return base/'motion.csv',base/'hr.csv',f'{pid}/{folder}'


def verified_source(project,shared,relative,filename):
    rawbase=shared/'raw/BIDSleep_v1.0.1/extracted'
    f=rawbase/relative/filename
    require(f.is_file() and not f.is_symlink(),'A4_RAW_MISSING: '+filename)
    checks=s1.checksum_table(shared/'raw/BIDSleep_v1.0.1/SHA256SUMS.txt')
    key=relative+'/'+filename
    require(key in checks,'A4_RAW_NOT_REGISTERED: '+key)
    actual=s1.sha256(f)
    if actual!=checks[key]:raise s1.Failed('A4_RAW_SHA256_MISMATCH: '+key)
    return actual


def packet_for_night(project,shared,w,nightrow,config_hash,windows_hash,source_hash):
    pid=w['participant_id'];night=int(w['night_index'])
    base=project/'outputs/T02/cache/a4_features';base.mkdir(parents=True,exist_ok=True)
    stem=f'{pid}_night{night:02d}';datafile=base/(stem+'.npz');meta=base/(stem+'.json')
    input_cache=project/'outputs/T02/cache'/f'{stem}.npz'
    require(input_cache.is_file() and not input_cache.is_symlink(),'A4_P1_CACHE_MISSING: '+stem)
    token={'config_sha':config_hash,'windows_sha':windows_hash,
           'feature_code_sha':source_hash,'p1_cache_sha':s1.sha256(input_cache),
           'motion_sha':None,'hr_sha':None,'pid':pid,'night':night}
    motion,hr,rel=source_location(shared,nightrow)
    # Source hashes are checked even if the feature cache is reused.
    token['motion_sha']=verified_source(project,shared,rel,'motion.csv')
    token['hr_sha']=verified_source(project,shared,rel,'hr.csv')
    if datafile.is_file() and meta.is_file():
        try:
            old=json.loads(meta.read_text(encoding='utf-8'))
            if old['input']==token and old['output_sha256']==s1.sha256(datafile):
                with np.load(datafile,allow_pickle=False) as z:
                    return {k:z[k].copy() for k in z.files},True
        except (OSError,ValueError,KeyError):pass
    with np.load(input_cache,allow_pickle=False) as ep:
        ts=np.asarray(ep['epoch_start_utc'],dtype=float)
        y=np.asarray(ep['expert_label'],dtype=np.int8)
        n=len(ts)
        require(n>0 and len(y)==n,'A4_EPOCH_GRID_INVALID')
        t=float(ts[0])
        act=ft.epoch_enmo(motion,t,n)
        dz=ft.epoch_dz(motion,t,n)
        bpm=ft.epoch_hr_mean(hr,t,n)
        primary=(s1.parse_time(w['window_start_utc']),s1.parse_time(w['window_end_utc']))
        t_main,X_main,basehr,ix_main=ft.feature_packet(ts,act,dz,bpm,*primary)
        require(len(t_main)>0,'A4_EMPTY_PRIMARY_WINDOW')
        # Label-defined sensitivity windows are used only as prediction targets.
        if w.get('sensitivity_start_utc') and w.get('sensitivity_end_utc'):
            sens=(s1.parse_time(w['sensitivity_start_utc']),s1.parse_time(w['sensitivity_end_utc']))
            t_sens,X_sens,_,ix_sens=ft.feature_packet(ts,act,dz,bpm,*sens,baseline=basehr)
        else:
            t_sens=np.empty(0,dtype=float);X_sens=np.empty((0,20),dtype=float)
            ix_sens=np.zeros(n,dtype=bool)
        result={'primary_epoch':t_main,'primary_X':X_main,'primary_y':y[ix_main],
                'primary_act':act[ix_main],
                'sensitivity_epoch':t_sens,'sensitivity_X':X_sens,
                'sensitivity_act':act[ix_sens]}
    tmp=datafile.with_suffix('.npz.a4pending')
    with tmp.open('wb') as fd:np.savez_compressed(fd,**result)
    os.replace(tmp,datafile)
    s1.atomic_write(meta,json.dumps({'input':token,'output_sha256':s1.sha256(datafile)},sort_keys=True)+'\n')
    return result,False


def collect_records(project,shared,windows,rows,cfg_hash,win_hash):
    lookup={(r['participant_id'],int(r['night_index'])):r for r in rows}
    accepted=[w for w in windows if w['valid_expert']=='YES' and
              not int(w['no_window']) and not int(w['window_overlap'])]
    require(len(accepted)>0,'A4_NO_ELIGIBLE_NIGHTS')
    features_sha=hashlib.sha256((s1.sha256(Path(ft.__file__))+s1.sha256(Path(__file__))).encode()).hexdigest()
    records=[];reuse=0
    for k,w in enumerate(sorted(accepted,key=lambda z:(z['participant_id'],int(z['night_index']))),1):
        key=(w['participant_id'],int(w['night_index']))
        if key not in lookup:raise s1.Blocked('A4_NIGHT_KEY_NOT_FOUND')
        d,used=packet_for_night(project,shared,w,lookup[key],cfg_hash,win_hash,features_sha)
        d.update(pid=w['participant_id'],night_index=int(w['night_index']))
        records.append(d);reuse+=int(used)
        if k%10==0 or k==len(accepted):print(f'A4_FEATURE_PROGRESS={k}/{len(accepted)} reused={reuse}',flush=True)
    return records,reuse


def write_splits(project,counts,folds,cfg):
    rows=[]
    for outer in range(5):
        inner=mm.inner_participant_folds([pid for pid in folds if folds[pid]!=outer],outer,cfg)
        for pid in sorted(counts):
            rows.append({'participant_id':pid,'outer_fold':outer,
                         'outer_role':'TEST' if folds[pid]==outer else 'TRAIN',
                         'inner_fold':'' if folds[pid]==outer else inner[pid],
                         'eligible_nights':counts[pid],
                         'stratum':'LE3' if counts[pid]<=3 else 'EQ4' if counts[pid]==4 else 'GE5'})
    path=project/'outputs/T02/split_manifest.csv'
    s1.write_csv(path,list(rows[0]),rows)
    return path


def select_models(project,records,folds,cfg,cfg_sha,win_sha,split_sha):
    out=project/'outputs/T02';selection=out/'model_selection_inner.csv'
    provenance=out/'a4_model_selection_provenance.json'
    token={'config':cfg_sha,'windows':win_sha,'split':split_sha,
           'model_source_sha256':s1.sha256(Path(mm.__file__)),
           'features_sha256':s1.sha256(Path(ft.__file__))}
    if provenance.is_file() and selection.is_file() and not provenance.is_symlink() and not selection.is_symlink():
        try:
            old=json.loads(provenance.read_text(encoding='utf-8'))
            if old['input']==token and old['selection_sha']==s1.sha256(selection):
                saved=old['selection']
                require(saved['selected_model'] in mm.MODELS,'A4_SELECTED_MODEL_INVALID')
                require(len(saved['best'])==15,'A4_SELECTION_INCOMPLETE')
                print('A4_P4_MODEL_SELECTION_REUSED=PASS',flush=True)
                return saved
        except (KeyError,ValueError,OSError):pass
    results=[]
    for k in range(5):
        train_people={p for p in folds if folds[p]!=k}
        heldout_people={p for p in folds if folds[p]==k}
        train_records=[r for r in records if r['pid'] in train_people]
        # The tuning function never receives outer-test records or labels.
        inner=mm.inner_participant_folds(train_people,k,cfg)
        for model in mm.MODELS:
            best=mm.tune(train_records,inner,model,cfg,k,heldout_people)
            results.append(best)
            print(f'A4_P4_TUNING outer={k} model={model} inner={best["n_folds"]}',flush=True)
    selected,means=mm.choose_model(results,cfg)
    table=[]
    for r in results:
        for fold,values in r['inner_rows']:
            table.append({'outer_fold':r['outer_fold'],'model':r['model'],
                          'inner_fold':fold,'row_kind':'VALIDATION',
                          'selected_model':selected,'mean_macro_f1':r['mean_macro_f1'],
                          **values,'best_params':json.dumps(r['params'],sort_keys=True)})
        # One summary row per outer/model for transparent selection provenance.
        table.append({'outer_fold':r['outer_fold'],'model':r['model'],
                      'inner_fold':'','row_kind':'INNER_MEAN',
                      'selected_model':selected,'mean_macro_f1':r['mean_macro_f1'],
                      'accuracy':'','sensitivity':'','specificity':'','macro_f1':'',
                      'f1_sleep':'','f1_wake':'','kappa':'',
                      'best_params':json.dumps(r['params'],sort_keys=True)})
    require(not (out/'sealed_manifest.csv').exists(),'A4_SELECTION_MUST_PRECEDE_SEALING')
    s1.write_csv(selection,list(table[0]),table)
    saved={'selected_model':selected,'model_means':means,
           'best':[{'outer_fold':r['outer_fold'],'model':r['model'],
                    'params':r['params'],'mean_macro_f1':r['mean_macro_f1']} for r in results]}
    s1.atomic_write(provenance,json.dumps({'input':token,'selection_sha':s1.sha256(selection),
                                           'selection':saved},sort_keys=True,separators=(',',':'))+'\n')
    return saved


def seal_once(path:Path,table:pd.DataFrame,provenance:dict):
    """One-way seal. Existing parquet is neither opened nor read for auditing."""
    path.parent.mkdir(parents=True,exist_ok=True)
    marker=path.with_suffix(path.suffix+'.seal.json')
    if path.exists() or marker.exists():
        require(path.is_file() and marker.is_file() and not path.is_symlink(),
                'A4_EXISTING_SEAL_INCOMPLETE_OR_UNSAFE')
        doc=json.loads(marker.read_text(encoding='utf-8'))
        require(doc['input']==provenance and doc['bytes']==path.stat().st_size,
                'A4_EXISTING_SEAL_PROVENANCE_CONFLICT')
        return doc['sha256'],True
    # No source reference label or participant-level outcome enters the file.
    fields=['participant_id','night_index','epoch_utc','window_type','p_sleep','pred_sleep']
    require(list(table.columns)==fields,'A4_SEALED_SCHEMA_MISMATCH')
    tmp=path.with_suffix(path.suffix+'.pending')
    try:
        table.to_parquet(tmp,index=False,engine='pyarrow',compression='zstd')
        digest=s1.sha256(tmp)
        os.replace(tmp,path)
        s1.atomic_write(marker,json.dumps({'input':provenance,'sha256':digest,
                  'bytes':path.stat().st_size,'rows':len(table)},sort_keys=True)+'\n')
    finally:
        if tmp.exists():tmp.unlink()
    return digest,False


def fitted_predict(train_records,target_records,model,params):
    train_X,train_y=mm.training_xy(train_records,model)
    if model=='B0':
        cutoff=mm.b0_threshold(train_records,params['quantile'])
        # Training-only median for imputation of missing activity.
        values=train_X[:,0]
        valid=values[np.isfinite(values)]
        fill=float(np.median(valid)) if len(valid) else float('nan')
        require(np.isfinite(fill),'A4_B0_NO_TRAINING_MEDIAN')
    else:
        fitted=mm.fit_lr(train_X,train_y,model,params['C'])
    output=[]
    for r in target_records:
        for kind in ('primary','sensitivity'):
            X=r[f'{kind}_X']; t=r[f'{kind}_epoch']
            if not len(t):continue
            if model=='B0':
                activity=np.where(np.isfinite(X[:,0]),X[:,0],fill)
                pred=mm.smooth((activity<cutoff).astype(np.int8),params['smoothing'])
                prob=np.full(len(t),np.nan)
            else:
                prob=mm.predict_lr(fitted,X)
                pred=mm.smooth((prob>=params['threshold']).astype(np.int8),params['smoothing'])
            result=pd.DataFrame({'participant_id':pd.Series([r['pid']]*len(t),dtype='string'),
                     'night_index':np.full(len(t),r['night_index'],dtype=np.int32),
                     'epoch_utc':t.astype(float),
                     'window_type':pd.Series(['watch_primary' if kind=='primary'
                                             else 'dreem_sensitivity']*len(t),dtype='string'),
                     'p_sleep':prob.astype(float),'pred_sleep':pred.astype(np.int8)})
            output.append(result)
    if not output:raise s1.Blocked('A4_NO_EPOCHS_TO_SEAL')
    return pd.concat(output,ignore_index=True)


def seal_bidsleep(project,records,folds,selected,cfg,cfg_hash,win_hash,selection_sha):
    out=project/'outputs/T02';rows=[];reused=0
    for k in range(5):
        train=[r for r in records if folds[r['pid']]!=k]
        targets=[r for r in records if folds[r['pid']]==k]
        if not train or not targets:raise s1.Blocked('A4_EMPTY_OUTER_FOLD')
        if {r['pid'] for r in train}&{r['pid'] for r in targets}:
            raise s1.Blocked('T8_OUTER_PARTICIPANT_OVERLAP')
        for model in mm.MODELS:
            found=[b for b in selected['best'] if b['outer_fold']==k and b['model']==model]
            require(len(found)==1,'A4_TUNED_PARAMS_MISSING')
            params=found[0]['params']
            file=out/'sealed'/f'pred_{model}_fold{k}.parquet'
            token={'config_sha':cfg_hash,'windows_sha':win_hash,
                   'selection_sha':selection_sha,'model':model,'fold':k,
                   'sealed_schema_version':1,'features_sha':s1.sha256(Path(ft.__file__)),
                   'models_sha':s1.sha256(Path(mm.__file__))}
            # Reuse a preexisting, immutable seal without opening its content.
            marker=file.with_suffix(file.suffix+'.seal.json')
            if file.is_file() and marker.is_file():
                doc=json.loads(marker.read_text(encoding='utf8'))
                require(doc.get('input')==token and doc.get('bytes')==file.stat().st_size,
                        'A4_SEALED_RESUME_CONFLICT')
                digest=doc['sha256'];count=doc['rows'];reused+=1
            else:
                table=fitted_predict(train,targets,model,params)
                digest,_=seal_once(file,table,token);count=len(table)
                del table
            rows.append({'model':model,'outer_fold':k,'path':file.relative_to(out).as_posix(),
                         'sha256':digest,'rows':count,'selection_sha256':selection_sha})
        print(f'A4_P5_OUTER_SEALED={k+1}/5 reused={reused}',flush=True)
    s1.write_csv(out/'sealed_manifest.csv',list(rows[0]),rows)
    return len(rows),reused


def sleepaccel_sources(shared):
    base=shared/'raw/Sleep-Accel_v1.0.0/extracted'
    motions=sorted(base.rglob('*_acceleration.txt'))
    require(motions,'A4_P6_SOURCE_MISSING')
    by_pid=[]
    for motion in motions:
        pid=motion.name.split('_')[0]
        heart=next(iter(sorted(base.rglob(pid+'_heartrate.txt'))),None)
        label=next(iter(sorted(base.rglob(pid+'_labeled_sleep.txt'))),None)
        require(heart is not None and label is not None,'A4_P6_REQUIRED_SOURCE_MISSING')
        by_pid.append((pid,motion,heart,label))
    require(len(by_pid)==len({r[0] for r in by_pid}), 'A4_P6_DUPLICATE_PERSON')
    return base,by_pid


def read_external(path,separator):
    data=[]
    for chunk in pd.read_csv(path,header=None,sep=separator,dtype=str,chunksize=150000):
        values=chunk.apply(pd.to_numeric,errors='coerce').to_numpy(float)
        if values.shape[1] not in (2,4):raise s1.Blocked('A4_P6_BAD_SOURCE_COLUMNS')
        values=values[np.isfinite(values).all(axis=1)]
        if len(values):data.append(values)
    require(data,'A4_P6_NO_VALID_RECORDS')
    return np.concatenate(data)


def external_e1(shared,sources):
    base=shared/'raw/Sleep-Accel_v1.0.0/extracted'
    checks=s1.checksum_table(shared/'raw/Sleep-Accel_v1.0.0/SHA256SUMS.txt')
    results=[]
    for pid,motion,heart,label in sources:
        for f in (motion,heart,label):
            relative=f.relative_to(base).as_posix()
            choices=[v for key,v in checks.items() if key==relative or key.endswith('/'+relative)]
            require(len(choices)==1,'A4_P6_SOURCE_CHECKSUM_AMBIGUOUS')
            if s1.sha256(f)!=choices[0]:raise s1.Failed('A4_P6_SOURCE_HASH_MISMATCH')
        sample=read_external(motion,r'\s+')
        require(sample.shape[1]==4,'A4_P6_ACCEL_SCHEMA_INVALID')
        norm=np.linalg.norm(sample[:,1:4],axis=1)
        med=float(np.median(norm))
        results.append({'participant_id':pid,'median_norm_g':med,
                        'p5_norm_g':float(np.percentile(norm,5)),
                        'p95_norm_g':float(np.percentile(norm,95)),
                        'pass_e1':int(.90<=med<=1.10)})
    ok=sum(row['pass_e1'] for row in results)
    return results,ok>=.95*len(results)


def external_features(pid,motion,heart,label):
    # PhysiNet Sleep-Accel clock is seconds since PSG start: no UTC inference.
    accel=read_external(motion,r'\s+');hr=read_external(heart,',')
    labeltime=read_external(label,r'\s+')[:,0]  # timestamps only, never stage codes
    require(accel.shape[1]==4 and hr.shape[1]==2,'A4_P6_SOURCE_SCHEMA_INCOMPATIBLE')
    start=float(np.floor(min(accel[:,0].min(),hr[:,0].min())/30)*30)
    stop=float(max(accel[:,0].max(),hr[:,0].max()))
    n=int(np.ceil((stop-start+30)/30))
    require(1<=n<=6000,'A4_P6_EPOCH_RANGE_INVALID')
    ix_a=np.floor((accel[:,0]-start)/30).astype(int)
    ix_h=np.floor((hr[:,0]-start)/30).astype(int)
    ca=np.bincount(ix_a,minlength=n);ch=np.bincount(ix_h,minlength=n)
    shared_ix=np.flatnonzero((ca>0)&(ch>0))
    require(len(shared_ix)>0,'A4_P6_NO_JOINT_SENSOR_EPOCH')
    t0=start+30*int(shared_ix[0]);search_end=min(t0+57600,stop+30)
    angle,pres=ft.raw_xyz_to_5s(motion,t0,search_end,separator=r'\s+')
    from .hdcza import classify_window
    window=classify_window(angle,pres,pid,1)
    if window['no_window']:return None,'NO_WINDOW'
    main_start=t0+5*window['start_bin'];main_end=t0+5*window['end_bin']
    epoch_t=start+30*np.arange(n,dtype=float)
    act=np.full(n,np.nan)
    norm=np.linalg.norm(accel[:,1:4],axis=1)
    val=np.maximum(norm-1,0)
    sums=np.bincount(ix_a,weights=val,minlength=n)
    np.divide(sums,ca,out=act,where=ca>0)
    dz=np.full(n,np.nan)
    changes=np.full(len(angle),np.nan)
    good=pres[1:]&pres[:-1]
    changes[1:][good]=np.abs(np.diff(angle))[good]
    idx=np.floor((t0+5*np.arange(len(angle))-start)/30).astype(int)
    valid=np.isfinite(changes)&(idx>=0)&(idx<n)
    sx=np.bincount(idx[valid],weights=changes[valid],minlength=n)
    cx=np.bincount(idx[valid],minlength=n)
    np.divide(sx,cx,out=dz,where=cx>0)
    bpm=np.full(n,np.nan)
    vs=np.bincount(ix_h,weights=hr[:,1],minlength=n)
    np.divide(vs,ch,out=bpm,where=ch>0)
    primary_epoch,primary_X,baseline,_=ft.feature_packet(epoch_t,act,dz,bpm,main_start,main_end)
    if not len(primary_epoch):return None,'NO_EPOCH_IN_WINDOW'
    sensitivity_epoch,sensitivity_X,_,_=ft.feature_packet(epoch_t,act,dz,bpm,
                              float(np.min(labeltime)),float(np.max(labeltime)+30),baseline=baseline)
    return dict(pid=pid,night_index=1,primary_epoch=primary_epoch,primary_X=primary_X,
                sensitivity_epoch=sensitivity_epoch,sensitivity_X=sensitivity_X),'OK'


def seal_sleepaccel(project,shared,records,cfg,cfg_hash,win_hash,selected,selection_sha):
    base,sources=sleepaccel_sources(shared)
    e1,passed=external_e1(shared,sources)
    out=project/'outputs/T02'
    s1.write_csv(out/'sleepaccel_e1_by_session.csv',list(e1[0]),e1)
    s1.atomic_write(out/'sleepaccel_e1_summary.json',json.dumps({
        'sessions_total':len(e1),'sessions_pass':sum(r['pass_e1'] for r in e1),
        'source_units':'g','source_axes':'Apple Watch x,y,z',
        'pass_gate':bool(passed),
        'source':'https://physionet.org/content/sleep-accel/1.0.0/'},sort_keys=True)+'\n')
    if not passed:raise s1.Blocked('P6_SLEEPACCEL_E1_NOT_PASSED')
    model=selected['selected_model']
    people={r['pid'] for r in records}
    maps=mm.inner_participant_folds(people,0,cfg,external=True)
    tuned=mm.tune(records,maps,model,cfg,outer_fold=5)
    params=tuned['params']
    # Explicitly selecting on all BIDSleep inner folds only.
    rows=[];excluded=[]
    Xtrain,Ytrain=mm.training_xy(records,model)
    if model=='B0':
        cutoff=mm.b0_threshold(records,params['quantile'])
        finite=Xtrain[:,0][np.isfinite(Xtrain[:,0])]
        fill=float(np.median(finite))
    else:fitted=mm.fit_lr(Xtrain,Ytrain,model,params['C'])
    for i,(pid,motion,hr,label) in enumerate(sources,1):
        record,note=external_features(pid,motion,hr,label)
        if record is None:
            excluded.append({'participant_id':pid,'reason':note});continue
        parts=[]
        for kind in ('primary','sensitivity'):
            X=record[f'{kind}_X'];time=record[f'{kind}_epoch']
            if not len(time):continue
            if model=='B0':
                act=np.where(np.isfinite(X[:,0]),X[:,0],fill)
                pred=mm.smooth((act<cutoff).astype(np.int8),params['smoothing'])
                probs=np.full(len(time),np.nan)
            else:
                probs=mm.predict_lr(fitted,X)
                pred=mm.smooth((probs>=params['threshold']).astype(np.int8),params['smoothing'])
            parts.append(pd.DataFrame({'participant_id':pd.Series([pid]*len(time),dtype='string'),
                'night_index':np.full(len(time),1,dtype=int),
                'epoch_utc':np.full(len(time),np.nan),
                'window_type':pd.Series(['watch_primary' if kind=='primary' else
                                        'label_sensitivity']*len(time),dtype='string'),
                'p_sleep':probs,'pred_sleep':pred,
                'epoch_relative_s':time}))
        if not parts:excluded.append({'participant_id':pid,'reason':'NO_EPOCH'});continue
        packet=pd.concat(parts,ignore_index=True)
        dest=out/'sealed'/f'pred_{model}_sleepaccel_{pid}.parquet'
        token={'config_sha':cfg_hash,'selection_sha':selection_sha,'model':model,
               'participant_id':pid,'external_clock':'seconds_since_psg_start',
               'p6_e1_file_sha':s1.sha256(out/'sleepaccel_e1_by_session.csv')}
        # External parquet adds relative time; it has no fabricated UTC timestamp.
        # The generic sealed writer supports only six-column BIDSleep packets.
        marker=dest.with_suffix('.parquet.seal.json')
        if dest.exists() or marker.exists():
            require(dest.is_file() and marker.is_file(),'P6_SEAL_INCOMPLETE')
            doc=json.loads(marker.read_text(encoding='utf8'))
            require(doc['input']==token and doc['bytes']==dest.stat().st_size,'P6_SEAL_CONFLICT')
            digest=doc['sha256']
        else:
            tmp=dest.with_suffix('.parquet.pending');dest.parent.mkdir(parents=True,exist_ok=True)
            try:
                packet.to_parquet(tmp,index=False,engine='pyarrow',compression='zstd')
                digest=s1.sha256(tmp);os.replace(tmp,dest)
                s1.atomic_write(marker,json.dumps({'input':token,'sha256':digest,
                         'bytes':dest.stat().st_size,'rows':len(packet)},sort_keys=True)+'\n')
            finally:
                if tmp.exists():tmp.unlink()
        rows.append({'model':model,'participant_id':pid,'path':dest.relative_to(out).as_posix(),
                     'sha256':digest,'rows':len(packet),'clock':'relative_seconds'})
        print(f'A4_P6_PROGRESS={i}/{len(sources)} sealed={len(rows)}',flush=True)
    require(rows,'P6_NO_VALID_SESSIONS')
    s1.write_csv(out/'sleepaccel_sealed_manifest.csv',list(rows[0]),rows)
    if excluded:s1.write_csv(out/'sleepaccel_inference_exclusions.csv',list(excluded[0]),excluded)
    return {'p6_sessions':len(sources),'p6_sessions_sealed':len(rows),
            'p6_selected_model':model,'p6_tuning_inner_macro_f1':tuned['mean_macro_f1'],
            'p6_sealed_manifest_sha256':s1.sha256(out/'sleepaccel_sealed_manifest.csv')}


def source_snapshot(project,shared):
    # These are locked metadata files, not 30+ GB raw recordings. Sources
    # consumed during processing get per-file checksum validation separately.
    files=[*sorted((project/'plan').rglob('*')),
           project/'PROJECT_STATE.md',project/'logs/DEVIATION_LOG.md',
           *sorted((project/'outputs/T01').rglob('*')),
           *sorted((shared/'checksums').glob('*.sha256')),
           shared/'DATA_SOURCE_REGISTRY.md']
    return {str(p):s1.sha256(p) for p in files if p.is_file()}


def report_a4(project,values,status,issue=''):
    root=project/'reports';root.mkdir(parents=True,exist_ok=True)
    path=root/'NCHU_5090_A02-T02-A4_EXECUTOR_REPORT.md'
    body='\n'.join([
        f'EXECUTOR REPORT | {TASK}',
        'TECHNICAL_STATUS: '+status,
        'COMMAND_RUN: run_t02_a4.sh',
        'PROTOCOL: plan/PROTOCOL_A02_v1.3.md',
        'LOCKED_ITEMS_UNCHANGED: '+values.get('locked_items_unchanged','NOT_VERIFIED'),
        'VALIDATION: '+json.dumps(values,sort_keys=True,allow_nan=False),
        'COMPARATOR: NOT_RUN: no approved local adapter verified',
        'SEALED_OUTPUTS_READ_BACK: NO',
        'OUTER_TEST_REFERENCE_EVALUATION: NOT_PERFORMED',
        'OPEN_ITEMS: '+(issue or 'NONE_OBSERVED'),
        'NEXT_ACTION: Director review of technical evidence; gate unchanged',''])
    if BANNED.search(body):raise s1.Failed('A4_REPORT_PROHIBITED_FIELD')
    s1.atomic_write(path,body)
    return path


def handoff(project,values,issue):
    body='\n'.join([f'DIRECTOR HANDOFF | {TASK} | DECISION REQUIRED',
            'Project root: '+str(project),
            'Protocol: plan/PROTOCOL_A02_v1.3.md',
            'Read reports/NCHU_5090_A02-T02-A4_EXECUTOR_REPORT.md and logs/NCHU_5090_A02-T02-A4_*.log',
            'Observed status: PARTIAL', 'Observed: '+json.dumps(values,sort_keys=True),
            'Unresolved: '+issue,
            'Do not open sealed outputs or change protocol. Please issue an explicit next task order.',''])
    if BANNED.search(body):raise s1.Failed('A4_HANDOFF_PROHIBITED_FIELD')
    s1.atomic_write(project/'reports/NCHU_5090_A02-T02-A4_DIRECTOR_HANDOFF.md',body)


def run(project,shared,rerun=False):
    s1.check_environment()
    import importlib.metadata as im
    require(im.version('pyarrow')=='19.0.1','A4_PYARROW_PIN_MISMATCH')
    cfg,cfg_sha,windows,win_sha,nightrows,qcpath,stats=load_context(project,shared)
    snapshot=source_snapshot(project,shared)
    values={'config_sha256':cfg_sha,'protocol_sha256':cfg['protocol_sha256'],
            'p1_manifest_sha256':EXPECTED_P1,'p2_windows_sha256':win_sha,
            'window_qc_v2_sha256':s1.sha256(qcpath),'qc_eligible_nights':stats['eligible_nights'],
            'qc_flagged_nights':stats['window_flagged_eligible'],
            'main_cohort_ge4':stats['cohort_ge4_participants'],
            'main_cohort_ge5':stats['cohort_ge5_participants']}
    lengths=[float(w['window_hours']) for w in windows if w['window_hours'] not in ('',None) and not int(w['no_window'])]
    if lengths:
        values.update(window_hours_min=float(min(lengths)),window_hours_median=float(np.median(lengths)),
                      window_hours_max=float(max(lengths)))
    values['main_eligible_nights']=stats['cohort_ge4_eligible_nights']
    values['sensitivity_ge4_participants']=stats['sensitivity_ge4_participants']
    counts=mm.accepted_groups(windows)
    folds=mm.participant_folds(counts,cfg)
    path=write_splits(project,counts,folds,cfg)
    split_sha=s1.sha256(path);values['split_manifest_sha256']=split_sha
    print(f'A4_P3_COMPLETE participants={len(folds)} folds=5 split_sha256={split_sha}',flush=True)
    records,reused=collect_records(project,shared,windows,nightrows,cfg_sha,win_sha)
    values.update(nights_model_input=len(records),feature_cache_reused=reused)
    saved=select_models(project,records,folds,cfg,cfg_sha,win_sha,split_sha)
    selection_sha=s1.sha256(project/'outputs/T02/model_selection_inner.csv')
    values['selected_model']=saved['selected_model']
    values['inner_model_macro_f1_means']=saved['model_means']
    values['model_selection_inner_sha256']=selection_sha
    print('A4_P4_SELECTION_COMPLETE model='+saved['selected_model'],flush=True)
    n,reuse=seal_bidsleep(project,records,folds,saved,cfg,cfg_sha,win_sha,selection_sha)
    values.update(p5_sealed_files=n,p5_sealed_reused=reuse,
                  sealed_manifest_sha256=s1.sha256(project/'outputs/T02/sealed_manifest.csv'))
    p6_issue=''
    try:values.update(seal_sleepaccel(project,shared,records,cfg,cfg_sha,win_sha,saved,selection_sha))
    except s1.Blocked as e:
        p6_issue='P6_ONLY: '+str(e)
        print('A4_P6_DIRECTOR_HANDOFF: '+str(e),flush=True)
    if source_snapshot(project,shared)!=snapshot:
        raise s1.Failed('A4_FROZEN_ITEMS_CHANGED')
    if s1.sha256(project/'outputs/T02/windows_bidsleep.csv')!=win_sha:
        raise s1.Failed('A4_ACCEPTED_WINDOWS_CHANGED')
    values['locked_items_unchanged']='YES'
    values['no_outer_scoring']='YES'
    values['sealed_contents_not_reopened']='YES'
    if p6_issue:
        report_a4(project,values,'PARTIAL',p6_issue);handoff(project,values,p6_issue)
        raise s1.Blocked(p6_issue)
    report_a4(project,values,'PASS')
    print('A4_P7_FINAL_REPORT='+json.dumps(values,sort_keys=True),flush=True)
    return values


def main():
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','rerun','preflight'])
    p.add_argument('--project',required=True,type=Path);p.add_argument('--shared',required=True,type=Path)
    a=p.parse_args()
    try:
        if a.mode=='preflight':
            s1.check_environment();load_context(a.project,a.shared)
            print('A4_PREFLIGHT_PASS',flush=True);return 0
        run(a.project,a.shared,rerun=a.mode=='rerun');return 0
    except s1.Blocked as e:
        print('TASK_BLOCKED: '+str(e),flush=True)
        # Preserve a Director-readable prompt when the run hits a gate.
        if a.mode!='preflight':
            try:
                facts={'task':TASK,'stage':'A4','locked_items_unchanged':'NOT_VERIFIED'}
                existing=a.project/'reports/NCHU_5090_A02-T02-A4_EXECUTOR_REPORT.md'
                if not existing.is_file():report_a4(a.project,facts,'PARTIAL',str(e))
                handoff(a.project,facts,str(e))
            except Exception:pass
        return 30
    except (s1.Failed,ValueError,KeyError,RuntimeError,ImportError) as e:
        print('TASK_FAIL: '+type(e).__name__+': '+str(e),flush=True)
        return 40

if __name__=='__main__':sys.exit(main())
