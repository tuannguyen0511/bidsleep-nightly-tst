"""T03-B exploratory-only strong comparator and night-curve pipeline.

The source NEVER opens an existing T02 A6 sealed parquet. All T02/T03
artifacts remain byte-identical, and all new files live in T03B namespaces.
"""
from __future__ import annotations
import argparse, collections, csv, datetime as dt, hashlib, io, json, os, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.t02_pipeline import a4 as a4, a4_features as ft, a4_models as mm, p6_a5 as a5
from src.t03 import inputs as i3, runner as t03, statistics as st, a2
from . import core, gb

TASK='NCHU_5090_A02-T03-B'
DECLARATION='EXPLORATORY: declared after unblinding on 2026-11-22'
REPO='https://github.com/BIDSLabUMass/SLAMSS-IFS'
REPO_COMMIT='088e363873b4ac5b27bc23fb038abc052889698c'
EXPECTED_A2_REPORT='e30ceba30390f8cdd730995df6d4404e5c627c3dae41bbe86fe04495c9a915a3'
DATA_ROOTS=('outputs/T02','outputs/T03')
CONFIG_GLOBS=('t02*.json','t03*.json')


def sha(path):return i3.sha(path)

def require(ok,msg):core.require(ok,msg)

def enc_json(doc):return (json.dumps(doc,sort_keys=True,ensure_ascii=False,indent=2,allow_nan=False)+'\n').encode('utf-8')

def csv_payload(rows,columns=None):
    require(bool(rows),'EMPTY_OUTPUT_ROWS')
    columns=list(rows[0]) if columns is None else list(columns)
    f=io.StringIO(newline='');w=csv.DictWriter(f,columns,lineterminator='\n',extrasaction='ignore')
    w.writeheader()
    for r in rows:w.writerow({k:(r.get(k,'') if r.get(k,'') is not None else '') for k in columns})
    return f.getvalue().encode('utf-8')


def write_once(path,blob):
    """Idempotent immutable output creation. No overwrite on byte mismatch."""
    path=Path(path);require(not path.is_symlink(),'OUTPUT_SYMLINK_'+str(path))
    digest=hashlib.sha256(blob).hexdigest()
    if path.exists():
        require(path.is_file() and sha(path)==digest,'EXISTING_OUTPUT_CONFLICT_'+path.name)
        return digest
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_name(path.name+'.t03b_pending')
    require(not temp.exists(),'PENDING_OUTPUT_CONFLICT_'+path.name)
    try:
        with temp.open('xb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()
    return sha(path)


def write_csv(path,rows,columns=None):return write_once(path,csv_payload(rows,columns))


def load_csv(path):return i3.rows(path)


def verified_snapshot(project):
    """All currently present T02/T03 bytes plus frozen T02/T03 configs/protocol."""
    relevant=[]
    for root in DATA_ROOTS:
        base=project/root
        require(base.is_dir(),'PROTECTED_ROOT_MISSING_'+root)
        relevant.extend(p for p in base.rglob('*') if p.is_file() or p.is_symlink())
    for g in CONFIG_GLOBS:
        relevant.extend(p for p in (project/'configs').glob(g) if p.name!='t03b_config.json')
    relevant.append(project/'plan/PROTOCOL_A02_v1.3.md')
    mapping={}
    for f in sorted(set(relevant)):
        require(f.is_file() and not f.is_symlink(),'PROTECTED_FILE_UNSAFE_'+str(f))
        mapping[f.relative_to(project).as_posix()]=sha(f)
    return mapping


def preflight(project,shared,cfg,package):
    require(cfg['task']==TASK and cfg['analysis_label']==DECLARATION,'CONFIG_TASK_OR_LABEL')
    require(cfg['seed']==20261121 and cfg['bootstrap']==2000,'BOOTSTRAP_SEED_OR_COUNT_CHANGED')
    require(cfg['song']['commit']==REPO_COMMIT,'SONG_COMMIT_CHANGED')
    require(cfg['thresholds']==json.loads((project/'configs/t02_a6_config.json').read_text(encoding='utf-8'))['probability_thresholds'],'A6_THRESHOLD_GRID_CHANGED')
    require(cfg['smoothing']==[1,3,5,7] and cfg['gb_grid']==gb.GB_GRID,'GB_CONFIG_CHANGED')
    require(sha(project/'reports/NCHU_5090_A02-T03-A2_EXECUTOR_REPORT.md')==EXPECTED_A2_REPORT,'ACCEPTED_A2_REPORT_HASH_MISMATCH')
    review=project/'reports/DIRECTOR_REVIEW_T03_2026-11-22.md'
    require(review.is_file() and not review.is_symlink() and 'ACCEPTED' in review.read_text(encoding='utf8').upper(), 'DIRECTOR_T03_ACCEPTANCE_MISSING')
    for rel,expected in i3.LOCKS.items():i3.require_sha(project/rel,expected,rel)
    cfg_t03=json.loads((project/'configs/t03_config.json').read_text(encoding='utf8'))
    _,evidence=i3.preflight(project,cfg_t03) # Hash 42 sealed WITHOUT parquet decode.
    require(len(evidence)==42,'SEALED_FILE_COUNT_NOT_42')
    require(not any('superseded' in x['path'].lower() for x in evidence),'SUPERSEDED_A5_FORBIDDEN')
    # Upstream source integrity and frozen selection / split.
    selection=json.loads((project/'outputs/T02/a6_model_selection_provenance.json').read_text(encoding='utf8'))
    require(selection['selection']['selected_model']=='M2','M2_NO_LONGER_SELECTED')
    require(selection['selection_sha']==sha(project/'outputs/T02/model_selection_inner.csv'),'A6_SELECTION_HASH_CHANGED')
    split=load_csv(project/'outputs/T02/split_manifest.csv')
    byperson=collections.defaultdict(list)
    for row in split:byperson[str(row['participant_id'])].append(row)
    folds={}
    for pid,rows in byperson.items():
        require(len(rows)==5 and sum(r['outer_role']=='TEST' for r in rows)==1,
                'SPLIT_5_FOLDS_INVALID')
        folds[pid]=int(next(r['outer_fold'] for r in rows if r['outer_role']=='TEST'))
        require(set(int(r['outer_fold']) for r in rows)==set(range(5)),'SPLIT_FOLD_SEQUENCE')
    require(len(folds)==47,'SPLIT_PARTICIPANT_COUNT')
    windows=load_csv(project/'outputs/T02/windows_bidsleep.csv')
    return folds,windows,evidence


def song_status(project,cfg):
    """Evidence-based B1a-only handoff; never silently approximate notebook weights.

    Official training notebook (pinned) loads preprocessed MAT keys hr,hr2,act,
    clock,time,hz,stg_cor_cln; sets 1000 epochs and 2-GPU DataParallel, uses
    literal CUDA allocations and fixed 1200-epoch tensors. There is no
    verified original-data-to-notebook adapter for frozen outer splits.
    """
    status='SONG_NOT_RUN'
    reason=('Published notebook uses fixed .mat arrays (hr,hr2,act,clock,time,hz,stg_cor_cln), '
            '2-GPU DataParallel, CUDA tensor allocations, EPOCH=1000 and 600/1200 epoch '
            'tensors; a five-fold exact-data adapter and CPU <24h benchmark have not '
            'been verified. No pretrained weights or outer-test-contaminated models used.')
    return {'analysis':DECLARATION,'model':'B1a_Song_SLAMSS_IFS','status':status,
            'reason':reason,'repository':REPO,'commit':cfg['song']['commit'],
            'doi':'10.1109/TBME.2025.3612158','training_executed':False,
            'requires_director_handoff':True}


def split_inner(folds,outer,config):
    outtrain=sorted(pid for pid in folds if folds[pid]!=outer)
    test=set(pid for pid in folds if folds[pid]==outer)
    inner=mm.inner_participant_folds(outtrain,outer,config)
    require(set(inner)==set(outtrain) and not set(inner)&test,'SPLIT_T3_T8_MISMATCH')
    return inner,test


def extra_feature_records(project,shared,records,windows):
    """Reconstruct ONLY new 61-epoch stats; verify old 20 against frozen A4."""
    wmap={(w['participant_id'],int(w['night_index'])):w for w in windows}
    nmap={(r['participant_id'],int(r['night_index'])):r
          for r in load_csv(project/'outputs/T01/night_manifest_bidsleep.csv')}
    augmented=[];root=project/'outputs/T03B/cache/feature61'
    original=project/'outputs/T02/cache/a4_features'
    for ix,r in enumerate(records,1):
        pid=str(r['pid']);night=int(r['night_index']);w=wmap[(pid,night)]
        stem=f'{pid}_night{night:02d}';meta=original/(stem+'.json')
        prior=json.loads(meta.read_text(encoding='utf8'))
        current_sha=sha(original/(stem+'.npz'))
        require(prior['output_sha256']==current_sha,'A4_ORIGINAL_CACHE_CHANGED')
        token={'prior_a4_cache_sha256':current_sha,
               'motion_sha256':prior['input']['motion_sha'],
               'hr_sha256':prior['input']['hr_sha'],
               'feature61_version':'T03B-61-v1',
               'windows_sha256':i3.LOCKS['outputs/T02/windows_bidsleep.csv']}
        out=root/(stem+'.npz');side=root/(stem+'.json')
        if out.exists() or side.exists():
            require(out.is_file() and side.is_file() and not out.is_symlink(),
                    'INCOMPLETE_61_FEATURE_CACHE')
            doc=json.loads(side.read_text(encoding='utf8'))
            require(doc['token']==token and doc['sha256']==sha(out),'61_FEATURE_CACHE_CONFLICT')
            with np.load(out,allow_pickle=False) as z:
                d={k:z[k].copy() for k in z.files}
        else:
            raw_motion,raw_hr,raw_relative=a4.source_location(shared,nmap[(pid,night)])
            require(a4.verified_source(project,shared,raw_relative,'motion.csv')==token['motion_sha256'],
                    'RAW_MOTION_HASH_CHANGED')
            require(a4.verified_source(project,shared,raw_relative,'hr.csv')==token['hr_sha256'],
                    'RAW_HR_HASH_CHANGED')
            # Retrieve verified P1 epoch clock; native label values are not used for feature generation.
            cache=project/'outputs/T02/cache'/f'{stem}.npz'
            with np.load(cache,allow_pickle=False) as p1:
                grid=np.asarray(p1['epoch_start_utc'],dtype=float)
            start=float(grid[0]);n=len(grid)
            act=ft.epoch_enmo(raw_motion,start,n)
            dz=ft.epoch_dz(raw_motion,start,n)
            hr=ft.epoch_hr_mean(raw_hr,start,n)
            low=t03.parse_time(w['window_start_utc']);high=t03.parse_time(w['window_end_utc'])
            pt,pX,base,pix=gb.with_61(grid,act,dz,hr,low,high)
            if w.get('sensitivity_start_utc') and w.get('sensitivity_end_utc'):
                sl=t03.parse_time(w['sensitivity_start_utc']);sh=t03.parse_time(w['sensitivity_end_utc'])
                stime,sX,_,_=gb.with_61(grid,act,dz,hr,sl,sh,base)
            else:stime=np.empty(0);sX=np.empty((0,30))
            require(np.array_equal(pt,np.asarray(r['primary_epoch'],dtype=float)) and
                    np.array_equal(stime,np.asarray(r['sensitivity_epoch'],dtype=float)),
                    'B1B_PRIMARY_SENSITIVITY_TIMESTAMP_MISMATCH')
            for a,b in ((pX[:,:20],r['primary_X']),(sX[:,:20],r['sensitivity_X'])):
                require(np.allclose(a,b,rtol=1e-9,atol=1e-8,equal_nan=True),
                        'B1B_A4_ORIGINAL_20_FEATURES_DIFFER')
            d={'primary_XB':pX,'sensitivity_XB':sX,
               'primary_epoch':pt,'sensitivity_epoch':stime}
            root.mkdir(parents=True,exist_ok=True)
            tmp=out.with_suffix('.npz.pending')
            require(not tmp.exists(),'B1B_UNVERIFIED_PENDING')
            with tmp.open('xb') as fh:np.savez_compressed(fh,**d)
            os.replace(tmp,out)
            write_once(side,enc_json({'token':token,'sha256':sha(out)}))
        merged={**r,**d};augmented.append(merged)
        if ix%20==0 or ix==len(records):
            print(f'T03B_B1B_FEATURE_PROGRESS={ix}/{len(records)}',flush=True)
    return augmented


def b1b_predict(project,records,folds,cfg):
    """Outer TEST person labels are never passed to tune or fit."""
    from src.t02_pipeline import a4_models as mm
    a6cfg=json.loads((project/'configs/t02_a6_config.json').read_text(encoding='utf8'))
    out=project/'outputs/T03B';cache=out/'cache/b1b';cache.mkdir(parents=True,exist_ok=True)
    all_rows=[];param_rows=[]
    for k in range(5):
        inner,test=split_inner(folds,k,a6cfg)
        train=[r for r in records if r['pid'] in inner]
        held=[r for r in records if r['pid'] in test]
        require(len(held)>0 and len(train)>0 and not({r['pid'] for r in train}&{r['pid'] for r in held}),
                'B1B_T3_T8_LEAKAGE')
        fsel=cache/f'outer{k}_best.json'
        token={'task':TASK,'outer_fold':k,'training_ids':sorted(inner),
               'heldout_ids':sorted(test),'config_sha256':sha(project/'configs/t03b_config.json'),
               'a6_split_sha256':i3.LOCKS['outputs/T02/split_manifest.csv'],
               'feature_sha256':hashlib.sha256(json.dumps([(r['pid'],r['night_index'],
                       hashlib.sha256(np.nan_to_num(r['primary_XB'],nan=0.).tobytes()).hexdigest())
                       for r in records],sort_keys=True).encode('utf8')).hexdigest()}
        if fsel.exists():
            payload=json.loads(fsel.read_text(encoding='utf8'))
            require(payload['token']==token,'B1B_TUNING_CHECKPOINT_CHANGED')
            selected=payload['selection'];reused=True
            require(selected['inner_n']==4 and selected['grid_candidates']==8*len(cfg['thresholds'])*len(cfg['smoothing']),
                    'B1B_CACHED_GRID_INVALID')
        else:
            selected=gb.tune(train,inner,test,cfg['thresholds'],cfg['smoothing'])
            write_once(fsel,enc_json({'token':token,'selection':selected}));reused=False
        print(f'T03B_B1B_TUNE outer={k} reused={int(reused)} inner_macro_f1={selected["inner_macro_f1"]:.8f}',flush=True)
        params=selected['params']
        names={key:params[key] for key in ('learning_rate','max_leaf_nodes','max_iter')}
        pred=cache/f'outer{k}_pred.csv'
        side=cache/f'outer{k}_pred.json'
        pred_token={'tuning_checkpoint_sha256':sha(fsel),
                    'feature_sha256':token['feature_sha256'],
                    'outer_fold':k,'heldout_ids':sorted(test)}
        if pred.exists() or side.exists():
            require(pred.is_file() and side.is_file() and not pred.is_symlink(),
                    'B1B_PREDICTION_CHECKPOINT_INCOMPLETE')
            evidence=json.loads(side.read_text(encoding='utf8'))
            require(evidence['token']==pred_token and evidence['prediction_sha256']==sha(pred),
                    'B1B_PREDICTION_CHECKPOINT_HASH_INVALID')
            all_rows.extend(load_csv(pred))
        else:
            clf=gb.fit(train,**names,seed=cfg['seed'])
            rows=gb.predict_records(clf,held,params)
            require(len(rows)>0,'B1B_OUTER_EMPTY_PREDICTION')
            pred_sha=write_csv(pred,rows,['participant_id','night_index','epoch_utc','window_type','p_sleep','pred_sleep','analysis'])
            write_once(side,enc_json({'token':pred_token,'prediction_sha256':pred_sha,'rows':len(rows)}))
            all_rows.extend(rows)
        param_rows.append({'outer_fold':k,'model':'B1b_HGB','best_params_json':json.dumps(params,sort_keys=True),
                          'inner_macro_f1':selected['inner_macro_f1'],'inner_n':4,
                          'train_n_people':len(inner),'test_n_people':len(test),'analysis':'EXPLORATORY'})
        print(f'T03B_B1B_OUTER_PRED={k+1}/5',flush=True)
    require({(str(r['participant_id']),int(r['night_index'])) for r in all_rows if r['window_type']=='watch_primary'}==
            {(r['pid'],int(r['night_index'])) for r in records},'B1B_MISSING_NIGHT_PREDICTIONS')
    return all_rows,param_rows


def comparator_catalog(rows,folds,labels):
    """Reconstruct held-out predictions; never load an A6 parquet."""
    bucket=collections.defaultdict(list)
    for row in rows:
        pid=str(row['participant_id']);night=int(row['night_index'])
        require(pid in folds and (pid,night) in labels,'B1B_PREDICTION_PERSON_UNKNOWN')
        typ=str(row['window_type'])
        require(typ in ('watch_primary','dreem_sensitivity'),'B1B_BAD_WINDOW_TYPE')
        bucket[(pid,night,typ)].append(row)
    catalog={};truth=[];pred=[]
    for (pid,night,typ),rr in sorted(bucket.items()):
        rr=sorted(rr,key=lambda r:float(r['epoch_utc']))
        times=np.asarray([float(r['epoch_utc']) for r in rr])
        values=np.asarray([int(r['pred_sleep']) for r in rr],dtype=np.int8)
        require(len(times)>0 and np.all(np.diff(times)>0) and
                np.isin(values,[0,1]).all(),'B1B_PREDICTION_EPOCH_INVALID')
        native=labels[(pid,night)]
        grid=native['time']
        idx=np.rint((times-float(grid[0]))/30).astype(int)
        require(np.all(idx>=0) and np.all(idx<len(grid)), 'B1B_EPOCH_INDEX_RANGE')
        require(np.allclose(times,grid[idx],rtol=0,atol=.002),
                'B1B_NOT_ON_P1_EPOCH_GRID')
        record={'idx':idx,'pred':values,'time':times}
        catalog[('B1b_HGB',typ,pid,night)]=record
        if typ=='watch_primary':
            ref=native['expert_label']['values']
            in_label=idx<len(ref)
            mapped=ref[np.minimum(idx,len(ref)-1)]
            mask=in_label & (mapped>=0)
            truth.extend(mapped[mask].tolist());pred.extend(values[mask].tolist())
    require(len({(pid,night) for model,kind,pid,night in catalog if kind=='watch_primary'})==237,
            'B1B_NOT_ALL_237_NIGHTS')
    return catalog,st.epoch_metrics(truth,pred)


def endpoint_summary(nights,cohort,model):
    minimum=4 if cohort=='MAIN_41' else 5
    persons=t03.aggregate_people(nights,minimum)
    require(len(persons)==(41 if minimum==4 else 29),'B1B_COHORT_COUNT')
    vals=st.primary_from_person(persons);boot=st.person_bootstrap(persons,2000,20261121)
    out={'analysis':'EXPLORATORY','model':model,'cohort':cohort,
         'n_participants':len(persons),
         'DELTA3_min':vals['DELTA3'],'MAE_W3_min':vals['MAE_W3'],'MAE_E3_min':vals['MAE_E3']}
    for name in ('DELTA3','MAE_W3','MAE_E3'):
        low,high=st.interval([r[name] for r in boot]);out[name+'_ci_low']=low;out[name+'_ci_high']=high
    return out


def source_nights(project):
    nights=load_csv(project/'outputs/T03/per_night_errors.csv')
    counts=collections.Counter(r['participant_id'] for r in nights)
    require(len(nights)==237 and len(counts)==47 and
            sum(v for v in counts.values() if v>=4)==221,'M2_T03_NUMERICAL_SOURCE_CHANGED')
    require(all(r['model']=='M2' and r['window_type']=='watch_primary' and
               r['label_source']=='expert_label' for r in nights),'M2_T03_NIGHT_SOURCE_NOT_ACCEPTED')
    return nights


def b2_df(nights,signal):
    require(signal in ('error_min','TST_watch_min','TST_EEG_min'),'UNAPPROVED_B2_SIGNAL')
    return pd.DataFrame([{'participant_id':str(r['participant_id']),'y':float(r[signal])}
                         for r in nights])


def point_lmm(nights,signal):
    df=b2_df(nights,signal)
    fit=a2.fit_lmm(df)
    require(fit['converged'],'B2_LMM_NOT_CONVERGED_'+signal)
    if signal=='error_min':
        an=a2.anova_icc_oneway(df)
        require(abs(fit['icc_lmm']-an['icc_anova'])<=.10,'B2_ICC_ANOVA_DIFFERENCE_'+signal)
    return fit


def prior_bootstrap(project,kind,df):
    """Reuse accepted A2 REML fits ONLY when the exact A2 input token matches."""
    path=project/f'outputs/T03/checkpoints/t03_a2_icc_{kind}_2000.json'
    require(path.is_file() and not path.is_symlink(),'ACCEPTED_A2_BOOTSTRAP_NOT_FOUND_'+kind)
    doc=json.loads(path.read_text(encoding='utf-8'))
    token,_=a2.bootstrap_token(df,kind,2000,20261121)
    require(doc['input_sha256']==token,'ACCEPTED_A2_BOOTSTRAP_TOKEN_CONFLICT_'+kind)
    arr=doc['records'];require(len(arr)==2000,'ACCEPTED_A2_BOOTSTRAP_NOT_2000')
    require(sum(bool(r['converged']) for r in arr)>=1900,'ACCEPTED_A2_BOOTSTRAP_VALID_LT95')
    return arr


def new_bootstrap(project,nights,signal,name,progress):
    df=b2_df(nights,signal)
    path=project/'outputs/T03B/cache/bootstrap'/f'{name}_{signal}_2000.json'
    rows,ci=a2.boot_lmm(df,'t03b_'+name+'_'+signal,path,n=2000,seed=20261121,
                        progress=lambda i,n:print(f'T03B_BOOTSTRAP_{name}_{signal}={i}/{n}',flush=True))
    return rows


def variance_result(nights, model):
    out={}
    for sig in ('error_min','TST_watch_min','TST_EEG_min'):
        out[sig]=point_lmm(nights,sig)
    bias=float(np.mean([float(r['error_min']) for r in nights]))
    err=out['error_min'];wat=out['TST_watch_min'];eeg=out['TST_EEG_min']
    curve=core.curve_from_variances(bias,err['variance_person'],wat['variance_residual'],
                                    eeg['variance_residual'])
    return out,curve


def summarize_b2_draws(model,base,draws):
    fields=['between_error_sd_min','floor_rmse_min','kstar_e_to_w3','kstar_e_to_wfloor']
    result=[]
    base_ref={**base}
    good=collections.Counter()
    for draw in draws:
        if draw is None:continue
        for f in fields:
            if draw[f] is not None and np.isfinite(draw[f]):good[f]+=1
    for field in fields:
        values=[float(v[field]) for v in draws if v is not None and v[field] is not None and np.isfinite(v[field])]
        require(len(values)>=1900,'B2_BOOTSTRAP_FINITE_LT_95_'+field)
        lo,hi=np.percentile(values,[2.5,97.5])
        result.append({'model':model,'analysis':'EXPLORATORY','metric':field,
                       'point_value':base_ref[field],'ci_lower':lo,'ci_upper':hi,
                       'bootstrap_valid':len(values),'bootstrap_total':2000,'unit':('nights' if field.startswith('kstar') else 'min')})
    for metric,var in (('variance_between_error_min2','between_error_var_min2'),
                       ('variance_within_watch_min2','within_watch_var_min2'),
                       ('variance_within_eeg_min2','within_eeg_var_min2'),
                       ('bias_min','bias_min')):
        vals=[float(v[var]) for v in draws if v is not None]
        require(len(vals)>=1900,'B2_BOOTSTRAP_VAR_LT95')
        lo,hi=np.percentile(vals,[2.5,97.5]);result.append({
            'model':model,'analysis':'EXPLORATORY','metric':metric,
            'point_value':base[var],'ci_lower':lo,'ci_upper':hi,
            'bootstrap_valid':len(vals),'bootstrap_total':2000,
            'unit':'min²' if 'variance' in metric else 'min'})
    return result


def b2_pipeline(project,m2,gb_nights):
    """Point fits for L1/L2/L3; participant resampling paired across 47 groups."""
    group={'M2':m2,'B1b_HGB':gb_nights}
    require({(r['participant_id'],int(r['night_index'])) for r in m2}==
            {(r['participant_id'],int(r['night_index'])) for r in gb_nights},
            'B2_UNMATCHED_NIGHT_SETS')
    fitted={};point={};diags=[]
    for model,nights in group.items():
        fitted[model],point[model]=variance_result(nights,model)
        for sig,fit in fitted[model].items():
            for attempt in fit['attempts']:
                diags.append({'analysis':'EXPLORATORY','model':model,'signal':sig,
                              'stage':'ORIGINAL','method':attempt['method'],
                              'converged':attempt['converged'],'llf':attempt['llf_observed'],
                              'valid':attempt['valid'],'reject_reason':attempt['exclusion_reason'],
                              'sigma2_person':attempt['variance_person'],
                              'sigma2_residual':attempt['variance_residual'],
                              'selected':attempt['method']==fit['method'],
                              'warnings_json':json.dumps(attempt['warning_counts'],sort_keys=True),
                              'n_people':47,'n_nights':237})
        print(f'T03B_B2_POINT model={model} error_var_b={point[model]["between_error_var_min2"]:.8f}',flush=True)
    # Accepted A2 EEG + M2 error bootstrap already fitted all four methods.
    m2_error=prior_bootstrap(project,'watch_error',b2_df(m2,'error_min'))
    eeg=prior_bootstrap(project,'EEG_TST',b2_df(m2,'TST_EEG_min'))
    m2_watch=new_bootstrap(project,m2,'TST_watch_min','M2',None)
    gb_error=new_bootstrap(project,gb_nights,'error_min','B1b_HGB',None)
    gb_watch=new_bootstrap(project,gb_nights,'TST_watch_min','B1b_HGB',None)
    sources={'M2':{'e':m2_error,'w':m2_watch,'eeg':eeg},
             'B1b_HGB':{'e':gb_error,'w':gb_watch,'eeg':eeg}}
    summary=[];curve_rows=[];diagnostics=list(diags)
    for model in ('M2','B1b_HGB'):
        pool=[]
        # Important: each original A2 bootstrap uses the same seed and sorted
        # participant IDs, so draw j has the same participant sample in all signals.
        for j in range(2000):
            a=sources[model]['e'][j];b=sources[model]['w'][j];c=sources[model]['eeg'][j]
            for signal,entry in (('error_min',a),('TST_watch_min',b),('TST_EEG_min',c)):
                for attempt in entry.get('attempts',[]):
                    diagnostics.append({'analysis':'EXPLORATORY','model':model,'signal':signal,
                                        'stage':'BOOTSTRAP','draw':j+1,
                                        'method':attempt['method'],'converged':attempt['converged'],
                                        'llf':attempt.get('llf_observed'),'valid':attempt['valid'],
                                        'reject_reason':attempt.get('exclusion_reason',''),
                                        'sigma2_person':attempt.get('variance_person'),
                                        'sigma2_residual':attempt.get('variance_residual'),
                                        'selected':int(entry['converged'] and attempt['method']==entry['method']),
                                        'warnings_json':json.dumps(attempt.get('warning_counts',{}),sort_keys=True),
                                        'n_people':47,'n_nights':''})
        # Bias bootstrap repeated with same seed and participant index order.
        by=core.night_person_tables(group[model]);ids=list(by)
        rng=np.random.default_rng(20261121)
        bias_draws=[]
        for j in range(2000):
            sampled=rng.integers(0,len(ids),size=len(ids))
            sampled_errors=[float(r['error_min']) for ix in sampled for r in by[ids[int(ix)]]]
            bias_draws.append(float(np.mean(sampled_errors)))
        for j in range(2000):
            a=sources[model]['e'][j];b=sources[model]['w'][j];c=sources[model]['eeg'][j]
            if not all(x['converged'] for x in (a,b,c)):
                pool.append(None);continue
            pool.append(core.curve_from_variances(bias_draws[j],float(a['variance_person']),
                                                       float(b['variance_residual']),float(c['variance_residual'])))
        valid=sum(x is not None for x in pool)
        require(valid>=1900,'B2_BOOTSTRAP_VALID_BELOW_95_'+model)
        summary.extend(summarize_b2_draws(model,point[model],pool))
        for i,k in enumerate(range(1,15)):
            W=[x['rmse_watch'][i] for x in pool if x is not None]
            E=[x['rmse_eeg'][i] for x in pool if x is not None]
            F=[x['floor_rmse_min'] for x in pool if x is not None]
            w_lo,w_hi=np.percentile(W,[2.5,97.5]);e_lo,e_hi=np.percentile(E,[2.5,97.5])
            f_lo,f_hi=np.percentile(F,[2.5,97.5])
            curve_rows.append({'analysis':'EXPLORATORY','model':model,'k_nights':k,
                     'RMSE_W_min':point[model]['rmse_watch'][i],
                     'RMSE_W_ci_low':w_lo,'RMSE_W_ci_high':w_hi,
                     'RMSE_E_min':point[model]['rmse_eeg'][i],
                     'RMSE_E_ci_low':e_lo,'RMSE_E_ci_high':e_hi,
                     'RMSE_watch_floor_min':point[model]['floor_rmse_min'],
                     'floor_ci_low':f_lo,'floor_ci_high':f_hi,
                     'bootstrap_valid':valid})
        print(f'T03B_B2_BOOTSTRAP_COMPLETE model={model} valid={valid}/2000',flush=True)
    emp=[]
    for model,nights in group.items():
        for r in core.empirical_k(nights):emp.append({'model':model,**r})
    return summary,curve_rows,emp,diagnostics


def accepted_comparators(project):
    main=load_csv(project/'outputs/T03/endpoints_primary.csv')
    sens=load_csv(project/'outputs/T03/sensitivity.csv')
    sec=load_csv(project/'outputs/T03/endpoints_secondary.csv')
    def get_metric(rows,name):
        matches=[r for r in rows if r['endpoint']==name]
        require(len(matches)==1,'ACCEPTED_METRIC_MISSING_'+name)
        return matches[0]
    krow=get_metric(sec,'outer_test_kappa')
    kappa=float(krow['value'])
    values={v:get_metric(main,v) for v in ('DELTA3','MAE_W3','MAE_E3')}
    result=[]
    for model in ('M2','M1','B0'):
        src=values if model=='M2' else {
            x:next((r for r in sens if r['analysis']=='S5_'+model and r['endpoint']==x),None)
            for x in ('DELTA3','MAE_W3','MAE_E3')}
        require(all(x is not None for x in src.values()),'ACCEPTED_S5_NOT_FOUND_'+model)
        row={'model':model,'analysis':'EXPLORATORY','cohort':'MAIN_41','status':'T03_ACCEPTED_REUSE',
             'n_participants':41,'n_nights':'',
             'kappa':kappa if model=='M2' else '',
             'WSS_band':st.kappa_wss(kappa) if model=='M2' else 'NA_NOT_REPORTED_IN_T03',
             'epoch_F1_sleep':'','epoch_F1_wake':'','epoch_macro_F1':'',
             'epoch_sensitivity':'','epoch_specificity':'',
             'ICC_error':'','ICC_ci_low':'','ICC_ci_high':'',
             'reason':'Epoch results for M1/B0 are unavailable in accepted T03 outputs; sealed A6 is not read.' if model!='M2' else ''}
        for metric,col in (('DELTA3','DELTA3'),('MAE_W3','MAE_W3'),('MAE_E3','MAE_E3')):
            z=src[metric]
            row[col+'_min']=float(z['value_min'])
            row[col+'_ci_low']=float(z['ci_lower_min'])
            row[col+'_ci_high']=float(z['ci_upper_min'])
        result.append(row)
    # Reuse the corrected T03-A2 ICC; not newly recomputed.
    icc=load_csv(project/'outputs/T03/icc_check_anova.csv')
    r=next(x for x in icc if x['endpoint']=='watch_error')
    secondary={x['endpoint']:x for x in sec}
    result[0].update(ICC_error=float(r['icc_lmm']),
            ICC_ci_low=float(secondary['ICC_watch_error']['ci_low']) if 'ICC_watch_error' in secondary else '',
            ICC_ci_high=float(secondary['ICC_watch_error']['ci_high']) if 'ICC_watch_error' in secondary else '')
    return result


def comparator_summary(project,night_b1,metrics_b1,song):
    result=accepted_comparators(project)
    ex1=endpoint_summary(night_b1,'MAIN_41','B1b_HGB')
    ex5=endpoint_summary(night_b1,'S1_GE5_29','B1b_HGB')
    checkpoint=project/'outputs/T03B/cache/bootstrap/B1b_HGB_error_min_2000.json'
    doc=json.loads(checkpoint.read_text(encoding='utf8'))
    valid=np.asarray([float(v['icc']) for v in doc['records'] if v['converged']],dtype=float)
    require(len(valid)>=1900,'B1B_ICC_BOOT_VALID_BELOW_95')
    fit=point_lmm(night_b1,'error_min')
    for cohort,endpoint in [('MAIN_41',ex1),('S1_GE5_29',ex5)]:
        row={'analysis':'EXPLORATORY','model':'B1b_HGB','cohort':cohort,'status':'COMPUTED',
             'n_participants':endpoint['n_participants'],'n_nights':'',
             'kappa':metrics_b1['kappa'],'WSS_band':st.kappa_wss(metrics_b1['kappa']),
             # T03 statistics.epoch_metrics returns mixed-case, semantically
             # explicit keys. Match the authoritative schema; never substitute
             # missing numeric metrics or change any prediction/endpoint value.
             'epoch_F1_sleep':metrics_b1['F1_Sleep'],'epoch_F1_wake':metrics_b1['F1_Wake'],
             'epoch_macro_F1':metrics_b1['macro_F1'],
             'epoch_sensitivity':metrics_b1['sensitivity_sleep'],
             'epoch_specificity':metrics_b1['specificity_wake'],
             'ICC_error':fit['icc_lmm'],
             'ICC_ci_low':float(np.percentile(valid,2.5)),
             'ICC_ci_high':float(np.percentile(valid,97.5)),
             'reason':''}
        row.update({k:endpoint[k] for k in endpoint if k.startswith(('DELTA3','MAE_'))})
        result.append(row)
    result.append({'analysis':'EXPLORATORY','model':'B1a_Song_SLAMSS_IFS',
                   'cohort':'MAIN_41','status':'SONG_NOT_RUN',
                   'n_participants':'','n_nights':'',
                   'kappa':'','WSS_band':'','epoch_F1_sleep':'','epoch_F1_wake':'',
                   'epoch_macro_F1':'','epoch_sensitivity':'','epoch_specificity':'',
                   'ICC_error':'','ICC_ci_low':'','ICC_ci_high':'',
                   'reason':song['reason']})
    return result


def make_figures(project,comparators,nights_curve):
    base=project/'figures/T03B';base.mkdir(parents=True,exist_ok=True)
    figs={}
    for model in ('M2','B1b_HGB'):
        data=sorted([r for r in nights_curve if r['model']==model],key=lambda x:int(x['k_nights']))
        require(len(data)==14,'CURVE_FIGURE_MISSING_K')
        k=np.array([int(r['k_nights']) for r in data])
        w=np.array([float(r['RMSE_W_min']) for r in data])
        e=np.array([float(r['RMSE_E_min']) for r in data])
        wl=np.array([float(r['RMSE_W_ci_low']) for r in data]);wu=np.array([float(r['RMSE_W_ci_high']) for r in data])
        el=np.array([float(r['RMSE_E_ci_low']) for r in data]);eu=np.array([float(r['RMSE_E_ci_high']) for r in data])
        floor=float(data[0]['RMSE_watch_floor_min'])
        fig,ax=plt.subplots(figsize=(8.4,5.1))
        ax.plot(k,w,marker='o',label='RMSE watch')
        ax.fill_between(k,wl,wu,alpha=.16)
        ax.plot(k,e,marker='s',label='RMSE EEG')
        ax.fill_between(k,el,eu,alpha=.16)
        ax.axhline(floor,ls='--',label='Watch asymptotic floor')
        ax.set_xticks(k);ax.set_xlabel('Number of nights (k)')
        ax.set_ylabel('RMSE (min)');ax.set_title('EXPLORATORY | '+model)
        ax.grid(alpha=.3);ax.legend(loc='best');fig.tight_layout()
        name=f'RMSE_nights_{model}.png';figs[name]=fig
    order=['M2','M1','B0','B1a_Song_SLAMSS_IFS','B1b_HGB']
    sources={r['model']:r for r in comparators if r['cohort']=='MAIN_41'}
    fig,ax=plt.subplots(figsize=(9,5.3))
    for j,name in enumerate(order):
        if name not in sources or not sources[name].get('DELTA3_min','') and sources[name].get('DELTA3_min','')!=0:
            ax.text(j,0,'NOT RUN',ha='center',va='center',rotation=90,fontsize=9)
            continue
        r=sources[name];delta=float(r['DELTA3_min'])
        low=float(r['DELTA3_ci_low']);hi=float(r['DELTA3_ci_high'])
        ax.errorbar([j],[delta],yerr=[[delta-low],[hi-delta]],fmt='o',capsize=5)
        kp=r.get('kappa','');kp_text='κ='+f'{float(kp):.3f}' if kp!='' else 'κ=N/A'
        ax.annotate(kp_text,(j,delta),xytext=(0,10),textcoords='offset points',ha='center',fontsize=8)
    for t in (15,20,30):ax.axhline(t,ls='--',alpha=.55,label=f'{t} min')
    ax.axhline(0,ls=':',alpha=.6)
    ax.set_xticks(np.arange(len(order)),order,rotation=15,ha='right')
    ax.set_ylabel('Δ3 (min), participant bootstrap 95% CI')
    ax.set_title('EXPLORATORY | Primary endpoint contrast by model')
    ax.grid(axis='y',alpha=.2);ax.legend();fig.tight_layout()
    figs['DELTA3_model_comparators.png']=fig
    result={}
    for name,fig in figs.items():
        buf=io.BytesIO()
        fig.savefig(buf,format='png',dpi=170,metadata={'Software':'NCHU_5090_A02-T03-B'})
        plt.close(fig)
        result['figures/T03B/'+name]=write_once(base/name,buf.getvalue())
    return result


def render_report(project,cfg,source_hashes,song,gb_metrics,b1b_parameters,comparison,
                  b2_summary,protected_before,protected_after,files,report_path):
    import platform,statsmodels,sklearn
    textlines=['EXECUTOR REPORT | NCHU_5090_A02-T03-B','',DECLARATION,
               'TASK: B1 STRONG COMPARATORS + B2 VARIANCE-DECOMPOSITION NIGHTS CURVE',
               'STATUS: COMPLETE_B1B_B2; B1a SONG_NOT_RUN / DIRECTOR_HANDOFF_B1A',
               'DATE_DECLARED: 2026-11-22 AFTER T03 UNBLINDING',
               'REVIEW: reports/DIRECTOR_REVIEW_T03_2026-11-22.md',
               'PROTOCOL_FROZEN_SHA256: '+i3.LOCKS['plan/PROTOCOL_A02_v1.3.md'],
               'NO_CHANGE_TO_PRIMARY_ENDPOINT: YES',
               'NO_CHANGE_TO_T02_OR_T03: '+str(protected_before==protected_after),
               'PROTECTED_FILES: '+str(len(protected_before)),
               'B1A_SONG_STATUS: '+song['status'],
               'B1A_SONG_REASON: '+song['reason'],
               'B1A_SONG_PINNED_COMMIT: '+song['commit'],
               'B1A_NOT_REPLACED_BY_PRETRAINED: YES',
               'B1B_INNER_SPLITS_ONLY: YES',
               'B1B_BEST_COMPARATOR_BY_OUTER_KAPPA: YES (only executed B1 model)',
               'B1B_OUTER_EPOCH_METRICS: '+json.dumps(gb_metrics,sort_keys=True),
               'B2_ASSUMPTION: within-person variances are constant across nights',
               'B2_EX2_RANK_TREND_NOT_MODELED: -6.8 min/night (Director order; not refit)',
               'B2_VARIANCE_ESTIMATION: statsmodels REML 4 optimizers with finite likelihood selection; A2 rule',
               'B2_BOOTSTRAP: 2000 resamples by participant, seed 20261121; A2 accepted L1/L3 draws reused with identical token',
               'M1_B0_KAPPA: NA, not present in T03 and sealed A6 not re-opened',
               'ENVIRONMENT: '+json.dumps({'python':sys.version.split()[0],
                       'statsmodels':statsmodels.__version__,'sklearn':sklearn.__version__,
                       'numpy':np.__version__,'pandas':pd.__version__,'os':platform.platform()},sort_keys=True),
               '', '## B1b fitted hyperparameters per outer fold']
    textlines.extend('- '+json.dumps(x,sort_keys=True,ensure_ascii=False) for x in b1b_parameters)
    textlines+=['','## Comparator summary']
    textlines.extend('- '+json.dumps(x,sort_keys=True,ensure_ascii=False) for x in comparison)
    textlines+=['','## B2 variance decomposition']
    textlines.extend('- '+json.dumps(x,sort_keys=True,ensure_ascii=False) for x in b2_summary)
    textlines+=['','## Locked input SHA256']
    textlines.extend('- '+k+': '+v for k,v in sorted(source_hashes.items()))
    textlines+=['','## New output SHA256']
    textlines.extend('- '+k+': '+v for k,v in sorted(files.items()))
    textlines+=['','## B1a Director handoff (separate; B1b and B2 completed)']
    textlines+=['- Adapter needed to map native BIDSleep HR/acceleration to the exact published notebook .mat tensors (hr, hr2, act, clock, time, hz, stg_cor_cln) without modifying architecture or hyperparameters.',
                '- Source notebook is hardcoded to two GPUs, CUDA tensors, fixed 600/1200 epoch blocks and 1000 training epochs.',
                '- No CPU <24 h feasibility evidence was available for this five-fold retraining, and no pretrained weights were loaded.',
                '- Request Director approval of a verified adapter and hardware/time plan before execution of B1a.',
                '', 'NEXT_ACTION: Director reviews exploratory outputs and B1a-only handoff','']
    return write_once(report_path,'\n'.join(textlines).encode('utf-8'))


def execute(project,shared,package):
    project=Path(project).resolve();shared=Path(shared).resolve()
    cfgpath=package/'configs/t03b_config.json'
    cfg=json.loads(cfgpath.read_text(encoding='utf8'))
    folds,windows,evidence=preflight(project,shared,cfg,package)
    protected_before=verified_snapshot(project)
    if (project/'outputs/T03B/protected_before.json').exists():
        require(json.loads((project/'outputs/T03B/protected_before.json').read_text(encoding='utf8'))==protected_before,
                'PROTECTED_BASELINE_DRIFT')
    else:write_once(project/'outputs/T03B/protected_before.json',enc_json(protected_before))
    cfgdest=project/'configs/t03b_config.json'
    write_once(cfgdest,cfgpath.read_bytes())
    song=song_status(project,cfg)
    write_once(project/'outputs/T03B/song_source_audit.json',enc_json(song))
    print('T03B_B1A_SONG_NOT_RUN: '+song['reason'],flush=True)
    # Cache is an upstream A4 feature cache and contains no sealed predictions.
    records,cache_sha=a5.load_cached_bidsleep(project,{'p2_windows':i3.LOCKS['outputs/T02/windows_bidsleep.csv']})
    require(len(records)==237,'B1B_A4_FEATURE_NIGHTS_NOT_237')
    require({r['pid'] for r in records}==set(folds),'B1B_PARTICIPANT_SPLIT_DIFFERENCE')
    full=extra_feature_records(project,shared,records,windows)
    preds,param_rows=b1b_predict(project,full,folds,cfg)
    # Label verification uses frozen P1 cache and source checksum, not sealed A6.
    p1=load_csv(project/'outputs/T02/epoch_build_manifest.csv')
    labels=i3.load_p1_labels(project,shared,windows,p1)
    cat,gb_metrics=comparator_catalog(preds,folds,labels)
    eligible={(w['participant_id'],int(w['night_index'])) for w in windows
               if w['valid_expert']=='YES' and not int(w['no_window']) and not int(w['window_overlap'])}
    wmap={(w['participant_id'],int(w['night_index'])):w for w in windows}
    gb_nights=t03.night_measurements(cat,eligible,wmap,labels,model='B1b_HGB',kind='watch_primary')
    require(len(gb_nights)==237,'B1B_NIGHT_MEASUREMENT_COUNT')
    m2=source_nights(project)
    print('T03B_B1B_OUTER_METRICS='+json.dumps(gb_metrics,sort_keys=True),flush=True)
    b2summary,curve,empirical,diagnostics=b2_pipeline(project,m2,gb_nights)
    comparison=comparator_summary(project,gb_nights,gb_metrics,song)
    outputs=project/'outputs/T03B';written={}
    for name,rows in [('comparators.csv',comparison),('variance_decomposition.csv',b2summary),
                      ('nights_curve.csv',curve),('empirical_k.csv',empirical),
                      ('lmm_fit_diagnostics_B.csv',diagnostics),
                      ('b1b_outer_parameters.csv',param_rows)]:
        written['outputs/T03B/'+name]=write_csv(outputs/name,rows)
    written.update(make_figures(project,comparison,curve))
    protected_after=verified_snapshot(project)
    require(protected_before==protected_after,'PROTECTED_OUTPUTS_MODIFIED')
    written['outputs/T03B/protected_after.json']=write_once(outputs/'protected_after.json',enc_json(protected_after))
    source_hashes={k:v for k,v in i3.LOCKS.items()}
    source_hashes['reports/NCHU_5090_A02-T03-A2_EXECUTOR_REPORT.md']=EXPECTED_A2_REPORT
    source_hashes['configs/t03b_config.json']=sha(cfgdest)
    written['outputs/T03B/protected_before.json']=sha(outputs/'protected_before.json')
    written['outputs/T03B/song_source_audit.json']=sha(outputs/'song_source_audit.json')
    # Cache provenance hashes are included, not the underlying data in the release ZIP.
    written['outputs/T03B/cache_b1b_summary.json']=write_once(outputs/'cache_b1b_summary.json',
        enc_json({'feature_cache_sha':cache_sha,'participant_count':47,'night_count':237,
                  'outer_fold_count':5,'cache_file_count':len(full)}))
    written['configs/t03b_config.json']=sha(cfgdest)
    # Include all local checkpoints and derived caches in provenance. The ZIP
    # contains code only; these remain on the user's PC.
    for p in sorted((outputs/'cache').rglob('*')):
        if p.is_file():written[p.relative_to(project).as_posix()]=sha(p)
    for name in ('src/t03b/__init__.py','src/t03b/core.py','src/t03b/gb.py',
                 'src/t03b/runner.py','tests/t03b/test_t03b.py'):
        written[name]=sha(project/name)
    handoff=project/'reports/NCHU_5090_A02-T03B_DIRECTOR_HANDOFF.md'
    written[handoff.relative_to(project).as_posix()]=write_once(handoff,
        (package/'DIRECTOR_HANDOFF_TEMPLATE.md').read_bytes())
    report=project/'reports/NCHU_5090_A02-T03B_EXECUTOR_REPORT.md'
    report_sha=render_report(project,cfg,source_hashes,song,gb_metrics,param_rows,comparison,
                             b2summary,protected_before,protected_after,written,report)
    manifest=[{'file':k,'sha256':v} for k,v in sorted({**written,report.relative_to(project).as_posix():report_sha}.items())]
    write_csv(outputs/'t03b_output_sha256_manifest.csv',manifest)
    audit(project)
    print('T03B_COMPLETE='+json.dumps({'B1a':'SONG_NOT_RUN_DIRECTOR_HANDOFF',
               'B1b':'COMPUTED','B2':'COMPUTED','B1b_outer_kappa':gb_metrics['kappa'],
               'report_sha256':report_sha,'output_files':len(manifest)},sort_keys=True),flush=True)
    # The B1a data adapter and GPU/CPU training pathway remain unverified.
    raise i3.Blocked('T03B_B1A_DIRECTOR_HANDOFF_ONLY; B1B_AND_B2_COMPLETED')


def audit(project):
    out=Path(project)/'outputs/T03B'
    before=json.loads((out/'protected_before.json').read_text(encoding='utf8'))
    actual=verified_snapshot(Path(project))
    require(actual==before,'PROTECTED_HASH_AFTER_RUN_CHANGED')
    after=json.loads((out/'protected_after.json').read_text(encoding='utf8'))
    require(after==before,'PROTECTED_OUTPUT_HASH_DRIFT')
    registry=load_csv(out/'t03b_output_sha256_manifest.csv')
    for row in registry:
        p=Path(project)/row['file']
        require(p.is_file() and not p.is_symlink() and sha(p)==row['sha256'],
                'T03B_RESULT_MANIFEST_HASH_MISMATCH_'+row['file'])
    require(len(registry)>=10,'T03B_INSUFFICIENT_OUTPUT_REGISTRY')
    print(f'T03B_T7_RERUN_HASH_MATCH files={len(registry)}',flush=True)
    print('T03B_PROTECTED_HASHES_PRESERVED=PASS files='+str(len(before)),flush=True)
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('run','audit'))
    parser.add_argument('--project',required=True,type=Path)
    parser.add_argument('--shared',type=Path)
    parser.add_argument('--package',type=Path)
    args=parser.parse_args()
    try:
        if args.mode=='audit':audit(args.project)
        else:
            require(args.shared is not None and args.package is not None,'ARGUMENTS_MISSING')
            execute(args.project,args.shared,args.package)
    except (core.Blocked,i3.Blocked,Exception) as e:
        if isinstance(e,(core.Blocked,i3.Blocked)):
            print('TASK_BLOCKED: '+str(e),flush=True)
            return 30
        raise
    return 0

if __name__=='__main__':sys.exit(main())
