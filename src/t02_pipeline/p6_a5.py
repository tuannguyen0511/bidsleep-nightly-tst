"""A02-T02-A5: PSG-relative watch-only Sleep-Accel inference, no reference scoring.

This module exclusively reads approved upstream BIDSleep feature caches and metadata;
existing outer-fold sealed parquet contents are never accessed. Source PSG labels
contribute a *time endpoint only* for sensitivity windows, not model selection.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from . import a4, a4_features as ft, a4_models as mm, stage1 as s1, qc_v2
from .hdcza import classify_window, no_long_gap_in_p10

TASK='NCHU_5090_A02-T02-A5'
PROTO_SHA='5d263d3fa9155acd728836eb2b8226e129b6785faee95a2c8f52c440d6ba9dc1'
CONFIG_SHA='c1eb7c67006c6ffee9f3e07dcbda9e2ccfdb574bf62430fadd8a3142ee4e7afb'
P1_SHA='ea8cc5fc28ac11be97ffed2494147534168cae5bc80d7594ce2387d21fa9d601'
P2_START='dd60beb1'
P2_END='063c'
P5_START='5e6f3613'
P5_END='fac9'
SOURCE_HASHES={'src/t02_pipeline/a4.py':'eda01b2cfd1b387ed482d33383fac9ed4bf3d74ad71b6d7bb6df1d30692a3f28',
 'src/t02_pipeline/a4_features.py':'d169366bbf3b705feebf275d87af09671ea5b55c4ae7010965c764a0134bf36c',
 'src/t02_pipeline/a4_models.py':'5aec9f509eef3904c0452614bb2d0220072ca9eea057e4bbabb016fc9b4e8973',
 'src/t02_pipeline/hdcza.py':'495c8b8d91abcf50614a3698a6bc44cdd0e1f1b9b08d8cfe67c0a7c8a18d6272'}
SEARCH_END=57600.0
EPOCH=30.0
ANGLE_STEP=5.0
BANNED=re.compile(r'TST|efficiency|WASO|MAE|ICC|bias|Bland',re.I)
QC_COLUMNS=['participant_id','night_index','e1_median_norm_g','e1_p5_norm_g','e1_p95_norm_g',
 'e1_pass','raw_motion_reversals','raw_hr_reversals','raw_motion_dropped_nonfinite',
 'raw_hr_dropped_nonfinite','raw_motion_dropped_out_of_range','raw_hr_dropped_out_of_range',
 'motion_duplicate_times_dropped','hr_duplicate_times_dropped','motion_samples_kept','hr_samples_kept',
 'label_last_epoch_end_s','real_valid_hours','real_first_s','real_last_s','window_start_s',
 'window_end_s','window_hours','window_coverage','near_full','start_at_data_edge','end_at_data_edge',
 'threshold_raw','threshold_used','threshold_flag','no_window','hr_missing_fraction_primary',
 'excluded','exclusion_reasons']
SEAL_COLUMNS=['participant_id','night_index','epoch_utc','window_type','p_sleep','pred_sleep','epoch_relative_s']


def require(ok,reason):
    if not ok:raise s1.Blocked(reason)


def sha(p:Path):return s1.sha256(p)


def csv_read(p):
    with p.open(newline='',encoding='utf-8-sig') as f:return list(csv.DictReader(f))


def sha_set(project,shared):
    out=project/'outputs/T02'
    paths={
        'protocol':project/'plan/PROTOCOL_A02_v1.3.md',
        'p1_epoch_manifest':out/'epoch_build_manifest.csv',
        'p2_windows':out/'windows_bidsleep.csv',
        'window_qc_v2':out/'window_qc_v2.csv',
        'a4_config':project/'configs/t02_a4_config.json',
        'split_manifest':out/'split_manifest.csv',
        'model_selection_inner':out/'model_selection_inner.csv',
        'sealed_manifest':out/'sealed_manifest.csv',
        'a4_selection_provenance':out/'a4_model_selection_provenance.json',
        't01_sleepaccel_mapping':project/'outputs/T01/label_mapping_sleepaccel.csv',
    }
    for label,path in paths.items():
        require(path.is_file() and not path.is_symlink(),f'A5_REQUIRED_INPUT_MISSING_OR_UNSAFE: {label}')
    hashes={name:sha(p) for name,p in paths.items()}
    require(hashes['protocol']==PROTO_SHA,'A5_PROTOCOL_HASH_MISMATCH')
    require(hashes['p1_epoch_manifest']==P1_SHA,'A5_P1_MANIFEST_CHANGED')
    require(hashes['a4_config']==CONFIG_SHA,'A5_A4_CONFIG_CHANGED')
    require(hashes['p2_windows'].startswith(P2_START) and hashes['p2_windows'].endswith(P2_END),
            'A5_P2_WINDOWS_HASH_CHANGED')
    require(hashes['sealed_manifest'].startswith(P5_START) and hashes['sealed_manifest'].endswith(P5_END),
            'A5_P5_SEALED_MANIFEST_CHANGED')
    stats,gates,_,_=qc_v2.aggregate(csv_read(paths['window_qc_v2']))
    require(not gates,'A5_PRIOR_WINDOW_QC_GATE_REACTIVATED')
    require(stats['all_nights']==253 and stats['eligible_nights']==242 and
            stats['cohort_ge4_participants']==41 and stats['cohort_ge5_participants']==29,
            'A5_ACCEPTED_WINDOW_QC_COUNT_MISMATCH')
    for rel,digest in SOURCE_HASHES.items():
        file=project/rel
        require(file.is_file() and sha(file)==digest,'A5_UPSTREAM_SOURCE_HASH_CHANGED: '+rel)
    cfg=json.loads(paths['a4_config'].read_text(encoding='utf8'))
    require(cfg['protocol_sha256']==PROTO_SHA,'A5_CONFIG_PROTOCOL_CONFLICT')
    provenance=json.loads(paths['a4_selection_provenance'].read_text(encoding='utf8'))
    require(provenance['selection_sha']==hashes['model_selection_inner'],'A5_P4_SELECTION_PROVENANCE_CONFLICT')
    require(provenance['input']['config']==CONFIG_SHA and
            provenance['input']['windows']==hashes['p2_windows'] and
            provenance['input']['split']==hashes['split_manifest'], 'A5_SELECTION_INPUT_CONFLICT')
    require(provenance['selection']['selected_model']=='M2','A5_SELECTED_MODEL_NOT_M2')
    sealed=csv_read(paths['sealed_manifest'])
    require(len(sealed)==15,'A5_P5_MANIFEST_ROW_COUNT_INVALID')
    require({(r['model'],int(r['outer_fold'])) for r in sealed}==
            {(model,fold) for model in mm.MODELS for fold in range(5)},'A5_P5_MANIFEST_GRID_INVALID')
    for r in sealed:
        relative=Path(r['path'])
        require('..' not in relative.parts and not relative.is_absolute(), 'A5_UNSAFE_SEAL_MANIFEST_PATH')
        target=out/relative
        side=target.with_suffix(target.suffix+'.seal.json')
        require(target.is_file() and side.is_file() and not target.is_symlink(),'A5_P5_SEAL_METADATA_MISSING')
        meta=json.loads(side.read_text(encoding='utf8'))
        require(meta['sha256']==r['sha256'] and meta['bytes']==target.stat().st_size,
                'A5_P5_SEAL_METADATA_CONFLICT')
        # No parquet read or open is performed.
    return hashes,cfg,provenance


def source_paths(shared):
    base=shared/'raw/Sleep-Accel_v1.0.0/extracted'
    sources=a4.sleepaccel_sources(shared)[1]
    require(len(sources)==31,'A5_SLEEPACCEL_SESSION_COUNT_DIFFERENCE')
    checks=s1.checksum_table(shared/'raw/Sleep-Accel_v1.0.0/SHA256SUMS.txt')
    observed={}
    for pid,motion,hr,label in sources:
        for kind,path in (('motion',motion),('hr',hr),('labels',label)):
            require(path.is_file() and not path.is_symlink(),'A5_RAW_MISSING_OR_UNSAFE')
            rel=path.relative_to(base).as_posix()
            choices=[v for k,v in checks.items() if k==rel or k.endswith('/'+rel)]
            require(len(choices)==1,'A5_RAW_CHECKSUM_REFERENCE_AMBIGUOUS')
            checksum=sha(path)
            if checksum!=choices[0]:raise s1.Failed('A5_RAW_SHA256_MISMATCH: '+kind+': '+pid)
            observed[(pid,kind)]=checksum
    return sources,observed


def read_filtered(path:Path,columns:int,sep:str,lower=0.,upper=SEARCH_END,chunksize=150000):
    """Read finite rows in source order, then stable sort, keeping first exact timestamp.

    All source lines are inspected for diagnostics; only values in the approved
    relative PSG time range are retained for any feature or window operation.
    """
    pieces=[];invalid=0;outside=0;reversals=0;last=None
    for block in pd.read_csv(path,sep=sep,header=None,dtype=str,encoding='utf-8-sig',
                             chunksize=chunksize,on_bad_lines='error'):
        require(block.shape[1]==columns,'A5_EXTERNAL_SCHEMA_COLUMNS_INVALID')
        raw=block.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=np.float64)
        finite=np.isfinite(raw).all(axis=1)
        invalid+=int((~finite).sum());v=raw[finite]
        if len(v):
            times=v[:,0]
            reversals+=int(np.count_nonzero(np.diff(times)<0))
            if last is not None:reversals+=int(times[0]<last)
            last=float(times[-1])
            retain=(times>=lower)&(times<=upper)
            outside+=int((~retain).sum())
            if np.any(retain):pieces.append(v[retain])
    values=np.concatenate(pieces,axis=0) if pieces else np.empty((0,columns),dtype=float)
    if len(values):
        order=np.argsort(values[:,0],kind='stable')
        values=values[order]
        distinct=np.r_[True,np.diff(values[:,0])!=0]
        dup=int((~distinct).sum())
        values=values[distinct]
    else:dup=0
    return values,{'reversals':reversals,'nonfinite':invalid,'out_of_range':outside,
                   'duplicate_times_dropped':dup,'kept':len(values)}


def label_end_and_map(label_file:Path,mapping_file:Path):
    """Use PSG stage values only to validate the frozen T01 code mapping.

    Sensitivity boundaries depend solely on timestamp, never on label values.
    """
    rows=csv_read(mapping_file)
    mapping={str(r['raw_code']):str(r['mapped_category']) for r in rows}
    if '-1' not in mapping:mapping['-1']='SignalLoss'
    raw=pd.read_csv(label_file,sep=r'\s+',header=None,dtype=str,encoding='utf-8-sig')
    require(raw.shape[1]==2,'A5_LABEL_SCHEMA_INVALID')
    numeric=raw.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
    require(len(numeric)>0 and np.isfinite(numeric[:,0]).all(),'A5_LABEL_TIME_INVALID')
    times=numeric[:,0]
    require(np.all(times>=0) and abs(times.min())<1e-4,'A5_PSG_LABEL_ORIGIN_NOT_ZERO')
    require(np.all(np.abs(times/30.-np.rint(times/30.))<1e-4),'A5_PSG_LABEL_GRID_NOT_30S')
    end=float(times.max()+30.)
    require(0<end<=SEARCH_END,'A5_PSG_LABEL_END_OUTSIDE_16H')
    for val in numeric[:,1]:
        if not np.isfinite(val):key='NaN'
        elif float(val).is_integer():key=str(int(val))
        else:key=str(val)
        require(key in mapping,'A5_LABEL_CODE_NOT_IN_T01_MAPPING')
        category=mapping[key]
        require(category=='Wake' or category.startswith('Sleep(') or
                category in ('Unknown','SignalLoss','OutOfRange'),
                'A5_LABEL_MAPPING_CATEGORY_INVALID')
    # Intentionally do not return stage codes or their aggregates.
    return end


def motion_angle_bins(acc:np.ndarray,limit=SEARCH_END):
    """A1 HDCZA rolling 5-second medians and 5-second mean z-angle bins.

    Requires sorted unique times and uses no stage labels. Boundary is [0,limit).
    """
    bins=int(math.ceil(limit/ANGLE_STEP))
    out=np.full(bins,np.nan,dtype=float)
    present=np.zeros(bins,dtype=bool)
    if not len(acc):return out,present
    kept=acc[(acc[:,0]>=0)&(acc[:,0]<limit)]
    if not len(kept):return out,present
    times=pd.to_datetime(kept[:,0],unit='s',utc=True)
    median=pd.DataFrame(kept[:,1:4],index=times,columns=['x','y','z']).rolling(
        '5s',min_periods=1).median().to_numpy(dtype=float)
    angle=np.degrees(np.arctan2(median[:,2],np.hypot(median[:,0],median[:,1])))
    idx=np.floor(kept[:,0]/5.).astype(int)
    finite=np.isfinite(angle)&(idx>=0)&(idx<bins)
    summed=np.bincount(idx[finite],weights=angle[finite],minlength=bins)
    count=np.bincount(idx[finite],minlength=bins)
    present=count>0
    np.divide(summed,count,out=out,where=present)
    return out,present


def epoch_signals(acc,hr,angle,present,limit=SEARCH_END):
    n=int(math.ceil(limit/EPOCH))
    require(1<=n<=6000,'A5_P6_EPOCH_RANGE_INVALID')
    require(n<=1920,'A5_POST_CROP_EPOCH_LIMIT_INVALID')
    epochs=30.*np.arange(n,dtype=float)
    act=np.full(n,np.nan,dtype=float)
    if len(acc):
        ix=np.floor(acc[:,0]/EPOCH).astype(int)
        valid=(ix>=0)&(ix<n)
        norm=np.linalg.norm(acc[valid,1:4],axis=1)
        count=np.bincount(ix[valid],minlength=n)
        summed=np.bincount(ix[valid],weights=np.maximum(norm-1.,0.),minlength=n)
        np.divide(summed,count,out=act,where=count>0)
    bpm=np.full(n,np.nan)
    if len(hr):
        ix=np.floor(hr[:,0]/EPOCH).astype(int)
        valid=(ix>=0)&(ix<n)
        count=np.bincount(ix[valid],minlength=n)
        summed=np.bincount(ix[valid],weights=hr[valid,1],minlength=n)
        np.divide(summed,count,out=bpm,where=count>0)
    dz=np.full(n,np.nan)
    if len(angle)>=2:
        change=np.full(len(angle),np.nan)
        consecutive=present[1:]&present[:-1]&np.isfinite(angle[1:])&np.isfinite(angle[:-1])
        delta=np.abs(np.diff(angle));change[1:][consecutive]=delta[consecutive]
        ix=np.arange(len(angle))//6
        valid=np.isfinite(change)&(ix<n)
        count=np.bincount(ix[valid],minlength=n)
        summed=np.bincount(ix[valid],weights=change[valid],minlength=n)
        np.divide(summed,count,out=dz,where=count>0)
    return epochs,act,dz,bpm


def support(present,until_s=SEARCH_END):
    bins=int(math.ceil(until_s/ANGLE_STEP))
    data=np.asarray(present[:bins],dtype=bool)
    ix=np.flatnonzero(data)
    if not len(ix):return 0.,None,None,0
    first,last=int(ix[0]),int(ix[-1])
    gap_count=0;removed=0
    for a,b in no_long_gap_in_p10(data[first:last+1],gap_bins=60):
        gap_count+=1;removed+=b-a
    duration=(last-first+1-removed)*5.
    return duration/3600.,first*5.,last*5.,gap_count


def extract_session(pid,acc,hr,label_end):
    """Independent of stage codes. Returns QC and features for one session."""
    med=float(np.median(np.linalg.norm(acc[:,1:4],axis=1))) if len(acc) else None
    norms=np.linalg.norm(acc[:,1:4],axis=1) if len(acc) else np.empty(0)
    e1=bool(med is not None and .9<=med<=1.1)
    angle,present=motion_angle_bins(acc)
    duration_label,_,_,_=support(present,label_end)
    duration_real,first,last,gaps=support(present)
    result=classify_window(angle,present,pid,1)
    no_window=bool(result['no_window'])
    ws=5.*result['start_bin'] if not no_window else None
    we=5.*result['end_bin'] if not no_window else None
    wh=(we-ws)/3600. if ws is not None else None
    coverage=(wh/duration_real) if wh is not None and duration_real else None
    epochs,act,dz,bpm=epoch_signals(acc,hr,angle,present)
    primary_epoch=np.empty(0);primary_X=np.empty((0,20));baseline=np.nan
    sensitivity_epoch=np.empty(0);sensitivity_X=np.empty((0,20))
    hr_miss=None
    if not no_window:
        primary_epoch,primary_X,baseline,ix=ft.feature_packet(epochs,act,dz,bpm,ws,we)
        # Report missing HR on the same primary 30-s epoch support.
        hr_miss=float(np.mean(~np.isfinite(bpm[ix]))) if np.any(ix) else 1.
        sensitivity_epoch,sensitivity_X,_,_=ft.feature_packet(
            epochs,act,dz,bpm,0.,label_end,baseline=baseline)
    reasons=[]
    if not e1:reasons.append('E1_FAIL')
    if duration_label<4.:reasons.append('ACCEL_UNDER_4H')
    if no_window:reasons.append('NO_WINDOW')
    if hr_miss is not None and hr_miss>.5:reasons.append('HR_MISSING_OVER_50_PERCENT')
    if not no_window and not len(primary_epoch):reasons.append('NO_PRIMARY_EPOCH')
    if not no_window and not len(sensitivity_epoch):reasons.append('NO_SENSITIVITY_EPOCH')
    qc=dict(participant_id=pid,night_index=1,e1_median_norm_g=med,
        e1_p5_norm_g=float(np.percentile(norms,5)) if len(norms) else None,
        e1_p95_norm_g=float(np.percentile(norms,95)) if len(norms) else None,
        e1_pass=int(e1),label_last_epoch_end_s=label_end,
        real_valid_hours=duration_real,real_first_s=first,real_last_s=last,
        window_start_s=ws,window_end_s=we,window_hours=wh,
        window_coverage=coverage,near_full=int(coverage is not None and coverage>=.95),
        start_at_data_edge=int(ws is not None and first is not None and abs(ws-first)<=300),
        end_at_data_edge=int(we is not None and last is not None and abs(we-last)<=300),
        threshold_raw=result['threshold_raw'],threshold_used=result['threshold'],
        threshold_flag=result['clamp'],no_window=int(no_window),
        hr_missing_fraction_primary=hr_miss,excluded=int(bool(reasons)),
        exclusion_reasons=';'.join(reasons))
    packet=None if reasons else dict(primary_epoch=primary_epoch,primary_X=primary_X,
                                     sensitivity_epoch=sensitivity_epoch,sensitivity_X=sensitivity_X)
    return qc,packet


def load_cached_bidsleep(project,hashes):
    """Loads upstream *unsealed* A4 caches, not outer-fold outputs.

    Every feature packet must have the A4 provenance hashes; missing caches
    block rather than trigger an unapproved recomputation of P3–P5.
    """
    root=project/'outputs/T02/cache/a4_features'
    windows,_=qc_v2.load_windows(project/'outputs/T02/windows_bidsleep.csv')
    records=[];digests=[]
    for row in sorted(windows,key=lambda r:(r['participant_id'],int(r['night_index']))):
        if row['valid_expert']!='YES' or int(row['no_window']) or int(row['window_overlap']):continue
        pid=row['participant_id'];night=int(row['night_index']);stem=f'{pid}_night{night:02d}'
        data=root/(stem+'.npz');meta=root/(stem+'.json')
        require(data.is_file() and meta.is_file() and not data.is_symlink(),'A5_UPSTREAM_FEATURE_CACHE_MISSING')
        info=json.loads(meta.read_text(encoding='utf8'))
        require(info['input']['config_sha']==CONFIG_SHA and info['input']['windows_sha']==hashes['p2_windows'],
                'A5_UPSTREAM_FEATURE_CACHE_PROVENANCE_MISMATCH')
        digest=sha(data)
        require(info['output_sha256']==digest,'A5_UPSTREAM_FEATURE_CACHE_HASH_MISMATCH')
        with np.load(data,allow_pickle=False) as f:
            record={k:f[k].copy() for k in f.files}
        require(record['primary_X'].ndim==2 and record['primary_X'].shape[1]==20 and
                len(record['primary_X'])==len(record['primary_y']),
                'A5_UPSTREAM_CACHE_FEATURE_SCHEMA_INVALID')
        record.update(pid=pid,night_index=night)
        records.append(record);digests.append((stem,digest))
    require(len(records)>0,'A5_NO_UPSTREAM_TRAINING_RECORDS')
    cache_sha=hashlib.sha256(json.dumps(digests,sort_keys=True).encode()).hexdigest()
    return records,cache_sha


def tune_full_bidsleep(project,records,hashes,cfg,cache_sha):
    out=project/'outputs/T02';file=out/'a5_full_bidsleep_tuning.json'
    token={'a4_config_sha':CONFIG_SHA,'selection_sha':hashes['model_selection_inner'],
           'feature_cache_sha':cache_sha,'a4_models_sha':SOURCE_HASHES['src/t02_pipeline/a4_models.py']}
    if file.is_file():
        saved=json.loads(file.read_text(encoding='utf8'))
        require(saved['input']==token,'A5_TUNING_CHECKPOINT_CONFLICT')
        return saved['params'],saved['mean_macro_f1'],True
    people={r['pid'] for r in records}
    folds=mm.inner_participant_folds(people,0,cfg,external=True)
    selected=mm.tune(records,folds,'M2',cfg,outer_fold=5)
    doc={'input':token,'model':'M2','params':selected['params'],
         'mean_macro_f1':selected['mean_macro_f1']}
    s1.atomic_write(file,json.dumps(doc,sort_keys=True,separators=(',',':'))+'\n')
    return doc['params'],doc['mean_macro_f1'],False


def seal_packet(project,pid,packet,model,params,token):
    """One-way P6 sealing. Existing parquet content is never opened or read."""
    out=project/'outputs/T02';dest=out/'sealed'/f'pred_M2_sleepaccel_{pid}.parquet'
    side=dest.with_suffix(dest.suffix+'.seal.json')
    if dest.exists() or side.exists():
        require(dest.is_file() and side.is_file() and not dest.is_symlink(), 'A5_EXISTING_SEAL_INCOMPLETE')
        meta=json.loads(side.read_text(encoding='utf8'))
        require(meta['input']==token and meta['bytes']==dest.stat().st_size,'A5_P6_EXISTING_SEAL_CONFLICT')
        return meta['sha256'],int(meta['rows']),True
    parts=[]
    for kind,typ in (('primary','watch_primary'),('sensitivity','psg_sensitivity')):
        X=packet[kind+'_X'];times=packet[kind+'_epoch']
        require(len(X)==len(times),'A5_P6_FEATURE_EPOCH_LENGTH_CONFLICT')
        if not len(times):continue
        p=mm.predict_lr(model,X)
        pred=mm.smooth((p>=params['threshold']).astype(np.int8),params['smoothing'])
        parts.append(pd.DataFrame({'participant_id':pd.Series([pid]*len(times),dtype='string'),
            'night_index':np.full(len(times),1,dtype=np.int32),
            'epoch_utc':np.full(len(times),np.nan),
            'window_type':pd.Series([typ]*len(times),dtype='string'),
            'p_sleep':p.astype(float),'pred_sleep':pred,
            'epoch_relative_s':times.astype(float)}))
    require(parts,'A5_NO_EPOCH_FOR_SEAL')
    frame=pd.concat(parts,ignore_index=True)
    require(list(frame.columns)==SEAL_COLUMNS,'A5_SEAL_SCHEMA_MISMATCH')
    tmp=dest.with_suffix('.parquet.pending')
    dest.parent.mkdir(parents=True,exist_ok=True)
    try:
        frame.to_parquet(tmp,index=False,engine='pyarrow',compression='zstd')
        digest=sha(tmp);os.replace(tmp,dest)
        s1.atomic_write(side,json.dumps({'input':token,'sha256':digest,'bytes':dest.stat().st_size,
                                        'rows':len(frame)},sort_keys=True,separators=(',',':'))+'\n')
    finally:
        if tmp.exists():tmp.unlink()
    return digest,len(frame),False


def write_consistent(path,headers,rows):
    """Write canonical LF CSV bytes atomically; preserve validated existing outputs.

    In Windows, stage1.atomic_write uses Path.write_text with default newline
    conversion, so its LF input becomes CRLF on disk. A later byte comparison
    then falsely reports an output conflict. Write bytes instead of text here.
    Prior A5 outputs using CRLF are accepted only if LF-normalized bytes match
    exactly, and are NOT modified or re-hashed as newly generated content.
    """
    if path.is_symlink():raise s1.Blocked('A5_OUTPUT_SYMLINK_NOT_ALLOWED')
    import io
    output=io.StringIO(newline='')
    writer=csv.DictWriter(output,fieldnames=headers,lineterminator='\n')
    writer.writeheader();writer.writerows(rows)
    new=output.getvalue().encode('utf8')
    if path.exists():
        require(path.is_file(),'A5_EXISTING_OUTPUT_NOT_REGULAR: '+path.name)
        old=path.read_bytes()
        require(old==new or old.replace(b'\r\n',b'\n')==new,
                'A5_EXISTING_OUTPUT_CONFLICT: '+path.name)
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        pending=path.with_name(path.name+'.a5_hf1_pending')
        if pending.exists() or pending.is_symlink():
            require(pending.is_file() and not pending.is_symlink() and
                    pending.read_bytes()==new,
                    'A5_PENDING_OUTPUT_CONFLICT: '+path.name)
        else:
            # File bytes remain identical on Linux and Windows. No newline conversion.
            with pending.open('xb') as stream:
                stream.write(new)
                stream.flush()
                os.fsync(stream.fileno())
        require(not path.exists() and not path.is_symlink(),
                'A5_OUTPUT_CREATED_CONCURRENTLY: '+path.name)
        os.replace(pending,path)
    return sha(path)


def p7_inner_only(project):
    """Repackage previously computed *inner* validation metrics, never outer scores."""
    source=project/'outputs/T02/model_selection_inner.csv'
    rows=csv_read(source)
    metrics=('accuracy','sensitivity','specificity','macro_f1','f1_sleep','f1_wake','kappa')
    groups={}
    for row in rows:
        if row['row_kind']!='VALIDATION':continue
        key=(int(row['outer_fold']),row['model'])
        groups.setdefault(key,[]).append(row)
    require(set(groups)=={(i,j) for i in range(5) for j in mm.MODELS},'A5_P7_INNER_GRID_INCOMPLETE')
    output=[]
    for fold,model in sorted(groups):
        subset=groups[(fold,model)]
        require(len(subset)==4,'A5_P7_INNER_FOLD_COUNT_NOT_FOUR')
        record={'outer_fold':fold,'model':model,'inner_folds':4}
        for metric in metrics:
            values=[float(row[metric]) for row in subset if row[metric]!='']
            record[metric+'_inner_mean']=round(float(np.mean(values)),10) if values else ''
        output.append(record)
    columns=['outer_fold','model','inner_folds']+[m+'_inner_mean' for m in metrics]
    target=project/'outputs/T02/a5_p7_inner_only.csv'
    digest=write_consistent(target,columns,output)
    return digest


def locked_metadata_snapshot(project,shared):
    files=[*sorted((project/'plan').rglob('*')),
           project/'PROJECT_STATE.md',project/'logs/DEVIATION_LOG.md',
           *sorted((project/'outputs/T01').rglob('*')),
           *sorted((shared/'checksums').glob('*.sha256')),
           shared/'DATA_SOURCE_REGISTRY.md']
    return {str(p):sha(p) for p in files if p.is_file()}


def run(project:Path,shared:Path):
    require(project.is_dir() and shared.is_dir(),'A5_WORKSPACE_MISSING')
    s1.check_environment()
    import importlib.metadata as md
    require(md.version('pyarrow')=='19.0.1','A5_PYARROW_VERSION_CONFLICT')
    hashes,cfg,selection=sha_set(project,shared)
    saved=dict(hashes)
    locked_before=locked_metadata_snapshot(project,shared)
    sources,source_hashes=source_paths(shared)
    mapping=project/'outputs/T01/label_mapping_sleepaccel.csv'
    out=project/'outputs/T02'
    qc_rows=[];work=[]
    for i,(pid,motion,hr,label) in enumerate(sources,1):
        accel,mstat=read_filtered(motion,4,r'\s+')
        heart,hstat=read_filtered(hr,2,',')
        last=label_end_and_map(label,mapping)
        qc,features=extract_session(pid,accel,heart,last)
        qc.update(raw_motion_reversals=mstat['reversals'],raw_hr_reversals=hstat['reversals'],
                  raw_motion_dropped_nonfinite=mstat['nonfinite'],raw_hr_dropped_nonfinite=hstat['nonfinite'],
                  raw_motion_dropped_out_of_range=mstat['out_of_range'],raw_hr_dropped_out_of_range=hstat['out_of_range'],
                  motion_duplicate_times_dropped=mstat['duplicate_times_dropped'],
                  hr_duplicate_times_dropped=hstat['duplicate_times_dropped'],
                  motion_samples_kept=mstat['kept'],hr_samples_kept=hstat['kept'])
        qc_rows.append(qc)
        if features is not None:
            work.append((pid,features,source_hashes[(pid,'motion')],
                         source_hashes[(pid,'hr')],source_hashes[(pid,'labels')],qc))
        print(f'A5_P6_QC_PROGRESS={i}/{len(sources)} participant={pid} excluded={qc["excluded"]}',flush=True)
    qc_sha=write_consistent(out/'sleepaccel_qc.csv',QC_COLUMNS,qc_rows)
    excluded=[r for r in qc_rows if r['excluded']]
    count=len(excluded)
    print(f'A5_P6_QC_COMPLETE sessions={len(qc_rows)} excluded={count} qc_sha256={qc_sha}',flush=True)
    records,cache_sha=load_cached_bidsleep(project,hashes)
    params,inner_macro,reused_tune=tune_full_bidsleep(project,records,hashes,cfg,cache_sha)
    print(f'A5_P6_INNER_SELECTION_COMPLETE model=M2 reused={int(reused_tune)}',flush=True)
    X,Y=mm.training_xy(records,'M2')
    # Refit on all BIDSleep watch-only expert-labeled training epochs only.
    fitted=mm.fit_lr(X,Y,'M2',params['C'])
    manifest=[];reused=0
    for pid,packet,mosha,hrsha,labsha,qc in work:
        token={'task':TASK,'protocol_sha':PROTO_SHA,'a4_config_sha':CONFIG_SHA,
               'selected_model':'M2','selection_sha':hashes['model_selection_inner'],
               'source_motion_sha':mosha,'source_hr_sha':hrsha,'source_label_sha':labsha,
               'p6_qc_sha':qc_sha,'feature_cache_sha':cache_sha,'params':params,
               'source_a5_sha':sha(Path(__file__))}
        digest,n,existing=seal_packet(project,pid,packet,fitted,params,token)
        reused+=int(existing)
        manifest.append({'model':'M2','participant_id':pid,
                         'path':f'sealed/pred_M2_sleepaccel_{pid}.parquet',
                         'sha256':digest,'rows':n,'clock':'seconds_since_psg_start'})
        print(f'A5_P6_SEALED_PROGRESS={len(manifest)}/{len(work)} reused={reused}',flush=True)
    manifest_sha=write_consistent(out/'sleepaccel_sealed_manifest.csv',
                    ['model','participant_id','path','sha256','rows','clock'],manifest)
    p7_sha=p7_inner_only(project)
    report_file=project/'reports/NCHU_5090_A02-T02-A5_EXECUTOR_REPORT.md'
    post,_cfg,_sel=sha_set(project,shared)
    require(post==saved,'A5_PROTECTED_INPUT_HASH_CHANGED')
    require(locked_metadata_snapshot(project,shared)==locked_before,'A5_FROZEN_METADATA_CHANGED')
    for name in ('sleepaccel_qc.csv','sleepaccel_sealed_manifest.csv','a5_p7_inner_only.csv'):
        require(not BANNED.search((out/name).read_text(encoding='utf8')),'A5_BLINDING_CSV_TOKEN')
    measures={k:sum(int(r[k]) for r in qc_rows) for k in ('near_full','start_at_data_edge',
                                                          'end_at_data_edge','e1_pass','no_window')}
    all_hash=dict(saved)
    all_hash.update(sleepaccel_qc=qc_sha,sleepaccel_sealed_manifest=manifest_sha,
                    a5_p7_inner_only=p7_sha)
    lines=[f'EXECUTOR REPORT | {TASK}',
      'TECHNICAL_STATUS: '+('PARTIAL' if count>7 else 'PASS'),
      'COMMAND_RUN: run_t02_a5.sh',
      'PROTOCOL_SHA256: '+PROTO_SHA,
      'LOCKED_ITEMS_UNCHANGED: YES',
      'P3_P5_REEXECUTED: NO',
      'P5_OUTER_SEALED_READBACK: NO',
      'MODEL_SELECTED: M2',
      'MODEL_REFIT: ALL_APPROVED_BIDSLEEP_TRAINING_EPOCHS',
      'P6_SESSIONS: '+str(len(qc_rows)),
      'P6_SESSIONS_EXCLUDED: '+str(count),
      'P6_SESSIONS_SEALED: '+str(len(manifest)),
      'P6_E1_PASS: '+str(measures['e1_pass']),
      'P6_NO_WINDOW: '+str(measures['no_window']),
      'P6_NEAR_FULL: '+str(measures['near_full']),
      'P6_START_DATA_EDGE: '+str(measures['start_at_data_edge']),
      'P6_END_DATA_EDGE: '+str(measures['end_at_data_edge']),
      'P6_FULL_DATA_INNER_MACRO_F1: '+format(inner_macro,'.9f'),
      'P7_INNER_METRICS_FILE: outputs/T02/a5_p7_inner_only.csv',
      'COMPARATOR: NOT_RUN: no approved local adapter verified',
      'HASHES_SHA256: '+json.dumps(all_hash,sort_keys=True),
      'SEALED_OUTPUTS_READ_BACK: NO',
      'OUTER_TEST_REFERENCE_EVALUATION: NOT_PERFORMED',
      'OPEN_ITEMS: '+('P6_EXCLUSIONS_EXCEED_7_OF_31' if count>7 else 'NONE_OBSERVED'),
      'NEXT_ACTION: Director review of complete A5 QC and hash evidence', '']
    body='\n'.join(lines)
    require(not BANNED.search(body),'A5_BLINDING_REPORT_TOKEN')
    report_file.parent.mkdir(parents=True,exist_ok=True)
    s1.atomic_write(report_file,body)
    print('A5_P7_REPORT='+str(report_file),flush=True)
    print('A5_P6_SEALED_MANIFEST_SHA256='+manifest_sha,flush=True)
    if count>7:
        handoff=report_file.parent/'NCHU_5090_A02-T02-A5_DIRECTOR_HANDOFF.md'
        handoff_body='\n'.join([f'DIRECTOR HANDOFF | {TASK} | P6 EXCLUSION DECISION REQUIRED',
          'Read: reports/NCHU_5090_A02-T02-A5_EXECUTOR_REPORT.md',
          'Read: outputs/T02/sleepaccel_qc.csv',
          'Observed excluded sessions: '+str(count)+'/31; criterion >7/31',
          'P7 completed; prior sealed BIDSleep outputs unchanged.',
          'Decision requested: review P6 session exclusions and authorize any next action.', ''])
        s1.atomic_write(handoff,handoff_body)
        raise s1.Blocked('A5_P6_EXCLUSION_RATE_EXCEEDS_25_PERCENT')
    return {'p6_sessions':len(qc_rows),'p6_excluded':count,'p6_sealed':len(manifest),
            'p6_manifest_sha256':manifest_sha,'p7_report':str(report_file)}


def main():
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['preflight','run'])
    p.add_argument('--project',required=True,type=Path)
    p.add_argument('--shared',required=True,type=Path)
    a=p.parse_args()
    try:
        if a.mode=='preflight':
            s1.check_environment();sha_set(a.project,a.shared)
            print('A5_UPSTREAM_PREFLIGHT=PASS',flush=True);return 0
        result=run(a.project,a.shared)
        print('A5_P6_P7_COMPLETE '+json.dumps(result,sort_keys=True),flush=True)
        return 0
    except s1.Blocked as e:
        print('TASK_BLOCKED: '+str(e),flush=True)
        if a.mode=='run':
            try:
                report=a.project/'reports/NCHU_5090_A02-T02-A5_DIRECTOR_HANDOFF.md'
                if not report.is_file():
                    s1.atomic_write(report,'\n'.join([
                        'DIRECTOR HANDOFF | '+TASK+' | DECISION REQUIRED',
                        'Project root: '+str(a.project),
                        'Protocol: plan/PROTOCOL_A02_v1.3.md',
                        'Issue: '+str(e),
                        'Inspect logs/NCHU_5090_A02-T02-A5_*.log and outputs/T02/sleepaccel_qc.csv if present.',
                        'Upstream P3-P5 and sealed outputs must remain unchanged.',
                        'Please issue a specific authorization or corrective order.', '']))
            except (OSError,ValueError):pass
        return 30
    except (s1.Failed,ValueError,KeyError,RuntimeError,ImportError,OSError) as e:
        print('TASK_FAIL: '+type(e).__name__+': '+str(e),flush=True);return 40

if __name__=='__main__':sys.exit(main())
