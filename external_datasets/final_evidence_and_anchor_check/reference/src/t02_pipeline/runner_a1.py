"""A02-T02-A1 rev2: guarded, blinded window/model pipeline.

Never scores test records. Raw inputs are read-only. Only protocol-confirmed
choices can be used for fold or model setup.
"""
from __future__ import annotations
import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import sys
from collections import Counter,defaultdict

from . import stage1 as s1
from .hdcza import classify_window, raw_xyz_to_5s, no_long_gap_in_p10
from . import axis_e1
from . import qc_v2

TASK='NCHU_5090_A02-T02-A3'
REJECTED = re.compile(r'TST|efficiency|WASO|MAE|ICC|bias|Bland',re.I)


def stamp(sec):
    if sec is None:return ''
    return dt.datetime.fromtimestamp(float(sec),dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def read_config(project):
    path=project/'configs'/'t02_a1_config.json'
    config=json.loads(path.read_text(encoding='utf8'))
    if config['protocol_sha256']!=s1.PROTOCOL_HASH:raise s1.Blocked('CONFIG_PROTOCOL_CONFLICT')
    return config


def check_axis_evidence(shared:Path):
    """A2: official Apple device axes plus BIDSleep raw xyz(g) documentation.

    Manufacturer diagram was inspected and approved by Director 2026-11-20.
    We do not infer orientation from BIDSleep values or choose alternative axes.
    """
    base=shared/'raw'/'BIDSleep_v1.0.1'/'extracted'
    paths=[base/'README.md',base/'bidsleep-dataset-1.0.1'/'README.md']
    paths.extend(sorted(base.glob('*/README.md')))
    paths=[p for p in dict.fromkeys(paths) if p.is_file()]
    if not paths:return False,'BIDSLEEP_README_UNAVAILABLE',None
    for p in paths:
        doc=p.read_text(encoding='utf-8-sig',errors='replace')
        has_watch=bool(re.search(r'Apple\s+Watch',doc,re.I))
        has_motion=bool(re.search(r'motion\.csv',doc,re.I))
        has_xyz=bool(re.search(r'`?x`?\s*,\s*`?y`?\s*,\s*`?z`?',doc,re.I))
        has_g=bool(re.search(r'gravitational acceleration|in units of.*\bg\b',doc,re.I))
        if all((has_watch,has_motion,has_xyz,has_g)):
            return True,'APPLE_DEVICE_AXES_DIRECTOR_VERIFIED_AND_BIDSLEEP_XYZ_G',p
    return False,'BIDSLEEP_README_DOES_NOT_SPECIFY_XYZ_G',paths[0]


def verification_doc(project:Path,axis_ok:bool,axis_note:str,axis_path,e1=None):
    """Neutral provenance + E1 evidence; never include stage outcomes."""
    e1=e1 or {}
    u9_status='PASS' if (project/'outputs'/'T02'/'u9_preflight_evidence.json').is_file() else 'NOT_VERIFIED'
    record='NOT_EXECUTED' if not e1 else ('PASS' if e1['pass_gate'] else 'FAIL')
    counts=(f"{e1['nights_pass']}/{e1['nights_total']} "
            f"({e1['fraction_pass']:.6f})") if e1 else 'NOT_AVAILABLE'
    report=f"""# HDCZA parameter verification | NCHU_5090_A02-T02-A2

Source: van Hees et al., Scientific Reports 8:12975 (2018). DOI: 10.1038/s41598-018-31266-z.
Official paper: https://www.nature.com/articles/s41598-018-31266-z

| Stage | Reference | Protocol v1.3 | Implementation |
|---|---|---|---|
| Preprocessing | van Hees pp. 2–3 | 5 s rolling raw xyz median (g), atan2 z-angle, 5 s means | raw_xyz_to_5s |
| Motion detection | van Hees pp. 2–3, Fig. 1 | successive absolute angle change; rolling 5 min median | smooth_change |
| Decision threshold | van Hees pp. 2–3, PSG handling p. 4 | 10th percentile of REAL recordings multiplied by 15; clamp to [0.13, 0.50] | classify_window |
| Inactivity blocks | van Hees pp. 2–3, Fig. 1 | strictly greater than 30 minutes | blocks_above_strict |
| Joining blocks | van Hees pp. 2–3, Fig. 1 | strictly smaller than 60 minutes | join_blocks_strict |
| Selection | van Hees pp. 2–3 | longest joined block | classify_window |
| Night-recording limits | van Hees p. 4, Evaluation with polysomnography | 90-minute simulated wake pads at both ends, sine wave amplitude 40 degrees, 15-minute period, N(0,10); percentile computed on real data; trim pads | simulated_pad; classify_window |
| Real-record scope | Protocol v1.3 D3 | first joint HR+accel epoch through at most 16 hours | make_windows |
| Missing data | Protocol v1.3 D3 | acceleration missing more than five minutes cannot contribute or become an inactive block | present mask; no_long_gap_in_p10 |
| Raw timestamp ordering | UTC temporal indexing, no algorithm parameter change | Preserve all finite source records; stable timestamp order if file rows are not chronological | raw_xyz_to_5s; motion_timestamp_audit.csv |

## Director handoff resolution

(a) Noon-to-noon was replaced by the approved, bounded, PSG-style night-recording procedure of p. 4.
(b) Blocks strictly greater than 30 minutes are retained.
(c) Gaps strictly smaller than 60 minutes are joined.
(d) The PSG-style simulated pads and bounded percentile are implemented.

## Watch axis provenance

- Apple CMMotionManager device-axis guidance: https://developer.apple.com/documentation/coremotion/cmmotionmanager
- Manufacturer illustration: https://developer.apple.com/tutorials/images/com.apple.coremotion/media-4302073@2x.png
- Director observation dated 2026-11-20: Apple Watch positive z is normal to its display; the reverse side contacts skin. This is an approved source interpretation, not an observation by Executor on the participant.
- BIDSleep README: {axis_path if axis_path else 'NOT_FOUND'}
- BIDSleep raw motion.csv documents Apple Watch x, y, z in units of gravitational acceleration g: {'YES' if axis_ok else 'NO'}
- Source resolution: {axis_note}
- BIDSleep documents no sensor-frame rotation. Absence of a documented transform does not prove sensor calibration, which is checked separately by E1.
- A2-HF1 parser correction: each finite raw sample is retained; any source row-order reversals are logged before UTC stable indexing for the time-based 5-second median. No raw file, axis, threshold or classifier parameter is changed. Diagnostic file: outputs/T02/motion_timestamp_audit.csv.
- z-angle = atan2(az, sqrt(ax² + ay²)). Reversing az changes z-angle sign but preserves successive absolute differences; exchanging ax and ay preserves its denominator. Neither operation changes the main window when applied consistently to raw records.
- U9: {u9_status}; test executed on synthetic raw motion data before P2, with file-hash evidence stored in outputs/T02/u9_preflight_evidence.json.

## E1 gravity-presence check (label-blind)

- Status: {record}
- Criterion: at least 95% of all BIDSleep nights have median raw ||a|| within [0.90, 1.10] g inclusive.
- Nights meeting criterion: {counts}
- By-night median, 5th and 95th percentile: outputs/T02/e1_gravity_by_night.csv (only if E1 executed)
- Whole-cohort quiet 5-second bins: {e1.get('quiet_5s_bins','NOT_AVAILABLE')}
- Whole-cohort quiet bins with dominant |az|: {e1.get('quiet_z_dominant_bins','NOT_AVAILABLE')}
- Aggregate dominant-z fraction: {e1.get('quiet_z_dominant_fraction_all','NOT_AVAILABLE')}
- Night-level fraction 5th percentile: {e1.get('quiet_z_dominant_fraction_night_p5','NOT_AVAILABLE')}
- Night-level fraction median: {e1.get('quiet_z_dominant_fraction_night_median','NOT_AVAILABLE')}
- Night-level fraction 95th percentile: {e1.get('quiet_z_dominant_fraction_night_p95','NOT_AVAILABLE')}
- E1 output SHA-256: {e1.get('e1_manifest_sha256','NOT_AVAILABLE')}
- Quiet-bin definition for descriptive analysis: 5 s bins with median raw norm in [0.95, 1.05] g. A z-dominant bin has median |az| strictly greater than median |ax| and |ay|. This indicator is descriptive, not a gate.

{'P2_AXES_AND_E1_VERIFIED=PASS' if axis_ok and e1 and e1['pass_gate'] else 'P2_AXES_AND_E1_NOT_YET_VERIFIED'}
"""
    dest=project/'outputs'/'T02'/'hdcza_parameter_verification.md'
    s1.atomic_write(dest,report)
    return dest


def require_u9_evidence(project:Path):
    """Tests must have passed for the exact installed U9 source and algorithm."""
    evidence=project/'outputs'/'T02'/'u9_preflight_evidence.json'
    if not evidence.is_file():raise s1.Blocked('U9_TEST_EVIDENCE_MISSING')
    try:data=json.loads(evidence.read_text(encoding='utf-8'))
    except (ValueError,OSError):raise s1.Blocked('U9_TEST_EVIDENCE_INVALID')
    if data.get('status')!='PASS':raise s1.Blocked('U9_TEST_NOT_PASSED')
    for rel,digest in data.get('files',{}).items():
        if rel not in ('src/t02_pipeline/runner_a1.py','src/t02_pipeline/hdcza.py','tests/t02/test_a2.py'):
            raise s1.Blocked('U9_TEST_EVIDENCE_PATH_INVALID')
        f=project/rel
        if not f.is_file() or s1.sha256(f)!=digest:
            raise s1.Blocked('U9_SOURCE_CHANGED_AFTER_TESTS')
    if set(data.get('files',{})) != {
        'src/t02_pipeline/runner_a1.py','src/t02_pipeline/hdcza.py','tests/t02/test_a2.py'}:
        raise s1.Blocked('U9_EVIDENCE_FILE_SET_INVALID')
    return True


def available_sensitivity(epoch):
    import numpy as np
    ref=np.asarray(epoch['dreem_label'],dtype=int)
    indices=np.where(ref>=0)[0]
    if len(indices)==0:return None,None
    t=np.asarray(epoch['epoch_start_utc'],dtype=float)
    return float(t[indices[0]]),float(t[indices[-1]]+30)


def make_windows(project:Path,shared:Path,config:dict,rows:list):
    import numpy as np
    output=project/'outputs'/'T02'; cache=output/'cache'
    windows=[]; motion_audits=[]; ordered=sorted(rows,key=lambda r:(r['participant_id'],int(r['night_index'])))
    for i,r in enumerate(ordered,1):
        pid=r['participant_id'];night=int(r['night_index'])
        filename=f'{pid}_night{night:02d}.npz'
        audit={'participant_id':pid,'night_index':night,'source_night_folder':r['source_night_folder'],
               'raw_rows':0,'nonfinite_rows':0,'timestamp_reversals':0,
               'maximum_backward_seconds':0.0,'first_reversal':None,
               'chronological_reindex_applied':False,'input_sorted_ascending':True,
               'source_untouched':True}
        with np.load(cache/filename,allow_pickle=False) as data:
            eligible=(data['hr_count']>0)&(data['accel_count']>0)
            t=data['epoch_start_utc']
            sens0,sens1=available_sensitivity(data)
            first=np.flatnonzero(eligible)
            if not len(first):
                t0=None;end=None;w=dict(no_window=True,clamp='NONE',start_bin=None,end_bin=None,
                    real_5s_bins=0,valid_5s_bins=0,threshold_raw=None,threshold=None)
            else:
                t0=float(t[first[0]])
                search_end=t0+16*3600
                raw=shared/'raw'/'BIDSleep_v1.0.1'/'extracted'/pid/r['source_night_folder']/'motion.csv'
                a5,present=raw_xyz_to_5s(raw,t0,search_end,audit_info=audit)
                if audit['timestamp_reversals']:
                    print('T02_MOTION_TIME_ORDER_REINDEX '+json.dumps(audit,sort_keys=True),flush=True)
                w=classify_window(a5,present,pid,night)
                end=t0+5*len(a5)
                # Invalid bins never count toward threshold or form inactivity.
                _=no_long_gap_in_p10(present)
            start=None if w['no_window'] else t0+5*w['start_bin']
            stop=None if w['no_window'] else t0+5*w['end_bin']
            if start is not None and (start<t0-1e-6 or stop>end+1e-6 or stop>t0+57600+1e-6):
                raise s1.Failed('T5_WINDOW_OUT_OF_SEARCH_RANGE')
            windows.append(dict(participant_id=pid,night_index=night,
                valid_expert=r['valid_expert'],valid_dreem=r['valid_dreem'],
                window_start_utc=stamp(start),window_end_utc=stamp(stop),
                window_hours=round((stop-start)/3600,6) if start is not None else '',
                search_start_utc=stamp(t0),search_end_utc=stamp(end),
                real_hours=round((end-t0)/3600,6) if t0 is not None else '',
                no_window=int(w['no_window']),window_overlap=0,threshold_flag=w['clamp'],
                sensitivity_start_utc=stamp(sens0),sensitivity_end_utc=stamp(sens1)))
        motion_audits.append(audit)
        if i%10==0 or i==len(ordered):print(f'T02_P2_PROGRESS nights={i}/{len(ordered)}',flush=True)
    per=defaultdict(list)
    for r in windows:per[r['participant_id']].append(r)
    for person,sequence in per.items():
        s=sorted(sequence,key=lambda v:int(v['night_index']))
        for left,right in zip(s,s[1:]):
            if left['window_end_utc'] and right['window_start_utc']:
                a=s1.parse_time(left['window_end_utc']);b=s1.parse_time(right['window_start_utc'])
                if a>b:
                    left['window_overlap']=1;right['window_overlap']=1
    path=output/'windows_bidsleep.csv'
    s1.write_csv(output/'motion_timestamp_audit.csv',list(motion_audits[0]),motion_audits)
    print('T02_P2_TIMESTAMP_AUDIT nights='+str(len(motion_audits))+
          ' reordered='+str(sum(bool(r['chronological_reindex_applied']) for r in motion_audits)),flush=True)
    s1.write_csv(path,list(windows[0]),windows)
    return windows,path


def qc_windows(windows):
    eligible=[r for r in windows if r['valid_expert']=='YES']
    n=len(eligible)
    if n==0:raise s1.Blocked('NO_VALID_EXPERT_NIGHTS')
    flagged=sum(int(r['no_window'] or r['window_overlap']) for r in eligible)
    full=sum(int(not r['no_window'] and float(r['real_hours'])>0 and
                 float(r['window_hours'])/float(r['real_hours'])>=.95) for r in eligible)
    low=sum(int(r['threshold_flag']=='THRESHOLD_CLAMPED_LOW') for r in eligible)
    high=sum(int(r['threshold_flag']=='THRESHOLD_CLAMPED_HIGH') for r in eligible)
    pids={r['participant_id'] for r in eligible if not r['no_window'] and not r['window_overlap']}
    rec=dict(eligible_nights=n,flagged_nights=flagged,near_full_nights=full,
             clamped_low_nights=low,clamped_high_nights=high,main_participants=len(pids))
    reasons=[]
    if flagged/n>.10:reasons.append('WINDOW_FLAG_RATE_EXCEEDS_10_PERCENT')
    if full/n>.25:reasons.append('NEAR_FULL_WINDOW_RATE_EXCEEDS_25_PERCENT')
    if low/n>.50:reasons.append('LOW_THRESHOLD_CLAMP_RATE_EXCEEDS_50_PERCENT')
    if high/n>.50:reasons.append('HIGH_THRESHOLD_CLAMP_RATE_EXCEEDS_50_PERCENT')
    if len(pids)<25:reasons.append('MAIN_COHORT_BELOW_25')
    return rec,reasons


def protocol_locked_model_config(project:Path,config:dict):
    """No silent fallbacks for study-dependent training decisions."""
    # The complete v1.3 protocol is not supplied to the Executor's build
    # environment. Machine-readable values must be explicitly audited here.
    values=[config['folds']['seed'],config['folds']['inner'],
            config['models']['feature_window_epochs'],config['models']['regularization_C'],
            config['models']['probability_thresholds'],config['models']['smoothing_epochs'],
            config['models']['b0_activity_threshold_quantiles']]
    if any(v is None for v in values):
        raise s1.Blocked('P3_P4_LOCKED_SELECTION_SETTINGS_NOT_PROVIDED: fold seed, inner-fold count and model grids require explicit approved values in t02_a1_config.json plus v1.3 consistency review')
    if not isinstance(config['folds']['seed'],int):raise s1.Blocked('INVALID_LOCKED_FOLD_SEED')
    if not (2<=int(config['folds']['inner'])<=4):raise s1.Blocked('INVALID_INNER_FOLD_COUNT')
    if any(not isinstance(v,list) or len(v)==0 for v in values[3:]):raise s1.Blocked('INVALID_LOCKED_PARAMETER_GRID')
    return config


def collect_bidsleep_training(project:Path,windows:list,config:dict,cohort:set[str]):
    import numpy as np
    import pandas as pd
    from .models import rolling_features
    parts=[];width=config['models']['feature_window_epochs']
    for r in windows:
        if (r['participant_id'] not in cohort or r['valid_expert']!='YES'
            or int(r['no_window']) or int(r['window_overlap'])):continue
        pid=r['participant_id'];night=int(r['night_index']);key=f'{pid}|{night}'
        src=project/'outputs'/'T02'/'cache'/f'{pid}_night{night:02d}.npz'
        with np.load(src,allow_pickle=False) as data:
            features=rolling_features(data,int(width))
            feats=features.copy()
            feats['participant_id']=pid;feats['night_key']=key
            feats['epoch_utc']=data['epoch_start_utc']
            feats['y']=data['expert_label'].astype(int)
            s=s1.parse_time(r['window_start_utc']);e=s1.parse_time(r['window_end_utc'])
            mask=(feats['epoch_utc']>=s)&(feats['epoch_utc']+30<=e)&(feats['y']>=0)
            parts.append(feats.loc[mask].copy())
    if not parts:raise s1.Blocked('NO_TRAINING_EPOCHS_IN_MAIN_WINDOWS')
    return pd.concat(parts,ignore_index=True)


def make_folds(project:Path,windows:list,config:dict,cohort:set[str]):
    from .models import split_participants
    nights=Counter(r['participant_id'] for r in windows if r['participant_id'] in cohort
                   and r['valid_expert']=='YES' and not int(r['no_window'])
                   and not int(r['window_overlap']))
    if set(nights)!=set(cohort) or any(n<4 for n in nights.values()):
        raise s1.Blocked('P3_COHORT_GE4_INVARIANT_FAILURE')
    assignments=split_participants(dict(nights),int(config['folds']['seed']),5)
    rows=[dict(participant_id=pid,outer_test_fold=fold,n_valid_nights=nights[pid])
          for pid,fold in sorted(assignments.items())]
    path=project/'outputs'/'T02'/'split_manifest.csv'
    s1.write_csv(path,list(rows[0]),rows)
    assert len(assignments)==len(rows)
    return assignments,path


def atomic_seal(table,path:Path):
    """Write once, compute byte-level SHA only; never read sealed table back."""
    path.parent.mkdir(parents=True,exist_ok=True)
    sidecar=path.with_suffix(path.suffix+'.sha256')
    temp=path.with_suffix(path.suffix+'.pending')
    try:
        table.to_parquet(temp,index=False,engine='pyarrow',compression='zstd')
        digest=s1.sha256(temp)
        if path.exists():
            # Never parse or read the previously sealed table. On resume,
            # compare a freshly computed candidate against saved digest.
            if not sidecar.exists() or sidecar.read_text(encoding='ascii').strip()!=digest:
                raise s1.Blocked('SEALED_RESUME_HASH_CONFLICT: '+path.name)
            return digest
        os.replace(temp,path)
        s1.atomic_write(sidecar,digest+'\n')
    finally:
        if temp.exists():temp.unlink()
    return digest


def fit_and_seal(project:Path,training,windows,assignments,config):
    import numpy as np
    import pandas as pd
    from .models import tune_inner, fit_for_prediction, predict_only, assert_train_test_isolation
    out=project/'outputs'/'T02';sealed=out/'sealed'
    inner_rows=[]; sealed_rows=[]
    by_pid={p:fold for p,fold in assignments.items()}
    for fold in range(1,6):
        outer_train=training[training.participant_id.map(by_pid)!=fold].copy()
        outer_test=training[training.participant_id.map(by_pid)==fold].copy()
        assert_train_test_isolation(outer_train,outer_test)
        if outer_test.empty:raise s1.Blocked('EMPTY_OUTER_FOLD')
        tuned={}
        for model in ['B0','M1','M2']:
            best=tune_inner(outer_train,model,config,fold)
            tuned[model]=best
            inner_rows.append({**{k:best[k] for k in ('outer_fold','model','accuracy','sensitivity','specificity','f1','kappa')},
                              'best_inner_params':json.dumps(best['params'],sort_keys=True)})
        # Outer test labels never enter score or threshold selection.
        for model,best in tuned.items():
            fitted=fit_for_prediction(outer_train,model,best['params'])
            prediction,probabilities=predict_only(outer_test,model,fitted,best['params'])
            sealed_table=outer_test[['participant_id','night_key','epoch_utc']].copy()
            sealed_table['window_variant']='watch_primary'
            sealed_table['predicted_sleep']=prediction
            sealed_table['probability_sleep']=probabilities
            sealed_table['reference_expert']=outer_test.y.to_numpy(dtype=np.int8)
            # Sensitivity rows are restricted by its own window, never used for tuning.
            sens=[]
            for r in windows:
                if by_pid.get(r['participant_id'])!=fold or not r['sensitivity_start_utc'] or r['valid_expert']!='YES':continue
                pid=r['participant_id'];night=int(r['night_index'])
                if r['no_window'] or r['window_overlap']:continue
                src=out/'cache'/f'{pid}_night{night:02d}.npz'
                from .models import rolling_features
                with np.load(src,allow_pickle=False) as data:
                    q=rolling_features(data,int(config['models']['feature_window_epochs']))
                    q['participant_id']=pid;q['night_key']=f'{pid}|{night}'
                    q['epoch_utc']=data['epoch_start_utc']
                    s=s1.parse_time(r['sensitivity_start_utc']);e=s1.parse_time(r['sensitivity_end_utc'])
                    ok=(q.epoch_utc>=s)&(q.epoch_utc+30<=e)
                    q=q.loc[ok].copy()
                    if q.empty:continue
                    yhat,probs=predict_only(q,model,fitted,best['params'])
                    one=q[['participant_id','night_key','epoch_utc']].copy()
                    one['window_variant']='dreem_sensitivity'
                    one['predicted_sleep']=yhat
                    one['probability_sleep']=probs
                    one['reference_expert']=data['expert_label'][ok.to_numpy()]
                    sens.append(one)
            if sens:sealed_table=pd.concat([sealed_table,*sens],ignore_index=True)
            path=sealed/f'pred_{model}_fold{fold}.parquet'
            digest=atomic_seal(sealed_table,path)
            sealed_rows.append(dict(model=model,fold=fold,path=path.relative_to(out).as_posix(),
                                    sha256=digest,rows=len(sealed_table),selection='INNER_ONLY'))
        print(f'T02_P5_OUTER_FOLD_SEALED={fold}/5',flush=True)
    s1.write_csv(out/'model_selection_inner.csv',list(inner_rows[0]),inner_rows)
    s1.write_csv(out/'sealed_manifest.csv',list(sealed_rows[0]),sealed_rows)
    return inner_rows,sealed_rows


def do_sleepaccel(project:Path,shared:Path,training,inner_rows,config):
    """External dataset inference only. No external reference labels scored."""
    import numpy as np
    import pandas as pd
    from .models import tune_inner,fit_for_prediction,predict_only,rolling_features
    # Select final model using only recorded inner scores across outer folds.
    stats=defaultdict(list)
    for r in inner_rows:stats[r['model']].append(float(r['f1']))
    chosen=max(sorted(stats),key=lambda k:float(np.mean(stats[k])))
    tuned=tune_inner(training,chosen,config,0)
    fitted=fit_for_prediction(training,chosen,tuned['params'])
    base=shared/'raw'/'Sleep-Accel_v1.0.0'/'extracted'
    sums=s1.checksum_table(shared/'raw'/'Sleep-Accel_v1.0.0'/'SHA256SUMS.txt')
    out=project/'outputs'/'T02'; sealed=out/'sealed';results=[]
    for accel in sorted(base.rglob('*_acceleration.txt')):
        pid=accel.name.split('_')[0]
        lab=next(iter(sorted(base.rglob(f'{pid}_labeled_sleep.txt'))),None)
        hr=next(iter(sorted(base.rglob(f'{pid}_heartrate.txt'))),None)
        if lab is None or hr is None:raise s1.Blocked('SLEEPACCEL_SOURCE_MISSING: '+pid)
        for p in [accel,hr,lab]:
            rel=p.relative_to(base).as_posix()
            options=[v for k,v in sums.items() if k.endswith('/'+rel) or k==rel]
            if len(options)!=1:raise s1.Blocked('SLEEPACCEL_CHECKSUM_LOOKUP_AMBIGUOUS: '+rel)
            if s1.sha256(p)!=options[0]:raise s1.Failed('SLEEPACCEL_SOURCE_HASH_MISMATCH: '+rel)
        # Sleep-Accel times are seconds relative to PSG start.
        hrdf=pd.read_csv(hr,header=None)
        adf=pd.read_csv(accel,header=None,sep=r'\s+')
        ldf=pd.read_csv(lab,header=None,sep=r'\s+')
        if hrdf.shape[1]!=2 or adf.shape[1]!=4 or ldf.shape[1]!=2:
            raise s1.Blocked('SLEEPACCEL_SOURCE_SCHEMA_INCOMPATIBLE: '+pid)
        h=hrdf.apply(pd.to_numeric,errors='coerce').dropna().to_numpy(dtype=float)
        a=adf.apply(pd.to_numeric,errors='coerce').dropna().to_numpy(dtype=float)
        l=ldf.apply(pd.to_numeric,errors='coerce').dropna().to_numpy(dtype=float)
        if len(h)==0 or len(a)==0 or len(l)==0:raise s1.Blocked('SLEEPACCEL_EMPTY_SOURCE: '+pid)
        # P2 watch-only start/end: the reference-label clock cannot anchor the
        # primary window or the feature grid. Labels only define sensitivity.
        t0=float(min(h[:,0].min(),a[:,0].min()))
        end=float(max(h[:,0].max(),a[:,0].max())+30)
        n=int(np.ceil((end-t0)/30))
        if n<1 or n>4000:raise s1.Blocked('SLEEPACCEL_EPOCH_GRID_OUT_OF_RANGE')
        count_h=np.bincount(np.clip(((h[:,0]-t0)//30).astype(int),0,n-1),minlength=n)
        count_a=np.bincount(np.clip(((a[:,0]-t0)//30).astype(int),0,n-1),minlength=n)
        first=np.flatnonzero((count_h>0)&(count_a>0))
        if not len(first):continue
        joined_start=t0+30*int(first[0])
        search_end=min(joined_start+57600,end)
        # Same 5-second raw rolling-median procedure for the whitespace source.
        angle,present=raw_xyz_to_5s(accel,joined_start,search_end,separator=r'\s+')
        w=classify_window(angle,present,pid,1)
        if w['no_window']:continue
        main_start=joined_start+5*w['start_bin'];main_end=joined_start+5*w['end_bin']
        # Inference feature aggregation. No external label value enters predictors.
        idx_h=np.floor((h[:,0]-t0)/30).astype(int);idx_a=np.floor((a[:,0]-t0)/30).astype(int)
        hr_median=np.full(n,np.nan);hr_mad=np.full(n,np.nan);am=np.full(n,np.nan);asd=np.full(n,np.nan)
        for j in np.unique(idx_h[(idx_h>=0)&(idx_h<n)]):
            sample=h[idx_h==j,1];hr_median[j]=np.median(sample);hr_mad[j]=np.median(np.abs(sample-hr_median[j]))
        norm=np.linalg.norm(a[:,1:4],axis=1)
        for j in np.unique(idx_a[(idx_a>=0)&(idx_a<n)]):
            sample=norm[idx_a==j];am[j]=np.mean(sample);asd[j]=np.std(sample)
        src=dict(hr_count=count_h,accel_count=count_a,hr_median=hr_median,hr_mad=hr_mad,
                 accel_norm_mean=am,accel_norm_sd=asd)
        features=rolling_features(src,int(config['models']['feature_window_epochs']))
        features['participant_id']=pid;features['night_key']=pid+'|1';features['epoch_utc']=t0+30*np.arange(n)
        for variant,start,stop in [('watch_primary',main_start,main_end),
                                   ('label_sensitivity',float(np.min(l[:,0])),float(np.max(l[:,0])+30))]:
            part=features[(features.epoch_utc>=start)&(features.epoch_utc+30<=stop)].copy()
            if part.empty:continue
            yp,prob=predict_only(part,chosen,fitted,tuned['params'])
            packet=part[['participant_id','night_key','epoch_utc']].copy()
            packet['window_variant']=variant;packet['predicted_sleep']=yp;packet['probability_sleep']=prob
            path=sealed/f'pred_{chosen}_sleepaccel_{pid}_{variant}.parquet'
            digest=atomic_seal(packet,path)
            results.append(dict(model=chosen,participant_id=pid,window_variant=variant,
                                path=path.relative_to(out).as_posix(),sha256=digest,rows=len(packet)))
    if not results:raise s1.Blocked('SLEEPACCEL_NO_SEALABLE_SESSIONS')
    s1.write_csv(out/'sleepaccel_sealed_manifest.csv',list(results[0]),results)
    return chosen,len(results)


def director_handoff(project:Path,report:dict,issue:str):
    file=project/'reports'/'NCHU_5090_A02-T02-A2_DIRECTOR_HANDOFF.md'
    body=f'''DIRECTOR HANDOFF | {TASK} (A1 rev 2 + A2) | DECISION REQUIRED
Project root: {project}
Director, review these local outputs:
- reports/NCHU_5090_A02-T02_EXECUTOR_REPORT.md
- outputs/T02/hdcza_parameter_verification.md
- outputs/T02/epoch_build_manifest.csv
- outputs/T02/windows_bidsleep.csv (only if generated)
- logs/NCHU_5090_A02-T02-A1_*.log
Protocol: plan/PROTOCOL_A02_v1.3.md (SHA256 {s1.PROTOCOL_HASH})
Observed status: PARTIAL
Observed counts/hashes: {json.dumps(report,sort_keys=True)}
Frozen files: pre/post hash controls required; see log.
Unresolved decision: {issue}
Executor actions blocked: downstream operations dependent on the stated decision.
Please issue an explicit amendment; do not change the frozen protocol in this task.
'''
    if REJECTED.search(body):raise s1.Failed('HANDOFF_BLINDING_TOKEN_FAILURE')
    s1.atomic_write(file,body)
    return file


def write_report(project:Path,report:dict,status:str,issue:str=''):
    out=project/'reports'/f'NCHU_5090_A02-T02_EXECUTOR_REPORT.md'
    doc=[f'EXECUTOR REPORT | {TASK} (A1 rev 2 + A2)',
         'COMMAND_RUN: run_t02_a3.sh',
         'TECHNICAL_STATUS: '+status,
         'LOCKED_ITEMS_UNCHANGED: see pre/post hash checks in run log',
         'VALIDATION: '+json.dumps(report,sort_keys=True),
         'OPEN_ITEMS: '+(issue or 'NONE'),
         'NEXT_ACTION: Director review of report and logs before any change in gate',
         'NO_OUTER_SCORING=YES',
         'SEALED_DATA_NOT_REOPENED=YES']
    text='\n'.join(doc)+'\n'
    if REJECTED.search(text):raise s1.Failed('REPORT_BLINDING_TOKEN_FAILURE')
    s1.atomic_write(out,text)
    return out


def run(project:Path,shared:Path):
    config=read_config(project)
    if s1.check_protocol(project)!=config['protocol_sha256']:
        raise s1.Blocked('T1_PROTOCOL_MISMATCH')
    locked=s1.locked_snapshot(project,shared)
    report={'protocol_sha256':config['protocol_sha256']}
    # P0 + P1 verified via previous implementation. Reuse valid caches only.
    manifest=s1.stage1(project,shared)
    report['p1_epoch_manifest_hash']=manifest
    expected_p1='ea8cc5fc28ac11be97ffed2494147534168cae5bc80d7594ce2387d21fa9d601'
    if manifest!=expected_p1:
        write_report(project,report,'PARTIAL','P1_MANIFEST_HASH_NOT_ACCEPTED')
        director_handoff(project,report,'P1 epoch manifest differs from the accepted 253-night hash. Stop before E1 or P2.')
        raise s1.Blocked('DIRECTOR_HANDOFF: P1_MANIFEST_HASH_CHANGED')
    print('T02_A2_P1_ACCEPTED_MANIFEST=PASS',flush=True)
    rows,mapping=s1.check_t01(project)
    require_u9_evidence(project)
    report['u9_preflight']='PASS'
    axis_ok,axis_note,axis_path=check_axis_evidence(shared)
    verification_doc(project,axis_ok,axis_note,axis_path)
    if not axis_ok:
        write_report(project,report,'PARTIAL','P2_BIDSLEEP_XYZ_G_SOURCE_UNVERIFIED')
        director_handoff(project,report,'Manufacturer reference accepted but BIDSleep README does not establish the raw motion xyz(g) source schema.')
        raise s1.Blocked('DIRECTOR_HANDOFF: BIDSLEEP_XYZ_G_NOT_GROUNDED')
    e1=axis_e1.collect_all(project,shared,rows)
    report['e1_nights_total']=e1['nights_total']
    report['e1_nights_pass']=e1['nights_pass']
    report['e1_raw_magnitude_manifest_sha256']=e1['e1_manifest_sha256']
    verification_doc(project,axis_ok,axis_note,axis_path,e1=e1)
    print('T02_A2_E1_STATUS='+('PASS' if e1['pass_gate'] else 'FAIL')+' '+json.dumps(e1,sort_keys=True),flush=True)
    if not e1['pass_gate']:
        write_report(project,report,'PARTIAL','E1_RAW_GRAVITY_NORM_GATE_FAILED')
        director_handoff(project,report,'E1 did not meet the 95-percent night-level raw acceleration median magnitude criterion. Do not run P2.')
        raise s1.Blocked('DIRECTOR_HANDOFF: E1_GRAVITY_CHECK_NOT_PASSED')
    # A3 is strictly read-only with respect to accepted P2 watch-only windows.
    # The Director supplied a partial SHA fingerprint and verified that the P2
    # values are frozen; never regenerate or rewrite these windows.
    windows,accepted_p2_hash=qc_v2.load_windows(project/'outputs'/'T02'/'windows_bidsleep.csv')
    report['p2_windows_hash']=accepted_p2_hash
    with (project/'outputs'/'T02'/'motion_timestamp_audit.csv').open(newline='',encoding='utf-8') as f:
        order_audit=list(csv.DictReader(f))
    report['motion_timestamp_audit_nights']=len(order_audit)
    report['motion_timestamp_reindexed_nights']=sum(r['chronological_reindex_applied']=='True' for r in order_audit)
    report['motion_timestamp_audit_sha256']=s1.sha256(project/'outputs'/'T02'/'motion_timestamp_audit.csv')
    qc_records,qc_path,qc_reused=qc_v2.collect(project,shared,windows,accepted_p2_hash,rows)
    if s1.sha256(project/'outputs'/'T02'/'windows_bidsleep.csv')!=accepted_p2_hash:
        raise s1.Failed('A3_WINDOWS_HASH_CHANGED_DURING_QC')
    qc,issues,cohort4,cohort5=qc_v2.aggregate(qc_records)
    report.update(qc)
    report['p2_qc_v2_sha256']=s1.sha256(qc_path)
    approved_note='''

## A3 Director QC decisions (PRE_OUTCOME, 2026-11-20)

- Low- and high-side threshold-clamp frequencies are report-only diagnostics after the verified E1 raw-gravity check. HDCZA threshold bounds remain [0.13, 0.50].
- Near-full window coverage is report-only for bounded watch recordings.
- `window_qc_v2.csv` reports valid real acceleration support and long gaps, not the nominal 16-hour search duration.
- Primary windows were not modified. A3 reclassifies raw signals only to verify each saved window and derive raw thresholds.
- Active handoff criteria: flagged window fraction >0.10; cohort with at least 4 eligible expert nights after window exclusions below 25; real valid support below 3 hours for >0.10 of eligible nights.
- Comparator Song: NOT_RUN: no approved local adapter verified.
- Method/Discussion note for Director: in bounded watch recordings, HDCZA windows may cover most of the on-body recorded interval; recording boundaries are not derived from EEG labels.
'''
    verification_path=project/'outputs'/'T02'/'hdcza_parameter_verification.md'
    current_note=verification_path.read_text(encoding='utf8')
    s1.atomic_write(verification_path,current_note.rstrip()+approved_note+'\n')
    report['p2_qc_cached_nights']=qc_reused
    report['director_clamp_low_decision']='REPORT_ONLY_PER_A3'
    report['director_near_full_decision']='REPORT_ONLY_PER_A3'
    print('T02_A3_WINDOW_QC='+json.dumps(qc,sort_keys=True),flush=True)
    # Only geometry of the watch-only primary window is reported; no outcomes.
    lengths=[float(r['window_hours']) for r in windows if not int(r['no_window']) and r['window_hours']!='']
    if lengths:
        import numpy as np
        report.update(window_hours_min=float(min(lengths)),
                      window_hours_median=float(np.median(lengths)),
                      window_hours_max=float(max(lengths)))
    primary=[r for r in windows if (r['participant_id'] in cohort4 and
             r['valid_expert']=='YES' and not int(r['no_window']) and not int(r['window_overlap']))]
    sensitivity=[r for r in windows if (r['valid_dreem']=='YES' and r['sensitivity_start_utc']
                 and not int(r['no_window']) and not int(r['window_overlap']))]
    report.update(main_nights=len(primary),main_participants=len(cohort4),
                  main_ge5_participants=len(cohort5),
                  sensitivity_nights=len(sensitivity),
                  sensitivity_participants=len({r['participant_id'] for r in sensitivity}))
    if issues:
        write_report(project,report,'PARTIAL',';'.join(issues))
        director_handoff(project,report,';'.join(issues))
        raise s1.Blocked('DIRECTOR_HANDOFF: WINDOW_QC_V2: '+';'.join(issues))
    try:config=protocol_locked_model_config(project,config)
    except s1.Blocked as error:
        write_report(project,report,'PARTIAL',str(error))
        director_handoff(project,report,str(error))
        raise
    assignments,splitfile=make_folds(project,windows,config,cohort4)
    report['p3_split_sha256']=s1.sha256(splitfile)
    training=collect_bidsleep_training(project,windows,config,cohort4)
    inner,seals=fit_and_seal(project,training,windows,assignments,config)
    report['sealed_files']=len(seals)
    report['sealed_manifest_hash']=s1.sha256(project/'outputs'/'T02'/'sealed_manifest.csv')
    model,external_files=do_sleepaccel(project,shared,training,inner,config)
    report['external_sealed_files']=external_files
    report['external_sealed_manifest_hash']=s1.sha256(project/'outputs'/'T02'/'sleepaccel_sealed_manifest.csv')
    if s1.locked_snapshot(project,shared)!=locked:raise s1.Failed('FROZEN_FILE_HASH_CHANGED')
    write_report(project,report,'PASS')
    print('TASK_RUN_COMPLETE '+json.dumps(report,sort_keys=True),flush=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=['run','preflight','failure-test'])
    ap.add_argument('--project',required=True,type=Path)
    ap.add_argument('--shared',required=True,type=Path)
    a=ap.parse_args()
    try:
        if a.command=='failure-test':
            try:s1.check_protocol(a.project/'nonexistent_protocol_test')
            except s1.Blocked:
                print('T9_PROTOCOL_BAD_HASH_BLOCKED=PASS');return 0
            raise s1.Failed('T9_FAILURE_PATH_INACTIVE')
        s1.check_environment();s1.check_protocol(a.project)
        if a.command=='preflight':
            s1.check_t01(a.project)
            print('T02_A1_PREFLIGHT_PASS');return 0
        run(a.project,a.shared)
        return 0
    except s1.Blocked as e:
        print('TASK_BLOCKED: '+str(e),flush=True)
        return 30
    except (s1.Failed,ValueError,KeyError) as e:
        print('TASK_FAIL: '+str(e),flush=True)
        return 40

if __name__=='__main__':sys.exit(main())
