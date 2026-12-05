"""A02-T02-A3: label-blind, post-hoc geometry QC for *existing* HDCZA windows.

Only computes diagnostics. Never edits windows_bidsleep.csv, source data, or sealed
predictions. The numerical classifier is reused unchanged to audit provenance.
"""
from __future__ import annotations
import csv
import hashlib
import json
import math
from pathlib import Path
from collections import Counter
import numpy as np
from . import stage1 as s1
from .hdcza import raw_xyz_to_5s, classify_window, _iter_motion_chunks, no_long_gap_in_p10

EXPECTED_WINDOWS_PREFIX='dd60beb1'
EXPECTED_WINDOWS_SUFFIX='063c'
QC_VERSION='A02_T02_A3_QC_v2'
HEADERS=['participant_id','night_index','valid_expert','valid_dreem',
         'real_valid_hours','real_first_utc','real_last_utc',
         'window_hours','window_coverage','near_full',
         'start_at_data_edge','end_at_data_edge',
         'threshold_raw','threshold_used','threshold_flag',
         'no_window','window_overlap','invalid_gap_gt_5min_count',
         'invalid_gap_gt_5min_hours']


def load_windows(path:Path,expected_count=253,require_director_hash=True):
    if not path.is_file() or path.is_symlink():
        raise s1.Blocked('A3_LOCKED_WINDOWS_NOT_FOUND')
    digest=s1.sha256(path)
    if require_director_hash and not (digest.startswith(EXPECTED_WINDOWS_PREFIX)
                                  and digest.endswith(EXPECTED_WINDOWS_SUFFIX)):
        raise s1.Blocked('A3_DIRECTOR_WINDOWS_HASH_MISMATCH: '+digest)
    with path.open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        required={'participant_id','night_index','source_night_folder',
                  'window_start_utc','window_end_utc','window_hours',
                  'search_start_utc','search_end_utc','valid_expert','valid_dreem',
                  'no_window','window_overlap','threshold_flag',
                  'sensitivity_start_utc','sensitivity_end_utc'}
        # The A2 persisted window format intentionally does not contain source_night_folder.
        required.discard('source_night_folder')
        if not required.issubset(reader.fieldnames or []):
            raise s1.Blocked('A3_LOCKED_WINDOWS_SCHEMA_MISMATCH')
        rows=list(reader)
    if len(rows)!=expected_count or len({(r['participant_id'],r['night_index']) for r in rows})!=len(rows):
        raise s1.Blocked('A3_LOCKED_WINDOWS_KEY_OR_COUNT_INVALID')
    return rows,digest


def support_duration(available, step_s=5.0, gap_min_s=300.0):
    """First-to-last real recording support, excluding missing gaps >5 min.

    Short empty 5 s bins are included in the recording support, but are never
    used by the classifier, which separately masks all missing bins.
    """
    x=np.asarray(available,dtype=bool)
    ix=np.flatnonzero(x)
    if len(ix)==0:return dict(first_bin=None,last_bin=None,real_valid_hours=0.,
                               invalid_gap_gt_5min_count=0,invalid_gap_gt_5min_hours=0.)
    first=int(ix[0]);last=int(ix[-1]);bad=~x[first:last+1]
    gaps=no_long_gap_in_p10(~bad, gap_bins=int(gap_min_s/step_s))
    removed=sum((e-s) for s,e in gaps)
    retained=last-first+1-removed
    assert retained>=0
    return dict(first_bin=first,last_bin=last,
                real_valid_hours=retained*step_s/3600,
                invalid_gap_gt_5min_count=len(gaps),
                invalid_gap_gt_5min_hours=removed*step_s/3600)


def raw_first_last_valid(path:Path,start:float,end:float):
    first=math.inf;last=-math.inf
    for arr,_,_ in _iter_motion_chunks(path,',',180000):
        if len(arr)==0:continue
        t=arr[:,0]
        kept=t[(t>=start)&(t<end)]
        if len(kept):first=min(first,float(np.min(kept)));last=max(last,float(np.max(kept)))
    if not math.isfinite(first):return None,None
    return first,last


def verify_unchanged_window(old:dict,new:dict,t0:float):
    if bool(int(old['no_window']))!=bool(new['no_window']):
        raise s1.Blocked('A3_RECALCULATED_WINDOW_NO_WINDOW_DIFFERENCE')
    if old['threshold_flag']!=new['clamp']:
        raise s1.Blocked('A3_RECALCULATED_WINDOW_CLAMP_DIFFERENCE')
    if not new['no_window']:
        s=s1.parse_time(old['window_start_utc']);e=s1.parse_time(old['window_end_utc'])
        if abs(s-(t0+5*new['start_bin']))>0.002 or abs(e-(t0+5*new['end_bin']))>0.002:
            raise s1.Blocked('A3_RECALCULATED_WINDOW_BOUNDARY_DIFFERENCE')
    else:
        if old['window_start_utc'] or old['window_end_utc']:
            raise s1.Blocked('A3_NO_WINDOW_HAS_BOUNDS')
    return True


def qc_record(old:dict,real_support:dict,first:float|None,last:float|None,
              threshold_raw,threshold_used):
    no_window=bool(int(old['no_window']))
    h=real_support['real_valid_hours']
    wh=float(old['window_hours']) if not no_window else None
    cov=(wh/h if wh is not None and h>0 else None)
    ws=s1.parse_time(old['window_start_utc']) if not no_window else None
    we=s1.parse_time(old['window_end_utc']) if not no_window else None
    return dict(participant_id=old['participant_id'],night_index=int(old['night_index']),
                valid_expert=old['valid_expert'],valid_dreem=old['valid_dreem'],
                real_valid_hours=round(h,9),
                real_first_utc=_utc(first),
                real_last_utc=_utc(last),
                window_hours=round(wh,6) if wh is not None else '',
                window_coverage=round(cov,9) if cov is not None else '',
                near_full=int(cov is not None and cov>=.95),
                start_at_data_edge=int(ws is not None and first is not None and abs(ws-first)<=300),
                end_at_data_edge=int(we is not None and last is not None and abs(we-last)<=300),
                threshold_raw=round(float(threshold_raw),12) if threshold_raw is not None else '',
                threshold_used=round(float(threshold_used),12) if threshold_used is not None else '',
                threshold_flag=old['threshold_flag'],
                no_window=int(no_window),window_overlap=int(old['window_overlap']),
                invalid_gap_gt_5min_count=real_support['invalid_gap_gt_5min_count'],
                invalid_gap_gt_5min_hours=round(real_support['invalid_gap_gt_5min_hours'],9))


def _utc(value):
    if value is None:return ''
    import datetime as dt
    return dt.datetime.fromtimestamp(float(value),dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def compute_one(old,raw_path):
    if not old['search_start_utc']:
        # No synchronized HR+accel reference epoch => no valid time window.
        if not bool(int(old['no_window'])):raise s1.Blocked('A3_MISSING_T0_FOR_WINDOW')
        return qc_record(old,support_duration([]),None,None,None,None)
    t0=s1.parse_time(old['search_start_utc'])
    search_end=t0+57600
    angle,present=raw_xyz_to_5s(raw_path,t0,search_end)
    classified=classify_window(angle,present,old['participant_id'],int(old['night_index']))
    verify_unchanged_window(old,classified,t0)
    support=support_duration(present)
    first,last=raw_first_last_valid(raw_path,t0,search_end)
    return qc_record(old,support,first,last,classified['threshold_raw'],classified['threshold'])


def aggregate(rows):
    eligible=[r for r in rows if r['valid_expert']=='YES']
    n=len(eligible)
    if n==0:raise s1.Blocked('A3_NO_ELIGIBLE_NIGHTS')
    flag_count=sum(int(bool(int(r['no_window'])) or bool(int(r['window_overlap']))) for r in eligible)
    short=sum(float(r['real_valid_hours'])<3. for r in eligible)
    low=sum(r['threshold_flag']=='THRESHOLD_CLAMPED_LOW' for r in eligible)
    high=sum(r['threshold_flag']=='THRESHOLD_CLAMPED_HIGH' for r in eligible)
    near=sum(int(r['near_full']) for r in eligible)
    start=sum(int(r['start_at_data_edge']) for r in eligible)
    end=sum(int(r['end_at_data_edge']) for r in eligible)
    both=sum(int(r['start_at_data_edge']) and int(r['end_at_data_edge']) for r in eligible)
    counts=Counter(r['participant_id'] for r in eligible if not int(r['no_window']) and not int(r['window_overlap']))
    main4={pid for pid,c in counts.items() if c>=4}
    main5={pid for pid,c in counts.items() if c>=5}
    # The sensitivity cohort can be separately described without label-based window selection.
    dreem_counts=Counter(r['participant_id'] for r in rows if r['valid_dreem']=='YES'
                         and not int(r['no_window']) and not int(r['window_overlap']))
    def quantiles(field,source):
        vals=np.array([float(r[field]) for r in source if r[field] not in ('',None)],dtype=float)
        vals=vals[np.isfinite(vals)]
        return dict(n=int(len(vals)),**{f'p{k}':(float(np.percentile(vals,k)) if len(vals) else None)
                                           for k in (5,25,50,75,95)})
    report=dict(eligible_nights=n,all_nights=len(rows),window_flagged_eligible=flag_count,
                window_flagged_fraction=flag_count/n,real_valid_lt3h_eligible=short,
                real_valid_lt3h_fraction=short/n,
                clamped_low_eligible=low,clamped_high_eligible=high,
                clamped_low_all=sum(r['threshold_flag']=='THRESHOLD_CLAMPED_LOW' for r in rows),
                clamped_high_all=sum(r['threshold_flag']=='THRESHOLD_CLAMPED_HIGH' for r in rows),
                near_full_eligible=near,near_full_fraction=near/n,
                start_at_data_edge_eligible=start,end_at_data_edge_eligible=end,
                both_data_edges_eligible=both,
                cohort_ge4_participants=len(main4),cohort_ge5_participants=len(main5),
                cohort_ge4_eligible_nights=sum(counts[pid] for pid in main4),
                sensitivity_ge4_participants=sum(v>=4 for v in dreem_counts.values()),
                threshold_raw_percentiles_eligible=quantiles('threshold_raw',eligible),
                threshold_raw_percentiles_all=quantiles('threshold_raw',rows),
                window_coverage_percentiles_eligible=quantiles('window_coverage',eligible),
                window_coverage_percentiles_all=quantiles('window_coverage',rows),
                comparator_song='NOT_RUN: no approved local adapter verified')
    issues=[]
    if flag_count/n>.10:issues.append('WINDOW_FLAG_RATE_EXCEEDS_10_PERCENT')
    if len(main4)<25:issues.append('MAIN_COHORT_GE4_BELOW_25')
    if short/n>.10:issues.append('REAL_VALID_LT3H_RATE_EXCEEDS_10_PERCENT')
    return report,issues,main4,main5


def collect(project:Path,shared:Path,windows:list,windows_sha:str,night_rows:list):
    out=project/'outputs'/'T02';local=out/'cache'/'qc_v2';local.mkdir(parents=True,exist_ok=True)
    lookup={(r['participant_id'],str(int(r['night_index']))):r for r in night_rows}
    rawbase=shared/'raw'/'BIDSleep_v1.0.1'/'extracted'
    tracked=json.loads((out/'p0_verified_sources_a1.json').read_text(encoding='utf8'))
    module_sha=s1.sha256(Path(__file__))
    hdcza_sha=s1.sha256(Path(__file__).with_name('hdcza.py'))
    result=[];reused=0
    for i,row in enumerate(sorted(windows,key=lambda r:(r['participant_id'],int(r['night_index']))),1):
        pid=row['participant_id'];night=int(row['night_index']);key=(pid,str(night))
        if key not in lookup:raise s1.Blocked('A3_T01_NIGHT_NOT_FOUND')
        folder=lookup[key]['source_night_folder']
        path=rawbase/pid/folder/'motion.csv'
        rel=f'{pid}/{folder}/motion.csv'
        track=tracked.get(rel)
        if not track or not path.is_file() or path.is_symlink():raise s1.Blocked('A3_RAW_INPUT_UNVERIFIED: '+rel)
        stat=path.stat()
        if track['size']!=stat.st_size or track['mtime_ns']!=stat.st_mtime_ns:
            raise s1.Blocked('A3_RAW_INPUT_CHANGED_AFTER_P0: '+rel)
        token={'version':QC_VERSION,'windows_sha256':windows_sha,'module_sha256':module_sha,
               'hdcza_sha256':hdcza_sha,'night':[pid,str(night)],'raw_sha256':track['sha256'],
               'raw_size':stat.st_size,'raw_mtime_ns':stat.st_mtime_ns}
        cache=local/f'{pid}_night{night:02d}.json'
        rowout=None
        if cache.is_file():
            try:
                meta=json.loads(cache.read_text(encoding='utf8'))
                if meta.get('input')==token:
                    value=meta['result']
                    if set(value)==set(HEADERS):rowout=value;reused+=1
            except (ValueError,KeyError,TypeError):pass
        if rowout is None:
            rowout=compute_one(row,path)
            s1.atomic_write(cache,json.dumps({'input':token,'result':rowout},sort_keys=True,separators=(',',':'))+'\n')
        result.append(rowout)
        if i%10==0 or i==len(windows):print(f'T02_A3_QC_PROGRESS={i}/{len(windows)} reused={reused}',flush=True)
    s1.write_csv(out/'window_qc_v2.csv',HEADERS,result)
    return result,out/'window_qc_v2.csv',reused
