"""Verified input -> 30 s epoch cache. Stops before HDCZA methodological discrepancy.

Read only source recordings. No window scoring or model fitting occurs here.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys

PROTOCOL_HASH = '5d263d3fa9155acd728836eb2b8226e129b6785faee95a2c8f52c440d6ba9dc1'
DATASET = 'BIDSleep_v1.0.1'
REQUIRED_T01 = ('night_manifest_bidsleep.csv', 'label_mapping_bidsleep.csv', 'label_mapping_sleepaccel.csv')
REQUIRED_PINS = {'numpy':'2.2.6','pandas':'2.2.3','scipy':'1.15.3','tzdata':'2025.2','scikit-learn':'1.6.1'}
BANNED = re.compile(r'TST|efficiency|WASO|MAE|ICC|bias|Bland', re.I)

class Blocked(Exception):
    pass
class Failed(Exception):
    pass

def sha256(path:Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(8*1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()

def safe_rel(s:str)->str:
    s = s.replace('\\','/')
    while s.startswith('./'):
        s=s[2:]
    if (not s or s.startswith('/') or ':' in s or '\x00' in s
        or any(p in ('','.','..') for p in s.split('/'))):
        raise Failed('BAD_CHECKSUM_RELATIVE_PATH')
    return s

def checksum_table(path:Path):
    if not path.is_file():
        raise Blocked('MISSING_SHA256SUMS: '+str(path))
    entries={}
    for lineno,line in enumerate(path.read_text(encoding='utf-8-sig').splitlines(),1):
        if not line.strip(): continue
        m = re.fullmatch(r'([a-fA-F0-9]{64})\s+\*?(.*)',line.strip())
        if not m:raise Failed(f'MALFORMED_SHA256SUMS_LINE={lineno}')
        rel=safe_rel(m.group(2))
        if rel.casefold() in (x.casefold() for x in entries):
            raise Failed('DUPLICATE_SHA256SUMS_PATH')
        entries[rel]=m.group(1).lower()
    if not entries:raise Failed('EMPTY_SHA256SUMS')
    return entries

def parse_time(s:str)->float:
    try:
        d=dt.datetime.fromisoformat(s.strip().replace('Z','+00:00'))
        if d.tzinfo is None:
            raise ValueError('No timezone')
        return d.timestamp()
    except ValueError as e:
        raise Blocked('UNRESOLVED_T01_UTC_TIMESTAMP') from e

def check_protocol(project:Path):
    target=project/'plan'/'PROTOCOL_A02_v1.3.md'
    if not target.is_file():raise Blocked('LOCKED_PROTOCOL_NOT_FOUND')
    actual=sha256(target)
    if actual!=PROTOCOL_HASH:
        raise Blocked('PROTOCOL_SHA256_MISMATCH observed='+actual+' expected='+PROTOCOL_HASH)
    return actual

def check_t01(project:Path):
    folder=project/'outputs'/'T01'
    for filename in REQUIRED_T01:
        if not (folder/filename).is_file():
            raise Blocked('ACCEPTED_T01_INPUT_MISSING: '+filename)
    with (folder/'night_manifest_bidsleep.csv').open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        req={'participant_id','night_index','source_night_folder','labels_start_utc','valid_expert','valid_dreem','night_order_status'}
        if not req.issubset(reader.fieldnames or []):
            raise Blocked('T01_MANIFEST_SCHEMA_NOT_MATCHED')
        rows=list(reader)
    if len(rows)!=253 or len({r['participant_id'] for r in rows})!=47:
        raise Blocked('T01_ACCEPTED_COUNTS_MISMATCH')
    for r in rows:
        if r['night_order_status']!='CHRONOLOGICAL_UTC':
            raise Blocked('T01_NIGHT_ORDER_UNRESOLVED')
        parse_time(r['labels_start_utc'])
    if len({(r['participant_id'],r['night_index']) for r in rows})!=len(rows):
        raise Failed('T01_DUPLICATE_NIGHT_KEY')
    with (folder/'label_mapping_bidsleep.csv').open(newline='',encoding='utf-8-sig') as f:
        reader=csv.DictReader(f)
        if not {'raw_code','mapped_category','label_source'}.issubset(reader.fieldnames or []):
            raise Blocked('T01_MAPPING_COLUMNS_MISSING')
        mapped=list(reader)
    lookup={}
    for row in mapped:
        k=(row['label_source'],row['raw_code'])
        if k in lookup and row['mapped_category']!=lookup[k]:
            raise Failed('CONFLICTING_T01_LABEL_MAPPING')
        lookup[k]=row['mapped_category']
    for source in ('expert_label','dreem_label'):
        if not any(k[0]==source for k in lookup):
            raise Blocked('T01_MAPPING_SOURCE_MISSING: '+source)
    return rows,lookup

def get_raw_files(shared:Path, rows:list):
    base=shared/'raw'/DATASET/'extracted'
    sums=checksum_table(shared/'raw'/DATASET/'SHA256SUMS.txt')
    mapping={}
    for r in rows:
        pid=r['participant_id'];folder=r['source_night_folder']
        if not re.fullmatch(r'Bidslab\d+',pid,re.I) or not re.fullmatch(r'\d+',folder):
            raise Failed('UNSAFE_T01_SOURCE_NIGHT')
        for name in ('hr.csv','motion.csv','labels.mat'):
            rel=f'{pid}/{folder}/{name}'
            if rel not in sums:
                raise Blocked('SOURCE_NOT_IN_SHA256SUMS: '+rel)
            p=base/rel
            if not p.is_file() or p.is_symlink():
                raise Blocked('VERIFIED_EXTRACTED_SOURCE_MISSING: '+rel)
            mapping[rel]=(p,sums[rel])
    if len(mapping)!=len(rows)*3:
        raise Failed('DUPLICATE_SOURCE_OR_NIGHT')
    return mapping

def check_environment():
    import importlib.metadata as meta
    if sys.version_info[:2] != (3,11):
        raise Blocked('T02_REQUIRES_PYTHON_3_11')
    for name,expected in REQUIRED_PINS.items():
        try:version=meta.version(name)
        except meta.PackageNotFoundError:raise Blocked('PACKAGE_MISSING: '+name)
        if version!=expected:
            raise Blocked(f'PACKAGE_VERSION_MISMATCH: {name} observed={version} expected={expected}')

def map_labels(labels, mapping, source):
    import numpy as np
    out=np.full(len(labels),-1,dtype=np.int8)
    for i,x in enumerate(labels):
        if not np.isfinite(x):code='NaN'
        elif float(x).is_integer():code=str(int(x))
        else:code=str(x)
        category=mapping.get((source,code))
        if category is None:raise Blocked('LABEL_CODE_NOT_IN_T01_MAPPING: '+source+'/'+code)
        if category=='Wake':out[i]=0
        elif category.startswith('Sleep('):out[i]=1
        elif category in ('Unknown','SignalLoss','OutOfRange'):out[i]=-1
        else:raise Blocked('UNRECOGNIZED_MAPPING_CATEGORY')
    return out

def aggregate_hr(path:Path, start:float,n:int):
    import numpy as np
    import pandas as pd
    grouped=[[] for _ in range(n)]
    count=np.zeros(n,dtype=np.int32)
    with path.open('r',encoding='utf-8-sig') as f:
        chunks=pd.read_csv(f,header=None,chunksize=100000)
        for df in chunks:
            if df.shape[1]!=2:raise Failed('HR_COLUMN_COUNT_INVALID')
            a=df.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=np.float64)
            good=np.isfinite(a).all(axis=1)
            ix=np.zeros(a.shape[0],dtype=np.int64)
            ix[good]=np.floor((a[good,0]-start)/30.).astype(np.int64)
            good &= (ix>=0)&(ix<n)
            for i,v in zip(ix[good],a[good,1]):grouped[int(i)].append(float(v))
    median=np.full(n,np.nan);mad=np.full(n,np.nan)
    for i,v in enumerate(grouped):
        if not v:continue
        x=np.asarray(v,dtype=np.float64)
        median[i]=np.median(x);mad[i]=np.median(np.abs(x-median[i]))
        count[i]=len(x)
    return count,median,mad

def aggregate_accel(path:Path,start:float,n:int):
    import numpy as np
    import pandas as pd
    count=np.zeros(n,dtype=np.int64)
    sum_xyz=np.zeros((n,3),dtype=np.float64)
    sum_norm=np.zeros(n,dtype=np.float64)
    sum_norm2=np.zeros(n,dtype=np.float64)
    with path.open('r',encoding='utf-8-sig') as f:
        chunks=pd.read_csv(f,header=None,chunksize=160000)
        for df in chunks:
            if df.shape[1]!=4:raise Failed('MOTION_COLUMN_COUNT_INVALID')
            a=df.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=np.float64)
            good=np.isfinite(a).all(axis=1)
            ix=np.zeros(a.shape[0],dtype=np.int64)
            ix[good]=np.floor((a[good,0]-start)/30.).astype(np.int64)
            good &= (ix>=0)&(ix<n)
            if not good.any():continue
            ix=ix[good];xyz=a[good,1:4]
            count+=np.bincount(ix,minlength=n)
            for j in range(3):sum_xyz[:,j]+=np.bincount(ix,weights=xyz[:,j],minlength=n)
            norm=np.linalg.norm(xyz,axis=1)
            sum_norm+=np.bincount(ix,weights=norm,minlength=n)
            sum_norm2+=np.bincount(ix,weights=norm*norm,minlength=n)
    denom=np.where(count>0,count,1)
    xyz_mean=sum_xyz/denom[:,None]
    norm_mean=sum_norm/denom
    norm_std=np.sqrt(np.maximum(0,sum_norm2/denom-norm_mean**2))
    xyz_mean[count==0]=np.nan;norm_mean[count==0]=np.nan;norm_std[count==0]=np.nan
    return count,xyz_mean,norm_mean,norm_std

def prepare_night(r,files,mapping,cache_root):
    import numpy as np
    from scipy.io import loadmat
    pid=r['participant_id'];night=r['source_night_folder']
    stem=f'{pid}_night{int(r["night_index"]):02d}'
    record=cache_root/(stem+'.npz')
    metadata=cache_root/(stem+'.integrity.json')
    rel=f'{pid}/{night}/'
    inputs={name:files[rel+name][1] for name in ('hr.csv','motion.csv','labels.mat')}
    if record.is_file() and metadata.is_file():
        try:
            old=json.loads(metadata.read_text(encoding='utf-8'))
            if old.get('input_hashes')==inputs and old.get('cache_sha256')==sha256(record):
                return stem,record,sha256(record),True
        except (json.JSONDecodeError,ValueError,OSError):pass
    labelmat=loadmat(files[rel+'labels.mat'][0])
    if any(s not in labelmat for s in ('expert_label','dreem_label','recStart')):
        raise Blocked('BIDSLEEP_LABEL_SCHEMA_MISSING: '+stem)
    e=np.asarray(labelmat['expert_label']).ravel();d=np.asarray(labelmat['dreem_label']).ravel()
    n=max(len(e),len(d))
    if n<=0 or n>100000:raise Failed('EPOCH_COUNT_OUT_OF_BOUNDS: '+stem)
    start=parse_time(r['labels_start_utc'])
    experts=np.full(n,-1,dtype=np.int8);dreems=np.full(n,-1,dtype=np.int8)
    experts[:len(e)]=map_labels(np.asarray(e,dtype=float),mapping,'expert_label')
    dreems[:len(d)]=map_labels(np.asarray(d,dtype=float),mapping,'dreem_label')
    hr_count,hr_median,hr_mad=aggregate_hr(files[rel+'hr.csv'][0],start,n)
    acc_count,acc_xyz,acc_norm,acc_norm_sd=aggregate_accel(files[rel+'motion.csv'][0],start,n)
    cache_root.mkdir(parents=True,exist_ok=True)
    tmp=record.with_suffix('.npz.partial')
    with tmp.open('wb') as f:
        np.savez_compressed(f,epoch_start_utc=start+30*np.arange(n,dtype=np.float64),
            expert_label=experts,dreem_label=dreems,hr_count=hr_count,
            hr_median=hr_median,hr_mad=hr_mad,accel_count=acc_count,
            accel_xyz_mean=acc_xyz,accel_norm_mean=acc_norm,
            accel_norm_sd=acc_norm_sd)
    os.replace(tmp,record)
    checksum=sha256(record)
    doc={'input_hashes':inputs,'cache_sha256':checksum,'epoch_seconds':30,
         'schema_version':'T02_P1_CACHE_v1', 'source_night':night}
    atomic_write(metadata,json.dumps(doc,sort_keys=True)+'\n')
    return stem,record,checksum,False

def atomic_write(path:Path,s:str):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.t02_pending')
    tmp.write_text(s,encoding='utf-8')
    os.replace(tmp,path)

def write_csv(path,heads,records):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.t02_pending')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=heads,lineterminator='\n')
        w.writeheader();w.writerows(records)
    os.replace(tmp,path)

def locked_snapshot(project:Path,shared:Path):
    paths=list((project/'plan').rglob('*')) + list((project/'outputs'/'T01').rglob('*'))
    paths += [project/'PROJECT_STATE.md',project/'logs'/'DEVIATION_LOG.md']
    paths += list((shared/'checksums').glob('*.sha256'))
    paths += list((shared/'raw').glob('*/SHA256SUMS.txt'))
    return {str(p):sha256(p) for p in sorted(set(paths)) if p.is_file()}

def stage1(project:Path,shared:Path):
    check_environment()
    verified=check_protocol(project)
    locked_before=locked_snapshot(project,shared)
    rows,mapping=check_t01(project)
    files=get_raw_files(shared,rows)
    output=project/'outputs'/'T02';cache=output/'cache'
    print('T02_PROTOCOL_SHA256=PASS '+verified,flush=True)
    print(f'T02_T01_INPUTS=PASS nights={len(rows)} raw_sources={len(files)}',flush=True)
    # Per-file P0 provenance checkpoint: matches stored hash AND immutable
    # observed size/mtime to avoid repeatedly reading validated large inputs.
    checkpoint=output/'p0_verified_sources_a1.json'
    verified={}
    if checkpoint.exists():
        try:verified=json.loads(checkpoint.read_text(encoding='utf8'))
        except (ValueError,OSError):raise Blocked('P0_CHECKPOINT_CORRUPT_NO_RESET')
    count_reused=0
    for i,(rel,(path,want)) in enumerate(sorted(files.items()),1):
        if path.is_symlink() or any(p.is_symlink() for p in path.parents if p!=path.anchor):
            raise Failed('SOURCE_SYMLINK: '+rel)
        st=path.stat()
        record=verified.get(rel,{})
        if (record.get('sha256')==want and record.get('size')==st.st_size
            and record.get('mtime_ns')==st.st_mtime_ns):
            count_reused+=1
        else:
            got=sha256(path)
            if got!=want:raise Failed('SOURCE_SHA256_MISMATCH: '+rel)
            verified[rel]={'sha256':got,'size':st.st_size,'mtime_ns':st.st_mtime_ns}
        if i%10==0 or i==len(files):
            atomic_write(checkpoint,json.dumps(verified,sort_keys=True,separators=(',',':'))+'\n')
            print(f'T02_P0_VERIFIED_READ_SOURCES={i}/{len(files)} reused={count_reused}',flush=True)
    out=[];reused=0
    for j,r in enumerate(sorted(rows,key=lambda x:(x['participant_id'],int(x['night_index']))),1):
        stem,path,h,skip=prepare_night(r,files,mapping,cache)
        reused+=int(skip)
        out.append(dict(participant_id=r['participant_id'],night_index=r['night_index'],
                        cache_file=path.name,cache_sha256=h,source_folder=r['source_night_folder'],
                        time_basis='T01_RESOLVED_UTC',cache_version='T02_P1_CACHE_v1'))
        if j%10==0 or j==len(rows):print(f'T02_P1_PROGRESS={j}/{len(rows)} reused={reused}',flush=True)
    write_csv(output/'epoch_build_manifest.csv',list(out[0]),out)
    manifest_hash=sha256(output/'epoch_build_manifest.csv')
    if locked_snapshot(project,shared)!=locked_before:
        raise Failed('FROZEN_FILE_HASH_CHANGED_DURING_RUN')
    print(f'T02_P1_COMPLETE units={len(out)} reused={reused} manifest_sha256={manifest_hash}',flush=True)
    print('LOCKED_ITEMS_UNCHANGED=YES',flush=True)
    return manifest_hash

def hdcza_report(project:Path):
    """Mandatory safety gate before windows, outer folds, training or prediction."""
    report='''# HDCZA parameter verification | NCHU_5090_A02-T02

Source: van Hees et al. (2018), *Scientific Reports*, 8:12975.
DOI: https://doi.org/10.1038/s41598-018-31266-z
Publisher source: https://www.nature.com/articles/s41598-018-31266-z
Location: Methods > Accelerometer data preparation > Heuristic algorithm to detect the SPT-window, Steps 1–9.

| Parameter | Original Methods | Director order T02 | Status |
|---|---|---|---|
| z-angle sampling | 5 s | 5 s | MATCH |
| rolling median absolute angle change | 5 min | 5 min | MATCH |
| distribution percentile | 10th percentile | 10th percentile | MATCH |
| multiplier | 15 | 15 | MATCH |
| distribution interval | noon-to-noon day | night search starting first joint HR/motion sample, up to 16 h | DIFFERENT |
| retained inactivity block | strictly longer than 30 min | at least 30 min | DIFFERENT_BOUNDARY |
| joined gap | strictly shorter than 60 min | at most 60 min | DIFFERENT_BOUNDARY |
| selected window | longest merged block | longest merged block | MATCH |

The paper's PSG-only evaluation also describes simulated boundary activity and constrained thresholds. These steps are not specified by Director T02.

**Decision required:** Confirm whether to implement the original HDCZA reference with its original interval/boundaries, or the predeclared Protocol D3 night-specific adaptation. No setting may be selected by Executor.

**Status:** P2_BLOCKED_HDCZA_METHOD_DISCREPANCY. All downstream operations dependent on watch-only windows are not executed.
'''
    target=project/'outputs'/'T02'/'hdcza_parameter_verification.md'
    atomic_write(target,report)
    return target

def final_report(project:Path,manifest_hash:str,source_count:int):
    output=project/'outputs'/'T02'; report=project/'reports'/'NCHU_5090_A02-T02_EXECUTOR_REPORT.md'
    p2=hdcza_report(project)
    body=f'''EXECUTOR REPORT | NCHU_5090_A02-T02
INPUT_FILES: Accepted T01 manifest and mappings; {source_count} verified BIDSleep extracted sources.
LOCKED_ITEMS_UNCHANGED: YES (pre/post hashes for all available locked metadata and T01 outputs; raw inputs verified against published checksums).
COMMAND_RUN: Bash run_t02.sh under package control.
ENVIRONMENT: Python 3.11 with pinned T02 requirements; actual versions verified by preflight.
FILES_CREATED: outputs/T02/cache/ (local only), outputs/T02/epoch_build_manifest.csv, outputs/T02/hdcza_parameter_verification.md.
VALIDATION: protocol hash PASS; extracted-source hash PASS for all {source_count}; epoch manifest SHA-256 {manifest_hash}.
UNITS: BIDSleep epoch caches prepared for accepted T01 night manifest; see epoch_build_manifest.csv.
METRICS: None; pre-window stage only.
ERRORS: Original-source HDCZA interval and strict comparison boundaries differ from Director order.
TECHNICAL_STATUS: PARTIAL
OPEN_ITEMS: Director approval for HDCZA implementation details. See {p2.name}.
NEXT_ACTION: Director review and explicit amendment/instruction; no model selection or sealed outputs were generated.
'''
    if BANNED.search(body) or BANNED.search(p2.read_text(encoding='utf-8')):
        raise Failed('T6_FORBIDDEN_REPORT_CONTENT')
    atomic_write(report,body)
    return report

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=['preflight','run','failure-test'])
    ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--shared',type=Path,required=True)
    args=ap.parse_args()
    project=args.project.resolve(strict=True);shared=args.shared.resolve(strict=True)
    try:
        if args.command=='failure-test':
            try:
                check_protocol(project/'missing_dummy_dir')
            except Blocked:
                print('T9_PROTOCOL_FAILURE_PATH=PASS')
                return 0
            raise Failed('T9_FAILURE_TEST_DID_NOT_BLOCK')
        check_environment()
        check_protocol(project)
        check_t01(project)
        if args.command=='preflight':
            get_raw_files(shared,check_t01(project)[0])
            print('T02_PREFLIGHT=PASS')
            return 0
        h=stage1(project,shared)
        report=final_report(project,h,3*253)
        print('T02_HDCZA_SOURCE_COMPARISON=DIFFERENT',flush=True)
        print('DIRECTOR_HANDOFF_REQUIRED=YES',flush=True)
        print('REPORT_PATH='+str(report),flush=True)
        raise Blocked('P2_HDCZA_METHOD_DISCREPANCY')
    except Blocked as exc:
        print('TASK_BLOCKED: '+str(exc),flush=True)
        return 30
    except Failed as exc:
        print('TASK_FAIL: '+str(exc),flush=True)
        return 40

if __name__=='__main__':sys.exit(main())
