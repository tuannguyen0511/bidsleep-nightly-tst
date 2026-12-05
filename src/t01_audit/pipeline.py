"""NCHU_5090_A02 T01: non-outcome integrity/coverage audit.

P0 hash validation must complete for both datasets before P1-P5.
A timestamped sample counts for an epoch only when the entire sample row is finite.
No individual-level stage distribution or sleep endpoints are computed.
"""
from __future__ import annotations
import argparse
import collections
import csv
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import sys
import tempfile
import zipfile
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.io import loadmat

TASK = 'NCHU_5090_A02-T01'
DATASETS = {
    'BIDSleep_v1.0.1': {
        'zip': 'bidsleep-dataset-1.0.1.zip', 'bytes': 6354227911,
        'url': 'https://physionet.org/content/bidsleep-dataset/get-zip/1.0.1/'},
    'Sleep-Accel_v1.0.0': {
        'zip': 'sleep-accel-1.0.0.zip', 'bytes': 576850847,
        'url': 'https://physionet.org/content/sleep-accel/get-zip/1.0.0/'},
}
EPOCH = 30
VALID = set(range(5))
MANIFEST_COLUMNS = [
    'participant_id','night_index','source_night_folder','night_order_status',
    'hr_start_utc','hr_end_utc','accel_start_utc','accel_end_utc',
    'labels_start_utc','labels_end_expert_utc','labels_end_dreem_utc',
    'overlap_hours_expert','overlap_hours_dreem','epochs_30s_expert','epochs_30s_dreem',
    'pct_expert_label_valid','pct_dreem_label_valid',
    'pct_epochs_hr_and_accel_expert','pct_epochs_hr_and_accel_dreem',
    'reference_usable_hours_expert','reference_usable_hours_dreem',
    'valid_expert','valid_dreem','time_zone_flag','notes'
]
SLEEPACCEL_COLUMNS = [
    'participant_id','night_index','hr_file','motion_file','labels_file',
    'hr_samples','motion_samples','label_epochs_observed',
    'hr_start_relative_s','hr_end_relative_s','motion_start_relative_s',
    'motion_end_relative_s','labels_start_relative_s','labels_end_relative_s',
    'pct_epochs_hr','pct_epochs_motion','pct_epochs_both',
    'pct_epochs_label_present','time_basis','notes'
]
BANNED = re.compile(r'TST|efficiency|WASO|MAE|ICC|bias', re.I)

class TaskBlocked(RuntimeError): pass
class TaskFailed(RuntimeError): pass


def hash_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def safe_rel(value: str) -> str:
    raw = value.replace('\\', '/')
    while raw.startswith('./'):
        raw = raw[2:]
    p = PurePosixPath(raw)
    if (not raw or raw.startswith('/') or ':' in raw or '\x00' in raw
            or any(x in ('', '.', '..') for x in raw.split('/'))
            or p.is_absolute()):
        raise TaskFailed(f'UNSAFE_ENTRY: {value!r}')
    if any(x.rstrip('. ') != x or x.upper().split('.')[0] in
           {'CON','PRN','AUX','NUL','COM1','COM2','COM3','COM4','COM5','COM6','COM7','COM8','COM9',
            'LPT1','LPT2','LPT3','LPT4','LPT5','LPT6','LPT7','LPT8','LPT9'}
           for x in raw.split('/')):
        raise TaskFailed(f'UNSAFE_WINDOWS_NAME: {value!r}')
    return str(p)


def parse_sums(p: Path) -> dict[str,str]:
    if not p.is_file():
        raise TaskBlocked(f'MISSING_SHA256SUMS: {p}')
    result = {}
    line_re = re.compile(r'^([0-9a-fA-F]{64})\s+\*?(.*)$')
    for n, ln in enumerate(p.read_text(encoding='utf-8-sig').splitlines(), 1):
        if not ln.strip():
            continue
        m = line_re.fullmatch(ln.strip())
        if not m:
            raise TaskFailed(f'MALFORMED_SHA256SUMS line={n} path={p}')
        key = safe_rel(m.group(2))
        if key.casefold() in (k.casefold() for k in result):
            raise TaskFailed(f'DUPLICATE_SHA_PATH line={n}: {key}')
        result[key] = m.group(1).lower()
    if not result:
        raise TaskFailed(f'EMPTY_SHA256SUMS: {p}')
    return result


def archive_members(zf: zipfile.ZipFile, expected: dict[str,str]):
    """Match each checksum relative name with exactly one safe archive entry."""
    members = []
    folds = set()
    for z in zf.infolist():
        name = z.filename.replace('\\','/')
        norm = safe_rel(name.rstrip('/') if z.is_dir() else name)
        mode = (z.external_attr >> 16) & 0o170000
        if z.is_dir():
            if mode not in (0, 0o040000):
                raise TaskFailed(f'ZIP_SYMLINK_OR_SPECIAL_DIR: {norm}')
            continue
        if norm.casefold() in folds:
            raise TaskFailed(f'ZIP_CASE_COLLISION: {norm}')
        folds.add(norm.casefold())
        # UNIX file type; symlink or other special types are not allowed.
        if mode not in (0, 0o100000):
            raise TaskFailed(f'ZIP_SYMLINK_OR_SPECIAL: {norm}')
        if z.flag_bits & 0x1:
            raise TaskBlocked(f'ENCRYPTED_ARCHIVE_ENTRY: {norm}')
        members.append((norm,z))
    lookup = {}
    used = set()
    for rel in expected:
        matches = [(n,z) for n,z in members if n == rel or n.endswith('/'+rel)]
        if len(matches) != 1:
            raise TaskFailed(f'ZIP_MANIFEST_MATCH_COUNT={len(matches)}: {rel}')
        n,z = matches[0]
        if n in used:
            raise TaskFailed(f'ZIP_MEMBER_REUSED: {n}')
        used.add(n)
        lookup[rel] = z
    # A copy of SHA256SUMS.txt may be included in the archive, but not data outside registry.
    additional = [(n,z) for n,z in members if n not in used]
    for n,z in additional:
        if PurePosixPath(n).name != 'SHA256SUMS.txt':
            raise TaskFailed(f'UNVERIFIED_ZIP_MEMBER: {n}')
    return lookup, additional


def integrity(shared: Path, outdir: Path, specs: dict=DATASETS) -> dict:
    checked = {}
    for name, config in specs.items():
        raw = shared / 'raw' / name
        archive = raw / config['zip']
        sumsfile = raw / 'SHA256SUMS.txt'
        if not archive.is_file():
            raise TaskBlocked(f'MISSING_ZIP: {archive}; resume with curl -L -C - -o exact ZIP from {config["url"]}')
        if archive.stat().st_size != config['bytes']:
            raise TaskBlocked(f'ZIP_SIZE_MISMATCH: {archive}; observed={archive.stat().st_size}; expected={config["bytes"]}; resume exact URL={config["url"]}')
        if not sumsfile.is_file():
            raise TaskBlocked(f'MISSING_SHA256SUMS: {sumsfile}')
        expected = parse_sums(sumsfile)
        zip_sha = hash_file(archive)
        print(f'P0_ZIP_SIZE_OK dataset={name} bytes={config["bytes"]} sha256={zip_sha}', flush=True)
        try:
            zf = zipfile.ZipFile(archive)
        except (OSError, zipfile.BadZipFile) as ex:
            raise TaskFailed(f'ZIP_UNREADABLE: {archive}: {ex}') from ex
        with zf:
            members, additional = archive_members(zf, expected)
            for path, zi in additional:
                with zf.open(zi) as s:
                    h = hashlib.sha256()
                    for b in iter(lambda: s.read(1024*1024), b''):
                        h.update(b)
                if h.hexdigest() != hash_file(sumsfile):
                    raise TaskFailed(f'ARCHIVE_SHA256SUMS_DISAGREES: {name}')
            extract = raw/'extracted'
            if extract.exists() and extract.is_symlink():
                raise TaskFailed(f'UNSAFE_EXTRACT_ROOT: {extract}')
            missing_bytes = sum(zi.file_size for rel,zi in members.items() if not (extract / rel).is_file())
            free = shutil.disk_usage(raw).free
            if free < missing_bytes + (512*1024*1024):
                raise TaskBlocked(f'INSUFFICIENT_SPACE: free={free} required={missing_bytes + 512*1024*1024} dataset={name}')
            count_new=0; count_reused=0
            for idx,(rel, wanted) in enumerate(expected.items(),1):
                dest = extract / rel
                if any(p.is_symlink() for p in [dest,*dest.parents] if p != dest.anchor):
                    raise TaskFailed(f'UNSAFE_SYMLINK_ON_DISK: {rel}')
                if dest.exists():
                    if not dest.is_file() or hash_file(dest) != wanted:
                        raise TaskFailed(f'EXISTING_FILE_HASH_MISMATCH: {dest}')
                    count_reused+=1
                else:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tmp = dest.with_name(dest.name + '.t01_partial')
                    if tmp.exists():
                        # A previous incomplete task-owned partial may be replaced.
                        if not tmp.is_file() or tmp.is_symlink():
                            raise TaskFailed(f'UNSAFE_PARTIAL: {tmp}')
                        tmp.unlink()
                    h=hashlib.sha256()
                    with zf.open(members[rel]) as inp, tmp.open('xb') as dst:
                        for b in iter(lambda: inp.read(8*1024*1024), b''):
                            dst.write(b); h.update(b)
                    if h.hexdigest()!=wanted:
                        tmp.unlink()
                        raise TaskFailed(f'EXTRACTED_HASH_MISMATCH: {rel}')
                    os.replace(tmp,dest)
                    count_new+=1
                if idx%25==0 or idx==len(expected):
                    print(f'P0_PROGRESS dataset={name} files={idx}/{len(expected)} new={count_new} reused={count_reused}',flush=True)
        checked[name] = dict(archive_sha256=zip_sha, archive_bytes=config['bytes'],
                             sha256sums_sha256=hash_file(sumsfile), files=len(expected),
                             new=count_new,reused=count_reused)
        outdir.mkdir(parents=True,exist_ok=True)
        checks_file = outdir/(name+'.sha256')
        lines=[f'{zip_sha}  raw/{name}/{config["zip"]}',
               f'{hash_file(sumsfile)}  raw/{name}/SHA256SUMS.txt']
        lines += [f'{sha}  raw/{name}/extracted/{rel}' for rel,sha in sorted(expected.items())]
        atomic_text(checks_file,'\n'.join(lines)+'\n')
        print(f'P0_VERIFIED dataset={name} files={len(expected)}',flush=True)
    return checked


def atomic_text(path: Path, value:str):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.t01_tmp')
    temp.write_text(value,encoding='utf-8',newline='\n')
    os.replace(temp,path)


def write_csv(path: Path, columns: list[str], rows: list[dict]):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.t01_tmp')
    with tmp.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=columns,lineterminator='\n',extrasaction='ignore')
        w.writeheader()
        for r in rows:
            w.writerow({k:(v if v is not None else 'UNRESOLVED') for k,v in r.items()})
    os.replace(tmp,path)


def printable_stamp(value):
    if value is None or not np.isfinite(value):
        return 'UNRESOLVED'
    return dt.datetime.fromtimestamp(float(value),dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')


def fmt(value,places=4):
    return 'UNRESOLVED' if value is None or not np.isfinite(value) else f'{value:.{places}f}'


def read_numeric(path:Path, ncols:int, delim:str=','):
    """Read finite sample timestamps in bounded chunks; no signal feature extraction."""
    info={'n_rows':0,'invalid_rows':0,'first':None,'last':None,
          'frequency_hz':None,'column_types':['float64']*ncols,'missing':True}
    if not path.is_file():
        return np.empty(0,dtype=np.float64), info
    info['missing']=False
    times=[]
    try:
        chunks=pd.read_csv(path,sep=delim,header=None,engine='c',chunksize=180000,
                           on_bad_lines='error',low_memory=False)
        for df in chunks:
            if df.shape[1]!=ncols:
                raise TaskFailed(f'SCHEMA_COLUMN_COUNT: {path.name} observed={df.shape[1]} expected={ncols}')
            info['n_rows']+=len(df)
            arr=df.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=np.float64)
            good=np.isfinite(arr).all(axis=1)
            info['invalid_rows']+=int((~good).sum())
            if good.any():
                times.append(arr[good,0].copy())
    except (pd.errors.ParserError,UnicodeError,ValueError) as ex:
        raise TaskFailed(f'FILE_PARSE_ERROR: {path}: {ex}') from ex
    ts=np.concatenate(times) if times else np.empty(0,dtype=np.float64)
    if ts.size:
        info['first']=float(np.min(ts));info['last']=float(np.max(ts))
        sorted_t=np.sort(ts)
        dif=np.diff(sorted_t)
        pos=dif[dif>0]
        if pos.size:
            info['frequency_hz']=float(1/np.median(pos))
    return ts,info


def mat_scalar(v):
    if v is None:
        return None
    a=np.asarray(v).squeeze()
    if a.size==0:
        return None
    if a.dtype.kind in 'US':
        if a.ndim and a.size>1 and all(len(str(x))==1 for x in a.flat):
            return ''.join(str(x) for x in a.flat).strip()
        return str(a.item() if a.size==1 else a.flat[0]).strip()
    if a.dtype.kind=='O':
        return mat_scalar(a.flat[0])
    if a.size==1:
        return a.item()
    return None


def recstart_to_utc(raw, hr:np.ndarray, acc:np.ndarray):
    """Resolve documented ET wall-time using zoneinfo. DST ambiguity stays unresolved."""
    value=mat_scalar(raw)
    if value is None:
        return None,'UNRESOLVED_RECSTART'
    if isinstance(value,(int,float,np.number)):
        t=float(value)
        if not 946684800 < t < 2082758400:  # 2000-2036 Unix; not MATLAB datenum
            return None,'UNRESOLVED_RECSTART_NUMERIC_UNITS'
        return t,'UTC_NUMERIC_UNIX'
    s=str(value).strip()
    try:
        # May be a numeric string encoding seconds since Unix epoch.
        v=float(s)
        if 946684800 < v < 2082758400:
            return v,'UTC_NUMERIC_STRING_UNIX'
    except ValueError:
        pass
    try:
        wall=dt.datetime.fromisoformat(s.replace('/','-').replace('Z','+00:00'))
    except ValueError:
        return None,'UNRESOLVED_RECSTART_FORMAT'
    if wall.tzinfo is not None:
        return wall.timestamp(),'UTC_OFFSET_PROVIDED'
    zone=ZoneInfo('America/New_York')
    candidates=[]
    for fold in (0,1):
        localized=wall.replace(tzinfo=zone,fold=fold)
        back=dt.datetime.fromtimestamp(localized.timestamp(),zone).replace(tzinfo=None)
        if back==wall:
            candidates.append(localized.timestamp())
    candidates=sorted(set(candidates))
    if not candidates:
        return None,'UNRESOLVED_ET_NONEXISTENT_LOCAL_TIME'
    if len(candidates)==1:
        return candidates[0],'ET_RESOLVED'
    # Compare overlap of 30 s alignment against actual sensor timestamps.
    if len(hr)==0 or len(acc)==0:
        return None,'UNRESOLVED_ET_DST_FOLD'
    score=[]
    for c in candidates:
        score.append((int(np.sum((hr>=c)&(hr<c+24*3600)))+
                      int(np.sum((acc>=c)&(acc<c+24*3600))),c))
    if score[0][0]!=score[1][0] and max(x[0] for x in score)>0:
        return max(score)[1],'ET_DST_FOLD_RESOLVED_FROM_SIGNALS'
    return None,'UNRESOLVED_ET_DST_FOLD'


def read_labels(path:Path):
    if not path.is_file():
        return None,{},['MISSING_LABELS_MAT']
    try:
        data=loadmat(path)
    except Exception as ex:
        return None,{},[f'UNREADABLE_MAT:{type(ex).__name__}']
    notes=[]
    if 'recStart' not in data:
        notes.append('MISSING_RECSTART')
    labels={}
    for var in ('expert_label','dreem_label'):
        if var not in data:
            notes.append('MISSING_'+var.upper())
        else:
            raw=np.asarray(data[var]).ravel()
            labels[var]=raw
    return data.get('recStart'),labels,notes


def codes_with_counts(arr):
    counts=collections.Counter()
    for v in np.asarray(arr).ravel():
        try:
            n=float(v)
            if not np.isfinite(n): code='NaN'
            elif not n.is_integer(): code=str(n)
            else: code=str(int(n))
        except (TypeError,ValueError):
            code=str(v)
        counts[code]+=1
    return counts


def code_map(code:str, scheme:str):
    mapping={'0':'Wake','1':'Sleep(N1)','2':'Sleep(N2)','3':'Sleep(N3)',
             '4':'Sleep(REM)','5':'Unknown'} if scheme=='bidsleep' else {
              '0':'Wake','1':'Sleep(N1)','2':'Sleep(N2)','3':'Sleep(N3)','5':'Sleep(REM)'}
    if code in mapping:
        return mapping[code]
    if code.lower() in ('nan','none','-1'):
        return 'SignalLoss'
    return 'OutOfRange'


def covered_epochs(times:np.ndarray, base:float, count:int):
    result=np.zeros(max(0,count),dtype=bool)
    if not len(times) or count<=0 or base is None:
        return result
    ix=np.floor((times-base)/EPOCH).astype(np.int64)
    ix=ix[(ix>=0)&(ix<count)]
    result[ix]=True
    return result


def epoch_metrics(ref:np.ndarray|None, start:float|None, hr:np.ndarray,acc:np.ndarray,
                  hr_info:dict, acc_info:dict):
    if ref is None or start is None or not len(hr) or not len(acc):
        return None
    n=len(ref)
    if not n:
        return None
    lo=max(start,hr_info['first'],acc_info['first'])
    hi=min(start+n*EPOCH,hr_info['last'],acc_info['last'])
    # Only fully intersecting, complete 30 s epochs enter the analysis window.
    a=max(0,math.ceil((lo-start)/EPOCH-1e-9))
    b=min(n,math.floor((hi-start)/EPOCH+1e-9))
    if b<=a:
        return dict(epochs=0,overlap_hours=0,valid_pct=None,both_pct=None,
                    reference_hours=0,reason='NO_FULL_EPOCH_INTERSECTION')
    inwindow=np.asarray(ref[a:b])
    numeric=pd.to_numeric(pd.Series(inwindow),errors='coerce').to_numpy(dtype=float)
    valid_lab=np.isfinite(numeric)&np.isin(numeric,[0,1,2,3,4])
    both=covered_epochs(hr,start,n)[a:b]&covered_epochs(acc,start,n)[a:b]
    return dict(epochs=b-a,overlap_hours=(hi-lo)/3600,
                valid_pct=100*float(valid_lab.mean()),both_pct=100*float(both.mean()),
                reference_hours=float(valid_lab.sum()*EPOCH/3600),reason='')


def decide_valid(m):
    if m is None or m['epochs']==0 or m['valid_pct'] is None or m['both_pct'] is None:
        return 'UNRESOLVED'
    return 'YES' if (m['reference_hours']>=4 and m['valid_pct']>=80 and m['both_pct']>=80) else 'NO'


def source_dirs(base:Path):
    # SHA-verified file extraction may include an archive prefix. Detect by filenames.
    return sorted((p.parent for p in base.rglob('labels.mat')),key=lambda p:p.as_posix())


def audit_bidsleep(base:Path):
    if not base.is_dir():
        raise TaskFailed('MISSING_VERIFIED_BIDSLEEP_EXTRACTED_ROOT')
    nightdirs=set(source_dirs(base))
    # Include night folders with missing labels to expose incomplete schema.
    for p in base.rglob('hr.csv'):
        nightdirs.add(p.parent)
    for p in base.rglob('motion.csv'):
        nightdirs.add(p.parent)
    records=[]; inventory=[]
    label_count={'expert_label':collections.Counter(),'dreem_label':collections.Counter()}
    for di, night in enumerate(sorted(nightdirs,key=lambda x:x.as_posix()),1):
        participant=night.parent.name
        if not re.fullmatch(r'Bidslab\d+',participant,re.I):
            raise TaskFailed(f'UNRECOGNIZED_BIDSLEEP_SUBJECT_NIGHT_LAYOUT: {night}')
        source_id=night.name
        hr,hi=read_numeric(night/'hr.csv',2)
        acc,ai=read_numeric(night/'motion.csv',4)
        rec_raw,labels,problems=read_labels(night/'labels.mat')
        for var in ('expert_label','dreem_label'):
            if var in labels:
                label_count[var].update(codes_with_counts(labels[var]))
        rstart,zoneflag=recstart_to_utc(rec_raw,hr,acc)
        if zoneflag.startswith('UNRESOLVED'):
            problems.append(zoneflag)
        if rstart is not None and len(hr) and len(acc):
            # A calendar/time-zone discrepancy must not be silently corrected.
            if min(abs(rstart-hi['last']),abs(rstart-ai['last']))>86400 or \
               max(hi['first'],ai['first']) > rstart+86400:
                zoneflag += ';DATE_OR_TIME_DISCREPANCY'
                problems.append('DATE_OR_TIME_DISCREPANCY')
        if hi['invalid_rows']:
            problems.append('HR_INVALID_ROWS:'+str(hi['invalid_rows']))
        if ai['invalid_rows']:
            problems.append('MOTION_INVALID_ROWS:'+str(ai['invalid_rows']))
        if hi['n_rows']==0: problems.append('HR_EMPTY_OR_MISSING')
        if ai['n_rows']==0: problems.append('MOTION_EMPTY_OR_MISSING')
        if not labels.get('expert_label',np.empty(0)).size: problems.append('EXPERT_LABEL_EMPTY_OR_MISSING')
        if not labels.get('dreem_label',np.empty(0)).size: problems.append('DREEM_LABEL_EMPTY_OR_MISSING')
        metrics={}
        for var in ('expert_label','dreem_label'):
            metrics[var]=epoch_metrics(labels.get(var),rstart,hr,acc,hi,ai)
        er=metrics['expert_label']; dr=metrics['dreem_label']
        row=dict(participant_id=participant,source_night_folder=source_id,
                 _actual_start=rstart,
                 hr_start_utc=printable_stamp(hi['first']),hr_end_utc=printable_stamp(hi['last']),
                 accel_start_utc=printable_stamp(ai['first']),accel_end_utc=printable_stamp(ai['last']),
                 labels_start_utc=printable_stamp(rstart),
                 labels_end_expert_utc=printable_stamp(rstart+len(labels['expert_label'])*EPOCH if rstart is not None and 'expert_label' in labels else None),
                 labels_end_dreem_utc=printable_stamp(rstart+len(labels['dreem_label'])*EPOCH if rstart is not None and 'dreem_label' in labels else None),
                 overlap_hours_expert=fmt(er['overlap_hours'] if er else None),
                 overlap_hours_dreem=fmt(dr['overlap_hours'] if dr else None),
                 epochs_30s_expert=er['epochs'] if er else 'UNRESOLVED',
                 epochs_30s_dreem=dr['epochs'] if dr else 'UNRESOLVED',
                 pct_expert_label_valid=fmt(er['valid_pct'] if er else None),
                 pct_dreem_label_valid=fmt(dr['valid_pct'] if dr else None),
                 pct_epochs_hr_and_accel_expert=fmt(er['both_pct'] if er else None),
                 pct_epochs_hr_and_accel_dreem=fmt(dr['both_pct'] if dr else None),
                 reference_usable_hours_expert=fmt(er['reference_hours'] if er else None),
                 reference_usable_hours_dreem=fmt(dr['reference_hours'] if dr else None),
                 valid_expert=decide_valid(er),valid_dreem=decide_valid(dr),
                 time_zone_flag=zoneflag,notes=';'.join(sorted(set(problems))) if problems else 'NONE',
                 _metrics=metrics)
        records.append(row)
        for kind,path,inf,columns,units,zone in [
            ('hr',night/'hr.csv',hi,'timestamp,hr','Unix s,bpm','UTC'),
            ('accel',night/'motion.csv',ai,'timestamp,x,y,z','Unix s,g,g,g','UTC')]:
            inventory.append(dict(dataset='BIDSleep_v1.0.1',participant=participant,
                                  night=source_id,file=kind,columns=columns,
                                  data_types=','.join(['float64']*(2 if kind=='hr' else 4)),units=units,time_basis=zone,
                                  n_rows=inf['n_rows'],n_invalid=inf['invalid_rows'],
                                  sample_frequency_hz=fmt(inf['frequency_hz']),
                                  note='MISSING' if inf['missing'] else 'NONE'))
        inventory.append(dict(dataset='BIDSleep_v1.0.1',participant=participant,
                              night=source_id,file='labels.mat',
                              columns=','.join(sorted(labels.keys()))+(',recStart' if rec_raw is not None else ''),
                              data_types=','.join([k+':'+str(np.asarray(v).dtype) for k,v in sorted(labels.items())]+
                                                  (['recStart:'+str(np.asarray(rec_raw).dtype)] if rec_raw is not None else [])),units='30 s epoch',
                              time_basis=zoneflag,n_rows=max((len(x) for x in labels.values()),default=0),
                              n_invalid='UNRESOLVED',sample_frequency_hz=fmt(1/EPOCH),
                              note=';'.join(problems) if problems else 'NONE'))
        if di%10==0: print(f'P2_PROGRESS nights={di}',flush=True)
    # Order all nights by *observed start time*, not the folder name.
    grouped=collections.defaultdict(list)
    for r in records:grouped[r['participant_id']].append(r)
    for pid,rows in grouped.items():
        valid=[r for r in rows if r['_actual_start'] is not None]
        starts=[r['_actual_start'] for r in valid]
        ambiguous=len(starts)!=len(set(starts))
        incomplete=len(valid)!=len(rows)
        if ambiguous or incomplete:
            cause='UNRESOLVED_DUPLICATE_START' if ambiguous else 'UNRESOLVED_PARTICIPANT_START'
            for r in rows:r['night_index']='UNRESOLVED:'+r['source_night_folder'];r['night_order_status']=cause
        else:
            for i,r in enumerate(sorted(valid,key=lambda r:r['_actual_start']),1):
                r['night_index']=i;r['night_order_status']='CHRONOLOGICAL_UTC'
            for r in rows:
                if r['_actual_start'] is None:
                    r['night_index']='UNRESOLVED:'+r['source_night_folder']
                    r['night_order_status']='UNRESOLVED_START'
    records.sort(key=lambda r:(r['participant_id'],str(r['night_index']).zfill(6)))
    return records,inventory,label_count


def label_rows(counts,scheme):
    return [dict(label_source=src,raw_code=code,
                 mapped_category=code_map(code,scheme),n_epochs=int(n))
            for src,c in sorted(counts.items())
            for code,n in sorted(c.items(),key=lambda x:x[0])]


def validity_reports(records):
    histogram=[]; reasons=[]; overview={}
    for name,variant in [('expert_label','expert'),('dreem_label','dreem')]:
        per=collections.defaultdict(list)
        reasoncounts=collections.Counter()
        for r in records:
            per[r['participant_id']].append(r)
            met=r['_metrics'][name]
            if r['night_order_status']!='CHRONOLOGICAL_UTC':
                reasoncounts['UNRESOLVED_NIGHT_ORDER']+=1
            if met is None or met.get('epochs',0)==0 or met['valid_pct'] is None:
                reasoncounts['UNRESOLVED_REFERENCE_OR_OVERLAP']+=1
                continue
            if met['reference_hours']<4:reasoncounts['REFERENCE_LT4H']+=1
            if met['valid_pct']<80:reasoncounts['VALID_LABEL_LT80PCT']+=1
            if met['both_pct']<80:reasoncounts['SENSOR_BOTH_LT80PCT']+=1
        hist=collections.Counter(); confirmed4=confirmed5=0; unresolved=0
        for pid,rows in sorted(per.items()):
            n=sum(r['valid_'+variant]=='YES' and r['night_order_status']=='CHRONOLOGICAL_UTC' for r in rows)
            has_unknown=any(r['valid_'+variant]=='UNRESOLVED' or r['night_order_status']!='CHRONOLOGICAL_UTC' for r in rows)
            if has_unknown:unresolved+=1
            hist[(n,'UNRESOLVED' if has_unknown else 'COMPLETE')]+=1
            # Report only confirmed minima, not optimistic unverified eligibility.
            if n>=4:confirmed4+=1
            if n>=5:confirmed5+=1
        for (n,status),cnt in sorted(hist.items()):
            histogram.append(dict(label_variant=name,record_type='HISTOGRAM',valid_nights=n,
                                  completeness=status,participant_count=cnt))
        histogram += [dict(label_variant=name,record_type='AT_LEAST_4_CONFIRMED',
                           valid_nights='>=4',completeness='WITH_RESOLVED_VALID_NIGHTS',participant_count=confirmed4),
                      dict(label_variant=name,record_type='AT_LEAST_5_CONFIRMED',
                           valid_nights='>=5',completeness='WITH_RESOLVED_VALID_NIGHTS',participant_count=confirmed5),
                      dict(label_variant=name,record_type='PARTICIPANTS_WITH_UNRESOLVED_NIGHTS',
                           valid_nights='UNRESOLVED',completeness='UNRESOLVED',participant_count=unresolved)]
        for key,count in sorted(reasoncounts.items()):
            reasons.append(dict(label_variant=name,reason=key,night_count=count,
                                denominator_nights=len(records)))
        overview[name]=dict(people_ge4_confirmed=confirmed4,people_ge5_confirmed=confirmed5,
                            people_unresolved=unresolved,participant_count=len(per),night_count=len(records))
    return histogram,reasons,overview


def sleepaccel(root:Path):
    """One labeled PSG session is one observed night; never infer extra nights from steps."""
    if not root.is_dir():raise TaskFailed('MISSING_VERIFIED_SLEEPACCEL_EXTRACTED_ROOT')
    labelsfiles=list(root.rglob('*_labeled_sleep.txt'))
    hrfiles=list(root.rglob('*_heartrate.txt'))
    motionfiles=list(root.rglob('*_acceleration.txt'))
    files={}
    for kind,seq in [('labels',labelsfiles),('hr',hrfiles),('motion',motionfiles)]:
        for p in seq:
            pid=p.name.split('_')[0]
            if pid in files.setdefault(kind,{}):raise TaskFailed(f'DUPLICATE_SLEEPACCEL_{kind.upper()}: {pid}')
            files[kind][pid]=p
    pids=sorted(set().union(*(set(v) for v in files.values())))
    rows=[]; inventory=[]; counts={'psg_label':collections.Counter()}
    for ix,pid in enumerate(pids,1):
        def path(kind):return files[kind].get(pid)
        lab,li=read_numeric(path('labels'),2,delim=r'\s+') if path('labels') else (np.empty(0),dict(n_rows=0,first=None,last=None,frequency_hz=None,invalid_rows=0))
        hr,hi=read_numeric(path('hr'),2,delim=',') if path('hr') else (np.empty(0),dict(n_rows=0,first=None,last=None,frequency_hz=None,invalid_rows=0))
        acc,ai=read_numeric(path('motion'),4,delim=r'\s+') if path('motion') else (np.empty(0),dict(n_rows=0,first=None,last=None,frequency_hz=None,invalid_rows=0))
        # Labels are very small: read codes once, all participants aggregated only.
        if path('labels'):
            df=pd.read_csv(path('labels'),sep=r'\s+',header=None)
            if df.shape[1]!=2:raise TaskFailed('SLEEPACCEL_LABEL_SCHEMA: '+str(path('labels')))
            raw_codes=df.iloc[:,1].to_numpy()
            counts['psg_label'].update(codes_with_counts(raw_codes))
            valid_times=pd.to_numeric(df.iloc[:,0],errors='coerce').to_numpy(dtype=np.float64)
            valid_times=valid_times[np.isfinite(valid_times)]
        else:valid_times=np.empty(0)
        notes=[]
        if len(valid_times):
            start=float(np.min(valid_times)); end=float(np.max(valid_times))+EPOCH
            n=int(round((end-start)/EPOCH))
            if n<=0 or n>100000:raise TaskFailed('SLEEPACCEL_INVALID_LABEL_WINDOW: '+pid)
            labocc=covered_epochs(valid_times,start,n)
            hr_occ=covered_epochs(hr,start,n)
            motion_occ=covered_epochs(acc,start,n)
            p1=100*float(hr_occ.mean());p2=100*float(motion_occ.mean())
            p3=100*float((hr_occ&motion_occ).mean());p4=100*float(labocc.mean())
        else:
            start=end=None;p1=p2=p3=p4=None
            notes.append('MISSING_LABEL_TIME')
        for nm,item,inf,cols,units in [
            ('heart_rate',path('hr'),hi,'relative_s,hr','s,bpm'),
            ('motion',path('motion'),ai,'relative_s,x,y,z','s,g,g,g'),
            ('labels',path('labels'),li,'relative_s,stage_code','s,30 s epoch')]:
            inventory.append(dict(dataset='Sleep-Accel_v1.0.0',participant=pid,night='1',file=nm,
                                  columns=cols,data_types='float64',units=units,
                                  time_basis='RELATIVE_TO_PSG_START',n_rows=inf['n_rows'],
                                  n_invalid=inf['invalid_rows'],
                                  sample_frequency_hz=fmt(inf['frequency_hz']),
                                  note='MISSING' if item is None else 'NONE'))
            if item is None:notes.append('MISSING_'+nm.upper())
        rows.append(dict(participant_id=pid,night_index=1,
                         hr_file='YES' if path('hr') else 'NO',
                         motion_file='YES' if path('motion') else 'NO',
                         labels_file='YES' if path('labels') else 'NO',
                         hr_samples=hi['n_rows'],motion_samples=ai['n_rows'],
                         label_epochs_observed=li['n_rows'],
                         hr_start_relative_s=fmt(hi['first']),hr_end_relative_s=fmt(hi['last']),
                         motion_start_relative_s=fmt(ai['first']),motion_end_relative_s=fmt(ai['last']),
                         labels_start_relative_s=fmt(start),labels_end_relative_s=fmt(end),
                         pct_epochs_hr=fmt(p1),pct_epochs_motion=fmt(p2),
                         pct_epochs_both=fmt(p3),pct_epochs_label_present=fmt(p4),
                         time_basis='RELATIVE_TO_PSG_START',notes=';'.join(notes) if notes else 'NONE'))
        if ix%10==0: print(f'P5_PROGRESS sessions={ix}',flush=True)
    return rows,inventory,counts


def inventory_md(items,summary):
    txt=['# T01 Schema inventory (blinded)','',
         'Definitions: recorded sample is present only when all numeric fields are finite.',
         'Sampling frequency is 1 / median strictly positive timestamp interval (observed, not specified).',
         'BIDSleep uses absolute Unix seconds for sensor streams and documented U.S. Eastern for recStart wall time.',
         'Sleep-Accel uses seconds relative to PSG recording start; absolute time zone is unavailable.',
         '', '## Observed structure',
         f'- BIDSleep participants: {summary["bidsleep_participants"]}; nights: {summary["bidsleep_nights"]}.',
         f'- Published comparator (not imposed): 47 participants and 253 nights.',
         f'- Sleep-Accel participants: {summary["sleepaccel_participants"]}; PSG sessions: {summary["sleepaccel_nights"]}.',
         '', '## Per-file schema and acquisition metadata',
         '| Dataset | Participant | Folder/session | Stream | Columns | Types | Units | Time basis | Rows | Invalid rows | Observed Hz | Note |',
         '|---|---|---|---|---|---|---|---|---:|---:|---:|---|']
    for it in sorted(items,key=lambda r:(r['dataset'],r['participant'],str(r['night']),r['file'])):
        values=[it[x] for x in ('dataset','participant','night','file','columns','data_types','units','time_basis','n_rows','n_invalid','sample_frequency_hz','note')]
        txt.append('| '+' | '.join(str(v).replace('|','/') for v in values)+' |')
    txt += ['','## Label code scope',
            'Original label-code counts appear only in the two global label mapping CSVs.']
    return '\n'.join(txt)+'\n'


def audit(shared:Path, output:Path):
    bid=shared/'raw'/'BIDSleep_v1.0.1'/'extracted'
    sa=shared/'raw'/'Sleep-Accel_v1.0.0'/'extracted'
    records,inventory,bid_counts=audit_bidsleep(bid)
    sarows,sainventory,sa_counts=sleepaccel(sa)
    hist,reasons,overview=validity_reports(records)
    summary=dict(bidsleep_participants=len(set(x['participant_id'] for x in records)),
                 bidsleep_nights=len(records),sleepaccel_participants=len(set(x['participant_id'] for x in sarows)),
                 sleepaccel_nights=len(sarows),validity=overview)
    if len(set((r['participant_id'],str(r['night_index'])) for r in records))!=len(records):
        raise TaskFailed('T4_DUPLICATE_PARTICIPANT_NIGHT_INDEX')
    if any(not r['participant_id'] or not str(r['night_index']).strip() for r in records):
        raise TaskFailed('T5_EMPTY_MANIFEST_KEY')
    write_csv(output/'night_manifest_bidsleep.csv',MANIFEST_COLUMNS,records)
    write_csv(output/'validity_summary.csv',
              ['label_variant','record_type','valid_nights','completeness','participant_count'],hist)
    write_csv(output/'exclusion_reasons.csv',
              ['label_variant','reason','night_count','denominator_nights'],reasons)
    write_csv(output/'label_mapping_bidsleep.csv',
              ['label_source','raw_code','mapped_category','n_epochs'],label_rows(bid_counts,'bidsleep'))
    write_csv(output/'label_mapping_sleepaccel.csv',
              ['label_source','raw_code','mapped_category','n_epochs'],label_rows(sa_counts,'sleepaccel'))
    write_csv(output/'sleepaccel_inventory.csv',SLEEPACCEL_COLUMNS,sarows)
    atomic_text(output/'schema_inventory.md',inventory_md(inventory+sainventory,summary))
    for p in output.iterdir():
        if p.suffix.lower() in ('.csv','.md') and BANNED.search(p.read_text(encoding='utf-8')):
            raise TaskFailed(f'T6_FORBIDDEN_OUTPUT_TOKEN: {p.name}')
    if summary['bidsleep_participants']!=47 or summary['bidsleep_nights']!=253:
        summary['published_count_discrepancy']='YES'
    else:summary['published_count_discrepancy']='NO'
    if any(r['night_order_status']!='CHRONOLOGICAL_UTC' or
           r['valid_expert']=='UNRESOLVED' or r['valid_dreem']=='UNRESOLVED'
           for r in records):
        summary['needs_director_review']='YES'
    else:summary['needs_director_review']=summary['published_count_discrepancy']
    print('P1_P5_COMPLETE '+json.dumps(summary,sort_keys=True),flush=True)
    return summary


def verify_output_paths(output:Path):
    required=['night_manifest_bidsleep.csv','validity_summary.csv','exclusion_reasons.csv',
              'label_mapping_bidsleep.csv','label_mapping_sleepaccel.csv',
              'schema_inventory.md','sleepaccel_inventory.csv']
    for name in required:
        p=output/name
        if not p.is_file() or not p.stat().st_size:
            raise TaskFailed(f'MISSING_OUTPUT: {p}')
        if BANNED.search(p.read_text(encoding='utf-8')):
            raise TaskFailed(f'T6_FORBIDDEN_OUTPUT_TOKEN: {p}')
    with (output/required[0]).open(encoding='utf-8',newline='') as f:
        manifest=list(csv.DictReader(f))
    keys=[(r['participant_id'],r['night_index']) for r in manifest]
    if len(keys)!=len(set(keys)):raise TaskFailed('T4_DUPLICATE_KEY')
    if any(not x or not y or x.lower()=='nan' or y.lower()=='nan' for x,y in keys):
        raise TaskFailed('T5_INVALID_KEY')
    return {name:hash_file(output/name) for name in required}


def deterministic_rerun(shared:Path,output:Path):
    old=verify_output_paths(output)
    with tempfile.TemporaryDirectory(prefix='a02_t01_rerun_') as directory:
        retry=Path(directory)
        audit(shared,retry)
        new=verify_output_paths(retry)
    if new!=old:
        raise TaskFailed('T7_NONDETERMINISTIC_OUTPUTS: '+str([x for x in old if old[x]!=new[x]]))
    print('T7_RERUN_HASH_MATCH files='+str(len(old)),flush=True)
    return old


def make_registry_patch(shared:Path,checks:dict,summary:dict):
    lines=['# Proposed data registry amendment | '+TASK,'',
           'This is a proposal only. The frozen source registry remains unchanged.','',
           'Observed execution date (UTC): '+dt.datetime.now(dt.timezone.utc).strftime('%Y-%m-%d'),
           'Task: '+TASK,'']
    for key in DATASETS:
        info=checks[key]
        lines += [f'## {key}',
                  f'- Download archive size (byte): {info["archive_bytes"]}',
                  f'- Download archive SHA-256: {info["archive_sha256"]}',
                  f'- Original SHA256SUMS SHA-256: {info["sha256sums_sha256"]}',
                  f'- Verified source files: {info["files"]}',
                  f'- Local checksum manifest: checksums/{key}.sha256','']
    lines += [f'- Observed BIDSleep participants: {summary["bidsleep_participants"]}',
              f'- Observed BIDSleep nights: {summary["bidsleep_nights"]}',
              '- Do not update source registry until Director approval.','']
    atomic_text(shared/'REGISTRY_PATCH_T01.md','\n'.join(lines))


def write_report(project:Path,shared:Path,checks:dict,summary:dict,out_hashes:dict, frozen_before:dict):
    configs=project/'configs'/'t01_env.json'
    plan=project/'plan'/'02_Ke_hoach_Giac_ngu_wearable.md'
    state=project/'PROJECT_STATE.md'
    script=project/'src'/'t01_audit'/'pipeline.py'
    frozen_paths=[plan,state,shared/'DATA_SOURCE_REGISTRY.md',
                  shared/'raw'/'BIDSleep_v1.0.1'/'SHA256SUMS.txt',
                  shared/'raw'/'Sleep-Accel_v1.0.0'/'SHA256SUMS.txt']
    lockhash={str(p):(hash_file(p) if p.is_file() else 'NOT_AVAILABLE') for p in frozen_paths}
    unchanged=lockhash==frozen_before
    if not unchanged:
        raise TaskFailed('FROZEN_FILE_CHANGED_DURING_EXECUTION')
    lines=[f'EXECUTOR REPORT | {TASK}',
          'INPUT_FILES: '+json.dumps(checks,sort_keys=True),
          'LOCKED_ITEMS_UNCHANGED: '+('YES_DURING_EXECUTION' if unchanged else 'NO'),
          'COMMAND_RUN: install_and_run.sh',
          f'ENVIRONMENT: python={sys.version.split()[0]}; numpy={np.__version__}; pandas={pd.__version__}; scipy='+__import__('scipy').__version__,
          'CONFIG_SHA256: '+(hash_file(configs) if configs.is_file() else 'NOT_AVAILABLE'),
          'SCRIPT_SHA256: '+(hash_file(script) if script.is_file() else 'NOT_AVAILABLE'),
          'FROZEN_FILE_HASHES: '+json.dumps(lockhash,sort_keys=True),
          'FILES_CREATED: '+json.dumps(out_hashes,sort_keys=True),
          'VALIDATION: T1 ZIP size verified; T2 manifest files verified; T4 unique keys; T5 nonempty keys; T6 no forbidden output tokens; T7 deterministic rerun matched; T8 missing-ZIP unit test',
          'UNITS: BIDSleep='+str(summary['bidsleep_nights'])+' nights / '+str(summary['bidsleep_participants'])+' participants; Sleep-Accel='+str(summary['sleepaccel_nights'])+' sessions / '+str(summary['sleepaccel_participants'])+' participants',
          'COUNTS: '+json.dumps(summary['validity'],sort_keys=True),
          'PUBLISHED_COMPARATOR: BIDSleep=47 participants / 253 nights; discrepancy='+summary['published_count_discrepancy'],
          'ERRORS: NONE_OBSERVED_IN_COMPLETED_PHASES',
          'TECHNICAL_STATUS: '+('PARTIAL' if summary['needs_director_review']=='YES' else 'PASS'),
          'OPEN_ITEMS: '+('REVIEW_COUNTS_OR_UNRESOLVED_ALIGNMENT' if summary['needs_director_review']=='YES' else 'NONE'),
          'NEXT_ACTION: Send report and terminal log to Director for review; do not advance gate.',
          '']
    p=project/'reports'/(TASK+'_EXECUTOR_REPORT.md')
    atomic_text(p,'\n'.join(lines))
    if summary['needs_director_review']=='YES':
        handoff=['DIRECTOR HANDOFF | '+TASK+' | DECISION REQUIRED',
                 'Project root: '+str(project),
                 'Read: reports/'+TASK+'_EXECUTOR_REPORT.md',
                 'Read: outputs/T01/night_manifest_bidsleep.csv',
                 'Read: outputs/T01/validity_summary.csv',
                 'Read: outputs/T01/schema_inventory.md',
                 'Objective: integrity and blinded night/label audit only.',
                 'Observed status: PARTIAL (affected eligibility/ordering unresolved).',
                 'Observed counts: '+json.dumps(summary,sort_keys=True),
                 'Frozen items: source registry and plan/state not modified.',
                 'Decision: specify how to handle unresolved time alignment/night order or count discrepancy, without changing protocol without amendment.',
                 'Blocked: any eligibility claim depending on unresolved nights; any subsequent study phase.',
                 'Please issue an explicit next order or approved amendment.','']
        atomic_text(project/'reports'/(TASK+'_DIRECTOR_HANDOFF.md'),'\n'.join(handoff))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['preflight-data','p0','p1p5','rerun','full','failure-test'])
    parser.add_argument('--project',type=Path,required=True)
    parser.add_argument('--shared',type=Path,required=True)
    parser.add_argument('--output',type=Path)
    opts=parser.parse_args()
    project=opts.project.resolve();shared=opts.shared.resolve()
    output=(opts.output or project/'outputs'/'T01').resolve()
    try:
        if opts.phase=='failure-test':
            with tempfile.TemporaryDirectory() as temp:
                try:
                    integrity(Path(temp),Path(temp)/'checksums')
                except TaskBlocked as ex:
                    if 'MISSING_ZIP' in str(ex):
                        print('T8_MISSING_ZIP_BLOCKED',flush=True);return 0
                    raise
            raise TaskFailed('T8_MISSING_ZIP_DID_NOT_BLOCK')
        if opts.phase=='preflight-data':
            for name,info in DATASETS.items():
                p=shared/'raw'/name/info['zip']
                if not p.exists():raise TaskBlocked(f'MISSING_ZIP: {p}')
                if p.stat().st_size!=info['bytes']:
                    raise TaskBlocked(f'ZIP_SIZE_MISMATCH: {p} observed={p.stat().st_size} expected={info["bytes"]}')
            print('T1_DATA_ARCHIVE_SIZE_PREFLIGHT_OK',flush=True);return 0
        if opts.phase=='p0':
            integrity(shared,shared/'checksums');return 0
        if opts.phase=='p1p5':
            audit(shared,output)
            verify_output_paths(output);return 0
        if opts.phase=='rerun':
            deterministic_rerun(shared,output);return 0
        if opts.phase=='full':
            frozen_files=[project/'plan'/'02_Ke_hoach_Giac_ngu_wearable.md',
                          project/'PROJECT_STATE.md',shared/'DATA_SOURCE_REGISTRY.md',
                          shared/'raw'/'BIDSleep_v1.0.1'/'SHA256SUMS.txt',
                          shared/'raw'/'Sleep-Accel_v1.0.0'/'SHA256SUMS.txt']
            frozen_before={str(p):(hash_file(p) if p.is_file() else 'NOT_AVAILABLE') for p in frozen_files}
            checks=integrity(shared,shared/'checksums')
            summary=audit(shared,output)
            hashes=deterministic_rerun(shared,output)
            make_registry_patch(shared,checks,summary)
            write_report(project,shared,checks,summary,hashes,frozen_before)
            print('EXECUTOR_REPORT_PATH='+str(project/'reports'/(TASK+'_EXECUTOR_REPORT.md')),flush=True)
            print('FINAL_AUDIT_STATUS='+('PARTIAL_DIRECTOR_REVIEW' if summary['needs_director_review']=='YES' else 'PASS'),flush=True)
            return 0
    except TaskBlocked as ex:
        print('TASK_BLOCKED: '+str(ex),file=sys.stderr,flush=True);return 30
    except TaskFailed as ex:
        print('TASK_FAIL: '+str(ex),file=sys.stderr,flush=True);return 40
    except Exception as ex:
        print('TASK_FAIL: UNEXPECTED_'+type(ex).__name__+': '+str(ex),file=sys.stderr,flush=True);return 41
    return 1

if __name__=='__main__':
    sys.exit(main())
