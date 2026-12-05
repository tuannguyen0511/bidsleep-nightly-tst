"""A02-T02-A2: label-blind, raw acceleration gravity-presence check.

No label or sleep-stage data is used in this module. One night is held in
memory at a time. Completed-night cache uses validated raw-source identity.
"""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from . import stage1 as s1

E1_VERSION='T02_A2_E1_v1'


def gravity_qc_from_array(a:np.ndarray):
    """Input columns [timestamp_s, x_g, y_g, z_g]; only finite rows count.

    Quiet 5-s bins: median ||a|| of finite raw samples is in [0.95, 1.05] g.
    Dominant z: median |az| strictly greater than medians |ax| and |ay|.
    """
    vals=np.asarray(a,dtype=np.float64)
    if vals.ndim!=2 or vals.shape[1]!=4:raise s1.Failed('E1_RAW_COLUMNS_INVALID')
    vals=vals[np.isfinite(vals).all(axis=1)]
    if len(vals)==0:raise s1.Blocked('E1_NO_VALID_MOTION_SAMPLES')
    xyz=vals[:,1:4]
    norms=np.sqrt(np.sum(xyz*xyz,axis=1))
    good=np.isfinite(norms)
    vals=vals[good];xyz=xyz[good];norms=norms[good]
    if len(norms)==0:raise s1.Blocked('E1_NO_VALID_ACCEL_NORM')
    # Floor in absolute seconds avoids boundary changes between chunks.
    bins=np.floor(vals[:,0]/5).astype(np.int64)
    by5=pd.DataFrame(dict(bin=bins,norm=norms,
        ax=np.abs(xyz[:,0]),ay=np.abs(xyz[:,1]),az=np.abs(xyz[:,2])))
    g=by5.groupby('bin',sort=True).median(numeric_only=True)
    quiet=g['norm'].between(.95,1.05,inclusive='both').to_numpy(dtype=bool)
    biggest=(g['az']>g['ax']) & (g['az']>g['ay'])
    qn=int(quiet.sum());zn=int((quiet & biggest.to_numpy(dtype=bool)).sum())
    percentiles=np.percentile(norms,[5,50,95])
    return dict(raw_valid_samples=int(len(norms)),
        norm_p5_g=float(percentiles[0]),norm_median_g=float(percentiles[1]),
        norm_p95_g=float(percentiles[2]), quiet_5s_bins=qn,
        quiet_z_dominant_5s_bins=zn,
        quiet_z_dominant_fraction=(float(zn/qn) if qn else None),
        e1_night_pass=bool(.90<=percentiles[1]<=1.10))


def gravity_qc_file(path:Path):
    """Read a single night's source; no rows discarded except nonfinite ones.

    Chunking bounds parser memory, then one night of numeric signals is used
    for exact quantiles and exact median aggregation of 5-s bins.
    """
    chunks=[];total=0
    for chunk in pd.read_csv(path,header=None,chunksize=160000,encoding='utf-8-sig'):
        if chunk.shape[1]!=4:raise s1.Failed('E1_MOTION_SCHEMA_NOT_FOUR_COLUMNS: '+path.name)
        a=chunk.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=np.float64)
        valid=a[np.isfinite(a).all(axis=1)]
        if len(valid):chunks.append(valid)
        total+=len(a)
    if not chunks:raise s1.Blocked('E1_RAW_ACCEL_EMPTY: '+path.name)
    stats=gravity_qc_from_array(np.concatenate(chunks,axis=0))
    stats['raw_total_rows']=int(total)
    return stats


def gate(rows:list[dict]):
    """At least 95% of ALL 253/253 recorded nights must have E1 median in band.

    Nights without valid data cannot be silently excluded from denominator.
    """
    n=len(rows)
    passes=sum(int(r['e1_night_pass']) for r in rows)
    return dict(nights_total=n,nights_pass=passes,nights_fail=n-passes,
        fraction_pass=(passes/n if n else 0.0),pass_gate=bool(n and passes/n>=.95))


def collect_all(project:Path,shared:Path,t01_rows:list[dict]):
    """Checks checksum identity and file metadata, creates resumable local E1 QC."""
    out=project/'outputs'/'T02'; local=out/'cache'/'e1_qc'
    local.mkdir(parents=True,exist_ok=True)
    raw=shared/'raw'/'BIDSleep_v1.0.1'
    entries=s1.checksum_table(raw/'SHA256SUMS.txt')
    # Stage1 P0 verified every 759 source; require that checkpoint for all E1 input.
    cp=out/'p0_verified_sources_a1.json'
    if not cp.is_file():raise s1.Blocked('E1_P0_VERIFIED_SOURCE_MANIFEST_MISSING')
    tracked=json.loads(cp.read_text(encoding='utf-8'))
    results=[]; reused=0
    for i,r in enumerate(sorted(t01_rows,key=lambda x:(x['participant_id'],int(x['night_index']))),1):
        pid=r['participant_id'];night=int(r['night_index']);folder=r['source_night_folder']
        rel=f'{pid}/{folder}/motion.csv'
        expected=entries.get(rel)
        if expected is None:raise s1.Blocked('E1_CHECKSUM_SOURCE_NOT_REGISTERED: '+rel)
        path=raw/'extracted'/pid/folder/'motion.csv'
        if not path.is_file() or path.is_symlink():raise s1.Blocked('E1_SOURCE_MISSING: '+rel)
        stat=path.stat();rec=tracked.get(rel,{})
        if any((rec.get('sha256')!=expected, rec.get('size')!=stat.st_size,
                rec.get('mtime_ns')!=stat.st_mtime_ns)):
            raise s1.Blocked('E1_P0_SOURCE_IDENTITY_CHANGED: '+rel)
        checkpoint=local/f'{pid}_night{night:02d}.json'
        data=None
        if checkpoint.is_file():
            try:
                old=json.loads(checkpoint.read_text(encoding='utf-8'))
                identity=old['input_identity']
                candidate=old['metrics']
                candidate_hash=hashlib.sha256(json.dumps(candidate,sort_keys=True,
                    separators=(',',':')).encode('utf-8')).hexdigest()
                if (old['version']==E1_VERSION and identity==
                        [expected,stat.st_size,stat.st_mtime_ns]
                        and old.get('metrics_sha256')==candidate_hash):
                    data=candidate;reused+=1
            except (OSError,ValueError,TypeError,KeyError):pass
        if data is None:
            data=gravity_qc_file(path)
            # Reject a concurrent modification of the verified raw input.
            st2=path.stat()
            if (st2.st_size,st2.st_mtime_ns)!=(stat.st_size,stat.st_mtime_ns):
                raise s1.Failed('E1_SOURCE_CHANGED_DURING_READ: '+rel)
            metrics_digest=hashlib.sha256(json.dumps(data,sort_keys=True,
                separators=(',',':')).encode('utf-8')).hexdigest()
            s1.atomic_write(checkpoint,json.dumps(dict(version=E1_VERSION,
                input_identity=[expected,stat.st_size,stat.st_mtime_ns],
                metrics=data,metrics_sha256=metrics_digest),
                sort_keys=True,separators=(',',':'))+'\n')
        results.append(dict(participant_id=pid,night_index=night,**data))
        if i%10==0 or i==len(t01_rows):
            print(f'T02_A2_E1_PROGRESS={i}/{len(t01_rows)} reused={reused}',flush=True)
    heads=['participant_id','night_index','raw_total_rows','raw_valid_samples',
           'norm_p5_g','norm_median_g','norm_p95_g','quiet_5s_bins',
           'quiet_z_dominant_5s_bins','quiet_z_dominant_fraction','e1_night_pass']
    s1.write_csv(out/'e1_gravity_by_night.csv',heads,results)
    status=gate(results)
    rates=[r['quiet_z_dominant_fraction'] for r in results if r['quiet_z_dominant_fraction'] is not None]
    quiet=sum(r['quiet_5s_bins'] for r in results)
    dominant=sum(r['quiet_z_dominant_5s_bins'] for r in results)
    summary=dict(**status,e1_manifest_sha256=s1.sha256(out/'e1_gravity_by_night.csv'),
         quiet_5s_bins=quiet,quiet_z_dominant_bins=dominant,
         quiet_z_dominant_fraction_all=(dominant/quiet if quiet else None),
         quiet_z_dominant_fraction_night_p5=(float(np.percentile(rates,5)) if rates else None),
         quiet_z_dominant_fraction_night_median=(float(np.median(rates)) if rates else None),
         quiet_z_dominant_fraction_night_p95=(float(np.percentile(rates,95)) if rates else None))
    s1.atomic_write(out/'e1_gravity_summary.json',json.dumps(summary,sort_keys=True,indent=2)+'\n')
    return summary
