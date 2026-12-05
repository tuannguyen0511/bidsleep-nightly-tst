"""Deterministic night-recording HDCZA. No stage labels enter this module."""
from __future__ import annotations
import hashlib
import math
from pathlib import Path
import numpy as np

STEP = 5.0


def pad_seed(pid: str, night_index: int) -> int:
    payload = f'NCHU_5090_A02-T02-A1|{pid}|{int(night_index)}'.encode('utf8')
    return int.from_bytes(hashlib.sha256(payload).digest()[:4], 'big')


def simulated_pad(pid: str, night_index: int, n: int = 1080, noise: float = 10.0):
    """Independent reproducible 90-minute windows, each 5 s sample."""
    rng = np.random.default_rng(pad_seed(pid, night_index))
    t = np.arange(2*n, dtype=np.float64)*STEP
    values = 40*np.sin(2*np.pi*t/900.0)+rng.normal(0, noise, len(t))
    return values[:n], values[n:]


def clamp_threshold(raw: float) -> tuple[float, str]:
    if not np.isfinite(raw):
        raise ValueError('NO_FINITE_REAL_THRESHOLD')
    if raw < .13: return .13, 'THRESHOLD_CLAMPED_LOW'
    if raw > .50: return .50, 'THRESHOLD_CLAMPED_HIGH'
    return raw, 'NONE'


def blocks_above_strict(mask: np.ndarray, step: float = STEP, minimum: float = 1800):
    """Half-open [start,end) in bin units; strict duration > 1800 s."""
    v = np.pad(np.asarray(mask, dtype=bool), (1, 1), constant_values=False)
    starts = np.where(np.diff(v.astype(np.int8)) == 1)[0]
    ends = np.where(np.diff(v.astype(np.int8)) == -1)[0]
    return [(int(a),int(b)) for a,b in zip(starts,ends) if (b-a)*step > minimum]


def join_blocks_strict(blocks: list[tuple[int,int]], step: float = STEP, gap:float=3600):
    if not blocks: return []
    blocks = sorted(blocks)
    out = [blocks[0]]
    for start,end in blocks[1:]:
        prev_start,prev_end = out[-1]
        if (start-prev_end)*step < gap:
            out[-1]=(prev_start,max(prev_end,end))
        else:out.append((start,end))
    return out


def smooth_change(angle_5s: np.ndarray, available: np.ndarray) -> np.ndarray:
    import pandas as pd
    angle = np.asarray(angle_5s, dtype=np.float64)
    valid = np.asarray(available, dtype=bool) & np.isfinite(angle)
    prior = np.roll(angle,1)
    consecutive = valid & np.roll(valid,1)
    consecutive[0]=False
    delta=np.full(len(angle),np.nan)
    delta[consecutive]=np.abs(angle[consecutive]-prior[consecutive])
    # Explicit 5-minute trailing rolling median, 60 5-second bins.
    smooth=pd.Series(delta).rolling(window=60,min_periods=1).median().to_numpy()
    smooth[~valid]=np.nan
    if len(smooth) and valid[0]:
        smooth[0] = 0.0
    return smooth


def classify_window(angle_5s: np.ndarray, available: np.ndarray, pid: str,
                    night_index: int, step: float = STEP, change_override=None,
                    pad_noise: float = 10.0):
    """Main decision depends on watch motion and fixed identifiers, never EEG/Dreem.

    Simulated pads are constructed and used as nonrest barriers, but excluded from P10.
    Missing real 5-s bins are invalid. No movement may be imputed into a gap.
    """
    angle=np.asarray(angle_5s,dtype=np.float64)
    present=np.asarray(available,dtype=bool) & np.isfinite(angle)
    if len(angle)!=len(present):raise ValueError('ACCEL_LENGTH_MISMATCH')
    before,after=simulated_pad(pid,night_index,noise=pad_noise)
    # Deterministic noise perturbation is isolated to simulated boundary records.
    if len(before)!=1080 or len(after)!=1080:raise ValueError('PAD_LENGTH_INVALID')
    smoothed=smooth_change(angle,present) if change_override is None else np.asarray(change_override,dtype=float)
    if len(smoothed)!=len(angle):raise ValueError('CHANGE_LENGTH_MISMATCH')
    source=smoothed[present & np.isfinite(smoothed)]
    if not len(source):
        return dict(start_bin=None,end_bin=None,threshold_raw=None,threshold=None,clamp='NONE',no_window=True,
                    real_5s_bins=len(angle),valid_5s_bins=int(present.sum()))
    raw=float(np.percentile(source,10))*15
    threshold,flag=clamp_threshold(raw)
    # Synthetic pads are by design classified as motion, never as inactivity.
    active=np.concatenate([np.zeros(len(before),dtype=bool),
                           (smoothed<threshold) & present,
                           np.zeros(len(after),dtype=bool)])
    blocks=join_blocks_strict(blocks_above_strict(active,step,1800),step,3600)
    if not blocks:
        return dict(start_bin=None,end_bin=None,threshold_raw=raw,threshold=threshold,clamp=flag,no_window=True,
                    real_5s_bins=len(angle),valid_5s_bins=int(present.sum()))
    start,end=sorted(blocks,key=lambda x:(-(x[1]-x[0]),x[0]))[0]
    start=max(0,start-len(before));end=min(len(angle),end-len(before))
    if end<=start:
        return dict(start_bin=None,end_bin=None,threshold_raw=raw,threshold=threshold,clamp=flag,no_window=True,
                    real_5s_bins=len(angle),valid_5s_bins=int(present.sum()))
    return dict(start_bin=start,end_bin=end,threshold_raw=raw,threshold=threshold,clamp=flag,no_window=False,
                real_5s_bins=len(angle),valid_5s_bins=int(present.sum()))


def _iter_motion_chunks(motion_csv: Path, separator: str, chunksize: int):
    """Yield finite numeric source rows, preserving source order and their counts.

    Real-world CSV metadata/non-numeric rows are quantified, never used as
    accelerometer observations. No source file is written or reordered.
    """
    import pandas as pd
    if not Path(motion_csv).is_file():
        raise ValueError('MOTION_SOURCE_MISSING')
    for chunk in pd.read_csv(motion_csv, header=None, names=['t', 'x', 'y', 'z'],
                             sep=separator, dtype=str, chunksize=chunksize,
                             encoding='utf-8-sig'):
        if chunk.shape[1] != 4:
            raise ValueError('MOTION_SCHEMA_INVALID')
        values=chunk.apply(pd.to_numeric, errors='coerce').to_numpy(dtype=np.float64)
        valid=np.isfinite(values).all(axis=1)
        yield values[valid], int(len(values)), int((~valid).sum())


def _angle_from_raw_xyz(raw: np.ndarray) -> np.ndarray:
    """5 s trailing medians of x/y/z in timestamp order, then z-angle."""
    import pandas as pd
    idx=pd.to_datetime(raw[:,0],unit='s',utc=True)
    med=pd.DataFrame(raw[:,1:4],index=idx,columns=['x','y','z']).rolling(
        '5s', min_periods=1).median().to_numpy(dtype=np.float64)
    return np.degrees(np.arctan2(med[:,2],np.sqrt(med[:,0]**2+med[:,1]**2)))


def raw_xyz_to_5s(motion_csv:Path, first_utc:float, search_end_utc:float,
                  separator=',', audit_info=None, chunksize:int=180000):
    """Watch-only 5-second time-series construction with timestamp-order audit.

    The HDCZA rolling-median operation is by UTC timestamp, not CSV row number.
    For an anomalously ordered source, all finite rows are stably indexed by
    timestamp in volatile memory. No raw sample is removed or transformed and
    no change is made to the scientifically locked HDCZA parameters.

    `audit_info` is an optional mutable dictionary for non-outcome provenance.
    """
    n=int(math.ceil((search_end_utc-first_utc)/STEP))
    if n<1 or n>11520:raise ValueError('SEARCH_LENGTH_INVALID')
    if chunksize<1:raise ValueError('MOTION_CHUNKSIZE_INVALID')
    totals=np.zeros(n,dtype=np.float64)
    counts=np.zeros(n,dtype=np.int64)
    lookback=np.empty((0,4),dtype=np.float64)
    last_time=float('-inf')
    seen=0; invalid=0; backwards=0; max_reversal=0.; first_example=None

    for a,total,bad in _iter_motion_chunks(motion_csv,separator,chunksize):
        seen+=total;invalid+=bad
        if not len(a):continue
        ts=a[:,0]
        neg=np.flatnonzero(np.diff(ts)<0)
        if len(neg):
            backwards+=int(len(neg))
            magnitude=np.max(ts[neg]-ts[neg+1])
            max_reversal=max(max_reversal,float(magnitude))
            if first_example is None:
                j=int(neg[0]);first_example=[float(ts[j]),float(ts[j+1])]
        if ts[0]<last_time:
            backwards+=1
            max_reversal=max(max_reversal,float(last_time-ts[0]))
            if first_example is None:first_example=[float(last_time),float(ts[0])]
        last_time=float(ts[-1])
        # Preserve the fast streaming route for chronologically indexed sources.
        # If disorder is found later, the entire result is reconstructed below.
        if backwards:continue
        sub=a[(ts>=first_utc-5)&(ts<search_end_utc)]
        if not len(sub):continue
        full=np.concatenate((lookback,sub),axis=0) if len(lookback) else sub
        angle=_angle_from_raw_xyz(full)
        # Retained lookback rows provide context only: NEVER aggregate them twice.
        t=sub[:,0]
        ang=angle[len(full)-len(sub):]
        bins=np.floor((t-first_utc)/STEP).astype(np.int64)
        good=np.isfinite(ang)&(bins>=0)&(bins<n)
        np.add.at(totals,bins[good],ang[good])
        np.add.at(counts,bins[good],1)
        lookback=full[full[:,0]>=float(full[-1,0])-5].copy()

    if backwards:
        # Time-based median requires timestamp order. Stable time indexing is a
        # technical representation, never a modification to the read-only raw.
        relevant=[]
        for a,_,_ in _iter_motion_chunks(motion_csv,separator,chunksize):
            if len(a):
                keep=(a[:,0]>=first_utc-5)&(a[:,0]<search_end_utc)
                if keep.any():relevant.append(a[keep])
        totals.fill(0.0);counts.fill(0)
        if relevant:
            sorted_data=np.concatenate(relevant,axis=0)
            # mergesort retains original source order for exact duplicate times.
            sorted_data=sorted_data[np.argsort(sorted_data[:,0],kind='stable')]
            angle=_angle_from_raw_xyz(sorted_data)
            t=sorted_data[:,0]
            bins=np.floor((t-first_utc)/STEP).astype(np.int64)
            good=np.isfinite(angle)&(bins>=0)&(bins<n)
            np.add.at(totals,bins[good],angle[good])
            np.add.at(counts,bins[good],1)
    if audit_info is not None:
        audit_info.update(raw_rows=seen,nonfinite_rows=invalid,
                          timestamp_reversals=backwards,
                          maximum_backward_seconds=max_reversal,
                          first_reversal=first_example,
                          chronological_reindex_applied=bool(backwards),
                          input_sorted_ascending=not bool(backwards),
                          source_untouched=True)
    out=np.full(n,np.nan,dtype=float)
    available=counts>0
    out[available]=totals[available]/counts[available]
    return out,available


def no_long_gap_in_p10(present:np.ndarray, gap_bins:int=60):
    """Mark all gaps invalid; explicitly detect those strictly >5 minutes."""
    bad=~np.asarray(present,dtype=bool)
    v=np.pad(bad,(1,1),constant_values=False).astype('int8')
    st=np.where(np.diff(v)==1)[0];en=np.where(np.diff(v)==-1)[0]
    return [(int(s),int(e)) for s,e in zip(st,en) if e-s>gap_bins]
