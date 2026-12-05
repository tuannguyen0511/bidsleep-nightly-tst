"""Frozen A4 features, computed only from raw watch signals.

Training labels never enter the feature calculation or primary window definition.
No clock time, epoch position or night-level reference aggregates enter models.
"""
from __future__ import annotations
import warnings
from pathlib import Path
import numpy as np
import pandas as pd
from .hdcza import raw_xyz_to_5s, _iter_motion_chunks

FEATURES=[]
for w in (11,31):
    for kind in ('act','dz'):
        for measure in ('median','mad','max'):
            FEATURES.append(f'{kind}_{w}_{measure}')
for w in (11,31):
    for measure in ('median','mad','slope','missing'):
        FEATURES.append(f'hr_rel_{w}_{measure}')
assert len(FEATURES)==20
M1_INDICES=list(range(12))
M2_INDICES=list(range(20))


def epoch_enmo(motion_path:Path, start:float, n:int, separator=',')->np.ndarray:
    """Mean max(||a||-1,0) per 30-s epoch; individual samples, not mean norm."""
    if n<=0:raise ValueError('EPOCH_RANGE_EMPTY')
    sums=np.zeros(n,dtype=np.float64);counts=np.zeros(n,dtype=np.int64)
    for raw,_,_ in _iter_motion_chunks(motion_path,separator,180000):
        if len(raw)==0:continue
        ix=np.floor((raw[:,0]-start)/30).astype(np.int64)
        keep=(ix>=0)&(ix<n)
        if not np.any(keep):continue
        ix=ix[keep]; norm=np.linalg.norm(raw[keep,1:4],axis=1)
        vals=np.maximum(norm-1.,0.)
        sums+=np.bincount(ix,weights=vals,minlength=n)
        counts+=np.bincount(ix,minlength=n)
    res=np.full(n,np.nan,dtype=np.float64)
    np.divide(sums,counts,out=res,where=counts>0)
    return res


def epoch_hr_mean(hr_path:Path, start:float,n:int,separator=',')->np.ndarray:
    sums=np.zeros(n,dtype=float);counts=np.zeros(n,dtype=np.int64)
    for part in pd.read_csv(hr_path,header=None,names=['t','hr'],sep=separator,
                            dtype=str,encoding='utf-8-sig',chunksize=120000):
        data=part.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
        valid=np.isfinite(data).all(axis=1)
        t=data[valid,0]; v=data[valid,1]
        ix=np.floor((t-start)/30.).astype(np.int64)
        keep=(ix>=0)&(ix<n)
        sums+=np.bincount(ix[keep],weights=v[keep],minlength=n)
        counts+=np.bincount(ix[keep],minlength=n)
    result=np.full(n,np.nan,dtype=float)
    np.divide(sums,counts,out=result,where=counts>0)
    return result


def epoch_dz(motion_path:Path,start:float,n:int,separator=',')->np.ndarray:
    angle,present=raw_xyz_to_5s(motion_path,start,start+30*n,separator=separator)
    changes=np.full(len(angle),np.nan)
    valid=present[1:]&present[:-1]&np.isfinite(angle[1:])&np.isfinite(angle[:-1])
    tmp=np.abs(np.diff(angle))
    changes[1:][valid]=tmp[valid]
    epoch_ix=np.arange(len(changes))//6
    good=np.isfinite(changes)&(epoch_ix<n)
    sums=np.bincount(epoch_ix[good],weights=changes[good],minlength=n)
    counts=np.bincount(epoch_ix[good],minlength=n)
    result=np.full(n,np.nan,dtype=float)
    np.divide(sums,counts,out=result,where=counts>0)
    return result


def centered_statistics(x:np.ndarray,width:int):
    a=np.asarray(x,dtype=float)
    if width%2!=1 or width<1:raise ValueError('WINDOW_MUST_BE_POSITIVE_ODD')
    if not len(a):return tuple(np.empty(0) for _ in range(3))
    half=width//2
    padded=np.pad(a,(half,half),constant_values=np.nan)
    view=np.lib.stride_tricks.sliding_window_view(padded,width)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
        med=np.nanmedian(view,axis=1)
        mad=np.nanmedian(np.abs(view-med[:,None]),axis=1)
        maximum=np.nanmax(view,axis=1)
    return med,mad,maximum


def centered_hr(x:np.ndarray,width:int):
    a=np.asarray(x,dtype=float)
    n=len(a);h=width//2
    if width%2!=1 or width<1:raise ValueError('WINDOW_MUST_BE_POSITIVE_ODD')
    if not n:return tuple(np.empty(0) for _ in range(4))
    pad=np.pad(a,(h,h),constant_values=np.nan)
    view=np.lib.stride_tricks.sliding_window_view(pad,width)
    med,mad,_=centered_statistics(a,width)
    valid=np.isfinite(view)
    # Padded samples are excluded from the denominator, not treated as missing HR.
    point=np.arange(n)[:,None]+np.arange(width)[None,:]-h
    supported=(point>=0)&(point<n)
    missing=np.count_nonzero(supported&~valid,axis=1)/np.maximum(1,supported.sum(axis=1))
    # OLS predictor is position in the 30-s epoch grid, in minutes.
    time=np.broadcast_to(np.arange(width,dtype=float)[None,:]*.5,view.shape)
    count=valid.sum(axis=1)
    mean_t=np.divide((time*valid).sum(axis=1),count,out=np.zeros(n),where=count>0)
    mean_y=np.divide(np.where(valid,view,0.).sum(axis=1),count,out=np.zeros(n),where=count>0)
    deviation=np.where(valid,time-mean_t[:,None],0.)
    numerator=(deviation*np.where(valid,view-mean_y[:,None],0.)).sum(axis=1)
    denominator=np.square(deviation).sum(axis=1)
    slope=np.full(n,np.nan)
    np.divide(numerator,denominator,out=slope,where=(count>=2)&(denominator>0))
    return med,mad,slope,missing


def centered_window_features(act:np.ndarray,dz:np.ndarray,hr_rel:np.ndarray)->np.ndarray:
    """Exactly 20 features, in FEATURES order, with boundary truncation."""
    if len(act)!=len(dz) or len(act)!=len(hr_rel):raise ValueError('ARRAY_LENGTHS_DIFFER')
    cols=[]
    for width in (11,31):
        for signal in (act,dz):cols.extend(centered_statistics(signal,width))
    for width in (11,31):cols.extend(centered_hr(hr_rel,width))
    result=np.column_stack(cols)
    if result.shape!=(len(act),20):raise AssertionError('FEATURE_COUNT_NOT_20')
    return result


def feature_packet(utc:np.ndarray,act:np.ndarray,dz:np.ndarray,hr:np.ndarray,
                   window_start:float,window_end:float,baseline:float|None=None):
    """Features are computed after clipping to the specified watch-only window.

    HR-relative center is always from the primary window, including when
    computing the label-defined sensitivity feature packet.
    """
    utc=np.asarray(utc,dtype=float)
    select=(utc>=window_start-1e-6)&(utc+30<=window_end+1e-6)
    if baseline is None:
        hr_primary=np.asarray(hr,dtype=float)[select]
        finite=hr_primary[np.isfinite(hr_primary)]
        baseline=float(np.median(finite)) if len(finite) else np.nan
    relative=np.asarray(hr,dtype=float)[select]-baseline
    X=centered_window_features(np.asarray(act)[select],np.asarray(dz)[select],relative)
    return utc[select],X,baseline,select
