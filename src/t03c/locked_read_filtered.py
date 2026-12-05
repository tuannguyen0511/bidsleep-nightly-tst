from pathlib import Path
import numpy as np
import pandas as pd
SEARCH_END=57600.0
def require(ok,reason):
    if not ok: raise RuntimeError(reason)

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
