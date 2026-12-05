"""Walch input adapter only. Does not modify published counts/features/classifiers.

Native motion: [Unix seconds,x,y,z]; HR: [Unix seconds,bpm].
Output times are seconds since main watch-only HDCZA start, never PSG/label start.
"""
from __future__ import annotations
import numpy as np
from .core import require

def adapt_motion_hr(motion,heart,t0,window_start,window_end):
    motion=np.asarray(motion,dtype=float);heart=np.asarray(heart,dtype=float)
    require(motion.ndim==2 and motion.shape[1]==4,'WALCH_MOTION_FOUR_COLUMNS')
    require(heart.ndim==2 and heart.shape[1]==2,'WALCH_HEART_TWO_COLUMNS')
    require(np.isfinite(motion).all() and np.isfinite(heart).all(),'WALCH_SENSOR_NONFINITE')
    require(np.isfinite([t0,window_start,window_end]).all() and window_end>window_start,
            'WALCH_WATCH_ONLY_WINDOW_INVALID')
    require(t0==window_start,'WALCH_T0_NOT_WATCH_WINDOW_START')
    require(np.all(np.diff(motion[:,0])>0) and np.all(np.diff(heart[:,0])>0),
            'WALCH_SOURCE_TIMESTAMP_ORDER')
    mo=motion[(motion[:,0]>=window_start)&(motion[:,0]<window_end)].copy()
    hr=heart[(heart[:,0]>=window_start)&(heart[:,0]<window_end)].copy()
    require(len(mo)>=2 and len(hr)>=2,'WALCH_NO_JOINT_SENSORS')
    mo[:,0]-=t0;hr[:,0]-=t0
    require(np.all(np.diff(mo[:,0])>0) and np.all(np.diff(hr[:,0])>0),'WALCH_ADAPTER_TIME_ORDER')
    require(np.all(mo[:,0]>=0) and np.all(hr[:,0]>=0),'WALCH_NEGATIVE_WATCH_TIME')
    return {'motion':mo,'heart_rate':hr,'count_motion_before':len(motion),
            'count_motion_after':len(mo),'count_hr_before':len(heart),'count_hr_after':len(hr)}

def adapt_labels(epoch_start_utc,binary,watch_t0):
    times=np.asarray(epoch_start_utc,dtype=float)
    y=np.asarray(binary,dtype=np.int8)
    require(times.ndim==1 and len(times)==len(y),'WALCH_LABEL_LENGTH_MISMATCH')
    require(np.allclose(np.diff(times),30.,rtol=0,atol=1e-5),'WALCH_LABEL_NOT_30S')
    require(np.isin(y,[-1,0,1]).all(),'WALCH_LABEL_CLASS_UNKNOWN')
    return np.column_stack([times-float(watch_t0),y])

def published_window_index_audit(module_file):
    """Immutable upstream source audit: scalar window selection requires Director ruling.

    A numeric proof on a two-point synthetic window is included in unit tests.
    """
    from pathlib import Path
    code=Path(module_file).read_text(encoding='utf-8')
    return 'return indices_in_range[0][0]' in code
