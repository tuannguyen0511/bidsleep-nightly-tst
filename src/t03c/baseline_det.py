"""T03-C-A1 deterministic copy of T03's S4 baseline_nights.

CORRECTION of hash-seed-sensitive reduction order, not a method change.
T03's frozen src/t03/runner.py remains byte-for-byte unchanged.
"""
from collections import defaultdict
import numpy as np
from src.t03 import inputs as io3


def baseline_nights(nights,fold_by_pid):
    """Per-person mean EEG fraction within outer TRAIN, never held-out people."""
    by=defaultdict(list)
    for r in nights:by[r['participant_id']].append(r)
    io3.ensure(set(by)<=set(fold_by_pid),'T03_BASELINE_PARTICIPANT_NOT_IN_SPLIT')
    result=[]
    for k in range(5):
        train=sorted(pid for pid in by if fold_by_pid[pid]!=k)  # A1: ordered list, not set
        io3.ensure(train,'T03_BASELINE_EMPTY_OUTER_TRAIN')
        rate={pid:float(np.mean([r['TST_EEG_min']/r['window_length_min'] for r in by[pid]])) for pid in train}
        factor=float(np.mean([rate[pid] for pid in sorted(rate)]))  # A1: stable reduction
        for pid,items in sorted(by.items()):  # A1: stable output row order
            if fold_by_pid[pid]!=k:continue
            for r in items:
                new={**r,'TST_watch_min':float(r['window_length_min']*factor),'model':'WINDOW_BASELINE'}
                new['error_min']=new['TST_watch_min']-r['TST_EEG_min']
                new['SE_watch']=factor
                result.append(new)
    io3.ensure(len(result)==len(nights),'T03_BASELINE_EPOCH_COUNT')
    return result
