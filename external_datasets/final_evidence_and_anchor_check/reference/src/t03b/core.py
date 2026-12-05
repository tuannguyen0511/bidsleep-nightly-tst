"""Deterministic numerical core. All results EXPLORATORY (2026-11-22)."""
from __future__ import annotations
from collections import defaultdict
import numpy as np

class Blocked(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise Blocked('T03B_' + reason)


def rmse_w(k, bias, variance_between_error, variance_within_watch):
    k = np.asarray(k, dtype=float)
    require(np.all(np.isfinite(k)) and np.all(k > 0), 'INVALID_NUMBER_OF_NIGHTS')
    require(all(np.isfinite([bias, variance_between_error, variance_within_watch])) and
            variance_between_error >= 0 and variance_within_watch >= 0, 'INVALID_W_VARIANCES')
    return np.sqrt(bias*bias + variance_between_error + variance_within_watch/k)


def rmse_e(k, variance_within_eeg):
    k = np.asarray(k, dtype=float)
    require(np.all(np.isfinite(k)) and np.all(k > 0), 'INVALID_NUMBER_OF_NIGHTS')
    require(np.isfinite(variance_within_eeg) and variance_within_eeg >= 0, 'INVALID_E_VARIANCE')
    return np.sqrt(variance_within_eeg/k)


def k_eeg_to_target(target, variance_within_eeg):
    """Minimum positive integer k, or None if target=0 and EEG variance >0."""
    require(np.isfinite(target) and target >= 0, 'K_TARGET_INVALID')
    require(np.isfinite(variance_within_eeg) and variance_within_eeg >= 0, 'K_EEG_VAR_INVALID')
    if variance_within_eeg == 0:
        return 1
    if target == 0:
        return None
    # Guard rounding at an exact integer boundary.
    candidate=max(1,int(np.ceil(variance_within_eeg/(target*target))))
    while candidate > 1 and rmse_e(candidate-1,variance_within_eeg)<=target:
        candidate-=1
    while rmse_e(candidate,variance_within_eeg)>target:
        candidate+=1
    return candidate


def curve_from_variances(bias, between_error, within_watch, within_eeg, ks=range(1,15)):
    ks=np.asarray(list(ks),dtype=int)
    floor=float(np.sqrt(bias*bias+between_error))
    w=rmse_w(ks,bias,between_error,within_watch)
    e=rmse_e(ks,within_eeg)
    threshold3=float(rmse_w(np.asarray(3),bias,between_error,within_watch))
    return {'bias_min':float(bias),'between_error_var_min2':float(between_error),
            'within_watch_var_min2':float(within_watch),'within_eeg_var_min2':float(within_eeg),
            'between_error_sd_min':float(np.sqrt(between_error)),'floor_rmse_min':floor,
            'kstar_e_to_w3':k_eeg_to_target(threshold3,within_eeg),
            'kstar_e_to_wfloor':k_eeg_to_target(floor,within_eeg),
            'ks':ks.tolist(),'rmse_watch':w.tolist(),'rmse_eeg':e.tolist()}


def night_person_tables(night_rows):
    by=defaultdict(list)
    for r in night_rows:
        by[str(r['participant_id'])].append(r)
    for pid in by:
        by[pid].sort(key=lambda r:int(r['night_index']))
        require(len({int(x['night_index']) for x in by[pid]})==len(by[pid]), 'DUPLICATE_NIGHT')
    require(len(by)==47 and sum(map(len,by.values()))==237,'ALL_COHORT_WRONG')
    return dict(sorted(by.items()))


def empirical_k(nights):
    """Paired Wk/Ek against the common EEG night 4+ reference for 41 participants."""
    from src.t03 import statistics as stats
    by=night_person_tables(nights)
    people={p:seq for p,seq in by.items() if len(seq)>=4}
    require(len(people)==41,'MAIN_COHORT_NOT_41')
    result=[]
    for k in (1,2,3):
        person=[]
        for pid,rows in sorted(people.items()):
            ref=float(np.mean([float(r['TST_EEG_min']) for r in rows[3:]]))
            person.append((pid,np.mean([float(r['TST_watch_min']) for r in rows[:k]]),
                           np.mean([float(r['TST_EEG_min']) for r in rows[:k]]),ref))
        vals=np.asarray([p[1:] for p in person],dtype=float)
        mae_w=float(np.mean(abs(vals[:,0]-vals[:,2])))
        mae_e=float(np.mean(abs(vals[:,1]-vals[:,2])))
        rng=np.random.default_rng(20261121)
        dw=[];de=[]
        for _ in range(2000):
            draw=vals[rng.integers(0,len(vals),len(vals))]
            dw.append(float(np.mean(abs(draw[:,0]-draw[:,2]))))
            de.append(float(np.mean(abs(draw[:,1]-draw[:,2]))))
        w_ci=np.percentile(dw,[2.5,97.5]);e_ci=np.percentile(de,[2.5,97.5])
        result.append({'k':k,'n_participants':len(person),
                       'MAE_Wk_min':mae_w,'MAE_Wk_ci_low':w_ci[0],'MAE_Wk_ci_high':w_ci[1],
                       'MAE_Ek_min':mae_e,'MAE_Ek_ci_low':e_ci[0],'MAE_Ek_ci_high':e_ci[1],
                       'analysis':'EXPLORATORY'})
    return result


def song_4_to_2(stage):
    """Published SLAMSS class order 0=Wake, 1=Light, 2=Deep, 3=REM."""
    v=np.asarray(stage,dtype=int)
    require(np.isin(v,[0,1,2,3]).all(),'SONG_STAGE_OUT_OF_RANGE')
    return (v!=0).astype(np.int8)
