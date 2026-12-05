"""Pure numerical and scope primitives for T03-C; declared exploratory 2026-11-23."""
from __future__ import annotations
import collections
import numpy as np

SEED=20261121
NBOOT=2000
MARGINS=(10.,15.,20.,30.)
DECLARATION='EXPLORATORY (declared after unblinding on 2026-11-23)'

class Blocked(RuntimeError):pass

def require(test,reason):
    if not bool(test):raise Blocked('T03C_'+reason)

def c2_from_draws(point,draws,n_people,analysis,source):
    d=np.asarray(draws,dtype=float)
    require(len(d)==NBOOT and np.isfinite(d).all(),'C2_BOOTSTRAP_COUNT_OR_NONFINITE_'+analysis)
    ci90=np.percentile(d,[5,95]);ci95=np.percentile(d,[2.5,97.5]);
    one=float(np.mean(d>=15.))
    row={'analysis':DECLARATION,'status':'COMPUTED','cohort':analysis,'source':source,'n_participants':n_people,
         'DELTA3_min':float(point),'ci90_low':float(ci90[0]),'ci90_high':float(ci90[1]),
         'ci95_low':float(ci95[0]),'ci95_high':float(ci95[1]),
         'one_sided_upper95_min':float(ci90[1]),
         'p_bootstrap_one_sided_H0_delta_ge_15':one,
         'margin_infimum_strict_min':float(ci95[1]),'bootstrap_replicates':len(d)}
    for m in MARGINS:
        row['ci95_vs_'+str(int(m))+'min']='COMPLETELY_BELOW' if ci95[1]<m else 'CONTAINS_OR_ABOVE'
    return row

def boot_person_rows(person_rows,n=NBOOT,seed=SEED):
    """Use unchanged T03 subject-level sampler, never nights."""
    from src.t03.statistics import person_bootstrap
    return person_bootstrap(person_rows,n,seed)

def compare_accepted_m2(draws,accepted,precision=.015):
    """Test accepted CI rounded to 2 decimals. Reject substantive mismatches."""
    d=np.asarray(draws,dtype=float)
    lo,hi=np.percentile(d,[2.5,97.5])
    require(abs(lo-float(accepted[0]))<=precision and abs(hi-float(accepted[1]))<=precision,
            'C2_M2_ACCEPTED_CI_NOT_REPRODUCED')
    return float(lo),float(hi)

def ensure_disjoint(train,test):
    require(not set(train)&set(test),'OUTER_TRAIN_TEST_ID_LEAKAGE')
    require(bool(train) and bool(test),'EMPTY_PARTICIPANT_SPLIT')

def paired_reference_stats(pairs):
    """Rows are participant / night reference pairs, in minutes. No model fitting."""
    d=np.asarray([r['difference_min'] for r in pairs],dtype=float)
    require(len(d)==237 and np.isfinite(d).all(),'C3_EXPECTED_237_NIGHTS')
    mean=float(np.mean(d));sd=float(np.std(d,ddof=1))
    return {'bias_min':mean,'SD_min':sd,'MAE_min':float(np.mean(abs(d))),
            'LoA_lower_min':mean-1.96*sd,'LoA_upper_min':mean+1.96*sd,
            'n_nights':len(d),'n_participants':len({r['participant_id'] for r in pairs})}

def label_concordance(expert,dreem):
    from src.t03.statistics import epoch_metrics
    a=np.asarray(expert,dtype=np.int8);b=np.asarray(dreem,dtype=np.int8)
    require(a.shape==b.shape,'REFERENCE_LABEL_GRID_MISMATCH')
    m=(a>=0)&(b>=0)
    require(m.any(),'REFERENCE_NO_JOINT_VALID_EPOCH')
    out=epoch_metrics(a[m],b[m])
    out['agreement']=float(np.mean(a[m]==b[m]));out['n_paired_epochs']=int(m.sum())
    return out

