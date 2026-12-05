"""Numerical routines for the prespecified endpoints (no scientific interpretation)."""
from __future__ import annotations
import warnings
import hashlib,json,os
from pathlib import Path
import numpy as np
from scipy.stats import linregress,t as student_t
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

class StatisticalFailure(RuntimeError): pass


def compare_bounds(lo,hi,margin):
    if hi<margin:return 'CI_COMPLETELY_BELOW'
    if lo>margin:return 'CI_COMPLETELY_ABOVE'
    return 'CI_CONTAINS'


def interval(draws):
    v=np.asarray(draws,dtype=float)
    if not len(v) or not np.isfinite(v).all():raise StatisticalFailure('BOOTSTRAP_NONFINITE_OR_EMPTY')
    lo,hi=np.percentile(v,[2.5,97.5]);return float(lo),float(hi)


def primary_from_person(person_rows):
    """Paired subject-level aggregation. Rows already contain first three nights and reference."""
    if not person_rows:raise StatisticalFailure('EMPTY_COHORT')
    w3=np.asarray([float(r['W3']) for r in person_rows]);e3=np.asarray([float(r['E3']) for r in person_rows]);ref=np.asarray([float(r['Ref']) for r in person_rows]);w1=np.asarray([float(r['W1']) for r in person_rows])
    return {'MAE_W3':float(np.mean(np.abs(w3-ref))),
            'MAE_E3':float(np.mean(np.abs(e3-ref))),
            'DELTA3':float(np.mean(np.abs(w3-ref)-np.abs(e3-ref))),
            'MAE_W1':float(np.mean(np.abs(w1-ref))),
            'BIAS_W3_REF':float(np.mean(w3-ref))}


def person_bootstrap(person_rows,n,seed):
    """Each replicate resamples participants, never nights or epochs."""
    vals=np.asarray([[r['W3'],r['E3'],r['Ref'],r['W1']] for r in person_rows],dtype=float)
    if vals.ndim!=2 or vals.shape[1]!=4:raise StatisticalFailure('PRIMARY_BOOT_SHAPE')
    rng=np.random.default_rng(seed)
    rows=[]
    for b in range(n):
        sample=vals[rng.integers(0,len(vals),size=len(vals))]
        w3,e3,ref,w1=sample.T
        mae_w3=float(np.mean(abs(w3-ref)));mae_e3=float(np.mean(abs(e3-ref)))
        mae_w1=float(np.mean(abs(w1-ref)))
        rows.append({'draw':b,'MAE_W3':mae_w3,'MAE_E3':mae_e3,'DELTA3':mae_w3-mae_e3,
                     'MAE_W1':mae_w1,'RATIO_W3_W1':mae_w3/mae_w1 if mae_w1>0 else float('nan')})
    return rows


def epoch_metrics(truth,pred):
    y=np.asarray(truth,dtype=np.int8);p=np.asarray(pred,dtype=np.int8)
    if len(y)!=len(p) or not len(y) or not np.isin(y,[0,1]).all() or not np.isin(p,[0,1]).all():
        raise StatisticalFailure('EPOCH_METRIC_INVALID_INPUT')
    tn,fp,fn,tp=map(int,confusion_matrix(y,p,labels=[0,1]).ravel())
    f=f1_score(y,p,average=None,labels=[0,1],zero_division=0)
    k=float(cohen_kappa_score(y,p,labels=[0,1]))
    if not np.isfinite(k):raise StatisticalFailure('KAPPA_UNDEFINED')
    return {'n_epochs':len(y),'F1_Sleep':float(f[1]),'F1_Wake':float(f[0]),
            'macro_F1':float((f[0]+f[1])/2.),'sensitivity_sleep':tp/(tp+fn) if tp+fn else None,
            'specificity_wake':tn/(tn+fp) if tn+fp else None,'kappa':k}


def kappa_wss(k):
    if k is None or not np.isfinite(k):return 'NOT_AVAILABLE'
    if k>=.75:return 'GE_0.75'
    if .55<=k<=.70:return '0.55_TO_0.70'
    if k<.35:return 'LT_0.35'
    return 'BETWEEN_BANDS'


def ba_statistics(x,y):
    x=np.asarray(x,dtype=float);y=np.asarray(y,dtype=float)
    if len(x)<3 or len(x)!=len(y):raise StatisticalFailure('BA_INSUFFICIENT_PAIRS')
    diff=x-y;avg=(x+y)/2
    bias=float(np.mean(diff));sd=float(np.std(diff,ddof=1))
    trend=linregress(avg,diff)
    if len(avg)<3 or not np.isfinite(trend.stderr):raise StatisticalFailure('BA_TREND_UNDEFINED')
    crit=float(student_t.ppf(.975,len(avg)-2))
    return {'n':len(x),'bias':bias,'loa_lower':bias-1.96*sd,'loa_upper':bias+1.96*sd,
            'trend_slope':float(trend.slope),'trend_slope_ci_low':float(trend.slope-crit*trend.stderr),
            'trend_slope_ci_high':float(trend.slope+crit*trend.stderr),
            'trend_intercept':float(trend.intercept)}


def mixedlm_icc(person_groups):
    """REML via statsmodels MixedLM; each repeated participant is one random intercept."""
    import pandas as pd
    import statsmodels.formula.api as smf
    rows=[{'person':str(k),'value':float(v)} for k,seq in person_groups.items() for v in seq]
    if len(rows)<4 or len(person_groups)<2:raise StatisticalFailure('LMM_TOO_FEW_GROUPS')
    df=pd.DataFrame(rows)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='.*boundary.*')
        warnings.filterwarnings('ignore',message='.*singular.*')
        try:
            fit=smf.mixedlm('value ~ 1',data=df,groups=df['person']).fit(reml=True,method=['lbfgs','powell'],disp=False,maxiter=2000)
        except Exception as ex:raise StatisticalFailure('LMM_FIT_EXCEPTION: '+type(ex).__name__) from ex
    if not fit.converged:raise StatisticalFailure('LMM_NOT_CONVERGED')
    vg=float(fit.cov_re.iloc[0,0]);ve=float(fit.scale)
    if not np.isfinite([vg,ve]).all() or min(vg,ve)<0 or vg+ve<=0:raise StatisticalFailure('LMM_VARIANCE_INVALID')
    return {'ICC':vg/(vg+ve),'variance_person':vg,'variance_residual':ve,
            'converged':bool(fit.converged),'n_observations':len(df),'n_participants':len(person_groups)}


def bootstrap_lmm(person_groups,n,seed,progress=None,checkpoint=None):
    """Person-level resampling with an input-locked incremental checkpoint.

    Each resampled copy gets its own random-intercept group ID. Every replicate
    is fitted by the same statsmodels MixedLM REML routine as the main estimate.
    """
    pids=sorted(person_groups)
    token=hashlib.sha256(json.dumps({'groups':{k:list(map(float,person_groups[k])) for k in pids},
                   'bootstrap_n':n,'seed':seed},sort_keys=True,separators=(',',':')).encode()).hexdigest()
    previous=[]
    path=Path(checkpoint) if checkpoint is not None else None
    if path is not None and path.exists():
        payload=json.loads(path.read_text(encoding='utf8'))
        if payload['input_sha256']!=token or len(payload['ICC'])>n:
            raise StatisticalFailure('LMM_BOOTSTRAP_CHECKPOINT_INPUT_CONFLICT')
        previous=[float(x) for x in payload['ICC']]
        if not np.isfinite(previous).all():raise StatisticalFailure('LMM_BOOTSTRAP_CHECKPOINT_NONFINITE')
    rng=np.random.default_rng(seed)
    result=[]
    for b in range(n):
        choices=rng.integers(0,len(pids),size=len(pids))
        if b<len(previous):
            result.append(previous[b]);continue
        sampled={f'bootstrap_{j}':person_groups[pids[i]] for j,i in enumerate(choices)}
        result.append(mixedlm_icc(sampled)['ICC'])
        if path is not None and ((b+1)%25==0 or b+1==n):
            path.parent.mkdir(parents=True,exist_ok=True)
            blob=(json.dumps({'input_sha256':token,'ICC':result},sort_keys=True,separators=(',',':'))+'\n').encode('utf8')
            pending=path.with_name(path.name+'.t03_pending')
            with pending.open('wb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
            os.replace(pending,path)
        if progress and ((b+1)%100==0 or b+1==n):progress(b+1,n)
    return result
