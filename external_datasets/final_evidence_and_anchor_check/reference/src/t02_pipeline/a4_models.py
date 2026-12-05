"""Nested participant-level selection and inner-only metrics for A02-T02-A4.

There is deliberately no function accepting outer reference labels for scoring.
Only sealed, label-free target prediction consumes outer held-out features.
"""
from __future__ import annotations
import itertools
import json
import warnings
from dataclasses import dataclass
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import confusion_matrix,cohen_kappa_score,f1_score
from sklearn.model_selection import KFold,StratifiedKFold
from .a4_features import M1_INDICES,M2_INDICES
from .stage1 import Blocked

MODELS=('B0','M1','M2')


def accepted_groups(windows:list[dict]):
    from collections import Counter
    c=Counter(r['participant_id'] for r in windows
              if r['valid_expert']=='YES' and not int(r['no_window']) and not int(r['window_overlap']))
    return dict(sorted(c.items()))


def participant_folds(counts:dict[str,int],cfg:dict):
    names=np.asarray(sorted(counts))
    strata=np.asarray(['LE3' if counts[p]<=3 else 'EQ4' if counts[p]==4 else 'GE5' for p in names])
    if len(names)<5:raise Blocked('OUTER_INSUFFICIENT_PARTICIPANTS')
    # Source may have fewer than five people in one stratum; the exact
    # specified splitter is still used, with its warning promoted to a gate.
    if any(0<n<5 for n in [sum(strata==x) for x in ('LE3','EQ4','GE5')]):
        raise Blocked('OUTER_STRATUM_BELOW_FIVE: DIRECTOR_REVIEW_REQUIRED')
    folds={}
    for k,(_,test) in enumerate(StratifiedKFold(n_splits=5,shuffle=True,
                   random_state=cfg['outer']['seed']).split(names,strata)):
        for i in test:folds[str(names[i])]=k
    if len(folds)!=len(names):raise RuntimeError('OUTER_MISSING_PARTICIPANT')
    return folds


def inner_participant_folds(outer_train_people,fold_k:int,cfg:dict,external=False):
    people=np.asarray(sorted(outer_train_people))
    n=5 if external else 4
    seed=cfg['external_inner']['seed'] if external else cfg['outer']['seed']+int(fold_k)
    if len(people)<n:raise Blocked('INNER_INSUFFICIENT_PARTICIPANTS')
    fold_map={}
    for inner,(_,valid_ix) in enumerate(KFold(n_splits=n,shuffle=True,random_state=seed).split(people)):
        for i in valid_ix:fold_map[str(people[i])]=inner
    if len(fold_map)!=len(people):raise RuntimeError('INNER_SPLIT_INCOMPLETE')
    return fold_map


def participant_disjoint(folds:dict,train_people:set,valid_people:set,outer_test_people:set):
    if train_people&valid_people or (train_people|valid_people)&outer_test_people:
        raise Blocked('T8_PARTICIPANT_LEAKAGE')
    if (train_people|valid_people)!=set(folds):raise Blocked('T8_INNER_COVERAGE_FAILURE')


def impute_fit(X):
    X=np.asarray(X,dtype=np.float64)
    finite=np.where(np.isfinite(X),X,np.nan)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',message='All-NaN slice encountered',category=RuntimeWarning)
        med=np.nanmedian(finite,axis=0)
    if not np.isfinite(med).all():raise Blocked('OUTER_OR_INNER_TRAIN_ALL_MISSING_FEATURE')
    return med


def fit_lr(train_X,train_y,model,C):
    cols=M1_INDICES if model=='M1' else M2_INDICES
    X=np.asarray(train_X,dtype=float)[:,cols]
    y=np.asarray(train_y,dtype=np.int8)
    if set(np.unique(y))!={0,1}:raise Blocked('TRAIN_SINGLE_CLASS')
    med=impute_fit(X)
    X=np.where(np.isfinite(X),X,med[None,:])
    scaler=StandardScaler()
    X=scaler.fit_transform(X)
    lr=LogisticRegression(penalty='l2',solver='lbfgs',max_iter=2000,
                          class_weight=None,C=float(C))
    with warnings.catch_warnings(record=True) as seen:
        warnings.simplefilter('always',ConvergenceWarning)
        lr.fit(X,y)
    if any(issubclass(w.category,ConvergenceWarning) for w in seen) or np.any(lr.n_iter_>=2000):
        raise Blocked('LOGISTIC_NONCONVERGENCE_AFTER_2000_ITER')
    return (med,scaler,lr,cols)


def predict_lr(fitted,X):
    med,scaler,lr,cols=fitted
    A=np.asarray(X,dtype=float)[:,cols]
    A=np.where(np.isfinite(A),A,med[None,:])
    return lr.predict_proba(scaler.transform(A))[:,1]


def b0_threshold(records,quantile:float):
    values=[]
    for r in records:
        v=r['primary_act'][r['primary_y']>=0]
        values.append(v[np.isfinite(v)])
    valid=np.concatenate(values) if values else np.empty(0)
    if not len(valid):raise Blocked('B0_NO_ACTIVITY_TRAIN_SAMPLES')
    return float(np.quantile(valid,quantile))


def training_xy(records,model):
    X=[];y=[]
    for r in records:
        mask=r['primary_y']>=0
        if np.any(mask):
            X.append(r['primary_X'][mask]);y.append(r['primary_y'][mask])
    if not X:raise Blocked('NO_UNMASKED_TRAIN_EPOCHS')
    return np.concatenate(X),np.concatenate(y)


def smooth(yhat,width:int):
    a=np.asarray(yhat,dtype=np.int8)
    if width==1:return a.copy()
    if width not in (3,5,7):raise ValueError('SMOOTHING_NOT_APPROVED')
    from pandas import Series
    v=Series(a).rolling(width,center=True,min_periods=1).median().to_numpy()
    return (v>=.5).astype(np.int8)


def metrics(y,yp):
    y=np.asarray(y,dtype=int);yp=np.asarray(yp,dtype=int)
    if not len(y):raise Blocked('EMPTY_INNER_VALIDATION_EPOCHS')
    tn,fp,fn,tp=confusion_matrix(y,yp,labels=[0,1]).ravel()
    def safe(a,b):return float(a/b) if b else None
    f1_w=float(f1_score(y,yp,labels=[0,1],average=None,zero_division=0)[0])
    f1_s=float(f1_score(y,yp,labels=[0,1],average=None,zero_division=0)[1])
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning)
        kappa=float(cohen_kappa_score(y,yp,labels=[0,1]))
    if not np.isfinite(kappa):kappa=None
    return {'accuracy':float((tp+tn)/len(y)),
            'sensitivity':safe(tp,tp+fn),'specificity':safe(tn,tn+fp),
            'macro_f1':(f1_w+f1_s)/2,
            'f1_sleep':f1_s,'f1_wake':f1_w,
            'kappa':kappa}


def score_validation(records,probabilities,threshold:float,smoothing:int,is_b0=False):
    truth=[];estimated=[]
    for r,p in zip(records,probabilities):
        pred=smooth((np.asarray(p)<threshold) if is_b0 else
                    (np.asarray(p)>=threshold),smoothing)
        mask=r['primary_y']>=0
        truth.extend(r['primary_y'][mask].tolist())
        estimated.extend(pred[mask].tolist())
    return metrics(truth,estimated)


def param_grid(model,cfg):
    if model=='B0':
        return [dict(quantile=q,smoothing=s) for q,s in
                itertools.product(cfg['b0_act_quantiles'],cfg['smoothing_epochs'])]
    return [dict(C=C,threshold=t,smoothing=s) for C,t,s in
            itertools.product(cfg['logreg_C'],cfg['probability_thresholds'],cfg['smoothing_epochs'])]


def ranking(params,score,model):
    # Higher score, smaller C, shorter smoothing, closest threshold to 0.50.
    if model=='B0':return (score,-params['smoothing'],-params['quantile'])
    return (score,-params['C'],-params['smoothing'],-abs(params['threshold']-.5),-params['threshold'])


def tune(records:list,group_map:dict[str,int],model:str,cfg:dict,outer_fold:int,
         outer_test:set|None=None):
    outer_test=outer_test or set()
    groups=set(group_map)
    if groups & outer_test:raise Blocked('T8_TEST_IDS_ENTERED_INNER')
    n_folds=len(set(group_map.values()))
    if set(group_map.values())!=set(range(n_folds)):raise ValueError('INNER_FOLD_IDS_NOT_CONTIGUOUS')
    contexts=[]
    for idx in range(n_folds):
        trainpeople={x for x,v in group_map.items() if v!=idx}
        valpeople={x for x,v in group_map.items() if v==idx}
        participant_disjoint(group_map,trainpeople,valpeople,outer_test)
        tr=[r for r in records if r['pid'] in trainpeople]
        va=[r for r in records if r['pid'] in valpeople]
        y=np.concatenate([r['primary_y'][r['primary_y']>=0] for r in va]) if va else np.empty(0)
        if not np.any(y==0):raise Blocked(f'INNER_VALIDATION_NO_WAKE outer={outer_fold} inner={idx}')
        if not tr or not va:raise Blocked('INNER_EMPTY_GROUP_DATA')
        contexts.append((idx,tr,va))
    scores_by_param={json.dumps(p,sort_keys=True):[] for p in param_grid(model,cfg)}
    params_lookup={json.dumps(p,sort_keys=True):p for p in param_grid(model,cfg)}
    if model=='B0':
        for idx,tr,va in contexts:
            raw=[r['primary_X'][:,0] for r in va]
            for key,p in params_lookup.items():
                cutoff=b0_threshold(tr,p['quantile'])
                source=np.concatenate([r['primary_X'][r['primary_y']>=0,0] for r in tr])
                usable=source[np.isfinite(source)]
                if not len(usable):raise Blocked('B0_NO_TRAINING_MEDIAN')
                fill=float(np.median(usable))
                corrected=[np.where(np.isfinite(v),v,fill) for v in raw]
                m=score_validation(va,corrected,cutoff,p['smoothing'],is_b0=True)
                scores_by_param[key].append((idx,m))
    else:
        for idx,tr,va in contexts:
            X,y=training_xy(tr,model)
            for C in cfg['logreg_C']:
                fitted=fit_lr(X,y,model,C)
                probs=[predict_lr(fitted,r['primary_X']) for r in va]
                for t,s in itertools.product(cfg['probability_thresholds'],cfg['smoothing_epochs']):
                    p=dict(C=C,threshold=t,smoothing=s)
                    key=json.dumps(p,sort_keys=True)
                    scores_by_param[key].append((idx,score_validation(va,probs,t,s)))
    selected=None;winning=None
    for key,rows in scores_by_param.items():
        if len(rows)!=n_folds:raise RuntimeError('INNER_RESULT_MISSING_FOLD')
        mean=float(np.mean([row['macro_f1'] for _,row in rows]))
        p=params_lookup[key];rank=ranking(p,mean,model)
        if winning is None or rank>winning:
            winning=rank;selected=(p,rows,mean)
    p,rows,mean=selected
    return {'model':model,'outer_fold':outer_fold,'params':p,'mean_macro_f1':mean,
            'inner_rows':rows,'n_folds':n_folds}


def choose_model(results,cfg):
    means={m:float(np.mean([r['mean_macro_f1'] for r in results if r['model']==m])) for m in MODELS}
    top=max(MODELS,key=lambda m:means[m])
    best=means[top]
    for m in MODELS:
        if means[m]>=best or best-means[m]<cfg['simpler_model_margin_strict']:
            return m,means
    return top,means
