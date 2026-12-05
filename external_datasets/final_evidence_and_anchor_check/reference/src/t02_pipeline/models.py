"""Inner-fold-only training, selection and sealed predictions. No outer scoring."""
from __future__ import annotations
import itertools
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, cohen_kappa_score, confusion_matrix
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def rolling_features(epoch:dict, window:int)->pd.DataFrame:
    """Trailing fixed width, never crosses a night or uses labels as predictors."""
    if window<1:raise ValueError('FEATURE_WINDOW_INVALID')
    n=len(epoch['hr_count'])
    norm=np.asarray(epoch['accel_norm_mean'],float)
    sd=np.asarray(epoch['accel_norm_sd'],float)
    hr=np.asarray(epoch['hr_median'],float)
    hm=np.asarray(epoch['hr_mad'],float)
    ac=np.asarray(epoch['accel_count'],float)
    hc=np.asarray(epoch['hr_count'],float)
    df=pd.DataFrame(dict(a_mean=norm,a_sd=sd,hr_median=hr,hr_mad=hm,
                         a_missing=(ac==0).astype(float),hr_missing=(hc==0).astype(float)))
    out=pd.DataFrame(index=np.arange(n))
    for col in df.columns:
        s=df[col]
        out[f'{col}_median']=s.rolling(window, min_periods=1).median()
        out[f'{col}_mad']=(s-s.rolling(window,min_periods=1).median()).abs().rolling(window,min_periods=1).median()
    out['hr_slope']=(df.hr_median-df.hr_median.shift(window-1 if window>1 else 1))/max(1,window-1)
    out['a_slope']=(df.a_mean-df.a_mean.shift(window-1 if window>1 else 1))/max(1,window-1)
    return out.replace([np.inf,-np.inf],np.nan)


def columns_for_model(model:str, df:pd.DataFrame):
    if model=='M1':return [c for c in df.columns if c.startswith('a_')]
    if model=='M2':return list(df.columns)
    if model=='B0':return ['a_mean_median']
    raise ValueError('UNKNOWN_MODEL')


def fit_model(model:str,X:pd.DataFrame,y:np.ndarray,params:dict):
    if len(np.unique(y))<2:raise ValueError('INNER_TRAIN_SINGLE_CLASS')
    if model=='B0':
        col=X['a_mean_median'].to_numpy(float)
        v=col[np.isfinite(col)]
        if len(v)==0:raise ValueError('B0_NO_VALID_ACTIVITY')
        return dict(kind='B0',cutoff=float(np.percentile(v,params['b0_quantile'])))
    imp=SimpleImputer(strategy='median',keep_empty_features=True)
    estimator=Pipeline([('imputer',imp),('scaler',StandardScaler()),
                       ('clf',LogisticRegression(C=float(params['C']),max_iter=600,
                                                  solver='liblinear',random_state=int(params['seed'])))])
    estimator.fit(X,y)
    return estimator


def predict_probs(model:str,trained,X:pd.DataFrame):
    if model=='B0':
        v=X['a_mean_median'].to_numpy(float)
        return np.where(np.isfinite(v)&(v<=trained['cutoff']),1.,0.)
    return trained.predict_proba(X)[:,1]


def smooth_binary(a:np.ndarray,window:int,groups:np.ndarray):
    """Within-night trailing majority; no group boundary crossover."""
    a=np.asarray(a,dtype=np.int8)
    if window<=1:return a.copy()
    out=np.zeros_like(a)
    for _,ix in pd.Series(np.arange(len(a))).groupby(pd.Series(groups),sort=False):
        ids=ix.to_numpy(dtype=np.int64)
        z=pd.Series(a[ids],dtype=float).rolling(window,min_periods=1).mean().to_numpy()
        out[ids]=(z>=0.5).astype(np.int8)
    return out


def epoch_metrics(y,yp):
    cm=confusion_matrix(y,yp,labels=[0,1])
    tn,fp,fn,tp=cm.ravel()
    return dict(accuracy=float(accuracy_score(y,yp)),
                sensitivity=float(tp/(tp+fn)) if (tp+fn)>0 else float('nan'),
                specificity=float(tn/(tn+fp)) if (tn+fp)>0 else float('nan'),
                f1=float(f1_score(y,yp,zero_division=0)),
                kappa=float(cohen_kappa_score(y,yp,labels=[0,1])))


def tune_inner(train:pd.DataFrame,model:str,config:dict,outer:int):
    """The only scoring function; caller must supply outer-training rows exclusively."""
    y=train['y'].to_numpy(int)
    groups=train['participant_id'].to_numpy(str)
    fold_n=int(config['folds']['inner'])
    if len(np.unique(groups))<fold_n:raise ValueError('INSUFFICIENT_INNER_GROUPS')
    groupkf=GroupKFold(n_splits=fold_n)
    params=[]
    if model=='B0':
        for q,smooth in itertools.product(config['models']['b0_activity_threshold_quantiles'],config['models']['smoothing_epochs']):
            params.append(dict(b0_quantile=q,smooth=int(smooth),threshold=.5,seed=config['folds']['seed']))
    else:
        for C,threshold,smooth in itertools.product(config['models']['regularization_C'],
                      config['models']['probability_thresholds'],config['models']['smoothing_epochs']):
            params.append(dict(C=float(C),threshold=float(threshold),smooth=int(smooth),seed=config['folds']['seed']))
    if not params:raise ValueError('EMPTY_LOCKED_PARAM_GRID')
    cols=columns_for_model(model,train)
    best=None
    for p in params:
        scores=[]
        for ti,vi in groupkf.split(train,y,groups):
            if set(groups[ti])&set(groups[vi]):raise RuntimeError('INNER_GROUP_LEAKAGE')
            fitted=fit_model(model,train.iloc[ti][cols],y[ti],p)
            prob=predict_probs(model,fitted,train.iloc[vi][cols])
            pred=smooth_binary((prob>=p['threshold']).astype(np.int8),p['smooth'],
                               train.iloc[vi]['night_key'].to_numpy(str))
            scores.append(epoch_metrics(y[vi],pred))
        means={k:float(np.nanmean([s[k] for s in scores])) for k in scores[0]}
        rec=dict(model=model,outer_fold=outer,**means,params=p)
        if best is None or (rec['f1'],-len(str(p)))>(best['f1'],-len(str(best['params']))):best=rec
    return best


def fit_for_prediction(train:pd.DataFrame,model:str,params:dict):
    return fit_model(model,train[columns_for_model(model,train)],train['y'].to_numpy(int),params)


def predict_only(target:pd.DataFrame,model:str,trained,params:dict):
    X=target[columns_for_model(model,target)]
    probs=predict_probs(model,trained,X)
    return smooth_binary((probs>=params['threshold']).astype(np.int8),params['smooth'],
                         target['night_key'].to_numpy(str)),probs


def split_participants(nights_per_person:dict[str,int],seed:int,folds:int=5):
    """Deterministic greedy count balancing, without reference labels or endpoints."""
    rng=np.random.default_rng(int(seed))
    people=sorted(nights_per_person)
    if len(people)<folds:raise ValueError('INSUFFICIENT_OUTER_PEOPLE')
    shuffled=rng.permutation(len(people))
    order=sorted((people[i] for i in shuffled),key=lambda p:-nights_per_person[p])
    totals=[0]*folds;groups=[[] for _ in range(folds)]
    for pid in order:
        pos=min(range(folds),key=lambda k:(totals[k],len(groups[k]),k))
        groups[pos].append(pid);totals[pos]+=nights_per_person[pid]
    return {pid:i+1 for i,g in enumerate(groups) for pid in g}


def assert_train_test_isolation(train:pd.DataFrame,test:pd.DataFrame):
    if set(train.participant_id)&set(test.participant_id):
        raise ValueError('OUTER_TRAIN_TEST_GROUP_OVERLAP')
    return True
