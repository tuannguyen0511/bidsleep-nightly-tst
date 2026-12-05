"""B1b: train-only nested HistGradientBoosting classifier and 61-epoch features."""
from __future__ import annotations
import hashlib, itertools, json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from src.t02_pipeline import a4_features as ft, a4_models as mm
from .core import require

GB_GRID={"learning_rate":[0.05,0.1],"max_leaf_nodes":[15,31],"max_iter":[200,400]}


def with_61(utc, act, dz, hr, left, right, baseline=None):
    """Same clipping and HR-relative reference as A4; append 10 statistics."""
    epochs,x20,median,mask=ft.feature_packet(utc,act,dz,hr,left,right,baseline)
    a=np.asarray(act,dtype=float)[mask];z=np.asarray(dz,dtype=float)[mask]
    r=np.asarray(hr,dtype=float)[mask]-median
    cols=[]
    for v in (a,z):cols.extend(ft.centered_statistics(v,61))
    cols.extend(ft.centered_hr(r,61))
    x61=np.column_stack(cols) if len(epochs) else np.empty((0,10),dtype=float)
    ans=np.concatenate((x20,x61),axis=1)
    require(ans.shape==(len(epochs),30),'GB_FEATURE_COUNT_NOT_30')
    return epochs,ans,median,mask


def fit(train,learning_rate,max_leaf_nodes,max_iter,seed=20261121):
    X=[];y=[]
    for r in train:
        valid=np.asarray(r['primary_y'])>=0
        if valid.any():
            X.append(np.asarray(r['primary_XB'],dtype=float)[valid]);y.append(r['primary_y'][valid])
    require(bool(X),'GB_TRAIN_WITHOUT_EPOCHS')
    Y=np.concatenate(y)
    require(set(np.unique(Y))=={0,1},'GB_SINGLE_CLASS_TRAIN')
    V=np.nan_to_num(np.concatenate(X),nan=np.nan,posinf=np.nan,neginf=np.nan)
    clf=HistGradientBoostingClassifier(learning_rate=float(learning_rate),
             max_leaf_nodes=int(max_leaf_nodes),max_iter=int(max_iter),
             random_state=int(seed),early_stopping=False)
    clf.fit(V,Y)
    return clf


def predict(clf,X):
    V=np.asarray(X,dtype=float)
    V=np.nan_to_num(V,nan=np.nan,posinf=np.nan,neginf=np.nan)
    return clf.predict_proba(V)[:,1]


def rank(params,macro):
    """A4-style parsimony: smaller model first, then shorter smoothing,
    then threshold nearest 0.50. Outer-test scores never enter ranking."""
    return (float(macro),-int(params['max_leaf_nodes']),
            -int(params['max_iter']),-float(params['learning_rate']),
            -int(params['smoothing']),-abs(float(params['threshold'])-.5),
            -float(params['threshold']))


def tune(records,inner,outer_test,thresholds,smoothings,seed=20261121):
    train_people=set(inner);test_people=set(outer_test)
    require(not(train_people&test_people),'GB_OUTER_TEST_ENTERED_INNER')
    require(set(inner.values())==set(range(4)),'GB_INNER_FOLD_GRID')
    all_params=list(itertools.product(GB_GRID['learning_rate'],GB_GRID['max_leaf_nodes'],GB_GRID['max_iter']))
    mean_scores={}
    for inner_fold in range(4):
        t_people={x for x in inner if inner[x]!=inner_fold}
        v_people={x for x in inner if inner[x]==inner_fold}
        require(not(t_people & v_people) and not((t_people|v_people)&test_people),'GB_T3_T8_LEAK')
        train=[r for r in records if r['pid'] in t_people]
        valid=[r for r in records if r['pid'] in v_people]
        require(bool(train) and bool(valid),'GB_INNER_EMPTY')
        require(any(np.any(np.asarray(r['primary_y'])==0) for r in valid),'GB_INNER_NO_WAKE')
        for lr,leaf,iters in all_params:
            clf=fit(train,lr,leaf,iters,seed)
            probs=[predict(clf,r['primary_XB']) for r in valid]
            for threshold,smoothing in itertools.product(thresholds,smoothings):
                param={'learning_rate':float(lr),'max_leaf_nodes':int(leaf),'max_iter':int(iters),
                       'threshold':float(threshold),'smoothing':int(smoothing)}
                k=json.dumps(param,sort_keys=True,separators=(',',':'))
                score=mm.score_validation(valid,probs,threshold,smoothing)['macro_f1']
                mean_scores.setdefault(k,[]).append(float(score))
    require(len(mean_scores)==8*len(thresholds)*len(smoothings),'GB_GRID_INCOMPLETE')
    ranked=[]
    for k,scores in mean_scores.items():
        require(len(scores)==4,'GB_MISSING_INNER_FOLD')
        param=json.loads(k);val=float(np.mean(scores))
        ranked.append((rank(param,val),param,scores,val))
    ranked.sort(key=lambda x:x[0],reverse=True)
    _,params,scores,mean=ranked[0]
    return {'params':params,'inner_macro_f1':mean,'inner_scores':scores,
            'inner_n':4,'grid_candidates':len(mean_scores)}


def predict_records(clf,records,params):
    ans=[]
    for record in records:
        for kind in ('primary','sensitivity'):
            X=record[kind+'_XB'];utc=record[kind+'_epoch']
            if not len(utc):continue
            prob=predict(clf,X)
            estimated=mm.smooth((prob>=params['threshold']).astype(np.int8),params['smoothing'])
            ans.extend({'participant_id':record['pid'],'night_index':int(record['night_index']),
                        'epoch_utc':float(time),'window_type':('watch_primary' if kind=='primary' else 'dreem_sensitivity'),
                        'p_sleep':float(p),'pred_sleep':int(pred),'analysis':'EXPLORATORY'}
                       for time,p,pred in zip(utc,prob,estimated))
    return ans
