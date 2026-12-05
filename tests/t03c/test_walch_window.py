"""A2: test the actual pinned upstream methods, no copied feature logic.
Run with --checkout and --lock from the project's actual .venv_t02.
"""
from __future__ import annotations
import argparse
import importlib.metadata as metadata
import inspect
import json
import sys
from pathlib import Path

COMMIT = 'c357a9a26bdb26c3ca0c25fe3df374fdefe92564'
SEED = 20261121


def pin(lock, name):
    aliases = {name.lower().replace('_','-')}
    hits=[]
    for line in Path(lock).read_text(encoding='utf-8-sig').splitlines():
        s=line.strip()
        if '==' not in s or s.startswith('#'):
            continue
        package, version=s.split('==',1)
        if package.strip().lower().replace('_','-') in aliases:
            hits.append(version.split('#',1)[0].strip())
    if len(hits)!=1:
        raise RuntimeError(f'LOCK_PIN_NOT_UNIQUE {name}: {hits}')
    return hits[0]


def check(ok, text):
    if not ok:
        raise AssertionError(text)


def audit(checkout, lock):
    import numpy as np
    version = metadata.version('numpy')
    locked = pin(lock,'numpy')
    print(f'WALCH_NUMPY_INSTALLED={version} WALCH_NUMPY_LOCKED={locked}',flush=True)
    check(version==locked and np.__version__==locked,'NUMPY_LOCK_MISMATCH')
    checkout=Path(checkout).resolve()
    sys.path.insert(0,str(checkout))
    from source.preprocessing.epoch import Epoch
    from source.preprocessing.activity_count.activity_count_feature_service import ActivityCountFeatureService as AC
    from source.preprocessing.heart_rate.heart_rate_feature_service import HeartRateFeatureService as HR
    from source.preprocessing.activity_count.activity_count_collection import ActivityCountCollection
    from source.preprocessing.heart_rate.heart_rate_collection import HeartRateCollection
    from source.preprocessing.time.time_based_feature_service import TimeBasedFeatureService
    from source.preprocessing.activity_count.activity_count_service import ActivityCountService
    from source import utils
    for obj in [Epoch,AC,HR,ActivityCountCollection,HeartRateCollection,TimeBasedFeatureService,ActivityCountService,utils]:
        check(Path(inspect.getfile(obj)).resolve().is_relative_to(checkout),'UPSTREAM_IMPORT_ORIGIN_MISMATCH '+str(obj))
    stamps=np.arange(2000,dtype=float)
    ep=Epoch(timestamp=385.,index=0)
    expected=np.flatnonzero((stamps>100.)&(stamps<700.))
    result={}
    for name, service in [('activity_count',AC),('heart_rate',HR)]:
        idx=service.get_window(stamps,ep)
        evidence={'type':type(idx).__name__,'ndim':int(np.ndim(idx)),'values':np.asarray(idx).tolist()}
        print('WALCH_WINDOW_EVIDENCE='+json.dumps({'feature':name,**evidence},sort_keys=True),flush=True)
        check(isinstance(idx,np.ndarray) and idx.ndim==1,name+' NOT_1D_NDARRAY')
        check(len(idx)==len(expected)==599,name+' COUNT_MISMATCH')
        check(int(idx[0])==101 and int(idx[-1])==699 and np.array_equal(idx,expected),name+' INDEX_MISMATCH')
        result[name]={'type':type(idx).__name__,'ndim':idx.ndim,'count':len(idx),'first':int(idx[0]),'last':int(idx[-1])}
    print('WALCH_WINDOW_INDEX=PASS',flush=True)
    # Nonstationary signals ensure that full-window and one-sample features differ.
    t=stamps
    counts=10.0 + .00005*t*t + 3*np.sin(t/30.)
    hr=60.+(2.+.008*t)*np.sin(t/17.)+2*np.sin(t/53.)
    epochs=[Epoch(timestamp=float(x),index=i) for i,x in enumerate([385,685,985,1285,1585])]
    cc=ActivityCountCollection(subject_id='synthetic',data=np.column_stack([t,counts]))
    hc=HeartRateCollection(subject_id='synthetic',data=np.column_stack([t,hr]))
    cf=np.asarray(AC.build_from_collection(cc,epochs),dtype=float).reshape(-1)
    hf=np.asarray(HR.build_from_collection(hc,epochs),dtype=float).reshape(-1)
    ti,ci=AC.interpolate(cc)
    ht,hi=HR.interpolate_and_normalize(hc)
    single_count=[];single_hr=[]
    for e in epochs:
        index=int(np.argmin(np.abs(ti-e.timestamp)))
        hindex=int(np.argmin(np.abs(ht-e.timestamp)))
        single_count.append(float(np.asarray(AC.get_feature(ci[index:index+1])).reshape(-1)[0]))
        single_hr.append(float(np.asarray(HR.get_feature(hi[hindex:hindex+1])).reshape(-1)[0]))
    evidence={'count_full':cf.tolist(),'count_single':single_count,'hr_std_full':hf.tolist(),'hr_std_single':single_hr}
    print('WALCH_BUILD_EVIDENCE='+json.dumps(evidence,sort_keys=True),flush=True)
    for name,full,single in [('count',cf,single_count),('hr_std',hf,single_hr)]:
        check(full.shape==(len(epochs),) and np.all(np.isfinite(full)),name+' INVALID_FEATURES')
        check(np.ptp(full)>1e-8,name+' FEATURES_CONSTANT')
        check(not np.any(np.isclose(full,single,atol=1e-10,rtol=1e-10)),name+' SINGLE_SAMPLE_FEATURE')
    result['build_from_collection']=evidence
    print('WALCH_BUILD_FROM_COLLECTION=PASS',flush=True)
    return {'status':'UPSTREAM_WINDOW_VERIFIED_FULL','commit':COMMIT,'numpy':version,'numpy_lock':locked,'window_tests':result}, (Epoch, TimeBasedFeatureService, utils, ActivityCountService)


def compatibility(checkout, api):
    # Do not shim np.math, replace constructors, or alter dependency versions.
    import numpy as np
    import traceback
    from sklearn.base import clone
    from source.constants import Constants
    Epoch,TimeBasedFeatureService,utils,ActivityCountService=api
    errors=[]; records={}
    try:
        cosine=TimeBasedFeatureService.build_cosine([Epoch(0,0),Epoch(30,1),Epoch(60,2)])
        check(len(cosine)==3 and np.all(np.isfinite(cosine)),'COSINE_INVALID')
        records['cosine']=np.asarray(cosine).tolist()
        print('WALCH_DEFAULT_COSINE=PASS',flush=True)
    except Exception as e:
        traceback.print_exc()
        errors.append({'path':'source/preprocessing/time/time_based_feature_service.py','stage':'build_cosine','exception':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()})
        print('WALCH_DEFAULT_COSINE=FAIL '+type(e).__name__+': '+str(e),flush=True)
    try:
        attributed=utils.get_classifiers()
        names=[a.name for a in attributed]
        check(names==['Random Forest','Logistic Regression','k-Nearest Neighbors','Neural Net'],'CLASSIFIER_LIST_MISMATCH')
        details=[]
        # Genuine tiny fit of the upstream constructor, with only the approved seed.
        rng=np.random.default_rng(SEED)
        X=rng.normal(size=(80,3)); y=np.tile([0,1],40)
        for a in attributed:
            model=clone(a.classifier); params=model.get_params(deep=False)
            if 'random_state' in params and params['random_state'] is None:
                model.set_params(random_state=SEED)
            model.fit(X,y)
            prob=model.predict_proba(X[:4])
            check(prob.shape==(4,2) and np.all(np.isfinite(prob)),'CLASSIFIER_PROBA_INVALID '+a.name)
            details.append({'name':a.name,'params':model.get_params(deep=False),'classes':model.classes_.tolist()})
        records['classifier_defaults']=details
        print('WALCH_UPSTREAM_CLASSIFIERS=PASS count=4',flush=True)
    except Exception as e:
        traceback.print_exc()
        errors.append({'path':'source/utils.py','stage':'get_classifiers_or_fit','exception':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()})
        print('WALCH_UPSTREAM_CLASSIFIERS=FAIL '+type(e).__name__+': '+str(e),flush=True)
    # The published Python count path writes an untracked file in its own scratch checkout.
    try:
        out=Path(Constants.CROPPED_FILE_PATH).resolve()
        check(out.is_relative_to(Path(checkout).resolve()),'COUNT_OUTPUT_OUTSIDE_CHECKOUT')
        out.mkdir(parents=True,exist_ok=True)
        sid='A02_A2_SYNTHETIC_ONLY'
        target=Path(ActivityCountService.get_cropped_file_path(sid))
        check(not target.exists(),'SYNTHETIC_COUNT_OUTPUT_CONFLICT')
        t=np.arange(0.,120.,1/50)
        motion=np.column_stack([t, np.zeros(len(t)),np.zeros(len(t)),1+0.4*np.sin(2*np.pi*5*t)])
        ActivityCountService.build_activity_counts_without_matlab(sid,motion)
        arr=np.loadtxt(target,delimiter=',',ndmin=2)
        check(arr.shape[1]==2 and arr.shape[0]>1 and np.all(np.isfinite(arr)),'PUBLISHED_COUNTS_INVALID')
        records['published_counts']={'shape':list(arr.shape),'finite':True}
        print('WALCH_PUBLISHED_PYTHON_COUNTS=PASS',flush=True)
    except Exception as e:
        traceback.print_exc()
        errors.append({'path':'source/preprocessing/activity_count/activity_count_service.py','stage':'build_activity_counts_without_matlab','exception':type(e).__name__,'message':str(e),'traceback':traceback.format_exc()})
        print('WALCH_PUBLISHED_PYTHON_COUNTS=FAIL '+type(e).__name__+': '+str(e),flush=True)
    return records,errors


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkout',type=Path,required=True);p.add_argument('--lock',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);a=p.parse_args()
    try:
        evidence,api=audit(a.checkout,a.lock)
    except Exception as e:
        import traceback;traceback.print_exc()
        evidence={'status':'UPSTREAM_DEPENDENCY_MISSING' if isinstance(e,ModuleNotFoundError) else 'WALCH_WINDOW_ENV_MISMATCH','exception':type(e).__name__,'message':str(e),'numpy':metadata.version('numpy') if 'numpy' in sys.modules else 'NOT_VERIFIED'}
        rc=30
    else:
        details,errors=compatibility(a.checkout,api)
        evidence.update({'compatibility':details,'compatibility_errors':errors,'upstream_unchanged':True})
        rc=30 if errors else 0
    with a.audit.open('x',encoding='utf8',newline='\n') as f:json.dump(evidence,f,indent=2,sort_keys=True,default=str,allow_nan=False);f.write('\n')
    print('WALCH_WINDOW_AUDIT_STATUS='+evidence['status'],flush=True)
    if rc and evidence['status']=='UPSTREAM_WINDOW_VERIFIED_FULL':print('WALCH_UPSTREAM_ENV_INCOMPATIBLE=YES',flush=True)
    return rc
if __name__=='__main__':sys.exit(main())
