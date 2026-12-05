"""ADD4 test: actual pinned upstream on PC, plus larger leakage-free synthetic fixture.
Local --core-only runs the same integration/statistical functions on synthetic matrices;
never treats the local sklearn environment as the locked Windows upstream environment.
"""
from __future__ import annotations
import argparse,sys,traceback
from pathlib import Path

def main():
    a=argparse.ArgumentParser();a.add_argument('--project',type=Path,required=True);a.add_argument('--package',type=Path,required=True);a.add_argument('--checkout',type=Path);a.add_argument('--lock',type=Path);a.add_argument('--work',type=Path,required=True);a.add_argument('--core-only',action='store_true');v=a.parse_args()
    sys.path.insert(0,str(v.project));sys.path.insert(0,str(v.package/'src/t03c'))
    import walch_c1 as c
    from src.t03c.walch_adapter import adapt_motion_hr
    score_fn=None
    if v.core_only:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.linear_model import LogisticRegression
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.neural_network import MLPClassifier
        factories=dict(zip(c.NAMES,[RandomForestClassifier(n_estimators=5,max_depth=3),LogisticRegression(max_iter=100),KNeighborsClassifier(weights='distance'),MLPClassifier(hidden_layer_sizes=(5,),max_iter=40)]));api=None
    else:
        # Set approved alias before ANY upstream import.
        from test_walch_cosine import regression
        from test_walch_window import audit
        try:
            r=regression(v.checkout);w,_=audit(v.checkout,v.lock)
            c.need(r['regression']=='PASS' and w['status']=='UPSTREAM_WINDOW_VERIFIED_FULL','WALCH_WINDOW_ENV_MISMATCH')
        except Exception:
            traceback.print_exc();print('TASK_BLOCKED=WALCH_WINDOW_ENV_MISMATCH',flush=True);return 30
        api=c.imports(v.checkout);factories={x.name:x.classifier for x in api[0].get_classifiers()};c.need(tuple(factories)==c.NAMES,'UPSTREAM_CLASSIFIER_NAMES')
        from src.t02_pipeline import a4_models as mm
        def score_fn(records,probs,threshold):
            wrapped=[{**r,'primary_y':r['y'],'primary_epoch':r['time'],'primary_X':r['X'],'night_index':r['night']} for r in records]
            return float(mm.score_validation(wrapped,probs,float(threshold),1)['macro_f1'])
        print('WALCH_COSINE_EXACT_REGRESSION=PASS sequences=3 epochs_per_sequence=1921',flush=True)
    try:c.synthetic(api,v.work,adapt_motion_hr,factories,score_fn)
    except (AttributeError,TypeError,ImportError):traceback.print_exc();print('WALCH_UPSTREAM_API_OR_INTEGRATION_ERROR=YES',flush=True);return 30
    print('HF3_SYNTHETIC_E2E=PASS mode='+('CORE_ONLY' if v.core_only else 'ACTUAL_PINNED_UPSTREAM'),flush=True);return 0
if __name__=='__main__':sys.exit(main())
