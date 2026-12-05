"""ADD3: exact comparison against Python math, using the actual pinned checkout."""
import argparse, inspect, json, math, sys
from pathlib import Path


def regression(checkout):
    import numpy as np
    if not hasattr(np, 'math'):
        np.math = math
    if np.math is not math:
        raise AssertionError('NP_MATH_IDENTITY_MISMATCH')
    checkout = Path(checkout).resolve()
    sys.path.insert(0, str(checkout))
    from source.preprocessing.epoch import Epoch
    from source.preprocessing.time.time_based_feature_service import TimeBasedFeatureService
    for obj in (Epoch, TimeBasedFeatureService):
        if not Path(inspect.getfile(obj)).resolve().is_relative_to(checkout):
            raise AssertionError('UPSTREAM_IMPORT_ORIGIN_MISMATCH')
    evidence=[]
    for start in (0, 123456, 1700000000):
        timestamps = list(range(start, start + 16*3600 + 1, 30))
        epochs = [Epoch(timestamp=t, index=i) for i,t in enumerate(timestamps)]
        expected = np.asarray([-math.cos((t-timestamps[0]-5*3600)*2*math.pi/86400) for t in timestamps])
        actual = np.asarray(TimeBasedFeatureService.build_cosine(epochs))
        if actual.shape != expected.shape or not np.all(actual == expected):
            raise AssertionError('COSINE_EXACT_REGRESSION_MISMATCH start='+str(start))
        evidence.append({'start_seconds':start,'n_epochs':len(timestamps),'exact_equal':True})
    return {'compat_shim':'np.math = math (numpy>=2 removed alias)','scope':'process','upstream_files_modified':0,'regression':'PASS','numpy':np.__version__,'sequences':evidence}


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkout',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);a=p.parse_args()
    result=regression(a.checkout)
    with a.audit.open('x',encoding='utf8',newline='\n') as f:json.dump(result,f,sort_keys=True,indent=2);f.write('\n')
    print('WALCH_COSINE_EXACT_REGRESSION=PASS sequences=3 epochs_per_sequence=1921',flush=True)

if __name__=='__main__':main()
