"""A02 T03-C-A2/ADD1-4. Walch integration, exploratory; no upstream edits."""
from __future__ import annotations
import argparse, collections, csv, hashlib, io, json, math, os, sys, tempfile, traceback
from pathlib import Path
import numpy as np
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import KFold

SEED=20261121
NAMES=('Random Forest','Logistic Regression','k-Nearest Neighbors','Neural Net')
OUT='outputs/T03C/'
COMMIT='c357a9a26bdb26c3ca0c25fe3df374fdefe92564'
SHIM='np.math = math (numpy>=2 removed alias)'
class Gate(RuntimeError): pass

def need(ok,msg):
    if not ok: raise Gate(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def digest(data):return hashlib.sha256(data).hexdigest()
def enc(obj):return (json.dumps(obj,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8')
def load(p):return json.loads(Path(p).read_text(encoding='utf8'))
def put(p,b):
    p=Path(p);need(not p.is_symlink(),'UNSAFE_SYMLINK '+str(p));p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():need(p.read_bytes()==b,'WRITE_ONCE_CONFLICT '+str(p));return
    temp=p.with_name(p.name+'.pending');need(not temp.exists(),'PENDING_CONFLICT '+str(temp))
    with temp.open('xb') as f:f.write(b);f.flush();os.fsync(f.fileno())
    os.replace(temp,p)
def csvbytes(rr,fields=None):
    if fields is None:fields=list(dict.fromkeys(k for r in rr for k in r))
    s=io.StringIO(newline='');w=csv.DictWriter(s,fields,lineterminator='\n');w.writeheader()
    for r in rr:w.writerow({k:('' if v is None or isinstance(v,(float,np.floating)) and not np.isfinite(v) else v) for k,v in r.items()})
    return s.getvalue().encode('utf8')
def rows(p):
    with Path(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def inv(root):
    root=Path(root); ans={}
    for p in sorted(root.rglob('*')):
        need(not p.is_symlink(),'SYMLINK '+str(p))
        if p.is_file():ans[p.relative_to(root).as_posix()]=sha(p)
    return ans

def imports(checkout):
    import inspect
    if not hasattr(np,'math'):np.math=math
    need(np.math is math,'WALCH_WINDOW_ENV_MISMATCH NP_MATH_IDENTITY')
    sys.path.insert(0,str(Path(checkout).resolve()))
    from source import utils
    from source.constants import Constants
    from source.preprocessing.epoch import Epoch
    from source.preprocessing.activity_count.activity_count_service import ActivityCountService as Counts
    from source.preprocessing.activity_count.activity_count_feature_service import ActivityCountFeatureService as AC
    from source.preprocessing.heart_rate.heart_rate_feature_service import HeartRateFeatureService as HR
    from source.preprocessing.heart_rate.heart_rate_collection import HeartRateCollection as HC
    from source.preprocessing.time.time_based_feature_service import TimeBasedFeatureService as Time
    for obj in (utils,Epoch,Counts,AC,HR,HC,Time):need(Path(inspect.getfile(obj)).resolve().is_relative_to(Path(checkout).resolve()),'UPSTREAM_IMPORT_ORIGIN')
    return utils,Constants,Epoch,Counts,AC,HR,HC,Time

PREPROCESS_VERSION='HF4_ADD5_LOCKED_READ_FILTERED_V2'
# HF4-HF1 changes serialization and staging only. Feature algorithm is identical.
FEATURE_INTEGRATION_SHA='c5ba6ae4b4b184fd6c6a4ce2f7317b3c6d1c70bdea6884ca9939c140eba4c8d1'
COVERAGE_FIELDS=['participant_id','night_index','n_epochs','n_epoch_dropped']+[p+k for p in ('motion_','hr_') for k in ('n_rows_raw','n_nonfinite_removed','n_duplicate_ts_removed','n_order_reversals','n_rows_kept','n_outside_window')]

def coverage_bytes(rr):
    need(all(set(r)==set(COVERAGE_FIELDS) for r in rr),'COVERAGE_SCHEMA_MISMATCH')
    return csvbytes(rr,COVERAGE_FIELDS)


def sensor_array(data,n,left=None,right=None):
    # A4 raw readers: headerless numeric CSV; coerce nonnumeric fields to NaN.
    import pandas as pd
    if isinstance(data,(str,Path)):
        data=pd.read_csv(data,header=None,dtype=str,encoding='utf-8-sig')
    if isinstance(data,pd.DataFrame):
        need(data.shape[1]==n,'SENSOR_SCHEMA_EXPECTED_'+str(n))
        a=data.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float)
    else:a=np.asarray(data,dtype=float)
    need(a.ndim==2 and a.shape[1]==n,'SENSOR_SCHEMA_EXPECTED_'+str(n))
    return a

LOCKED_FILTER_SHA='41ae07894a9799bf1dd135c69a0efe3d58ba88639abe3b178fb8e1bb9d1fcedd'

def get_filter():
    import inspect
    try:
        from src.t02_pipeline.p6_a5 import read_filtered
    except ImportError:
        from locked_read_filtered import read_filtered
    need(digest(inspect.getsource(read_filtered).rstrip('\n').encode())==LOCKED_FILTER_SHA,'LOCKED_READ_FILTERED_SOURCE_MISMATCH')
    return read_filtered

def prepare_sensor(data,n,left,right):
    need(np.isfinite([left,right]).all() and left<right,'SENSOR_WINDOW_INVALID')
    read_filtered=get_filter()
    # A5 uses inclusive upper limit; nextafter preserves the adapter's exact [left,right) contract.
    upper=float(np.nextafter(float(right),-np.inf))
    if isinstance(data,tuple): path,sep=data; b,q=read_filtered(Path(path),n,sep,lower=left,upper=upper)
    elif isinstance(data,(str,Path)): b,q=read_filtered(Path(data),n,',',lower=left,upper=upper)
    else:
        # Synthetic arrays only; serialize with round-trip precision and exercise the same locked reader.
        with tempfile.TemporaryDirectory() as td:
            path=Path(td)/'sensor.csv';np.savetxt(path,sensor_array(data,n),delimiter=',',fmt='%.17g');b,q=read_filtered(path,n,',',lower=left,upper=upper)
    audit={'n_rows_raw':int(q['nonfinite']+q['out_of_range']+q['duplicate_times_dropped']+q['kept']), 'n_nonfinite_removed':int(q['nonfinite']), 'n_duplicate_ts_removed':int(q['duplicate_times_dropped']), 'n_order_reversals':int(q['reversals']), 'n_rows_kept':int(q['kept']), 'n_outside_window':int(q['out_of_range'])}
    need(np.isfinite(b).all() and np.all(np.diff(b[:,0])>0),'HF4_PREPROCESS_INVARIANT')
    return b,audit

def input_qc_row(dataset,pid,night,audit):
    keys=('n_rows_raw','n_nonfinite_removed','n_duplicate_ts_removed','n_order_reversals','n_rows_kept','n_outside_window')
    return {'dataset':dataset,'participant_id':pid,'night_index':night,**{k:sum(int(audit[p+k]) for p in ('motion_','hr_')) for k in keys},**{p+k:int(audit[p+k]) for p in ('motion_','hr_') for k in keys}}

def features(motion,heart,grid,left,right,api,work,adapter,audit=None):
    utils,Constants,Epoch,Counts,AC,HR,HC,Time=api
    mo,ma=prepare_sensor(motion,4,left,right);hr,ha=prepare_sensor(heart,2,left,right)
    if audit is not None:audit.update({**{"motion_"+k:v for k,v in ma.items()},**{"hr_"+k:v for k,v in ha.items()}})
    try:packet=adapter(mo,hr,left,left,right)
    except Exception as e:
        if 'WALCH_NO_JOINT_SENSORS' in str(e):return np.full((len(grid),3),np.nan)
        raise
    stamps=np.asarray(grid,dtype=float)-left
    need(len(stamps)>0 and np.all(np.diff(stamps)==30),'WALCH_GRID_INVALID')
    epochs=[Epoch(float(t),i) for i,t in enumerate(stamps)]
    X=np.full((len(epochs),3),np.nan)
    X[:,2]=np.asarray(Time.build_cosine(epochs),dtype=float).reshape(-1)
    # Only change the scratch output location, not the published algorithm or its reader.
    with tempfile.TemporaryDirectory(prefix='counts_',dir=work) as tmp:
        old=Constants.CROPPED_FILE_PATH;Constants.CROPPED_FILE_PATH=Path(tmp)
        try:
            Counts.build_activity_counts_without_matlab('walch',packet['motion'])
            collection=Counts.load_cropped('walch')
            hr=HC('walch',packet['heart_rate'])
            ti,_=AC.interpolate(collection);ht,hi=HR.interpolate_and_normalize(hr)
            # Upstream windows can be empty at edges; only such epochs are dropped.
            good=[i for i,e in enumerate(epochs) if len(AC.get_window(ti,e)) and len(HR.get_window(ht,e))]
            if good:
                use=[epochs[i] for i in good]
                X[good,0]=np.asarray(AC.build_from_collection(collection,use)).reshape(-1)
                X[good,1]=np.asarray(HR.build_from_collection(hr,use)).reshape(-1)
        finally:Constants.CROPPED_FILE_PATH=old
    return X

def valid(r):return np.isfinite(r['X']).all(axis=1)
def fit(factory,records):
    X=[];y=[]
    for r in records:
        m=valid(r)&(r['y']>=0)
        X.append(r['X'][m]);y.append(r['y'][m])
    X=np.concatenate(X);y=np.concatenate(y);need(set(np.unique(y))=={0,1},'SINGLE_CLASS_TRAIN')
    clf=clone(factory);params=clf.get_params(deep=False)
    if 'random_state' in params and params['random_state'] is None:clf.set_params(random_state=SEED)
    clf.fit(X,y);need(list(clf.classes_)==[0,1],'CLASSIFIER_CLASSES')
    return clf

def predict(clf,r):
    m=valid(r);p=np.zeros(len(m),dtype=float)
    if m.any():p[m]=clf.predict_proba(r['X'][m])[:,1]
    need(np.isfinite(p).all() and np.all((p>=0)&(p<=1)),'PREDICTION_INVALID')
    return p

def evaluate(records,probs,threshold):
    y=[];pred=[]
    for r,p in zip(records,probs):
        m=r['y']>=0;y.extend(r['y'][m]);pred.extend((p[m]>=threshold).astype(np.int8))
    need(bool(y),'EMPTY_VALIDATION')
    return float(f1_score(y,pred,labels=[0,1],average='macro',zero_division=0))
def tune(factory,records,inner,thresholds,score_fn=None):
    scores={float(t):[] for t in thresholds}
    for i in sorted(set(inner.values())):
        tr=[r for r in records if inner[r['pid']]!=i];va=[r for r in records if inner[r['pid']]==i]
        need(tr and va and not {r['pid'] for r in tr}&{r['pid'] for r in va},'INNER_LEAKAGE')
        clf=fit(factory,tr);pp=[predict(clf,r) for r in va]
        for t in scores:scores[t].append((score_fn or evaluate)(va,pp,t))
    # A4-style nearest 0.5 then lower threshold; numerical tie tolerance locked in A6.
    mean={t:float(np.mean(x)) for t,x in scores.items()};best=max(mean.values())
    threshold=min((t for t in mean if best-mean[t]<=1e-12),key=lambda t:(abs(t-.5),t))
    return threshold,mean[threshold],scores[threshold]

def checkpoint_token(records,folds,thresholds,params,provenance):
    h=hashlib.sha256(enc({'folds':folds,'thresholds':thresholds,'params':params,'provenance':provenance}))
    for r in records:
        h.update(enc([r['pid'],r['night']]))
        for k in ('X','y','time','idx'):
            a=np.ascontiguousarray(r[k]);h.update(str(a.dtype).encode());h.update(enc(list(a.shape)));h.update(a.tobytes())
    return h.hexdigest()

def nested(records,folds,factories,thresholds,inner_fn,cache,provenance,score_fn=None):
    cache.mkdir(parents=True,exist_ok=True)
    result={};scores={};failures={};params={}
    for name,factory in factories.items():
        result[name]={};scores[name]=[];failures[name]=[]
        p=factory.get_params(deep=False);params[name]={**p,**({'random_state':SEED} if p.get('random_state','absent') is None else {})}
        token=checkpoint_token(records,folds,thresholds,params[name],provenance)
        for k in sorted(set(folds.values())):
            train=[r for r in records if folds[r['pid']]!=k];held=[r for r in records if folds[r['pid']]==k]
            need(train and held and not {r['pid'] for r in train}&{r['pid'] for r in held},'OUTER_LEAKAGE')
            inner=inner_fn(k);need(set(inner)=={r['pid'] for r in train},'INNER_FOLD_MEMBERSHIP')
            path=cache/f'{NAMES.index(name)}_fold{k}.json';reused=path.exists()
            if reused:
                doc=load(path);need(doc['token']==token and doc['fold']==k and doc['payload_sha256']==digest(enc(doc['payload'])),'FOLD_CHECKPOINT_HASH_MISMATCH')
                payload=doc['payload']
            else:
                try:
                    threshold,score,inner_scores=tune(factory,train,inner,thresholds,score_fn)
                    clf=fit(factory,train)
                    payload={'status':'PASS','threshold':threshold,'score':score,'inner_scores':inner_scores,'predictions':[{'pid':r['pid'],'night':r['night'],'p':predict(clf,r).tolist()} for r in held]}
                except (AttributeError,TypeError,ImportError):raise
                except Exception as exc:
                    traceback.print_exc();payload={'status':'FAIL','exception':type(exc).__name__,'message':str(exc)}
                put(path,enc({'token':token,'fold':k,'payload_sha256':digest(enc(payload)),'payload':payload}))
            if payload['status']!='PASS':
                failures[name].append(k);print(f'WALCH_FOLD=FAIL model={name} fold={k} reused={int(reused)}',flush=True)
                need(len(failures[name])<=1,'WALCH_CLASSIFIER_FAILURE_GT1 '+name);continue
            expected={(r['pid'],r['night']):r for r in held};seen=set()
            for q in payload['predictions']:
                key=(q['pid'],q['night']);need(key in expected and key not in seen,'CHECKPOINT_HELDOUT_MISMATCH');seen.add(key)
                pr=np.asarray(q['p'],dtype=float);need(pr.shape==(len(expected[key]['time']),) and np.isfinite(pr).all() and np.all((pr>=0)&(pr<=1)),'CHECKPOINT_PROBA_INVALID')
                result[name][key]=(pr,float(payload['threshold']))
            need(seen==set(expected),'CHECKPOINT_HELDOUT_COUNT')
            scores[name].append(float(payload['score']));print(f'WALCH_FOLD=PASS model={name} fold={k} reused={int(reused)} inner_macro_f1={payload["score"]}',flush=True)
    means={n:float(np.mean(scores[n])) for n in NAMES if len(scores[n])==len(set(folds.values()))}
    # Incomplete five-fold models cannot have a five-fold mean or comparable complete endpoints.
    need(bool(means),'WALCH_NO_COMPLETE_FIVE_FOLD_CLASSIFIER')
    best=max(means,key=lambda n:(means[n],-NAMES.index(n)))
    return result,scores,failures,params,means,best

def selection(cache,means,best,failures,timestamp):
    payload={'analysis':'EXPLORATORY','selection_rule':'mean inner macro-F1 across all five outer folds; RF/LR/kNN/NN ties','mean_inner_macro_F1':means,'failed_outer_folds':failures,'walch_best':best,'run_timestamp_utc':timestamp}
    body={**payload,'selection_sha256':digest(enc(payload))};put(cache,enc(body));print('WALCH_BEST_SELECTION_WRITTEN='+best+' SHA256='+sha(cache)+' UTC='+__import__('datetime').datetime.now(__import__('datetime').timezone.utc).isoformat(),flush=True)
    return body

def replace_equivalence(old,updated):
    # Original A1 writer emits one CSV record per physical line, no embedded newline.
    lines=old.splitlines(keepends=True);need(len(lines)>1,'EQUIVALENCE_EMPTY')
    fields=next(csv.reader([lines[0].decode('utf-8-sig')]))
    need(set(updated)==set(fields),'EQUIVALENCE_SCHEMA_MISMATCH')
    ix=fields.index('cohort');matches=[]
    for i,line in enumerate(lines[1:],1):
        rr=next(csv.reader([line.decode('utf8')]))
        need(len(rr)==len(fields),'EQUIVALENCE_RECORD_MULTILINE_OR_SCHEMA')
        if rr[ix]=='WALCH_BEST':matches.append(i)
    need(len(matches)==1,'WALCH_PLACEHOLDER_COUNT')
    i=matches[0];new=csvbytes([updated],fields).splitlines(keepends=True)[1];oldlines=lines.copy();lines[i]=new
    need(all(a==b for j,(a,b) in enumerate(zip(oldlines,lines)) if j!=i),'NON_WALCH_ROW_CHANGED')
    return b''.join(lines)

def main_records(project,shared,api,work,cat,eligible,wmap,labels):
    from src.t03 import runner as t03,inputs as i3
    from src.t02_pipeline import a4
    from src.t03c.walch_adapter import adapt_motion_hr
    nmap={(r['participant_id'],int(r['night_index'])):r for r in rows(project/'outputs/T01/night_manifest_bidsleep.csv')}
    rec=[];cover=[];cache=work/'features';cache.mkdir(exist_ok=True)
    for j,(pid,night) in enumerate(sorted(eligible),1):
        key=(pid,night);w=wmap[key];r=cat[('M2','watch_primary',pid,night)]
        sort=np.argsort(r['time']);grid=r['time'][sort];idx=r['idx'][sort];ref=labels[key]['expert_label']['values'];y=np.full(len(idx),-1,dtype=np.int8);m=idx<len(ref);y[m]=ref[idx[m]]
        a4root=project/'outputs/T02/cache/a4_features';stem=f'{pid}_night{night:02d}';prior=load(a4root/(stem+'.json'))
        need(sha(a4root/(stem+'.npz'))==prior['output_sha256'],'A4_CACHE_SHA')
        mo,hr,relative=a4.source_location(shared,nmap[key]);need(a4.verified_source(project,shared,relative,'motion.csv')==prior['input']['motion_sha'],'RAW_MOTION_HASH_CHANGED');need(a4.verified_source(project,shared,relative,'hr.csv')==prior['input']['hr_sha'],'RAW_HR_HASH_CHANGED')
        left=t03.parse_time(w['window_start_utc']);right=t03.parse_time(w['window_end_utc'])
        token=digest(enc({'source':prior['input'],'grid':grid.tolist(),'left':left,'right':right,'commit':COMMIT,'integration_sha':FEATURE_INTEGRATION_SHA}))
        file=cache/(stem+'.json')
        if file.exists():
            doc=load(file);need(doc['token']==token and doc['sha256']==digest(enc({'X':doc['X'],'preprocessing':doc['preprocessing']})),'FEATURE_CACHE_HASH');pa=doc['preprocessing'];X=np.asarray([[np.nan if x is None else x for x in row] for row in doc['X']],dtype=float)
        else:
            pa={};X=features(mo,hr,grid,left,right,api,work,adapt_motion_hr,pa);values=[[float(x) if np.isfinite(x) else None for x in row] for row in X];payload={'X':values,'preprocessing':pa};put(file,enc({'token':token,'sha256':digest(enc(payload)),**payload}))
        need(X.shape==(len(grid),3),'WALCH_FEATURE_SHAPE')
        rec.append({'pid':pid,'night':night,'X':X,'time':grid,'idx':idx,'y':y})
        cover.append({'participant_id':pid,'night_index':night,'n_epochs':len(grid),'n_epoch_dropped':int((~np.isfinite(X).all(axis=1)).sum()),**pa})
        if any(pa[k] for k in pa if k.endswith(('n_nonfinite_removed','n_order_reversals','n_duplicate_ts_removed'))):print('WALCH_PREPROCESS_AFFECTED='+json.dumps({'night_ordinal':j,**pa},sort_keys=True),flush=True)
        if j%10==0 or j==len(eligible):print(f'WALCH_FEATURE_PROGRESS={j}/{len(eligible)}',flush=True)
    return rec,cover

def check_coverage(records,cover):
    c=collections.Counter(r['pid'] for r in records);main={p for p,n in c.items() if n>=4};rr=[r for r in cover if r['participant_id'] in main]
    need(len(main)==41 and len(rr)==221 and len(records)==237 and len(c)==47,'WALCH_COHORT_COUNTS')
    dropped=sum(r['n_epoch_dropped'] for r in rr);total=sum(r['n_epochs'] for r in rr);print(f'WALCH_MAIN_DROPPED={dropped}/{total}',flush=True)
    need(dropped/total<=.10,'WALCH_EPOCH_DROPPED_GT10_PERCENT')

def catalog_for(name,records,pr):
    cat={};y=[];pred=[]
    for r in records:
        key=(r['pid'],r['night'])
        if key not in pr:continue
        pp,t=pr[key];p=(pp>=t).astype(np.int8);p[~valid(r)]=0
        cat[(name,'watch_primary',*key)]={'idx':r['idx'],'time':r['time'],'pred':p}
        m=r['y']>=0;y.extend(r['y'][m]);pred.extend(p[m])
    return cat,y,pred

def b2_walch(project,work,nights,name):
    # Exact single-model projection of b2_pipeline: call unchanged T03B and A2 primitives;
    # no M2 bootstrap/point refit and no writes to protected T03B paths.
    from src.t03b import runner as b3,core as bc
    from src.t03 import a2
    fitted,point=b3.variance_result(nights,name)
    eeg=b3.prior_bootstrap(project,'EEG_TST',b3.b2_df(nights,'TST_EEG_min'))
    boot={}
    for signal in ('error_min','TST_watch_min'):
        df=b3.b2_df(nights,signal);file=work/f'{NAMES.index(name)}_{signal}_2000.json'
        boot[signal],_=a2.boot_lmm(df,'t03ca2_'+name+'_'+signal,file,n=2000,seed=SEED,progress=lambda i,n:print(f'WALCH_LMM model={name} signal={signal} draw={i}/{n}',flush=True))
    by=bc.night_person_tables(nights);ids=list(by);rng=np.random.default_rng(SEED);pool=[]
    for j in range(2000):
        sampled=rng.integers(0,len(ids),size=len(ids));bias=float(np.mean([float(r['error_min']) for ix in sampled for r in by[ids[int(ix)]]]))
        e,w,g=boot['error_min'][j],boot['TST_watch_min'][j],eeg[j]
        pool.append(bc.curve_from_variances(bias,float(e['variance_person']),float(w['variance_residual']),float(g['variance_residual'])) if all(x['converged'] for x in (e,w,g)) else None)
    good=[r for r in pool if r is not None];need(len(good)>=1900,'WALCH_LMM_BOOTSTRAP_LT95')
    summary=b3.summarize_b2_draws(name,point,pool);curves=[]
    for i,k in enumerate(range(1,15)):
        wlo,whi=np.percentile([r['rmse_watch'][i] for r in good],[2.5,97.5]);elo,ehi=np.percentile([r['rmse_eeg'][i] for r in good],[2.5,97.5]);flo,fhi=np.percentile([r['floor_rmse_min'] for r in good],[2.5,97.5])
        curves.append({'analysis':'EXPLORATORY','model':name,'k_nights':k,'RMSE_W_min':point['rmse_watch'][i],'RMSE_W_ci_low':wlo,'RMSE_W_ci_high':whi,'RMSE_E_min':point['rmse_eeg'][i],'RMSE_E_ci_low':elo,'RMSE_E_ci_high':ehi,'RMSE_watch_floor_min':point['floor_rmse_min'],'floor_ci_low':flo,'floor_ci_high':fhi,'bootstrap_valid':len(good),'kstar_e_to_w3':point['kstar_e_to_w3'],'kstar_e_to_wfloor':point['kstar_e_to_wfloor']})
    vals=[r['icc'] for r in boot['error_min'] if r['converged'] and r['icc'] is not None];need(len(vals)>=1900,'WALCH_ICC_BOOTSTRAP_LT95');lo,hi=np.percentile(vals,[2.5,97.5]);icc={'ICC_error':fitted['error_min']['icc_lmm'],'ICC_ci_low':lo,'ICC_ci_high':hi,'ICC_valid':len(vals)}
    return icc,curves,summary,bc.empirical_k(nights)

def qc_window_bounds(q,kind,g):
    # Resolve explicit P6 fields rather than deriving a potentially shifted t0 from labels.
    # Accept only a unique numeric pair whose whole epochs reproduce the sealed grid.
    normal={str(k).lower().strip().replace('-','_').replace(' ','_'):v for k,v in q.items()}
    hits=[]
    for k,v in normal.items():
        if 'start' not in k or v in ('',None):continue
        end=k.replace('start','end',1)
        if end not in normal or normal[end] in ('',None):continue
        if kind=='watch_primary':
            semantic=(any(x in k for x in ('watch','primary','hdcza','window')) and not any(x in k for x in ('psg','sensitiv','label','eeg','dreem')))
        else:semantic=any(x in k for x in ('psg','sensitiv'))
        if not semantic:continue
        try:left,right=float(v),float(normal[end])
        except (ValueError,TypeError):continue
        if np.isfinite([left,right]).all() and left<=g[0]+1e-6 and right>=g[-1]+30-1e-6 and g[0]-left<30.000001 and right-g[-1]-30<30.000001:hits.append((left,right))
    need(np.all(np.diff(g)==30),'SLEEPACCEL_LOCKED_GRID_NOT_CONTIGUOUS')
    if hits:
        need(all(h==hits[0] for h in hits),'SLEEPACCEL_QC_BOUND_CONFLICT');return hits[0][0],hits[0][1],'QC_EXPLICIT'
    # The PSG sensitivity grid is defined by its reference epochs. For the watch-only
    # window a first complete epoch need not equal the true HDCZA start. Never silently
    # substitute it for the authorized t0.
    need(kind=='psg_sensitivity','SLEEPACCEL_P6_WATCH_WINDOW_BOUNDS_UNVERIFIED columns='+','.join(sorted(normal)))
    need(q.get('label_last_epoch_end_s') not in ('',None),'SLEEPACCEL_A5_LABEL_END_MISSING')
    end=float(q['label_last_epoch_end_s']);need(float(g[0])==0. and float(g[-1]+30)==end,'SLEEPACCEL_A5_PSG_GRID_MISMATCH')
    return 0.,end,'A5_P6_PSG_EXPLICIT_BOUNDS'

def external(project,shared,records,factory,thresholds,api,work,seals,cfg,score_fn=None):
    from src.t03 import runner as t03,statistics as st
    from src.t03c.walch_adapter import adapt_motion_hr
    from src.t02_pipeline.stage1 import checksum_table
    import pandas as pd
    pids=sorted({r['pid'] for r in records});inner={}
    for k,(_,va) in enumerate(KFold(n_splits=cfg['external_inner']['n_splits'],shuffle=True,random_state=SEED).split(pids)):
        for i in va:inner[pids[int(i)]]=k
    threshold,score,_=tune(factory,records,inner,thresholds,score_fn);clf=fit(factory,records)
    base=shared/'raw/Sleep-Accel_v1.0.0/extracted';reg=checksum_table(shared/'raw/Sleep-Accel_v1.0.0/SHA256SUMS.txt');qc=rows(project/'outputs/T02/sleepaccel_qc.csv');preds={};excluded=[];geometries=[]
    def raw(pid,suffix,n):
        paths=sorted(base.rglob(pid+suffix));need(len(paths)==1,'SLEEPACCEL_SENSOR_NOT_UNIQUE '+pid+suffix);p=paths[0];rel=p.relative_to(base).as_posix();registered=[v for k,v in reg.items() if k==rel or k.endswith('/'+rel)];need(len(registered)==1 and sha(p)==registered[0],'SLEEPACCEL_RAW_HASH '+pid+suffix)
        return (p,r'\s+' if n==4 else ',')
    for q in qc:
        if int(q['excluded']):continue
        pid=q['participant_id'];frame=seals[pid].copy();mo=raw(pid,'_acceleration.txt',4);hr=raw(pid,'_heartrate.txt',2)
        for kind in ('watch_primary','psg_sensitivity'):
            ix=frame.index[frame['window_type']==kind];need(len(ix)>0,'SLEEPACCEL_GRID_MISSING');g=frame.loc[ix,'epoch_relative_s'].to_numpy(dtype=float);order=np.argsort(g);ix=ix[order];g=g[order]
            left,right,geometry=qc_window_bounds(q,kind,g);geometries.append({'participant_id':pid,'window_type':kind,'window_start_s':left,'window_end_s':right,'geometry_source':geometry});print('WALCH_SLEEPACCEL_WINDOW_GEOMETRY='+geometry+' session='+pid+' kind='+kind,flush=True)
            pa={};X=features(mo,hr,g,left,right,api,work,adapt_motion_hr,pa);geometries[-1].update(pa);m=np.isfinite(X).all(axis=1);p=predict(clf,{'X':X});frame.loc[ix,'pred_sleep']=(p>=threshold).astype(np.int8);frame.loc[ix,'p_sleep']=p
            if not m.any():excluded.append(pid)
        preds[pid]=frame
        print('WALCH_SLEEPACCEL_SESSION='+pid,flush=True)
    # A5 already excluded four; no additional session can be excluded without triggering the total >4 gate.
    need(not excluded,'WALCH_SLEEPACCEL_EXCLUSIONS_GT4 '+','.join(sorted(set(excluded))))
    measures,ep=t03.external_measures(shared,project,preds,qc);out=[]
    for typ in ('watch_primary','psg_sensitivity'):
        vv=[r for r in measures if r['window_type']==typ];need(len(vv)==27,'WALCH_SLEEPACCEL_SESSION_COUNT');e=np.asarray([r['error_min'] for r in vv]);bias=float(np.mean(e));sd=float(np.std(e,ddof=1));y=[r['y'] for r in ep if r['window_type']==typ];p=[r['pred'] for r in ep if r['window_type']==typ];met=st.epoch_metrics(y,p)
        out.append({'window_type':typ,'n_sessions':27,'n_excluded_a5':4,'bias_min':bias,'MAE_min':float(np.mean(abs(e))),'LoA_lower_min':bias-1.96*sd,'LoA_upper_min':bias+1.96*sd,'accuracy':float(np.mean(np.asarray(y)==p)),**met,'WSS_kappa_band':st.kappa_wss(met['kappa']),'threshold':threshold,'inner_macro_F1':score})
    put(work/'external_window_geometry.csv',csvbytes(geometries))
    return out

def synthetic(api,work,adapter,factories,score_fn=None):
    """Real upstream on PC. Two people x three nights tests adapter and prediction;
    expanded ten-person x five-night fixture exercises genuine nested CV/endpoint.
    The six-night fixture cannot mathematically have 5/4 subject-disjoint folds or E3 reference.
    """
    from src.t03 import runner as t03,statistics as st,a2
    from src.t03b import core as bc
    from src.t03c import core
    work.mkdir(parents=True,exist_ok=True)
    rng=np.random.default_rng(SEED);grid=np.arange(0,1800,30,dtype=float)
    def build(npeople,nnights):
        result=[]
        for p in range(npeople):
            for n in range(nnights):
                # Actual upstream feature extraction for the required 2x3 fixture; reuse
                # fixture feature patterns with unique person/night IDs for expanded CV.
                t=np.arange(0.,1800.,.05);hrtime=np.arange(1800.,dtype=float)
                mo=np.column_stack([t,np.zeros(len(t)),np.zeros(len(t)),1+(0.2+0.13*np.sin(t/110+p+n))*np.sin(t*2*np.pi*5)])
                hr=np.column_stack([hrtime,60+5*np.sin(hrtime/90+p)+3*np.cos(hrtime/35+n)])
                if npeople==2 and p==0 and n==0 and api is not None:
                    expected=features(mo,hr,grid,0,1800,api,work,adapter)
                    mo=np.vstack((mo[1:2],mo[:1],mo[2:],mo[5:6],[[1801,0,0,np.nan]]))
                    hr=np.vstack((hr,hr[5:6],[[1801,np.nan]]))
                    actual=features(mo,hr,grid,0,1800,api,work,adapter)
                    need(np.array_equal(expected,actual,equal_nan=True),'HF4_UPSTREAM_CLEAN_EQUIVALENCE')
                    print('HF4_UPSTREAM_CLEAN_EQUIVALENCE=PASS',flush=True)
                X=features(mo,hr,grid,0,1800,api,work,adapter) if npeople==2 and api is not None else np.column_stack([np.sin(grid/110+p+n),np.cos(grid/75+n),np.sin(grid/90+p)])
                y=((np.arange(len(grid))+p+n)%7<4).astype(np.int8)
                X[0,0]=np.nan;result.append({'pid':f'fake{p:02d}','night':n+1,'time':grid,'idx':np.arange(len(grid)),'X':X,'y':y})
        return result
    six=build(2,3);need(len(six)==6 and sum((~valid(r)).sum() for r in six)>=6,'SYNTHETIC_COVERAGE')
    for name,f in factories.items():
        for p in ('fake00','fake01'):
            tr=[r for r in six if r['pid']!=p];te=[r for r in six if r['pid']==p];cl=fit(f,tr)
            for r in te:need(predict(cl,r)[0]==0,'SYNTHETIC_INVALID_FEATURE_NOT_WAKE')
    print('WALCH_SYNTHETIC_2x3=PASS upstream='+('YES' if api is not None else 'NO_LOCAL_CORE_ONLY'),flush=True)
    rr=build(10,5);folds={f'fake{i:02d}':i%5 for i in range(10)}
    def inner(k):return {p:i%4 for i,p in enumerate(sorted(p for p in folds if folds[p]!=k))}
    pr,sc,fa,pa,means,best=nested(rr,folds,factories,[.25,.5,.75],inner,work/'folds',{'synthetic':True},score_fn)
    selection(work/'walch_best_selection.json',means,best,fa,'SYNTHETIC_FIXED_TIMESTAMP')
    ca,y,p=catalog_for(best,rr,pr[best]);need(len(ca)==50,'SYNTHETIC_OOF_COUNT');st.epoch_metrics(y,p)
    keys={(r['pid'],r['night']) for r in rr};labels={(r['pid'],r['night']):{'expert_label':{'values':r['y']}} for r in rr};w={k:{'valid_expert':'YES','window_hours':'0.5'} for k in keys}
    nights=t03.night_measurements(ca,keys,w,labels,model=best);people=t03.aggregate_people(nights,4);need(len(people)==10,'SYNTHETIC_ENDPOINT_COHORT')
    end,draws=t03.endpoint_primary(people,2000,SEED);row=core.c2_from_draws(end[0]['value_min'],[d['DELTA3'] for d in draws],len(people),'WALCH_BEST','SYNTHETIC')
    blank={k:'' for k in row};blank['cohort']='WALCH_BEST';other={**blank,'cohort':'M2'};old=csvbytes([other,blank]);new=replace_equivalence(old,row);need(old.splitlines()[:2]==new.splitlines()[:2],'SYNTHETIC_EQUIVALENCE_CHANGED_OTHER');put(work/'synthetic_equivalence.csv',new)
    # Four-method REML code path on a nondegenerate independent fixture; B2 algebra.
    import pandas as pd
    df=pd.DataFrame([{'participant_id':f'p{i}','y':float(i*7+j+((i+j)%3))} for i in range(8) for j in range(5)])
    fit_lmm=a2.fit_lmm(df);need(fit_lmm['converged'],'SYNTHETIC_REML_FAIL')
    curve=bc.curve_from_variances(2,fit_lmm['variance_person'],fit_lmm['variance_residual'],3);need(len(curve['rmse_watch'])==14,'SYNTHETIC_B2_COUNT')
    put(work/'synthetic_b2_point.json',enc(curve))
    boot,ci=a2.boot_lmm(df,'synthetic_walch_error',work/'synthetic_lmm_bootstrap.json',n=4,seed=SEED);need(len(boot)==4 and len(ci)==2,'SYNTHETIC_LMM_BOOTSTRAP')
    # External threshold and held-out prediction logic on three synthetic sessions.
    ext_inner={p:i%5 for i,p in enumerate(sorted(folds))};et,es,_=tune(factories[best],rr,ext_inner,[.25,.5,.75],score_fn);cl=fit(factories[best],rr)
    test=[]
    for i in range(3):
        r={**rr[i],'pid':f'external{i}','X':rr[i]['X'].copy()};p=predict(cl,r);need(p[0]==0,'SYNTHETIC_EXTERNAL_DROP')
        test.append({'session':i,'epoch_count':len(p),'TST_watch_min':float(np.sum(p>=et)*.5),'TST_EEG_min':float(np.sum(r['y']==1)*.5)})
    put(work/'synthetic_external.csv',csvbytes(test));put(work/'synthetic_metrics.csv',csvbytes([{'model':name,**st.epoch_metrics(*catalog_for(name,rr,pr[name])[1:])} for name in NAMES]))
    print('WALCH_SYNTHETIC_NESTED_ENDPOINT=PASS people=10 nights=50 folds=5 inner=4',flush=True)

def run_stage(project,shared,stage,checkout,audit,envfile,timestamp,package,synthetic_only=False):
    sys.path.insert(0,str(project))
    from src.t03 import runner as t03,statistics as st
    from src.t03c import runner,core
    from src.t03b import runner as b3
    from src.t03c.walch_adapter import adapt_motion_hr
    import pandas as pd
    api=imports(checkout);factories={a.name:a.classifier for a in api[0].get_classifiers()};need(tuple(factories)==NAMES,'UPSTREAM_CLASSIFIER_NAMES')
    if synthetic_only:
        synthetic(api,stage,adapt_motion_hr,factories);return
    stage.mkdir(parents=True,exist_ok=True);work=stage/'work'/'walch_hf4';work.mkdir(parents=True,exist_ok=True)
    output=stage/'publish';out=output/OUT;out.mkdir(parents=True,exist_ok=True)
    cfg=load(project/'configs/t03c_config.json');a6=load(project/'configs/t02_a6_config.json');thresholds=a6['probability_thresholds']
    manifests,_,windows,splits,folds=runner.preflight(project,shared,package,cfg)
    cat,eligible,f2,wmap,labels,seals=runner.get_nights_catalog(project,shared,manifests,windows,splits);need(folds==f2 and len(eligible)==237,'LOCKED_GRID_OR_SPLIT')
    records,coverage=main_records(project,shared,api,work,cat,eligible,wmap,labels);put(out/'walch_epoch_coverage.csv',coverage_bytes(coverage));check_coverage(records,coverage)
    # Verify all input provenance for the per-fold checkpoints; independently seeded stages.
    provenance={'source_hash':sha(__file__),'config_sha':sha(project/'configs/t02_a6_config.json'),'upstream_commit':COMMIT,'environment_sha':sha(envfile)}
    def inner(k):return b3.split_inner(folds,k,a6)[0]
    from src.t02_pipeline import a4_models as mm
    def score_fn(records,probs,threshold):
        # Call unchanged A6 validation on its expected primary fields; no smoothing.
        wrapped=[{**r,'primary_y':r['y'],'primary_epoch':r['time'],'primary_X':r['X'],'night_index':r['night']} for r in records]
        return float(mm.score_validation(wrapped,probs,float(threshold),1)['macro_f1'])
    rr,scores,failures,params,means,best=nested(records,folds,factories,thresholds,inner,work/'folds',provenance,score_fn)
    selection(out/'walch_best_selection.json',means,best,failures,timestamp)
    # Endpoints cannot be computed until after the persisted model selection above.
    table=[];curves=[];summaries=[];empirical=[];bestpeople=None
    for name in NAMES:
        catalog,y,p=catalog_for(name,records,rr[name]);metrics=st.epoch_metrics(y,p) if y else {};common={'analysis':'EXPLORATORY','model':name,'selected_walch_best':name==best,'failed_outer_folds':','.join(map(str,failures[name])),'inner_macro_F1':means.get(name),'accuracy':float(np.mean(np.asarray(y)==p)) if y else None,**metrics,'WSS_band':st.kappa_wss(metrics.get('kappa'))}
        if failures[name]:
            # Retain the observed epoch metrics; full-cohort endpoints are undefined for a missing fold.
            for cohort in ('MAIN_41','S1_GE5_29'):table.append({**common,'cohort':cohort,'status':'INCOMPLETE_ONE_OUTER_FOLD','n_participants':len({r['pid'] for r in records if (r['pid'],r['night']) in rr[name]})})
            continue
        nights=t03.night_measurements(catalog,eligible,wmap,labels,model=name)
        icc,curve,summary,emp=b2_walch(project,work,nights,name);curves.extend(curve);summaries.extend(summary);empirical.extend({'model':name,**r} for r in emp)
        for cohort in ('MAIN_41','S1_GE5_29'):
            endpoint=b3.endpoint_summary(nights,cohort,name);table.append({**common,**endpoint,'status':'COMPUTED',**icc})
        if name==best:bestpeople=t03.aggregate_people(nights,4)
    need(bestpeople is not None and len(bestpeople)==41,'WALCH_BEST_MAIN_COHORT')
    put(out/'walch_classifier_table.csv',csvbytes(table));put(out/'walch_comparators.csv',csvbytes([r for r in table if r['model']==best]));put(out/'walch_nights_curve.csv',csvbytes(curves));put(out/'walch_b2_summary.csv',csvbytes(summaries));put(out/'walch_empirical_k.csv',csvbytes(empirical))
    ext=external(project,shared,records,factories[best],thresholds,api,work,seals['Sleep-Accel'],a6,score_fn);put(out/'walch_sleepaccel.csv',csvbytes(ext));put(out/'walch_sleepaccel_window_geometry.csv',(work/'external_window_geometry.csv').read_bytes());qcrows=[input_qc_row('BIDSleep',r['participant_id'],r['night_index'],r) for r in coverage]+[input_qc_row('Sleep-Accel',r['participant_id'],1,r) for r in rows(work/'external_window_geometry.csv') if r['window_type']=='watch_primary'];need(len(qcrows)==264,'HF4_QC_ROW_COUNT');put(out/'walch_input_qc.csv',csvbytes(qcrows));print('WALCH_INPUT_QC=PASS rows='+str(len(qcrows)),flush=True)
    val=st.primary_from_person(bestpeople);draws=st.person_bootstrap(bestpeople,2000,SEED);eqrow=core.c2_from_draws(val['DELTA3'],[d['DELTA3'] for d in draws],41,'WALCH_BEST','T03CA2_WALCH_BEST_OOF')
    old=project/OUT/'equivalence.csv';put(out/'equivalence.csv',replace_equivalence(old.read_bytes(),eqrow));print('WALCH_EQUIVALENCE_ONLY_ROW_CHANGED=PASS',flush=True)
    evidence=load(audit);evidence.update({'status':'UPSTREAM_WINDOW_VERIFIED_FULL','compat_shim':SHIM,'scope':'process','upstream_files_modified':0,'regression':'PASS','implementation_choices':['All 47 eligible people/237 nights used for training and epoch/B2 analyses as T03; primary 41/221 and S1 >=5 nights.','Use published activity-count writer AND reader (including upstream pandas header handling), HR and cosine feature builders; only scratch output path changed. HF4: use native seconds and headerless numeric input per A4. Remove nonfinite rows; crop to locked window; stable time sorting per HDCZA; no raw writes or fitted clock shift. Equal timestamps in window: retain first original row for both streams, following locked A5 P6 read_filtered. Apply that same unique-axis rule to BIDSleep because Walch interpolation requires strict time order; A4 epoch binning itself does not collapse duplicate rows. ADD5 calls the existing locked A5 read_filtered with its exact source hash checked; half-open window enforced using nextafter. Audit counts retained in walch_input_qc.csv, coverage and external geometry.','Nonfinite/empty-window features excluded from fitting, forced WAKE for scoring/TST; masked expert labels excluded from fitting and epoch metrics.','Upstream classifier constructors and defaults; no additional scaling/class weighting/grid/smoothing. Unchanged A6 score_validation, threshold tie tolerance 1e-12, closest .5 then lower.','External five-fold tuning on all BIDSleep, sealed Sleep-Accel grid and existing QC. Explicit watch-only QC boundaries are mandatory; PSG sensitivity uses A5 P6 explicit [0,label_last_epoch_end_s] bounds verified against its sealed whole-epoch grid.','B2 single-model projection of unchanged T03B variance/summary/empirical functions and A2 boot_lmm, accepted EEG bootstrap reused; no T03B writes.','Incomplete one-fold classifiers retain observed epoch metrics, no fabricated full-cohort endpoints.','Run timestamp fixed across both seed stages; actual selection-before-TST logged separately.'],'preprocess_version':PREPROCESS_VERSION,'feature_integration_sha256':FEATURE_INTEGRATION_SHA,'staging_revision':'HF4_HF1_CANONICAL_COVERAGE_SCHEMA','locked_read_filtered_sha256':LOCKED_FILTER_SHA,'preprocess_source_hashes':load(package/'preprocess_context_hashes.json'),'classifier_params':params,'inner_scores':scores,'failed_outer_folds':failures,'walch_best':best})
    put(out/'walch_source_audit_v2.json',enc(evidence));put(out/'walch_environment.csv',Path(envfile).read_bytes())
    # Deterministic figures: exact same forest helper as v2 and B2 watch curve.
    fig=output/'figures/T03C';fig.mkdir(parents=True,exist_ok=True);runner.make_figure(fig/'Delta3_Equivalence_Exploratory.png',rows(out/'equivalence.csv'))
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    f,ax=plt.subplots(figsize=(8,5));base=rows(project/'outputs/T03B/nights_curve.csv')
    for name,data in [('M2',[r for r in base if r['model']=='M2']),('B1b_HGB',[r for r in base if r['model']=='B1b_HGB']),('Walch-best: '+best,[r for r in curves if r['model']==best])]:
        need(bool(data),'CURVE_DATA_MISSING '+name);ax.plot([int(r['k_nights']) for r in data],[float(r['RMSE_W_min']) for r in data],label=name)
    ax.set(xlabel='Nights',ylabel='RMSE (min)',title='EXPLORATORY: watch TST nights curve');ax.legend();f.tight_layout();buf=io.BytesIO();f.savefig(buf,format='png',dpi=180,metadata={'Software':'T03CA2'});plt.close(f);put(fig/'Watch_Nights_Curve_Walch_Exploratory.png',buf.getvalue())
    # Per-fold checkpoints are deterministic and local only; keep in the approved cache namespace at publication.
    for p in sorted((work/'folds').glob('*.json')):put(out/'cache/walch_hf4'/p.name,p.read_bytes())
    print('WALCH_C1_STAGE_COMPLETE=PASS',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--shared',type=Path,required=True);p.add_argument('--stage',type=Path,required=True);p.add_argument('--checkout',type=Path,required=True);p.add_argument('--audit',type=Path,required=True);p.add_argument('--envfile',type=Path,required=True);p.add_argument('--timestamp',required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--synthetic',action='store_true');a=p.parse_args()
    try:run_stage(a.project,a.shared,a.stage,a.checkout,a.audit,a.envfile,a.timestamp,a.package,a.synthetic)
    except (AttributeError,TypeError,ImportError):traceback.print_exc();print('WALCH_UPSTREAM_API_OR_INTEGRATION_ERROR=YES',flush=True);return 30
    except Exception as exc:
        traceback.print_exc();msg=str(exc)
        for marker in ('WALCH_EPOCH_DROPPED_GT10_PERCENT','WALCH_CLASSIFIER_FAILURE_GT1','WALCH_SLEEPACCEL_EXCLUSIONS_GT4','WALCH_LMM_BOOTSTRAP_LT95','WALCH_ICC_BOOTSTRAP_LT95','BOOTSTRAP_VALID_BELOW_95_PERCENT','B2_BOOTSTRAP_VALID_BELOW_95','WALCH_NO_COMPLETE_FIVE_FOLD_CLASSIFIER'):
            if marker in msg:print('TASK_BLOCKED='+marker,flush=True);return 30
        print('TASK_FAIL='+type(exc).__name__+' '+msg,flush=True);return 40
    return 0
if __name__=='__main__':sys.exit(main())
