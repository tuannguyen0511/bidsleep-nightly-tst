"""Q3-S3 only: replay accepted Walch, then corrected primary and M3.
Reuse upstream features/classifiers, A6 validation, and T03/A2 statistics.
No external models, curves, equivalence, or reference-noise analysis.
"""
from __future__ import annotations
import argparse, collections, hashlib, importlib.metadata as md, json, math, os, subprocess, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from src.q3 import q3_s1 as s1, q3_s2 as q
from src.t03c import walch_c1 as w
from src.t03c.walch_adapter import adapt_motion_hr
from src.t02_pipeline import a4, a4_models as mm
from src.t03 import runner as t, statistics as st, a2, inputs as inp
from src.t03b import runner as b3

BASE='outputs/Q3/S3'; OLD='outputs/T03C'; NEW='src/q3/q3_s3.py'
ENVROOT='.t03ca2_preflight/run_ej1srsoz'
BEST='Neural Net'; NAMES=w.NAMES; SEED=w.SEED; TOL=1e-6; NBOOT=2000
need=q.need; log=q.log; sha=q.sha; read=q.read; rows=q.rows; put=q.put; jput=q.jput; jb=q.jb; checked=q.checked; inv=q.inv

def table(p,rr):
    need(bool(rr),'EMPTY_TABLE '+str(p));put(p,w.csvbytes(rr))

def finite(v):
    try:
        x=float(v);return x if math.isfinite(x) else None
    except (TypeError,ValueError):return None

def eq(a,b,where):
    x,y=finite(a),finite(b)
    if x is not None and y is not None: ok=abs(x-y)<=TOL
    else:ok=str(a)==str(b)
    need(ok,'REPLAY_FIRST_DIFF '+where+' old='+repr(a)+' replay='+repr(b))

def idx(rr,keys):
    result={tuple(str(x[k]) for k in keys):x for x in rr};need(len(result)==len(rr),'DUPLICATE_ROWS '+repr(keys));return result

def compare(a,b,keys,where,fields=None):
    a,b=idx(a,keys),idx(b,keys);need(set(a)==set(b),'REPLAY_FIRST_DIFF '+where+' keys old_only='+repr(sorted(set(a)-set(b))[:1])+' new_only='+repr(sorted(set(b)-set(a))[:1]))
    for k,x in a.items():
        y=b[k]
        for col in fields or x:
            need(col in y,'REPLAY_FIRST_DIFF '+where+' missing_column '+col)
            eq(x[col],y[col],where+' '+repr(k)+' '+col)

def git(checkout,args):
    return subprocess.check_output(['git','-C',str(checkout),*args],text=True,encoding='utf-8',env={**os.environ,'GIT_OPTIONAL_LOCKS':'0','GIT_TERMINAL_PROMPT':'0'}).strip()

def upstream(p):
    root=p/ENVROOT/'upstream_walch';need(root.is_dir(),'MISSING '+str(root));need(git(root,['rev-parse','HEAD'])==w.COMMIT,'UPSTREAM_COMMIT_MISMATCH');need(not git(root,['status','--porcelain','--untracked-files=no']),'UPSTREAM_TRACKED_DIRTY')
    # Verify every tracked file against the pinned Git blob, not merely the HEAD name.
    files={}
    for line in git(root,['ls-tree','-r','HEAD']).splitlines():
        info,rel=line.split('\t',1);mode,typ,blob=info.split();need(typ=='blob' and mode in ('100644','100755'),'UNSUPPORTED_UPSTREAM_TREE '+rel)
        f=root/rel;checked(f);data=f.read_bytes();need(hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==blob,'UPSTREAM_BLOB_MISMATCH '+rel);files[rel]=sha(f)
    return root,files

def env_versions():
    return dict(sorted((d.metadata['Name'].lower().replace('_','-'),d.version) for d in md.distributions() if d.metadata.get('Name')))

def env_check(p):
    versions=env_versions();expected=read(p/OLD/'walch_source_audit_v2.json')['python_packages'];need(sys.version_info[:2]==(3,11),'WALCH_PYTHON_VERSION')
    for name,v in expected.items():need(versions.get(name)==v,'WALCH_ENV_MISMATCH '+name+' expected='+v+' actual='+str(versions.get(name)))
    return versions

def snapshot(p):
    result={}
    for d in ('src','outputs','plan','configs','audit','reports','logs','figures','tests','release','manuscript'):
        for f in sorted((p/d).rglob('*')):
            if not (f.is_file() or f.is_symlink()):continue
            rel=f.relative_to(p).as_posix()
            if rel==NEW or rel.startswith(BASE+'/') or '__pycache__' in f.parts:continue
            result[rel]=checked(f)
    result['PROJECT_STATE.md']=checked(p/'PROJECT_STATE.md')
    for rel,h in s1.historical(p).items():result[rel]=checked(p/rel,h)
    return result

def preflight(p,bundle):
    raw=q.preflight(p,bundle) # accepted S1, A6 inputs, native labels and old seals
    s2=p/'outputs/Q3/S2';m=read(s2/'t7_manifest.json');need(m['seeds']==[1,12345] and m['byte_identical'] and len(m['corrected_files'])==92 and len(m['replay_files'])==58,'S2_T7_MANIFEST')
    for rel,h in m['corrected_files'].items():checked(q.file_under(s2,rel),h)
    for rel,h in m['replay_files'].items():checked(q.file_under(s2/'replay',rel),h)
    sr=read(s2/'replay_report.json');need(sr['REPLAY_TRAIN']==sr['REPLAY_ENDPOINT']=='PASS' and read(s2/'summary.json')['primary_model']=='M2','S2_NOT_ACCEPTED')
    audit=read(p/OLD/'walch_source_audit_v2.json');need(audit['commit']==w.COMMIT and audit['status']=='UPSTREAM_WINDOW_VERIFIED_FULL' and audit['regression']=='PASS' and audit['upstream_unchanged'] and audit['walch_best']==BEST,'WALCH_AUDIT_NOT_ACCEPTED')
    oldm={x['path']:x['sha256'] for x in rows(p/OLD/'t03c_output_sha256_manifest.csv')}
    needed=[OLD+'/'+x for x in ('walch_best_selection.json','walch_classifier_table.csv','walch_epoch_coverage.csv','walch_input_qc.csv','walch_environment.csv','walch_source_audit_v2.json')]+[f'{OLD}/cache/walch_hf4/{i}_fold{k}.json' for i in range(4) for k in range(5)]
    for rel in needed:need(rel in oldm,'MISSING_MANIFEST_ENTRY '+rel);checked(p/rel,oldm[rel])
    oldsel=read(p/OLD/'walch_best_selection.json');need(oldsel['walch_best']==BEST and all(not a for a in oldsel['failed_outer_folds'].values()),'OLD_WALCH_SELECTION_INCOMPLETE')
    need(w.digest(w.enc({k:v for k,v in oldsel.items() if k!='selection_sha256'}))==oldsel['selection_sha256'],'OLD_SELECTION_DIGEST')
    checkout,files=upstream(p);py=p/ENVROOT/'.venv_t03ca2_walch/Scripts/python.exe';checked(py)
    log('Q3_S3_PREFLIGHT=PASS S2_T7=150/150 OLD_WALCH_FOLDS=20 RAW='+str(len(raw)))
    return raw,checkout,files,py

def score(records,probs,threshold):
    wrapped=[{**r,'primary_y':r['y'],'primary_epoch':r['time'],'primary_X':r['X'],'night_index':r['night']} for r in records]
    return float(mm.score_validation(wrapped,probs,float(threshold),1)['macro_f1'])

def factories_for(p,api):
    factories={a.name:a.classifier for a in api[0].get_classifiers()};need(tuple(factories)==NAMES,'UPSTREAM_CLASSIFIER_NAMES')
    old=read(p/OLD/'walch_source_audit_v2.json')['classifier_params']
    for name,f in factories.items():
        params=f.get_params(deep=False)
        if params.get('random_state','absent') is None:params['random_state']=SEED
        need(w.enc(params)==w.enc(old[name]),'UPSTREAM_CLASSIFIER_PARAMS '+name)
    return factories

def record_key(r):return (r['pid'],int(r['night']))

def feature_records(p,out,token,data,api,corrected):
    records,folds,split,windows,labels,joinmap,cfg=data;cache=out/'feature_checkpoints';cache.mkdir(parents=True,exist_ok=True)
    # Verify the grids against the actual accepted M2 sealed predictions, old or Q3.
    sealroot=p/('outputs/Q3/S2' if corrected else 'outputs/T02');mf=rows(sealroot/('prediction_manifest.csv' if corrected else 'sealed_manifest.csv'))
    sealed={}
    for row in mf:
        if row['model']!='M2':continue
        f=q.file_under(sealroot,row['path']);checked(f,row['sha256']);df=pd.read_parquet(f,engine='pyarrow');df=df[df.window_type=='watch_primary']
        for (pid,night),g in df.groupby(['participant_id','night_index'],sort=False):
            k=(str(pid),int(night));need(k not in sealed and folds[k[0]]==int(row['outer_fold']),'M2_SEALED_GRID_DUPLICATE_OR_FOLD');sealed[k]=g.epoch_utc.to_numpy(dtype=float)
    need(set(sealed)=={(x['pid'],x['night_index']) for x in records},'M2_SEALED_GRID_KEYS')
    nmap={q.key(r):r for r in rows(p/'outputs/T01/night_manifest_bidsleep.csv')};res=[];coverage=[]
    for j,r in enumerate(records,1):
        pid,night=r['pid'],r['night_index'];key=(pid,night);grid=r['primary_epoch'];need(np.array_equal(grid,sealed[key]),'M2_SEALED_GRID_DIFF '+repr(key))
        oldw=windows[key];left=t.parse_time(oldw['window_start_utc']);right=t.parse_time(oldw['window_end_utc']);need(np.isfinite([left,right]).all() and right>left,'WINDOW_INVALID '+repr(key))
        mo,hr,relative=a4.source_location(p.parent/'Shared_Data',nmap[key]);prior=read(p/'outputs/T02/cache/a4_features'/f'{pid}_night{night:02d}.json')
        need(a4.verified_source(p,p.parent/'Shared_Data',relative,'motion.csv')==prior['input']['motion_sha'],'RAW_MOTION_HASH '+relative);need(a4.verified_source(p,p.parent/'Shared_Data',relative,'hr.csv')==prior['input']['hr_sha'],'RAW_HR_HASH '+relative)
        xtoken=w.digest(w.enc({'run':token,'corrected':corrected,'grid':grid.tolist(),'left':left,'right':right,'source':prior['input']}))
        def calc():
            audit={};X=w.features(mo,hr,grid,left,right,api,cache,adapt_motion_hr,audit)
            return {'X':[[float(v) if np.isfinite(v) else None for v in row] for row in X],'audit':audit}
        item=q.checkpoint(cache/f'{pid}_night{night:02d}.json',xtoken,calc);X=np.array(item['X'],dtype=float);need(X.shape==(len(grid),3),'WALCH_FEATURE_SHAPE '+repr(key))
        joins=[joinmap[(key,'primary',s)] for s in q.SOURCES];ix=q.endpoint_idx(joins,labels[key]);y=np.asarray(joins[0][1],dtype=np.int8);need(np.array_equal(y,r['primary_y']),'JOIN_TRAIN_LABEL '+repr(key))
        res.append({'pid':pid,'night':night,'X':X,'time':grid,'idx':ix,'y':y})
        coverage.append({'participant_id':pid,'night_index':night,'n_epochs':len(grid),'n_epoch_dropped':int((~np.isfinite(X).all(axis=1)).sum()),**item['audit']})
        if j%10==0 or j==len(records):log(f'Q3_S3_FEATURES={j}/{len(records)} corrected={int(corrected)}')
    w.check_coverage(res,coverage);put(out/'walch_epoch_coverage.csv',w.coverage_bytes(coverage));table(out/'walch_input_qc.csv',[w.input_qc_row('BIDSleep',r['participant_id'],r['night_index'],r) for r in coverage]);return res,coverage

def classes(records,features=True):
    return set(int(v) for r in records for v in np.unique(r['y'][(r['y']>=0)&(w.valid(r) if features else np.ones(len(r['y']),dtype=bool))]))

def partitions(records,folds,split,cfg,k,train_scope,strict):
    train=[r for r in records if folds[r['pid']]!=k and r['pid'] in train_scope];held=[r for r in records if folds[r['pid']]==k]
    full,outer=b3.split_inner(folds,k,cfg);manifest={x['participant_id']:int(x['inner_fold']) for x in split if int(x['outer_fold'])==k and x['outer_role']=='TRAIN'}
    need(full==manifest,'INNER_SPLIT_MANIFEST_MISMATCH '+str(k));inner={p:i for p,i in full.items() if p in train_scope}
    need(set(inner)=={r['pid'] for r in train} and not set(inner)&outer and train and held,'OUTER_OR_INNER_SCOPE '+str(k));need(set(inner.values())==set(range(4)),'EMPTY_INNER_FOLD '+str(k))
    need(classes(train)=={0,1},'SINGLE_CLASS_OUTER_TRAIN '+str(k))
    if strict:
        held_main=[r for r in held if r['pid'] in train_scope];need(held_main and classes(held_main,False)=={0,1},'UNUSABLE_M3_MAIN_OUTER_TEST '+str(k));need(classes(held,False)=={0,1},'SINGLE_CLASS_OUTER_TEST '+str(k))
    for i in range(4):
        tr=[r for r in train if inner[r['pid']]!=i];va=[r for r in train if inner[r['pid']]==i]
        need(tr and va and not {r['pid'] for r in tr}&{r['pid'] for r in va} and classes(tr)=={0,1},'UNUSABLE_INNER_TRAIN '+str((k,i)))
        if strict:need(classes(va,False)=={0,1} and classes(va)=={0,1},'UNUSABLE_INNER_VALIDATION '+str((k,i)))
    return train,held,inner

def old_folds(p):
    result={}
    for i,name in enumerate(NAMES):
        for k in range(5):
            file=p/OLD/'cache/walch_hf4'/f'{i}_fold{k}.json';doc=read(file);need(doc['fold']==k and doc['payload_sha256']==w.digest(w.enc(doc['payload'])) and doc['payload']['status']=='PASS','OLD_FOLD_CHECKPOINT_INVALID '+str(file));result[(name,k)]=doc['payload']
    return result

def tuning(p,out,token,records,folds,split,cfg,factories,scope,arm,old=None):
    selections=[];part={k:partitions(records,folds,split,cfg,k,scope,arm=='M3') for k in range(5)}
    for name in NAMES:
        for k in range(5):
            train,held,inner=part[k];path=out/'tune'/f'{NAMES.index(name)}_fold{k}.json'
            def calc():
                th,mean,scores=w.tune(factories[name],train,inner,cfg['probability_thresholds'],score);return {'threshold':float(th),'score':float(mean),'inner_scores':[float(v) for v in scores]}
            d=q.checkpoint(path,token+':'+arm+':'+name+':'+str(k),calc);need(d['threshold'] in cfg['probability_thresholds'] and len(d['inner_scores'])==4,'TUNING_RECORD_INVALID');selections.append({'model':name,'fold':k,**d,'training_people':sorted(inner),'inner_assignments':inner,'held_people':sorted({r['pid'] for r in held})})
            if old is not None:
                for c in ('threshold','score'):eq(old[(name,k)][c],d[c],name+' fold='+str(k)+' '+c)
                need(len(old[(name,k)]['inner_scores'])==4,'OLD_INNER_SCORE_COUNT');
                for j,(a,b) in enumerate(zip(old[(name,k)]['inner_scores'],d['inner_scores'])):eq(a,b,name+' fold='+str(k)+' inner='+str(j))
            log(f'Q3_S3_TUNE arm={arm} model={name} fold={k} complete')
    means={n:float(np.mean([r['score'] for r in selections if r['model']==n])) for n in NAMES};rank=sorted(NAMES,key=lambda n:(-means[n],NAMES.index(n)))
    if old is not None:
        oldsel=read(p/OLD/'walch_best_selection.json');eq(oldsel['walch_best'],rank[0],'walch_best');
        for n in NAMES:eq(oldsel['mean_inner_macro_F1'][n],means[n],n+' mean_inner_macro_F1')
    doc={'arm':arm,'analysis':'EXPLORATORY','label':'SUPERSEDED_NONCONFORMANT' if arm=='REPLAY' else ('POST_OUTCOME_SENSITIVITY' if arm=='M3' else 'POST_OUTCOME_CORRECTION'),'walch_best':BEST,'inner_ranking':rank,'mean_inner_macro_F1':means,'old_mean_inner_macro_F1':read(p/OLD/'walch_best_selection.json')['mean_inner_macro_F1'],'folds':selections,'training_people':len(scope),'training_nights':sum(r['pid'] in scope for r in records)}
    jput(out/'selection.json',doc);h=sha(out/'selection.json');put(out/'selection.sha256',(h+'\n').encode());log('Q3_S3_SELECTION_LOCK arm='+arm+' SHA256='+h);return doc,h,part

def predict(out,token,records,factories,selection,h,part,arm):
    checked(out/'selection.json',h);need((out/'selection.sha256').read_text().strip()==h,'SELECTION_HASH_LOCK');manifest=[];pred={n:{} for n in NAMES}
    for sel in selection['folds']:
        name,k=sel['model'],sel['fold'];train,held,_=part[k];th=sel['threshold'];path=out/'predictions'/f'{NAMES.index(name)}_fold{k}.json'
        def calc():
            clf=w.fit(factories[name],train)
            rr=[]
            for r in held:
                prob=w.predict(clf,r);binary=(prob>=th).astype(np.int8);binary[~w.valid(r)]=0
                rr.append({'pid':r['pid'],'night':r['night'],'epoch_utc':r['time'].tolist(),'p':prob.tolist(),'pred_sleep':binary.tolist()})
            return rr
        rr=q.checkpoint(path,token+':'+arm+':'+h+':'+name+':'+str(k),calc);manifest.append({'model':name,'outer_fold':k,'path':path.relative_to(out).as_posix(),'sha256':sha(path),'selection_sha256':h,'n_nights':len(rr),'n_epochs':sum(len(x['p']) for x in rr)})
        expect={record_key(r):r for r in held};need(len(rr)==len(expect),'PREDICT_NIGHT_COUNT')
        for v in rr:
            ky=record_key(v);need(ky in expect and ky not in pred[name],'PREDICT_HELDOUT_DUPLICATE_OR_SCOPE');a=np.asarray(v['p'],dtype=float);r=expect[ky];need(a.shape==(len(r['time']),) and np.isfinite(a).all() and np.all((a>=0)&(a<=1)) and np.all(a[~w.valid(r)]==0),'PREDICT_GRID_OR_INVALID_WAKE');need(np.array_equal(np.asarray(v['epoch_utc']),r['time']),'SEALED_TIME_GRID_MISMATCH');need(np.array_equal(np.asarray(v['pred_sleep']),np.where(w.valid(r),a>=th,False).astype(np.int8)),'SEALED_BINARY_PREDICTION_MISMATCH');pred[name][ky]=(a,th)
        log(f'Q3_S3_PREDICT arm={arm} model={name} fold={k} complete')
    table(out/'prediction_manifest.csv',manifest);mh=sha(out/'prediction_manifest.csv');put(out/'prediction_manifest.sha256',(mh+'\n').encode());log('Q3_S3_PREDICTION_LOCK arm='+arm+' SHA256='+mh)
    for row in manifest:checked(q.file_under(out,row['path']),row['sha256'])
    need(all(set(x)=={record_key(r) for r in records} for x in pred.values()),'PREDICT_FULL_GRID_COVERAGE');return pred

def error_icc(out,nights,name,replay):
    df=b3.b2_df(nights,'error_min');fit=a2.fit_lmm(df);an=a2.anova_icc_oneway(df);gap=abs(fit['icc_lmm']-an['icc_anova']) if fit['converged'] else None;gate='PASS'
    if not fit['converged']:gate='LMM_NOT_CONVERGED'
    elif gap>.10:gate='LMM_ANOVA_GATE_FAIL'
    ci=(None,None);valid=0;boot=[]
    if fit['converged']:
        path=out/'lmm'/f'{NAMES.index(name)}_error_2000.json'
        # Same signal, grouping, seed and 2000 draws as accepted C1. No curve or other signal fits.
        try:boot,ci=a2.boot_lmm(df,'t03ca2_'+name+'_error_min',path,NBOOT,SEED,progress=lambda i,n:log(f'Q3_S3_LMM {name} {i}/{n}'))
        except inp.Blocked as e:
            if 'BOOTSTRAP_VALID_BELOW_95_PERCENT_' not in str(e):raise
            boot=read(path)['records'];gate='LMM_BOOTSTRAP_GATE_FAIL' if gate=='PASS' else gate+';LMM_BOOTSTRAP_GATE_FAIL'
        need(len(boot)==NBOOT,'LMM_DRAWS_INCOMPLETE');valid=sum(x['converged'] and x['icc'] is not None for x in boot)
    jput(out/'lmm'/f'{NAMES.index(name)}_diagnostic.json',{'model':name,'point':fit,'anova':an,'gap':gap,'gate':gate,'bootstrap_valid':valid,'bootstrap_total':len(boot)})
    if replay:need(gate=='PASS','REPLAY_FIRST_DIFF '+name+' error_ICC '+gate)
    log(f'Q3_S3_LMM_GATE model={name} status={gate}')
    return {'ICC_error':fit['icc_lmm'] if gate=='PASS' else None,'ICC_ci_low':ci[0] if gate=='PASS' else None,'ICC_ci_high':ci[1] if gate=='PASS' else None,'ICC_valid':valid,'ICC_gate_status':gate}

def accepted_nights(records,data,old):
    # The accepted run did not publish a separate per-night TST table. Reconstruct
    # from immutable accepted OOF probabilities, thresholds, old grid and native labels.
    _,folds,_,windows,labels,_,_=data;keys={record_key(r) for r in records};out=[]
    for name in NAMES:
        cat={}
        for k in range(5):
            rr=old[(name,k)];expect={record_key(r):r for r in records if folds[r['pid']]==k};seen=set()
            for v in rr['predictions']:
                ky=record_key(v);need(ky in expect and ky not in seen,'ACCEPTED_PREDICTION_SCOPE');seen.add(ky);r=expect[ky];p=np.asarray(v['p'],dtype=float);need(p.shape==(len(r['time']),) and np.isfinite(p).all() and np.all((p>=0)&(p<=1)),'ACCEPTED_PREDICTION_SCHEMA')
                # Invalid-feature probabilities were stored as zero, and every locked threshold is positive.
                ref=labels[ky]['time'];old_idx=np.rint((r['time']-ref[0])/30.).astype(int)
                need(np.all((old_idx>=0)&(old_idx<len(ref))) and np.allclose(ref[old_idx],r['time'],atol=.002,rtol=0),'ACCEPTED_OLD_INDEX_MISMATCH '+repr(ky))
                cat[(name,'watch_primary',*ky)]={'idx':old_idx,'time':r['time'],'pred':(p>=float(rr['threshold'])).astype(np.int8)}
            need(seen==set(expect),'ACCEPTED_PREDICTION_MISSING_NIGHT')
        out.extend(t.night_measurements(cat,keys,windows,labels,model=name))
    return out

def endpoints(out,records,data,selection,pred,arm,oldn=None):
    # Read back sealed manifest before invoking any endpoint.
    checked(out/'prediction_manifest.csv',(out/'prediction_manifest.sha256').read_text().strip())
    _,folds,_,windows,labels,_,_=data;keys={record_key(r) for r in records};rr=[];nightrows=[];persons=[];label=selection['label']
    for name in NAMES:
        cat,y,pr=w.catalog_for(name,records,pred[name]);em=st.epoch_metrics(y,pr);nights=t.night_measurements(cat,keys,windows,labels,model=name)
        if oldn is not None:compare([x for x in oldn if x['model']==name],nights,('model','participant_id','night_index'),'per_night_TST')
        icc=error_icc(out,nights,name,arm=='REPLAY');common={'analysis':'EXPLORATORY','model':name,'selected_walch_best':name==BEST,'failed_outer_folds':'','inner_macro_F1':selection['mean_inner_macro_F1'][name],'accuracy':float(np.mean(np.asarray(y)==pr)),**em,'WSS_band':st.kappa_wss(em['kappa'])}
        nightrows.extend({**x,'label':label,'analysis':'EXPLORATORY'} for x in nights)
        for cohort,minimum in [('MAIN_41',4),('S1_GE5_29',5)]:
            pp=t.aggregate_people(nights,minimum);need(len(pp)==(41 if minimum==4 else 29),'ENDPOINT_COHORT '+cohort)
            persons.extend({'model':name,'cohort':cohort,**x,'label':label,'analysis':'EXPLORATORY'} for x in pp)
            # Use the accepted endpoint orchestration and exact bootstrap implementation.
            endpoint=b3.endpoint_summary(nights,cohort,name);draws=st.person_bootstrap(pp,NBOOT,SEED);table(out/'bootstrap'/f'{NAMES.index(name)}_{cohort}.csv',draws)
            rr.append({**common,**endpoint,'status':'COMPUTED',**icc,'label':label,'epoch_ICC_population':'ALL_ELIGIBLE_47_237','training_population':selection['training_people'],'training_nights':selection['training_nights']})
    table(out/'walch_classifier_table.csv',rr);table(out/'per_night_errors.csv',nightrows);table(out/'per_person_errors.csv',persons);return rr,nightrows,persons

def comparison(old,new,keys,source,target,oldlabel,newlabel):
    aa,bb=idx(old,keys),idx(new,keys);result=[]
    for k in sorted(set(aa)|set(bb)):
        a,b=aa.get(k,{}),bb.get(k,{})
        for col in sorted(set(a)|set(b)):
            if col in keys:continue
            x,y=finite(a.get(col)),finite(b.get(col))
            if x is None and y is None:continue
            result.append({'source_table':source,'target_table':target,'key':json.dumps(k,ensure_ascii=False),'metric':col,'old':x,'new':y,'difference':y-x if x is not None and y is not None else None,'old_label':oldlabel,'new_label':newlabel,'status':'MATCHED' if x is not None and y is not None else 'NOT_AVAILABLE_OR_NOT_REPORTABLE'})
    return result

def flat_selection(sel):
    result=[]
    for r in sel['folds']:
        result.append({'model':r['model'],'fold':r['fold'],'threshold':r['threshold'],'score':r['score'],**{f'inner_{i}':x for i,x in enumerate(r['inner_scores'])}})
    return result

def compare_arms(stage):
    pairs=[('walch_classifier_table.csv',('model','cohort')),('per_night_errors.csv',('model','participant_id','night_index')),('per_person_errors.csv',('model','cohort','participant_id')),('walch_epoch_coverage.csv',('participant_id','night_index')),('walch_input_qc.csv',('dataset','participant_id','night_index'))]
    for arm in ('PRIMARY','M3'):
        comp=[]
        for f,keys in pairs:comp+=comparison(rows(stage/'replay/accepted'/f),rows(stage/arm/f),keys,'REPLAY/accepted/'+f,arm+'/'+f,'SUPERSEDED_NONCONFORMANT','POST_OUTCOME_CORRECTION' if arm=='PRIMARY' else 'POST_OUTCOME_SENSITIVITY')
        comp+=comparison(flat_selection(read(stage/'replay/accepted/selection.json')),flat_selection(read(stage/arm/'selection.json')),('model','fold'),'REPLAY/accepted/selection.json',arm+'/selection.json','SUPERSEDED_NONCONFORMANT','POST_OUTCOME_CORRECTION' if arm=='PRIMARY' else 'POST_OUTCOME_SENSITIVITY')
        table(stage/arm/'old_new_comparison.csv',comp)
    comp=[]
    for f,keys in pairs:comp+=comparison(rows(stage/'PRIMARY'/f),rows(stage/'M3'/f),keys,'PRIMARY/'+f,'M3/'+f,'POST_OUTCOME_CORRECTION','POST_OUTCOME_SENSITIVITY')
    comp+=comparison(flat_selection(read(stage/'PRIMARY/selection.json')),flat_selection(read(stage/'M3/selection.json')),('model','fold'),'PRIMARY/selection.json','M3/selection.json','POST_OUTCOME_CORRECTION','POST_OUTCOME_SENSITIVITY')
    table(stage/'M3_minus_primary.csv',comp)

def synthetic(p,checkout,out):
    api=w.imports(checkout);factories=factories_for(p,api);out.mkdir(parents=True,exist_ok=True)
    # Real upstream features on a deterministic, window-anchored fixture.
    grid=np.arange(0.,1800.,30.);tm=np.arange(0.,1800.,.05);hr=np.arange(1800.,dtype=float)
    mo=np.column_stack([tm,np.zeros(len(tm)),np.zeros(len(tm)),1+.2*np.sin(tm*2*np.pi*5)]);heart=np.column_stack([hr,60+5*np.sin(hr/90)])
    x=w.features(mo,heart,grid,0.,1800.,api,out,adapt_motion_hr);shift=100000.;mo[:,0]+=shift;heart[:,0]+=shift
    z=w.features(mo,heart,grid+shift,shift,1800.+shift,api,out,adapt_motion_hr)
    need(x.shape==z.shape==(60,3) and np.array_equal(x[:,2],z[:,2],equal_nan=True) and np.isfinite(x).all(axis=1).any() and np.isfinite(z).all(axis=1).any(),'SYNTHETIC_WATCH_CLOCK')
    # Same native-mask vs outside-span contract as accepted S2.
    ref=np.array([1,-1,0],dtype=np.int8);lab={'expert_label':{'values':ref},'dreem_label':{'values':ref}};g=np.array([-30.,0.,30.,60.,90.]);joins=[s1.join(g,0.,ref)]*2;ix=q.endpoint_idx(joins,lab);wat,eeg,_=t.tst_pair(lab,{'idx':ix,'pred':np.ones(5,dtype=np.int8)},'expert_label');need(wat==2. and eeg==.5,'SYNTHETIC_NATIVE_MASK_TST')
    # Test fold membership, scope restriction and invalid feature WAKE for all families.
    rng=np.random.default_rng(SEED);cfg=read(p/'configs/t02_a6_config.json');folds={f'p{i:02d}':i%5 for i in range(20)};split=[];records=[]
    for k in range(5):
        im,_=b3.split_inner(folds,k,cfg);split.extend({'participant_id':pid,'outer_fold':k,'outer_role':'TRAIN','inner_fold':v} for pid,v in im.items())
    for pid in folds:
        X=rng.normal(size=(60,3));X[0,0]=np.nan;y=np.tile([0,1],30).astype(np.int8);records.append({'pid':pid,'night':1,'X':X,'time':grid,'idx':np.arange(60),'y':y})
    scope=set(folds)-{'p00'};tr,held,inner=partitions(records,folds,split,cfg,1,scope,True);need('p00' not in inner and not {x['pid'] for x in tr}&{x['pid'] for x in held} and len(held)==4,'SYNTHETIC_SCOPE')
    for name,f in factories.items():
        cl=w.fit(f,tr);need(all(w.predict(cl,r)[0]==0 for r in held),'SYNTHETIC_INVALID_FEATURE_WAKE '+name)
    try:partitions(records,folds,split,cfg,1,{'p00'},True)
    except RuntimeError:pass
    else:raise RuntimeError('SYNTHETIC_EMPTY_FOLD_NOT_REJECTED')
    try:eq(1,1.000002,'synthetic')
    except RuntimeError:pass
    else:raise RuntimeError('SYNTHETIC_REPLAY_TOLERANCE_NOT_ENFORCED')
    log('Q3_S3_SYNTHETIC=PASS upstream_clock mask_vs_outside heldout_scope empty_fold invalid_wake replay_tolerance')

def phase(p,checkout,stage,token,which):
    versions=env_check(p);log('Q3_S3_WALCH_ENV='+json.dumps(versions,sort_keys=True));s1.apis(p);api=w.imports(checkout);factories=factories_for(p,api)
    if which=='replay':
        data=q.load_data(p,False);out=stage/'replay';out.mkdir(parents=True,exist_ok=True);records,cov=feature_records(p,out,token,data,api,False)
        compare(rows(p/OLD/'walch_epoch_coverage.csv'),rows(out/'walch_epoch_coverage.csv'),('participant_id','night_index'),'coverage')
        compare([x for x in rows(p/OLD/'walch_input_qc.csv') if x['dataset']=='BIDSleep'],rows(out/'walch_input_qc.csv'),('dataset','participant_id','night_index'),'input_QC')
        old=old_folds(p);_,folds,split,_,_,_,cfg=data;sel,h,part=tuning(p,out,token,records,folds,split,cfg,factories,set(folds),'REPLAY',old)
        pred=predict(out,token,records,factories,sel,h,part,'REPLAY');oldn=accepted_nights(records,data,old);rr,nn,pp=endpoints(out,records,data,sel,pred,'REPLAY',oldn)
        compare(rows(p/OLD/'walch_classifier_table.csv'),rows(out/'walch_classifier_table.csv'),('model','cohort'),'classifier_table')
        # Preserve accepted values verbatim; do not use tolerance-matched replay numbers as historical values.
        accepted=out/'accepted';accepted.mkdir(exist_ok=True)
        for f in ('walch_classifier_table.csv','walch_epoch_coverage.csv'):put(accepted/f,(p/OLD/f).read_bytes())
        table(accepted/'walch_input_qc.csv',[x for x in rows(p/OLD/'walch_input_qc.csv') if x['dataset']=='BIDSleep'])
        table(accepted/'per_night_errors.csv',oldn)
        table(accepted/'per_person_errors.csv',[{'model':name,'cohort':cohort,**x} for name in NAMES for cohort,minimum in [('MAIN_41',4),('S1_GE5_29',5)] for x in t.aggregate_people([n for n in oldn if n['model']==name],minimum)])
        jput(accepted/'selection.json',{'folds':[{'model':name,'fold':k,**{f:old[(name,k)][f] for f in ('threshold','score','inner_scores')}} for name in NAMES for k in range(5)]})
        jput(out/'replay_report.json',{'REPLAY':'PASS','tolerance':TOL,'accepted_selection_sha256':sha(p/OLD/'walch_best_selection.json'),'old_per_night_basis':'20 SHA-verified accepted fold checkpoints + old sealed M2 grid + native labels','old_classifier_table_sha256':sha(p/OLD/'walch_classifier_table.csv'),'environment':versions});log('Q3_S3_REPLAY=PASS')
    else:
        gate=read(stage.parent/'replay_gate.json');need(gate['run_token']==token and gate['REPLAY']=='PASS','CORRECTED_BEFORE_REPLAY_GATE');need(gate['files']==inv(stage/'replay'),'REPLAY_GATE_HASH_CONFLICT')
        data=q.load_data(p,True);_,folds,split,_,_,_,cfg=data;shared=stage/'corrected_features';shared.mkdir(parents=True,exist_ok=True);records,cov=feature_records(p,shared,token,data,api,True);counts=collections.Counter(r['pid'] for r in records);main={pid for pid,n in counts.items() if n>=4};need(len(main)==41 and sum(counts[x] for x in main)==221,'M3_SCOPE_COUNT')
        locked={};predictions={}
        for arm,scope in [('PRIMARY',set(folds)),('M3',main)]:
            out=stage/arm;out.mkdir(parents=True,exist_ok=True)
            for f in ('walch_epoch_coverage.csv','walch_input_qc.csv'):put(out/f,(shared/f).read_bytes())
            locked[arm]=tuning(p,out,token,records,folds,split,cfg,factories,scope,arm)
        # Both selections sealed before either arm makes any held-out predictions.
        for arm in ('PRIMARY','M3'):
            sel,h,part=locked[arm];predictions[arm]=predict(stage/arm,token,records,factories,sel,h,part,arm)
        # Both prediction manifests sealed before either arm computes endpoints.
        for arm in ('PRIMARY','M3'):
            endpoints(stage/arm,records,data,locked[arm][0],predictions[arm],arm);log('Q3_S3_ARM='+arm+' COMPLETE')
        compare_arms(stage);jput(stage/'cohort_changes.json',read(p/'outputs/Q3/S1/cohort_changes.json')['M3']);log('Q3_S3_CORRECTED=PASS')

def execute(p,bundle):
    before=None;raw=None;status='FAIL';replay='FAIL';t7='NOT_RUN';prot='NA';summary=None;out=p/BASE;phase_name='PREFLIGHT';versions={}
    try:
        raw,checkout,upfiles,py=preflight(p,bundle);before=snapshot(p);prot=f'{len(before)}/{len(before)}';out.mkdir(parents=True,exist_ok=True);jput(out/'protected_before.json',before)
        env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','NUMEXPR_NUM_THREADS':'1','PYTHONHASHSEED':'1'}
        # The accepted Walch launcher used these same single-thread settings.
        versions=json.loads(subprocess.check_output([str(py),'-c','import importlib.metadata as m,json;print(json.dumps({d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions() if d.metadata.get("Name")}))'],env=env,text=True));log('Q3_S3_ENV='+json.dumps(versions,sort_keys=True))
        token=hashlib.sha256(jb({'protected':before,'raw':raw,'upstream':upfiles,'adapter':sha(Path(__file__)),'walch_environment':versions,'t02_environment':env_versions()})).hexdigest();jput(out/'input_manifest.json',{'run_token':token,'raw_sha256':raw,'upstream_sha256':upfiles,'walch_environment':versions,'context_sha256':read(bundle/'context_sha256.json')})
        parent=out/'_staging'/token[:20];parent.mkdir(parents=True,exist_ok=True);stages=[parent/f'seed_{seed}' for seed in (1,12345)]
        phase_name='SYNTHETIC';subprocess.run([str(py),'-m','src.q3.q3_s3','--project',str(p),'--checkout',str(checkout),'--stage',str(parent/'synthetic'),'--phase','synthetic'],env=env,cwd=p,check=True)
        for which in ('replay','corrected'):
            phase_name=which
            for seed,stage in zip((1,12345),stages):
                stage.mkdir(parents=True,exist_ok=True);done=stage/(which+'_complete.json');paths=['replay'] if which=='replay' else ['PRIMARY','M3','corrected_features','M3_minus_primary.csv','cohort_changes.json']
                def inventory():
                    result={}
                    for path in paths:
                        f=stage/path
                        if f.is_file():result[path]=sha(f)
                        else:need(f.is_dir(),'MISSING_STAGE '+str(f));result.update({path+'/'+r:h for r,h in inv(f).items()})
                    return result
                if done.exists():need(read(done)==inventory(),'STAGE_CHECKPOINT_SHA '+str(done));log(f'Q3_S3_STAGE_REUSED phase={which} seed={seed}')
                else:
                    rc=subprocess.run([str(py),'-m','src.q3.q3_s3','--project',str(p),'--checkout',str(checkout),'--stage',str(stage),'--token',token,'--phase',which],cwd=p,env={**env,'PYTHONHASHSEED':str(seed)}).returncode
                    if rc:
                        failure=stage/(which+'_first_failure.json');raise RuntimeError(read(failure)['reason'] if failure.is_file() else 'WORKER_EXIT '+str(rc))
                    jput(done,inventory())
            a,b=(read(x/(which+'_complete.json')) for x in stages);diff=sorted(k for k in set(a)|set(b) if a.get(k)!=b.get(k));need(a and not diff,'T7_BYTE_MISMATCH '+which+' '+repr([(k,a.get(k),b.get(k)) for k in diff[:1]]));log(f'Q3_S3_T7_{which.upper()}=PASS files={len(a)}/{len(a)}')
            if which=='replay':
                for x in stages:need(read(x/'replay/replay_report.json')['REPLAY']=='PASS','REPLAY_REPORT_NOT_PASS')
                jput(parent/'replay_gate.json',{'run_token':token,'REPLAY':'PASS','files':inv(stages[0]/'replay')});replay='PASS';replay_files=a
            else:corrected_files=a
        need(snapshot(p)==before,'PROTECTED_CHANGED_PREPUBLICATION');need(upstream(p)[1]==upfiles,'UPSTREAM_CHANGED')
        for rel,h in raw.items():checked(p.parent/'Shared_Data/raw/BIDSleep_v1.0.1/extracted'/rel,h)
        for rel,h in sorted({**replay_files,**corrected_files}.items()):checked(stages[0]/rel,h);put(out/rel,(stages[0]/rel).read_bytes())
        jput(out/'t7_manifest.json',{'seeds':[1,12345],'byte_identical':True,'replay_files':replay_files,'corrected_files':corrected_files});t7=f'{len(replay_files)+len(corrected_files)}/{len(replay_files)+len(corrected_files)}'
        summary=[next(x for x in rows(out/arm/'walch_classifier_table.csv') if x['model']==BEST and x['cohort']=='MAIN_41') for arm in ('PRIMARY','M3')];status='PASS'
    except Exception as e:
        traceback.print_exc();log('Q3_S3_ERROR='+str(e));log('Q3_S3_FAILURE_PHASE='+phase_name)
        if before is not None:
            jput(out/'failures'/(hashlib.sha256(jb({'phase':phase_name,'reason':str(e)})).hexdigest()+'.json'),{'phase':phase_name,'reason':str(e),'replay':replay,'walch_environment':versions})
    finally:
        if before is not None:
            try:
                after=snapshot(p);prot=f'{sum(after.get(k)==v for k,v in before.items())}/{len(before)}';need(after==before,'PROTECTED_CHANGED');jput(out/'protected_after.json',after);need(upstream(p)[1]==upfiles,'UPSTREAM_CHANGED_POST');log('Q3_PROTECTED_POST=PASS files='+prot)
                for rel,h in raw.items():checked(p.parent/'Shared_Data/raw/BIDSleep_v1.0.1/extracted'/rel,h)
                log('Q3_RAW_POST=PASS files='+str(len(raw)))
            except Exception as e:status='FAIL';log('Q3_S3_POST_ERROR='+str(e))
        def delta(x):return f'{x["DELTA3_min"]}[{x["DELTA3_ci_low"]};{x["DELTA3_ci_high"]}]'
        log('DOWNLOAD=NONE PACKAGES_INSTALLED=NONE SCOPE=Q3_S3_ONLY WALCH_BEST=Neural Net PRIMARY_MODEL=M2')
        log(f'Q3_S3={status} REPLAY={replay} N={"41/221" if summary else "NA/NA"} WALCH_DELTA3={delta(summary[0]) if summary else "NA[NA;NA]"} (OLD=-7.26) WALCH_MAE_W3={summary[0]["MAE_W3_min"] if summary else "NA"} WALCH_ICC={(summary[0]["ICC_error"] or "NA") if summary else "NA"} M3_DELTA3={delta(summary[1]) if summary else "NA[NA;NA]"} T7={t7} PROTECTED={prot}')
    return 0 if status=='PASS' else 40

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--bundle',type=Path);ap.add_argument('--checkout',type=Path);ap.add_argument('--stage',type=Path);ap.add_argument('--token');ap.add_argument('--phase',choices=['synthetic','replay','corrected']);a=ap.parse_args();p=a.project.resolve()
    if a.phase:
        try:
            s1.apis(p)
            if a.phase=='synthetic':env_check(p);synthetic(p,a.checkout.resolve(),a.stage.resolve())
            else:phase(p,a.checkout.resolve(),a.stage.resolve(),a.token,a.phase)
            return 0
        except Exception as e:
            traceback.print_exc();log('Q3_S3_FIRST_FAILURE='+str(e));log('Q3_S3_ENV='+json.dumps(env_versions(),sort_keys=True));failure=a.stage.resolve()/(a.phase+'_first_failure.json')
            if not failure.exists():jput(failure,{'phase':a.phase,'reason':str(e),'environment':env_versions()})
            return 40
    need(a.bundle is not None,'BUNDLE_REQUIRED');return execute(p,a.bundle.resolve())
if __name__=='__main__':sys.exit(main())
