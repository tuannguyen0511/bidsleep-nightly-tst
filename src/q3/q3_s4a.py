"""Q3-S4A only. Locked GB and T03B/A2 numerical kernels; no refit of M2/Walch.
All new outputs exploratory; old replay is an absolute 1e-6 acceptance gate.
"""
from __future__ import annotations
import argparse, collections, hashlib, json, math, os, subprocess, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from src.q3 import q3_s1 as s1, q3_s2 as q, q3_s3 as s3
from src.t03b import runner as b, core, gb
from src.t03 import runner as t, statistics as st, a2, inputs as inp
from src.t02_pipeline import stage1, a4_features as ft

PROJECT='NCHU_5090_A02'; ORDER=PROJECT+'-Q3-S4A'; BASE='outputs/Q3/S4A'; NEW='src/q3/q3_s4a.py'
SEED=20261121; N=2000; TOL=1e-6; GB='B1b_HGB'; NN='Neural Net'; SIGS=('error_min','TST_watch_min','TST_EEG_min')
need=q.need; log=q.log; sha=q.sha; read=q.read; rows=q.rows; put=q.put; jput=q.jput; jb=q.jb; checked=q.checked; inv=q.inv
CLASS='POST_OUTCOME_CORRECTION'; DIAG='POST_OUTCOME_DIAGNOSTIC;REFERENCE_CONDITIONAL_SENSITIVITY'; OLD='SUPERSEDED_NONCONFORMANT'
THREADS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS')

def table(path,rr):
    need(bool(rr),'EMPTY_TABLE '+str(path)); fields=list(dict.fromkeys(k for r in rr for k in r));q.table(path,rr,fields)

def compare(old,new,keys,where):
    # Compare every historical field; normalize empty cells only, no rounding.
    s3.compare(old,[{k:q.norm(v) for k,v in r.items()} for r in new],keys,where)

def manifest(p,rel,col):
    rr=rows(p/rel); d={r[col]:r['sha256'] for r in rr};need(len(d)==len(rr),'DUPLICATE_MANIFEST '+rel);return d

def verify(p,man,rel):
    need(rel in man,'MISSING_HASH_IN_MANIFEST '+rel);return checked(p/rel,man[rel])

def snapshot(p):
    result={}
    for d in ('src','outputs','plan','configs','audit','reports','logs','figures','tests','release','manuscript'):
        root=p/d
        if not root.exists():continue
        for f in sorted(root.rglob('*')):
            if not (f.is_file() or f.is_symlink()):continue
            rel=f.relative_to(p).as_posix()
            if rel==NEW or rel.startswith(BASE+'/') or '__pycache__' in f.parts:continue
            result[rel]=checked(f)
    result['PROJECT_STATE.md']=checked(p/'PROJECT_STATE.md')
    result.update(s1.historical(p));return result

def check_env(walch,p):
    need(all(os.environ.get(k)=='1' for k in THREADS) and os.environ.get('PYTHONDONTWRITEBYTECODE')=='1','ENV_THREADS_OR_BYTECODE')
    if walch:s3.env_check(p)
    else:stage1.check_environment()
    need(__import__('statsmodels').__version__=='0.14.6','STATSMODELS_VERSION');
    # Actual executable path must be the approved environment, not merely same versions.
    target=p/(s3.ENVROOT+'/.venv_t03ca2_walch/Scripts/python.exe' if walch else '.venv_t02/Scripts/python.exe')
    need(Path(sys.executable).resolve()==target.resolve(),'VENV_EXECUTABLE_MISMATCH '+str(sys.executable))

def preflight(p,bundle):
    check_env(False,p);raw=q.preflight(p,bundle);s1.apis(p)
    for stage,nr,nc in [('S2',58,92),('S3',586,690)]:
        root=p/'outputs/Q3'/stage;d=read(root/'t7_manifest.json');need(d['seeds']==[1,12345] and d['byte_identical'] is True and len(d['replay_files'])==nr and len(d['corrected_files'])==nc,stage+'_T7_NOT_ACCEPTED')
        for k,h in d['corrected_files'].items():checked(q.file_under(root,k),h)
        for k,h in d['replay_files'].items():checked(q.file_under(root/'replay' if stage=='S2' else root,k),h)
    need(read(p/'outputs/Q3/S2/summary.json')['primary_model']=='M2','M2_NOT_PRIMARY')
    need(read(p/'outputs/Q3/S3/PRIMARY/selection.json')['walch_best']==NN,'WALCH_BEST_CHANGED')
    mb=manifest(p,'outputs/T03B/t03b_output_sha256_manifest.csv','file');mc=manifest(p,'outputs/T03C/t03c_output_sha256_manifest.csv','path');ma=manifest(p,'outputs/T03/a2_output_sha256_manifest.csv','file')
    for f in ('b1b_outer_parameters.csv','comparators.csv','variance_decomposition.csv','nights_curve.csv','empirical_k.csv','song_source_audit.json'):
        verify(p,mb,'outputs/T03B/'+f)
    for f in ('walch_b2_summary.csv','walch_nights_curve.csv','walch_empirical_k.csv','walch_classifier_table.csv','walch_source_audit_v2.json'):
        verify(p,mc,'outputs/T03C/'+f)
    for f in ('watch_error','EEG_TST'):verify(p,ma,'outputs/T03/checkpoints/t03_a2_icc_'+f+'_2000.json')
    for f in ('M2_TST_watch_min','B1b_HGB_TST_watch_min','B1b_HGB_error_min'):verify(p,mb,'outputs/T03B/cache/bootstrap/'+f+'_2000.json')
    # All old feature61 packets verified against accepted manifest, not reconstructed from guesses.
    oldwindows=[r for r in rows(p/'outputs/T02/windows_bidsleep.csv') if q.eligible(r)];need(len(oldwindows)==237,'OLD_WINDOW_COUNT')
    for r in oldwindows:
        stem=f"{r['participant_id']}_night{int(r['night_index']):02d}"
        for ext in ('.npz','.json'):verify(p,mb,'outputs/T03B/cache/feature61/'+stem+ext)
    py=p/s3.ENVROOT/'.venv_t03ca2_walch/Scripts/python.exe';checked(py)
    subprocess.run([str(py),'-m','src.q3.q3_s4a','--project',str(p),'--phase','env'],cwd=p,check=True)
    log('Q3_S4A_PREFLIGHT=PASS S1_S2_S3_SHA=PASS RAW='+str(len(raw)))
    return raw,py

def augmented(p,data,corrected):
    records,_,_,windows,*_=data;ans=[]
    for r in records:
        k=(r['pid'],r['night_index']);w=windows[k]
        if corrected:
            d={}
            for typ,lo,hi in [('primary','window_start_utc','window_end_utc'),('sensitivity','sensitivity_start_utc','sensitivity_end_utc')]:
                g,X,_,_=gb.with_61(r[typ+'_epoch'],r[typ+'_act'],r[typ+'_dz'],r[typ+'_hr'],t.parse_time(w[lo]),t.parse_time(w[hi]),float(r['primary_hr_baseline']))
                need(np.array_equal(g,r[typ+'_epoch']),'GB_CORRECTED_GRID '+repr((k,typ)))
                d[typ+'_XB']=X
        else:
            stem=f'{k[0]}_night{k[1]:02d}';f=p/'outputs/T03B/cache/feature61'/f'{stem}.npz';meta=read(f.with_suffix('.json'));checked(f,meta['sha256']);d=q.npz(f)
            for typ in ('primary','sensitivity'):need(np.array_equal(d[typ+'_epoch'],r[typ+'_epoch']),'GB_OLD_GRID '+repr(k))
        for typ in ('primary','sensitivity'):
            need(d[typ+'_XB'].shape==(len(r[typ+'_epoch']),30) and np.allclose(d[typ+'_XB'][:,:20],r[typ+'_X'],rtol=1e-9,atol=1e-8,equal_nan=True),'GB_FIRST20_CHANGED '+repr((k,typ)))
        ans.append({**r,**d})
    return ans

def check_selection(old,new):
    s3.eq(old['inner_macro_f1'],new['inner_macro_f1'],'B1b inner mean fold '+str(new['outer_fold']))
    need(json.loads(old['best_params_json'])==json.loads(new['best_params_json']),'REPLAY_FIRST_DIFF B1b params fold '+str(new['outer_fold'])+' old='+old['best_params_json']+' new='+new['best_params_json'])
    for k in ('inner_n','train_n_people','test_n_people'):s3.eq(old[k],new[k],'B1b '+k)

def gb_run(p,data,out,token,replay):
    records=augmented(p,data,not replay);_,folds,split,*_,cfg=data;bcfg=read(p/'configs/t03b_config.json')
    need(bcfg['gb_grid']==gb.GB_GRID and bcfg['seed']==SEED and bcfg['bootstrap']==N,'GB_CONFIG_CHANGED')
    old={int(x['outer_fold']):x for x in rows(p/'outputs/T03B/b1b_outer_parameters.csv')};sels=[];part={}
    for k in range(5):
        tr,te,inner,held=q.partitions(records,folds,split,k,cfg);part[k]=(tr,te,held)
        selected=q.checkpoint(out/'tune'/f'fold{k}.json',token+':GB:tune:'+str(k),lambda:gb.tune(tr,inner,held,bcfg['thresholds'],bcfg['smoothing'],SEED))
        need(selected['inner_n']==4 and selected['grid_candidates']==8*len(bcfg['thresholds'])*len(bcfg['smoothing']),'GB_TUNE_GRID_COUNT')
        row={'outer_fold':k,'model':GB,'best_params_json':json.dumps(selected['params'],sort_keys=True),'inner_macro_f1':selected['inner_macro_f1'],'inner_n':4,'train_n_people':len(inner),'test_n_people':len(held),'analysis':'EXPLORATORY'}
        if replay:check_selection(old[k],row)
        sels.append(row);log(f'Q3_S4A_B1B_TUNE fold={k} replay={replay}')
    table(out/'b1b_outer_parameters.csv',sels);h=sha(out/'b1b_outer_parameters.csv');put(out/'selection.sha256',(h+'\n').encode());log('Q3_S4A_GB_SELECTION_SHA='+h)
    # All five selections locked before *any* held-out prediction. No held-out labels passed to prediction.
    preds=[];mf=[]
    for sel in sels:
        k=sel['outer_fold'];tr,te,held=part[k];checked(out/'b1b_outer_parameters.csv',h);params=json.loads(sel['best_params_json'])
        def calc():
            clf=gb.fit(tr,**{x:params[x] for x in ('learning_rate','max_leaf_nodes','max_iter')},seed=SEED)
            targets=[{x:r[x] for x in ('pid','night_index','primary_XB','primary_epoch','sensitivity_XB','sensitivity_epoch')} for r in te]
            return gb.predict_records(clf,targets,params)
        f=out/'predictions'/f'fold{k}.json';rr=q.checkpoint(f,token+':GB:pred:'+h+':'+str(k),calc)
        need(all(x['participant_id'] in held for x in rr),'GB_HELDOUT_SCOPE')
        mf.append({'model':GB,'outer_fold':k,'path':f.relative_to(out).as_posix(),'sha256':sha(f),'selection_sha256':h,'rows':len(rr)});preds.extend(rr);log(f'Q3_S4A_B1B_PRED fold={k} replay={replay}')
    table(out/'prediction_manifest.csv',mf);mh=sha(out/'prediction_manifest.csv');put(out/'prediction_manifest.sha256',(mh+'\n').encode());log('Q3_S4A_GB_PREDICTION_SHA='+mh)
    checked(out/'prediction_manifest.csv',mh)
    for x in mf:checked(out/x['path'],x['sha256'])
    if replay:cat,em=b.comparator_catalog(preds,folds,data[4])
    else:
        cat=make_catalog(data,GB,preds,conditional=True);em=t.aggregate_epoch_metrics(cat,data[4],GB)
    nights=measure(data,cat,GB);return nights,em,cat

def make_catalog(data,model,preds,conditional=False):
    rec,folds,_,_,labels,joins,_=data;lookup={(x['pid'],x['night_index']):x for x in rec};bucket=collections.defaultdict(list)
    for r in preds:
        k=(str(r['participant_id']),int(r['night_index']));typ=r['window_type'];need(k in lookup and typ in ('watch_primary','dreem_sensitivity'),'PRED_SCOPE');bucket[(typ,*k)].append(r)
    expected={(typ,*k) for k in lookup for typ in (('watch_primary','dreem_sensitivity') if conditional else ('watch_primary',))};need(set(bucket)==expected,'PRED_NIGHT_COVERAGE '+model)
    cat={}
    for (kind,pid,night),rr in sorted(bucket.items()):
        k=(pid,night);typ='primary' if kind=='watch_primary' else 'sensitivity';time=np.asarray([float(x['epoch_utc']) for x in rr]);pred=np.asarray([int(x['pred_sleep']) for x in rr],dtype=np.int8)
        need(np.array_equal(time,lookup[k][typ+'_epoch']) and np.isin(pred,[0,1]).all(),'PRED_GRID '+repr((model,k,kind)))
        idx=q.endpoint_idx([joins[(k,typ,s)] for s in q.SOURCES],labels[k]);cat[(model,kind,*k)]={'idx':idx,'time':time,'pred':pred}
    return cat

def measure(data,cat,model):
    return t.night_measurements(cat,{(x['pid'],x['night_index']) for x in data[0]},data[3],data[4],model=model)

def diag_pred(native,record,inside):
    # Keep same grid and same native masks; only zero predictions outside native expert span.
    idx=record['idx'];need(np.array_equal(inside,idx<len(native['expert_label']['values'])),'DIAG_SPAN_MISMATCH')
    pred=np.asarray(record['pred']);out={**record,'pred':np.where(inside,pred,0).astype(np.int8)}
    w,e,_=t.tst_pair(native,record,'expert_label');wd,ed,_=t.tst_pair(native,out,'expert_label')
    need(e==ed and w-wd==.5*np.count_nonzero((~inside)&(pred==1)) and np.array_equal(pred[inside],out['pred'][inside]),'DIAG_CHANGED_INSIDE_OR_EEG');return out

def diagnostic(data,cat,model):
    cat2={}
    for key,record in cat.items():
        m,kind,pid,night=key
        if kind!='watch_primary':continue
        k=(pid,night);cat2[key]=diag_pred(data[4][k],record,data[5][(k,'primary','expert_label')][2])
    return measure(data,cat2,model)

def m2_catalog(p,data):
    root=p/'outputs/Q3/S2';mf=rows(root/'prediction_manifest.csv');checked(root/'prediction_manifest.csv',(root/'prediction_manifest.sha256').read_text().strip());h=checked(root/'selection.json',(root/'selection.sha256').read_text().strip());rr=[]
    use=[x for x in mf if x['model']=='M2'];need(len(use)==5 and {int(x['outer_fold']) for x in use}==set(range(5)),'M2_SEAL_FOLDS')
    for x in use:
        need(x['selection_sha256']==h,'M2_SELECTION_CHAIN');f=q.file_under(root,x['path']);checked(f,x['sha256']);frame=pd.read_parquet(f,engine='pyarrow');need(len(frame)==int(x['rows']),'M2_SEAL_ROWS')
        need(all(data[1][str(pid)]==int(x['outer_fold']) for pid in frame['participant_id'].unique()),'M2_OUTER_SCOPE');rr.extend(frame[frame.window_type=='watch_primary'].to_dict('records'))
    return make_catalog(data,'M2',rr)

def walch_catalog(p,data):
    root=p/'outputs/Q3/S3/PRIMARY';mf=rows(root/'prediction_manifest.csv');checked(root/'prediction_manifest.csv',(root/'prediction_manifest.sha256').read_text().strip());h=checked(root/'selection.json',(root/'selection.sha256').read_text().strip());sel=read(root/'selection.json');need(sel['walch_best']==NN,'NN_SELECTION');rr=[]
    use=[x for x in mf if x['model']==NN];need(len(use)==5 and {int(x['outer_fold']) for x in use}==set(range(5)),'NN_SEAL_FOLDS')
    for x in use:
        need(x['selection_sha256']==h,'NN_SELECTION_CHAIN');f=q.file_under(root,x['path']);checked(f,x['sha256']);checked(f,f.with_suffix(f.suffix+'.sha256').read_text().strip());data0=read(f)['result'];need(len(data0)==int(x['n_nights']) and sum(len(v['p']) for v in data0)==int(x['n_epochs']),'NN_SEAL_COUNT')
        th=next(v['threshold'] for v in sel['folds'] if v['model']==NN and v['fold']==int(x['outer_fold']))
        for v in data0:
            need(data[1][v['pid']]==int(x['outer_fold']) and len(v['epoch_utc'])==len(v['pred_sleep'])==len(v['p']),'NN_OUTER_SCOPE')
            need(np.array_equal(np.asarray(v['pred_sleep']),np.asarray(v['p'])>=th),'NN_THRESHOLD_CHAIN')
            rr.extend({'participant_id':v['pid'],'night_index':v['night'],'epoch_utc':g,'pred_sleep':z,'window_type':'watch_primary'} for g,z in zip(v['epoch_utc'],v['pred_sleep']))
    return make_catalog(data,NN,rr)

def old_boot_sources(p,model,replay,diag):
    # Accepted EEG is identical in all arms; require exact A2 input token.
    src={'TST_EEG_min':(p/'outputs/T03/checkpoints/t03_a2_icc_EEG_TST_2000.json','EEG_TST')}
    if replay and model=='M2':
        src.update(error_min=(p/'outputs/T03/checkpoints/t03_a2_icc_watch_error_2000.json','watch_error'),TST_watch_min=(p/'outputs/T03B/cache/bootstrap/M2_TST_watch_min_2000.json','t03b_M2_TST_watch_min'))
    elif replay and model==GB:
        for s in ('error_min','TST_watch_min'):src[s]=(p/f'outputs/T03B/cache/bootstrap/{GB}_{s}_2000.json','t03b_'+GB+'_'+s)
    elif replay and model in s3.NAMES:
        src['error_min']=(p/f'outputs/Q3/S3/replay/lmm/{s3.NAMES.index(model)}_error_2000.json','t03ca2_'+model+'_error_min')
    elif not diag and model=='M2':src['error_min']=(p/'outputs/Q3/S2/checkpoints/t03_a2_icc_watch_error_2000.json','watch_error')
    elif not diag and model==NN:src['error_min']=(p/f'outputs/Q3/S3/PRIMARY/lmm/{s3.NAMES.index(NN)}_error_2000.json','t03ca2_'+NN+'_error_min')
    return src

def fit_signals(p,out,nights,model,replay,diag):
    fits={};boots={};gates={};docs={};sources=old_boot_sources(p,model,replay,diag)
    for signal in SIGS:
        df=b.b2_df(nights,signal);fit=a2.fit_lmm(df);an=a2.anova_icc_oneway(df);gap=abs(fit['icc_lmm']-an['icc_anova']) if fit['converged'] else None
        gate='PASS' if fit['converged'] else 'LMM_NOT_CONVERGED'
        # T03B historical replay checks the error ICC; EEG A2 was also gated.
        # Corrected arms apply the Director's A2 rule independently to L1-L3.
        if fit['converged'] and gap>.10 and (not replay or signal!='TST_watch_min'):gate='LMM_ANOVA_GATE_FAIL'
        path=out/'lmm'/f'{signal}_2000.json';source=None
        if signal in sources:
            source,kind=sources[signal];checked(source);doc=read(source);tok,_=a2.bootstrap_token(df,kind,N,SEED)
            need(doc['input_sha256']==tok,('REPLAY_FIRST_DIFF ' if replay else '')+'BOOTSTRAP_INPUT_TOKEN '+str(source)+' expected='+str(doc['input_sha256'])+' actual='+tok);boot=doc['records'];need(len(boot)==N and all(x['draw']==i+1 for i,x in enumerate(boot)),'ACCEPTED_BOOTSTRAP_COUNT '+str(source));put(path,source.read_bytes())
        else:
            kind=('t03ca2_'+model+'_'+signal if replay and model in s3.NAMES else 'q3s4a_'+model+'_'+('diagnostic_' if diag else 'primary_')+signal)
            try:boot,_=a2.boot_lmm(df,kind,path,N,SEED,progress=lambda i,n:log(f'Q3_S4A_LMM {model} {signal} diagnostic={diag} replay={replay} {i}/{n}'))
            except inp.Blocked as ex:
                if 'BOOTSTRAP_VALID_BELOW_95_PERCENT_' not in str(ex):raise
                boot=read(path)['records']
        need(len(boot)==N,'BOOTSTRAP_NOT_2000 '+signal);valid=[x for x in boot if x['converged'] and x['icc'] is not None]
        if len(valid)<1900:gate='LMM_BOOTSTRAP_GATE_FAIL' if gate=='PASS' else gate+';LMM_BOOTSTRAP_GATE_FAIL'
        if replay:need(gate=='PASS','REPLAY_FIRST_DIFF LMM_GATE '+model+' '+signal+' '+gate)
        fits[signal]=fit;boots[signal]=boot;gates[signal]=gate
        docs[signal]={'point':fit,'anova':an,'absolute_gap':gap,'gate':gate,'bootstrap_valid':len(valid),'bootstrap_total':N,'bootstrap_sha256':sha(path),'accepted_source':source.relative_to(p).as_posix() if source else None,'source_sha256':sha(source) if source else None,'lbfgs_nonfinite_llf_rejections':sum(any(z['method']=='lbfgs' and z['exclusion_reason']=='NONFINITE_REML_LLF' for z in x['attempts']) for x in boot),'selected_method_counts':dict(sorted(collections.Counter(x['method'] for x in valid).items()))}
        log('Q3_S4A_LMM_GATE '+model+' '+signal+' '+gate+' valid='+str(len(valid))+'/2000')
    jput(out/'lmm_diagnostics.json',docs);return fits,boots,gates

def curve_pool(nights,boots):
    by=core.night_person_tables(nights);ids=list(by);rng=np.random.default_rng(SEED);pool=[];biases=[]
    for j in range(N):
        sampled=rng.integers(0,len(ids),size=len(ids));bias=float(np.mean([float(r['error_min']) for ix in sampled for r in by[ids[int(ix)]]]))
        biases.append(bias);e,w,g=(boots[s][j] for s in SIGS)
        pool.append(core.curve_from_variances(bias,float(e['variance_person']),float(w['variance_residual']),float(g['variance_residual'])) if all(x['converged'] for x in (e,w,g)) else None)
    return pool,biases

def boundaries(boots,pool):
    valid=[x for x in boots['error_min'] if x['converged'] and x['variance_person'] is not None];good=[x for x in pool if x is not None];zero=sum(x['variance_person']<1e-6 for x in valid)
    z={'boundary_bootstrap_total':N,'between_error_variance_evaluable':len(valid),'between_error_variance_lt1e_minus6_count':zero,'between_error_variance_lt1e_minus6_share_all':zero/N,'between_error_variance_lt1e_minus6_share_valid':zero/len(valid) if valid else None,'kstar_bootstrap_evaluable':len(good)}
    # k* is unbounded in accepted T03B, so >14 is NOT failure to reach.
    for field in ('kstar_e_to_w3','kstar_e_to_wfloor'):
        n=sum(x[field] is None for x in good);z[field+'_not_reached_count']=n;z[field+'_not_reached_share_all']=n/N;z[field+'_not_reached_share_valid']=n/len(good) if good else None
    return z

def gate_for(gates,deps,valid):
    g=list(dict.fromkeys(gates[x] for x in deps if gates[x]!='PASS'))
    if valid<1900 and 'LMM_BOOTSTRAP_GATE_FAIL' not in ';'.join(g):g.append('LMM_BOOTSTRAP_GATE_FAIL')
    return ';'.join(g) if g else 'PASS'

def result_row(model,field,point,values,unit,gate):
    vv=[float(v) for v in values if v is not None and np.isfinite(v)];good=gate=='PASS';lo,hi=np.percentile(vv,[2.5,97.5]) if good and len(vv)>=1900 else (None,None)
    return {'model':model,'analysis':'EXPLORATORY','metric':field,'point_value':point if good else None,'ci_lower':lo,'ci_upper':hi,'bootstrap_valid':len(vv),'bootstrap_total':N,'unit':unit,'gate_status':gate,'point_status':('NOT_REACHED' if good and point is None else ('COMPUTED' if good else 'NOT_REPORTABLE')),'point_boundary_status':('NOT_REACHED' if field.startswith('kstar') and point is None and not any(x in gate for x in ('LMM_NOT_CONVERGED','LMM_ANOVA_GATE_FAIL')) else '')}

def summarize(nights,model,fits,boots,gates,pool,biases,replay):
    # Same joint complete-draw population as b.summarize_b2_draws and b2_pipeline.
    # A failed dependent gate suppresses that quantity only. Model-free endpoints remain.
    good=[v for v in pool if v is not None];bias=float(np.mean([float(r['error_min']) for r in nights]));e,w,g=(fits[x] for x in SIGS)
    point=core.curve_from_variances(bias,e['variance_person'],w['variance_residual'],g['variance_residual']) if all(x['converged'] for x in (e,w,g)) else {}
    if replay:
        # Call the accepted summary verbatim for historical controls.
        need(len(good)>=1900,'REPLAY_FIRST_DIFF joint bootstrap valid '+model)
        summary=b.summarize_b2_draws(model,point,pool)
        for r in summary:r.update(gate_status='PASS',point_status='COMPUTED')
    else:
        summary=[]
        specs=[('between_error_sd_min','between_error_sd_min',('error_min',),'min'),('floor_rmse_min','floor_rmse_min',('error_min',),'min'),('kstar_e_to_w3','kstar_e_to_w3',SIGS,'nights'),('kstar_e_to_wfloor','kstar_e_to_wfloor',('error_min','TST_EEG_min'),'nights'),('variance_between_error_min2','between_error_var_min2',('error_min',),'min²'),('variance_within_watch_min2','within_watch_var_min2',('TST_watch_min',),'min²'),('variance_within_eeg_min2','within_eeg_var_min2',('TST_EEG_min',),'min²'),('bias_min','bias_min',(),'min')]
        # Compute independent points even if an unrelated LMM did not converge.
        if e['converged']:point.update(between_error_sd_min=math.sqrt(e['variance_person']),between_error_var_min2=e['variance_person'],floor_rmse_min=float(np.sqrt(bias*bias+e['variance_person'])))
        if w['converged']:point['within_watch_var_min2']=w['variance_residual']
        if g['converged']:point['within_eeg_var_min2']=g['variance_residual']
        if e['converged'] and g['converged']:point['kstar_e_to_wfloor']=core.k_eeg_to_target(point['floor_rmse_min'],g['variance_residual'])
        point['bias_min']=bias
        for metric,field,deps,unit in specs:
            vals=[x[field] for x in good];v=sum(x is not None and np.isfinite(x) for x in vals)
            # Bias is a model-free night mean; preserve accepted joint draw CI if available.
            if not deps and v<1900:vals=biases;v=len(vals)
            summary.append(result_row(model,metric,point.get(field),vals,unit,gate_for(gates,deps,v)))
    curves=[]
    for i,k in enumerate(range(1,15)):
        valsw=[x['rmse_watch'][i] for x in good];valse=[x['rmse_eeg'][i] for x in good];valsf=[x['floor_rmse_min'] for x in good]
        pw=point.get('rmse_watch',[None]*14)[i];pe=point.get('rmse_eeg',[None]*14)[i]
        if pw is None and e['converged'] and w['converged']:pw=float(core.rmse_w(k,bias,e['variance_person'],w['variance_residual']))
        if pe is None and g['converged']:pe=float(core.rmse_e(k,g['variance_residual']))
        rw=result_row(model,'RMSE_W',pw,valsw,'min',gate_for(gates,('error_min','TST_watch_min'),len(valsw)))
        re=result_row(model,'RMSE_E',pe,valse,'min',gate_for(gates,('TST_EEG_min',),len(valse)))
        rf=result_row(model,'floor',point.get('floor_rmse_min'),valsf,'min',gate_for(gates,('error_min',),len(valsf)))
        if replay:need(rw['gate_status']==re['gate_status']==rf['gate_status']=='PASS','REPLAY_FIRST_DIFF CURVE_GATE '+model)
        row={'analysis':'EXPLORATORY','model':model,'k_nights':k,'RMSE_W_min':rw['point_value'],'RMSE_W_ci_low':rw['ci_lower'],'RMSE_W_ci_high':rw['ci_upper'],'RMSE_E_min':re['point_value'],'RMSE_E_ci_low':re['ci_lower'],'RMSE_E_ci_high':re['ci_upper'],'RMSE_watch_floor_min':rf['point_value'],'floor_ci_low':rf['ci_lower'],'floor_ci_high':rf['ci_upper'],'bootstrap_valid':len(good),'RMSE_W_gate':rw['gate_status'],'RMSE_E_gate':re['gate_status'],'floor_gate':rf['gate_status']}
        for name in ('kstar_e_to_w3','kstar_e_to_wfloor'):
            v=next(x for x in summary if x['metric']==name);row[name]=v['point_value'];row[name+'_gate']=v['gate_status']
        curves.append(row)
    errvals=[x['icc'] for x in boots['error_min'] if x['converged'] and x['icc'] is not None];err=result_row(model,'ICC_error',e['icc_lmm'],errvals,'ratio',gate_for(gates,('error_min',),len(errvals)))
    icc={'ICC_error':err['point_value'],'ICC_ci_low':err['ci_lower'],'ICC_ci_high':err['ci_upper'],'ICC_valid':err['bootstrap_valid'],'ICC_gate_status':err['gate_status']}
    # L1 residual and all L1–L3 variance component reports; same individual A2 draws.
    components=[]
    for sig in SIGS:
        for var in ('variance_person','variance_residual'):
            vals=[x[var] for x in boots[sig] if x['converged']];components.append({'signal':sig,**result_row(model,var,fits[sig][var],vals,'min²',gate_for(gates,(sig,),len(vals)))})
    return summary,curves,icc,components

def endpoints(nights,model):
    result=[];draws={}
    for cohort,minimum in ([('MAIN_41',4),('S1_GE5_29',5)] if model==GB else [('MAIN_41',4)]):
        result.append(b.endpoint_summary(nights,cohort,model));draws[cohort]=st.person_bootstrap(t.aggregate_people(nights,minimum),N,SEED)
    return result,draws

def comparator_rows(nights,em,icc):
    results=[]
    for endpoint in endpoints(nights,GB)[0]:
        results.append({**endpoint,'status':'COMPUTED','n_nights':'','kappa':em['kappa'],'WSS_band':st.kappa_wss(em['kappa']),'epoch_F1_sleep':em['F1_Sleep'],'epoch_F1_wake':em['F1_Wake'],'epoch_macro_F1':em['macro_F1'],'epoch_sensitivity':em['sensitivity_sleep'],'epoch_specificity':em['specificity_wake'],'n_epochs':em['n_epochs'],**icc,'reason':''})
    return results

def arm(p,out,nights,model,replay=False,diag=False,em=None):
    nights=sorted([{**r,'night_index':int(r['night_index']),'TST_watch_min':float(r['TST_watch_min']),'TST_EEG_min':float(r['TST_EEG_min']),'error_min':float(r['error_min']),'SE_watch':float(r['SE_watch']),'window_length_min':float(r['window_length_min'])} for r in nights],key=lambda r:(r['participant_id'],r['night_index']))
    core.night_person_tables(nights);need(all(r['TST_watch_min']-r['TST_EEG_min']==r['error_min'] for r in nights),'NIGHT_ERROR_MISMATCH '+model)
    table(out/'per_night_errors.csv',nights);fits,boots,gates=fit_signals(p,out,nights,model,replay,diag);pool,biases=curve_pool(nights,boots);jput(out/'curve_bootstrap_draws.json',pool)
    summary,curves,icc,components=summarize(nights,model,fits,boots,gates,pool,biases,replay);bd=boundaries(boots,pool);label=OLD if replay else DIAG if diag else CLASS
    emp=[{'model':model,**r} for r in core.empirical_k(nights)];ep,draws=endpoints(nights,model)
    for co,dd in draws.items():table(out/'bootstrap'/f'{co}.csv',dd)
    for file,rr in [('variance_decomposition.csv',summary),('nights_curve.csv',curves),('empirical_k.csv',emp),('lmm_components.csv',components),('endpoints.csv',[{**r,**icc} for r in ep])]:
        table(out/file,[{**r,'label':label,**bd} for r in rr])
    jput(out/'bootstrap_boundary_counts.json',bd)
    if model==GB and em is not None:table(out/'comparators.csv',[{**r,'label':label,**bd} for r in comparator_rows(nights,em,icc)])
    if replay:
        if model in s3.NAMES:
            src=p/'outputs/T03C'; names=('walch_b2_summary.csv','walch_nights_curve.csv','walch_empirical_k.csv')
            icold=next(r for r in rows(src/'walch_classifier_table.csv') if r['model']==model and r['cohort']=='MAIN_41')
            for k in ('ICC_error','ICC_ci_low','ICC_ci_high','ICC_valid'):s3.eq(icold[k],icc[k],model+' '+k)
        else:src=p/'outputs/T03B';names=('variance_decomposition.csv','nights_curve.csv','empirical_k.csv')
        for historical,new,keys in zip(names,(summary,curves,emp),(('model','metric'),('model','k_nights'),('model','k'))):compare([r for r in rows(src/historical) if r['model']==model],new,keys,model+' '+historical)
        if model==GB:compare([r for r in rows(src/'comparators.csv') if r['model']==GB],comparator_rows(nights,em,icc),('model','cohort'),'B1b comparators')
        if model=='M2':
            icold=next(r for r in rows(src/'comparators.csv') if r['model']=='M2')
            for k in ('ICC_error','ICC_ci_low','ICC_ci_high'):s3.eq(icold[k],icc[k],model+' '+k)
    log(f'Q3_S4A_ARM={model} diagnostic={diag} replay={replay} COMPLETE')

MODEL_DIR={'M2':'M2',GB:'B1b_HGB','Random Forest':'Walch_RF','Logistic Regression':'Walch_LR','k-Nearest Neighbors':'Walch_KNN',NN:'Walch_NN'}
REPORT_FILES={'variance_decomposition.csv':('model','metric'),'nights_curve.csv':('model','k_nights'),'empirical_k.csv':('model','k'),'lmm_components.csv':('model','signal','metric'),'endpoints.csv':('model','cohort'),'comparators.csv':('model','cohort'),'per_night_errors.csv':('model','participant_id','night_index')}

def compare_nights(p,actual,source,model):
    # Only the T03 night-measurement schema; accepted S3 adds labels.
    old=[x for x in rows(p/source) if x['model']==model];fields=tuple(actual[0]);need(len(old)==237,'ACCEPTED_NIGHT_COUNT '+source)
    s3.compare(old,[{k:q.norm(v) for k,v in r.items()} for r in actual],('model','participant_id','night_index'),source,fields=fields)

def check_replay_gate(out,token):
    parent=out.parent.parent;gate=read(parent/'replay_gate.json');need(gate['token']==token and gate['REPLAY']=='PASS','CORRECTED_BLOCKED_REPLAY_GATE')
    for seed in (1,12345):need(inv(parent/f'seed_{seed}'/'replay')==gate['files'],'REPLAY_GATE_SHA_MISMATCH '+str(seed))

def phase(p,out,token,replay,walch):
    check_env(walch,p);s1.apis(p)
    if not replay:check_replay_gate(out,token)
    if walch and replay:
        # S3's ACCEPTED per-night table is a reconstruction from the 20 immutable
        # original checkpoint payloads. S3 replay compared each night before
        # it published that table. Verify it against the independent replay again.
        src=p/'outputs/Q3/S3/replay';oldn=rows(src/'accepted/per_night_errors.csv')
        for model in s3.NAMES:
            nn=[x for x in oldn if x['model']==model];other=[x for x in rows(src/'per_night_errors.csv') if x['model']==model]
            s3.compare(nn,other,('model','participant_id','night_index'),'S3 accepted old-night reconstruction '+model)
            arm(p,out/MODEL_DIR[model],nn,model,replay=True)
        log('Q3_S4A_REPLAY_WALCH_CURVES=PASS all_four_classifiers');return
    data=q.load_data(p,not replay)
    if walch:
        cat=walch_catalog(p,data);nights=measure(data,cat,NN);compare_nights(p,nights,'outputs/Q3/S3/PRIMARY/per_night_errors.csv',NN)
        arm(p,out/MODEL_DIR[NN],nights,NN);dn=diagnostic(data,cat,NN);arm(p,out/'DIAG_Walch_NN',dn,NN,diag=True)
        return
    gbn,em,_=gb_run(p,data,out/'B1b',token+':'+('old' if replay else 'corrected'),replay)
    arm(p,out/MODEL_DIR[GB],gbn,GB,replay=replay,em=em)
    if replay:
        oldn=b.source_nights(p);arm(p,out/'M2',oldn,'M2',replay=True)
    else:
        cat=m2_catalog(p,data);nights=measure(data,cat,'M2');compare_nights(p,nights,'outputs/Q3/S2/per_night_errors.csv','M2');arm(p,out/'M2',nights,'M2');dn=diagnostic(data,cat,'M2');arm(p,out/'DIAG_M2',dn,'M2',diag=True)
    # Preserve the original Song NOT_RUN row, with no attempt to run it.
    song=next(x for x in rows(p/'outputs/T03B/comparators.csv') if x['model']=='B1a_Song_SLAMSS_IFS');need(song['status']=='SONG_NOT_RUN','SONG_STATUS_CHANGED');table(out/'song_not_run.csv',[song])

def flat_selection(path):
    return [{**{k:v for k,v in r.items() if k!='best_params_json'},**json.loads(r['best_params_json'])} for r in rows(path)]

def comparison_rows(old,new,keys,source,target,newlabel):
    aa=s3.idx(old,keys);bb=s3.idx(new,keys);out=[]
    for k in sorted(set(aa)|set(bb)):
        a=aa.get(k,{});b0=bb.get(k,{})
        for col in sorted(set(a)|set(b0)):
            if col in keys:continue
            x,y=s3.finite(a.get(col)),s3.finite(b0.get(col));
            if x is None and y is None:continue
            out.append({'source_table':source,'target_table':target,'key':json.dumps(k,ensure_ascii=False),'metric':col,'old':x,'new':y,'difference':y-x if x is not None and y is not None else None,'old_label':OLD,'new_label':newlabel,'analysis':'EXPLORATORY','status':'MATCHED' if x is not None and y is not None else 'NOT_AVAILABLE_OR_NOT_REPORTABLE'})
    return out

def authoritative_old(p,oldrows,model,file):
    # Use published historical numeric cells where available, not the
    # tolerance-matched replay estimates. Newly requested boundary counts
    # and components have only a replay-derived historical baseline.
    src=p/('outputs/T03C' if model==NN else 'outputs/T03B');names={'variance_decomposition.csv':'walch_b2_summary.csv' if model==NN else file,'nights_curve.csv':'walch_nights_curve.csv' if model==NN else file,'empirical_k.csv':'walch_empirical_k.csv' if model==NN else file}
    if file in names or (file=='comparators.csv' and model==GB):
        ref=src/names.get(file,file);keys=REPORT_FILES[file];d=s3.idx([x for x in rows(ref) if x['model']==model],keys)
        return [{**r,**d[tuple(str(r[k]) for k in keys)]} for r in oldrows],ref.relative_to(p).as_posix()+' + old replay (new fields only)'
    if file=='endpoints.csv' and model in (GB,NN):
        ref=src/('walch_classifier_table.csv' if model==NN else 'comparators.csv');d=s3.idx([x for x in rows(ref) if x['model']==model],('model','cohort'))
        return [{**r,**{k:v for k,v in d[(model,r['cohort'])].items() if k in r}} for r in oldrows],ref.relative_to(p).as_posix()+' + old replay (new fields only)'
    if file=='endpoints.csv' and model=='M2':
        ref=src/'comparators.csv';d=next(x for x in rows(ref) if x['model']=='M2');return [{**r,**({k:v for k,v in d.items() if k in r} if r['cohort']=='MAIN_41' else {})} for r in oldrows],ref.relative_to(p).as_posix()+' + old replay (new fields only)'
    return oldrows,'replay/'+MODEL_DIR[model]+'/'+file

def diagnostics_comparison(primary,diag,model):
    result=[]
    for file,keys in REPORT_FILES.items():
        if file in ('comparators.csv','per_night_errors.csv'):continue
        aa=s3.idx(rows(primary/file),keys);bb=s3.idx(rows(diag/file),keys);need(set(aa)==set(bb),'DIAGNOSTIC_COMPARISON_KEYS '+file)
        for k in sorted(aa):
            a=aa[k];b0=bb[k]
            for col in sorted(set(a)|set(b0)):
                if col in keys or col in ('label','analysis'):continue
                x,y=s3.finite(a.get(col)),s3.finite(b0.get(col))
                if x is None and y is None and not (col.endswith('gate') or col.endswith('status') or col in ('point_value','ci_lower','ci_upper','ICC_error','ICC_ci_low','ICC_ci_high')):continue
                result.append({'model':model,'table':file,'key':json.dumps(k,ensure_ascii=False),'metric':col,'primary':a.get(col,''),'diagnostic':b0.get(col,''),'difference':y-x if x is not None and y is not None else None,'primary_label':CLASS,'diagnostic_label':DIAG,'analysis':'EXPLORATORY'})
    return result

def consolidate(p,root):
    rep=root/'replay';cor=root/'corrected';allcomp=[];side=[]
    for model in ('M2',GB,NN):
        d=MODEL_DIR[model];a=rep/d;z=cor/d
        for file,keys in REPORT_FILES.items():
            if not (z/file).is_file():continue
            old,source=authoritative_old(p,rows(a/file),model,file);new=rows(z/file)
            allcomp+=comparison_rows(old,new,keys,source,d+'/'+file,CLASS)
        if model in ('M2',NN):
            dd=cor/('DIAG_'+d)
            for file,keys in REPORT_FILES.items():
                if not (dd/file).is_file():continue
                old,source=authoritative_old(p,rows(a/file),model,file);allcomp+=comparison_rows(old,rows(dd/file),keys,source,dd.name+'/'+file,DIAG)
            side+=diagnostics_comparison(z,dd,model)
    allcomp+=comparison_rows(flat_selection(p/'outputs/T03B/b1b_outer_parameters.csv'),flat_selection(cor/'B1b/b1b_outer_parameters.csv'),('model','outer_fold'),'outputs/T03B/b1b_outer_parameters.csv','B1b/b1b_outer_parameters.csv',CLASS)
    table(cor/'old_new_comparison.csv',allcomp);table(cor/'primary_vs_diagnostic.csv',side)
    jput(cor/'analysis_scope.json',{'project':PROJECT,'order':ORDER,'analysis':'EXPLORATORY','class':CLASS,'primary_model':'M2','walch_best':NN,'diagnostic':DIAG,'diagnostic_never_primary':True,'B1a':'SONG_NOT_RUN','cohort_all':'47/237','cohort_main':'41/221','assumption':'Within-person variance stationary; EX2 rank trend not modeled.','boundary_rule':'Variance strictly <1e-6 min². k* is unbounded; None is not reached; k*>14 is not failure. Rates reported over all 2000 and evaluable draws.','ci_rule':'T03B joint complete draws for curves and floor; separate A2 draws for each LMM and ICC; bootstrap percentile, seed 20261121. Failed model quantities suppressed, independent model-free endpoints retained.'})


def synthetic():
    # Test the same accepted TST functions + new diagnostic on before/inside/after,
    # including in-span Mask, in-span Wake and both out-of-span sides.
    s1.apis(Path.cwd());native={'expert_label':{'values':np.array([1,-1,0,1],dtype=np.int8)},'dreem_label':{'values':np.array([1,-1,0,1],dtype=np.int8)}}
    times=np.arange(-30.,180.,30.);joins=[s1.join(times,0,native[s]['values']) for s in q.SOURCES];idx=q.endpoint_idx(joins,native);r={'idx':idx,'pred':np.ones(len(idx),dtype=np.int8),'time':times};inside=joins[0][2]
    d=diag_pred(native,r,inside);need(t.tst_pair(native,r,'expert_label')[:2]==(3.,1.) and t.tst_pair(native,d,'expert_label')[:2]==(1.5,1.),'SYNTH_MASK_INSIDE_OUTSIDE')
    need(np.array_equal(r['pred'],np.ones(len(idx))) and np.array_equal(d['pred'][inside],r['pred'][inside]),'SYNTH_DIAG_MUTATED_PRIMARY')
    try:diag_pred(native,r,~inside)
    except RuntimeError:pass
    else:raise RuntimeError('SYNTH_BAD_SPAN_NOT_REJECTED')
    # Real accepted GB feature kernel: first 20 identical and last 10 nontrivial.
    g=np.arange(0.,2400.,30.);a=np.sin(g/150);z=np.abs(a);hr=60+5*np.cos(g/150);times,x,base,_=ft.feature_packet(g,a,z,hr,30,2370);times2,y,_,_=gb.with_61(g,a,z,hr,30,2370,base)
    need(np.array_equal(times,times2) and y.shape==(len(times),30) and np.array_equal(x,y[:,:20],equal_nan=True) and not np.array_equal(y[:,20],y[:,0]),'SYNTH_61_FEATURES')
    # Actual fit/tune kernel rejects outer-test leakage before training.
    try:gb.tune([{'pid':'a'},{'pid':'b'}],{'a':0,'b':1},{'b'},[.5],[1],SEED)
    except core.Blocked:pass
    else:raise RuntimeError('SYNTH_OUTER_LEAK_NOT_REJECTED')
    # Exact accepted closed-form and boundary behavior; >14 not failure.
    c=core.curve_from_variances(3,16,36,100);need(c['floor_rmse_min']==5 and abs(c['rmse_watch'][2]-math.sqrt(37))<1e-12 and c['kstar_e_to_wfloor']==4,'SYNTH_CURVE_FORMULA')
    zero=core.curve_from_variances(0,0,1,100);need(zero['kstar_e_to_wfloor'] is None and zero['kstar_e_to_w3']>14,'SYNTH_KSTAR_BOUNDARY')
    boot={'error_min':[{'converged':True,'variance_person':0.},{'converged':True,'variance_person':1e-6},{'converged':False,'variance_person':None}]};bd=boundaries(boot,[zero,c,None]);need(bd['between_error_variance_lt1e_minus6_count']==1 and bd['between_error_variance_evaluable']==2 and bd['kstar_e_to_wfloor_not_reached_count']==1 and bd['kstar_e_to_w3_not_reached_count']==0,'SYNTH_BOUNDARY_COUNTS')
    gates={s:'PASS' for s in SIGS};gates['error_min']='LMM_ANOVA_GATE_FAIL';bad=result_row('test','floor',5,[5.]*2000,'min',gate_for(gates,('error_min',),2000));ok=result_row('test','EEG',5,[5.]*2000,'min',gate_for(gates,('TST_EEG_min',),2000));need(bad['point_value'] is None and bad['ci_lower'] is None and ok['point_value']==5 and ok['ci_lower']==5 and gate_for(gates,('TST_EEG_min',),1899)=='LMM_BOOTSTRAP_GATE_FAIL','SYNTH_GATES_SUPPRESS_ONLY_DEPENDENT')
    # Replay tolerance must reject first discrepancy, not round it away.
    compare([{'id':'a','v':'1.0'}],[{'id':'a','v':1+5e-7}],('id',),'synthetic')
    try:compare([{'id':'a','v':'1.0'}],[{'id':'a','v':1+2e-6}],('id',),'synthetic')
    except RuntimeError as e:need('REPLAY_FIRST_DIFF' in str(e),'SYNTH_REPLAY_WRONG_ERROR')
    else:raise RuntimeError('SYNTH_REPLAY_TOLERANCE')
    # Exhaust all binary patterns on the 7-epoch test grid, proving that the
    # only changed contribution is out-of-span predicted sleep (including all
    # wake, native Mask, native Wake, and before/after-reference cases).
    for mask0 in range(1<<len(idx)):
        pp=np.array([(mask0>>j)&1 for j in range(len(idx))],dtype=np.int8)
        rec={**r,'pred':pp};changed=diag_pred(native,rec,inside)
        w0,e0,_=t.tst_pair(native,rec,'expert_label');w1,e1,_=t.tst_pair(native,changed,'expert_label')
        need(w0-w1==.5*np.sum(pp[~inside]) and e0==e1 and np.array_equal(changed['pred'][inside],pp[inside]),'SYNTH_DIAG_BINARY_PATTERN')
    # Exercise the complete B2 table projection using all 47 synthetic people,
    # 237 nights and 2000 deterministic, paired artificial bootstrap draws.
    counts=[6]*28+[5]+[4]*12+[3]*4+[2]*2;fake=[]
    for i,n in enumerate(counts):
        for j in range(n):
            e0=300.+i+j;w0=e0+3.
            fake.append({'participant_id':f'p{i:02d}','night_index':j+1,'TST_EEG_min':e0,'TST_watch_min':w0,'error_min':3.,'SE_watch':w0/600.,'window_length_min':600.})
    need(len(fake)==237 and sum(n>=4 for n in counts)==41 and sum(n for n in counts if n>=4)==221,'SYNTH_B2_COHORT')
    fit={sig:{'converged':True,'variance_person':16.,'variance_residual':val,'icc_lmm':16./(16.+val)} for sig,val in zip(SIGS,(25.,36.,100.))}
    bs={sig:[{'converged':True,'variance_person':16.+(j%7)*.1,'variance_residual':v+(j%13)*.1,'icc':(16.+(j%7)*.1)/(16.+(j%7)*.1+v+(j%13)*.1)} for j in range(N)] for sig,v in zip(SIGS,(25.,36.,100.))}
    pool,biases=curve_pool(fake,bs);gates={sig:'PASS' for sig in SIGS}
    oldrows,oldcur,oldicc,_=summarize(fake,'fixture',fit,bs,gates,pool,biases,True);newrows,newcur,newicc,_=summarize(fake,'fixture',fit,bs,gates,pool,biases,False)
    compare([{k:q.norm(v) for k,v in rr.items()} for rr in oldrows],newrows,('model','metric'),'synthetic_B2_projection');need(oldcur==newcur and oldicc==newicc,'SYNTH_B2_CURVE_OR_ICC_REPLAY')
    gates['error_min']='LMM_ANOVA_GATE_FAIL';ss,cc,ii,_=summarize(fake,'fixture',fit,bs,gates,pool,biases,False);by={x['metric']:x for x in ss}
    need(by['floor_rmse_min']['point_value'] is None and by['variance_within_eeg_min2']['point_value']==100. and by['bias_min']['point_value']==3. and cc[0]['RMSE_E_min']==10. and cc[0]['RMSE_W_min'] is None and ii['ICC_error'] is None,'SYNTH_B2_FAILED_QUANTITY_ISOLATION')
    emp=core.empirical_k(fake);need(len(emp)==3 and all(x['n_participants']==41 for x in emp),'SYNTH_EMPIRICAL_K')
    # Test the replay gate, including a mutation of one seed output.
    import tempfile
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        for seed in (1,12345):put(tmp/f'seed_{seed}/replay/result.txt',b'locked')
        files=inv(tmp/'seed_1/replay');jput(tmp/'replay_gate.json',{'token':'fixture','REPLAY':'PASS','files':files})
        check_replay_gate(tmp/'seed_1/corrected','fixture');(tmp/'seed_12345/replay/result.txt').write_bytes(b'changed')
        try:check_replay_gate(tmp/'seed_1/corrected','fixture')
        except RuntimeError as exc:need('REPLAY_GATE_SHA_MISMATCH' in str(exc),'SYNTH_REPLAY_GATE_WRONG_REASON')
        else:raise RuntimeError('SYNTH_REPLAY_GATE_ACCEPTED_MUTATION')
    log('Q3_S4A_SYNTHETIC=PASS native_mask_vs_outside exhaustive_binary_patterns unchanged_inside 61_features outer_leakage curve_formula kstar_boundary gate_suppression replay_tolerance full_B2_projection empirical_k replay_gate_mutation')


def format_ci(row,point,lo,hi):
    def f(x):return x if x not in ('',None) else 'NA'
    return f'{f(row.get(point))}[{f(row.get(lo))};{f(row.get(hi))}]'

def headline(cor):
    result={}
    for name,armname in [('M2','M2'),('WALCH','Walch_NN'),('DIAG_M2','DIAG_M2')]:
        root=cor/armname;v={r['metric']:r for r in rows(root/'variance_decomposition.csv')};ep=next(x for x in rows(root/'endpoints.csv') if x['cohort']=='MAIN_41');result[name+'_ICC']=format_ci(ep,'ICC_error','ICC_ci_low','ICC_ci_high');result[name+'_FLOOR']=format_ci(v['floor_rmse_min'],'point_value','ci_lower','ci_upper')
        if name=='M2':
            for k,field in [('W3','kstar_e_to_w3'),('FLOOR','kstar_e_to_wfloor')]:
                r=v[field];result['M2_KSTAR_'+k]=r['point_value'] or ('NOT_REACHED' if r['point_status']=='NOT_REACHED' else 'NA')
    ep=next(x for x in rows(cor/GB/'comparators.csv') if x['cohort']=='MAIN_41');result['B1B_DELTA3']=format_ci(ep,'DELTA3_min','DELTA3_ci_low','DELTA3_ci_high');return result


def run_child(cmd,p,env):
    last='';detail=None
    with subprocess.Popen(cmd,cwd=p,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace',bufsize=1) as proc:
        for line in proc.stdout:
            print(line,end='',flush=True)
            if line.strip():last=line.strip()
            if line.startswith('Q3_S4A_FIRST_FAILURE='):detail=line.strip().split('=',1)[1]
        rc=proc.wait()
    need(rc==0,detail or f'SUBPROCESS_EXIT={rc} {last}')

def execute(p,bundle):
    status='FAIL';replay='FAIL';t7='NA/NA';prot='NA/NA';result={};before=None;raw=None;out=p/BASE;reason='';stage_name='PREFLIGHT'
    log('PROJECT_ID='+PROJECT+' ORDER_ID='+ORDER)
    try:
        raw,py=preflight(p,bundle);before=snapshot(p);prot=f'{len(before)}/{len(before)}';out.mkdir(parents=True,exist_ok=True);jput(out/'protected_before.json',before)
        stage_name='SYNTHETIC';synthetic()
        versions=s3.env_versions();env={**os.environ,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1',**{k:'1' for k in THREADS}}
        wvers=json.loads(subprocess.check_output([str(py),'-c','import json,importlib.metadata as m;print(json.dumps({d.metadata["Name"].lower().replace("_","-"):d.version for d in m.distributions() if d.metadata.get("Name")}))'],env=env,text=True));token=hashlib.sha256(jb({'context':read(bundle/'context_sha256.json'),'protected':before,'raw':raw,'source':sha(Path(__file__)),'env':versions,'walch_env':wvers})).hexdigest();jput(out/'input_manifest.json',{'run_token':token,'context_sha256':read(bundle/'context_sha256.json'),'raw_sha256':raw,'adapter_sha256':sha(Path(__file__)),'t02_environment':versions,'walch_environment':wvers})
        parent=out/'_staging'/token[:20];parent.mkdir(parents=True,exist_ok=True);stages=[parent/f'seed_{seed}' for seed in (1,12345)]
        allfiles={}
        for which in ('replay','corrected'):
            stage_name=which;inventories=[]
            for seed,root in zip((1,12345),stages):
                phaseout=root/which;phaseout.mkdir(parents=True,exist_ok=True);done=root/(which+'_complete.json')
                if done.exists():need(read(done)==inv(phaseout),'STAGE_CHECKPOINT_SHA '+str(done));log(f'Q3_S4A_STAGE_REUSED {which} seed={seed}')
                else:
                    for lane,exe in [('main',sys.executable),('walch',str(py))]:
                        stage_name=which+'/'+lane;log(f'Q3_S4A_PHASE={stage_name} seed={seed}')
                        run_child([exe,'-m','src.q3.q3_s4a','--project',str(p),'--stage',str(phaseout),'--token',token,'--phase',which+'_'+lane],p,{**env,'PYTHONHASHSEED':str(seed)})
                    if which=='corrected':consolidate(p,root)
                    jput(done,inv(phaseout))
                inventories.append(inv(phaseout))
            need(bool(inventories[0]) and inventories[0]==inventories[1],'T7_'+which+'_MISMATCH '+repr([(x,inventories[0].get(x),inventories[1].get(x)) for x in sorted(set(inventories[0])|set(inventories[1])) if inventories[0].get(x)!=inventories[1].get(x)][:1]))
            allfiles[which]=inventories[0];log(f'Q3_S4A_T7_{which.upper()}=PASS files={len(inventories[0])}/{len(inventories[0])}')
            if which=='replay':
                jput(parent/'replay_gate.json',{'token':token,'REPLAY':'PASS','files':inventories[0],'tolerance':TOL});replay='PASS';log('Q3_S4A_REPLAY=PASS')
        stage_name='PUBLISH';need(snapshot(p)==before,'PROTECTED_CHANGED_BEFORE_PUBLISH');checked(Path(__file__),read(out/'input_manifest.json')['adapter_sha256'])
        for rel,h in raw.items():checked(p.parent/'Shared_Data/raw/BIDSleep_v1.0.1/extracted'/rel,h)
        for which,files in allfiles.items():
            for rel,h in files.items():
                f=stages[0]/which/rel;checked(f,h);put(out/which/rel,f.read_bytes())
        for f in ('old_new_comparison.csv','primary_vs_diagnostic.csv','analysis_scope.json'):put(out/f,(out/'corrected'/f).read_bytes())
        jput(out/'t7_manifest.json',{'seeds':[1,12345],'byte_identical':True,'replay_files':allfiles['replay'],'corrected_files':allfiles['corrected']});n=sum(map(len,allfiles.values()));t7=f'{n}/{n}';result=headline(out/'corrected');jput(out/'summary.json',{'PROJECT_ID':PROJECT,'ORDER_ID':ORDER,'status':'PASS','REPLAY':'PASS','headline':result,'T7':t7,'labels':[CLASS,DIAG],'N_all':'47/237','N_main':'41/221'});status='PASS'
    except Exception as e:
        reason=f'{type(e).__name__}: {e}';traceback.print_exc();log('Q3_S4A_FAILURE_PHASE='+stage_name+' REASON='+reason)
        if before is not None:jput(out/'failures'/(hashlib.sha256(jb({'stage':stage_name,'reason':reason})).hexdigest()+'.json'),{'phase':stage_name,'reason':reason,'replay':replay})
    finally:
        if before is not None:
            try:
                after=snapshot(p);prot=f'{sum(after.get(k)==v for k,v in before.items())}/{len(before)}';need(after==before,'PROTECTED_CHANGED');jput(out/'protected_after.json',after);log('Q3_PROTECTED_POST=PASS files='+prot)
                for rel,h in raw.items():checked(p.parent/'Shared_Data/raw/BIDSleep_v1.0.1/extracted'/rel,h)
                log('Q3_RAW_POST=PASS files='+str(len(raw)))
            except Exception as e:status='FAIL';reason=str(e);log('Q3_S4A_POST_ERROR='+reason)
        log('=== DIRECTOR HANDOFF ===');log('PROJECT_ID='+PROJECT+' ORDER_ID='+ORDER);log('CLASS=POST_OUTCOME_CORRECTION ANALYSIS=EXPLORATORY');log('REPLAY='+replay+' DIAGNOSTIC='+DIAG);log('DOWNLOAD=NONE PACKAGES_INSTALLED=NONE M2_WALCH_REFIT=NONE DEVIATION_LOG=UNCHANGED SCOPE=Q3_S4A_ONLY')
        if reason:log('FIRST_FAILURE='+reason)
        if status=='PASS':
            log('OUTPUT='+BASE+' OLD_NEW_COMPARISON=old_new_comparison.csv PRIMARY_VS_DIAGNOSTIC=primary_vs_diagnostic.csv')
            for armname in ('M2',GB,'Walch_NN','DIAG_M2','DIAG_Walch_NN'):
                rr=out/'corrected'/armname;bd=read(rr/'bootstrap_boundary_counts.json');gates={k:v['gate'] for k,v in read(rr/'lmm_diagnostics.json').items()};log('Q3_S4A_BOUNDARY '+armname+' '+json.dumps(bd,sort_keys=True));log('Q3_S4A_GATES '+armname+' '+json.dumps(gates,sort_keys=True))
        else:log('UNVERIFIED_OR_NOT_RUN=remaining_stages; NO_CORRECTED_RESULT_RELEASED_IF_REPLAY_FAILED')
        fields=['M2_ICC','M2_FLOOR','M2_KSTAR_W3','M2_KSTAR_FLOOR','WALCH_ICC','WALCH_FLOOR','DIAG_M2_ICC','DIAG_M2_FLOOR','B1B_DELTA3'];log('Q3_S4A='+status+' REPLAY='+replay+' '+' '.join(k+'='+str(result.get(k,'NA' if 'KSTAR' in k else 'NA[NA;NA]')) for k in fields)+' T7='+t7+' PROTECTED='+prot)
    return 0 if status=='PASS' else 40

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--bundle',type=Path);parser.add_argument('--stage',type=Path);parser.add_argument('--token');parser.add_argument('--phase',choices=['env','synthetic','replay_main','replay_walch','corrected_main','corrected_walch']);a=parser.parse_args();p=a.project.resolve()
    if a.phase=='env':check_env(True,p);log('Q3_S4A_WALCH_ENV=PASS');return 0
    if a.phase=='synthetic':synthetic();return 0
    if a.phase:
        try:phase(p,a.stage.resolve(),a.token,a.phase.startswith('replay'),a.phase.endswith('walch'));return 0
        except Exception as exc:
            traceback.print_exc();log('Q3_S4A_FIRST_FAILURE='+str(exc));return 40
    return execute(p,a.bundle.resolve())
if __name__=='__main__':sys.exit(main())
