"""Q3-S2 adapter/orchestration. Accepted A4/A6/T03/A2 numerical functions imported unchanged.
No external datasets. A1 and A2 replay on old data, then B1/B2/B3, with independent seeds.
"""
from __future__ import annotations
import argparse, collections, csv, hashlib, io, json, math, os, subprocess, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from src.t02_pipeline import a4, a4_models as mm, a6, stage1
from src.t03 import runner as r, inputs as inp, statistics as st, a2
from src.q3 import q3_s1 as s1

SEED=20261121; NBOOT=2000; TOL=1e-6
MODELS=('B0','M1','M2'); SOURCES=('expert_label','dreem_label')
BASE='outputs/Q3/S2'; S1='outputs/Q3/S1'; OLD='outputs/T02'; T03='outputs/T03'
NEWFILES={'src/q3/q3_s2.py'}
TABLES=('endpoints_primary.csv','endpoints_secondary.csv','sensitivity.csv','table1.csv','per_night_errors.csv','per_person_errors.csv','exploratory_A1.csv','icc_check_anova.csv')
KEYS={'endpoints_primary.csv':('endpoint',),'endpoints_secondary.csv':('endpoint','cohort','subgroup'),'sensitivity.csv':('analysis','reference_label','endpoint'),'table1.csv':('group','eligible_nights_per_participant'),'per_night_errors.csv':('participant_id','night_index'),'per_person_errors.csv':('participant_id',),'exploratory_A1.csv':('analysis','metric','rank'),'icc_check_anova.csv':('endpoint',)}

def need(b,m):
    if not b: raise RuntimeError(m)
def log(m): print(m,flush=True)
def sha(p): return inp.sha(p)
def read(p): return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def rows(p): return inp.rows(p)
def jb(x): return (json.dumps(x,ensure_ascii=False,sort_keys=True,allow_nan=False,indent=2)+'\n').encode('utf-8')
def put(p,b): return s1.put(Path(p),b)
def jput(p,x): return put(p,jb(x))
def checked(p,h=None): return s1.checked(Path(p),h)
def key(x): return str(x['participant_id']),int(x['night_index'])
def inv(p): return s1.inventory(p)
def npz(p):
    with np.load(p,allow_pickle=False) as z:return {k:z[k].copy() for k in z.files}
def file_under(root,rel):
    # T03's safe_path is deliberately limited to the sealed/ prefix. This
    # read-only resolver also covers the accepted S1/cache/raw manifests.
    need(isinstance(rel,str) and rel and not any(c in rel for c in ('\\','\x00',':')),'UNSAFE_MANIFEST_PATH '+repr(rel))
    parts=rel.split('/');need(all(x not in ('','.','..') for x in parts),'UNSAFE_MANIFEST_PATH '+repr(rel))
    p=Path(root).joinpath(*parts);need(p.resolve().is_relative_to(Path(root).resolve()),'MANIFEST_PATH_ESCAPE '+repr(rel))
    need(p.is_file() and not p.is_symlink(),'MISSING_OR_UNSAFE_FILE '+str(p));return p
def norm(x):
    if x is None:return ''
    if isinstance(x,(float,np.floating)):
        if not np.isfinite(x):return ''
        return repr(float(x))
    return str(x)
def table(p,data,fields=None):
    if fields is None: need(bool(data),'EMPTY_TABLE '+str(p));fields=list(data[0])
    buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n');w.writeheader()
    for x in data:w.writerow({k:norm(v) for k,v in x.items()})
    put(p,buf.getvalue().encode('utf-8'))
def exact_table(p,data,fields=None):
    if fields is None:need(bool(data),'EMPTY_TABLE '+str(p));fields=list(data[0])
    buf=io.StringIO(newline='');w=csv.DictWriter(buf,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(data);put(p,buf.getvalue().encode('utf-8'))
def checkpoint(path,token,fn):
    side=path.with_suffix(path.suffix+'.sha256')
    if path.exists() and side.exists():
        checked(path,side.read_text().strip());doc=read(path);need(doc['token']==token,'CHECKPOINT_TOKEN '+str(path));return doc['result']
    need(not side.exists(),'ORPHAN_CHECKPOINT_SHA '+str(side))
    if path.exists():
        # Crash after writing data, before SHA: never adopt unverified data.
        raise RuntimeError('PARTIAL_CHECKPOINT_REQUIRES_REVIEW '+str(path))
    res=fn();jput(path,{'token':token,'result':res});put(side,(sha(path)+'\n').encode());return res

def snapshot(p):
    out={}
    for d in ('src','outputs','plan','configs','audit','reports','logs','figures','tests','release','manuscript'):
        root=p/d
        if not root.exists():continue
        for f in sorted(root.rglob('*')):
            if not (f.is_file() or f.is_symlink()):continue
            rel=f.relative_to(p).as_posix()
            if rel in NEWFILES or rel.startswith(BASE+'/') or '__pycache__' in f.parts:continue
            out[rel]=checked(f)
    out['PROJECT_STATE.md']=checked(p/'PROJECT_STATE.md')
    # Include historically protected paths even if outside the normal directories.
    for rel,h in s1.historical(p).items():
        out[rel]=checked(p/rel,h)
    return out

def preflight(p,bundle):
    need(p.name=='NCHU_5090_A02' and p==Path.cwd().resolve(),'WORKSPACE_MISMATCH '+str(p))
    for rel,h in sorted(read(bundle/'context_sha256.json').items()):checked(p/rel,h)
    stage1.check_environment()
    need(__import__('statsmodels').__version__=='0.14.6','T03_STATSMODELS_VERSION_MISMATCH');__import__('pyarrow')
    for rel,h in inp.LOCKS.items():
        # External model branch not used; context protects external results without decoding.
        if 'sleepaccel' not in rel.lower():checked(p/rel,h)
    old=p/OLD;root=p/S1;old3=p/T03
    cfg=read(p/'configs/t02_a6_config.json');prov=read(old/'a6_model_selection_provenance.json')
    need(prov['selection']['selected_model']=='M2' and len(prov['selection']['best'])==15,'OLD_MODEL_NOT_M2_OR_SELECTION_INCOMPLETE');checked(old/'model_selection_inner.csv',prov['selection_sha'])
    checked(p/'src/t02_pipeline/a4_models.py',prov['input']['model_code'])
    need(read(root/'summary.json')['status']=='PASS' and read(root/'summary.json')['label_invariance']=='PASS','S1_NOT_ACCEPTED')
    accepted=read(root/'t7_manifest.json');need(accepted['seeds']==[1,12345] and accepted['byte_identical'] is True and len(accepted['files'])==1782,'S1_T7_NOT_ACCEPTED')
    for rel,h in sorted(accepted['files'].items()):checked(file_under(root,rel),h)
    # S1 manifest explicitly governs all three NPZ types and primary watch JSON.
    manifest=rows(root/'cache_manifest.csv');need(len(manifest)==253 and len({key(x) for x in manifest})==253,'S1_CACHE_MANIFEST_COUNT')
    for x in manifest:
        for col,hashcol in [('watch_npz','watch_sha256'),('reference_join_npz','reference_join_sha256'),('conditional_npz','conditional_sha256')]:checked(file_under(root,x[col]),x[hashcol])
        checked(file_under(root,str(Path(x['watch_npz']).with_suffix('.json').as_posix())),x['watch_json_sha256'])
    # Historical accepted A2 tables, including per-night/person (not shipped in context), and config.
    a2m={x['file']:x['sha256'] for x in rows(old3/'a2_output_sha256_manifest.csv')}
    for f in TABLES:checked(p/T03/f,a2m[T03+'/'+f])
    checked(p/'configs/t03_a2_config.json',a2m['configs/t03_a2_config.json'])
    lcfg=read(p/'configs/t03_a2_config.json');need(lcfg['bootstrap_replicates']==NBOOT and lcfg['seed_bootstrap']==SEED and lcfg['methods']==list(a2.METHODS),'T03_A2_CONFIG_MISMATCH')
    seals=rows(old/'sealed_manifest.csv');need({(x['model'],int(x['outer_fold'])) for x in seals}=={(m,k) for m in MODELS for k in range(5)} and len(seals)==15,'OLD_SEAL_COVERAGE')
    for x in seals:
        need(x['selection_sha256']==prov['selection_sha'],'OLD_SEAL_SELECTION_SHA');checked(inp.safe_path(old,x['path']),x['sha256'])
    # Verify raw files referenced by the accepted S1 input manifest, no data acquisition.
    source=read(root/'input_manifest.json');rawroot=p.parent/'Shared_Data/raw/BIDSleep_v1.0.1';registry=stage1.checksum_table(rawroot/'SHA256SUMS.txt')
    raw=source['raw_sha256'];need(len(raw)==759,'S1_RAW_COUNT')
    for rel,h in sorted(raw.items()):need(registry.get(rel)==h,'RAW_REGISTRY_MISMATCH '+rel);checked(file_under(rawroot/'extracted',rel),h)
    for f,h in source['t01_sha256'].items():checked(p/'outputs/T01'/f,h)
    t01={key(x):x for x in rows(p/'outputs/T01/night_manifest_bidsleep.csv')}
    for m in manifest:
        w=t01[key(m)];prefix=f"{w['participant_id']}/{w['source_night_folder']}/"
        for name,col in [('hr.csv','raw_hr_sha256'),('motion.csv','raw_motion_sha256'),('labels.mat','raw_labels_sha256')]:
            need(raw[prefix+name]==m[col],'S1_CACHE_RAW_SHA_MISMATCH '+prefix+name)
    # Old features/epoch cache paths are discovered from accepted manifests, not guessed from a new format.
    for w in rows(old/'windows_bidsleep.csv'):
        if eligible(w):
            stem=f"{w['participant_id']}_night{int(w['night_index']):02d}"
            meta=old/'cache/a4_features'/(stem+'.json');checked(meta)
            checked(old/'cache/a4_features'/(stem+'.npz'),read(meta)['output_sha256'])
    oldrec,oldsha=a6.feature_cache(p,{'windows_bidsleep.csv':prov['input']['p2_windows']})
    need(oldsha==prov['input']['cache'],'OLD_A6_FEATURE_CACHE_SHA');del oldrec
    for x in rows(old/'epoch_build_manifest.csv'):checked(file_under(old/'cache',x['cache_file']),x['cache_sha256'])
    folds=a6.load_split(p,cfg);need(len(folds)==47,'SPLIT_PEOPLE_COUNT')
    log('Q3_S2_PREFLIGHT=PASS S1_FILES=1782 RAW=759 OLD_SEALS=15')
    return raw

def eligible(w):return w['valid_expert']=='YES' and not int(w['no_window']) and not int(w['window_overlap'])
def checked_record(packet,pid,night,joined_y):
    out=dict(packet,pid=pid,night_index=night,primary_y=np.asarray(joined_y,dtype=np.int8))
    for kind in ('primary','sensitivity'):
        t=out[kind+'_epoch'];X=out[kind+'_X'];need(X.shape==(len(t),20) and len(t)>0 and np.isfinite(t).all() and np.all(np.diff(t)==30.),'FEATURE_GRID '+str((pid,night,kind)))
    need(len(out['primary_y'])==len(out['primary_epoch']) and np.isin(out['primary_y'],[-1,0,1]).all(),'LABEL_SCHEMA '+str((pid,night)))
    need(len(out['primary_act'])==len(out['primary_epoch']),'ACT_GRID')
    return out

def load_data(p,corrected):
    old=p/OLD; root=p/S1;oldwin=rows(old/'windows_bidsleep.csv');cfg=read(p/'configs/t02_a6_config.json');folds=a6.load_split(p,cfg)
    split=rows(old/'split_manifest.csv');windows={key(x):dict(x) for x in oldwin}
    # Load native labels through the accepted T03 raw/P1 adapter, even on corrected inputs.
    labels=inp.load_p1_labels(p,p.parent/'Shared_Data',oldwin,rows(old/'epoch_build_manifest.csv'))
    records=[];joinmap={}
    if not corrected:
        rec,dig=a6.feature_cache(p,{'windows_bidsleep.csv':sha(old/'windows_bidsleep.csv')})
        need(dig==read(old/'a6_model_selection_provenance.json')['input']['cache'],'REPLAY_FEATURE_CACHE_SHA')
        for x in rec:
            k=(x['pid'],x['night_index']);z=checked_record(x,*k,x['primary_y']);records.append(z)
            # Old P1 grid same origin, but padded outside native span. Use same midpoint adapter as corrected.
            for typ in ('primary','sensitivity'):
                t=z[typ+'_epoch'];ref=labels[k]['time'];idx=np.rint((t-ref[0])/30).astype(np.int64)
                need(np.all((idx>=0)&(idx<len(ref))) and np.array_equal(ref[idx],t),'OLD_GRID_ALIGNMENT '+str(k))
                for source in SOURCES:
                    joinmap[(k,typ,source)]=s1.join(t,float(ref[0]),labels[k][source]['values'])
            need(np.array_equal(z['primary_y'],joinmap[(k,'primary','expert_label')][1]),'OLD_TRAIN_LABEL_REPLAY '+str(k))
    else:
        wm={key(x):x for x in rows(root/'watch_windows.csv')};cmp={key(x):x for x in rows(root/'old_new_nights.csv')};cond={key(x):x for x in rows(root/'conditional_windows.csv')}
        manifest={key(x):x for x in rows(root/'cache_manifest.csv')};need(set(windows)==set(wm)==set(cmp)==set(cond)==set(manifest),'S1_KEY_COVERAGE')
        for k in sorted(windows):
            oldw=windows[k];w=wm[k];c=cond[k];m=manifest[k];d=cmp[k]
            for col in ('window_start_utc','window_end_utc','window_hours','no_window','window_overlap'):
                oldw[col]=w[col]
            oldw.update(sensitivity_start_utc=c['sensitivity_start_utc'],sensitivity_end_utc=c['sensitivity_end_utc'])
            need(int(eligible(oldw))==int(d['new_eligible_expert']),'S1_ELIGIBILITY_CONFLICT '+str(k))
            if not eligible(oldw):continue
            main=npz(file_under(root,m['watch_npz']));sens=npz(file_under(root,m['conditional_npz']));j=npz(file_under(root,m['reference_join_npz']))
            z=checked_record({**main,**sens},*k,j['primary_expert_label_y']);records.append(z)
            origin=float(j['label_origin_utc']);need(abs(origin-float(labels[k]['time'][0]))<=1e-6,'S1_NATIVE_ORIGIN '+str(k))
            for source in SOURCES:
                v=j['native_'+source];need(np.array_equal(v,labels[k][source]['values']),'S1_NATIVE_VECTOR '+str(k))
                for typ in ('primary','sensitivity'):
                    prefix=typ+'_'+source;stored=tuple(j[prefix+'_'+col] for col in ('index','y','in_native_span'))
                    expected=s1.join(z[typ+'_epoch'],origin,v)
                    need(all(np.array_equal(a,b) for a,b in zip(stored,expected)),'S1_JOIN_MISMATCH '+str((k,prefix)))
                    joinmap[(k,typ,source)]=stored
    records.sort(key=lambda x:(x['pid'],x['night_index']));keys={(x['pid'],x['night_index']) for x in records}
    need(len(records)==len(keys)==237 and keys=={k for k,w in windows.items() if eligible(w)},'TRAIN_ELIGIBLE_COVERAGE')
    need({x['pid'] for x in records}==set(folds),'TRAIN_PARTICIPANT_COVERAGE')
    counts=collections.Counter(x['pid'] for x in records)
    need(len(counts)==47 and sum(n>=4 for n in counts.values())==41 and sum(n for n in counts.values() if n>=4)==221,'MAIN_COHORT_CHANGED')
    return records,folds,split,windows,labels,joinmap,cfg

def partitions(records,folds,split,k,cfg):
    tr=[x for x in records if folds[x['pid']]!=k];te=[x for x in records if folds[x['pid']]==k]
    trp={x['pid'] for x in tr};tep={x['pid'] for x in te};need(trp and tep and not trp&tep,'OUTER_LEAKAGE')
    inner={x['participant_id']:int(x['inner_fold']) for x in split if int(x['outer_fold'])==k and x['outer_role']=='TRAIN'}
    need(set(inner)==trp and inner==mm.inner_participant_folds(trp,k,cfg),'INNER_MANIFEST_MISMATCH')
    for f in range(4):mm.participant_disjoint(inner,{x for x in inner if inner[x]!=f},{x for x in inner if inner[x]==f},tep)
    return tr,te,inner,tep

def tune(data,out,token,replay,p):
    records,folds,split,*_,cfg=data;results=[];old=read(p/OLD/'a6_model_selection_provenance.json')['selection'];oldbest={(x['outer_fold'],x['model']):x for x in old['best']}
    for k in range(5):
        tr,te,inner,tep=partitions(records,folds,split,k,cfg)
        for model in MODELS:
            res=checkpoint(out/'tuning'/f'fold{k}_{model}.json',{'run':token,'model':model,'fold':k},lambda:mm.tune(tr,inner,model,cfg,k,outer_test=tep))
            need(res['model']==model and res['outer_fold']==k and res['n_folds']==4 and len(res['inner_rows'])==4,'TUNE_COVERAGE')
            if replay:
                orig=oldbest[(k,model)];need(res['params']==orig['params'],f'REPLAY_TRAIN_FIRST_DIFF fold={k} model={model} params old={orig["params"]} new={res["params"]}')
                need(abs(res['mean_macro_f1']-orig['mean_macro_f1'])<=TOL,f'REPLAY_TRAIN_FIRST_DIFF fold={k} model={model} mean old={orig["mean_macro_f1"]} new={res["mean_macro_f1"]}')
            results.append(res);log(f'Q3_S2_{"REPLAY" if replay else "CORRECTED"}_TUNE fold={k} model={model} complete')
    chosen,means=mm.choose_model(results,cfg);need(not replay or chosen=='M2','REPLAY_TRAIN_RANKING_MISMATCH')
    if replay:
        for m in MODELS:need(abs(means[m]-old['model_means'][m])<=TOL,'REPLAY_TRAIN_MODEL_MEAN '+m)
    select={'primary_model':'M2','inner_rule_selected_model':chosen,'model_means':means,'best':[{'outer_fold':x['outer_fold'],'model':x['model'],'params':x['params'],'mean_macro_f1':x['mean_macro_f1']} for x in results],'class':'REPLAY_CONTROL' if replay else 'POST_OUTCOME_CORRECTION','input_token':token}
    jput(out/'selection.json',select);h=sha(out/'selection.json');put(out/'selection.sha256',(h+'\n').encode());log('Q3_S2_SELECTION_SHA='+h)
    tab=[]
    for x in results:
        for k,m in x['inner_rows']:tab.append({'outer_fold':x['outer_fold'],'model':x['model'],'inner_fold':k,'row_kind':'VALIDATION','selected_model':'M2','mean_macro_f1':x['mean_macro_f1'],**m,'best_params':json.dumps(x['params'],sort_keys=True)})
        tab.append({'outer_fold':x['outer_fold'],'model':x['model'],'inner_fold':'','row_kind':'INNER_MEAN','selected_model':'M2','mean_macro_f1':x['mean_macro_f1'],**{c:'' for c in ('accuracy','sensitivity','specificity','macro_f1','f1_sleep','f1_wake','kappa')},'best_params':json.dumps(x['params'],sort_keys=True)})
    exact_table(out/'model_selection_inner.csv',tab);summ=a6.metrics_summary(tab);oldmean={x['model']:x for x in rows(p/OLD/'a6_inner_comparison.csv')};comp=[]
    for x in summ:
        m=x['model'];entry={'model':m,'primary_model':'M2','inner_rule_selected_model':chosen,'old_label':'SUPERSEDED_NONCONFORMANT'}
        for col,val in x.items():
            if col=='model':continue
            prev=oldmean[m]['a6_'+col];entry['old_'+col]=prev;entry['new_'+col]=val
            if replay:need(abs(float(prev)-float(val))<=TOL,'REPLAY_TRAIN_AGGREGATE '+m+' '+col)
        comp.append(entry)
    exact_table(out/'inner_means_comparison.csv',comp)
    return select,h

def sealed_read(root,manifest):
    # No external seal loader: only BIDSleep 15 approved parquet paths.
    for row in manifest:checked(file_under(root,row['path']),row['sha256'])
    frames={}
    for row in manifest:
        f=pd.read_parquet(file_under(root,row['path']),engine='pyarrow')
        need(set(f)=={'participant_id','night_index','epoch_utc','window_type','p_sleep','pred_sleep'} and len(f)==int(row['rows']) and np.isin(f['pred_sleep'].to_numpy(),[0,1]).all(),'PREDICTION_SCHEMA '+row['path'])
        k=(row['model'],int(row['outer_fold']));need(k not in frames,'DUPLICATE_SEAL');frames[k]=f
    need(set(frames)=={(m,k) for k in range(5) for m in MODELS},'SEAL_COVERAGE')
    return frames

def predict(data,out,token,selection,h):
    records,folds,split,*_,cfg=data;checked(out/'selection.json',h);need((out/'selection.sha256').read_text().strip()==h,'SELECTION_SHA_RECORD')
    by={(x['outer_fold'],x['model']):x['params'] for x in selection['best']};manifest=[]
    for k in range(5):
        tr,te,_,_=partitions(records,folds,split,k,cfg)
        # Outer prediction code receives no held-out label arrays, only features/time/id.
        target=[{c:x[c] for c in ('pid','night_index','primary_X','primary_epoch','sensitivity_X','sensitivity_epoch')} for x in te]
        for m in MODELS:
            path=out/'predictions'/f'pred_{m}_fold{k}.parquet';side=path.with_suffix('.seal.json');inp_token={'run':token,'selection_sha':h,'model':m,'outer_fold':k}
            if path.exists() or side.exists():
                need(path.is_file() and side.is_file(),'INCOMPLETE_PREDICTION_CHECKPOINT '+str(path));doc=read(side);need(doc['input']==inp_token,'PREDICTION_TOKEN');checked(path,doc['sha256']);n=doc['rows']
            else:
                frame=a4.fitted_predict(tr,target,m,by[(k,m)])
                buf=io.BytesIO();frame.to_parquet(buf,index=False,engine='pyarrow',compression='zstd');put(path,buf.getvalue());n=len(frame);jput(side,{'input':inp_token,'sha256':sha(path),'rows':n})
            manifest.append({'model':m,'outer_fold':k,'path':path.relative_to(out).as_posix(),'sha256':sha(path),'rows':n,'selection_sha256':h,'primary_label':'POST_OUTCOME_CORRECTION','conditional_label':'REFERENCE_CONDITIONAL_SENSITIVITY'})
        log(f'Q3_S2_PREDICTION_FOLD={k} complete')
    exact_table(out/'prediction_manifest.csv',manifest);mh=sha(out/'prediction_manifest.csv');put(out/'prediction_manifest.sha256',(mh+'\n').encode());log('Q3_S2_PREDICTION_MANIFEST_SHA='+mh)
    return sealed_read(out,manifest)


def endpoint_idx(joins,labels):
    """Encode the two source-specific joins as one safe index for accepted T03.
    The T03 functions treat idx>=native length as outside and count watch sleep.
    Negative indices must NEVER reach T03. Both-native-outside (before OR after)
    maps to max(native lengths); one-native-outside maps to the other native index.
    """
    n=max(len(labels[s]['values']) for s in SOURCES)
    a,ya,ia=joins[0];b,yb,ib=joins[1];need(a.shape==b.shape==ia.shape==ib.shape,'JOIN_SHAPE')
    need(np.array_equal(a[ia&ib],b[ia&ib]),'NATIVE_INDEX_DISAGREEMENT')
    idx=np.where(ia,a,np.where(ib,b,n)).astype(np.int64)
    for (raw,y,inside),s in zip(joins,SOURCES):
        v=labels[s]['values'];need(len(v)>0 and np.isin(v,[-1,0,1]).all(),'NATIVE_VECTOR_INVALID')
        need(np.array_equal(idx<len(v),inside) and np.all(idx>=0),'NATIVE_SPAN_ADAPTER_CONFLICT '+s)
        need(np.array_equal(raw[inside],idx[inside]) and np.array_equal(v[idx[inside]],y[inside]) and np.all(y[~inside]==-1),'NATIVE_MASK_ADAPTER_CONFLICT '+s)
    return idx

def catalog_from(data,frames):
    records,folds,split,windows,labels,joinmap,cfg=data;lookup={(x['pid'],x['night_index']):x for x in records};cat={}
    for (m,k),frame in frames.items():
        for (pid,night,kind),g in frame.groupby(['participant_id','night_index','window_type'],sort=False):
            pid=str(pid);night=int(night);ky=(pid,night);need(ky in lookup and folds[pid]==k and kind in ('watch_primary','dreem_sensitivity'),'HELDOUT_WINDOW_CONFLICT')
            typ='primary' if kind=='watch_primary' else 'sensitivity';t=g['epoch_utc'].to_numpy(dtype=float);pred=g['pred_sleep'].to_numpy(dtype=np.int8)
            need(np.array_equal(t,lookup[ky][typ+'_epoch']) and np.isin(pred,[0,1]).all(),'SEALED_GRID_COVERAGE '+str((m,kind,ky)))
            idx=endpoint_idx([joinmap[(ky,typ,s)] for s in SOURCES],labels[ky]);rk=(m,kind,pid,night);need(rk not in cat,'DUPLICATE_PREDICTION_NIGHT');cat[rk]={'idx':idx,'pred':pred,'time':t}
    need(set(cat)=={(m,t,*k) for m in MODELS for t in ('watch_primary','dreem_sensitivity') for k in lookup},'PREDICT_ALL_PRIMARY_CONDITIONAL_COVERAGE')
    return cat,set(lookup),folds,windows,labels


def stable_baseline(nights,folds):
    # T03 baseline_nights uses a set of outer-train IDs before np.mean. String hashes
    # vary with PYTHONHASHSEED. The adapter maps each ID bijectively to an integer,
    # calls the accepted function unchanged, then restores the original ID. No
    # new numerical formula, rounding, change of cohort or selection is involved.
    code={pid:i for i,pid in enumerate(sorted(folds))};decode={i:pid for pid,i in code.items()}
    rr=[{**x,'participant_id':code[x['participant_id']]} for x in nights]
    bb=r.baseline_nights(rr,{code[pid]:fold for pid,fold in folds.items()})
    return [{**x,'participant_id':decode[x['participant_id']]} for x in bb]


def endpoints(data,frames,out,replay):
    cat,eligible_keys,folds,windows,labels=catalog_from(data,frames)
    nights=r.night_measurements(cat,eligible_keys,windows,labels);people=r.aggregate_people(nights,4)
    need(len(nights)==237 and len(people)==41 and sum(x['n_eligible_nights'] for x in people)==221,'ENDPOINT_COHORT')
    primary,draws=r.endpoint_primary(people,NBOOT,SEED);primary=a2.correction_primary(primary)
    if not replay:
        for x in primary:x['label']='POST_OUTCOME_CORRECTION';x['primary_model']='M2'
    table(out/'per_night_errors.csv',nights);table(out/'per_person_errors.csv',people);table(out/'endpoints_primary.csv',primary)
    # Store raw participant bootstrap draws at full precision, independent of reporting format.
    exact_table(out/'bootstrap_draws_primary.csv',draws)
    secondary=[];vals=st.primary_from_person(people)
    r.scalar(secondary,'MAE_W1',vals['MAE_W1'],'min',len(people),st.interval([x['MAE_W1'] for x in draws]),'MAIN')
    r.scalar(secondary,'MAE_W3_over_MAE_W1',vals['MAE_W3']/vals['MAE_W1'],'ratio',len(people),r.bootstrap_ratio(draws),'MAIN')
    r.scalar(secondary,'INV_SQRT3',1/np.sqrt(3.),'ratio',len(people),None,'REFERENCE')
    r.scalar(secondary,'person_level_W3_minus_Ref',float(np.mean([x['error_W3_Ref'] for x in people])),'min',len(people),None,'MAIN')
    r.scalar(secondary,'night_level_bias',float(np.mean([x['error_min'] for x in nights])),'min',len(nights))
    r.scalar(secondary,'night_level_MAE',float(np.mean([abs(x['error_min']) for x in nights])),'min',len(nights))
    for name,v in st.ba_statistics([x['W3'] for x in people],[x['Ref'] for x in people]).items():r.scalar(secondary,'BA_'+name,v,'min' if name in ('bias','loa_lower','loa_upper') else '',len(people))
    em=r.aggregate_epoch_metrics(cat,labels,'M2')
    for name,v in em.items():r.scalar(secondary,'outer_test_'+name,v,'',em['n_epochs'])
    r.scalar(secondary,'WSS2025_KAPPA_BAND',st.kappa_wss(em['kappa']),'category',em['n_epochs'])
    r.scalar(secondary,'Song','NOT_RUN: không chạy được, không có adapter đã kiểm','',None)
    # Independent fits and bootstrap using accepted A2, retaining failed quantities only in diagnostics.
    ests={};cis={};gates={};anova=[];diagnostics=[];boots={}
    for kind in a2.ICCS:
        df=a2.group_data(nights,kind);an=a2.anova_icc_oneway(df);fit=a2.fit_lmm(df);gate='PASS'
        gap=abs(fit['icc_lmm']-an['icc_anova']) if fit['converged'] else None
        diagnostics.extend(a2.fit_diagnostic_rows(kind,'MAIN',None,fit,an['n_participants'],an['n_nights'],an))
        if not fit['converged']: gate='LMM_NOT_CONVERGED'
        elif gap>.10: gate='LMM_ANOVA_GATE_FAIL'
        cp=out/'checkpoints'/f't03_a2_icc_{kind}_2000.json';boot=[];ci=(None,None)
        # The bootstrap is still computed for converged point fits, even if the ANOVA gate fails.
        if fit['converged']:
            try:
                boot,ci=a2.boot_lmm(df,kind,cp,NBOOT,SEED,progress=lambda done,total:log(f'Q3_S2_LMM_BOOTSTRAP {kind} {done}/{total}'))
            except inp.Blocked as exc:
                if 'BOOTSTRAP_VALID_BELOW_95_PERCENT_' not in str(exc):raise
                boot=read(cp)['records'];ci=(None,None)
                if gate=='PASS':gate='LMM_BOOTSTRAP_GATE_FAIL'
                else:gate+=';LMM_BOOTSTRAP_GATE_FAIL'
        if boot:
            need(len(boot)==NBOOT,'LMM_BOOTSTRAP_COUNT')
            for entry in boot:
                diagnostics.extend(a2.fit_diagnostic_rows(kind,'BOOTSTRAP',entry['draw'],{'converged':entry['converged'],'method':entry['method'],'icc_lmm':entry['icc'],'variance_person':entry['variance_person'],'variance_residual':entry['variance_residual'],'warning_counts':entry['warnings'],'valid_method_count':entry.get('valid_method_count',0),'max_valid_icc_difference':entry.get('max_valid_icc_difference'),'attempts':entry['attempts']},an['n_participants'],an['n_nights']))
            valid=sum(bool(x['converged']) and x['icc'] is not None for x in boot)
            boots[kind]={'bootstrap_total':len(boot),'bootstrap_valid':valid,'valid_fraction':valid/len(boot),'lbfgs_nonfinite_llf_rejections':sum(any(y['method']=='lbfgs' and y['exclusion_reason']=='NONFINITE_REML_LLF' for y in x['attempts']) for x in boot),'selected_method_counts':dict(sorted(collections.Counter(x['method'] for x in boot if x['converged']).items())),'checkpoint_sha256':sha(cp),'gate':gate}
        else:boots[kind]={'bootstrap_total':0,'gate':gate}
        if replay:need(gate=='PASS','REPLAY_ENDPOINT_FIRST_DIFF LMM '+kind+' '+gate)
        gates[kind]=gate;ests[kind]=fit;cis[kind]=ci
        anova.append({'endpoint':kind,'cohort':'ALL_ELIGIBLE_47',**an,'icc_lmm':fit['icc_lmm'],'absolute_icc_difference':gap,'lmm_method':fit['method']})
        r.scalar(secondary,'ICC_'+kind,fit['icc_lmm'],'ratio',an['n_participants'],ci if ci[0] is not None else None)
        r.scalar(secondary,'LMM_person_variance_'+kind,fit['variance_person'],'min2',an['n_nights'])
        r.scalar(secondary,'LMM_residual_variance_'+kind,fit['variance_residual'],'min2',an['n_nights'])
        log(f'Q3_S2_LMM_GATE {kind}={gate}')
    for group,pp in [('SE_GE_85pct',[x for x in people if x['SE_first3']>=.85]),('SE_LT_85pct',[x for x in people if x['SE_first3']<.85])]:
        if pp:
            v=st.primary_from_person(pp)['DELTA3'];bs=st.person_bootstrap(pp,NBOOT,SEED)
            exact_table(out/f'bootstrap_{group}.csv',bs)
            r.scalar(secondary,'EXPLORATORY_DELTA3',v,'min',len(pp),st.interval([x['DELTA3'] for x in bs]),group)
        else:r.scalar(secondary,'EXPLORATORY_DELTA3','DATA_NOT_AVAILABLE','min',0,None,group)
    # A2 reporting correction is reused, with unreportable LMM values suppressed below.
    # correction_secondary expects the original T03 CSV string form (not None).
    secondary=[{k:('' if v is None else str(v)) for k,v in x.items()} for x in secondary]
    sec=a2.correction_secondary(secondary,ests,cis,people,nights)
    for x in sec:
        for kind in a2.ICCS:
            if x['endpoint'] in (f'ICC_{kind}',f'LMM_person_variance_{kind}',f'LMM_residual_variance_{kind}') and gates[kind]!='PASS':
                x['value']='';x['ci_low']='';x['ci_high']=''
        if not replay:
            gate=next((gates[k] for k in a2.ICCS if x['endpoint'] in (f'ICC_{k}',f'LMM_person_variance_{k}',f'LMM_residual_variance_{k}')),'NOT_APPLICABLE');x['gate_status']=gate
            x['label']='EXPLORATORY' if x['endpoint']=='EXPLORATORY_DELTA3' else 'POST_OUTCOME_CORRECTION'
    # Convert numeric strings produced by A2 back to floats for deterministic report serialization.
    for x in sec:
        for f in ('value','ci_low','ci_high'):
            if x[f] not in ('','None'):
                try:x[f]=float(x[f])
                except ValueError:pass
    table(out/'endpoints_secondary.csv',sec)
    # Diagnostics preserve both ICC estimates even when not reportable; do not place failed ICCs in endpoint outputs.
    if not replay:
        for x in anova:x['gate_status']=gates[x['endpoint']]
    table(out/'icc_check_anova.csv',anova);jput(out/'lmm_bootstrap_summary.json',boots)
    variants=[('S1_EXPERT_GE5',nights,'expert_label',5),('S2_DREEM_GE4',r.night_measurements(cat,eligible_keys,windows,labels,source='dreem_label'),'dreem_label',4),('S3_DREEM_WINDOW',r.night_measurements(cat,eligible_keys,windows,labels,kind='dreem_sensitivity'),'expert_label',4),('S4_BASELINE_OUTERTRAIN',stable_baseline(nights,folds),'expert_label',4),('S5_M1',r.night_measurements(cat,eligible_keys,windows,labels,model='M1'),'expert_label',4),('S5_B0',r.night_measurements(cat,eligible_keys,windows,labels,model='B0'),'expert_label',4)]
    sensitivities=[]
    for name,nn,source,mn in variants:
        pp=r.aggregate_people(nn,mn);need(len(pp)==(29 if name=='S1_EXPERT_GE5' else 41),'SENSITIVITY_COHORT '+name)
        values,bs=r.endpoint_primary(pp,NBOOT,SEED)
        if not replay and name=='S3_DREEM_WINDOW':bs=[{**x,'label':'REFERENCE_CONDITIONAL_SENSITIVITY'} for x in bs]
        exact_table(out/f'bootstrap_{name}.csv',bs)
        for x in values:
            z={'analysis':name,'reference_label':source,**x}
            if not replay:z['label']='REFERENCE_CONDITIONAL_SENSITIVITY' if name=='S3_DREEM_WINDOW' else ('EXPLORATORY' if name.startswith('S5_') else 'POST_OUTCOME_CORRECTION')
            sensitivities.append(z)
    table(out/'sensitivity.csv',a2.correction_sensitivity(sensitivities))
    dftrend=a2.group_data(nights,'EEG_TST');trend=a2.fit_lmm(dftrend,formula='y ~ 1 + rank');need(trend['converged'],'EX2_TREND_LMM_NOT_CONVERGED')
    diagnostics.extend(a2.fit_diagnostic_rows('EEG_TST_rank','EXPLORATORY_EX2',None,trend,47,237))
    ex=a2.build_exploratory(people,nights,trend,NBOOT,SEED)
    if not replay:
        for x in ex:x['label']='EXPLORATORY'
    table(out/'exploratory_A1.csv',ex);table(out/'lmm_fit_diagnostics.csv',diagnostics)
    w,e=a2.first3_group_arrays(people);exdraws=a2.ex1_bootstrap(w,e,NBOOT,SEED)
    exact_table(out/'bootstrap_EX1.csv',[{'draw':i,**{k:v[i] for k,v in exdraws.items()}} for i in range(NBOOT)])
    # Table 1 orchestration copied from accepted runner.execute; all eligible nights, not just main participants.
    per=collections.defaultdict(list)
    for n in nights:per[n['participant_id']].append(n)
    counts=collections.Counter(len(v) for v in per.values());tb=[]
    for n,c in sorted(counts.items()):
        group=[z for rr in per.values() if len(rr)==n for z in rr]
        tb.append({'group':'eligible_nights_distribution','eligible_nights_per_participant':n,'participants':c,'total_nights':len(group),'mean_EEG_TST_min':float(np.mean([z['TST_EEG_min'] for z in group]))})
    for name,cmp in [('GE4',lambda n:n>=4),('LT4',lambda n:n<4)]:
        pp={pid:rr for pid,rr in per.items() if cmp(len(rr))};alln=[z for rr in pp.values() for z in rr]
        tb.append({'group':name,'eligible_nights_per_participant':'','participants':len(pp),'total_nights':len(alln),'mean_EEG_TST_min':float(np.mean([z['TST_EEG_min'] for z in alln])) if alln else ''})
    table(out/'table1.csv',tb)
    # All six primary/sensitivity model grids are validated by catalog_from, including outside-label predictions.
    if not replay:
        jput(out/'summary.json',{'primary_model':'M2','class':'POST_OUTCOME_CORRECTION','main_people':len(people),'main_nights':sum(x['n_eligible_nights'] for x in people),'all_people':len(per),'all_nights':len(nights),'primary':primary,'bias_w3':float(np.mean([x['error_W3_Ref'] for x in people])),'lmm_gates':gates,'conditional_label':'REFERENCE_CONDITIONAL_SENSITIVITY'})


def numeric(x):
    try:
        v=float(x)
        return v if math.isfinite(v) else None
    except (TypeError,ValueError):return None

def indexed(p,cols):
    rs=rows(p);d={tuple(x[c] for c in cols):x for x in rs};need(len(d)==len(rs),'DUPLICATE_TABLE_KEY '+str(p));return d

def replay_compare(p,out):
    counts={}
    for f in TABLES:
        a=indexed(p/T03/f,KEYS[f]);b=indexed(out/f,KEYS[f]);need(set(a)==set(b),'REPLAY_ENDPOINT_FIRST_DIFF '+f+' row keys old-only='+repr(sorted(set(a)-set(b))[:1])+' new-only='+repr(sorted(set(b)-set(a))[:1]))
        n=0
        for k,old in a.items():
            new=b[k];need(set(old)==set(new),'REPLAY_ENDPOINT_FIRST_DIFF '+f+' columns '+repr(k))
            for col,x in old.items():
                y=new[col];nx,ny=numeric(x),numeric(y)
                if nx is not None and ny is not None:ok=abs(nx-ny)<=TOL;n+=1
                else:ok=x==y
                # Replay compares reportable numbers and classifications; optimizer identity also checked.
                need(ok,f'REPLAY_ENDPOINT_FIRST_DIFF file={f} key={k} column={col} old={x!r} new={y!r}')
        counts[f]=n;log(f'Q3_S2_REPLAY_ENDPOINT_TABLE={f} numeric_fields={n} PASS')
    return counts

def compare_outputs(p,out):
    result=[]
    sources=[(f,p/T03/f,out/f,KEYS[f]) for f in TABLES]
    sources.append(('model_selection_inner.csv',p/OLD/'model_selection_inner.csv',out/'model_selection_inner.csv',('outer_fold','model','inner_fold','row_kind')))
    for f,oldpath,newpath,cols in sources:
        a=indexed(oldpath,cols);b=indexed(newpath,cols)
        for k in sorted(set(a)|set(b)):
            old=a.get(k,{});new=b.get(k,{})
            if f=='model_selection_inner.csv':
                op=json.loads(old['best_params']) if old.get('best_params') else {};np_=json.loads(new['best_params']) if new.get('best_params') else {}
                # Each scalar hyperparameter is explicitly compared, rather than hidden inside JSON.
                for name in sorted(set(op)|set(np_)):
                    ov=op.get(name,'');nv=np_.get(name,'');xx,yy=numeric(ov),numeric(nv)
                    result.append({'source_table':f,'row_key':json.dumps(k,ensure_ascii=False),'metric':'best_params.'+name,'old':ov,'new':nv,'difference':repr(yy-xx) if xx is not None and yy is not None else '', 'old_label':'SUPERSEDED_NONCONFORMANT','new_label':'POST_OUTCOME_CORRECTION','gate_status':'NOT_APPLICABLE','old_source_sha256':sha(oldpath),'new_source_sha256':sha(newpath)})
            for col in sorted((set(old)|set(new))-set(cols)):
                x=old.get(col,'');y=new.get(col,'');nx,ny=numeric(x),numeric(y)
                # Include all reported numbers plus fields with changed categorical results.
                # Failed ICC diagnostics are not part of the reportable comparison.
                if f=='icc_check_anova.csv' and col in ('icc_lmm','icc_anova','absolute_icc_difference') and new.get('gate_status','PASS')!='PASS':continue
                if nx is None and ny is None and x==y:continue
                result.append({'source_table':f,'row_key':json.dumps(k,ensure_ascii=False),'metric':col,'old':x,'new':y,'difference':repr(ny-nx) if nx is not None and ny is not None else '', 'old_label':'SUPERSEDED_NONCONFORMANT','new_label':new.get('label','POST_OUTCOME_CORRECTION'),'gate_status':new.get('gate_status','NOT_APPLICABLE'),'old_source_sha256':sha(oldpath),'new_source_sha256':sha(newpath)})
    # Aggregate inner metrics reported by accepted A6, all numbers included.
    for z in rows(out/'inner_means_comparison.csv'):
        for k,v in z.items():
            if not k.startswith('old_') or k=='old_label':continue
            name=k[4:];nv=z['new_'+name];x,y=numeric(v),numeric(nv)
            result.append({'source_table':'inner_means_comparison.csv','row_key':z['model'],'metric':name,'old':v,'new':nv,'difference':repr(y-x) if x is not None and y is not None else '', 'old_label':'SUPERSEDED_NONCONFORMANT','new_label':'POST_OUTCOME_CORRECTION','gate_status':'NOT_APPLICABLE','old_source_sha256':sha(p/OLD/'a6_inner_comparison.csv'),'new_source_sha256':sha(out/'inner_means_comparison.csv')})
    exact_table(out/'old_new_comparison.csv',result)
    old=indexed(p/T03/'per_night_errors.csv',KEYS['per_night_errors.csv']);new=indexed(out/'per_night_errors.csv',KEYS['per_night_errors.csv']);changes=indexed(p/S1/'old_new_nights.csv',KEYS['per_night_errors.csv']);need(set(old)==set(new),'NIGHT_COMPARISON_COHORT')
    changed=[]
    for k in sorted(old):
        x=float(old[k]['TST_watch_min']);y=float(new[k]['TST_watch_min']);d=y-x
        if abs(d)>1:changed.append({'participant_id':k[0],'night_index':k[1],'old_TST_watch_min':x,'new_TST_watch_min':y,'difference_min':d,'window_changed_gt60s':changes[k]['window_changed_gt60s']})
    table(out/'nights_TST_changed_gt1min.csv',changed,['participant_id','night_index','old_TST_watch_min','new_TST_watch_min','difference_min','window_changed_gt60s'])
    jput(out/'comparison_summary.json',{'nights_TST_changed_gt1min':len(changed),'old_new_rows':len(result),'scope':'All eligible M2 primary nights (237); comparison includes every numeric field of endpoint, sensitivity, descriptive and per-night/person tables and A6 selection/inner means. Failed ICCs diagnostic only.'})


def synthetic():
    # Real negative assertions, including the old T03 negative-index trap.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        root=Path(d);(root/'watch').mkdir();f=root/'watch'/'x.npz';f.write_bytes(b'x')
        need(file_under(root,'watch/x.npz')==f,'SYNTH_GENERIC_MANIFEST_RESOLVER')
        for bad in ('../x','/watch/x.npz','watch/../x.npz','C:/x'):
            try:file_under(root,bad)
            except RuntimeError:pass
            else:raise RuntimeError('SYNTH_UNSAFE_MANIFEST_PATH_ACCEPTED')
    native={'expert_label':{'values':np.array([1,-1,0],dtype=np.int8)},'dreem_label':{'values':np.array([1,-1,0,1],dtype=np.int8)}}
    g=np.array([-30.,0.,30.,60.,90.,120.]);j=[s1.join(g,0,native[s]['values']) for s in SOURCES];idx=endpoint_idx(j,native);need(idx.tolist()==[4,0,1,2,3,4],'SYNTH_NATIVE_SPAN_INDEX')
    rec={'idx':idx,'pred':np.ones(6,dtype=np.int8)}
    w,e,mask=r.tst_pair(native,rec,'expert_label');need((w,e)==(2.5,.5) and mask.tolist()==[False,False,True,False,False,False],'SYNTH_MASK_OUTSIDE_EXPERT')
    w,e,mask=r.tst_pair(native,rec,'dreem_label');need((w,e)==(2.5,1.) and mask.tolist()==[False,False,True,False,False,False],'SYNTH_MASK_OUTSIDE_DREEM')
    # Actual accepted LR fit: masked extreme and held-out extremes excluded from median/scaler.
    X=np.tile(np.array([0.,2.,4.,100000.])[:,None],(1,20));y=np.array([0,1,1,-1],dtype=np.int8)
    train={'pid':'train','night_index':1,'primary_X':X,'primary_y':y,'primary_act':X[:,0]}
    test={'pid':'outer','night_index':1,'primary_X':np.full((2,20),1e8),'primary_y':np.array([0,1]),'primary_act':np.full(2,1e8)}
    A,b=mm.training_xy([train],'M2');need(A.shape==(3,20) and b.tolist()==[0,1,1],'SYNTH_TRAIN_MASK')
    med,scale,lr,cols=mm.fit_lr(A,b,'M2',.1);need(np.all(med==2) and np.all(scale.mean_==2),'SYNTH_TRAIN_ONLY_SCALER')
    prob=mm.predict_lr((med,scale,lr,cols),test['primary_X']);need(len(prob)==2 and np.all(scale.mean_==2),'SYNTH_PREDICT_NO_REFIT')
    try:mm.participant_disjoint({'train':0,'outer':1},{'train'},{'outer'},{'outer'})
    except stage1.Blocked:pass
    else:raise RuntimeError('SYNTH_LEAKAGE_NOT_BLOCKED')
    try:mm.tune([train,test],{'train':0,'outer':1},'M2',{},0,outer_test={'outer'})
    except stage1.Blocked:pass
    else:raise RuntimeError('SYNTH_OUTER_ENTERED_TUNE')
    # Perturb one stored in-native-span flag: adapter must reject.
    bad=list(j);a,y,inside=bad[0];inside=inside.copy();inside[0]=True;bad[0]=(a,y,inside)
    try:endpoint_idx(bad,native)
    except RuntimeError:pass
    else:raise RuntimeError('SYNTH_BAD_SPAN_NOT_BLOCKED')
    # Exercise actual partition adapter + inner tuning. The synthetic grid is only
    # for this test, never used in either real replay or corrected tuning.
    from unittest.mock import patch
    cfg={'outer':{'seed':SEED},'logreg_C':[.1],'probability_thresholds':[.5],'smoothing_epochs':[1]}
    people=[f'p{i:02d}' for i in range(10)];fmap={pid:i%5 for i,pid in enumerate(people)}
    rr=[]
    for i,pid in enumerate(people):
        xx=np.tile(np.array([i*10.,i*10.+2.])[:,None],(1,20));rr.append({'pid':pid,'night_index':1,'primary_X':xx,'primary_y':np.array([0,1]),'primary_act':xx[:,0]})
    inner=mm.inner_participant_folds([x for x in people if fmap[x]!=0],0,cfg)
    split=[{'participant_id':pid,'outer_fold':0,'outer_role':'TEST' if fmap[pid]==0 else 'TRAIN','inner_fold':'' if fmap[pid]==0 else inner[pid]} for pid in people]
    tr,te,actual,outer=partitions(rr,fmap,split,0,cfg);need({x['pid'] for x in te}==outer,'SYNTH_PARTITION')
    seen=[];original=mm.fit_lr
    def spy(X,y,model,C):
        seen.append(set(int(x//10) for x in X[:,0]));return original(X,y,model,C)
    with patch.object(mm,'fit_lr',side_effect=spy):mm.tune(tr,actual,'M2',cfg,0,outer_test=outer)
    expected=[{i for i,pid in enumerate(people) if pid in actual and actual[pid]!=f} for f in range(4)]
    need(seen==expected,'SYNTH_INNER_FIT_SAW_VALIDATION_OR_OUTER')
    base=[{'participant_id':pid,'night_index':1,'TST_EEG_min':100.+i,'window_length_min':200.+i} for i,pid in enumerate(people)]
    got=stable_baseline(base,fmap);expected_base=r.baseline_nights(base,fmap)
    need({x['participant_id'] for x in got}==set(people) and all(abs(x['TST_watch_min']-y['TST_watch_min'])<1e-10 for x,y in zip(got,expected_base)),'SYNTH_S4_ID_ADAPTER')
    log('Q3_S2_SYNTHETIC=PASS native_mask_vs_outside actual_training_only_scaler inner_fit_excludes_validation_and_outer invalid_span_rejection stable_S4_ID_adapter')


def phase(p,out,token,which):
    s1.apis(p)
    if which=='replay':
        data=load_data(p,False);tune(data,out,token,True,p);jput(out/'replay_train.json',{'status':'PASS','params':15,'mean_tolerance':TOL})
        log('Q3_S2_REPLAY_TRAIN=PASS')
        frames=sealed_read(p/OLD,rows(p/OLD/'sealed_manifest.csv'));endpoints(data,frames,out,True);counts=replay_compare(p,out)
        jput(out/'replay_report.json',{'REPLAY_TRAIN':'PASS','REPLAY_ENDPOINT':'PASS','tolerance':TOL,'numeric_fields_verified':counts})
        log('Q3_S2_REPLAY_ENDPOINT=PASS')
    else:
        # Both replay seed results must have been verified by the parent before this subprocess.
        parent=out.parent.parent;gate=read(parent/'replay_gate.json')
        need(gate['run_token']==token and gate['REPLAY_TRAIN']=='PASS' and gate['REPLAY_ENDPOINT']=='PASS','CORRECTED_BLOCKED_REPLAY_GATE')
        for seed in (1,12345):
            rr=parent/f'seed_{seed}'/'replay';need(inv(rr)==gate['replay_files'],'REPLAY_GATE_SHA_MISMATCH '+str(seed))
        data=load_data(p,True);selection,h=tune(data,out,token,False,p);frames=predict(data,out,token,selection,h)
        checked(out/'prediction_manifest.csv',(out/'prediction_manifest.sha256').read_text().strip());endpoints(data,frames,out,False);compare_outputs(p,out)
        log('Q3_S2_CORRECTED_COMPLETE=PASS')


def execute(p,bundle):
    out=p/BASE;before=None;raw=None;status='FAIL';train='FAIL';end='FAIL';t7='NOT_RUN';prot='NA';summary=None;changed='NA';reason='';phase_dir=None
    try:
        raw=preflight(p,bundle);before=snapshot(p);prot=f'{len(before)}/{len(before)}';out.mkdir(parents=True,exist_ok=True)
        jput(out/'protected_before.json',before);s1.apis(p);synthetic()
        # Token locks code, all protected inputs (including S1), raw hashes and environment.
        token=hashlib.sha256(jb({'source_sha':sha(Path(__file__)),'protected':before,'raw':raw,'python':sys.version,'numpy':np.__version__,'pandas':pd.__version__,'statsmodels':__import__('statsmodels').__version__,'pyarrow':__import__('pyarrow').__version__})).hexdigest()
        jput(out/'input_manifest.json',{'run_token':token,'raw_sha256':raw,'context_sha256':read(bundle/'context_sha256.json'),'adapter_sha256':sha(Path(__file__)),'report_serialization':'Full float precision. S4 maps string participant IDs bijectively to stable integers before calling the unchanged T03 baseline_nights, then restores IDs. All bootstrap draws and predictions preserved.'})
        parent=out/'_staging'/token[:20];parent.mkdir(parents=True,exist_ok=True)
        for which in ('replay','corrected'):
            dirs=[]
            for seed in (1,12345):
                seedroot=parent/f'seed_{seed}';phase_dir=seedroot/which;phase_dir.mkdir(parents=True,exist_ok=True);done=seedroot/(which+'_complete.json')
                if done.exists():need(read(done)==inv(phase_dir),'STAGE_CHECKPOINT_SHA_MISMATCH '+str(done));log(f'Q3_S2_STAGE_REUSED {which} seed={seed}')
                else:
                    env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'}
                    # No BLAS thread overrides: exact replay is the gate for the accepted PC numerical environment.
                    subprocess.run([sys.executable,'-m','src.q3.q3_s2','--project',str(p),'--stage',str(phase_dir),'--token',token,'--phase',which],cwd=p,env=env,check=True)
                    jput(done,inv(phase_dir))
                dirs.append(phase_dir)
                if which=='replay':
                    need(read(phase_dir/'replay_train.json')['status']=='PASS','REPLAY_TRAIN_NOT_PASS')
                    train='PASS';need(read(phase_dir/'replay_report.json')['REPLAY_ENDPOINT']=='PASS','REPLAY_ENDPOINT_NOT_PASS');end='PASS'
            aa,bb=map(inv,dirs);need(aa and aa==bb,'T7_BYTE_MISMATCH '+which+' '+repr(sorted(k for k in set(aa)|set(bb) if aa.get(k)!=bb.get(k))[:10]))
            log(f'Q3_S2_T7_{which.upper()}=PASS files={len(aa)}/{len(aa)}')
            if which=='replay':jput(parent/'replay_gate.json',{'run_token':token,'REPLAY_TRAIN':'PASS','REPLAY_ENDPOINT':'PASS','replay_files':aa});replay_files=aa;replay_dir=dirs[0]
            else:corrected_files=aa;corrected_dir=dirs[0]
        need(snapshot(p)==before,'PROTECTED_CHANGED_PREPUBLICATION')
        rawroot=p.parent/'Shared_Data/raw/BIDSleep_v1.0.1/extracted'
        for rel,h in sorted(raw.items()):checked(file_under(rawroot,rel),h)
        for rel in sorted(replay_files):put(out/'replay'/rel,(replay_dir/rel).read_bytes())
        put(out/'replay_report.json',(replay_dir/'replay_report.json').read_bytes())
        for rel in sorted(corrected_files):put(out/rel,(corrected_dir/rel).read_bytes())
        t7=f'{len(replay_files)+len(corrected_files)}/{len(replay_files)+len(corrected_files)}';jput(out/'t7_manifest.json',{'seeds':[1,12345],'byte_identical':True,'replay_files':replay_files,'corrected_files':corrected_files});summary=read(out/'summary.json');changed=read(out/'comparison_summary.json')['nights_TST_changed_gt1min'];status='PASS'
    except Exception as e:
        traceback.print_exc();reason=str(e);log('Q3_S2_ERROR='+reason)
        if phase_dir is not None and phase_dir.name=='replay':
            train='PASS' if (phase_dir/'replay_train.json').is_file() else 'FAIL'
            end='FAIL'
            fail=phase_dir.parent/(phase_dir.name+'_first_failure.json')
            if fail.is_file():reason=read(fail)['reason']
        if before is not None:
            try:
                faildoc={'REPLAY_TRAIN':train,'REPLAY_ENDPOINT':end,'reason':reason,'corrected_training_authorized':bool(phase_dir is not None and phase_dir.name=='corrected')}
                jput(out/'failures'/(hashlib.sha256(jb(faildoc)).hexdigest()+'.json'),faildoc)
            except Exception as ex:log('Q3_S2_FAILURE_REPORT_ERROR='+str(ex))
    finally:
        if before is not None:
            try:
                after=snapshot(p);same=sum(after.get(k)==v for k,v in before.items());prot=f'{same}/{len(before)}';need(after==before,'PROTECTED_POST_MISMATCH');jput(out/'protected_after.json',after);log('Q3_PROTECTED_POST=PASS files='+prot)
                if raw is not None:
                    for rel,h in sorted(raw.items()):checked(file_under(p.parent/'Shared_Data/raw/BIDSleep_v1.0.1/extracted',rel),h)
                    log('Q3_RAW_POST=PASS files='+str(len(raw)))
            except Exception as e:log('Q3_S2_POST_ERROR='+str(e));status='FAIL'
        if summary is None: n='NA/NA';d='NA[NA;NA]';w=e=b='NA'
        else:
            n=f'{summary["main_people"]}/{summary["main_nights"]}';q={x['endpoint']:x for x in summary['primary']};x=q['DELTA3'];d=f'{x["value_min"]}[{x["ci_lower_min"]};{x["ci_upper_min"]}]';w=q['MAE_W3']['value_min'];e=q['MAE_E3']['value_min'];b=summary['bias_w3']
        log('DOWNLOAD=NONE EXTERNAL_MODELS=NONE SCOPE=Q3_S2_ONLY PRIMARY_MODEL=M2')
        log(f'Q3_S2={status} REPLAY_TRAIN={train} REPLAY_ENDPOINT={end} N={n} M2_DELTA3={d} (OLD=-7.44) M2_MAE_W3={w} M2_MAE_E3={e} BIAS_W3={b} NIGHTS_TST_CHANGED={changed} T7={t7} PROTECTED={prot}')
    return 0 if status=='PASS' else 40


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--bundle',type=Path);ap.add_argument('--stage',type=Path);ap.add_argument('--token');ap.add_argument('--phase',choices=['replay','corrected']);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();p=a.project.resolve()
    if a.self_test:s1.apis(p);synthetic();return 0
    if a.stage:
        try:phase(p,a.stage.resolve(),a.token,a.phase);return 0
        except Exception as e:
            traceback.print_exc();log('Q3_S2_FIRST_FAILURE='+str(e));jput(a.stage.parent/(a.stage.name+'_first_failure.json'),{'phase':a.phase,'reason':str(e)});return 40
    need(a.bundle is not None,'MISSING_BUNDLE');return execute(p,a.bundle.resolve())
if __name__=='__main__':sys.exit(main())
