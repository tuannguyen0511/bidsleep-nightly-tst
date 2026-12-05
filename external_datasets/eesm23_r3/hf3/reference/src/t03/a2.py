"""T03-A2 controlled correction: LMM ICC, reporting labels, declared exploratory EX1/EX2.
Never opens any sealed parquet or recomputes accepted primary/sensitivity/external results.
"""
from __future__ import annotations
import argparse, collections, csv, datetime as dt, hashlib, io, json, os, re, sys, traceback, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from . import inputs as i3
from . import statistics as s3

TASK='NCHU_5090_A02-T03-A2'
METHODS=('lbfgs','powell','nm','bfgs')
ICCS=('watch_error','EEG_TST')
OLD='outputs/T03/'
CORRECTED=('endpoints_primary.csv','sensitivity.csv','endpoints_secondary.csv')
NEW=('icc_check_anova.csv','exploratory_A1.csv','lmm_fit_diagnostics.csv')
ANALYSIS_VERSION='T03-A2-v1.0.0'


def require(condition, why):
    if not condition:raise i3.Blocked('T03_A2_'+why)


def csv_bytes(rows,fields):
    f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=fields,lineterminator='\n',extrasaction='raise')
    w.writeheader()
    for row in rows:w.writerow(row)
    return f.getvalue().encode('utf-8')


def read_csv_bytes(blob):
    x=io.StringIO(blob.decode('utf-8-sig'),newline='')
    reader=csv.DictReader(x)
    require(bool(reader.fieldnames),'CSV_NO_HEADER')
    return list(reader),list(reader.fieldnames)


def stable_float(x):
    return float(x)


def num_equal(before,after,except_endpoints=()):
    """Every existing numeric field of every unaffected row must be identical."""
    require(len(before)==len(after),'ROW_COUNT_CHANGED')
    for x,y in zip(before,after):
        require(x['endpoint']==y['endpoint'],'ROW_ENDPOINT_CHANGED')
        if x['endpoint'] in except_endpoints:continue
        for field in ('value','n','ci_low','ci_high'):
            old=x.get(field,'');new=y.get(field,'')
            if old=='':require(new=='','UNCHANGED_NUMERIC_CHANGED_'+field)
            else:
                try:
                    a=float(old);b=float(new)
                except ValueError:
                    require(old==new,'UNCHANGED_TEXT_VALUE_CHANGED')
                else:
                    require(a==b,'UNCHANGED_NUMERIC_CHANGED_'+field)


def first3_group_arrays(person):
    require(len(person)==41,'MAIN_NOT_41')
    w=np.asarray([float(r['W3'])-float(r['Ref']) for r in person],dtype=float)
    e=np.asarray([float(r['E3'])-float(r['Ref']) for r in person],dtype=float)
    require(np.isfinite(w).all() and np.isfinite(e).all(),'NONFINITE_EX1_INPUT')
    return w,e


def ex1_stats(w,e):
    w=np.asarray(w,dtype=float);e=np.asarray(e,dtype=float)
    require(len(w)>=2 and len(w)==len(e),'EX1_SIZE_INVALID')
    return {'d_W_mean':float(np.mean(w)),'d_W_SD':float(np.std(w,ddof=1)),
            'd_W_MAE':float(np.mean(abs(w))),'d_E_mean':float(np.mean(e)),
            'd_E_SD':float(np.std(e,ddof=1)),'d_E_MAE':float(np.mean(abs(e))),
            'DELTA3_centered':float(np.mean(abs(w-np.mean(w)))-np.mean(abs(e-np.mean(e)))),
            'DELTA3_SD':float(np.std(w,ddof=1)-np.std(e,ddof=1))}


def ex1_bootstrap(w,e,n=2000,seed=20261121):
    rng=np.random.default_rng(seed);draws=collections.defaultdict(list)
    for _ in range(n):
        ids=rng.integers(0,len(w),size=len(w));z=ex1_stats(w[ids],e[ids])
        for k,v in z.items():draws[k].append(v)
    return draws


def anova_icc_oneway(df):
    require(set(['participant_id','y'])<=set(df),'ANOVA_COLUMNS_MISSING')
    data=df[['participant_id','y']].copy();data['y']=pd.to_numeric(data['y'])
    require(data['participant_id'].notna().all() and np.isfinite(data['y'].values).all(),'ANOVA_DATA_INVALID')
    agg=data.groupby('participant_id',sort=True)['y']
    n=agg.size().to_numpy(dtype=float);mean=agg.mean().to_numpy(dtype=float)
    groups=len(n);N=len(data)
    require(groups>=2 and N>groups and (n>=2).all(),'ANOVA_GROUP_SIZE_INVALID')
    grand=float(np.average(mean,weights=n))
    ssb=float(np.sum(n*(mean-grand)**2))
    means=agg.transform('mean').to_numpy(dtype=float)
    ssw=float(np.square(data['y'].to_numpy(dtype=float)-means).sum())
    msb=ssb/(groups-1);msw=ssw/(N-groups)
    n0=(N-float(np.sum(n*n))/N)/(groups-1)
    den=msb+(n0-1)*msw
    require(n0>0 and den>0,'ANOVA_DEGENERATE')
    return {'icc_anova':float((msb-msw)/den),'msb':msb,'msw':msw,
            'n0':n0,'n_participants':groups,'n_nights':N,'ssb':ssb,'ssw':ssw}


def fit_lmm(df,formula='y ~ 1'):
    """Fit ALL four REML optimizers; select maximum finite REML llf among valid fits.

    ANOVA is a downstream independent gate, NEVER an optimizer selection criterion.
    Invalid candidates retain diagnostic metadata but never determine the result.
    """
    import statsmodels.formula.api as smf
    require(set(['participant_id','y'])<=set(df),'LMM_COLUMNS_MISSING')
    require(not df['participant_id'].isna().any() and not df['y'].isna().any(), 'LMM_NULL_DATA')
    require(df['participant_id'].nunique()>=2 and df.shape[0]>=4,'LMM_INSUFFICIENT')
    require(np.isfinite(pd.to_numeric(df['y']).values).all(),'LMM_NONFINITE')
    attempts=[];all_warn=collections.Counter();accepted=[]
    for ordinal,meth in enumerate(METHODS):
        converged=False;llf=None;llf_observed='';vg=None;vr=None;icc=None;reason='';err=''
        rank_coef=None;rank_se=None;fit=None
        with warnings.catch_warnings(record=True) as collection:
            warnings.simplefilter('always')
            try:
                model=smf.mixedlm(formula,data=df,groups=df['participant_id'],re_formula='1')
                fit=model.fit(reml=True,method=meth,disp=False,maxiter=2000)
                converged=bool(fit.converged)
                def finite_or_none(v):
                    v=float(v)
                    return v if np.isfinite(v) else None
                llf_observed=repr(float(fit.llf))
                llf=finite_or_none(fit.llf)
                vg=finite_or_none(fit.cov_re.iloc[0,0])
                vr=finite_or_none(fit.scale)
                if 'rank' in formula:
                    rank_coef=finite_or_none(fit.params.get('rank',float('nan')))
                    rank_se=finite_or_none(fit.bse.get('rank',float('nan')))
            except Exception as exc:
                err=type(exc).__name__
            warncounts=collections.Counter(type(x.message).__name__ for x in collection)
            all_warn.update(warncounts)
        if err:reason='EXCEPTION_'+err
        elif not converged:reason='NOT_CONVERGED'
        elif llf is None:reason='NONFINITE_REML_LLF'
        elif vg is None or vg<0:reason='INVALID_VARIANCE_PERSON'
        elif vr is None or vr<=0:reason='INVALID_VARIANCE_RESIDUAL'
        else:
            icc=vg/(vg+vr)
            if not np.isfinite(icc):reason='NONFINITE_ICC'
        valid=(reason=='')
        candidate={'method':meth,'converged':converged,'accepted':valid,
                   'valid':valid,'llf':llf,'llf_observed':llf_observed,'variance_person':vg,
                   'variance_residual':vr,'icc':icc,'exclusion_reason':reason,
                   'warning_counts':dict(sorted(warncounts.items())),
                   'exception_type':err,'rank_coef':rank_coef,'rank_se':rank_se}
        attempts.append(candidate)
        if valid: accepted.append((llf,-ordinal,candidate))
    if accepted:
        # Explicit deterministic tie: fixed method order in METHODS, not an ANOVA-based choice.
        _,_,winner=max(accepted,key=lambda item:(item[0],item[1]))
        iccs=[v[2]['icc'] for v in accepted]
        return {'icc_lmm':winner['icc'],
                'variance_person':winner['variance_person'],
                'variance_residual':winner['variance_residual'],
                'llf':winner['llf'],'converged':True,'method':winner['method'],
                'attempts':attempts,'valid_method_count':len(accepted),
                'max_valid_icc_difference':max(iccs)-min(iccs),
                'warning_counts':dict(sorted(all_warn.items())),
                'rank_coef':winner['rank_coef'],'rank_se':winner['rank_se']}
    return {'icc_lmm':None,'variance_person':None,'variance_residual':None,'llf':None,
            'converged':False,'method':'NONE','attempts':attempts,'valid_method_count':0,
            'max_valid_icc_difference':None,'warning_counts':dict(sorted(all_warn.items())),
            'rank_coef':None,'rank_se':None}


def group_data(night_rows,kind):
    require(len(night_rows)==237,'ALL_ELIGIBLE_NIGHTS_NOT_237')
    require(len({r['participant_id'] for r in night_rows})==47,'ALL_ELIGIBLE_PARTICIPANTS_NOT_47')
    require(all(r['model']=='M2' and r['window_type']=='watch_primary' and r['label_source']=='expert_label'
                for r in night_rows),'LMM_SOURCE_NOT_M2_WATCH_EXPERT')
    entries=[]
    by=collections.defaultdict(list)
    for r in night_rows:
        pid=str(r['participant_id']);night=int(r['night_index'])
        require(night>0,'NONPOSITIVE_NIGHT_INDEX')
        by[pid].append(r)
    for pid,nights in sorted(by.items()):
        require(len(nights)>=2,'PERSON_FEWER_THAN_2_NIGHTS')
        require(len({int(r['night_index']) for r in nights})==len(nights),'DUPLICATE_NIGHT_INDEX')
        for rank,r in enumerate(sorted(nights,key=lambda x:int(x['night_index'])),1):
            value=float(r['error_min'] if kind=='watch_error' else r['TST_EEG_min'])
            require(np.isfinite(value),'LMM_NONFINITE_MINUTES')
            entries.append({'participant_id':pid,'y':value,'rank':rank})
    return pd.DataFrame(entries)


def bootstrap_token(df,kind,n,seed):
    group={str(k):[float(v) for v in sub['y']] for k,sub in df.groupby('participant_id',sort=True)}
    payload=json.dumps({'kind':kind,'groups':group,'seed':seed,'replicates':n,'version':ANALYSIS_VERSION,
                        'fit_methods':METHODS,'statsmodels':__import__('statsmodels').__version__},
                       sort_keys=True,separators=(',',':'))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest(),group


def write_atomic(path,data,expected_old=None):
    path=Path(path)
    require(not path.is_symlink(),'OUTPUT_SYMLINK_'+path.name)
    if path.exists():
        current=i3.sha(path)
        if current==hashlib.sha256(data).hexdigest():return current
        require(expected_old is not None and current==expected_old,'OUTPUT_CONFLICT_'+path.name)
    else:
        require(expected_old is None,'OUTPUT_MISSING_'+path.name)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.t03a2_pending')
    require(not tmp.exists(),'UNVERIFIED_PENDING_'+path.name)
    with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
    return i3.sha(path)


def checkpoint_rows(path,token,records):
    blob=(json.dumps({'input_sha256':token,'records':records},sort_keys=True,ensure_ascii=False,
                     separators=(',',':'),allow_nan=False)+'\n').encode('utf-8')
    # Validated checkpoints are replaceable after reproducing the prefix.
    path=Path(path)
    if path.exists():
        orig=json.loads(path.read_text(encoding='utf-8'))
        require(orig['input_sha256']==token and orig['records']==records[:len(orig['records'])],
                'BOOTSTRAP_CHECKPOINT_COLLISION')
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.t03a2_pending')
    require(not tmp.exists(),'BOOTSTRAP_PENDING_CONFLICT')
    with tmp.open('xb') as f:f.write(blob);f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)


def boot_lmm(df,kind,checkpoint,n=2000,seed=20261121,progress=None):
    token,groups=bootstrap_token(df,kind,n,seed)
    pids=sorted(groups);stored=[];path=Path(checkpoint)
    if path.exists():
        payload=json.loads(path.read_text(encoding='utf-8'))
        require(payload.get('input_sha256')==token,'BOOTSTRAP_INPUT_MISMATCH_'+kind)
        stored=payload['records']
        require(len(stored)<=n and all(r.get('draw')==j+1 for j,r in enumerate(stored)),
                'BOOTSTRAP_CHECKPOINT_INVALID_'+kind)
    rng=np.random.default_rng(seed);out=[]
    for j in range(n):
        ids=rng.integers(0,len(pids),size=len(pids))
        if j<len(stored):
            out.append(stored[j]);continue
        sampled=[(f'bootstrap_{i:03d}',groups[pids[int(z)]]) for i,z in enumerate(ids)]
        dat=pd.DataFrame([{'participant_id':pid,'y':x} for pid,values in sampled for x in values])
        fit=fit_lmm(dat)
        row={'draw':j+1,'converged':bool(fit['converged']),'method':fit['method'],
             'icc':fit['icc_lmm'],'variance_person':fit['variance_person'],
             'variance_residual':fit['variance_residual'],'llf':fit['llf'],
             'valid_method_count':fit['valid_method_count'],
             'max_valid_icc_difference':fit['max_valid_icc_difference'],
             'warnings':fit['warning_counts'],'attempts':fit['attempts']}
        out.append(row)
        if (j+1)%25==0 or j+1==n:checkpoint_rows(path,token,out)
        if progress is not None and ((j+1)%100==0 or j+1==n):progress(j+1,n)
    valid=[float(r['icc']) for r in out if r['converged'] and r['icc'] is not None]
    require(len(valid)>=int(np.ceil(.95*n)),'BOOTSTRAP_VALID_BELOW_95_PERCENT_'+kind)
    require(len(valid)>=2,'BOOTSTRAP_TOO_FEW_CONVERGED_'+kind)
    return out,(float(np.percentile(valid,2.5)),float(np.percentile(valid,97.5)))


def correction_primary(rows):
    updated=[]
    for r in rows:
        x=dict(r)
        if x['endpoint'] in ('MAE_W3','MAE_E3'):
            for col in r:
                if col.startswith('ci_vs_'):x[col]='NA'
        updated.append(x)
    require({r['endpoint'] for r in rows}=={'DELTA3','MAE_W3','MAE_E3'},'PRIMARY_METRIC_SET_INVALID')
    for old,new in zip(rows,updated):
        require(all(v==new[k] for k,v in old.items() if not k.startswith('ci_vs_')),'PRIMARY_VALUE_CHANGED')
    return updated


def correction_sensitivity(rows):
    updated=[]
    for r in rows:
        x=dict(r)
        if x['endpoint'] in ('MAE_W3','MAE_E3'):
            for col in r:
                if col.startswith('ci_vs_'):x[col]='NA'
        updated.append(x)
    for old,new in zip(rows,updated):
        require(all(v==new[k] for k,v in old.items() if not k.startswith('ci_vs_')),
                'SENSITIVITY_VALUE_CHANGED')
    return updated


def correction_secondary(rows,estimates,cis,people_rows,night_rows):
    n_main=sum(int(p['n_eligible_nights']) for p in people_rows)
    require(n_main==221 and len(people_rows)==41,'MAIN_41_NIGHT_COUNT_MISMATCH')
    group_nights={}
    for r in people_rows:
        x='SE_GE_85pct' if float(r['SE_first3'])>=.85 else 'SE_LT_85pct'
        group_nights.setdefault(x,[]).append(r)
    patched=[];targets=set()
    for original in rows:
        r=dict(original);key=r['endpoint']
        group=r.get('cohort','')
        if key=='EXPLORATORY_DELTA3':
            require(group in ('SE_GE_85pct','SE_LT_85pct'),'SECONDARY_EXPLORATORY_GROUP_UNEXPECTED')
            r['subgroup']=group;r['cohort']='MAIN_41'
            r['n_participants']=str(len(group_nights.get(group,[])))
            r['n_nights']=str(sum(int(p['n_eligible_nights']) for p in group_nights.get(group,[])))
        else:
            main=(key in ('MAE_W1','MAE_W3_over_MAE_W1','INV_SQRT3','person_level_W3_minus_Ref') or
                  key.startswith('BA_'))
            r['cohort']='MAIN_41' if main else 'ALL_ELIGIBLE_47'
            r['n_participants']=str(41 if main else 47)
            r['n_nights']=str(n_main if main else len(night_rows))
            r['subgroup']=''
        if key=='Song':
            r['value']='NOT_RUN: không chạy được, không có adapter đã kiểm'
        for kind in ICCS:
            if key in (f'ICC_{kind}',f'LMM_person_variance_{kind}',f'LMM_residual_variance_{kind}'):
                targets.add(key);est=estimates[kind]
                value=(est['icc_lmm'] if key==f'ICC_{kind}' else
                       est['variance_person'] if key==f'LMM_person_variance_{kind}' else
                       est['variance_residual'])
                r['value']=repr(value)
                if key==f'ICC_{kind}':
                    r['ci_low']=repr(cis[kind][0]);r['ci_high']=repr(cis[kind][1])
        patched.append(r)
    expected={f'{name}_{kind}' for kind in ICCS for name in ('ICC','LMM_person_variance','LMM_residual_variance')}
    require(targets==expected,'SECONDARY_LMM_ROWS_MISSING')
    num_equal(rows,patched,except_endpoints=targets|{'Song'})
    for before,after in zip(rows,patched):
        if before['endpoint']=='Song':
            require(all(before.get(k,'')==after.get(k,'') for k in ('n','ci_low','ci_high')),
                    'SONG_NUMERIC_FIELDS_CHANGED')
    require(all(r['cohort'] in ('MAIN_41','ALL_ELIGIBLE_47') for r in patched),'COHORT_LABEL_MISSING')
    return patched


def deterministic_json(obj):return json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False,indent=2)+'\n'


def verified_originals(project):
    """Verify accepted T03 result registry; it remains historical and is never rewritten."""
    base=project/'outputs/T03';old_manifest=base/'output_sha256_manifest.csv'
    require(old_manifest.exists() and not old_manifest.is_symlink(),'ORIGINAL_MANIFEST_MISSING')
    oldrows=i3.rows(old_manifest);hashes={r['file']:r['sha256'] for r in oldrows}
    require(len(hashes)==len(oldrows) and len(hashes)>=15,'ORIGINAL_HASH_MANIFEST_INVALID')
    for rel,want in hashes.items():
        require('sealed_superseded_A5' not in rel,'SUPERSEDED_REFERENCED')
        require(not rel.startswith('/') and '..' not in Path(rel).parts,'UNSAFE_ORIGINAL_MANIFEST_PATH')
        if rel in (OLD+n for n in CORRECTED):continue  # archived versions checked in execute
        i3.require_sha(project/rel,want,'T03_ORIGINAL_'+rel)
    for name in CORRECTED:require(OLD+name in hashes,'ORIGINAL_CHANGED_FILE_MISSING_'+name)
    return hashes


def validate_project(project,allow_amended=False):
    project=Path(project)
    for rel,digest in i3.LOCKS.items():i3.require_sha(project/rel,digest,rel)
    unseal=project/'logs/T03_UNSEAL_EVENT.log'
    require(unseal.is_file() and not unseal.is_symlink(),'UNSEAL_EVENT_ABSENT')
    data=json.loads(unseal.read_text(encoding='utf-8'))
    require(data.get('task')=='NCHU_5090_A02-T03' and len(data.get('files',[]))==42,
            'UNSEAL_EVENT_CONFLICT')
    review=project/'reports/DIRECTOR_REVIEW_T03_2026-11-22.md'
    require(review.is_file() and not review.is_symlink(),'DIRECTOR_REVIEW_T03_MISSING')
    review_text=review.read_text(encoding='utf-8').upper()
    require('ACCEPTED' in review_text and 'T03: REJECTED' not in review_text,
            'DIRECTOR_T03_NOT_ACCEPTED')
    # Hash all 42 active sealed files and verify their sidecar metadata without decoding Parquet.
    t03cfg=json.loads((project/'configs/t03_config.json').read_text(encoding='utf-8'))
    manifests,sealed_evidence=i3.preflight(project,t03cfg)
    require(len(sealed_evidence)==42,'ACTIVE_SEALED_COUNT_NOT_42')
    print('T03_A2_LOCKED_SEALED_HASHES=PASS files=42',flush=True)
    require((project/'reports/NCHU_5090_A02-T03_EXECUTOR_REPORT.md').is_file(),
            'T03_EXECUTOR_REPORT_MISSING')
    originals=verified_originals(project)
    base=project/'outputs/T03';backups=base/'archive_pre_A1'
    for name in CORRECTED:
        rel=OLD+name;existing=base/name;archive=backups/name
        if archive.exists():i3.require_sha(archive,originals[rel],'ARCHIVE_'+name)
        else:i3.require_sha(existing,originals[rel],'ORIGINAL_'+name)
        if existing.exists():
            require(existing.is_file() and not existing.is_symlink(),'UNSAFE_CORRECTED_'+name)
            if not archive.exists():i3.require_sha(existing,originals[rel],'CURRENT_'+name)
        else:require(False,'CORRECTED_MISSING_'+name)
    return originals


def read_original(project,name,originals):
    base=project/'outputs/T03';path=base/'archive_pre_A1'/name
    if not path.is_file():path=base/name
    i3.require_sha(path,originals[OLD+name],name)
    return read_csv_bytes(path.read_bytes())


def build_exploratory(persons,nights,trend,boot_n,seed):
    w,e=first3_group_arrays(persons);ex=ex1_stats(w,e);draws=ex1_bootstrap(w,e,boot_n,seed)
    records=[]
    for name,value in ex.items():
        ci=(np.percentile(draws[name],[2.5,97.5]) if name in ('DELTA3_centered','DELTA3_SD') else (None,None))
        records.append({'analysis':'EXPLORATORY_EX1','metric':name,'rank':'','n_participants':41,'n_nights':221,
                        'value':value,'ci_low':ci[0] if ci[0] is not None else '',
                        'ci_high':ci[1] if ci[1] is not None else '',
                        'unit':'min' if 'SD' not in name else 'min'})
    coef=trend['rank_coef'];se=trend['rank_se']
    require(coef is not None and se is not None and np.isfinite([coef,se]).all() and se>=0,
            'TREND_WALD_INVALID')
    records.append({'analysis':'EXPLORATORY_EX2','metric':'EEG_TST_rank_slope','rank':'',
                    'n_participants':47,'n_nights':237,'value':coef,
                    'ci_low':coef-1.959963984540054*se,'ci_high':coef+1.959963984540054*se,'unit':'min/night'})
    by=collections.defaultdict(list)
    pid=collections.defaultdict(list)
    for n in nights:pid[str(n['participant_id'])].append(n)
    for name,records_person in pid.items():
        for rank,r in enumerate(sorted(records_person,key=lambda x:int(x['night_index'])),1):
            require(1<=rank<=7,'EX2_RANK_OUTSIDE_1_TO_7')
            by[rank].append(r)
    for rank,rr in sorted(by.items()):
        for metric,col in [('mean_EEG_TST','TST_EEG_min'),('mean_watch_TST','TST_watch_min'),
                           ('mean_watch_error','error_min')]:
            records.append({'analysis':'EXPLORATORY_EX2','metric':metric,'rank':rank,
                            'n_participants':len({r['participant_id'] for r in rr}),
                            'n_nights':len(rr),'value':float(np.mean([float(r[col]) for r in rr])),
                            'ci_low':'','ci_high':'','unit':'min'})
    return records


def fit_diagnostic_rows(kind,stage,draw,fit,n_people,n_nights,anova=None):
    """One row per attempted (endpoint, stage, draw, optimizer)."""
    result=[]
    for attempt in fit.get('attempts',[]):
        result.append({'endpoint':kind,'stage':stage,'bootstrap_draw':draw if draw is not None else '',
            'method':attempt['method'],'converged':int(attempt['converged']),
            'reml_llf':attempt.get('llf_observed',''),
            'variance_person':attempt.get('variance_person') if attempt.get('variance_person') is not None else '',
            'variance_residual':attempt.get('variance_residual') if attempt.get('variance_residual') is not None else '',
            'icc':attempt.get('icc') if attempt.get('icc') is not None else '',
            'valid':int(attempt.get('valid',False)),
            'exclusion_reason':attempt.get('exclusion_reason',''),
            'warning_counts_json':json.dumps(attempt.get('warning_counts',{}),sort_keys=True,separators=(',',':')),
            'exception_type':attempt.get('exception_type',''),
            'selected':int(fit.get('converged',False) and attempt['method']==fit['method']),
            'n_participants':n_people,'n_nights':n_nights,
            'icc_anova':anova['icc_anova'] if anova is not None else '',
            'valid_method_count':fit.get('valid_method_count',''),
            'max_valid_icc_difference':fit.get('max_valid_icc_difference','') if fit.get('max_valid_icc_difference') is not None else ''})
    return result


def lmm_gate_handoff(project,kind,fit,anova,reason):
    path=Path(project)/'reports/NCHU_5090_A02-T03-A2_DIRECTOR_HANDOFF.md'
    info=['DIRECTOR HANDOFF | NCHU_5090_A02-T03-A2 | LMM / ANOVA GATE',
          'STATUS: TASK_BLOCKED', 'ERROR: '+reason, 'ENDPOINT: '+kind,
          'N_PARTICIPANTS: 47', 'N_NIGHTS: 237',
          'FROZEN_T03_OUTPUTS: NOT_MODIFIED_BY_A1',
          'FIT_DIAGNOSTICS_JSON: '+deterministic_json(fit).strip(),
          'ANOVA_JSON: '+deterministic_json(anova).strip(),
          'NEXT_ACTION: Director decision required; do not alter approved optimizer or ICC tolerance', '']
    blob='\n'.join(info).encode('utf-8')
    write_atomic(path,blob)
    print('T03_A2_DIRECTOR_HANDOFF_REPORT='+str(path),flush=True)
    raise i3.Blocked('T03_A2_'+reason)


def result_manifest(project,originals,output_hashes):
    entries={rel:h for rel,h in originals.items()}
    entries.update(output_hashes)
    return [{'file':k,'sha256':v} for k,v in sorted(entries.items())]


def execute(project,package):
    project=Path(project).resolve();package=Path(package).resolve()
    cf=(package/'configs/t03_a2_config.json');cfg=json.loads(cf.read_text(encoding='utf8'))
    require(cfg['task_id']==TASK and cfg['seed_bootstrap']==20261121 and cfg['bootstrap_replicates']==2000
            and cfg['methods']==list(METHODS) and cfg['protocol_sha256']==i3.LOCKS['plan/PROTOCOL_A02_v1.3.md'],
            'PACKAGE_CONFIG_NOT_LOCKED')
    originals=validate_project(project)
    base=project/'outputs/T03'
    # Verify snapshots of accepted numerical outputs, without sealed file reads.
    orig_data={name:read_original(project,name,originals) for name in CORRECTED}
    primary,pri_cols=orig_data['endpoints_primary.csv']
    sensitivity,sen_cols=orig_data['sensitivity.csv']
    secondary,sec_cols=orig_data['endpoints_secondary.csv']
    night=i3.rows(base/'per_night_errors.csv');people=i3.rows(base/'per_person_errors.csv')
    require(len(night)==237 and len(people)==41,'COHORT_COUNTS_CHANGED')
    counts=collections.Counter(r['participant_id'] for r in night)
    require(len(counts)==47 and sum(z for z in counts.values() if z>=4)==221,'COHORT_NIGHT_COUNT_CHANGED')
    require({p['participant_id'] for p in people}=={p for p,n in counts.items() if n>=4},'MAIN_PERSON_SET_CHANGED')
    estimates={};cis={};anova_results={};diagnostics=[];boot_summaries={}
    for kind in ICCS:
        df=group_data(night,kind);an=anova_icc_oneway(df)
        fit=fit_lmm(df)
        if not fit['converged']:
            lmm_gate_handoff(project,kind,fit,an,'LMM_NOT_CONVERGED_'+kind)
        diff=abs(fit['icc_lmm']-an['icc_anova'])
        print(f'T03_A2_LMM={kind} method={fit["method"]} ICC_LMM={fit["icc_lmm"]:.8f} ICC_ANOVA={an["icc_anova"]:.8f} difference={diff:.8f} valid_methods={fit["valid_method_count"]} valid_icc_spread={fit["max_valid_icc_difference"]:.8f}',flush=True)
        if diff>.10:
            lmm_gate_handoff(project,kind,fit,an,'LMM_ANOVA_DIFFERENCE_EXCEEDS_0_10_'+kind)
        estimates[kind]=fit;anova_results[kind]=an
        diagnostics.extend(fit_diagnostic_rows(kind,'MAIN',None,fit,an['n_participants'],an['n_nights'],an))
        cp_path=base/'checkpoints'/f't03_a2_icc_{kind}_2000.json'
        try:
            bootstrap,ci=boot_lmm(df,kind,cp_path,
                    cfg['bootstrap_replicates'],cfg['seed_bootstrap'],
                    progress=lambda done,total:print(f'T03_A2_LMM_BOOTSTRAP {kind} {done}/{total}',flush=True))
        except i3.Blocked as exc:
            if 'BOOTSTRAP_VALID_BELOW_95_PERCENT' in str(exc) and cp_path.exists():
                cp_records=json.loads(cp_path.read_text(encoding='utf-8'))['records']
                extra={**fit,'bootstrap_total':len(cp_records),
                       'bootstrap_valid':sum(bool(r.get('converged')) for r in cp_records),
                       'bootstrap_invalid':sum(not bool(r.get('converged')) for r in cp_records)}
                lmm_gate_handoff(project,kind,extra,an,'BOOTSTRAP_VALID_BELOW_95_PERCENT_'+kind)
            raise
        cis[kind]=ci;failed=sum(not r['converged'] for r in bootstrap)
        used=len(bootstrap)-failed
        warn=collections.Counter()
        for entry in bootstrap:
            warn.update(entry['warnings'])
            diagnostics.extend(fit_diagnostic_rows(kind,'BOOTSTRAP',entry['draw'],
                {'converged':entry['converged'],'method':entry['method'],
                 'icc_lmm':entry['icc'],'variance_person':entry['variance_person'],
                 'variance_residual':entry['variance_residual'],'warning_counts':entry['warnings'],
                 'valid_method_count':entry.get('valid_method_count',0),
                 'max_valid_icc_difference':entry.get('max_valid_icc_difference'),
                 'attempts':entry['attempts']},47,237))
        warn.update(fit['warning_counts'])
        methods_chosen=collections.Counter(r['method'] for r in bootstrap if r['converged'])
        inf_lbfgs=sum(any(a['method']=='lbfgs' and a['exclusion_reason']=='NONFINITE_REML_LLF'
                           for a in r['attempts']) for r in bootstrap)
        boot_summaries[kind]={'bootstrap_total':len(bootstrap),'bootstrap_valid':used,
                              'bootstrap_not_converged':failed,'ci_lower':ci[0],'ci_upper':ci[1],
                              'valid_fraction':used/len(bootstrap),
                              'selected_method_counts':dict(sorted(methods_chosen.items())),
                              'lbfgs_nonfinite_llf_rejections':inf_lbfgs,
                              'warnings_by_class':dict(sorted(warn.items()))}
        print(f'T03_A2_LMM_BOOTSTRAP_COMPLETE {kind} valid={used} invalid={failed} lbfgs_llf_nonfinite={inf_lbfgs} selected={dict(sorted(methods_chosen.items()))} warnings={dict(sorted(warn.items()))}',flush=True)
    df_trend=group_data(night,'EEG_TST');trend=fit_lmm(df_trend,formula='y ~ 1 + rank')
    require(trend['converged'],'EX2_TREND_LMM_NOT_CONVERGED')
    diagnostics.extend(fit_diagnostic_rows('EEG_TST_rank','EXPLORATORY_EX2',None,trend,47,237))
    corr_primary=correction_primary(primary);corr_sens=correction_sensitivity(sensitivity)
    corr_sec=correction_secondary(secondary,estimates,cis,people,night)
    exploration=build_exploratory(people,night,trend,cfg['bootstrap_replicates'],cfg['seed_bootstrap'])
    anova_rows=[]
    for kind in ICCS:
        a=anova_results[kind];f=estimates[kind]
        anova_rows.append({'endpoint':kind,'cohort':'ALL_ELIGIBLE_47',**a,'icc_lmm':f['icc_lmm'],
                           'absolute_icc_difference':abs(f['icc_lmm']-a['icc_anova']),
                           'lmm_method':f['method']})
    blobs={
      'endpoints_primary.csv':csv_bytes(corr_primary,pri_cols),
      'sensitivity.csv':csv_bytes(corr_sens,sen_cols),
      'endpoints_secondary.csv':csv_bytes(corr_sec,sec_cols+['n_participants','n_nights','subgroup']),
      'icc_check_anova.csv':csv_bytes(anova_rows,list(anova_rows[0])),
      'exploratory_A1.csv':csv_bytes(exploration,list(exploration[0])),
      'lmm_fit_diagnostics.csv':csv_bytes(diagnostics,list(diagnostics[0])),
    }
    archive=base/'archive_pre_A1';archive.mkdir(parents=True,exist_ok=True)
    for name in CORRECTED:
        original=archive/name
        if not original.exists():
            src=base/name;i3.require_sha(src,originals[OLD+name],'PRE_ARCHIVE_'+name)
            # Exact byte copy, not transformed; atomic, never overwrite an existing archive.
            data=src.read_bytes();write_atomic(original,data)
        i3.require_sha(original,originals[OLD+name],'ARCHIVED_'+name)
    print('T03_A2_ACCEPTED_ORIGINALS_ARCHIVED=PASS',flush=True)
    # No accepted table is replaced before all LMM fits, checks and new outputs are ready.
    output_hashes={}
    for name,data in blobs.items():
        output_hashes[OLD+name]=write_atomic(base/name,data,originals[OLD+name] if name in CORRECTED else None)
    # Frozen source package only new versioned source; old T03 code untouched.
    config_hash=write_atomic(project/'configs/t03_a2_config.json',cf.read_bytes())
    output_hashes['configs/t03_a2_config.json']=config_hash
    for name in ('src/t03/a2.py','tests/t03/test_a2.py'):
        output_hashes[name]=i3.sha(project/name)
    for kind in ICCS:
        cp=base/'checkpoints'/f't03_a2_icc_{kind}_2000.json'
        output_hashes[cp.relative_to(project).as_posix()]=i3.sha(cp)
    # Versioned audit of new files. Historical T03 output_sha256_manifest.csv stays immutable.
    a1_registry=[{'file':k,'sha256':v,'status':('CORRECTED' if k in (OLD+n for n in CORRECTED)
                    else 'NEW' if k in output_hashes else 'ACCEPTED_UNCHANGED')}
                 for k,v in sorted({**originals,**output_hashes}.items())]
    registry_bytes=csv_bytes(a1_registry,['file','sha256','status'])
    reg_sha=write_atomic(base/'a2_output_sha256_manifest.csv',registry_bytes)
    output_hashes[OLD+'a2_output_sha256_manifest.csv']=reg_sha
    frozen={rel:i3.require_sha(project/rel,digest,rel) for rel,digest in i3.LOCKS.items()}
    # The sole baseline old hash manifest is historical and deliberately remains unchanged.
    for rel,h in originals.items():
        if rel not in output_hashes:i3.require_sha(project/rel,h,rel)
    report_lines=[
       'EXECUTOR REPORT | NCHU_5090_A02-T03-A2','',
       'TASK: LMM ICC CORRECTION + REPORTING FIXES + EXPLORATORY EX1/EX2',
       'ANALYSIS_VERSION: '+ANALYSIS_VERSION,
       'A2_ACCEPTANCE_RULE: fit all 4 methods; converged and finite REML llf and variance_person>=0 and variance_residual>0; select maximum REML llf, fixed method order on llf tie; ANOVA only for independent gate',
       'TECHNICAL_STATUS: PASS','COMMAND_RUN: python -m src.t03.a1 run --project <project> --package <package>',
       'ENVIRONMENT: '+json.dumps({'python':sys.version.split()[0],
              'statsmodels':__import__('statsmodels').__version__,'numpy':np.__version__,'pandas':pd.__version__},sort_keys=True),
       'PROTOCOL_SHA256: '+frozen['plan/PROTOCOL_A02_v1.3.md'],
       'LOCKED_ITEMS_UNCHANGED: YES','UNSEAL_EVENT_UNCHANGED: '+i3.sha(project/'logs/T03_UNSEAL_EVENT.log'),
       'PRIMARY_ENDPOINT_NUMERICS_UNCHANGED: PASS','SENSITIVITY_NUMERICS_UNCHANGED: PASS',
       'SLEEPACCEL_UNCHANGED: PASS','PRESPECIFIED_LMM_CORRECTION: YES',
       'ROOT_CAUSE_CODE: original lbfgs converged to boundary variance_person=0 with nonfinite +inf REML llf, a numerically degenerate fit. A1 accepted it using converged and variance tests without finite likelihood.',
       'ROOT_CAUSE_CHECK: All four optimizers are evaluated independently. Finite REML likelihood is mandatory. The fit is selected by maximum REML likelihood before comparison to independent ANOVA.',
       'ICC_REML: '+deterministic_json({k:{'method':estimates[k]['method'],'ICC':estimates[k]['icc_lmm'],
                          'variance_person_min2':estimates[k]['variance_person'],
                          'variance_residual_min2':estimates[k]['variance_residual'],
                          'reml_llf':estimates[k]['llf'],
                          'valid_method_count':estimates[k]['valid_method_count'],
                          'max_valid_icc_difference':estimates[k]['max_valid_icc_difference']} for k in ICCS}).strip(),
       'ICC_ANOVA: '+deterministic_json({k:anova_results[k] for k in ICCS}).strip(),
       'BOOTSTRAP_DIAGNOSTICS: '+deterministic_json(boot_summaries).strip(),
       'EX2_TREND_METHOD: '+trend['method'],
       'EX2_TREND_VALID_METHODS: '+str(trend['valid_method_count']),
       'EX2_TREND_MAX_VALID_ICC_DIFFERENCE: '+str(trend['max_valid_icc_difference']),
       'EX2_TREND_WARNINGS: '+json.dumps(trend['warning_counts'],sort_keys=True),
       'EXPLORATORY_LABELS: EXPLORATORY_EX1 and EXPLORATORY_EX2; declared after T03 primary results on 2026-11-22',
       'ACCEPTED_PRIMARY_SENSITIVITY_SLEEPACCEL_NUMERIC_VALUES: unchanged',
       'ORIGINAL_T03_REPORT_AND_MANIFEST: historical, not rewritten; superseded by A2 report and A2 manifest',
       'NUMERICAL_EXCLUSIONS: invalid optimizer candidates with nonfinite REML llf or variance, failed convergence, or exceptions were not selected; see lmm_fit_diagnostics.csv','NEXT_ACTION: Director review of corrected ICC and exploratory outputs',
       '', '## Locked input SHA-256']
    report_lines.extend('- '+k+': '+v for k,v in sorted(frozen.items()))
    report_lines.extend(['','## Changed files, old and new SHA-256'])
    for name in CORRECTED:
        rel=OLD+name
        report_lines.append('- '+rel+': '+originals[rel]+' -> '+output_hashes[rel])
    report_lines.extend(['','## New files and output SHA-256'])
    for rel,h in sorted(output_hashes.items()):
        if rel not in (OLD+n for n in CORRECTED):report_lines.append('- '+rel+': '+h)
    report_lines.extend(['','## Original files intentionally unchanged'])
    for rel,h in sorted(originals.items()):
        if rel not in output_hashes:report_lines.append('- '+rel+': '+h)
    report_lines.append('')
    rep=project/'reports/NCHU_5090_A02-T03-A2_EXECUTOR_REPORT.md'
    payload='\n'.join(report_lines).encode('utf-8')
    report_hash=write_atomic(rep,payload)
    print('T03_A2_REPORT='+str(rep),flush=True)
    print('T03_A2_RESULT='+json.dumps({'main_people':41,'main_nights':221,'all_people':47,'all_nights':237,
            'icc':{k:{'lmm':estimates[k]['icc_lmm'],'anova':anova_results[k]['icc_anova'],
                       'ci':cis[k],'method':estimates[k]['method']} for k in ICCS},
            'report_sha256':report_hash},sort_keys=True),flush=True)
    audit(project)


def audit(project):
    project=Path(project);base=project/'outputs/T03'
    registry=base/'a2_output_sha256_manifest.csv'
    require(registry.is_file(),'A1_MANIFEST_NOT_FOUND')
    entries=i3.rows(registry)
    for row in entries:i3.require_sha(project/row['file'],row['sha256'],row['file'])
    for rel,h in i3.LOCKS.items():i3.require_sha(project/rel,h,rel)
    for rel in ('endpoints_primary.csv','sensitivity.csv'):
        rows=i3.rows(base/rel)
        require(all(row.get('ci_vs_15min')=='NA' and row.get('ci_vs_20min')=='NA' and row.get('ci_vs_30min')=='NA'
                    for row in rows if row['endpoint'] in ('MAE_W3','MAE_E3')),
                'D2_LABEL_CORRECTION_MISSING_'+rel)
    require(all(r['cohort'] in ('MAIN_41','ALL_ELIGIBLE_47') for r in i3.rows(base/'endpoints_secondary.csv')),
            'SECONDARY_COHORT_LABEL_INVALID')
    require((project/'reports/NCHU_5090_A02-T03-A2_EXECUTOR_REPORT.md').is_file(),
            'A1_REPORT_MISSING')
    print('T03_A2_T7_OUTPUT_HASH_MATCH files='+str(len(entries)),flush=True)
    print('T03_A2_LOCKS_PRESERVED=PASS',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['preflight','run','audit'])
    parser.add_argument('--project',required=True);parser.add_argument('--package')
    args=parser.parse_args()
    try:
        if args.mode=='preflight':
            originals=validate_project(Path(args.project));print('T03_A2_PREFLIGHT=PASS old_files='+str(len(originals)))
        elif args.mode=='run':
            require(args.package,'PACKAGE_ARGUMENT_MISSING')
            execute(Path(args.project),Path(args.package))
        else:audit(Path(args.project))
        return 0
    except (i3.Blocked,s3.StatisticalFailure) as exc:
        print('TASK_BLOCKED: '+str(exc),flush=True);return 30
    except Exception:
        traceback.print_exc();print('TASK_FAIL: T03_A2_UNEXPECTED_ERROR',flush=True);return 40

if __name__=='__main__':sys.exit(main())
