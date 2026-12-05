"""P2-S3: native PSG grids only; no wearable/model computation or download."""
from __future__ import annotations
import argparse,csv,datetime as dt,hashlib,io,json,math,os,sys,subprocess,tempfile,traceback,importlib
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'hf3'))
import r1_m1 as r
import s1d as a
import r1_preflight as pre
import window as w
need=r.need;sha=r.sha;once=r.once;log=r.log
SEED=20261121; NBOOT=2000; L='PRESPECIFIED_R3'; A8='PRESPECIFIED_SECONDARY_A8'
REF=HERE/'hf3/reference'
A8_FILES=('A8_M1_meta_studies.csv','A8_M1_meta_pooled.csv')
BIDS_HASHES={
 'outputs/T03/endpoints_secondary.csv':'0a2545bab1bd9200479fb8388332c321469374c8c304e48648c668720f250803',
 'outputs/T03B/variance_decomposition.csv':'2e631a4f36350287121f7443b63645d2df2308b67d525044f323a46ce8ac7851',
 'outputs/T03B/nights_curve.csv':'5080c9722180414c7057013e4c8ee0153c8fdf579584b23fa7e30acca02a2a15',
 'outputs/T03C/reference_noise.csv':'df4e7de7adedb8af1c8801182564e76b0985e7ad5c4eba998b5945799fe3b8cb'}
LOCKED_ENV={'numpy':'2.2.6','pandas':'2.2.3','scipy':'1.15.3','statsmodels':'0.14.6'}


def rows(p,delimiter=','):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f,delimiter=delimiter))

def csv_out(p,data,fields=None):
    fields=fields or sorted({k for row in data for k in row});need(bool(fields),'CSV_FIELDS_EMPTY '+str(p))
    once(p,a.csvb(data,fields))

def output(p,data):r.put(p,data)

def modules(project,verify=True):
    if verify:
        for rel in ('src/t03/a2.py','src/t03/inputs.py','src/t03/statistics.py','src/t03b/core.py'):
            need(sha(project/rel)==sha(REF/rel),'LOCKED_CODE_CHANGED '+rel)
    sys.path.insert(0,str(project));return importlib.import_module('src.t03.a2'),importlib.import_module('src.t03b.core')

def rule(project=None):
    path=REF/'t01_env.json' if project is None else project/'configs/t01_env.json'
    need(sha(path)==sha(REF/'t01_env.json'),'T01_RULE_HASH_CHANGED')
    x=r.read(path)['locked_rule'];need(x['epoch_seconds']==30 and x['reference_hours_min']==4 and x['label_valid_pct_min']==80,'T01_RULE_UNEXPECTED')
    return x

def native(labels,criteria):
    t=r.validate_native_grid(labels);y=np.asarray([y for _,y in labels],dtype=int)
    # Integer grid positions are used ONLY to count missing epochs, never to move onsets.
    nspan=int(round((float(t[-1])-float(t[0]))/30))+1
    need(nspan>=len(t),'NATIVE_GRID_DUPLICATE')
    missing=nspan-len(t);masked=int(np.sum(y<0));valid=int(np.sum(y>=0));pct=100*valid/nspan;hours=nspan*30/3600
    reasons=[]
    if hours<criteria['reference_hours_min']:reasons.append('REFERENCE_LT_4H')
    if pct<criteria['label_valid_pct_min']:reasons.append('VALID_LABELS_LT_80PCT')
    return dict(first_onset_s=float(t[0]),end_s=float(t[-1])+30,n_epochs_present=len(t),n_epochs_native_span=nspan,n_missing_epochs=missing,n_masked_present=masked,n_valid_epochs=valid,valid_pct=pct,unscored_or_missing_pct=100-pct,reference_hours=hours,TST_min=float(np.sum(y==1)*.5),eligible=not reasons,reason=';'.join(reasons) if reasons else 'NONE')

def raw_registry(project):
    out=project/'outputs/P2'; raw=project.parent/'Shared_Data/raw/EESM19_ds005185'; mf=out/'eesm19_download_manifest.json'; registry=r.read(mf)
    need(isinstance(registry,list) and len(registry)>0,'RAW_MANIFEST_EMPTY')
    by={x['path']:x for x in registry};need(len(by)==len(registry),'RAW_MANIFEST_DUPLICATE')
    manifest=raw/'SHA256_MANIFEST.txt';need(manifest.read_bytes()==''.join(f'{x["sha256"]}  {x["path"]}\n' for x in registry).encode(),'RAW_MANIFEST_CHANGED')
    hashes={mf:sha(mf),manifest:sha(manifest)}
    def verify(rel):
        need(rel in by,'UNREGISTERED_SCORING_FILE '+rel);p=pre.safe(raw,rel);x=by[rel];need(p.stat().st_size==x['size'] and sha(p)==x['sha256'],'RAW_HASH_MISMATCH '+rel);hashes[p]=x['sha256'];return p
    pp=verify('participants.tsv'); subjects=sorted(x['participant_id'].removeprefix('sub-') for x in rows(pp,'\t'));need(len(subjects)==20 and len(set(subjects))==20,'PARTICIPANT_COUNT')
    audit=out/'eesm19_audit_v4.csv'; aj=out/'eesm19_audit_v4.json';need(sha(audit)==pre.V4CSV and sha(aj)==pre.V4JSON,'AUDIT_V4_CHANGED');hashes.update({audit:pre.V4CSV,aj:pre.V4JSON})
    ar=rows(audit); keys={(x['subject'],x['session']):x for x in ar};need(len(ar)==len(keys)==80 and set(keys)=={(s,f'{j:03d}') for s in subjects for j in range(1,5)},'AUDIT_V4_GEOMETRY')
    for (s,j),row in sorted(keys.items()):
        for n in (1,2):
            rel=row[f'scorer{n}_files']
            if not rel:continue
            need(';' not in rel and a.key(rel)==(s,j),'AMBIGUOUS_SCORING_PATH '+rel);p=verify(rel)
            _,used=r.scoring_schema(raw,p,n)
            need(bool(used),'SCORING_METADATA_MISSING '+rel)
            for q in used:verify(q)
    log('P2_S3_SCORING_RAW_VERIFY=PASS files='+str(len(hashes)-4)+' actigraphy=NOT_READ')
    return raw,keys,hashes

def cohort(raw,keys,criteria):
    records=[]
    for (pid,ses),row in sorted(keys.items()):
        primary=False
        for n in (1,2):
            rel=row[f'scorer{n}_files']; base={'analysis':L,'participant_id':pid,'night_index':int(ses),'scorer':n,'source':rel}
            if not rel: val={'eligible':False,'reason':'SCORING_FILE_MISSING'}
            else:val=native(r.scoring(raw,rel,n),criteria)
            own=bool(val['eligible'])
            if n==1:primary=own
            elif not primary:val['eligible']=False;val['reason']='PRIMARY_NIGHT_EXCLUDED'+(';' + val['reason'] if not own else '')
            records.append({**base,**val,'native_eligible':own})
    return records

def groups_for(records,scorer):
    return [{'participant_id':x['participant_id'],'night_index':x['night_index'],'y':x['TST_min']} for x in records if x['scorer']==scorer and x['eligible']]

def paired(records):
    by={(x['participant_id'],x['night_index'],x['scorer']):x for x in records if x['eligible']}
    result=[]
    for (pid,night,s),x in sorted(by.items()):
        if s!=1 or (pid,night,2) not in by:continue
        y=by[pid,night,2];result.append({'participant_id':pid,'night_index':night,'TST_scorer1_min':x['TST_min'],'TST_scorer2_min':y['TST_min'],'y':x['TST_min']-y['TST_min']})
    return result

def ci(values):
    x=np.asarray(values,float);need(len(x)>1 and np.isfinite(x).all(),'CI_INVALID');return [float(v) for v in np.percentile(x,[2.5,97.5])]

def desc(y):
    y=np.asarray(y,float);return {'bias_min':float(y.mean()),'MAD_mean_absolute_difference_min':float(np.abs(y).mean()),'share_abs_gt15_min':float(np.mean(np.abs(y)>15)),'share_abs_gt30_min':float(np.mean(np.abs(y)>30))}

def fit_signal(data,kind,work,mods,nboot=NBOOT):
    a2,core=mods; counts=Counter(x['participant_id'] for x in data);ids=sorted(k for k,v in counts.items() if v>=2);drop=sorted(k for k,v in counts.items() if v<2)
    use=[x for x in data if x['participant_id'] in ids];need(len(ids)>=2,'ICC_INSUFFICIENT_REPEATED_PARTICIPANTS '+kind)
    df=pd.DataFrame([{'participant_id':x['participant_id'],'y':x['y']} for x in use]);fit=a2.fit_lmm(df);an=a2.anova_icc_oneway(df)
    output(work/(kind+'_point.json'),{'fit':fit,'anova':an,'single_night_participants_not_in_LMM':drop})
    need(fit['converged'],'LMM_POINT_FAILED '+kind)
    # Record the ANOVA comparison explicitly. A2 uses a 0.10 gate; do not select by ANOVA.
    gap=abs(fit['icc_lmm']-an['icc_anova']);need(gap<=.10,'LMM_ANOVA_GATE '+kind+' gap='+str(gap))
    draws,icc_ci=a2.boot_lmm(df,'p2_s3_'+kind,work/(kind+'_bootstrap.json'),n=nboot,seed=SEED,progress=lambda i,n:log(f'P2_S3_BOOTSTRAP_{kind}={i}/{n}'))
    valid=[x for x in draws if x['converged'] and x['icc'] is not None];vw=[float(x['variance_residual']) for x in valid];vb=[float(x['variance_person']) for x in valid]
    point={'analysis':L,'signal':kind,'n_participants':len(ids),'n_nights':len(use),'n_participants_all_valid':len(counts),'n_nights_all_valid':len(data),'single_night_participants_not_in_LMM':drop,'ICC':fit['icc_lmm'],'ICC_ci95':list(icc_ci),'ICC_ANOVA':an['icc_anova'],'ICC_ANOVA_abs_difference':gap,'within_variance_min2':fit['variance_residual'],'within_variance_ci95':ci(vw),'between_variance_min2':fit['variance_person'],'between_variance_ci95':ci(vb),'within_SD_min':math.sqrt(fit['variance_residual']),'within_SD_ci95':ci(np.sqrt(vw)),'between_SD_min':math.sqrt(fit['variance_person']),'between_SD_ci95':ci(np.sqrt(vb)),'optimizer':fit['method'],'bootstrap_valid':len(valid),'bootstrap_total':nboot}
    if kind!='difference':
        curve=[]
        for k in range(1,15):
            e=float(core.rmse_e(k,fit['variance_residual']));lo,hi=ci([float(core.rmse_e(k,v)) for v in vw]);curve.append({'analysis':L,'scorer':kind,'k_nights':k,'RMSE_E_min':e,'ci95_low':lo,'ci95_high':hi,'bootstrap_valid':len(valid),'model_based_extrapolation':k>max(counts.values())})
        return point,curve,fit
    # C3 difference ICC, repeated-measures LoA use total random-intercept variance.
    # Descriptive bias/MAD/shares include all eligible paired nights, even singletons.
    allgroups={p:[x['y'] for x in data if x['participant_id']==p] for p in sorted(counts)}
    repeated={p:[x['y'] for x in use if x['participant_id']==p] for p in ids}
    all_y=[x['y'] for x in data];d=desc(all_y);d['n_paired_nights']=len(data);d['n_paired_participants']=len(counts)
    center=float(df['y'].mean());sd=math.sqrt(fit['variance_person']+fit['variance_residual']);d.update(LoA_center_min=center,LoA_lower_min=center-1.96*sd,LoA_upper_min=center+1.96*sd,LoA_marginal_SD_min=sd,LoA_method='random intercept difference model; repeated-night cohort; marginal variance=between+within',ICC_definition='C3 ICC of within-night scorer differences, not inter-rater absolute-agreement ICC')
    rng=np.random.default_rng(SEED);bootdesc=[];allids=list(allgroups)
    for _ in range(nboot):
        sample=rng.integers(0,len(allids),len(allids));bootdesc.append(desc([v for i in sample for v in allgroups[allids[int(i)]]]))
    for field in ('bias_min','MAD_mean_absolute_difference_min','share_abs_gt15_min','share_abs_gt30_min'):d[field+'_ci95']=ci([x[field] for x in bootdesc])
    rng=np.random.default_rng(SEED);low=[];high=[]
    for draw in draws:
        sample=rng.integers(0,len(ids),len(ids)); y=[v for i in sample for v in repeated[ids[int(i)]]]
        if draw['converged'] and draw['icc'] is not None:
            c=float(np.mean(y));s=math.sqrt(draw['variance_person']+draw['variance_residual']);low.append(c-1.96*s);high.append(c+1.96*s)
    d['LoA_lower_ci95']=ci(low);d['LoA_upper_ci95']=ci(high);d['ICC_difference']=point['ICC'];d['ICC_difference_ci95']=point['ICC_ci95'];d['analysis']=L
    return point,d,fit

def accepted_bidsleep(project):
    # Copy accepted source cells as strings; no numerical transformations.
    for rel,h in BIDS_HASHES.items():need(sha(project/rel)==h,'BIDSLEEP_ACCEPTED_SOURCE_CHANGED '+rel)
    sec=rows(project/'outputs/T03/endpoints_secondary.csv');var=rows(project/'outputs/T03B/variance_decomposition.csv');curve=rows(project/'outputs/T03B/nights_curve.csv');noise=rows(project/'outputs/T03C/reference_noise.csv')
    def one(rs,**kw):
        x=[v for v in rs if all(v.get(k)==z for k,z in kw.items())];need(len(x)==1,'BIDSLEEP_ACCEPTED_ROW_AMBIGUOUS '+str(kw));return x[0]
    def datum(metric,row,value,lo,hi,source,note=''):
        return {'metric':metric,'BIDSleep_value':row.get(value,''),'BIDSleep_ci95_low':row.get(lo,''),'BIDSleep_ci95_high':row.get(hi,''),'BIDSleep_source':source,'comparability_note':note}
    secpath='outputs/T03/endpoints_secondary.csv';varpath='outputs/T03B/variance_decomposition.csv';cpath='outputs/T03B/nights_curve.csv';npath='outputs/T03C/reference_noise.csv';out=[]
    out.append(datum('ICC_TST',one(sec,endpoint='ICC_EEG_TST'),'value','ci_low','ci_high',secpath+'#ICC_EEG_TST','BIDSleep expert EEG, not scalp PSG; 47 people/237 nights'))
    out.append(datum('within_SD_min',one(curve,model='M2',k_nights='1'),'RMSE_E_min','RMSE_E_ci_low','RMSE_E_ci_high',cpath+'#M2 k=1','Accepted RMSE_E(k=1) is exactly the model-based within-person SD'))
    out.append(datum('between_variance_min2',one(sec,endpoint='LMM_person_variance_EEG_TST'),'value','ci_low','ci_high',secpath+'#LMM_person_variance_EEG_TST'))
    out.append(datum('within_variance_min2',one(var,model='M2',metric='variance_within_eeg_min2'),'point_value','ci_lower','ci_upper',varpath+'#M2 variance_within_eeg_min2'))
    out.append(datum('between_SD_min',{},'','','',secpath,'SD not directly reported in accepted files; no recomputation'))
    for k in range(1,15):out.append(datum(f'RMSE_E_k{k}_min',one(curve,model='M2',k_nights=str(k)),'RMSE_E_min','RMSE_E_ci_low','RMSE_E_ci_high',cpath+f'#M2 k={k}'))
    for metric,source in [('bias_min','night_bias_expert_minus_dreem'),('MAD_mean_absolute_difference_min','night_MAE_difference'),('ICC_difference','ICC_LMM_difference'),('LoA_lower_min','night_LoA_lower'),('LoA_upper_min','night_LoA_upper')]:
        note='BIDSleep expert minus Dreem automatic; not two human PSG scorers'
        if metric.startswith('LoA'):note+='; BIDSleep original ordinary LoA, EESM19 repeated-measures LoA; not like-for-like'
        out.append(datum(metric,one(noise,metric=source),'value','ci95_low','ci95_high',npath+'#'+source,note))
    for metric in ('share_abs_gt15_min','share_abs_gt30_min'):out.append(datum(metric,{},'','','',npath,'Not directly reported; no recomputation'))
    return out

def comparison(base,s1,s2,curves,agreement):
    out=[]
    for x in base:
        metric=x['metric'];row={'analysis':L,**x};
        for name,point in [('scorer1',s1),('scorer2',s2)]:
            val=None;bounds=None
            if metric=='ICC_TST':val=point['ICC'];bounds=point['ICC_ci95']
            elif metric in ('within_SD_min','between_SD_min','within_variance_min2','between_variance_min2'):
                val=point[metric];bounds=point[metric.replace('_min2','').replace('_min','')+'_ci95']
            elif metric.startswith('RMSE_E_k'):
                k=int(metric.removeprefix('RMSE_E_k').removesuffix('_min'));c=next(c for c in curves if c['scorer']==name and c['k_nights']==k);val=c['RMSE_E_min'];bounds=[c['ci95_low'],c['ci95_high']]
            row[name+'_value']=val;row[name+'_ci95_low']=bounds[0] if bounds else None;row[name+'_ci95_high']=bounds[1] if bounds else None
        row['scorer1_minus_scorer2_value']=agreement.get(metric)
        b=agreement.get(metric+'_ci95');row['scorer1_minus_scorer2_ci95_low']=b[0] if b else None;row['scorer1_minus_scorer2_ci95_high']=b[1] if b else None
        out.append(row)
    return out

def relabel(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        rr=csv.DictReader(f);fields=rr.fieldnames;data=list(rr)
    need(fields and 'analysis' in fields and data and all(x['analysis']=='EXPLORATORY_POSTHOC' for x in data),'A8_ORIGINAL_LABEL_UNEXPECTED '+p.name)
    corrected=[{**x,'analysis':A8} for x in data]
    need(all({k:v for k,v in x.items() if k!='analysis'}=={k:v for k,v in y.items() if k!='analysis'} for x,y in zip(data,corrected)),'A8_NONLABEL_CHANGE')
    return a.csvb(corrected,fields)

def stage_compute(records,base,original_a8,dest,work,mods,nboot):
    work.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    fields=sorted({k for row in records for k in row});csv_out(dest/'r3_cohort_qc.csv',records,fields)
    csv_out(dest/'r3_excluded_nights.csv',[x for x in records if not x['eligible']],fields)
    csv_out(dest/'r3_native_TST.csv',[x for x in records if x['eligible']],fields)
    pairs=paired(records);csv_out(dest/'r3_inter_scorer_nights.csv',[{**x,'analysis':L,'difference_min':x['y']} for x in pairs])
    results={};curves=[];fits={}
    for n in (1,2):
        kind=f'scorer{n}';g=groups_for(records,n);p,c,f=fit_signal(g,kind,work,mods,nboot);results[kind]=p;curves.extend(c);fits[kind]=f
    diff,agreement,f=fit_signal(pairs,'difference',work,mods,nboot);fits['difference']=f
    output(dest/'r3_lmm_summary.json',{'scorer1':results['scorer1'],'scorer2':results['scorer2'],'difference':diff,'point_fit_diagnostics':fits})
    csv_out(dest/'r3_eeg_nights_curve.csv',curves);output(dest/'r3_inter_scorer_summary.json',agreement)
    cmp=comparison(base,results['scorer1'],results['scorer2'],curves,agreement);csv_out(dest/'r3_bidsleep_comparison.csv',cmp)
    for name in A8_FILES:once(dest/name.replace('.csv','_corrected.csv'),relabel(original_a8/name))
    prim=groups_for(records,1);sec=groups_for(records,2)
    summary={'analysis':L,'N':len({x['participant_id'] for x in prim}),'NIGHTS':len(prim),'scorer2_n_participants':len({x['participant_id'] for x in sec}),'scorer2_n_nights':len(sec),'scorer1':results['scorer1'],'scorer2':results['scorer2'],'inter_scorer':agreement,'A8_label':A8,'A8_originals_unchanged':True,'BIDSleep_accepted_source_sha256':BIDS_HASHES,'implementation_choices':{'cohort':'All 20 participants irrespective of actigraphy/anchor. T01 locked reference >=4 h and >=80% valid labels; no wearable coverage requirement. Missing grid epochs counted as invalid; A/Artefact/Unscored masked; native TST=sum sleep epochs * 0.5 min. Scorer2 sensitivity on primary eligible nights with its own eligibility. Single-night participants included in descriptive cohort, excluded from ICC as T03.','ICC':'A2 unchanged four optimizer REML, highest finite valid llf; ANOVA gate; participant bootstrap 2000 seed 20261121.','SD':'sqrt REML variance components, not arithmetic mean of individual SDs.','curve':'T03B rmse_e(k, residual variance), k=1..14; k>observed max labelled model extrapolation.','agreement':'C3 difference ICC, MAD=mean absolute paired TST difference; paired native TST; repeated-measures LoA using random intercept total variance, CI participant bootstrap; not inter-rater absolute-agreement ICC.','BIDSleep':'accepted source cells only, no recalculation. Original C3 LoA are not repeated-night adjusted.','A8':'Corrected CSV copies only, no numerical recomputation.'}}
    output(dest/'r3_summary.json',summary);return summary

def inv(p):return r.inventory(p)

def accepted_s2b(project):
    root=project/'outputs/P2/EESM19/R1B';mf=root/'r1b_t7_manifest.json';d=r.read(mf)
    need(d['byte_identical'] is True and d['seeds']==[1,12345] and len(d['files'])==18,'S2B_T7_MANIFEST_INVALID')
    old={mf:sha(mf)}
    for rel,h in sorted(d['files'].items()):
        q=pre.safe(root,rel);need(sha(q)==h,'S2B_ACCEPTED_HASH_CHANGED '+rel);old[q]=h
    need(inv(root)=={**d['files'],'r1b_t7_manifest.json':old[mf]},'S2B_ACCEPTED_INVENTORY_CHANGED')
    s=r.read(root/'r1b_summary.json');need(s['X1']['delta3']['value_min']==15.763157894736842 and s['X2']['delta3']['value_min']==w.BASE_DELTA,'S2B_ENDPOINT_CHANGED')
    need(all(name in d['files'] for name in A8_FILES),'A8_ACCEPTED_FILES_MISSING');return root,old

def stage(project,folder,runkey):
    mods=modules(project);raw,keys,hashes=raw_registry(project);crit=rule(project);root,_=accepted_s2b(project);work=folder/'checkpoints';work.mkdir(parents=True,exist_ok=True)
    # Checkpoint cohort records, keyed to all verified scoring sources.
    records=r.cache(work/'native_scoring.json',r.token(runkey,{str(p):h for p,h in hashes.items()},crit),lambda:cohort(raw,keys,crit))
    need(len(records)==160,'R3_COHORT_NOT_80X2');log('P2_S3_NATIVE_SCORING=PASS records=160')
    stage_compute(records,accepted_bidsleep(project),root,folder/'publish',work,mods,NBOOT)
    log('P2_S3_STAGE_COMPLETE=PASS')

def correction(project,dest,root):
    p=project/'logs/DEVIATION_LOG.md';raw=p.read_bytes();marker='P2-S3_A8_LABEL_CORRECTION'
    detail='; '.join(f'{name}: {sha(root/name)} -> {sha(dest/name.replace(".csv","_corrected.csv"))}' for name in A8_FILES)
    msg=f'EXPLORATORY_POSTHOC -> {A8}; original numeric cells and original files unchanged; '+detail
    found=[line for line in raw.decode('utf-8-sig').splitlines() if marker in line]
    if found:need(len(found)==1 and msg in found[0] and '| CORRECTION |' in found[0],'A8_CORRECTION_LOG_CONFLICT')
    else:
        line=f'| {dt.datetime.now(dt.timezone.utc).date()} | {marker} | {msg} | Director P2-S3: A8 prespecified in P2 plan | After R1 | Director | CORRECTION |\n'
        with p.open('ab') as f:f.write((b'' if raw.endswith(b'\n') else b'\n')+line.encode());f.flush();os.fsync(f.fileno())
    log('P2_S3_A8_CORRECTION_ROW=PASS')

def synthetic():
    mods=modules(REF,False);crit=rule();n=600;valid=[(30*i,1 if i<480 else 0) for i in range(n)]
    need(native(valid,crit)['TST_min']==240,'TEST_TST');need(native([(t+7,y) for t,y in valid],crit)['TST_min']==240,'TEST_NATIVE_PHASE')
    need(not native([(t,-1 if i<121 else y) for i,(t,y) in enumerate(valid)],crit)['eligible'],'TEST_MASK_EXCLUSION')
    need(native([(t,-1 if i<120 else y) for i,(t,y) in enumerate(valid)],crit)['eligible'],'TEST_80_BOUNDARY')
    need(not native(valid[:479],crit)['eligible'] and native(valid[:480],crit)['eligible'],'TEST_4H_BOUNDARY')
    need(native(valid[:200]+valid[201:],crit)['n_missing_epochs']==1,'TEST_GRID_GAP')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);raw=root/'raw';raw.mkdir();schema={f'Scoring{i}':{'Levels':{'s'+k:v for k,v in r.STAGE_NAMES.items()}} for i in (1,2)};output(raw/'task-sleep_events.json',schema)
        # Eight independent nights; synthetic differences vary by person and within person.
        keys={}
        for p in range(2):
            for night in range(1,5):
                pid=f'{p+1:03d}';ses=f'{night:03d}';rec={};sleep1=310+70*p+[0,12,-10,7][night-1];diff=8+25*p+[0,3,-2,1][night-1]
                for scorer,sleep in [(1,sleep1),(2,sleep1-diff)]:
                    rel=f'{pid}_{ses}_{scorer}.tsv';rec[f'scorer{scorer}_files']=rel;phase=7.0000022649765 if scorer==2 and night==2 else 0.
                    (raw/rel).write_text('onset\tduration\tScoring'+str(scorer)+'\n'+''.join(f'{phase+30*i}\t30\t{3 if i<sleep else 1}\n' for i in range(n)),encoding='utf8')
                keys[pid,ses]=rec
        records=cohort(raw,keys,crit);need(len(records)==16 and len(paired(records))==8,'TEST_COHORT')
        a8=root/'a8';a8.mkdir()
        for name in A8_FILES:(a8/name).write_text('analysis,value\nEXPLORATORY_POSTHOC,12.345\n',encoding='utf8')
        base=[{'metric':'ICC_TST','BIDSleep_value':'0.2','BIDSleep_ci95_low':'0.1','BIDSleep_ci95_high':'0.3','BIDSleep_source':'synthetic','comparability_note':''}]
        dest=root/'publish';work=root/'checkpoint';s=stage_compute(records,base,a8,dest,work,mods,8);need(s['N']==2 and s['NIGHTS']==8,'TEST_PIPELINE_COHORT')
        old=inv(dest);stage_compute(records,base,a8,dest,work,mods,8);need(inv(dest)==old,'TEST_RESUME_BYTES')
        need(rows(dest/A8_FILES[0].replace('.csv','_corrected.csv'))[0]=={'analysis':A8,'value':'12.345'},'TEST_LABEL_ONLY')
        need(rows(a8/A8_FILES[0])[0]['analysis']=='EXPLORATORY_POSTHOC','TEST_A8_ORIGINAL')
        log('P2_S3_SYNTHETIC_OUTPUT_SHA256='+r.token(old))
    log('P2_S3_SYNTHETIC=PASS subjects=2 nights=8 bootstrap_test_draws=8')

def execute(project):
    before=None;old={};rc=40;reason='TECHNICAL_FAILURE';summary=None;k='NOT_RUN'
    try:
        # Synthetic end-to-end first. The real stages do not open PSG outcomes before this.
        logs=[]
        for seed in (1,12345):
            env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};test=subprocess.run([sys.executable,str(HERE/'r3.py'),'--self-test'],cwd=project,env=env,check=True,capture_output=True);logs.append(test.stdout);print(test.stdout.decode('utf8'),end='',flush=True)
        need(logs[0]==logs[1],'SYNTHETIC_T7_MISMATCH')
        before=a.preflight(project);modules(project);rule(project);
        for name,version in LOCKED_ENV.items():need(importlib.import_module(name).__version__==version,'LOCKED_ENV_MISMATCH '+name)
        log('P2_S3_LOCKED_ENV=PASS');out=project/'outputs/P2';raw=project.parent/'Shared_Data/raw/EESM19_ds005185';old=a.hashes(project,out,raw);old.update(pre.accepted_c(project));_,orig=w.accepted(project);old.update(orig);r1b,orig2=accepted_s2b(project);old.update(orig2)
        for rel,expected in [('plan/P2_REPLICATION_PLAN_v1.1.md',r.PLAN_V11),('outputs/P2/EESM19/r1_cohort.csv',r.COHORT)]:
            p=project/rel;need(sha(p)==expected,'LOCKED_INPUT_CHANGED '+rel);old[p]=expected
        need(r.check_plan_v11(project)==r.PLAN_V11,'PLAN_V11_CHANGED');need(a.plan_check(project)==sha(project/'plan/P2_REPLICATION_PLAN_v1.0.md'),'PLAN_V10_CHANGED')
        for rel,expected in [('plan/P2_ADDENDUM_ANCHOR.md',a.ADDENDUM_V11),('plan/P2_ADDENDUM_R1_WINDOW.md',(HERE/'P2_ADDENDUM_R1_WINDOW.md').read_bytes())]:
            p=project/rel;need(p.read_bytes()==expected,'ADDENDUM_CHANGED '+rel);old[p]=sha(p)
        _,_,scoring_hashes=raw_registry(project);old.update(scoring_hashes)
        runkey=r.token({str(p):h for p,h in sorted(old.items(),key=lambda x:str(x[0]))},inv(HERE),__import__('statsmodels').__version__,np.__version__)
        base=project/'.p2_s3_staging'/runkey[:20];stages=[]
        for seed in (1,12345):
            folder=base/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);done=folder/'complete.json';publish=folder/'publish'
            if done.exists():need(r.read(done)==inv(publish),'STAGE_MANIFEST_MISMATCH');log(f'P2_S3_STAGE_REUSED={seed}')
            else:
                env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};subprocess.run([sys.executable,str(HERE/'r3.py'),'--project',str(project),'--stage',str(folder),'--runkey',runkey],cwd=project,env=env,check=True);output(done,inv(publish))
            stages.append(publish)
        i1,i2=map(inv,stages);need(bool(i1) and i1==i2,'P2_S3_T7_BYTE_MISMATCH');k=f'{len(i1)}/{len(i1)}';log('P2_S3_T7=PASS files='+k)
        need(a.protected(project)==before and all(sha(p)==v for p,v in old.items()),'PROTECTED_PREPUBLICATION_CHANGED');dest=out/'EESM19/R3';expected=set(i1)|{'r3_t7_manifest.json'};need(not dest.exists() or set(inv(dest))<=expected,'UNEXPECTED_PUBLICATION_FILES')
        for rel,v in i1.items():q=dest/rel;need(not q.exists() or sha(q)==v,'PUBLICATION_CONFLICT '+rel)
        for rel in i1:once(dest/rel,(stages[0]/rel).read_bytes())
        output(dest/'r3_t7_manifest.json',{'analysis':L,'seeds':[1,12345],'files':i1,'byte_identical':True});correction(project,dest,r1b);summary=r.read(dest/'r3_summary.json');rc=0
    except subprocess.CalledProcessError as ex:
        if ex.stdout:print(ex.stdout.decode('utf8',errors='replace'),end='')
        if ex.stderr:print(ex.stderr.decode('utf8',errors='replace'),end='')
        traceback.print_exc();reason=str(ex)
    except Exception as ex:traceback.print_exc();reason=str(ex)
    finally:
        if before is not None:
            try:
                need(a.protected(project)==before and all(sha(p)==h for p,h in old.items()),'PROTECTED_POST_CHANGED');w.accepted(project);accepted_s2b(project);log('P2_PROTECTED_POST=PASS files=2233');log('P2_R1_S2B_ACCEPTED_UNCHANGED=YES')
            except Exception:traceback.print_exc();rc=40;reason='PROTECTED_POST_FAILURE'
        log('P2_DOWNLOAD=NONE');log('M1_REFIT=NONE');log('UESTC_EESM23=NOT_RUN');log('EXIT_CODE='+str(rc))
        if rc==0 and summary:
            s=summary['scorer1'];lo,hi=s['ICC_ci95'];b=summary['inter_scorer']['bias_min'];log(f"P2_S3=PASS N={summary['N']} NIGHTS={summary['NIGHTS']} ICC_S1={s['ICC']}[{lo};{hi}] SD_WITHIN_S1={s['within_SD_min']} SCORER_BIAS={b} T7={k}")
        else:log(f'P2_S3=FAIL N=NA NIGHTS=NA ICC_S1=NA SD_WITHIN_S1=NA SCORER_BIAS=NA T7={k} REASON={reason}')
    return rc

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--stage',type=Path);p.add_argument('--runkey');p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:synthetic();sys.exit(0)
    if args.stage:stage(args.project.resolve(),args.stage.resolve(),args.runkey);sys.exit(0)
    sys.exit(execute(args.project.resolve()))
