"""Director-approved post-outcome sensitivity only; original R1 is immutable."""
from __future__ import annotations
import argparse, datetime as dt, json, os, shutil, subprocess, sys, traceback
from pathlib import Path
from collections import Counter
import numpy as np
import s6 as s
import r1_m1 as r
import r1_preflight as pre
import s1d as a
HERE=Path(__file__).resolve().parent
LABEL='POST_OUTCOME_SENSITIVITY'
NIGHT_SHA='6516f1cc00eb8d0b7a5b7b788d2e1e8d55e156d96a2fe34f93f9c006a7e44dc7'
VARIANTS={'O1':'OFFICIAL_AS_PUBLISHED','O2':'OFFICIAL_DST_ADJUSTED'}
ADD='P2_ADDENDUM_ANCHOR_SENSITIVITY.md'
need=s.need

def lock(p):
    f=p/'plan'/ADD;s.once(f,(HERE/ADD).read_bytes());h=s.sha(f)
    s.once(f.with_suffix('.sha256'),(h+'  '+ADD+'\n').encode())
    lp=p/'logs/DEVIATION_LOG.md';raw=lp.read_bytes();marker='P2-S6-HF3_OFFICIAL_ANCHOR_SENSITIVITY';detail=f'SHA-256 {h}; HF2 night evidence SHA-256 {NIGHT_SHA}; O1 and O2 only; frozen 19x76; R1 v4 remains primary; ANCHOR_CHECK=DISCREPANT; DST hypothesis only'
    found=[x for x in raw.decode('utf-8-sig').splitlines() if marker in x]
    if found:need(len(found)==1 and detail in found[0] and '| POST_OUTCOME_SENSITIVITY |' in found[0],'ADDENDUM_LOG_CONFLICT')
    else:
        line=f'| {dt.datetime.now(dt.timezone.utc).date()} | {marker} | {detail} | Director P2-S6-HF3 | after R1 v4, before O1/O2 | Director | POST_OUTCOME_SENSITIVITY |\n'
        with lp.open('ab') as f:f.write((b'' if raw.endswith(b'\n') else b'\n')+line.encode());f.flush();os.fsync(f.fileno())
    s.log('P2_S6_HF3_ADDENDUM_SHA256='+h);return h

def key(x):return x['subject'],x['session']

def inputs(p):
    out=p/'outputs/P2';dest=out/'FINAL';co=out/'EESM19/r1_cohort.csv';ev=dest/'anchor_check_nights_HF2.json';summary=s.read(dest/'anchor_check_summary_HF2.json');need(s.sha(ev)==summary['night_evidence_sha256']==NIGHT_SHA and summary['ANCHOR_CHECK']=='DISCREPANT' and summary['n_gt120']==22 and summary['eligibility_changed_count']==1,'HF2_EVIDENCE_MISMATCH')
    d=s.read(ev);need(not d['errors'] and len(d['rows'])==80,'HF2_INCOMPLETE');by={key(x):x for x in d['rows']};need(len(by)==80,'HF2_DUPLICATE_NIGHT')
    need(s.sha(co)==r.COHORT and s.sha(out/'eesm19_audit_v4.json')==pre.V4JSON and s.sha(out/'eesm19_audit_v4.csv')==pre.V4CSV,'COHORT_SHA_MISMATCH');rows=s.csvread(co);ids={key(x) for x in rows};need(len(ids)==len(rows)==76 and Counter(Counter(x[0] for x in ids).values())=={4:19} and ids=={key(x) for x in d['rows'] if x['in_R1']},'FROZEN_COHORT_MISMATCH')
    changed=[x for x in d['rows'] if x['eligibility_changed']];need(len(changed)==1 and key(changed[0])==('010','001') and not changed[0]['in_R1'] and not changed[0]['eligible_v4'] and changed[0]['eligible_official'],'ELIGIBILITY_EVIDENCE_MISMATCH')
    return rows,by,summary

def variant_row(row,ev,variant):
    need(variant in VARIANTS and ev['in_R1'],'VARIANT_OR_COHORT_INVALID');offset=float(ev['offset_s']);need(np.isfinite(offset),'OFFSET_INVALID');t=dt.datetime.fromisoformat(ev['official_recording_start']);old=dt.datetime.fromisoformat(row['scoring_anchor']);need(t.tzinfo is None and old.tzinfo is None,'TIMEZONE_UNRESOLVED');need(abs((t-old).total_seconds()-offset)<.002,'HF2_OFFSET_ORIGIN_MISMATCH')
    need(abs((dt.datetime.fromisoformat(ev['official_scoring_start'])-t).total_seconds()-float(ev['first_onset_s']))<.002,'HF2_ONSET_MISMATCH')
    adj=3600 if variant=='O2' and 3300<=offset<=3900 else 0
    return {**row,'scoring_anchor':(t-dt.timedelta(seconds=adj)).isoformat()},adj

def coverage(rec,ev,adj,audit_row=None):
    lo=float(rec['qc']['start_s']);hi=float(rec['qc']['end_s'])+.01;labels=rec['labels1'];start=float(labels[0][0]);end=float(labels[-1][0])+30;need(abs(start-ev['first_onset_s'])<.002 and abs(end-ev['last_end_s'])<.002,'NATIVE_SPAN_CHANGED');frac=max(0.,min(hi,end)-max(lo,start))/(end-start)
    # Overlap classification uses the same stored recording bounds as HF2, not filtered sample bounds.
    if audit_row is not None:
        epoch0=dt.datetime.fromisoformat(ev['official_recording_start'])-dt.timedelta(seconds=adj);aa=(dt.datetime.fromisoformat(audit_row['acti_start'])-epoch0).total_seconds();bb=(dt.datetime.fromisoformat(audit_row['acti_end'])-epoch0).total_seconds();frac=max(0.,min(bb,end)-max(aa,start))/(end-start)
        if adj==0:need(abs(frac-float(ev['overlap_official']))<1e-8,'OFFICIAL_OVERLAP_MISMATCH')
    t=np.asarray(rec['time']);y=r.lookup(t,labels)
    need(np.all(t>=lo-1e-6) and np.all(t+30<=hi+1e-6),'FEATURE_EPOCH_OUTSIDE_ACTIGRAPHY');outside=sum(x<lo-1e-6 or x+30>hi+1e-6 for x,_ in labels)
    return {'participant_id':rec['pid'],'night_index':rec['night'],'offset_official_minus_v4_s':ev['offset_s'],'adjustment_subtracted_s':adj,'overlap_fraction':frac,'below_80pct':frac<.8,'native_scoring_epochs':len(labels),'native_epochs_not_fully_in_actigraphy':outside,'native_valid_epochs_not_fully_in_actigraphy':sum(v>=0 and (x<lo-1e-6 or x+30>hi+1e-6) for x,v in labels),'watch_epochs':len(t),'watch_epochs_without_training_label':int(np.count_nonzero(y<0)),'watch_epochs_with_training_label':int(np.count_nonzero(y>=0))}

def x1(base,recs,preds,mods):
    # Same full-epoch oracle and native unscored exclusion as accepted S2B X1.
    pm={(x['pid'],x['night']):x for x in preds};bm={(x['participant_id'],x['night_index']):x for x in base['nights']};ns=[]
    for rec in recs:
        k=rec['pid'],rec['night'];n=bm[k];t=np.asarray(rec['time']);pred=np.asarray(pm[k]['pred']);lab=rec['labels1'];lo=lab[0][0];hi=lab[-1][0]+30;y=r.lookup(t,lab);mask=(t>=lo)&(t<hi)&(y<0);eligible=(pred==1)&~mask;inside=(t>=lo-1e-6)&(t+30<=hi+1e-6)
        need(float(np.count_nonzero(eligible)*.5)==n['TST_watch_min'],'X1_R1_TST_MISMATCH');wat=float(np.count_nonzero(eligible&inside)*.5);ns.append({**n,'TST_watch_min':wat,'error_min':wat-n['TST_EEG_min'],'SE_watch':wat/n['window_length_min']})
    t03=mods[4];people=t03.aggregate_people(ns,4);need(len(people)==len(base['people']),'X1_COHORT_CHANGED');ep,_=t03.endpoint_primary(people,2000,r.SEED)
    return {'nights':ns,'people':people,'endpoints':ep,'metrics':base['metrics'],'bias_nightly_min':float(np.mean([n['error_min'] for n in ns])),'bias_W3_Ref_min':float(np.mean([n['error_W3_Ref'] for n in people])),'method':'ORACLE_PSG_WINDOW','deployable':False,'analysis':LABEL,'epoch_metrics_note':'Same labelled epochs as R1; X1 only limits TST to full epochs in native PSG span.'}

def stage(p,folder,runkey):
    rows,by,_=inputs(p);audit_by={key(x):x for x in s.read(p/'outputs/P2/eesm19_audit_v4.json')['rows']};mods=r.api(p);cfg=r.read(p/'configs/t02_a6_config.json');raw=p.parent/'Shared_Data/raw/EESM19_ds005185';accepted=p/'outputs/P2/EESM19/R1';oldcv=r.read(accepted/'r1_cv_selection.json');oldbase=r.read(accepted/'r1_primary.json');oldx=r.read(p/'outputs/P2/EESM19/R1B/X1_endpoint.json');pub=folder/'publish';pub.mkdir(parents=True,exist_ok=True);comparison=[]
    for variant in VARIANTS:
        work=folder/'cache'/variant;work.mkdir(parents=True,exist_ok=True);dest=pub/variant;dest.mkdir(parents=True,exist_ok=True);recs=[];counts=[];anchors=[];k0=r.token(runkey,variant)
        for i,row in enumerate(rows,1):
            ev=by[key(row)];new,adj=variant_row(row,ev,variant);name='_'.join(key(row));rr=r.cache(work/(name+'.json'),r.token(k0,name,new['scoring_anchor']),lambda:r.packet(new,raw,work,mods));recs.append(rr);counts.append(coverage(rr,ev,adj,audit_by[key(row)]));anchors.append({'subject':row['subject'],'session':row['session'],'anchor_v4':row['scoring_anchor'],'anchor_variant':new['scoring_anchor'],'official_recording_start':ev['official_recording_start'],'offset_s':ev['offset_s'],'adjustment_subtracted_s':adj});s.log(f'P2_S6_HF3_{variant}_FEATURES={i}/76')
        need(len(recs)==76 and len({(x['pid'],x['night']) for x in recs})==76,'FEATURE_COHORT_CHANGED')
        for pid in sorted({x['pid'] for x in recs}):
            bounds=[]
            for rec,ar in zip(recs,anchors):
                if rec['pid']!=pid:continue
                t=dt.datetime.fromisoformat(ar['anchor_variant']);bounds.append((rec['night'],t+dt.timedelta(seconds=rec['window']['window_start_s']),t+dt.timedelta(seconds=rec['window']['window_end_s'])))
            bounds.sort();need(all(b[1]>=aa[2] for aa,b in zip(bounds,bounds[1:])),'WATCH_WINDOWS_OVERLAP '+pid)
        pred,sel,folds=r.fit_predict(recs,cfg,mods,work,k0);need(folds==oldcv['folds'],'OUTER_FOLDS_CHANGED');s.once(dest/'cv.json',s.jb({'analysis':LABEL,'folds':folds,'selection':sel,'model':'M1','features':mods[0].FEATURES[:12]}));s.once(dest/'oof.json',s.jb(pred))
        base=r.cache(work/'endpoint.json',r.token(k0,'endpoint'),lambda:r.endpoints(recs,pred,mods));need([(x['participant_id'],x['night_index'],x['TST_EEG_min']) for x in base['nights']]==[(x['participant_id'],x['night_index'],x['TST_EEG_min']) for x in oldbase['nights']],'REFERENCE_TST_OR_ORDER_CHANGED');base={**base,'analysis':LABEL,'label':LABEL,'bias_nightly_min':float(np.mean([x['error_min'] for x in base['nights']])),'bias_W3_Ref_min':float(np.mean([x['error_W3_Ref'] for x in base['people']]))};oracle=r.cache(work/'x1.json',r.token(k0,'x1'),lambda:x1(base,recs,pred,mods));s.once(dest/'r1.json',s.jb(base));s.once(dest/'x1.json',s.jb(oracle));s.once(dest/'anchors.json',s.jb(anchors));s.once(dest/'coverage.csv',s.cb(counts));s.once(dest/'coverage_summary.json',s.jb({'N':19,'nights':76,'n_below_80pct':sum(x['below_80pct'] for x in counts),'n_nights_with_epochs_outside_actigraphy':sum(x['native_epochs_not_fully_in_actigraphy']>0 for x in counts),'native_epochs_not_fully_in_actigraphy':sum(x['native_epochs_not_fully_in_actigraphy'] for x in counts),'native_valid_epochs_not_fully_in_actigraphy':sum(x['native_valid_epochs_not_fully_in_actigraphy'] for x in counts),'watch_epochs_without_training_label':sum(x['watch_epochs_without_training_label'] for x in counts),'watch_epochs_with_training_label':sum(x['watch_epochs_with_training_label'] for x in counts),'n_adjusted':sum(x['adjustment_subtracted_s']>0 for x in counts),'analysis':LABEL,'variant':VARIANTS[variant]}));s.log(f'P2_S6_HF3_{variant}=COMPLETE')
    # Comparison reads v4 accepted values, never refits v4. R1 bias from accepted summary; X1 bias from accepted X1.
    for variant in ('v4','O1','O2'):
        for kind in ('R1','X1'):
            d=(oldbase if kind=='R1' else oldx) if variant=='v4' else s.read(pub/variant/(kind.lower()+'.json'));m=oldbase['metrics'] if variant=='v4' else d['metrics'];bias=s.read(accepted/'r1_summary.json')['bias_min'] if variant=='v4' and kind=='R1' else d['bias_nightly_min'];row={'variant':variant,'analysis':kind,'label':('PRESPECIFIED_R1' if kind=='R1' else 'EXPLORATORY_POSTHOC') if variant=='v4' else LABEL,'N':19,'nights':76,'bias_nightly_min':bias,**{j:m[j] for j in ('kappa','macro_f1','sensitivity','specificity')}}
            for q in d['endpoints']:
                for col in ('value_min','ci_lower_min','ci_upper_min'):row[q['endpoint']+'_'+col]=q[col]
            comparison.append(row)
    s.once(pub/'comparison.csv',s.cb(comparison));fold_comparison=[]
    for variant in ('v4','O1','O2'):
        d=oldcv if variant=='v4' else s.read(pub/variant/'cv.json')
        for i,sel in enumerate(d['selection']):fold_comparison.append({'variant':variant,'fold':i,'label':'PRESPECIFIED_R1' if variant=='v4' else LABEL,**{k:sel['params'][k] for k in ('C','threshold','smoothing')}})
    s.once(pub/'fold_comparison.csv',s.cb(fold_comparison));s.log('P2_S6_HF3_STAGE_COMPLETE=PASS')

def synthetic():
    row={'scoring_anchor':'2020-01-01T00:00:00','subject':'001','session':'001'}
    for off,expect in ((3299.9,0),(3300,3600),(3600,3600),(3900,3600),(3900.1,0),(-3600,0)):
        t=dt.datetime.fromisoformat(row['scoring_anchor'])+dt.timedelta(seconds=off);ev={'in_R1':True,'offset_s':off,'official_recording_start':t.isoformat(),'official_scoring_start':(t+dt.timedelta(seconds=30)).isoformat(),'first_onset_s':30};need(variant_row(row,ev,'O1')[1]==0 and variant_row(row,ev,'O2')[1]==expect,'DST_BOUNDARY')
    rec={'pid':'001','night':1,'qc':{'start_s':30.,'end_s':89.99},'labels1':[(0.,1),(30.,0),(60.,1),(90.,1)],'time':[30.,60.]};q=coverage(rec,{'first_onset_s':0.,'last_end_s':120.,'offset_s':0},0);need(q['below_80pct'] and q['native_epochs_not_fully_in_actigraphy']==2 and q['watch_epochs_with_training_label']==2,'COVERAGE_TEST');
    # Exact R1 endpoint and X1 oracle regression with unlabeled watch tail.
    mods=r.api(HERE/'reference',verify=False);recs=[];preds=[]
    for i in range(2):
        for j in range(4):
            recs.append({'pid':str(i),'night':j+1,'time':[0.,30.,60.,90.,120.],'labels1':[(0.,0),(30.,1),(60.,-1),(90.,1)],'window':{'window_length_min':2.5}});preds.append({'pid':str(i),'night':j+1,'pred':[0,1,1,1,1]})
    base=r.endpoints(recs,preds,mods);q=x1(base,recs,preds,mods);need(all(n['TST_watch_min']==1.5 for n in base['nights']) and all(n['TST_watch_min']==1. for n in q['nights']) and q['metrics']==base['metrics'] and len(q['people'])==2,'ORACLE_REGRESSION');s.log('P2_S6_HF3_SYNTHETIC=PASS DST boundaries frozen coverage R1/X1 oracle')

def final_package(p,dest,t7m,old,before):
    order=(HERE/'DIRECTOR_ORDER.md').read_text(encoding='utf8');line=next(x for x in order.splitlines() if x.startswith('R4 = NOT_RUN_DIRECTOR_DECISION'));s.once(dest/'r4_director_decision.json',s.jb({'R4':'NOT_RUN_DIRECTOR_DECISION','quote':line,'director_order_sha256':s.sha(HERE/'DIRECTOR_ORDER.md')}));s.once(dest/'DIRECTOR_ORDER.md',(HERE/'DIRECTOR_ORDER.md').read_bytes())
    e=s.Evidence(p);t7=e.t7();root='outputs/P2/FINAL/official_anchor_sensitivity/';t7['S6-HF3']={'status':'PASS','verified':len(t7m),'expected':len(t7m),'manifest':root+'t7_manifest.json','sha256':s.sha(p/(root+'t7_manifest.json'))};e.verified.update({root+k:h for k,h in t7m.items()});plans=s.plan_audit(p)
    for x in plans:
        if not x['hash_in_deviation_log']:x['deviation_log_hash_status']='NOT_FOUND_FULL_SHA; compared with exact delivered lock bytes'
    try:
        mf='outputs/T03C/t03c_output_sha256_manifest.csv';d=e.get(mf);checked=0
        for x in d:
            rel=x['path']
            if not rel.startswith(('outputs/T03C/','figures/T03C/')):continue
            need(s.sha(s.safe(p,rel))==x['sha256'],'T03C_HASH_MISMATCH '+rel);checked+=1
        need(checked>0,'T03C_MANIFEST_EMPTY');t7['T03C_ACCEPTED_MANIFEST']={'status':'PASS','verified':checked,'sha256':e.hashes[mf]}
    except Exception as ex:e.missing.append('T03C_ACCEPTED_MANIFEST: '+str(ex))
    s.collect(e,'outputs/P2/FINAL/r2_final_ruling.json');f='outputs/P2/FINAL/anchor_check_summary_HF2.json';e.add(f,['ANCHOR_CHECK'],'ANCHOR_CHECK','EESM19','POST_OUTCOME_DIAGNOSTIC','status',19,76,'DISCREPANT');e.add(f,['eligibility_changed_count'],'ANCHOR_CHECK','EESM19','POST_OUTCOME_DIAGNOSTIC','eligibility_changed_count',19,76,'DISCREPANT',note='sub-010/ses-001 remains excluded from frozen cohort');e.add(f,['eligibility_changed_nights',0,'eligible_official'],'ANCHOR_CHECK','EESM19','POST_OUTCOME_DIAGNOSTIC','sub-010/ses-001 eligible_official',19,76,'DISCREPANT');e.add(f,['eligibility_changed_nights',0,'eligible_v4'],'ANCHOR_CHECK','EESM19','POST_OUTCOME_DIAGNOSTIC','sub-010/ses-001 eligible_v4',19,76,'DISCREPANT')
    for variant in VARIANTS:
        for kind in ('r1','x1'):
            rel=root+variant+'/'+kind+'.json';name=variant+'_'+kind.upper();e.endpoints(rel,['endpoints'],name,'EESM19',LABEL,19,76);e.obj(rel,['metrics'],name+'_epoch_metrics','EESM19',LABEL,19,76);e.obj(rel,[],name,'EESM19',LABEL,19,76,fields=('bias_nightly_min','bias_W3_Ref_min'))
        rel=root+variant+'/coverage_summary.json';e.obj(rel,[],variant+'_coverage','EESM19',LABEL,19,76,skip=('N','nights'));rel=root+variant+'/cv.json';d=e.get(rel)
        for i,sel in enumerate(d['selection']):
            for param in ('C','threshold','smoothing'):e.add(rel,['selection',i,'params',param],variant+'_CV','EESM19',LABEL,f'fold{i}_{param}',19,76)
    datasets=s.dataset_table(p,e);hist=s.history(p);need(hist,'P2_PROTOCOL_HISTORY_EMPTY');bad=e.verify_rows();n=len(e.rows);m=len(bad)+len(e.mismatch);need(n>0,'NO_RESULTS_COLLECTED');s.once(dest/'p2_results_master.csv',s.cb(e.rows));need(s.csvread(dest/'p2_results_master.csv')==[{k:str(v) for k,v in row.items()} for row in e.rows],'MASTER_SERIALIZATION_MISMATCH');s.once(dest/'p2_protocol_history.csv',s.cb(hist));s.once(dest/'p2_datasets.csv',s.cb(datasets));need(s.protected(p)==before and all(s.sha(x)==h for x,h in old.items()),'ACCEPTED_OR_PROTECTED_CHANGED');status='PASS' if not e.missing and not m and all(x['status']=='PASS' for x in plans) else 'FAIL'
    audit={'T7':t7,'plan_hashes':plans,'protected_files':{'verified':2233,'historical_manifest_match':True,'unchanged':True},'source_rows':n,'source_mismatches':m,'mismatch_details':bad+e.mismatch,'missing_or_unverified_sources':e.missing,'source_SHA256':e.hashes,'rows_without_accepted_hash':sorted({x['source_file'] for x in e.rows if x['source_hash_status']!='VERIFIED_ACCEPTED_MANIFEST'}),'new_statistics_scope':'O1/O2 only; Part B read-only aggregation','accepted_outputs_unchanged':True,'R2':'NOT_RUN_NO_UPSTREAM_SCORER','R4':'NOT_RUN_DIRECTOR_DECISION','ANCHOR_CHECK':'DISCREPANT','anchor_summary_sha256':s.sha(dest/'anchor_check_summary_HF2.json'),'status':status};s.once(dest/'p2_repro_audit.json',s.jb(audit));s.log('P2_S6_MISSING='+json.dumps(e.missing,ensure_ascii=False));return status,n,m

def execute(p):
    before=None;old={};status='FAIL';n=0;m='NA';k='NOT_RUN';values={x:'NA[NA;NA]' for x in ('O1_DELTA3','O2_DELTA3','O1_X1','O2_X1')}
    try:
        before=s.preflight(p);s.log('P2_PROTECTED_PREFLIGHT=PASS files=2233');out=p/'outputs/P2';dest=out/'FINAL';old={x:s.sha(x) for x in out.rglob('*') if x.is_file()};old.update(pre.accepted_c(p));rows,by,_=inputs(p);need(s.read(dest/'r2_final_ruling.json')['R2']=='NOT_RUN_NO_UPSTREAM_SCORER','R2_NOT_CLOSED');need(s.sha(p/'configs/t02_a6_config.json')==pre.CFG,'A6_CONFIG_CHANGED');r.check_plan_v11(p);r.api(p);raw=p.parent/'Shared_Data/raw/EESM19_ds005185';need(len(a.raw_check(raw,out))==326,'RAW_COUNT');r.verify_scoring_metadata(raw,out/'EESM19/r1_cohort.csv');need(shutil.disk_usage(p).free>=4*1024**3,'INSUFFICIENT_WORKSPACE_DISK_4_GIB')
        for root,mf in [('EESM19/R1','r1_t7_manifest.json'),('EESM19/R1B','r1b_t7_manifest.json')]:
            d=s.read(out/root/mf);need(d['byte_identical'] and d['seeds']==[1,12345],'ACCEPTED_T7_INVALID');need(all(s.sha(out/root/q)==h for q,h in d['files'].items()),'ACCEPTED_T7_HASH_CHANGED')
        h=lock(p);s.once(dest/'DIRECTOR_ORDER_HF3.md',(HERE/'DIRECTOR_ORDER_HF3.md').read_bytes());synthetic();runkey=r.token(h,NIGHT_SHA,r.COHORT,pre.CFG,r.inventory(HERE),s.sha(out/'eesm19_download_manifest.json'),s.sha(out/'EESM19/R1/r1_t7_manifest.json'),s.sha(out/'EESM19/R1B/r1b_t7_manifest.json'));base=p/'.p2_s6_hf3_staging'/runkey[:20];pubs=[]
        for seed in (1,12345):
            folder=base/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);pub=folder/'publish';done=folder/'complete.json'
            if done.exists():need(s.read(done)==r.inventory(pub),'STAGE_MANIFEST_CONFLICT');s.log(f'P2_S6_HF3_SEED_REUSED={seed}')
            else:
                subprocess.run([sys.executable,str(HERE/'official.py'),'--project',str(p),'--stage',str(folder),'--runkey',runkey],cwd=p,env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'},check=True);s.once(done,s.jb(r.inventory(pub)))
            pubs.append(pub)
        i1,i2=map(r.inventory,pubs);need(i1==i2 and bool(i1),'T7_BYTE_MISMATCH');k=f'{len(i1)}/{len(i1)}';s.log('P2_S6_HF3_T7=PASS files='+k);target=dest/'official_anchor_sensitivity';need(s.protected(p)==before and all(s.sha(x)==v for x,v in old.items()),'PROTECTED_PREPUBLICATION_CHANGED');need(s.sha(p/'plan'/ADD)==h,'ADDENDUM_CHANGED')
        for rel in i1:s.once(target/rel,(pubs[0]/rel).read_bytes())
        s.once(target/'t7_manifest.json',s.jb({'seeds':[1,12345],'files':i1,'byte_identical':True}));
        for v in VARIANTS:
            for kind,tag in [('r1','DELTA3'),('x1','X1')]:
                d=s.read(target/v/(kind+'.json'))['endpoints'][0];values[v+'_'+tag]=f"{d['value_min']}[{d['ci_lower_min']};{d['ci_upper_min']}]"
        status,n,m=final_package(p,dest,i1,old,before)
    except Exception as ex:traceback.print_exc();s.log('P2_S6_HF3_ERROR='+str(ex));status='FAIL'
    finally:
        if before is not None:
            try:need(s.protected(p)==before and all(x.is_file() and s.sha(x)==v for x,v in old.items()),'PROTECTED_POST_CHANGED');s.log('P2_PROTECTED_POST=PASS files=2233');s.log('P2_PRIOR_ACCEPTED_UNCHANGED=YES')
            except Exception as ex:s.log(str(ex));status='FAIL'
        s.log('DOWNLOAD=NONE');s.log('R1_V4_PRIMARY=UNCHANGED');s.log('ANCHOR_CHECK=DISCREPANT');s.log('P2_S6='+status+' '+' '.join(x+'='+v for x,v in values.items())+f' ROWS={n} SOURCE_MISMATCH={m} T7={k}')
    return 0 if status=='PASS' else 40

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path);ap.add_argument('--stage',type=Path);ap.add_argument('--runkey');ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    if args.self_test:synthetic();sys.exit(0)
    if args.stage:stage(args.project.resolve(),args.stage.resolve(),args.runkey);sys.exit(0)
    sys.exit(execute(args.project.resolve()))
