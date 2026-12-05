"""NCHU_5090_A02-T03-C.
EXPLORATORY (declared after unblinding on 2026-11-23).

C1 carries a mandatory upstream-feature audit before Walch computations; no algorithm
change is ever made. C2 and C3 use accepted T03/T03-B artifacts. C4 stages
code-only open-science material. No protected files are written by this module.
"""
from __future__ import annotations
import argparse,collections,csv,hashlib,io,json,os,sys,traceback,datetime as dt
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from src.t03 import inputs as i3,statistics as st,runner as t03,a2
from src.t03b import runner as b3
from . import core,open_package,baseline_det

TASK='NCHU_5090_A02-T03-C'
DECLARATION=core.DECLARATION
WALCH_COMMIT='c357a9a26bdb26c3ca0c25fe3df374fdefe92564'
SEED=20261121
NBOOT=2000


def require(v,msg):core.require(v,msg)

def sha(path):return i3.sha(path)

def csv_rows(path):return i3.rows(path)

def payload_json(doc):return (json.dumps(doc,sort_keys=True,indent=2,ensure_ascii=False,allow_nan=False)+'\n').encode('utf8')

def payload_csv(rows,columns=None):
    require(bool(rows),'OUTPUT_EMPTY_ROWS')
    fields=list(rows[0]) if columns is None else list(columns)
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields,lineterminator='\n',extrasaction='ignore');w.writeheader()
    for r in rows:w.writerow({k:('' if r.get(k) is None else r.get(k,'')) for k in fields})
    return s.getvalue().encode('utf8')

def write_once(path,data):
    path=Path(path);require(not path.is_symlink(),'SYMLINK_OUTPUT_FORBIDDEN_'+path.name)
    if path.exists():
        require(sha(path)==hashlib.sha256(data).hexdigest(),'EXISTING_OUTPUT_HASH_CONFLICT_'+path.name)
        return sha(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.t03c_pending')
    require(not temporary.exists(),'PENDING_OUTPUT_MUST_BE_INSPECTED_'+path.name)
    with temporary.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
    os.replace(temporary,path)
    return sha(path)

def protected_snapshot(project):
    project=Path(project)
    items=[]
    for d in ('outputs/T02','outputs/T03','outputs/T03B'):
        directory=project/d
        require(directory.is_dir(),'PROTECTED_DIRECTORY_MISSING_'+d)
        items.extend(p for p in directory.rglob('*') if p.is_file() or p.is_symlink())
    for path in (project/'configs').glob('*'):
        if path.is_file() and path.name!='t03c_config.json':items.append(path)
    items.append(project/'plan/PROTOCOL_A02_v1.3.md')
    entries={}
    for f in sorted(set(items)):
        require(f.is_file() and not f.is_symlink(),'PROTECTED_FILE_MISSING_OR_SYMLINK_'+str(f))
        entries[f.relative_to(project).as_posix()]=sha(f)
    return entries

def preflight(project,shared,package,cfg):
    require(cfg['task']==TASK and cfg['analysis_label']==DECLARATION,'CONFIG_TASK_OR_CLASSIFICATION')
    require(cfg['bootstrap_seed']==SEED and cfg['bootstrap_replicates']==NBOOT,'SEED_OR_BOOT_CHANGED')
    require(cfg['walch_repository_commit']==WALCH_COMMIT,'WALCH_COMMIT_NOT_PINNED')
    require(cfg['protocol_sha256']==i3.LOCKS['plan/PROTOCOL_A02_v1.3.md'],'PROTOCOL_LOCK_CONFLICT')
    for rel,expected in cfg['protected_source_hashes'].items():
        f=project/rel
        require(f.is_file() and not f.is_symlink() and sha(f)==expected,
                'ACCEPTED_SOURCE_HASH_MISMATCH_'+rel)
    for rel,digest in i3.LOCKS.items():i3.require_sha(project/rel,digest,rel)
    # Accepted-review checks use text only; no results are recomputed here.
    for rel in ('reports/DIRECTOR_REVIEW_T03_2026-11-22.md',
                'reports/DIRECTOR_REVIEW_T03B_2026-11-23.md'):
        f=project/rel
        require(f.is_file() and not f.is_symlink() and 'ACCEPTED' in f.read_text(encoding='utf8').upper(),
                'DIRECTOR_ACCEPTANCE_REVIEW_MISSING_'+f.name)
    config=json.loads((project/'configs/t03_config.json').read_text(encoding='utf8'))
    manifests,evidence=i3.preflight(project,config)
    require(len(evidence)==42,'SEALED_A6_HASH_COUNT_NOT_42')
    require((project/'logs/T03_UNSEAL_EVENT.log').is_file(),'T03_UNSEAL_EVENT_MISSING')
    # C2 may read accepted A6 sealed predictions after this hash gate, not re-fit M2.
    all_windows=csv_rows(project/'outputs/T02/windows_bidsleep.csv')
    splits=csv_rows(project/'outputs/T02/split_manifest.csv')
    by=collections.defaultdict(list)
    for r in splits:by[r['participant_id']].append(r)
    folds={}
    for pid,rows in by.items():
        require(len(rows)==5 and sum(r['outer_role']=='TEST' for r in rows)==1,'SPLIT_INVALID_'+pid)
        folds[pid]=int(next(r['outer_fold'] for r in rows if r['outer_role']=='TEST'))
    require(len(folds)==47,'OUTER_SPLIT_PEOPLE_NOT_47')
    return manifests,evidence,all_windows,splits,folds

def get_nights_catalog(project,shared,manifests,windows,splits):
    # Authorized post-unblinding reuse of active A6 predictions; every parquet verified in preflight.
    seals=i3.read_active_seals(project,manifests)
    labels=i3.load_p1_labels(project,shared,windows,csv_rows(project/'outputs/T02/epoch_build_manifest.csv'))
    cat,eligible,folds,wmap=t03.index_predictions(project,seals,splits,windows,labels)
    return cat,eligible,folds,wmap,labels,seals

def load_hgb_catalog(project,folds,labels):
    cache=project/'outputs/T03B/cache/b1b'
    # Discover the accepted filenames, not stale guesses.
    pred_files=sorted((project/'outputs/T03B').rglob('outer*_pred.csv'))
    require(len(pred_files)==5,'HGB_ACCEPTED_FIVE_OUTER_PREDICTIONS_NOT_FOUND')
    require({p.name for p in pred_files}=={f'outer{i}_pred.csv' for i in range(5)},'HGB_PREDICTION_NAMES_MISMATCH')
    rows=[]
    for f in pred_files:
        side=f.with_suffix('.json')
        require(side.is_file() and side.read_text(encoding='utf8'),'HGB_SIDECAR_MISSING')
        doc=json.loads(side.read_text(encoding='utf8'))
        require(doc['prediction_sha256']==sha(f),'HGB_PREDICTION_HASH_CONFLICT')
        rows+=csv_rows(f)
    catalog,metrics=b3.comparator_catalog(rows,folds,labels)
    return catalog,metrics

def c2_equivalence(project,cat,eligible,folds,wmap,labels):
    rows=[];to_draw={}
    main=csv_rows(project/'outputs/T03/endpoints_primary.csv')
    assert len(main)>0
    r=next((x for x in main if x['endpoint']=='DELTA3'),None)
    require(r is not None,'PRIMARY_ACCEPTED_DELTA_MISSING')
    primary_point=float(r['value_min'])
    accepted=(float(r['ci_lower_min']),float(r['ci_upper_min']))
    frame=pd.read_parquet(project/'outputs/T03/bootstrap_draws_primary.parquet',engine='pyarrow')
    require(len(frame)==2000 and 'DELTA3' in frame,'M2_ACCEPTED_BOOTSTRAP_SCHEMA')
    orig=frame['DELTA3'].to_numpy(dtype=float)
    core.compare_accepted_m2(orig,accepted)
    # Director also requested reproducing rounded (-20.68,4.10).
    core.compare_accepted_m2(orig,(-20.68,4.10),precision=.02)
    print('T03C_C2_ACCEPTED_M2_CI95_REPRODUCED=PASS',flush=True)
    rows.append(core.c2_from_draws(primary_point,orig,41,'MAIN_41_M2','T03_ACCEPTED_BOOTSTRAP'))
    to_draw['MAIN_41_M2']=orig
    accepted_sens=csv_rows(project/'outputs/T03/sensitivity.csv')
    variant=[('S1_EXPERT_GE5','M2','watch_primary','expert_label',5),
             ('S2_DREEM_GE4','M2','watch_primary','dreem_label',4),
             ('S3_DREEM_WINDOW','M2','dreem_sensitivity','expert_label',4),
             ('S5_M1','M1','watch_primary','expert_label',4),
             ('S5_B0','B0','watch_primary','expert_label',4)]
    for name,model,window,label,minn in variant:
        nights=t03.night_measurements(cat,eligible,wmap,labels,model,window,label)
        person=t03.aggregate_people(nights,minn)
        require(len(person)>0,'C2_EMPTY_COHORT_'+name)
        boot=core.boot_person_rows(person)
        values=st.primary_from_person(person)
        dr=np.asarray([d['DELTA3'] for d in boot],dtype=float)
        rows.append(core.c2_from_draws(values['DELTA3'],dr,len(person),name,
                                       'ACTIVE_A6_PREDICTIONS_PREVIOUSLY_UNBLINDED'))
        to_draw[name]=dr
        accepted_row=next((r for r in accepted_sens if r['analysis']==name and r['endpoint']=='DELTA3'),None)
        require(accepted_row is not None,'C2_ACCEPTED_SENS_MISSING_'+name)
        require(abs(values['DELTA3']-float(accepted_row['value_min']))<1e-7,
                'C2_ACCEPTED_SENS_POINT_DIFFERENCE_'+name)
        aci=np.percentile(dr,[2.5,97.5])
        require(np.allclose(aci,[float(accepted_row['ci_lower_min']),float(accepted_row['ci_upper_min'])],atol=1e-7,rtol=0),
                'C2_ACCEPTED_SENS_CI_DIFFERENCE_'+name)
        print('T03C_C2_COHORT='+name+' n='+str(len(person)),flush=True)
    # S4 window-only baseline trained on outer-train, as in the original T03.
    base=t03.night_measurements(cat,eligible,wmap,labels)
    b=baseline_det.baseline_nights(base,folds)
    person=t03.aggregate_people(b,4);require(len(person)==41,'C2_S4_MAIN_NOT_41')
    boot=core.boot_person_rows(person);dr=np.asarray([d['DELTA3'] for d in boot])
    rows.append(core.c2_from_draws(st.primary_from_person(person)['DELTA3'],dr,len(person),
                                   'S4_BASELINE_OUTERTRAIN','T03_BASELINE_FROZEN_SPLIT'))
    to_draw['S4_BASELINE_OUTERTRAIN']=dr
    accepted_row=next((r for r in accepted_sens if r['analysis']=='S4_BASELINE_OUTERTRAIN' and r['endpoint']=='DELTA3'),None)
    require(accepted_row is not None,'C2_ACCEPTED_S4_MISSING')
    ci_s4=np.percentile(dr,[2.5,97.5])
    require(abs(st.primary_from_person(person)['DELTA3']-float(accepted_row['value_min']))<1e-7 and
            np.allclose(ci_s4,[float(accepted_row['ci_lower_min']),float(accepted_row['ci_upper_min'])],atol=1e-7,rtol=0),
            'C2_S4_ACCEPTED_RESULTS_CHANGED')
    # HGB reuses accepted T03-B predictions and their hash-authenticated cache.
    hgb,hgb_metrics=load_hgb_catalog(project,folds,labels)
    accepted_b3=csv_rows(project/'outputs/T03B/comparators.csv')
    nights=t03.night_measurements(hgb,eligible,wmap,labels,model='B1b_HGB',kind='watch_primary')
    for n,name in ((4,'HGB_MAIN_41'),(5,'HGB_S1_GE5')):
        person=t03.aggregate_people(nights,n);require(len(person)==(41 if n==4 else 29),'HGB_C2_COHORT_SIZE')
        b=core.boot_person_rows(person);dr=np.asarray([x['DELTA3'] for x in b])
        existing_name='MAIN_41' if n==4 else 'S1_GE5_29'
        ar=next((x for x in accepted_b3 if x.get('model')=='B1b_HGB' and x.get('cohort')==existing_name),None)
        require(ar is not None,'C2_HGB_ACCEPTED_ROW_MISSING_'+name)
        value=st.primary_from_person(person)['DELTA3'];aci=np.percentile(dr,[2.5,97.5])
        require(abs(value-float(ar['DELTA3_min']))<1e-7 and
                np.allclose(aci,[float(ar['DELTA3_ci_low']),float(ar['DELTA3_ci_high'])],atol=1e-7,rtol=0),
                'C2_HGB_ACCEPTED_RESULT_DIFFERENCE_'+name)
        rows.append(core.c2_from_draws(value,dr,len(person),name,'T03B_ACCEPTED_HGB'))
        to_draw[name]=dr
    rows.append({'analysis':DECLARATION,'cohort':'WALCH_BEST','source':'DIRECTOR_HANDOFF_C1',
                 'status':'NOT_RUN_PENDING_C1_DIRECTOR_DECISION','n_participants':'',
                 'DELTA3_min':'','ci90_low':'','ci90_high':'','ci95_low':'','ci95_high':'',
                 'one_sided_upper95_min':'','p_bootstrap_one_sided_H0_delta_ge_15':'',
                 'margin_infimum_strict_min':'','bootstrap_replicates':''})
    return rows,to_draw

def reference_noise(project,shared,labels,eligible,output_root=None):
    from src.t03 import a2
    true=[];estimated=[];paired=[]
    for pid,night in sorted(eligible):
        record=labels[(pid,night)]
        ex=np.asarray(record['expert_label']['values'],dtype=np.int8)
        dr=np.asarray(record['dreem_label']['values'],dtype=np.int8)
        size=max(len(ex),len(dr))
        x=np.full(size,-1,dtype=np.int8);y=x.copy();x[:len(ex)]=ex;y[:len(dr)]=dr
        m=(x>=0)&(y>=0)
        true.extend(x[m].tolist());estimated.extend(y[m].tolist())
        paired.append({'participant_id':pid,'night_index':night,
                       'difference_min':float((np.sum(ex==1)-np.sum(dr==1))*.5)})
    require(len(paired)==237 and len({p['participant_id'] for p in paired})==47,
            'C3_COHORT_NOT_237_47')
    epoch=core.label_concordance(true,estimated)
    night=core.paired_reference_stats(paired)
    df=pd.DataFrame([{'participant_id':r['participant_id'],'y':r['difference_min']} for r in paired])
    point=a2.fit_lmm(df)
    require(point['converged'],'C3_LMM_POINT_NO_VALID_OPTIMIZER')
    anova=a2.anova_icc_oneway(df)
    require(abs(point['icc_lmm']-anova['icc_anova'])<=.10,'C3_LMM_ANOVA_ICC_DIFFERENCE_GT_0_10')
    checkpoint=(project if output_root is None else Path(output_root))/'outputs/T03C/cache/c3_ref_difference_bootstrap_2000.json'
    samples,ci=a2.boot_lmm(df,'t03c_reference_diff',checkpoint,n=2000,seed=20261121,
          progress=lambda i,n:print(f'T03C_C3_BOOTSTRAP={i}/{n}',flush=True))
    valid=[float(v['icc']) for v in samples if v['converged']]
    require(len(valid)>=1900,'C3_LMM_BOOTSTRAP_BELOW_95PCT')
    diag=[]
    for att in point['attempts']:
        diag.append({'analysis':DECLARATION,'model':'expert_minus_dreem','stage':'POINT',
            'method':att['method'],'converged':att['converged'],'llf':att['llf_observed'],
            'variance_person_min2':att['variance_person'],
            'variance_residual_min2':att['variance_residual'],
            'ICC':att['icc'],'valid':att['valid'],'reject_reason':att['exclusion_reason'],
            'selected':att['method']==point['method'],
            'warnings_json':json.dumps(att['warning_counts'],sort_keys=True)})
    fields=[('epoch_paired_count',epoch['n_paired_epochs'],'epochs',''),
            ('epoch_agreement',epoch['agreement'],'ratio',''),('epoch_kappa',epoch['kappa'],'ratio',''),
            ('n_nights',night['n_nights'],'nights',''),('n_participants',night['n_participants'],'people',''),
            ('night_bias_expert_minus_dreem',night['bias_min'],'min',''),
            ('night_sd_difference',night['SD_min'],'min',''),('night_MAE_difference',night['MAE_min'],'min',''),
            ('night_LoA_lower',night['LoA_lower_min'],'min',''),
            ('night_LoA_upper',night['LoA_upper_min'],'min',''),
            ('ICC_LMM_difference',point['icc_lmm'],'ratio',ci),
            ('ICC_ANOVA_difference',anova['icc_anova'],'ratio','')]
    out=[{'analysis':DECLARATION,'metric':name,'value':value,'unit':unit,
          'ci95_low':ci[0] if ci!='' else '', 'ci95_high':ci[1] if ci!='' else '',
          'n_participants':47,'n_nights':237,'bootstrap_valid':len(valid) if name=='ICC_LMM_difference' else ''}
         for name,value,unit,ci in fields]
    return out,diag

def c1_handoff(project,package):
    """Record historical audit and subsequent Director ruling; C1 remains not run."""
    return {'analysis':DECLARATION,'status':'NOT_RUN_A2_AFTER_A1',
            'repository':'https://github.com/ojwalch/sleep_classifiers',
            'commit':WALCH_COMMIT,
            'python_activity_counts':'AVAILABLE_IN_PUBLISHED_REPO',
            'circadian':'DEFAULT_COSINE_NO_MATLAB',
            'classifier_names':['Random Forest','Logistic Regression','k-Nearest Neighbors','Neural Net'],
            'historical_status':'DIRECTOR_HANDOFF_C1_WALCH_WINDOW_INDEX',
            'reason':'Director A2 rejected the scalar-index diagnosis; [0][0] returns the full index row according to the Director test. C1 is deferred until A1 passes. Upstream test on this PC not run.',
            'approval_needed':'A2 already issued; execute separately only after A1 PASS.'}


def make_figure(path,rows):
    fig,ax=plt.subplots(figsize=(11,5.4))
    good=[r for r in rows if r.get('DELTA3_min') not in ('',None)]
    good=sorted(good,key=lambda x:x['cohort'])
    for i,r in enumerate(good):
        mean=float(r['DELTA3_min'])
        lo=float(r['ci95_low']);hi=float(r['ci95_high'])
        qlo=float(r['ci90_low']);qhi=float(r['ci90_high'])
        ax.plot([lo,hi],[i,i],lw=1.6,color='0.5')
        ax.plot([qlo,qhi],[i,i],lw=4,color='0.25')
        ax.plot(mean,i,marker='o',ms=5,color='black')
    for val in (10,15,20,30):ax.axvline(val,color='0.65',ls='--',lw=.8)
    ax.axvline(0,color='black',lw=.8)
    ax.set_yticks(range(len(good)),[r['cohort'] for r in good])
    ax.set_xlabel('Δ3 (minutes): 90% and 95% participant-bootstrap intervals')
    ax.set_title('EXPLORATORY, declared after unblinding (2026-11-23)')
    ax.invert_yaxis();fig.tight_layout()
    buf=io.BytesIO();fig.savefig(buf,format='png',dpi=180,metadata={'Software':'T03C'})
    plt.close(fig)
    return write_once(path,buf.getvalue())

def execute(project,shared,package,output_root=None):
    project=Path(project).resolve();shared=Path(shared).resolve();package=Path(package).resolve()
    destination_root=project if output_root is None else Path(output_root).resolve()
    if output_root is not None:
        # A1 T7 isolation: never redirect into locked source or output trees.
        require(destination_root!=project and destination_root.is_relative_to(project/'.t03ca1_staging'),
                'A1_OUTPUT_ROOT_OUTSIDE_ISOLATED_STAGING')
    require((project/'src/t03/runner.py').is_file(),'PROJECT_CONTEXT_UNVERIFIED')
    cfg=json.loads((project/'configs/t03c_config.json').read_text(encoding='utf8'))
    before=protected_snapshot(project)
    manifests,evidence,windows,splits,folds=preflight(project,shared,package,cfg)
    print(f'T03C_PREFLIGHT=PASS frozen_files={len(before)} sealed_verified={len(evidence)}',flush=True)
    # C2 and C3 are independent of Walch. They use accepted A6 and P1 after SHA checks.
    cat,eligible,folds2,wmap,labels,seals=get_nights_catalog(project,shared,manifests,windows,splits)
    require(folds==folds2 and len(eligible)==237,'ACCEPTED_COHORT_OR_SPLIT_DIFFERENCE')
    eq,draws=c2_equivalence(project,cat,eligible,folds,wmap,labels)
    print('T03C_C2_COMPLETE='+str(len(eq)),flush=True)
    ref,diag=reference_noise(project,shared,labels,eligible,destination_root)
    print('T03C_C3_COMPLETE=PASS',flush=True)
    out=destination_root/'outputs/T03C';out.mkdir(parents=True,exist_ok=True)
    written={}
    items={'equivalence.csv':eq,'reference_noise.csv':ref,'lmm_fit_diagnostics_C.csv':diag}
    for name,rows in items.items():written['outputs/T03C/'+name]=write_once(out/name,payload_csv(rows))
    status=c1_handoff(project,package)
    # Fields remain blank for NOT_RUN; no model performance is fabricated.
    for name in ('walch_comparators.csv','walch_classifier_table.csv','walch_nights_curve.csv','walch_sleepaccel.csv'):
        models=(status['classifier_names'] if name=='walch_classifier_table.csv' else ['Walch-best'])
        data=[{'analysis':DECLARATION,'status':status['status'],
               'model':model,'value':'','reason':status['reason']} for model in models]
        written['outputs/T03C/'+name]=write_once(out/name,payload_csv(data))
    written['outputs/T03C/walch_source_audit.json']=write_once(out/'walch_source_audit.json',payload_json(status))
    figdir=destination_root/'figures/T03C';figdir.mkdir(parents=True,exist_ok=True)
    written['figures/T03C/Delta3_Equivalence_Exploratory.png']=make_figure(figdir/'Delta3_Equivalence_Exploratory.png',eq)
    # C4 creation after C2/C3 cannot alter any protected source.
    release_dir=destination_root/'release/A02_open_package'
    rel=open_package.create(project,release_dir,cfg['protocol_sha256'])
    written['release/A02_open_package/README_START_HERE.md']=sha(release_dir/'README_START_HERE.md')
    written['release/A02_open_package/protocol_lock_statement.md']=sha(release_dir/'protocol_lock_statement.md')
    written['release/A02_open_package/LICENSE_TBD']=sha(release_dir/'LICENSE_TBD')
    written['release/A02_open_package/provenance_sha256.json']=sha(release_dir/'provenance_sha256.json')
    for f in sorted(release_dir.rglob('*')):
        if f.is_file():written[f.relative_to(destination_root).as_posix()]=sha(f)
    after=protected_snapshot(project)
    require(before==after,'PROTECTED_HASHES_CHANGED')
    print(f'T03C_PROTECTED_HASHES_PRESERVED=PASS files={len(before)}',flush=True)
    report=destination_root/'reports/NCHU_5090_A02-T03C_EXECUTOR_REPORT.md'
    lines=[DECLARATION,'','# EXECUTOR REPORT | NCHU_5090_A02-T03-C','',
           'TECHNICAL_STATUS: PARTIAL_C1_DIRECTOR_HANDOFF','EXECUTION: C2/C3/C4 complete, C1 not run.', 'Version history v1 → v2: v1 archived by T03-C-A1; v2 corrects S4 order of floating-point summation only.', 'A1 correction: baseline_det.baseline_nights uses sorted outer-train participant IDs; frozen T03 remains unchanged.', 'A1 V1_ARCHIVE_MANIFEST: outputs/T03C/_superseded_v1/superseded_v1_manifest.csv', 'A1 T7 strict byte-level validation is separately recorded in outputs/T03C/t7_report.csv.',
           'PROTOCOL_SHA256: '+cfg['protocol_sha256'],
           'WALCH_REPOSITORY_COMMIT: '+WALCH_COMMIT,
           'SEED: 20261121; BOOTSTRAP: 2000 participant resamples.',
           f'PROTECTED_HASHES_UNCHANGED: YES ({len(before)} files)',
           'SEALED_A6_HASHES_VERIFIED: 42/42',
           'C2_M2_ACCEPTED_95CI_REPRODUCED: PASS',
           'C3_REFERENCE_LABEL_PAIRS: 237 nights / 47 participants',
           'C4_LICENSE: LICENSE_TBD; published: NO',
           'C1_WALCH_STATUS: '+status['status'],
           'C1_REASON: '+status['reason'],'',
           '### C2 Equivalence summary']
    for r in eq:
        lines.append(f"- {r['cohort']}: Δ3={r.get('DELTA3_min','')}, CI90=[{r.get('ci90_low','')},{r.get('ci90_high','')}], CI95=[{r.get('ci95_low','')},{r.get('ci95_high','')}], bootstrap p={r.get('p_bootstrap_one_sided_H0_delta_ge_15','')}")
    lines+=['','### C3 Reference Noise']
    lines.extend(f"- {r['metric']}: {r['value']} {r['unit']}" for r in ref)
    lines+=['','### Files created, SHA256']
    for relpath,digest in sorted(written.items()):lines.append(f'- `{relpath}`: `{digest}`')
    lines+=['','NEXT_ACTION: DIRECTOR HANDOFF; C1 A2 issued separately and gated on A1 PASS.',
            'Existing T02/T03/T03B primary endpoints and trained-model outputs were not modified.','']
    written['reports/'+report.name]=write_once(report,'\n'.join(lines).encode('utf8'))
    handoff=destination_root/'reports/NCHU_5090_A02-T03C_DIRECTOR_HANDOFF.md'
    hand=['# DIRECTOR HANDOFF | NCHU_5090_A02-T03-C | C1 SOURCE FEATURE AUDIT','',DECLARATION,'',
          'PROJECT: NCHU_5090_A02','TASK: T03-C',
          'WALCH_PINNED_COMMIT: '+WALCH_COMMIT,
          'OBSERVED: The published Python activity-count path exists; MATLAB not required for counts.',
          'HISTORICAL DIAGNOSIS: scalar-index claim rejected by Director A2; the Director demonstrated the full index row.',
          'GATE: C1 not executed in A1; upstream code must remain unchanged.',
          'NEXT: A2 mandatory upstream window test after A1 PASS.',
          'C2 C3 C4: computed independently and report available.',
          'No C1 performance results were generated.','']
    written['reports/'+handoff.name]=write_once(handoff,'\n'.join(hand).encode('utf8'))
    manifest=[{'path':p,'sha256':h} for p,h in sorted(written.items())]
    write_once(out/'t03c_output_sha256_manifest.csv',payload_csv(manifest))
    # Rerun deterministic audit of all currently written files.
    for row in manifest:require(sha(destination_root/row['path'])==row['sha256'],'FINAL_MANIFEST_MISMATCH_'+row['path'])
    require(before==protected_snapshot(project),'T03C_PROTECTED_POST_AUDIT_MISMATCH')
    print(f'T03C_OUTPUT_HASH_AUDIT=PASS files={len(manifest)}',flush=True)
    print('T03C_C2_C3_C4_COMPLETED=PASS',flush=True)
    print('T03C_C1_WALCH=DEFERRED_A2',flush=True)
    raise core.Blocked('T03C_C1_REQUIRES_DIRECTOR_DECISION; C2_C3_C4_COMPLETED')

def main(argv=None):
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True)
    p.add_argument('--shared',type=Path,required=True);p.add_argument('--package',type=Path,required=True)
    p.add_argument('--output-root',type=Path,default=None)
    a=p.parse_args(argv)
    try:
        execute(a.project,a.shared,a.package,a.output_root)
    except core.Blocked as exc:
        print('TASK_BLOCKED: '+str(exc),flush=True);return 30
    except (i3.Blocked,Exception) as exc:
        if isinstance(exc,i3.Blocked):print('TASK_BLOCKED: '+str(exc),flush=True);return 30
        traceback.print_exc();print('TASK_FAIL: T03C_EXECUTOR_EXCEPTION='+type(exc).__name__,flush=True);return 40
    return 0

if __name__=='__main__':sys.exit(main())
