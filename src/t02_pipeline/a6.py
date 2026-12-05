"""A02-T02-A6: inner-only threshold-grid extension and one-way re-sealing.

Frozen upstream P0-P3 and cached 20-feature packets are read-only. A5 predictions
are archived as opaque blobs using rename and metadata; no sealed Parquet is read.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import io
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from . import a4, a4_models as mm, a4_features as ft, p6_a5 as a5, qc_v2, stage1 as s1

TASK='NCHU_5090_A02-T02-A6'
PROTO='5d263d3fa9155acd728836eb2b8226e129b6785faee95a2c8f52c440d6ba9dc1'
A4CFG='c1eb7c67006c6ffee9f3e07dcbda9e2ccfdb574bf62430fadd8a3142ee4e7afb'
P1='ea8cc5fc28ac11be97ffed2494147534168cae5bc80d7594ce2387d21fa9d601'
P2_PREFIX='dd60beb1';P2_SUFFIX='063c'
SPLIT_PREFIX='8a7310d6';SPLIT_SUFFIX='6ecd'
OLD_P5_PREFIX='5e6f3613';OLD_P5_SUFFIX='fac9'
BANNED=re.compile(r'TST|efficiency|WASO|MAE|ICC|bias|Bland',re.I)
MODELS=('B0','M1','M2')
PROTECTED=('epoch_build_manifest.csv','windows_bidsleep.csv','window_qc_v2.csv','split_manifest.csv','sleepaccel_qc.csv')
EXPECTED_QC={'eligible_nights':242,'window_flagged_eligible':5,'cohort_ge4_participants':41,
             'cohort_ge5_participants':29,'cohort_ge4_eligible_nights':221}


def block(ok,msg):
    if not ok:raise s1.Blocked(msg)


def sha(path):return s1.sha256(Path(path))


def csv_rows(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))


def write_bytes_once(path,data):
    """Canonical binary write, deterministic across Windows/Linux; refuse divergence."""
    path=Path(path)
    block(not path.is_symlink(),'A6_UNSAFE_OUTPUT_SYMLINK: '+path.name)
    if path.exists():
        block(path.is_file() and path.read_bytes()==data,'A6_EXISTING_OUTPUT_CONFLICT: '+path.name)
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        tmp=path.with_name(path.name+'.a6_pending')
        if tmp.exists():block(tmp.is_file() and not tmp.is_symlink() and tmp.read_bytes()==data,'A6_PENDING_CONTENT_CONFLICT')
        else:
            with tmp.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    return sha(path)


def write_json_once(path,doc):
    return write_bytes_once(path,(json.dumps(doc,sort_keys=True,ensure_ascii=False,separators=(',',':'))+'\n').encode('utf8'))


def write_csv_once(path,columns,rows):
    text=io.StringIO(newline='')
    writer=csv.DictWriter(text,fieldnames=list(columns),lineterminator='\n',extrasaction='raise')
    writer.writeheader();writer.writerows(rows)
    return write_bytes_once(path,text.getvalue().encode('utf8'))


def require_hash(path,expected,label):
    path=Path(path)
    block(path.is_file() and not path.is_symlink(),'A6_REQUIRED_FILE_MISSING_OR_UNSAFE: '+label)
    digest=sha(path)
    block(digest==expected,f'A6_HASH_MISMATCH: {label} observed={digest}')
    return digest


def config_pair(project,package):
    path=project/'configs/t02_a4_config.json'
    require_hash(path,A4CFG,'A4_CONFIG')
    old=json.loads(path.read_text(encoding='utf8'))
    newpath=package/'configs/t02_a6_config.json'
    block(newpath.is_file(),'A6_PACKAGE_CONFIG_MISSING')
    new=json.loads(newpath.read_text(encoding='utf8'))
    changes={k for k in set(old)|set(new) if old.get(k)!=new.get(k)}
    block(changes=={'probability_thresholds','b0_act_quantiles'},
          'A6_CONFIG_MUST_CHANGE_EXACTLY_TWO_KEYS')
    block(new['probability_thresholds']==[round(.20+.05*i,2) for i in range(16)]+[.96,.97,.98,.99],
          'A6_PROBABILITY_GRID_NOT_APPROVED')
    block(new['b0_act_quantiles']==[round(.50+.05*i,3) for i in range(10)]+[.975,.99],
          'A6_B0_GRID_NOT_APPROVED')
    block(new['protocol_sha256']==PROTO,'A6_CONFIG_PROTOCOL_MISMATCH')
    dest=project/'configs/t02_a6_config.json'
    with newpath.open('rb') as f:payload=f.read()
    digest=write_bytes_once(dest,payload)
    return old,new,digest


def old_seal_evidence(out,pre_archive):
    """Verify file presence and sidecar metadata WITHOUT inspecting parquet bytes."""
    manifest=pre_archive/'sealed_manifest.csv'
    p6=pre_archive/'sleepaccel_sealed_manifest.csv'
    block(manifest.is_file() and p6.is_file(),'A6_PRIOR_SEAL_MANIFESTS_MISSING')
    rows=csv_rows(manifest); external=csv_rows(p6)
    block(len(rows)==15,'A6_OLD_P5_GRID_WRONG_SIZE')
    block({(r['model'],int(r['outer_fold'])) for r in rows}==
          {(m,k) for m in MODELS for k in range(5)},'A6_OLD_P5_GRID_INCOMPLETE')
    blobroot=pre_archive/'sealed'
    block(blobroot.is_dir() and not blobroot.is_symlink(),'A6_OLD_SEALED_DIRECTORY_MISSING')
    paths=set()
    for r in rows+external:
        rp=Path(r['path'])
        block(not rp.is_absolute() and '..' not in rp.parts and len(rp.parts)>=2 and rp.parts[0]=='sealed',
              'A6_UNSAFE_OLD_SEALED_PATH')
        p=pre_archive/rp;side=p.with_suffix(p.suffix+'.seal.json')
        block(p.is_file() and side.is_file() and not p.is_symlink() and not side.is_symlink(),
              'A6_OLD_SEALED_BLOB_OR_SIDECAR_MISSING')
        meta=json.loads(side.read_text(encoding='utf8'))
        block(meta.get('sha256')==r['sha256'] and meta.get('bytes')==p.stat().st_size,
              'A6_OLD_SEALED_METADATA_INCONSISTENT')
        paths.add(p.relative_to(blobroot));paths.add(side.relative_to(blobroot))
    extra={p.relative_to(blobroot) for p in blobroot.rglob('*') if p.is_file()}-paths
    block(not extra,'A6_OLD_SEALED_DIRECTORY_EXTRA_FILES_REQUIRE_REVIEW')
    return {'old_p5_manifest_sha':sha(manifest),'old_p6_manifest_sha':sha(p6),
            'old_p5_files':len(rows),'old_p6_files':len(external),
            'old_blob_count':len(rows)+len(external)}


def prior_paths(out):
    return {
      'sealed':out/'sealed',
      'sealed_manifest.csv':out/'sealed_manifest.csv',
      'sleepaccel_sealed_manifest.csv':out/'sleepaccel_sealed_manifest.csv',
      'model_selection_inner.csv':out/'model_selection_inner.csv',
      'a4_model_selection_provenance.json':out/'a4_model_selection_provenance.json',
      'a5_full_bidsleep_tuning.json':out/'a5_full_bidsleep_tuning.json',
      'a5_p7_inner_only.csv':out/'a5_p7_inner_only.csv',
      'a4_t7_baseline.json':out/'a4_t7_baseline.json'
    }


def preflight(project,shared,package):
    block(project.is_dir() and shared.is_dir(),'A6_WORKSPACE_MISSING')
    s1.check_environment()
    import importlib.metadata as md
    block(md.version('pyarrow')=='19.0.1','A6_PYARROW_PIN_MISMATCH')
    out=project/'outputs/T02';prot=project/'plan/PROTOCOL_A02_v1.3.md'
    require_hash(prot,PROTO,'PROTOCOL_V1_3')
    review=project/'reports/DIRECTOR_REVIEW_T02_2026-11-22.md'
    block(review.is_file() and not review.is_symlink(),'A6_DIRECTOR_REVIEW_FILE_NOT_FOUND')
    old_cfg,cfg,cfg_sha=config_pair(project,package)
    require_hash(out/'epoch_build_manifest.csv',P1,'P1_MANIFEST')
    hashes={name:sha(out/name) for name in PROTECTED if (out/name).is_file()}
    block(len(hashes)==len(PROTECTED),'A6_PROTECTED_SOURCE_MISSING')
    block(hashes['windows_bidsleep.csv'].startswith(P2_PREFIX) and hashes['windows_bidsleep.csv'].endswith(P2_SUFFIX),
          'A6_P2_WINDOW_HASH_UNAPPROVED')
    block(hashes['split_manifest.csv'].startswith(SPLIT_PREFIX) and hashes['split_manifest.csv'].endswith(SPLIT_SUFFIX),
          'A6_ACCEPTED_SPLIT_HASH_MISMATCH')
    stats,gates,_,_=qc_v2.aggregate(csv_rows(out/'window_qc_v2.csv'))
    block(not gates and all(stats.get(k)==v for k,v in EXPECTED_QC.items()),'A6_ACCEPTED_QC_CONFLICT')
    # The full approved old source modules MUST still be installed; no A4/A5 source edits.
    source_checks={
      'src/t02_pipeline/a4.py':'eda01b2cfd1b387ed482d33383fac9ed4bf3d74ad71b6d7bb6df1d30692a3f28',
      'src/t02_pipeline/a4_features.py':'d169366bbf3b705feebf275d87af09671ea5b55c4ae7010965c764a0134bf36c',
      'src/t02_pipeline/a4_models.py':'5aec9f509eef3904c0452614bb2d0220072ca9eea057e4bbabb016fc9b4e8973',
      'src/t02_pipeline/p6_a5.py':'826efe7ce7e765d3f290566b57bdaa3bed6ac018ab8d5715a4b9588b97b32ccc'}
    for rel,expected in source_checks.items():require_hash(project/rel,expected,rel)
    archived=out/'sealed_superseded_A5'
    if archived.exists():
        block(archived.is_dir() and not archived.is_symlink(),'A6_SUPERSEDED_DIR_UNSAFE')
        evidence=archived/'archive_provenance.json'
        block(evidence.is_file(),'A6_SUPERSEDED_ARCHIVE_PROVENANCE_MISSING')
        plan=json.loads(evidence.read_text(encoding='utf8'))
        block(plan['split_sha']==hashes['split_manifest.csv'] and plan['config_sha']==cfg_sha,
              'A6_SUPERSEDED_ARCHIVE_TOKEN_MISMATCH')
    else:
        p5=out/'sealed_manifest.csv'
        block(p5.is_file() and sha(p5).startswith(OLD_P5_PREFIX) and sha(p5).endswith(OLD_P5_SUFFIX),
              'A6_ORIGINAL_P5_MANIFEST_HASH_UNEXPECTED')
        old_seal_evidence(out,out)
        pr=out/'a4_model_selection_provenance.json'
        block(pr.is_file(),'A6_OLD_SELECTION_PROVENANCE_MISSING')
        selection=json.loads(pr.read_text(encoding='utf8'))
        block(selection['selection']['selected_model']=='M2','A6_ACCEPTED_A5_MODEL_NOT_M2')
        block(sha(out/'model_selection_inner.csv')==selection['selection_sha'],
              'A6_ACCEPTED_A5_SELECTION_HASH_CONFLICT')
    return cfg,cfg_sha,hashes


def load_split(project,cfg):
    out=project/'outputs/T02';rows=csv_rows(out/'split_manifest.csv')
    fold_by_pid={};by_pid={}
    for r in rows:
        pid=r['participant_id'];k=int(r['outer_fold'])
        block(0<=k<5,'A6_OUTER_INDEX_INVALID')
        by_pid.setdefault(pid,[]).append(r)
        if r['outer_role']=='TEST':
            block(pid not in fold_by_pid,'A6_OUTER_DUPLICATE_TEST_ID')
            fold_by_pid[pid]=k
    block(bool(by_pid) and len(rows)==len(by_pid)*5 and len(fold_by_pid)==len(by_pid),
          'A6_T3_SPLIT_ROW_COVERAGE')
    for pid,items in by_pid.items():
        block({int(r['outer_fold']) for r in items}==set(range(5)),'A6_T3_FOLD_COVERAGE')
        block(sum(r['outer_role']=='TEST' for r in items)==1,'A6_T3_ID_OVERLAP')
        for row in items:
            k=int(row['outer_fold']);expected='TEST' if k==fold_by_pid[pid] else 'TRAIN'
            block(row['outer_role']==expected,'A6_T3_ROLE_MISMATCH')
    # Verify original deterministic partition, without regenerating/writing split_manifest.
    windows,_=qc_v2.load_windows(out/'windows_bidsleep.csv')
    cnt=mm.accepted_groups(windows)
    block(set(cnt)==set(fold_by_pid),'A6_SPLIT_PARTICIPANT_SET_CONFLICT')
    block(mm.participant_folds(cnt,cfg)==fold_by_pid,'A6_SPLIT_RANDOM_SEED_CONFLICT')
    for k in range(5):
        expected_inner=mm.inner_participant_folds([p for p in fold_by_pid if fold_by_pid[p]!=k],k,cfg)
        for r in rows:
            if int(r['outer_fold'])==k:
                exp='' if r['outer_role']=='TEST' else str(expected_inner[r['participant_id']])
                block(str(r['inner_fold'])==exp,'A6_INNER_SPLIT_MISMATCH')
    return fold_by_pid


def feature_cache(project,hashes):
    # Uses A5's approved unsealed 20-feature packet validation; no P0-P3 regeneration.
    records,cache_sha=a5.load_cached_bidsleep(project,{'p2_windows':hashes['windows_bidsleep.csv']})
    return records,cache_sha


def tune_all(project,folds,records,cfg,cfg_sha,hashes,cache_sha):
    out=project/'outputs/T02';temp=out/'cache/a6_tuning';temp.mkdir(parents=True,exist_ok=True)
    results=[];models_sha=sha(Path(mm.__file__))
    for k in range(5):
        trainpeople={pid for pid in folds if folds[pid]!=k}
        outerpeople={pid for pid in folds if folds[pid]==k}
        tr=[r for r in records if r['pid'] in trainpeople]
        block(tr and len(outerpeople)>0,'A6_T8_OUTER_GROUP_EMPTY')
        inner=mm.inner_participant_folds(trainpeople,k,cfg)
        for model in MODELS:
            checkpoint=temp/f'outer{k}_{model}.json'
            token={'config':cfg_sha,'split':hashes['split_manifest.csv'],'cache':cache_sha,
                   'model_code':models_sha,'model':model,'outer':k}
            if checkpoint.exists():
                doc=json.loads(checkpoint.read_text(encoding='utf8'))
                block(doc['input']==token and doc['result']['model']==model and
                      doc['result']['outer_fold']==k,'A6_TUNE_CHECKPOINT_CONFLICT')
                result=doc['result'];reused=True
            else:
                result=mm.tune(tr,inner,model,cfg,k,outer_test=outerpeople)
                write_json_once(checkpoint,{'input':token,'result':result});reused=False
            block(result['n_folds']==4 and len(result['inner_rows'])==4,
                  'A6_INNER_TUNE_RESULT_INCOMPLETE')
            results.append(result)
            print(f'A6_P4_TUNING outer={k} model={model} reused={int(reused)}',flush=True)
    chosen,means=mm.choose_model(results,cfg)
    best=[{'outer_fold':r['outer_fold'],'model':r['model'],'params':r['params'],
           'mean_macro_f1':r['mean_macro_f1']} for r in results]
    token={'a6_config':cfg_sha,'split':hashes['split_manifest.csv'],'cache':cache_sha,
           'model_code':models_sha,'p2_windows':hashes['windows_bidsleep.csv']}
    selection={'selected_model':chosen,'model_means':means,'best':best}
    table=[]
    for r in results:
        for fold,metric in r['inner_rows']:
            table.append({'outer_fold':r['outer_fold'],'model':r['model'],'inner_fold':fold,
                          'row_kind':'VALIDATION','selected_model':chosen,
                          'mean_macro_f1':r['mean_macro_f1'],**metric,
                          'best_params':json.dumps(r['params'],sort_keys=True)})
        table.append({'outer_fold':r['outer_fold'],'model':r['model'],'inner_fold':'',
             'row_kind':'INNER_MEAN','selected_model':chosen,'mean_macro_f1':r['mean_macro_f1'],
             'accuracy':'','sensitivity':'','specificity':'','macro_f1':'',
             'f1_sleep':'','f1_wake':'','kappa':'','best_params':json.dumps(r['params'],sort_keys=True)})
    columns=['outer_fold','model','inner_fold','row_kind','selected_model','mean_macro_f1',
             'accuracy','sensitivity','specificity','macro_f1','f1_sleep','f1_wake','kappa','best_params']
    staging=temp/'model_selection_inner.csv'
    selection_sha=write_csv_once(staging,columns,table)
    write_json_once(temp/'selection_provenance.json',{'input':token,'selection_sha':selection_sha,
                                                   'selection':selection})
    print(f'A6_P4_SELECTED_MODEL={chosen} inner_selection_sha256={selection_sha}',flush=True)
    return selection,selection_sha,temp


def move_file(source,destination,expected_hash=None):
    """Idempotent same-volume rename; no overwrite, protects prior files."""
    if destination.exists():
        block(destination.is_file() and not destination.is_symlink(),
              'A6_ARCHIVED_TARGET_UNSAFE: '+destination.name)
        block(not source.exists(),'A6_ARCHIVE_DUPLICATE_ACTIVE_AND_ARCHIVED: '+destination.name)
        if expected_hash:block(sha(destination)==expected_hash,'A6_ARCHIVE_HASH_MISMATCH: '+destination.name)
        return
    block(source.is_file() and not source.is_symlink(),'A6_ARCHIVE_ORIGINAL_FILE_MISSING: '+source.name)
    if expected_hash:block(sha(source)==expected_hash,'A6_PRE_ARCHIVE_HASH_CHANGED: '+source.name)
    destination.parent.mkdir(parents=True,exist_ok=True)
    os.rename(source,destination)
    if expected_hash:block(sha(destination)==expected_hash,'A6_POST_ARCHIVE_HASH_CHANGED: '+destination.name)


def archive_old(project,hashes,cfg_sha,selection_sha,staging):
    out=project/'outputs/T02';dest=out/'sealed_superseded_A5'
    old=prior_paths(out)
    if not dest.exists():
        evidence=old_seal_evidence(out,out)
        manifest_sha=evidence['old_p5_manifest_sha']
        block(manifest_sha.startswith(OLD_P5_PREFIX) and manifest_sha.endswith(OLD_P5_SUFFIX),
              'A6_ARCHIVE_OLD_P5_HASH_REJECTED')
        plans={'split_sha':hashes['split_manifest.csv'],'config_sha':cfg_sha,
               'new_selection_sha':selection_sha,'old':evidence,
               'old_files_sha':{n:sha(p) for n,p in old.items() if n!='sealed' and p.is_file()}}
        dest.mkdir(parents=False,exist_ok=False)
        write_json_once(dest/'archive_provenance.json',plans)
    plan=json.loads((dest/'archive_provenance.json').read_text(encoding='utf8'))
    block(plan['split_sha']==hashes['split_manifest.csv'] and plan['config_sha']==cfg_sha and
          plan['new_selection_sha']==selection_sha,'A6_ARCHIVE_PLAN_CONFLICT')
    # Crucial: opaque directory rename. No sealed Parquet opened, hashed, or copied.
    if (dest/'sealed').exists():
        block(not old['sealed'].exists() and (dest/'sealed').is_dir(),'A6_ARCHIVE_SEALED_PATH_CONFLICT')
    else:
        block(old['sealed'].is_dir() and not old['sealed'].is_symlink(),
              'A6_ARCHIVE_SOURCE_SEALED_MISSING')
        os.rename(old['sealed'],dest/'sealed')
    for name,expected in plan['old_files_sha'].items():
        archived=dest/name;active=old[name]
        # Once A6 starts, its new active outputs legitimately coexist with the
        # archived A5 metadata. Never interpret A6 output as an old original.
        if archived.exists() and active.exists() and name in (
                'sealed_manifest.csv','sleepaccel_sealed_manifest.csv',
                'model_selection_inner.csv'):
            block(sha(archived)==expected and sha(active)!=expected,
                  'A6_OLD_AND_NEW_MANIFEST_IDENTICAL_OR_ARCHIVED_CORRUPTED: '+name)
            continue
        move_file(active,archived,expected)
    # All A5 manifests must be archived before activating A6 selection.
    for n in ('sealed_manifest.csv','sleepaccel_sealed_manifest.csv','model_selection_inner.csv'):
        block((dest/n).is_file(),'A6_ARCHIVE_INCOMPLETE: '+n)
        if (out/n).exists():
            block(sha(out/n)!=plan['old_files_sha'][n],
                  'A6_ARCHIVED_OLD_MANIFEST_STILL_ACTIVE: '+n)
    # Active model selection is recorded BEFORE any new sealed parquet is created.
    active_selection=out/'model_selection_inner.csv'
    if active_selection.exists():
        block(sha(active_selection)==selection_sha, 'A6_EXISTING_SELECTION_CONFLICT')
        if (staging/'model_selection_inner.csv').exists():
            block(sha(staging/'model_selection_inner.csv')==selection_sha,'A6_STAGED_SELECTION_CONFLICT')
    else:move_file(staging/'model_selection_inner.csv',active_selection,selection_sha)
    # Store A6 provenance in a new file. Old A4 provenance remains archived.
    active_provenance=out/'a6_model_selection_provenance.json'
    staged_provenance=staging/'selection_provenance.json'
    if active_provenance.exists():
        if staged_provenance.exists():
            block(active_provenance.read_bytes()==staged_provenance.read_bytes(),
                  'A6_EXISTING_PROVENANCE_CONFLICT')
        else:
            block(json.loads(active_provenance.read_text())['selection_sha']==selection_sha,
                  'A6_EXISTING_PROVENANCE_CONFLICT')
    else:move_file(staged_provenance,active_provenance,sha(staged_provenance))
    print(f'A6_SUPERSEDED_A5_ARCHIVED=PASS old_p5_manifest_sha256={plan["old"]["old_p5_manifest_sha"]} old_p6_manifest_sha256={plan["old"]["old_p6_manifest_sha"]}',flush=True)
    return plan


def seal_bidsleep(project,records,folds,selection,cfg,cfg_sha,hashes,selection_sha):
    out=project/'outputs/T02';rows=[];reused=0
    for k in range(5):
        tr=[r for r in records if folds[r['pid']]!=k]
        te=[r for r in records if folds[r['pid']]==k]
        block({r['pid'] for r in tr}.isdisjoint({r['pid'] for r in te}),'A6_T8_HELDOUT_LEAK')
        for model in MODELS:
            chosen=[p for p in selection['best'] if p['model']==model and p['outer_fold']==k]
            block(len(chosen)==1,'A6_MISSING_BEST_PARAM')
            params=chosen[0]['params']
            token={'task':TASK,'a6_config_sha':cfg_sha,'selection_sha':selection_sha,
                   'split_sha':hashes['split_manifest.csv'],'p2_windows_sha':hashes['windows_bidsleep.csv'],
                   'model':model,'outer_fold':k,'features_sha':sha(Path(ft.__file__)),
                   'models_sha':sha(Path(mm.__file__))}
            target=out/'sealed'/f'pred_{model}_fold{k}.parquet'
            side=target.with_suffix(target.suffix+'.seal.json')
            if target.exists() or side.exists():
                block(target.is_file() and side.is_file() and not target.is_symlink(),
                      'A6_P5_PARTIAL_SEAL_CONFLICT')
                doc=json.loads(side.read_text(encoding='utf8'))
                block(doc['input']==token and doc['bytes']==target.stat().st_size,
                      'A6_P5_SEALED_TOKEN_CONFLICT')
                digest=doc['sha256'];n=doc['rows'];reused+=1
            else:
                frame=a4.fitted_predict(tr,te,model,params)
                digest,_=a4.seal_once(target,frame,token);n=len(frame)
                del frame
            rows.append({'model':model,'outer_fold':k,'path':target.relative_to(out).as_posix(),
                         'sha256':digest,'rows':n,'selection_sha256':selection_sha})
        print(f'A6_P5_SEALED={k+1}/5 reused={reused}',flush=True)
    manifest_sha=write_csv_once(out/'sealed_manifest.csv',list(rows[0]),rows)
    return manifest_sha,reused,len(rows)


def full_tune(project,records,cfg,cfg_sha,cache_sha,selection_sha):
    out=project/'outputs/T02';target=out/'a6_full_bidsleep_tuning.json'
    token={'config_sha':cfg_sha,'cache_sha':cache_sha,'selection_sha':selection_sha,
           'model_code_sha':sha(Path(mm.__file__))}
    if target.exists():
        doc=json.loads(target.read_text(encoding='utf8'))
        block(doc['input']==token,'A6_P6_TUNING_CHECKPOINT_CONFLICT')
        return doc['model'],doc['params'],doc['mean_macro_f1'],True
    # Selection is fixed by inner validation, not Sleep-Accel responses.
    provenance=json.loads((out/'a6_model_selection_provenance.json').read_text(encoding='utf8'))
    selected=provenance['selection']['selected_model']
    people={r['pid'] for r in records}
    mapping=mm.inner_participant_folds(people,0,cfg,external=True)
    tuned=mm.tune(records,mapping,selected,cfg,outer_fold=5)
    doc={'input':token,'model':selected,'params':tuned['params'],'mean_macro_f1':tuned['mean_macro_f1']}
    write_json_once(target,doc)
    return selected,tuned['params'],tuned['mean_macro_f1'],False


def seal_external_one(project,pid,packet,model,params,fit,median,threshold,token):
    out=project/'outputs/T02';target=out/'sealed'/f'pred_{model}_sleepaccel_{pid}.parquet'
    side=target.with_suffix(target.suffix+'.seal.json')
    if target.exists() or side.exists():
        block(target.is_file() and side.is_file() and not target.is_symlink(), 'A6_P6_PARTIAL_SEAL')
        doc=json.loads(side.read_text(encoding='utf8'))
        block(doc['input']==token and doc['bytes']==target.stat().st_size,'A6_P6_SEALED_TOKEN_CONFLICT')
        return doc['sha256'],doc['rows'],True
    pieces=[]
    for kind,win in [('primary','watch_primary'),('sensitivity','psg_sensitivity')]:
        X=packet[kind+'_X'];time=packet[kind+'_epoch']
        if not len(time):continue
        if model=='B0':
            act=np.where(np.isfinite(X[:,0]),X[:,0],median)
            pred=mm.smooth((act<threshold).astype(np.int8),params['smoothing'])
            p=np.full(len(time),np.nan)
        else:
            p=mm.predict_lr(fit,X)
            pred=mm.smooth((p>=params['threshold']).astype(np.int8),params['smoothing'])
        pieces.append(pd.DataFrame({'participant_id':pd.Series([pid]*len(time),dtype='string'),
          'night_index':np.full(len(time),1,dtype=np.int32),'epoch_utc':np.full(len(time),np.nan),
          'window_type':pd.Series([win]*len(time),dtype='string'),'p_sleep':p.astype(float),
          'pred_sleep':pred,'epoch_relative_s':time.astype(float)}))
    block(bool(pieces),'A6_P6_NO_WINDOW_EPOCHS')
    table=pd.concat(pieces,ignore_index=True)
    block(list(table.columns)==a5.SEAL_COLUMNS,'A6_P6_SEALED_COLUMNS_DIFFER')
    target.parent.mkdir(parents=True,exist_ok=True)
    pending=target.with_suffix('.parquet.a6_pending')
    if pending.exists():raise s1.Blocked('A6_P6_UNVERIFIED_PENDING_SEAL')
    try:
        table.to_parquet(pending,index=False,engine='pyarrow',compression='zstd')
        digest=sha(pending);os.replace(pending,target)
        write_json_once(side,{'input':token,'sha256':digest,'bytes':target.stat().st_size,'rows':len(table)})
    finally:
        if pending.exists():pending.unlink()
    return digest,len(table),False


def run_p6(project,shared,records,cfg,cfg_sha,hashes,cache_sha,selection_sha):
    out=project/'outputs/T02';qc=csv_rows(out/'sleepaccel_qc.csv')
    block(len(qc)==31 and len({r['participant_id'] for r in qc})==31,'A6_P6_FROZEN_QC_INVALID')
    by_pid={r['participant_id']:r for r in qc}
    excluded=sum(int(r['excluded']) for r in qc)
    # Dataset-level exclusion decision was completed in accepted A5; unchanged here.
    block(excluded<=7,'A6_P6_EXCLUSIONS_REQUIRE_DIRECTOR')
    model,params,inner_mean,reused_tune=full_tune(project,records,cfg,cfg_sha,cache_sha,selection_sha)
    X,y=mm.training_xy(records,model)
    fit=None;median=None;threshold=None
    if model=='B0':
        threshold=mm.b0_threshold(records,params['quantile'])
        valid=X[:,0];valid=valid[np.isfinite(valid)]
        block(len(valid)>0,'A6_P6_B0_MEDIAN_UNAVAILABLE')
        median=float(np.median(valid))
    else:fit=mm.fit_lr(X,y,model,params['C'])
    sources,raw_hash=a5.source_paths(shared)
    manifest=[];reuse=0
    for k,(pid,motion,hr,label) in enumerate(sources,1):
        row=by_pid[pid]
        if int(row['excluded']):
            print(f'A6_P6_PROGRESS={k}/31 excluded=1',flush=True);continue
        accel,_=a5.read_filtered(motion,4,r'\s+')
        heart,_=a5.read_filtered(hr,2,',')
        end=a5.label_end_and_map(label,project/'outputs/T01/label_mapping_sleepaccel.csv')
        generated,packet=a5.extract_session(pid,accel,heart,end)
        block(packet is not None and not generated['excluded'],'A6_P6_ACCEPTED_QC_INCONSISTENT: '+pid)
        # Avoid any scientific outcome or reclassification on external labels.
        block(abs(float(generated['window_hours'])-float(row['window_hours']))<1e-8,
              'A6_P6_ACCEPTED_WINDOW_CHANGED: '+pid)
        token={'task':TASK,'config_sha':cfg_sha,'selection_sha':selection_sha,
               'model':model,'parameters':params,'source_motion_sha':raw_hash[(pid,'motion')],
               'source_hr_sha':raw_hash[(pid,'hr')],'source_label_sha':raw_hash[(pid,'labels')],
               'p6_qc_sha':hashes['sleepaccel_qc.csv'],'feature_cache_sha':cache_sha,
               'a5_feature_code_sha':sha(Path(a5.__file__))}
        digest,n,reused=seal_external_one(project,pid,packet,model,params,fit,median,threshold,token)
        reuse+=int(reused)
        manifest.append({'model':model,'participant_id':pid,'path':f'sealed/pred_{model}_sleepaccel_{pid}.parquet',
                         'sha256':digest,'rows':n,'clock':'seconds_since_psg_start'})
        print(f'A6_P6_PROGRESS={k}/31 excluded=0 reused={int(reused)}',flush=True)
    block(len(manifest)==31-excluded,'A6_P6_SEALED_COUNT_MISMATCH')
    msha=write_csv_once(out/'sleepaccel_sealed_manifest.csv',
          ['model','participant_id','path','sha256','rows','clock'],manifest)
    return {'model':model,'p6_tuned_params':params,'p6_inner_macro_f1':inner_mean,
            'p6_included':len(manifest),'p6_excluded':excluded,'p6_manifest_sha256':msha,
            'p6_tune_reused':reused_tune,'p6_sealed_reused':reuse}


def metrics_summary(rows):
    metric=('macro_f1','specificity','kappa')
    out=[]
    for model in MODELS:
        subset=[r for r in rows if r['model']==model and r['row_kind']=='VALIDATION']
        block(len(subset)==20,'A6_P7_INNER_METRIC_FOLD_COUNT')
        rec={'model':model,'inner_validation_folds':20}
        for m in metric:
            v=[float(r[m]) for r in subset if str(r[m]).strip() not in ('','None','nan')]
            rec[m+'_mean']=float(np.mean(v)) if v else None
            rec[m+'_denominator']=len(v)
        out.append(rec)
    return out


def report_and_p7(project,hashes,cfg_sha,cache_sha,selection,selection_sha,archive,p6,p6_issue=''):
    out=project/'outputs/T02';archive_dir=out/'sealed_superseded_A5'
    older=csv_rows(archive_dir/'model_selection_inner.csv')
    fresh=csv_rows(out/'model_selection_inner.csv')
    prior=metrics_summary(older);current=metrics_summary(fresh)
    by_prior={r['model']:r for r in prior};by_new={r['model']:r for r in current}
    comparison=[]
    for model in MODELS:
        comparison.append({'model':model,
           **{'a5_'+k:v for k,v in by_prior[model].items() if k!='model'},
           **{'a6_'+k:v for k,v in by_new[model].items() if k!='model'}})
    comparison_sha=write_csv_once(out/'a6_inner_comparison.csv',list(comparison[0]),comparison)
    boundary=[]
    for r in fresh:
        if r['row_kind']!='INNER_MEAN':continue
        params=json.loads(r['best_params']);model=r['model']
        hit=(params['quantile'] in (.50,.99)) if model=='B0' else (params['threshold'] in (.20,.99))
        boundary.append({'outer_fold':r['outer_fold'],'model':model,'parameters':json.dumps(params,sort_keys=True),
                         'new_grid_boundary':int(hit),'inner_macro_f1':r['mean_macro_f1']})
    block(len(boundary)==15,'A6_P7_BOUNDARY_FOLD_COUNT')
    boundary_sha=write_csv_once(out/'a6_parameter_grid_boundary.csv',list(boundary[0]),boundary)
    # Repackage only the previously selected inner-VALIDATION epochs; no outer scores.
    records=[]
    for r in fresh:
        if r['row_kind']!='VALIDATION':continue
        records.append({k:r[k] for k in ('outer_fold','model','inner_fold','accuracy','sensitivity',
                                         'specificity','macro_f1','f1_sleep','f1_wake','kappa')})
    metrics_sha=write_csv_once(out/'a6_p7_inner_only.csv',list(records[0]),records)
    output_names=['epoch_build_manifest.csv','windows_bidsleep.csv','window_qc_v2.csv',
          'split_manifest.csv','model_selection_inner.csv','sealed_manifest.csv',
          'sleepaccel_sealed_manifest.csv','sleepaccel_qc.csv','a6_inner_comparison.csv',
          'a6_parameter_grid_boundary.csv','a6_p7_inner_only.csv']
    if p6_issue:
        output_names.remove('sleepaccel_sealed_manifest.csv')
    allsha={n:sha(out/n) for n in output_names}
    allsha.update(protocol=PROTO,a4_config=A4CFG,a6_config=cfg_sha,
                  director_review=sha(project/'reports/DIRECTOR_REVIEW_T02_2026-11-22.md'))
    allsha.update(old_p5_manifest=archive['old']['old_p5_manifest_sha'],
                  old_p6_manifest=archive['old']['old_p6_manifest_sha'])
    pre_report=project/'reports/NCHU_5090_A02-T02-A6_EXECUTOR_REPORT.md'
    text='\n'.join([
        f'EXECUTOR REPORT | {TASK}', 'TECHNICAL_STATUS: '+('PARTIAL' if p6_issue else 'PASS'),
        'COMMAND_RUN: run_t02_a6.sh',
        'PROTOCOL_SHA256: '+PROTO,
        'A4_CONFIG_SHA256: '+A4CFG,
        'A6_CONFIG_SHA256: '+cfg_sha,
        'UPSTREAM_P0_P3_REEXECUTED: NO',
        'SPLIT_MANIFEST_SHA256: '+hashes['split_manifest.csv'],
        'SELECTED_MODEL: '+selection['selected_model'],
        'OLD_P5_SEALED_STATUS: OPAQUE_SUPERSEDED_PRESERVED',
        'P6_MODEL_SELECTED: '+(p6['model'] if p6 else 'NOT_COMPLETED'),
        'P6_INCLUDED: '+str(p6['p6_included']) if p6 else 'P6_INCLUDED: NOT_COMPLETED',
        'P6_EXCLUDED: '+str(p6['p6_excluded']) if p6 else 'P6_EXCLUDED: NOT_COMPLETED',
        'P5_A6_SEALED_MANIFEST_SHA256: '+allsha['sealed_manifest.csv'],
        'P6_A6_SEALED_MANIFEST_SHA256: '+allsha.get('sleepaccel_sealed_manifest.csv','NOT_COMPLETED'),
        'OPEN_ITEMS: '+(p6_issue or 'NONE_OBSERVED'),
        'INNER_METRIC_COMPARISON: '+json.dumps(comparison,sort_keys=True,allow_nan=False),
        'GRID_BOUNDARY_COUNTS: '+json.dumps({m:sum(int(r['new_grid_boundary']) for r in boundary if r['model']==m)
                                             for m in MODELS},sort_keys=True),
        'PER_FOLD_PARAMS_FILE: outputs/T02/a6_parameter_grid_boundary.csv',
        'SONG_COMPARATOR: NOT_RUN: no approved local adapter verified',
        'HASH_REGISTRY: '+json.dumps(allsha,sort_keys=True),
        'SEALED_OUTPUT_CONTENTS_OPENED: NO',
        'OUTER_TEST_METRIC_CALCULATED: NO',
        'LOCKED_ITEMS_UNCHANGED: VERIFIED_BY_POSTRUN_CHECK',
        'NEXT_ACTION: Director technical review; next gate unchanged',''])
    block(not BANNED.search(text),'A6_REPORT_BLINDING_TOKEN')
    write_bytes_once(pre_report,text.encode('utf8'))
    return allsha


def metadata_audit(project,hashes,archive,allhash):
    out=project/'outputs/T02'
    for n,expected in hashes.items():block(sha(out/n)==expected,'A6_UPSTREAM_SHA_CHANGED: '+n)
    archive_dir=out/'sealed_superseded_A5'
    preserved=old_seal_evidence(archive_dir,archive_dir)
    block(preserved['old_p5_manifest_sha']==archive['old']['old_p5_manifest_sha'] and
          preserved['old_p6_manifest_sha']==archive['old']['old_p6_manifest_sha'],
          'A6_SUPERSEDED_SEAL_METADATA_CHANGED')
    block(sha(archive_dir/'sealed_manifest.csv')==archive['old']['old_p5_manifest_sha'],
          'A6_ARCHIVED_P5_MANIFEST_CHANGED')
    block(sha(archive_dir/'sleepaccel_sealed_manifest.csv')==archive['old']['old_p6_manifest_sha'],
          'A6_ARCHIVED_P6_MANIFEST_CHANGED')
    for n in ('sealed_manifest.csv','sleepaccel_sealed_manifest.csv'):
        if n not in allhash:continue
        for row in csv_rows(out/n):
            rp=Path(row['path']);block(not rp.is_absolute() and '..' not in rp.parts and rp.parts[0]=='sealed',
                                      'A6_NEW_SEAL_UNSAFE_PATH')
            file=out/rp;side=file.with_suffix(file.suffix+'.seal.json')
            block(file.is_file() and side.is_file() and not file.is_symlink(),
                  'A6_SEAL_OR_SIDECAR_MISSING')
            meta=json.loads(side.read_text(encoding='utf8'))
            block(meta['sha256']==row['sha256'] and meta['bytes']==file.stat().st_size,
                  'A6_SEALED_METADATA_CONFLICT')
            # Parquet stays unopened.
    for name,expected in allhash.items():
        if name in ('protocol','a4_config','a6_config','director_review','old_p5_manifest','old_p6_manifest'):continue
        block(sha(out/name)==expected,'A6_HASH_CHANGED_AFTER_RERUN: '+name)
    for n in ('model_selection_inner.csv','sealed_manifest.csv','sleepaccel_sealed_manifest.csv',
              'a6_inner_comparison.csv','a6_parameter_grid_boundary.csv','a6_p7_inner_only.csv'):
        if n not in allhash:continue
        block(not BANNED.search((out/n).read_text(encoding='utf8')),'A6_BLINDING_FAILED: '+n)
    report=project/'reports/NCHU_5090_A02-T02-A6_EXECUTOR_REPORT.md'
    block(report.is_file() and not BANNED.search(report.read_text(encoding='utf8')),
          'A6_REPORT_BLINDING_FAILED')
    print('A6_T3_T8_DISJOINT_PARTICIPANTS=PASS',flush=True)
    print('A6_SEALED_METADATA_AUDIT=PASS',flush=True)
    print('A6_T6_BLINDING=PASS',flush=True)


def run(project,shared,package):
    cfg,cfg_sha,hashes=preflight(project,shared,package)
    source_before=a5.locked_metadata_snapshot(project,shared)
    review_before=sha(project/'reports/DIRECTOR_REVIEW_T02_2026-11-22.md')
    splits=load_split(project,cfg)
    records,cache_sha=feature_cache(project,hashes)
    block({r['pid'] for r in records}==set(splits),'A6_FEATURE_CACHE_PARTICIPANT_MISMATCH')
    selection,sel_sha,staging=tune_all(project,splits,records,cfg,cfg_sha,hashes,cache_sha)
    archive=archive_old(project,hashes,cfg_sha,sel_sha,staging)
    p5_sha,p5_reused,p5_count=seal_bidsleep(project,records,splits,selection,cfg,cfg_sha,hashes,sel_sha)
    print(f'A6_P5_COMPLETE files={p5_count} reused={p5_reused} manifest_sha256={p5_sha}',flush=True)
    p6=None;p6_issue=''
    try:
        p6=run_p6(project,shared,records,cfg,cfg_sha,hashes,cache_sha,sel_sha)
        print(f'A6_P6_COMPLETE included={p6["p6_included"]} excluded={p6["p6_excluded"]}',flush=True)
    except s1.Blocked as exc:
        p6_issue='P6_ONLY: '+str(exc)
        print('A6_P6_DIRECTOR_HANDOFF: '+str(exc),flush=True)
    allhash=report_and_p7(project,hashes,cfg_sha,cache_sha,selection,sel_sha,archive,p6,p6_issue)
    block(a5.locked_metadata_snapshot(project,shared)==source_before,'A6_FROZEN_METADATA_CHANGED')
    block(sha(project/'reports/DIRECTOR_REVIEW_T02_2026-11-22.md')==review_before,
          'A6_DIRECTOR_REVIEW_CHANGED_DURING_RUN')
    metadata_audit(project,hashes,archive,allhash)
    write_json_once(project/'outputs/T02/a6_t7_baseline.json',allhash)
    if p6_issue:
        write_json_once(project/'reports/NCHU_5090_A02-T02-A6_DIRECTOR_HANDOFF.json',
              {'task':TASK,'issue':p6_issue,'p7_status':'COMPLETE','sealed_readback':False})
        raise s1.Blocked(p6_issue+'; P7_COMPLETE')
    return {'selected_model':selection['selected_model'],'p5_files':p5_count,
            'p6_files':p6['p6_included'],'config_sha256':cfg_sha,
            'sealed_manifest_sha256':p5_sha,'p6_manifest_sha256':p6['p6_manifest_sha256']}


def rerun_audit(project,shared,package):
    cfg,cfg_sha,hashes=preflight(project,shared,package)
    out=project/'outputs/T02';base=out/'a6_t7_baseline.json'
    block(base.is_file(),'A6_T7_BASELINE_MISSING')
    saved=json.loads(base.read_text(encoding='utf8'))
    plan=json.loads((out/'sealed_superseded_A5/archive_provenance.json').read_text(encoding='utf8'))
    metadata_audit(project,hashes,plan,saved)
    # Verify the same selected model and input checkpoint without rerunning outer model fitting.
    provenance=json.loads((out/'a6_model_selection_provenance.json').read_text(encoding='utf8'))
    block(provenance['input']['a6_config']==cfg_sha and
          provenance['selection_sha']==sha(out/'model_selection_inner.csv'),
          'A6_T7_SELECTION_TOKEN_CONFLICT')
    block(sha(out/'a6_t7_baseline.json')==sha(base),'A6_T7_BASELINE_NOT_STABLE')
    print('A6_T7_RERUN_HASH_MATCH files='+str(len(saved)),flush=True)
    return saved


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=('run','rerun','preflight'))
    parser.add_argument('--project',required=True,type=Path)
    parser.add_argument('--shared',required=True,type=Path)
    parser.add_argument('--package',required=True,type=Path)
    args=parser.parse_args()
    try:
        if args.mode=='preflight':preflight(args.project,args.shared,args.package)
        elif args.mode=='run':print('A6_RUN='+json.dumps(run(args.project,args.shared,args.package),sort_keys=True),flush=True)
        else:rerun_audit(args.project,args.shared,args.package)
        return 0
    except s1.Blocked as e:
        print('TASK_BLOCKED: '+str(e),flush=True)
        if args.mode=='run':
            try:
                text='\n'.join([
                    'DIRECTOR HANDOFF | '+TASK+' | DECISION REQUIRED',
                    'Project root: '+str(args.project),
                    'Protocol: plan/PROTOCOL_A02_v1.3.md',
                    'Technical status: PARTIAL',
                    'Observed issue: '+str(e),
                    'Review: reports/NCHU_5090_A02-T02-A6_EXECUTOR_REPORT.md',
                    'Review: logs/NCHU_5090_A02-T02-A6_*.log',
                    'Locked P0-P3 and old sealed archive must remain unchanged.',
                    'Executor cannot authorize new thresholds, model changes or reference scoring.',
                    'Please issue a specific approved next action.', ''])
                block(not BANNED.search(text),'A6_HANDOFF_BLINDING')
                write_bytes_once(args.project/'reports/NCHU_5090_A02-T02-A6_DIRECTOR_HANDOFF.md',
                                 text.encode('utf8'))
            except (OSError,ValueError,s1.Blocked):pass
        return 30
    except (s1.Failed,RuntimeError,ValueError,KeyError,OSError,ImportError,TypeError) as e:
        print('TASK_FAIL: '+type(e).__name__+': '+str(e),flush=True);return 40

if __name__=='__main__':sys.exit(main())
