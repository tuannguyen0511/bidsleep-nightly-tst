"""Locked input validation and one-way unseal boundary for NCHU_5090_A02-T03."""
from __future__ import annotations
import csv,datetime as dt,hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.io import loadmat

LOCKS={
 'plan/PROTOCOL_A02_v1.3.md':'5d263d3fa9155acd728836eb2b8226e129b6785faee95a2c8f52c440d6ba9dc1',
 'outputs/T02/sealed_manifest.csv':'437ad26b3903c8deba2d251cad494dfb428cb55dc5daebfb0a2c953e17f9b626',
 'outputs/T02/sleepaccel_sealed_manifest.csv':'d2b82c6f01ed781ead015919ea79dd8d32289ad067b7ef2360d18dd11b072bfe',
 'outputs/T02/windows_bidsleep.csv':'dd60beb1bda3eb9ad0f184db40e277163aa75b98b5aaad12c5a73f35f0a8063c',
 'outputs/T02/window_qc_v2.csv':'b00d31b5187c0c7481a6daab40c5eb07a350d6b2082d64c70cbfc886429c42a2',
 'outputs/T02/split_manifest.csv':'8a7310d61d950c89fdafe7b14cf781d39836ba62ee65319b6806208857d86ecd',
 'outputs/T02/sleepaccel_qc.csv':'6fda1320de6e77d7a0c9fef44e4dd7b47e9d8354d754f937dffb9e7b0fc74fdc',
 'configs/t02_a6_config.json':'fde91f8aad73add98c7b9510ec4858fb0ef8bedac4a9c8adc2d778bc68df51e5',
 'outputs/T02/epoch_build_manifest.csv':'ea8cc5fc28ac11be97ffed2494147534168cae5bc80d7594ce2387d21fa9d601',
}

class Blocked(RuntimeError):pass

def ensure(cond,msg):
    if not cond:raise Blocked(msg)

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for part in iter(lambda:f.read(4*1024*1024),b''):h.update(part)
    return h.hexdigest()

def rows(path):
    with Path(path).open('r',encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))

def require_sha(path,want,label):
    path=Path(path)
    ensure(path.is_file() and not path.is_symlink(),'T03_INPUT_MISSING_OR_SYMLINK: '+label)
    got=sha(path)
    ensure(got==want,'T03_HASH_MISMATCH: '+label+' got='+got+' expected='+want)
    return got

def safe_path(root,s):
    ensure(isinstance(s,str) and s and not ('\\' in s or '\x00' in s or ':' in s),'T03_BAD_MANIFEST_PATH')
    parts=s.split('/')
    ensure(not s.startswith('/') and all(p and p not in ('.','..') for p in parts) and parts[0]=='sealed',
           'T03_BAD_SEALED_PATH')
    dst=root.joinpath(*parts)
    ensure(dst.is_file() and not dst.is_symlink(),'T03_SEALED_FILE_MISSING_OR_SYMLINK: '+s)
    return dst

def preflight(project,config):
    project=Path(project);out=project/'outputs/T02'
    for rel,h in LOCKS.items():require_sha(project/rel,h,rel)
    review=project/'reports/DIRECTOR_REVIEW_T02_2026-11-22.md'
    ensure(review.is_file() and not review.is_symlink(),'T03_ACCEPTED_DIRECTOR_REVIEW_MISSING')
    review_text=review.read_text(encoding='utf8').upper()
    ensure('ACCEPTED' in review_text and not any(s in review_text for s in ('T02 NOT ACCEPTED','T02: REJECTED','STATUS: REJECTED')),
           'T03_DIRECTOR_REVIEW_NOT_MARKED_ACCEPTED')
    a6=json.loads((project/'configs/t02_a6_config.json').read_text(encoding='utf8'))
    ensure(a6['protocol_sha256']==LOCKS['plan/PROTOCOL_A02_v1.3.md'],'T03_A6_PROTOCOL_CONFLICT')
    ensure(config['selected_model']=='M2' and config['n_bootstrap']==2000 and
           config['seed_bootstrap']==20261121,'T03_FROZEN_CONFIG_CONFLICT')
    manifests={}
    for name,count in [('sealed_manifest.csv',15),('sleepaccel_sealed_manifest.csv',27)]:
        entries=rows(out/name)
        ensure(len(entries)==count,'T03_SEALED_MANIFEST_SIZE: '+name)
        manifests[name]=entries
    grid={(r['model'],int(r['outer_fold'])) for r in manifests['sealed_manifest.csv']}
    ensure(grid=={(m,k) for m in ('B0','M1','M2') for k in range(5)},'T03_P5_MODEL_FOLD_GRID_INVALID')
    ensure(len({r['participant_id'] for r in manifests['sleepaccel_sealed_manifest.csv']})==27 and
           all(r['model']=='M2' for r in manifests['sleepaccel_sealed_manifest.csv']),
           'T03_P6_ACTIVE_MODEL_OR_COUNT_INVALID')
    provenance=out/'a6_model_selection_provenance.json'
    selection_file=out/'model_selection_inner.csv'
    ensure(provenance.is_file() and selection_file.is_file() and not provenance.is_symlink(),
           'T03_A6_MODEL_SELECTION_PROVENANCE_MISSING')
    selected=json.loads(provenance.read_text(encoding='utf8'))
    ensure(selected['selection']['selected_model']=='M2' and
           selected['selection_sha']==sha(selection_file),
           'T03_A6_SELECTED_MODEL_OR_SELECTION_HASH_MISMATCH')
    qc=rows(out/'sleepaccel_qc.csv')
    ensure(len(qc)==31 and sum(int(r['excluded']) for r in qc)==4,'T03_ACCEPTED_SLEEPACCEL_QC_MISMATCH')
    included={r['participant_id'] for r in qc if not int(r['excluded'])}
    ensure({r['participant_id'] for r in manifests['sleepaccel_sealed_manifest.csv']}==included,
           'T03_P6_INCLUDED_QC_MISMATCH')
    # All sealed SHA-256 are verified BEFORE the first pandas parquet reader is invoked.
    evidence=[];paths=set()
    for name in ('sealed_manifest.csv','sleepaccel_sealed_manifest.csv'):
        for row in manifests[name]:
            rel=row['path'];ensure(rel not in paths,'T03_DUPLICATE_SEALED_PATH');paths.add(rel)
            p=safe_path(out,rel)
            ensure(len(row['sha256'])==64,'T03_BAD_SHA256_TEXT')
            got=require_sha(p,row['sha256'],rel)
            side=p.with_suffix(p.suffix+'.seal.json')
            ensure(side.is_file() and not side.is_symlink(),'T03_SIDECAR_MISSING: '+rel)
            mark=json.loads(side.read_text(encoding='utf8'))
            ensure(mark['sha256']==got and mark['bytes']==p.stat().st_size and
                   mark['rows']==int(row['rows']),'T03_SIDECAR_CONFLICT: '+rel)
            evidence.append({'path':'outputs/T02/'+rel,'sha256':got,'rows':int(row['rows'])})
    return manifests,evidence


def unseal_event(project,evidence):
    path=Path(project)/'logs/T03_UNSEAL_EVENT.log'
    path.parent.mkdir(parents=True,exist_ok=True)
    static={'task':'NCHU_5090_A02-T03','files':evidence,'first_parquet_decode_authorized':True}
    if path.exists():
        ensure(path.is_file() and not path.is_symlink(),'T03_UNSEAL_EVENT_PATH_UNSAFE')
        doc=json.loads(path.read_text(encoding='utf8'))
        ensure(all(doc.get(k)==v for k,v in static.items()),'T03_PREVIOUS_UNSEAL_EVENT_CONFLICT')
        return doc
    event={'time_utc':dt.datetime.now(dt.timezone.utc).isoformat(timespec='seconds'),**static}
    payload=(json.dumps(event,sort_keys=True,ensure_ascii=False,indent=2)+'\n').encode('utf8')
    # Exclusive creation. Event exists before first parquet decode.
    with path.open('xb') as f:f.write(payload);f.flush();os.fsync(f.fileno())
    return event


def load_p1_labels(project,shared,window_rows,manifest_rows):
    """Recover native reference label spans; P1 padded -1 outside native span."""
    t01={ (r['participant_id'],int(r['night_index'])):r for r in rows(project/'outputs/T01/night_manifest_bidsleep.csv')}
    cachemap={ (r['participant_id'],int(r['night_index'])):r for r in manifest_rows}
    registry=__import__('src.t02_pipeline.stage1',fromlist=['checksum_table']).checksum_table(
        shared/'raw/BIDSleep_v1.0.1/SHA256SUMS.txt')
    mapper=__import__('src.t02_pipeline.stage1',fromlist=['map_labels']).map_labels
    maprows=rows(project/'outputs/T01/label_mapping_bidsleep.csv')
    mapping={(r['label_source'],r['raw_code']):r['mapped_category'] for r in maprows}
    from scipy.io import loadmat
    output={}
    for i,w in enumerate(window_rows,1):
        pid=w['participant_id'];night=int(w['night_index']);key=(pid,night)
        ensure(key in t01 and key in cachemap,'T03_P1_NIGHT_KEY_MISSING')
        info=cachemap[key]
        ensure(w['valid_expert']==t01[key]['valid_expert'] and
               w['valid_dreem']==t01[key]['valid_dreem'],
               'T03_T01_P2_NIGHT_VALIDITY_DIFFERENCE')
        p=project/'outputs/T02/cache'/info['cache_file']
        require_sha(p,info['cache_sha256'],'P1_'+pid+'_'+str(night))
        labelrel=f"{pid}/{t01[key]['source_night_folder']}/labels.mat"
        ensure(labelrel in registry,'T03_RAW_LABEL_NOT_REGISTERED')
        raw=shared/'raw/BIDSleep_v1.0.1/extracted'/labelrel
        require_sha(raw,registry[labelrel],'RAW_LABEL_'+pid+'_'+str(night))
        labelmat=loadmat(raw,variable_names=['expert_label','dreem_label'])
        with np.load(p,allow_pickle=False) as cache:
            ts=np.asarray(cache['epoch_start_utc'],dtype=float)
            ex=np.asarray(cache['expert_label'],dtype=np.int8)
            dr=np.asarray(cache['dreem_label'],dtype=np.int8)
        ensure(len(ts)>0 and len(ts)==len(ex)==len(dr) and np.all(np.diff(ts)==30.),'T03_P1_EPOCH_GRID_INVALID')
        native={}
        for col,code,cached in [('expert_label','expert_label',ex),('dreem_label','dreem_label',dr)]:
            orig=np.asarray(labelmat[col],dtype=float).ravel()
            mapped=mapper(orig,mapping,code)
            ensure(len(orig)<=len(ts) and np.array_equal(mapped,cached[:len(orig)]) and
                   np.all(cached[len(orig):]==-1),'T03_NATIVE_LABEL_SPAN_DIFFERENT: '+pid)
            native[col]={'values':mapped,'span':len(mapped)}
        output[key]={'time':ts,**native}
        if i%50==0 or i==len(window_rows):print(f'T03_P1_LABEL_VERIFIED={i}/{len(window_rows)}',flush=True)
    return output


def read_active_seals(project,manifests):
    """Only call after preflight verifies ALL sealed hashes and unseal_event persisted."""
    root=project/'outputs/T02';result={'BIDSleep':{},'Sleep-Accel':{}}
    for row in manifests['sealed_manifest.csv']:
        p=safe_path(root,row['path'])
        frame=pd.read_parquet(p,engine='pyarrow')
        req={'participant_id','night_index','epoch_utc','window_type','p_sleep','pred_sleep'}
        ensure(req==set(frame.columns) and len(frame)==int(row['rows']),'T03_BIDSLEEP_SEALED_SCHEMA')
        ensure(np.isin(frame['pred_sleep'].to_numpy(),[0,1]).all(),'T03_BIDSLEEP_PRED_CLASS')
        model=row['model'];fold=int(row['outer_fold'])
        result['BIDSleep'][(model,fold)]=frame
        print(f'T03_UNSEALED_BIDSLEEP={len(result["BIDSleep"])}/15',flush=True)
    for row in manifests['sleepaccel_sealed_manifest.csv']:
        frame=pd.read_parquet(safe_path(root,row['path']),engine='pyarrow')
        req={'participant_id','night_index','epoch_utc','window_type','p_sleep','pred_sleep','epoch_relative_s'}
        ensure(req==set(frame.columns) and len(frame)==int(row['rows']),'T03_SLEEPACCEL_SEALED_SCHEMA')
        ensure(set(frame['participant_id'].astype(str))=={row['participant_id']} and
               np.isin(frame['pred_sleep'].to_numpy(),[0,1]).all(),'T03_SLEEPACCEL_SEAL_CONTENT')
        result['Sleep-Accel'][row['participant_id']]=frame
        if len(result['Sleep-Accel'])%5==0 or len(result['Sleep-Accel'])==27:
            print(f'T03_UNSEALED_SLEEPACCEL={len(result["Sleep-Accel"])}/27',flush=True)
    return result
