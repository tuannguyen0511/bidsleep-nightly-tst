"""P2-S2: freeze the accepted cohort, verify locked M2 input compatibility.
No real stage labels are decoded and no real outcomes are calculated.
This is a partial S2 delivery: the requested M2 refit is not feasible on
acceleration-only input without changing the locked model definition.
"""
from __future__ import annotations
import argparse, csv, hashlib, importlib, json, os, re, sys, tempfile, traceback
from collections import defaultdict
from pathlib import Path, PurePosixPath
import numpy as np
import s1d as a

HERE=Path(__file__).resolve().parent
V4CSV='73448dab42b6840fdebbc2facba9300f4c2001cec9a0d1f15c29bedc1a7f6f9b'
V4JSON='6a7d6b4cedb02ecb98a67abac35b94df81d681417cff6e9ccc9a111d51d11879'
CFG='fde91f8aad73add98c7b9510ec4858fb0ef8bedac4a9c8adc2d778bc68df51e5'
COHORT_FIELDS=['subject','session','scorer1_files','scorer2_files','acti_files','scoring_anchor','overlap_fraction','anchor_method','audit_v4_csv_sha256','R1_LABEL']
DROP_FIELDS=['subject','session','night_qualifies','overlap_fraction','anchor_failure_reason','audit_notes']

def need(b,m): a.need(b,m)
def log(s): a.log(s)
def sha(p): return a.sha(p)
def hashb(b): return hashlib.sha256(b).hexdigest()
def once(p,b):
    if p.exists():
        need(p.is_file() and not p.is_symlink() and p.read_bytes()==b,'WRITE_ONCE_CONFLICT '+str(p));return
    p.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f:
        tmp=Path(f.name);f.write(b);f.flush();os.fsync(f.fileno())
    try:
        # Hard link provides no-overwrite semantics on NTFS and POSIX.
        os.link(tmp,p)
    except FileExistsError:
        need(p.read_bytes()==b,'WRITE_ONCE_CONFLICT '+str(p))
    finally: tmp.unlink()

def module_check(root):
    for ref in sorted((HERE/'reference/src/t02_pipeline').glob('*.py')):
        p=root/'src/t02_pipeline'/ref.name
        need(p.is_file() and sha(p)==sha(ref),'LOCKED_MODULE_MISMATCH '+ref.name)
    sys.path.insert(0,str(root));
    ft=importlib.import_module('src.t02_pipeline.a4_features')
    mm=importlib.import_module('src.t02_pipeline.a4_models')
    st=importlib.import_module('src.t02_pipeline.stage1')
    need(len(ft.FEATURES)==20 and ft.M1_INDICES==list(range(12)) and ft.M2_INDICES==list(range(20)),'FEATURE_SCHEMA_MISMATCH')
    need(all(x.startswith('hr_rel_') for x in ft.FEATURES[12:]),'HR_SCHEMA_MISMATCH')
    return ft,mm,st

def cohort(rows,hash_csv,expected_people,expected_nights,expected_eligible):
    groups=defaultdict(dict)
    for row in rows:
        s=str(row['subject']);j=str(row['session'])
        need(j in ('001','002','003','004') and j not in groups[s],'INVALID_AUDIT_KEY '+s+'/'+j)
        need(isinstance(row['qualifies'],bool),'AUDIT_QUALIFIES_TYPE')
        if row['qualifies']:
            need(row['anchor_method']=='CONSENSUS' and row['scoring_anchor'] and row['acti_files'] and row['scorer1_files'] and row['overlap_fraction']>=.8,'QUALIFYING_ROW_INCONSISTENT '+s+'/'+j)
        groups[s][j]=row
    need(len(groups)==expected_people and len(rows)==expected_nights and all(len(v)==4 for v in groups.values()),'AUDIT_COHORT_GEOMETRY')
    eligible=[s for s,g in sorted(groups.items()) if all(r['qualifies'] for r in g.values())]
    need(len(eligible)==expected_eligible,'AUDIT_ELIGIBILITY_COUNT')
    accepted=[];dropped=[]
    for s,g in sorted(groups.items()):
        for j,r in sorted(g.items()):
            if s in eligible:
                accepted.append({**{k:r[k] for k in COHORT_FIELDS[:-2]},'audit_v4_csv_sha256':hash_csv,'R1_LABEL':'PRESPECIFIED'})
            else:
                dropped.append(dict(subject=s,session=j,night_qualifies=r['qualifies'],overlap_fraction=r.get('overlap_fraction'),anchor_failure_reason=r.get('anchor_failure_reason'),audit_notes=r.get('audit_notes')))
    return accepted,dropped

def probe(ft,mm,st):
    # Two subjects x four nights. Exercise the real feature constructor and
    # the exact frozen training failure rather than simulating a substitute model.
    records=[];labels=[]
    t=np.arange(60,dtype=float)*30
    for p in range(2):
        for j in range(4):
            act=.05+.02*np.sin(t/300+j+p);dz=2+np.cos(t/180+p)
            _,X,_,_=ft.feature_packet(t,act,dz,np.full(len(t),np.nan),0,1800)
            records.append(X);labels.append((np.arange(len(t))%2).astype(np.int8))
    X=np.concatenate(records);y=np.concatenate(labels)
    missing=[ft.FEATURES[i] for i in np.flatnonzero(~np.isfinite(X).any(axis=0))]
    need(len(missing)==6 and all('hr_rel_' in x and not x.endswith('_missing') for x in missing),'EXPECTED_HR_FEATURE_FAILURE_NOT_REPRODUCED')
    try:mm.fit_lr(X,y,'M2',.1)
    except st.Blocked as e:need(str(e)=='OUTER_OR_INNER_TRAIN_ALL_MISSING_FEATURE','UNEXPECTED_M2_FAILURE '+str(e))
    else:raise RuntimeError('UNEXPECTED_M2_FIT_SUCCESS')
    # Control with finite HR: identical code and feature schema can train.
    _,Y,_,_=ft.feature_packet(t,act,dz,60+np.sin(t/270),0,1800)
    fitted=mm.fit_lr(Y,labels[0],'M2',.1)
    need(np.isfinite(mm.predict_lr(fitted,Y)).all(),'FINITE_HR_CONTROL_FAILED')
    return missing

def synthetic(root):
    ft,mm,st=module_check(root);missing=probe(ft,mm,st)
    rows=[]
    for p in ('001','002'):
        for j in ('001','002','003','004'):
            rows.append(dict(subject=p,session=j,qualifies=True,anchor_method='CONSENSUS',scoring_anchor='2020-01-01T00:00:00.000',acti_files='fake.tsv.gz',scorer1_files='s1.tsv',scorer2_files='s2.tsv',overlap_fraction=.99))
    c,d=cohort(rows,'synthetic',2,8,2);need(len(c)==8 and not d,'SYNTHETIC_COHORT')
    c2,d2=cohort(rows[::-1],'synthetic',2,8,2);need(c==c2 and d==d2,'SYNTHETIC_ORDER')
    rows[-1]['qualifies']=False; c,d=cohort(rows,'synthetic',2,8,1);need(len(c)==4 and len(d)==4,'SYNTHETIC_DROP')
    with tempfile.TemporaryDirectory() as td:
        p=Path(td)/'cohort.csv';b=a.csvb(c,COHORT_FIELDS);once(p,b);once(p,b)
        try:once(p,b'bad')
        except RuntimeError:pass
        else:raise RuntimeError('SYNTHETIC_WRITE_ONCE_FAILURE')
    log('P2_S2_SYNTHETIC_COHORT=PASS subjects=2 nights=8')
    log('P2_S2_SYNTHETIC_M2_COMPATIBILITY_GATE=PASS missing='+','.join(missing))
    log('P2_S2_SYNTHETIC_FINITE_HR_CONTROL=PASS')
    log('P2_S2_SYNTHETIC_FULL_R1_E2E=NOT_RUN_M2_INPUT_INCOMPATIBLE')
    return missing

def safe(root,rel):
    q=PurePosixPath(rel);need(not q.is_absolute() and '..' not in q.parts and '\\' not in rel and ':' not in rel,'UNSAFE_PATH '+rel)
    p=root/rel;need(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve()),'MISSING_OR_UNSAFE '+rel);return p

def accepted_c(p):
    mf=p/'outputs/T03C/t03c_output_sha256_manifest.csv';out={mf:sha(mf)}
    with mf.open(encoding='utf-8-sig',newline='') as f:
        for r in csv.DictReader(f):
            rel=r['path'];
            if not rel.startswith(('outputs/T03C/','figures/T03C/')):continue
            q=safe(p,rel);need(sha(q)==r['sha256'],'T03C_HASH_MISMATCH '+rel);out[q]=r['sha256']
    need(len(out)>1,'T03C_EMPTY_MANIFEST');return out

def metadata(root,accepted,objects):
    verified={x['path'] for x in objects};rows=[]
    for r in accepted:
        rel=r['acti_files'];need(rel in verified and ';' not in rel,'ACTI_NOT_VERIFIED '+rel)
        m,used=a.sidecar(root,safe(root,rel),'acti');cols=m.get('Columns');need(isinstance(cols,list) and bool(cols),'ACTI_COLUMNS_MISSING '+rel)
        need(all(x in [str(c).strip().lower() for c in cols] for x in ('xacc','yacc','zacc')),'ACTI_AXES_MISSING '+rel)
        hr=[str(c) for c in cols if re.search(r'(^|[^a-z])(hr|bpm|pulse|ppg)([^a-z]|$)|heart.?rate',str(c),re.I)]
        rows.append(dict(subject=r['subject'],session=r['session'],acti_files=rel,columns=json.dumps(cols,ensure_ascii=False),metadata_files=';'.join(used),sampling_hz=m.get('SamplingFrequency'),hr_columns=json.dumps(hr),wearable_hr_present=bool(hr)))
    return rows

META_FIELDS=['subject','session','acti_files','columns','metadata_files','sampling_hz','hr_columns','wearable_hr_present']

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path);parser.add_argument('--self-test',action='store_true');parser.add_argument('--code-root',type=Path,default=HERE/'reference');args=parser.parse_args()
    if args.self_test:synthetic(args.code_root.resolve());return 0
    p=args.project.resolve();before=None;old=None;rc=40;n='NA';reason='TECHNICAL_FAILURE';outcome='NONE';
    try:
        missing=synthetic(p)
        before=a.preflight(p);planhash=a.plan_check(p);out=p/'outputs/P2';raw=p.parent/'Shared_Data/raw/EESM19_ds005185'
        old=a.hashes(p,out,raw);old.update(accepted_c(p));
        csv4=out/'eesm19_audit_v4.csv';json4=out/'eesm19_audit_v4.json';need(sha(csv4)==V4CSV and sha(json4)==V4JSON,'AUDIT_V4_HASH_MISMATCH');old.update({csv4:V4CSV,json4:V4JSON})
        add=p/'plan/P2_ADDENDUM_ANCHOR.md';need(add.read_bytes()==a.ADDENDUM_V11,'ANCHOR_ADDENDUM_V11_MISMATCH');old[add]=sha(add)
        cfg=p/'configs/t02_a6_config.json';need(sha(cfg)==CFG,'A6_CONFIG_HASH_MISMATCH')
        d=a.read_json(json4);s=d['summary'];rows=d['rows'];need(s['plan_sha256']==planhash and s['anchor_addendum_sha256']==sha(add) and s['status']=='PASS' and s['R1_LABEL']=='PRESPECIFIED' and s['subjects_with_four_qualified_nights']==19 and s['qualified_nights']==79,'AUDIT_V4_SUMMARY_MISMATCH')
        need(a.csvb(rows,a.FIELDS)==csv4.read_bytes(),'AUDIT_V4_CSV_JSON_DISAGREE')
        c,dropped=cohort(rows,V4CSV,20,80,19);n=len(c)//4;need(len(c)==76 and len(dropped)==4 and sum(not r['night_qualifies'] for r in dropped)==1,'AUDIT_V4_DROP_COUNT')
        objects=a.raw_check(raw,out);need(len(objects)==326,'RAW_COUNT_MISMATCH')
        dest=out/'EESM19';cb=a.csvb(c,COHORT_FIELDS);db=a.csvb(dropped,DROP_FIELDS)
        need(a.protected(p)==before and all(sha(x)==h for x,h in old.items()),'PREPUBLICATION_PROTECTED_MISMATCH')
        once(dest/'r1_cohort.csv',cb);once(dest/'r1_cohort_excluded.csv',db)
        once(dest/'r1_cohort_checkpoint.json',a.jsonb({'audit_csv_sha256':V4CSV,'audit_json_sha256':V4JSON,'cohort_sha256':hashb(cb),'excluded_sha256':hashb(db),'n_subjects':n,'n_nights':len(c),'R1_LABEL':'PRESPECIFIED'}))
        log('P2_S2_COHORT_FROZEN=PASS N=19 NIGHTS=76 SHA256='+hashb(cb))
        for r in dropped:
            if not r['night_qualifies']:log('P2_S2_EXCLUDED='+json.dumps(r,sort_keys=True,ensure_ascii=False))
        m=metadata(raw,c,objects);mb=a.csvb(m,META_FIELDS);once(dest/'r1_input_metadata.csv',mb)
        reason='M2_REQUIRES_WEARABLE_HR_NOT_AVAILABLE' if not any(x['wearable_hr_present'] for x in m) else 'M2_WEARABLE_HR_MAPPING_NOT_VERIFIED'
        evidence={'status':'BLOCKED','reason':reason,'required_model':'M2','motion_features':12,'hr_features':8,'training_all_missing_features':missing,'wearable_hr_column_present_nights':sum(x['wearable_hr_present'] for x in m),'eligible_nights':len(m),'input_metadata_sha256':hashb(mb),'locked_a6_config_sha256':CFG,'locked_protocol_sha256':a.PROTO,'cohort_sha256':hashb(cb),'transfer':'NOT_RUN_INPUT_INCOMPATIBLE','refit':'NOT_RUN','units_qc':'NOT_RUN','full_r1_e2e':'NOT_RUN','delta3':'NOT_RUN','R3':'NOT_RUN','T7':'NOT_RUN','decision_required':'Authorize a prespecified-before-outcome amendment to R1 using frozen M1 (12 accelerometry features), or identify a genuine concurrent wearable HR channel and authorize its verified mapping. Do not derive HR from reference PSG.'}
        once(dest/'r1_input_compatibility.json',a.jsonb(evidence))
        log('P2_S2_INPUT_COMPATIBILITY=FAIL reason='+reason)
        log('R1_TRANSFER=NOT_RUN_INPUT_INCOMPATIBLE');log('P2_S2_R1_MODEL=NOT_RUN');log('P2_S2_DIRECTOR_DECISION=AUTHORIZE_M1_OR_IDENTIFY_WEARABLE_HR');rc=30
    except Exception as e:traceback.print_exc();log('P2_S2_ERROR='+str(e))
    finally:
        if before is not None:
            try:
                need(a.protected(p)==before,'PROTECTED_POST_MISMATCH');log('P2_PROTECTED_POST=PASS files=2233')
                if old is not None:need(all(sha(x)==h for x,h in old.items()),'ACCEPTED_OR_PLAN_CHANGED');log('P2_ACCEPTED_AND_PLAN_UNCHANGED=YES')
            except Exception as e:log('P2_INTEGRITY_POST=FAIL '+str(e));rc=40
        log('P2_OUTCOME_ANALYSIS='+outcome);log('P2_DOWNLOAD=NONE');log('R3=NOT_RUN');log('EXIT_CODE='+str(rc));log(f'P2_S2=FAIL N={n} DELTA3=NOT_RUN [NA; NA] R1_REPLICATES=NOT_RUN TRANSFER_DELTA3=NOT_RUN T7=NOT_RUN REASON={reason}')
    return rc
if __name__=='__main__':sys.exit(main())
