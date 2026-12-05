"""NCHU_5090_A02-T03-C-A1: explicit v1->v2 migration and byte-exact T7.

All computations remain EXPLORATORY. The only scientific source correction is
an ordered S4 participant reduction in baseline_det.py. Never changes T03.
"""
from __future__ import annotations
import argparse,csv,hashlib,io,json,os,shutil,subprocess,sys,traceback
from pathlib import Path
from . import core,a1_migrate

DECL=core.DECLARATION
TASK='NCHU_5090_A02-T03-C-A1'
SEEDS=('1','12345')

def require(ok,reason):core.require(ok,'A1_'+reason)

def sha(path):return a1_migrate.digest(path)

def csv_bytes(rows,fields):return a1_migrate.bcsv(rows,fields)

def write_once(path,blob):
    p=Path(path);require(not p.is_symlink(),'SYMLINK_OUTPUT_'+p.name)
    h=hashlib.sha256(blob).hexdigest()
    if p.exists():
        require(p.is_file() and sha(p)==h,'EXISTING_V2_OUTPUT_HASH_CONFLICT_'+p.name)
        return h
    p.parent.mkdir(parents=True,exist_ok=True)
    pending=p.with_name(p.name+'.a1_pending')
    require(not pending.exists(),'A1_PENDING_MUST_BE_INSPECTED_'+p.name)
    with pending.open('xb') as f:
        f.write(blob);f.flush();os.fsync(f.fileno())
    os.replace(pending,p)
    require(sha(p)==h,'WRITE_ONCE_POST_HASH_CONFLICT_'+p.name)
    return h

def inventory(root):
    root=Path(root)
    result={}
    for p in sorted(root.rglob('*')):
        require(not p.is_symlink(),'SYMLINK_IN_T7_STAGE')
        if p.is_file():
            relative=p.relative_to(root).as_posix()
            result[relative]={'sha256':sha(p),'size_bytes':p.stat().st_size}
    return result

def identical(a,b):
    ia=inventory(a);ib=inventory(b)
    require(set(ia)==set(ib),'T7_STAGE_FILE_SET_DIFFERENCE')
    bad=[p for p in sorted(ia) if ia[p]!=ib[p]]
    require(not bad,'T7_BYTE_HASH_DIFFERENCE_'+','.join(bad[:4]))
    return ia

def nondeterminism_rows(project=None):
    # Static reviewed code paths (frozen source line numbers refer to accepted versions).
    manual=[
      {'source':'src/t03/runner.py:190-193','pattern':'unordered set train -> dict insertion -> np.mean(list(values))',
       'reached_by':'C2 S4 baseline','effect':'FLOAT_REDUCTION_HASHSEED_DEPENDENT',
       'resolution':'CORRECTED_IN_src/t03c/baseline_det.py; FROZEN_T03_UNCHANGED',
       'accepted_impact':'T03_S4_KNOWN_ISSUE_APPROX_1e-14_MIN'},
      {'source':'src/t03/runner.py:85','pattern':'set eligible iteration in membership assertion',
       'reached_by':'index_predictions verification','effect':'MEMBERSHIP_ONLY_NO_REDUCTION',
       'resolution':'NO_CHANGE','accepted_impact':'NONE_EXPECTED'},
      {'source':'src/t03/runner.py:106-122','pattern':'sorted(eligible) in night_measurements',
       'reached_by':'all C2 night construction','effect':'DETERMINISTIC_ORDER',
       'resolution':'NO_CHANGE','accepted_impact':'NONE_EXPECTED'},
      {'source':'src/t03/runner.py:123-142','pattern':'sorted(by.items()); sorted(night_index)',
       'reached_by':'C2 person aggregation','effect':'DETERMINISTIC_REDUCTION',
       'resolution':'NO_CHANGE','accepted_impact':'NONE_EXPECTED'},
      {'source':'src/t03b/runner.py:270-297','pattern':'sorted(bucket.items())',
       'reached_by':'HGB catalog in C2','effect':'DETERMINISTIC_ORDER',
       'resolution':'NO_CHANGE','accepted_impact':'NONE_EXPECTED'},
      {'source':'src/t03/a2.py:239-246','pattern':'sorted(groups) participant ID bootstrap order',
       'reached_by':'C3 LMM bootstrap','effect':'DETERMINISTIC_SAMPLING_ORDER',
       'resolution':'NO_CHANGE','accepted_impact':'NONE_EXPECTED'},
      {'source':'src/t03c/runner.py:54-68','pattern':'rglob/glob -> sorted(set(items)) for protected hash snapshot',
       'reached_by':'preflight/postflight','effect':'DETERMINISTIC_SERIALIZATION',
       'resolution':'NO_CHANGE','accepted_impact':'NONE_EXPECTED'},
      {'source':'src/t03c/runner.py:203-251','pattern':'sorted(eligible) for expert/Dreem rows',
       'reached_by':'C3 reference-noise bootstrap','effect':'DETERMINISTIC_ROW_ORDER',
       'resolution':'NO_CHANGE','accepted_impact':'NONE_EXPECTED'},
      {'source':'src/t03c/open_package.py:32-126','pattern':'sorted(rglob); sorted filesystem hash inventory',
       'reached_by':'C4 open package','effect':'DETERMINISTIC_PATH_ORDER',
       'resolution':'NO_CHANGE','accepted_impact':'NONE_EXPECTED'},
      {'source':'src/t03c/open_package.py:98','pattern':'glob protocol candidates, only one candidate accepted',
       'reached_by':'C4 provenance inventory','effect':'NO_FLOAT_REDUCTION',
       'resolution':'NO_CHANGE','accepted_impact':'NONE_EXPECTED'},
    ]
    if project is None:
        return manual
    # Exhaustive lexical inventory across the called T03-C, T03 and T03B
    # source paths. Lexical hits are leads, not evidence of changed numerics.
    root=Path(project)
    files=sorted((root/'src/t03c').glob('*.py'))
    files+= [root/rel for rel in (
      'src/t03/inputs.py','src/t03/runner.py','src/t03/statistics.py',
      'src/t03/a2.py','src/t03b/runner.py','src/t03b/core.py')]
    needles=('set(','.items(','.values(','glob(','.rglob(','os.listdir(',
             'os.scandir(','mean(','.mean(','sum(','.sum(')
    seen={r['source'] for r in manual}
    findings=[]
    for f in files:
        if not f.is_file():continue
        rel=f.relative_to(root).as_posix()
        for lineno,line in enumerate(f.read_text(encoding='utf8').splitlines(),1):
            stripped=line.strip()
            if not any(token in stripped for token in needles):continue
            path=f'{rel}:{lineno}'
            findings.append({'source':path,'pattern':stripped[:170],
             'reached_by':'SOURCE_CODE_SWEEP_T03C_AND_CALLED_T03_T03B',
             'effect':'LEXICAL_CANDIDATE_NOT_A_PROVEN_NUMERIC_DEPENDENCY',
             'resolution':'SEE_MANUALLY_CLASSIFIED_FINDINGS_AND_STRICT_T7',
             'accepted_impact':'NOT_ESTIMATED_FROM_STATIC_SCAN'})
    return manual+sorted(findings,key=lambda r:r['source'])

def c1_report():
    return """# DIRECTOR HANDOFF | NCHU_5090_A02-T03-C | C1 Walch comparator

EXPLORATORY. C1 not run in A1.
Pinned upstream commit: c357a9a26bdb26c3ca0c25fe3df374fdefe92564.
Historical scalar-index diagnosis and original audit are preserved in _superseded_v1.
Director A2 (2026-11-24) rejected that diagnosis: np.where returns a tuple of an array, and np.unravel_index produces the full index row at [0][0]. Director reported 599 indices (101 through 699) on numpy 2.4.6. This is Director evidence, not an Executor environment test.
No upstream code was changed or executed by A1. A2 requires a pinned-upstream test in the actual environment and can run only after A1 PASS.
""".encode('utf8')


def run_stage(project,shared,package,stage,seed,logfile):
    env=os.environ.copy()
    env['PYTHONHASHSEED']=seed
    # Fixed worker counts limit runtime variability without modifying datasets or methods.
    for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        env[key]='1'
    cmd=[sys.executable,'-m','src.t03c.runner','--project',str(project),
         '--shared',str(shared),'--package',str(package),'--output-root',str(stage)]
    stage.mkdir(parents=True,exist_ok=True)
    logpath=Path(logfile)
    logpath.parent.mkdir(parents=True,exist_ok=True)
    markers=set()
    with logpath.open('w',encoding='utf8',newline='\n') as out:
        proc=subprocess.Popen(cmd,cwd=str(project),env=env,text=True,encoding='utf8',
                              errors='replace',stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
        for line in proc.stdout:
            print(line,end='',flush=True);out.write(line)
            if line.strip() in ('T03C_C2_C3_C4_COMPLETED=PASS','T03C_C1_WALCH=DEFERRED_A2'):
                markers.add(line.strip())
        rc=proc.wait()
    require(rc==30,'T7_RUNNER_NOT_APPROVED_C1_HANDOFF_RC_'+str(rc))
    require('T03C_C2_C3_C4_COMPLETED=PASS' in markers and
            'T03C_C1_WALCH=DEFERRED_A2' in markers,
            'T7_RUNNER_DID_NOT_COMPLETE_C2_C3_C4')
    require((stage/'outputs/T03C/t03c_output_sha256_manifest.csv').is_file(),
            'T7_RUNNER_OUTPUT_MANIFEST_MISSING')
    print('T03CA1_T7_RUN=PASS seed='+seed+' files='+str(len(inventory(stage))),flush=True)

def check_equivalence(project,archive,candidate):
    src=archive/'outputs/T03C/equivalence.csv'
    new=candidate/'outputs/T03C/equivalence.csv'
    with src.open(newline='',encoding='utf8') as f:
        ro=csv.DictReader(f);before=list(ro);oldfields=list(ro.fieldnames or [])
    with new.open(newline='',encoding='utf8') as f:
        rn=csv.DictReader(f);after=list(rn);newfields=list(rn.fieldnames or [])
    require(len(before)==len(after)==10,'V2_V1_C2_COHORT_COUNT_DIFFERENCE')
    require(oldfields==newfields,'V2_V1_C2_COLUMN_ORDER_DIFFERENCE')
    allowed={'S4_BASELINE_OUTERTRAIN'};maxdiff=0.0;changed=[]
    for i,(a,b) in enumerate(zip(before,after)):
        require(a['cohort']==b['cohort'],'V2_V1_COHORT_ORDER_DIFFERENCE')
        for key in oldfields:
            if a[key]==b[key]:continue
            require(a['cohort'] in allowed,'V2_V1_NON_S4_CHANGED_'+str(i)+'_'+key)
            try:x=float(a[key]);y=float(b[key])
            except (ValueError,TypeError):
                raise core.Blocked('T03CA1_V2_V1_S4_NONNUMERIC_CHANGED_'+key)
            diff=abs(x-y);maxdiff=max(maxdiff,diff)
            require(diff<=1e-9,'V2_V1_S4_DIFF_GT_1E_MINUS_9_'+key)
            changed.append((key,diff))
    with (project/'outputs/T03/sensitivity.csv').open(newline='',encoding='utf8') as f:
        baseline=next((r for r in csv.DictReader(f) if r['analysis']=='S4_BASELINE_OUTERTRAIN' and r['endpoint']=='DELTA3'),None)
    require(baseline is not None,'ACCEPTED_T03_S4_VALUE_UNAVAILABLE')
    new_s4=next(r for r in after if r['cohort']=='S4_BASELINE_OUTERTRAIN')
    accepted_delta=abs(float(new_s4['DELTA3_min'])-float(baseline['value_min']))
    require(accepted_delta<=1e-9,'S4_V2_POINT_VERSUS_T03_GT_1E_MINUS_9')
    main=next(r for r in after if r['cohort']=='MAIN_41_M2')
    require(round(float(main['ci95_low']),2)==-20.68 and
            round(float(main['ci95_high']),2)==4.10,
            'M2_ACCEPTED_95CI_NOT_REPRODUCED')
    print(f'T03CA1_V2_V1_EQUIVALENCE=PASS changed_fields={len(changed)} max_diff_min={maxdiff}',flush=True)
    print(f'T03CA1_S4_T03_ACCEPTED=PASS abs_diff_min={accepted_delta}',flush=True)
    return maxdiff,accepted_delta

def add_derived(stage1,stage2,archive_digest,project=None):
    fields=['source','pattern','reached_by','effect','resolution','accepted_impact']
    blob=csv_bytes(nondeterminism_rows(project),fields)
    for s in (stage1,stage2):
        write_once(s/'outputs/T03C/nondeterminism_audit.csv',blob)
        write_once(s/'reports/NCHU_5090_A02-T03C_C1_WALCH_DIRECTOR_HANDOFF.md',c1_report())
    base=identical(stage1,stage2)
    # File-level full output hash report. It intentionally excludes its own hash (self-reference).
    rows=[{'file':p,'sha_seed1':base[p]['sha256'],'sha_seed12345':base[p]['sha256'],'identical':'YES'}
          for p in sorted(base)]
    rows.append({'file':'outputs/T03C/_superseded_v1/superseded_v1_manifest.csv',
                 'sha_seed1':archive_digest,'sha_seed12345':archive_digest,'identical':'YES (SHARED_ARCHIVE)'})
    reportblob=csv_bytes(rows,['file','sha_seed1','sha_seed12345','identical'])
    for s in (stage1,stage2):write_once(s/'outputs/T03C/t7_report.csv',reportblob)
    pre=identical(stage1,stage2)
    manifestblob=csv_bytes([{'file':k,**v} for k,v in sorted(pre.items())],
                           ['file','sha256','size_bytes'])
    for s in (stage1,stage2):write_once(s/'outputs/T03C/t7_full_output_sha256_manifest.csv',manifestblob)
    final=identical(stage1,stage2)
    print(f'T03CA1_T7_BYTE_IDENTICAL=PASS files={len(final)} seeds=1,12345',flush=True)
    return final

def publish_v2(project,stage,expected):
    # Atomic write-once copies only; archive remains untouched.
    for rel,info in sorted(expected.items()):
        src=stage/rel;dest=project/rel
        blob=src.read_bytes()
        require(hashlib.sha256(blob).hexdigest()==info['sha256'],'T7_SOURCE_DIGEST_MISMATCH_'+rel)
        write_once(dest,blob)
    for rel,info in expected.items():
        require(sha(project/rel)==info['sha256'],'V2_PUBLICATION_SHA_MISMATCH_'+rel)
    return len(expected)

def execute(project,shared,package,migrate_from,approval):
    project=Path(project).resolve();shared=Path(shared).resolve();package=Path(package).resolve()
    require(project.name=='NCHU_5090_A02','PROJECT_CONTEXT_UNVERIFIED')
    require(migrate_from=='v1' and approval=='T03-C-A1','EXPLICIT_MIGRATION_APPROVAL_REQUIRED')
    cfg=json.loads((project/'configs/t03c_config.json').read_text(encoding='utf8'))
    require(cfg.get('protocol_sha256')=='5d263d3fa9155acd728836eb2b8226e129b6785faee95a2c8f52c440d6ba9dc1',
            'PROTOCOL_CONTEXT_MISMATCH')
    from . import runner
    protected_snapshot=runner.protected_snapshot
    require(sha(project/'plan/PROTOCOL_A02_v1.3.md')==cfg['protocol_sha256'],
            'PROTOCOL_SHA_CHANGED')
    from . import runner
    protected_snapshot=runner.protected_snapshot
    before=protected_snapshot(project)
    require(len(before)==2233,'PROTECTED_SNAPSHOT_TOO_SMALL')
    print(f'T03CA1_PROTECTED_START=PASS files={len(before)}',flush=True)
    # Source preflight and acceptance review before archival.
    runner.preflight(project,shared,package,cfg)
    archiveinfo=a1_migrate.migrate(project,migrate_from,approval)
    archive=archiveinfo['archive']
    print(f'T03CA1_MIGRATION_APPROVAL={approval} FROM={migrate_from}',flush=True)
    print(f'T03CA1_SUPERSEDED_V1_ARCHIVED=PASS files={archiveinfo["files"]} manifest_sha256={archiveinfo["sha256"]}',flush=True)
    require(before==protected_snapshot(project),'PROTECTED_HASH_CHANGED_DURING_MIGRATION')
    base=project/'.t03ca1_staging'
    s1=base/'seed_1';s2=base/'seed_12345'
    for seed,s in zip(SEEDS,(s1,s2)):
        run_stage(project,shared,package,s,seed,project/'logs'/f'NCHU_5090_A02-T03CA1_seed_{seed}.log')
        require(before==protected_snapshot(project),'PROTECTED_HASH_CHANGED_IN_T7_'+seed)
    check_equivalence(project,archive,s1)
    contents=add_derived(s1,s2,archiveinfo['sha256'],project)
    require(before==protected_snapshot(project),'PROTECTED_HASH_CHANGED_POST_T7')
    n=publish_v2(project,s1,contents)
    # Archive hash must remain identical to the prepublication snapshot.
    a1_migrate.verify_manifest(project,archive,
        list(csv.DictReader((archive/'superseded_v1_manifest.csv').open(newline='',encoding='utf8'))))
    require(sha(archive/'superseded_v1_manifest.csv')==archiveinfo['sha256'],
            'ARCHIVE_MANIFEST_CHANGED')
    require(before==protected_snapshot(project),'PROTECTED_HASH_CHANGED_POST_PUBLICATION')
    print(f'T03CA1_V2_PUBLISHED=PASS files={n}',flush=True)
    print(f'T03CA1_PROTECTED_HASHES_PRESERVED=PASS files={len(before)}',flush=True)
    print('T03CA1_C2_C3_C4_V2=COMPLETED',flush=True)
    print('T03CA1_C1_WALCH=SEPARATE_DIRECTOR_HANDOFF',flush=True)
    raise core.Blocked('T03CA1_C1_WALCH_A2_DEFERRED; V2_T7_BYTE_EXACT_PASS')

def main(argv=None):
    p=argparse.ArgumentParser()
    for name in ('project','shared','package'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--migrate-from',required=True)
    p.add_argument('--approval',required=True)
    a=p.parse_args(argv)
    try:execute(a.project,a.shared,a.package,a.migrate_from,a.approval)
    except core.Blocked as e:print('TASK_BLOCKED: '+str(e),flush=True);return 30
    except Exception as e:traceback.print_exc();print('TASK_FAIL: T03CA1_'+type(e).__name__,flush=True);return 40
    return 0

if __name__=='__main__':sys.exit(main())
