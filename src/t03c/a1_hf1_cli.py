"""HF1 controlled launcher. No raw-data access until preflight; no C1/A2/T04."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,shutil,subprocess,sys,traceback
from pathlib import Path

TASK='NCHU_5090_A02-T03-C-A1-HF1'
PROTO='5d263d3fa9155acd728836eb2b8226e129b6785faee95a2c8f52c440d6ba9dc1'
INSTALLED=('src/t03c/a1_migrate.py','src/t03c/a1_runner.py','src/t03c/baseline_det.py','tests/t03c/test_t7_hashseed.py')
PATCH=('src/t03c/runner.py','src/t03c/open_package.py','src/t03c/a1_runner.py','tests/t03c/test_t7_hashseed.py')
class Blocked(Exception): pass

def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda:f.read(1048576),b''):h.update(block)
    return h.hexdigest()

def safe(root,rel):
    p=Path(rel)
    if p.is_absolute() or '..' in p.parts or ':' in rel or '\\' in rel:raise Blocked('UNSAFE_PATH='+rel)
    f=root/p
    if not f.resolve().is_relative_to(root.resolve()) or any(x.is_symlink() for x in (f,*f.parents) if x==root or root in x.parents):raise Blocked('UNSAFE_PATH='+rel)
    return f

def hashdiff(root,expected):
    errors=[]
    for rel,digest in sorted(expected.items()):
        try:
            p=safe(root,rel);actual=sha(p) if p.is_file() else 'MISSING'
            if actual!=digest:errors.append(f'{rel} expected={digest} actual={actual}')
        except Exception as e:errors.append(f'{rel} error={e}')
    return errors

def read_manifest(project):
    p=project/'outputs/T03C/t03c_output_sha256_manifest.csv'
    with p.open(encoding='utf-8-sig',newline='') as f:
        rows=list(csv.DictReader(f))
    if not rows or any(not r.get('path') or not r.get('sha256') for r in rows):raise Blocked('V1_MANIFEST_SCHEMA_INVALID')
    out={r['path'].replace('\\','/'):r['sha256'].lower() for r in rows}
    if len(out)!=len(rows):raise Blocked('V1_MANIFEST_DUPLICATE_PATH')
    if 'outputs/T03C/equivalence.csv' not in out:raise Blocked('V1_EQUIVALENCE_NOT_IN_MANIFEST')
    return out

def gate(errors):
    if errors:
        for e in errors: print('PREFLIGHT_DIFF='+e,flush=True)
        raise Blocked('PREFLIGHT_DIFFERENCES='+str(len(errors)))

def package_verify(package):
    m=json.loads((package/'manifest.json').read_text(encoding='utf8'))
    if m.get('task')!=TASK:raise Blocked('PACKAGE_TASK_MISMATCH')
    gate(hashdiff(package,m['files']))
    return m

def preflight(project,shared,package,original):
    if project.name!='NCHU_5090_A02':raise Blocked('PROJECT_CONTEXT_UNVERIFIED')
    errors=hashdiff(project,{'plan/PROTOCOL_A02_v1.3.md':PROTO,**{r:original['files'][r] for r in INSTALLED},**original['prior_source_hashes']})
    if (project/'outputs/T03C/_superseded_v1').exists():errors.append('ARCHIVE_ALREADY_EXISTS')
    if (project/'.t03ca1_staging').exists():errors.append('T7_STAGING_ALREADY_EXISTS')
    for rel in PATCH:
        if (project/(rel+'.hf1_pending')).exists():errors.append('PENDING_PATCH='+rel)
    if (project/'src/t03c/a1_hf1_cli.py').exists():errors.append('HF1_CLI_ALREADY_EXISTS')
    try:
        manifest=read_manifest(project);errors+=hashdiff(project,manifest)
        if manifest['outputs/T03C/equivalence.csv']!=original['prior_v1_equivalence_sha256']:errors.append('V1_EQUIVALENCE_PIN_MISMATCH')
    except Exception as e:errors.append(str(e))
    gate(errors)
    sys.path.insert(0,str(project));os.chdir(project)
    from src.t03c import runner,a1_migrate
    cfg=json.loads((project/'configs/t03c_config.json').read_text(encoding='utf8'))
    gate(hashdiff(project,cfg['protected_source_hashes']))
    before=runner.protected_snapshot(project)
    if len(before)!=2233:raise Blocked('PROTECTED_COUNT_EXPECTED_2233_ACTUAL_'+str(len(before)))
    # Existing preflight verifies all registered locks, source hashes, ACCEPTED reviews and 42 sealed A6 files.
    runner.preflight(project,shared,package,cfg)
    # Capture all actual archival bytes, including files outside the v1 output manifest.
    rows=a1_migrate.files_to_archive(project,project/'outputs/T03C/_superseded_v1')
    if not rows:raise Blocked('EMPTY_ARCHIVE_PLAN')
    print(f'HF1_PREFLIGHT=PASS protected={len(before)} v1_manifest_entries={len(manifest)} archive_files={len(rows)}',flush=True)
    return before,cfg['protected_source_hashes']

def copy_checked(src,dst,expected,replace=False):
    if sha(src)!=expected:raise Blocked('PATCH_SOURCE_HASH_MISMATCH='+str(src))
    if dst.exists() and not replace:raise Blocked('COPY_CONFLICT='+str(dst))
    dst.parent.mkdir(parents=True,exist_ok=True)
    tmp=dst.with_name(dst.name+'.hf1_pending')
    with tmp.open('xb') as f:
        f.write(src.read_bytes());f.flush();os.fsync(f.fileno())
    if sha(tmp)!=expected:raise Blocked('PATCH_PENDING_HASH_MISMATCH='+str(dst))
    os.replace(tmp,dst)
    if sha(dst)!=expected:raise Blocked('PATCH_DESTINATION_HASH_MISMATCH='+str(dst))

def run_child(cmd,project):
    print('COMMAND_RUN='+json.dumps([str(x) for x in cmd]),flush=True)
    return subprocess.run([str(x) for x in cmd],cwd=project,env={**os.environ,'PYTHONHASHSEED':'0'}).returncode

def execute(project,shared,package):
    m=package_verify(package);original=json.loads((package/'original_manifest.json').read_text(encoding='utf8'))
    if original.get('task')!='NCHU_5090_A02-T03-C-A1' or original.get('protocol_sha256')!=PROTO:raise Blocked('ORIGINAL_MANIFEST_CONTEXT')
    before,source_hashes=preflight(project,shared,package,original)
    from src.t03c import runner,a1_migrate
    # Preserve current accepted baseline snapshot in a write-once audit file (not a historical attestation).
    audit=project/'logs'/('NCHU_5090_A02-T03CA1_HF1_protected_'+str(os.getpid())+'.json')
    with audit.open('x',encoding='utf8') as f:json.dump(before,f,sort_keys=True,indent=2)
    rc=40
    try:
        print('MIGRATION_APPROVAL=T03-C-A1 MIGRATE_FROM=v1',flush=True)
        info=a1_migrate.migrate(project,'v1','T03-C-A1')
        print(f'HF1_MIGRATION=PASS files={info["files"]} manifest_sha256={info["sha256"]}',flush=True)
        gate(hashdiff(project,before))
        # Keep all replaced bytes, not just the two original v1 source files.
        archive=info['archive']/'source_v1';rows=[]
        for rel in PATCH:
            current=safe(project,rel);old=sha(current);dest=archive/rel
            copy_checked(current,dest,old)
            rows.append({'original_path':rel,'archived_path':dest.relative_to(project).as_posix(),'sha256':old,'size_bytes':dest.stat().st_size})
        with (archive/'source_v1_manifest.csv').open('x',encoding='utf8',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
        for rel in PATCH:copy_checked(package/'patch'/rel,project/rel,m['files']['patch/'+rel],replace=True)
        rel='src/t03c/a1_hf1_cli.py';copy_checked(package/rel,project/rel,m['files'][rel])
        print('HF1_T03C_PATCH=PASS files=5',flush=True)
        rc=run_child([sys.executable,'-m','unittest','discover','-s','tests/t03c','-p','test_*.py','-q'],project)
        if rc:return rc
        print('HF1_UNIT_TESTS=PASS',flush=True)
        rc=run_child([sys.executable,'-m','src.t03c.a1_runner','--project',project,'--shared',shared,'--package',package,'--migrate-from','v1','--approval','T03-C-A1'],project)
        return rc
    finally:
        errors=hashdiff(project,before)+hashdiff(project,source_hashes)
        after=runner.protected_snapshot(project)
        if before!=after:errors+=['PROTECTED_FILE_SET_DIFF='+str(sorted(set(before)^set(after)))]
        if errors:
            for e in errors:print('PROTECTED_DIFF='+e,flush=True)
            raise Blocked('PROTECTED_POST_AUDIT_FAILED')
        print('HF1_PROTECTED_POST=PASS files='+str(len(before)),flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--shared',type=Path,required=True);p.add_argument('--package',type=Path,required=True);p.add_argument('--dry-run',action='store_true');a=p.parse_args()
    if a.dry_run:
        package_verify(a.package.resolve());print('HF1_DRY_RUN=PASS');return 0
    try:return execute(a.project.resolve(),a.shared.resolve(),a.package.resolve())
    except Blocked as e:print('TASK_BLOCKED: '+str(e),flush=True);return 30
    except Exception as e:
        if type(e).__name__=='Blocked':print('TASK_BLOCKED: '+str(e),flush=True);return 30
        traceback.print_exc();print('TASK_FAIL: '+type(e).__name__,flush=True);return 40
if __name__=='__main__':sys.exit(main())
