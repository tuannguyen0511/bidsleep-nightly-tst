"""Prepare, never publish, an inspectable code-only open-science release."""
from __future__ import annotations
import hashlib, json, os, pathlib, re, shutil, sys, subprocess
from .core import DECLARATION,Blocked,require

ROOT_FOLDERS=('src','tests','configs')
ALLOWED={'.py','.sh','.md','.json','.txt','.toml','.yml','.yaml','.ini','.cfg','.bib','.gitignore'}
FORBIDDEN={'.csv','.tsv','.parquet','.npz','.npy','.mat','.bin','.zip','.sqlite','.db','.pkl','.pickle','.pt','.pth','.h5','.hdf5','.out','.log','.png','.jpg','.jpeg','.pdf','.docx','.mp3','.wav'}
SECRET_PATTERNS=[re.compile(r'(?i)\b(api[_-]?key|access[_-]?token|secret|password)\s*[=:]\s*["\']?(?!NONE|TBD|NOT_SET)[A-Za-z0-9_\-]{12,}')]
ABS_PATHS=[re.compile(r'(?i)C:\\Users\\[^\\\s\"\']+'),re.compile(r'/c/Users/[^/\s\"\']+'),re.compile(r'/home/[^/\s\"\']+')]

def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def safe_text(data):
    s=data.decode('utf-8-sig')
    for pattern in ABS_PATHS:s=pattern.sub('${LOCAL_USER_HOME}',s)
    require(not any(x.search(s) for x in SECRET_PATTERNS),'PUBLIC_PACKAGE_POTENTIAL_SECRET')
    return s.encode('utf8')

def create(project,dest,protocol_sha,seed=20261121):
    project=pathlib.Path(project);dest=pathlib.Path(dest)
    require(not dest.is_symlink(),'OPEN_PACKAGE_SYMLINK_DEST')
    temp=dest.with_name(dest.name+'.t03c_pending')
    require(not temp.exists(),'OPEN_PACKAGE_PENDING_EXISTS')
    temp.mkdir(parents=True)
    copied=[];omitted=[]
    try:
        for dirname in ROOT_FOLDERS:
            root=project/dirname
            require(root.is_dir(),'OPEN_PACKAGE_SOURCE_DIR_MISSING_'+dirname)
            for path in sorted(root.rglob('*')):
                if path.is_dir():continue
                rel=path.relative_to(project)
                require(path.is_file() and not path.is_symlink(),'OPEN_PACKAGE_SOURCE_SYMLINK')
                if path.suffix.lower() in FORBIDDEN or path.suffix.lower() not in ALLOWED or path.stat().st_size>2000000:
                    omitted.append(str(rel).replace('\\','/'));continue
                if '__pycache__' in path.parts or '.venv' in path.parts:continue
                data=safe_text(path.read_bytes())
                output=temp/rel
                output.parent.mkdir(parents=True,exist_ok=True)
                output.write_bytes(data);copied.append(output)
        require(len(copied)>=8,'OPEN_PACKAGE_TOO_FEW_SOURCES')
        # A hard privacy scan: no recorded participant data or identifiable output artifacts.
        for f in copied:
            require(f.suffix.lower() not in FORBIDDEN,'PUBLIC_PACKAGE_FORBIDDEN_EXTENSION')
            contents=f.read_text(encoding='utf-8')
            require(not any(p.search(contents) for p in ABS_PATHS),'PUBLIC_PACKAGE_ABSOLUTE_PERSONAL_PATH')
            require(not re.search(r'(?m)^\s*(?:participant_id|patient_id)\s*[,;\t]\s*(?:\d{3,}|[A-Za-z0-9_\-]{12,})\s*[,;\t]',contents),
                    'PUBLIC_PACKAGE_POSSIBLE_PARTICIPANT_RECORD')
        (temp/'LICENSE_TBD').write_text('LICENSE_TBD: The author must select and approve a license before release.\n',encoding='utf-8')
        (temp/'.gitignore').write_text('raw/\noutputs/\ncache/\nsealed/\n.venv*/\n__pycache__/\n*.parquet\n*.npz\n*.log\n',encoding='utf-8')
        lines=['# NCHU_5090_A02 Open Science Preparation (NOT PUBLISHED)','',DECLARATION,'',
               'Protocol v1.3 was frozen 2026-11-20; first T03 unseal was 2026-11-22T06:11:01Z.',
               'The v1 package was prepared 2026-11-23 and the T03-C-A1 v2 package on 2026-11-24.',
               'This work was NOT publicly preregistered before unblinding.',
               'This package contains source code and configs only. No raw data, caches, sealed predictions,',
               'per-person predictions or identifiable data are included. LICENSE_TBD remains unresolved.','',
               'Data access: https://physionet.org/content/sleep-accel/1.0.0/ and the BIDSleep registered',
               'release described by the local Shared_Data/DATA_SOURCE_REGISTRY.md.',
               'Retrieve the official data directly and verify the source SHA256SUMS.txt before extraction.',
               'Install a matching Python environment from requirements.lock.txt and review the protocol.',
               'Reproduction sequence: T01 data audit -> T02 frozen preprocessing and split -> T03',
               'prespecified unblinding -> T03-A2 LMM correction -> T03-B exploratory -> T03-C exploratory.',
               'Run instructions and exact command parameters are maintained in the corresponding src/tests/configs.',
               'Runtime estimates: NOT REPORTED (vary with CPU, memory, sklearn and statsmodels versions).',
               'Correction T03-C-A1 (2026-11-24): stable ordered S4 baseline in src/t03c/baseline_det.py.',
               'Set PYTHONHASHSEED=0 for ordinary release reproduction; strict T7 separately tests 1 and 12345.',
               'Known issue in frozen T03 S4: set-based accumulation order can change at ~1e-14 min.',
               'The frozen T03 algorithm/output was NOT revised, and this correction is exploratory.',
               'No external publishing or upload has been performed.','']
        (temp/'README_START_HERE.md').write_text('\n'.join(lines),encoding='utf-8')
        (temp/'protocol_lock_statement.md').write_text('# Protocol lock and unblinding status\n\n'
                'Protocol v1.3 frozen: 2026-11-20.\n'
                'First unseal: 2026-11-22T06:11:01Z.\n'
                'Open package prepared: 2026-11-23.\n'
                'Public preregistration before unblinding: NO.\n'
                'T03-C status: EXPLORATORY, declared after unblinding.\n',encoding='utf-8')
        versions={}
        for name in ('python','numpy','pandas','scipy','scikit-learn','statsmodels','matplotlib','pyarrow'):
            if name=='python':versions[name]=sys.version.split()[0];continue
            try:
                import importlib.metadata
                versions[name]=importlib.metadata.version(name)
            except Exception:versions[name]='NOT_INSTALLED'
        (temp/'requirements.lock.txt').write_text(''.join(f'{name}=={ver}\n' for name,ver in sorted(versions.items())
                 if name!='python' and ver!='NOT_INSTALLED'),encoding='utf-8')
        (temp/'environment.json').write_text(json.dumps({'python':versions['python'],'libraries':versions},sort_keys=True,indent=2)+'\n',encoding='utf8')
        provenance=[]
        for folder in ('plan','logs','outputs/T01','outputs/T02','outputs/T03','outputs/T03B'):
            root=project/folder
            if not root.exists():continue
            for f in sorted(root.rglob('*')):
                if not f.is_file() or f.is_symlink():continue
                rel=f.relative_to(project).as_posix()
                base=f.name.lower()
                if ('protocol' in base and f.suffix=='.md') or 'manifest' in base or base=='deviation_log.md':
                    provenance.append({'path':rel,'sha256':sha(f)})
        for version in ('v1.0','v1.1','v1.2','v1.3'):
            options=list((project/'plan').glob(f'*PROTOCOL*{version}*.md'))
            if len(options)==1:
                f=options[0]
                provenance.append({'path':f.relative_to(project).as_posix(),'sha256':sha(f), 'status':'AVAILABLE'})
            elif len(options)==0:
                provenance.append({'path':f'plan/PROTOCOL_A02_{version}.md','sha256':None,'status':'NOT_FOUND_IN_WORKSPACE'})
            else:
                provenance.append({'path':f'plan/PROTOCOL_A02_{version}.md','sha256':None,'status':'AMBIGUOUS_MULTIPLE_VERSIONS'})
        deviation=project/'logs/DEVIATION_LOG.md'
        if not deviation.is_file():
            provenance.append({'path':'logs/DEVIATION_LOG.md','sha256':None,'status':'NOT_FOUND_IN_WORKSPACE'})
        provenance.append({'path':'plan/PROTOCOL_A02_v1.3.md','sha256':protocol_sha,'status':'FROZEN_DIRECTOR'})
        # Provenance list stores checksums and paths but never participant-level rows or content.
        (temp/'provenance_sha256.json').write_text(json.dumps(provenance,sort_keys=True,indent=2)+'\n',encoding='utf8')
        listing=[]
        for f in sorted(temp.rglob('*')):
            if f.is_file():
                require(f.suffix.lower() not in FORBIDDEN,'PUBLIC_PACKAGE_SCANNER_REJECTED_'+str(f))
                require(f.stat().st_size<2000000,'PUBLIC_PACKAGE_OVERSIZE')
                listing.append({'path':f.relative_to(temp).as_posix(),'sha256':sha(f),'size_bytes':f.stat().st_size})
        # A rerun cannot overwrite a preexisting release by design.
        if dest.exists():
            existing=[{'path':f.relative_to(dest).as_posix(),'sha256':sha(f),'size_bytes':f.stat().st_size}
                      for f in sorted(dest.rglob('*')) if f.is_file()]
            require(existing==listing,'OPEN_PACKAGE_EXISTING_RELEASE_CONFLICT')
            shutil.rmtree(temp)
        else:
            os.replace(temp,dest)
        return {'files':listing,'omitted':omitted,'source_files':len(copied),'published':False,'license':'LICENSE_TBD'}
    finally:
        if temp.exists():shutil.rmtree(temp)
