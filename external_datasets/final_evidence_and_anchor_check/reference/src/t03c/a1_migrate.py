"""Explicit, resumable T03-C v1 archival migration, Director Option B only.
No scientific calculation, no changes to protected T02/T03/T03B sources/results.
"""
from __future__ import annotations
import csv, hashlib, io, os, shutil
from pathlib import Path
from . import core

APPROVAL='T03-C-A1'
V1_EQ_SHA='f08d6e05b9f9046e88d2b6fee43cf58b04d0929f3f83bd6a97f5151d934c8242'


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def bcsv(rows,fields):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields,lineterminator='\n')
    w.writeheader();w.writerows(rows);return s.getvalue().encode('utf8')


def files_to_archive(project,archive):
    root=project/'outputs/T03C'
    core.require(root.is_dir(),'A1_V1_OUTPUT_DIRECTORY_MISSING')
    # Archive the complete T03-C v1 tree except the migration destination itself.
    items=[p for p in root.rglob('*') if not p.is_dir() and archive not in p.parents]
    for name in ('figures/T03C','release/A02_open_package'):
        source=project/name
        core.require(source.is_dir(),'A1_V1_REQUIRED_TREE_MISSING_'+name.replace('/','_'))
        items.extend(p for p in source.rglob('*') if not p.is_dir())
    report_root=project/'reports'
    items.extend(p for p in report_root.glob('NCHU_5090_A02-T03C*.md') if p.is_file())
    core.require((root/'equivalence.csv') in items,'A1_V1_EQUIVALENCE_MISSING')
    # Guard against symlinked trees/files and paths outside the project.
    for p in items:
        core.require(p.is_file() and not p.is_symlink(),'A1_UNSAFE_ARCHIVE_SOURCE_'+str(p))
        core.require(p.resolve().is_relative_to(project.resolve()),'A1_ARCHIVE_ESCAPE')
    rows=[]
    for p in sorted(set(items),key=lambda x:x.relative_to(project).as_posix()):
        rel=p.relative_to(project).as_posix()
        rows.append({'original_path':rel,'archived_path':'outputs/T03C/_superseded_v1/'+rel,
                     'sha256':digest(p),'size_bytes':p.stat().st_size})
    return rows


def verify_manifest(project,archive,rows):
    for r in rows:
        p=archive/r['original_path']
        core.require(p.is_file() and not p.is_symlink(),'A1_ARCHIVE_MISSING_'+r['original_path'])
        core.require(p.stat().st_size==int(r['size_bytes']) and digest(p)==r['sha256'],
                     'A1_ARCHIVE_HASH_MISMATCH_'+r['original_path'])
    return True


def migrate(project,migrate_from,approval):
    core.require(migrate_from=='v1' and approval==APPROVAL,
                 'A1_MIGRATION_REQUIRES_EXPLICIT_V1_APPROVAL')
    project=Path(project).resolve()
    archive=project/'outputs/T03C/_superseded_v1'
    core.require(not archive.is_symlink(),'A1_ARCHIVE_ROOT_SYMLINK_FORBIDDEN')
    manifest=archive/'superseded_v1_manifest.csv'
    require_eq=project/'outputs/T03C/equivalence.csv'
    if manifest.exists():
        core.require(manifest.is_file() and not manifest.is_symlink(),'A1_ARCHIVE_MANIFEST_UNSAFE')
        with manifest.open(newline='',encoding='utf8') as f:rows=list(csv.DictReader(f))
        core.require(bool(rows),'A1_EMPTY_ARCHIVE_MANIFEST')
        eq=next((r for r in rows if r['original_path']=='outputs/T03C/equivalence.csv'),None)
        core.require(eq and eq['sha256']==V1_EQ_SHA,'A1_EXISTING_V1_ARCHIVE_NOT_EXPECTED')
    else:
        core.require(not archive.exists(),'A1_UNTRACKED_SUPERSEDED_DIR')
        core.require(require_eq.is_file() and digest(require_eq)==V1_EQ_SHA,
                     'A1_V1_EQUIVALENCE_SHA_UNEXPECTED')
        rows=files_to_archive(project,archive)
        archive.mkdir(parents=True,exist_ok=False)
        with manifest.open('xb') as f:
            blob=bcsv(rows,['original_path','archived_path','sha256','size_bytes'])
            f.write(blob);f.flush();os.fsync(f.fileno())
    # Resume only from manifest; never skip or overwrite a source.
    for r in rows:
        src=project/r['original_path'];dst=archive/r['original_path']
        if dst.exists():
            core.require(dst.is_file() and digest(dst)==r['sha256'] and
                         dst.stat().st_size==int(r['size_bytes']),
                         'A1_ALREADY_MOVED_ITEM_CONFLICT_'+r['original_path'])
            if src.exists():
                # On a resumed A1 publication the canonical path may already hold
                # validated v2 bytes. Never mistake them for pre-migration v1 data.
                staged=project/'.t03ca1_staging/seed_1'/r['original_path']
                core.require(src.is_file() and not src.is_symlink() and staged.is_file() and
                             digest(src)==digest(staged),
                             'A1_DUPLICATE_SOURCE_NOT_VERIFIED_V2_'+r['original_path'])
            continue
        core.require(src.is_file() and not src.is_symlink() and digest(src)==r['sha256'] and
                     src.stat().st_size==int(r['size_bytes']),
                     'A1_V1_SOURCE_CHANGED_BEFORE_MOVE_'+r['original_path'])
        dst.parent.mkdir(parents=True,exist_ok=True)
        # Within same project drive, os.replace is atomic.
        os.replace(src,dst)
        core.require(digest(dst)==r['sha256'] and dst.stat().st_size==int(r['size_bytes']),
                     'A1_V1_POST_MOVE_HASH_MISMATCH_'+r['original_path'])
    verify_manifest(project,archive,rows)
    core.require(digest(archive/'outputs/T03C/equivalence.csv')==V1_EQ_SHA,
                 'A1_V1_ARCHIVED_EQUIVALENCE_CONFLICT')
    return {'archive':archive,'manifest':manifest,'files':len(rows),'sha256':digest(manifest)}
