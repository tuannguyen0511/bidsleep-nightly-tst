"""P2-S4: acquisition + EESM23 EEG-only R3, using the unmodified S3 estimator."""
from __future__ import annotations
import argparse,csv,hashlib,io,json,math,os,re,shutil,subprocess,sys,tempfile,time,traceback,urllib.request,urllib.parse,xml.etree.ElementTree as ET
from pathlib import Path,PurePosixPath
from collections import Counter
import r3 as s
r=s.r;a=s.a;pre=s.pre;need=s.need;sha=s.sha;log=s.log;once=s.once
HERE=Path(__file__).resolve().parent
BASE='https://s3.amazonaws.com/openneuro.org'; PREFIX='ds005178/'
ROOT={'dataset_description.json','participants.tsv','README','CHANGES'}
# Metadata/scoring allowlist. No signal, diary, code, ear-EEG events or other datasets.
SCORE=re.compile(r'^sub-(\d+)/ses-(\d+)/eeg/sub-\1_ses-\2_task-sleep_acq-scoring(\d*)_events\.(tsv|json)$',re.I)
INHERITED=re.compile(r'^(?:(?:sub-[0-9]+/)(?:ses-[0-9]+/)?(?:eeg/)?)?(?:sub-[0-9]+_)?(?:ses-[0-9]+_)?task-sleep(?:_acq-scoring\d*)?_events\.json$',re.I)
def allowed(rel):
    p=PurePosixPath(rel)
    return bool(rel and not p.is_absolute() and '..' not in p.parts and '\\' not in rel and ':' not in rel and (rel in ROOT or SCORE.fullmatch(rel) or INHERITED.fullmatch(rel)))
def fetch(url):
    for i in range(4):
        try:return urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'A02-P2-S4/1.0','Accept-Encoding':'identity'}),timeout=90)
        except Exception:
            if i==3:raise
            time.sleep(2**i)
def listing():
    out=[];token=None
    while True:
        q={'list-type':'2','prefix':PREFIX,'max-keys':'1000'}
        if token:q['continuation-token']=token
        with fetch(BASE+'?'+urllib.parse.urlencode(q)) as f:root=ET.fromstring(f.read())
        for x in root.findall('{*}Contents'):
            k=x.findtext('{*}Key');need(k.startswith(PREFIX),'S3_WRONG_PREFIX');rel=k[len(PREFIX):]
            if allowed(rel):out.append({'path':rel,'size':int(x.findtext('{*}Size')),'etag':x.findtext('{*}ETag').strip('"')})
        if root.findtext('{*}IsTruncated')!='true':break
        token=root.findtext('{*}NextContinuationToken');need(token,'S3_PAGINATION')
    paths={x['path'] for x in out};need(len(paths)==len(out) and {'dataset_description.json','README'}<=paths,'S3_METADATA_MISSING_OR_DUPLICATE')
    need(any(SCORE.fullmatch(x) and x.endswith('.tsv') for x in paths),'S4_SCORING_NOT_FOUND')
    log('P2_S4_OPTIONAL_METADATA_MISSING='+','.join(sorted(ROOT-paths)))
    return sorted(out,key=lambda x:x['path'])
def safe_target(root,rel):
    need(allowed(rel),'UNAUTHORIZED_DOWNLOAD '+rel);p=root/rel
    need(p.resolve().is_relative_to(root.resolve()) and not any(x.is_symlink() for x in [p,*p.parents]),'UNSAFE_TARGET '+rel);return p
def verify_raw(root,records):
    need(len(records)>0 and len({x['path'] for x in records})==len(records),'RAW_MANIFEST_INVALID')
    for x in records:
        p=safe_target(root,x['path']);need(p.is_file() and p.stat().st_size==x['size'] and sha(p)==x['sha256'],'RAW_HASH_MISMATCH '+x['path'])
    need((root/'SHA256_MANIFEST.txt').read_bytes()==manifest_bytes(records),'RAW_MANIFEST_CHANGED')
def manifest_bytes(records):return ''.join(f'{x["sha256"]}  {x["path"]}\n' for x in records).encode()
def acquire(root,work):
    root.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True);mf=work/'download_manifest.json'
    if mf.exists():
        rec=r.read(mf);verify_raw(root,rec);log('P2_S4_DOWNLOAD_REUSED=PASS files='+str(len(rec)));return rec
    objects=listing();r.put(work/'remote_listing.json',objects)
    need(shutil.disk_usage(root).free>=sum(x['size'] for x in objects if not safe_target(root,x['path']).exists())+100*2**20,'DISK_SPACE_INSUFFICIENT')
    records=[]
    for i,x in enumerate(objects,1):
        rel=x['path'];p=safe_target(root,rel);cp=work/'objects'/(hashlib.sha256(rel.encode()).hexdigest()+'.json')
        if cp.exists():
            y=r.read(cp);need(all(y[k]==x[k] for k in x) and p.is_file() and p.stat().st_size==x['size'] and sha(p)==y['sha256'],'DOWNLOAD_CHECKPOINT_CONFLICT '+rel)
        else:
            url=BASE+'/'+urllib.parse.quote(PREFIX+rel,safe='/');p.parent.mkdir(parents=True,exist_ok=True)
            with fetch(url) as f:
                need(f.headers.get('ETag','').strip('"')==x['etag'],'REMOTE_ETAG_CHANGED '+rel);b=f.read(x['size']+1)
            need(len(b)==x['size'],'REMOTE_SIZE_CHANGED '+rel)
            single=bool(re.fullmatch('[0-9a-fA-F]{32}',x['etag']))
            if single:need(hashlib.md5(b).hexdigest()==x['etag'].lower(),'REMOTE_MD5_MISMATCH '+rel)
            once(p,b);y={**x,'sha256':hashlib.sha256(b).hexdigest(),'remote_verification':'ETAG_MD5' if single else 'ETAG_AND_SIZE_ONLY_MULTIPART'};r.put(cp,y)
        records.append(y);log(f'P2_S4_DOWNLOAD={i}/{len(objects)} {rel}')
    once(root/'SHA256_MANIFEST.txt',manifest_bytes(records));r.put(mf,records);verify_raw(root,records);return records

def merged_metadata(root,p):
    # Inheritance from dataset, subject, session, modality to exact sidecar.
    sid,ses=SCORE.fullmatch(p.relative_to(root).as_posix()).groups()[:2];dirs=[root,root/f'sub-{sid}',root/f'sub-{sid}'/f'ses-{ses}',p.parent];out={};used=[]
    for d in dirs:
        names=['task-sleep_events.json','task-sleep_acq-scoring_events.json']
        prefixes=['',f'sub-{sid}_',f'sub-{sid}_ses-{ses}_']
        for n in [pre+n for pre in prefixes for n in names]+[p.with_suffix('.json').name]:
            f=d/n
            if f.is_file() and f not in used and allowed(f.relative_to(root).as_posix()):out.update(r.read(f));used.append(f)
    return out,[p.relative_to(root).as_posix() for p in used]

def parse_file(root,rel):
    p=pre.safe(root,rel);m=SCORE.fullmatch(rel);num=m.group(3);metadata,used=merged_metadata(root,p)
    with p.open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,delimiter='\t');fields={k.strip().casefold():k for k in reader.fieldnames or []};need('onset' in fields and 'duration' in fields,'SCORING_HEADER_INVALID '+rel)
        cols=sorted((k for k in fields if re.fullmatch(r'scoring\d*',k)),key=lambda x:(int(x[7:] or '1'),x));need(bool(cols),'SCORING_COLUMN_UNKNOWN '+rel)
        # Explicit scoringN column controls numbered scorer identity; unnumbered Scoring
        # is scorer 1 unless the acquisition name explicitly identifies the scorer.
        results={};schemas={};labels={};dual='scoring_idx' in fields
        if dual:
            need(cols==['scoring'] and not num,'EESM23_DUAL_COLUMN_CONFLICT '+rel)
            ixentry=next((v for k,v in metadata.items() if k.strip().casefold()=='scoring_idx'),None)
            txentry=next((v for k,v in metadata.items() if k.strip().casefold()=='scoring'),None)
            need(isinstance(ixentry,dict) and isinstance(txentry,dict),'EESM23_DUAL_METADATA_MISSING '+rel)
            levels=ixentry.get('Levels',ixentry.get('levels',{}));textlevels=txentry.get('Levels',txentry.get('levels',{}))
            expected={'1':'wake','2':'rem','3':'n1','4':'n2','5':'n3','6':'artefact'}
            need(isinstance(levels,dict) and {r.numeric_stage_key(k):r.stage_name(v) for k,v in levels.items()}==expected,'EESM23_INDEX_SCHEMA_CHANGED '+rel)
            need(isinstance(textlevels,dict) and {r.stage_name(k) for k in textlevels}==set(expected.values()),'EESM23_TEXT_SCHEMA_CHANGED '+rel)
            schemas[1]=('scoring',expected);results[1]=[];labels[1]=Counter()
        for c in ([] if dual else cols):
            n=int(c[7:] or num or '1');need(n in (1,2) and (not num or len(cols)==1 and n==int(num)) and n not in results,'SCORER_ID_CONFLICT '+rel)
            entry=next((v for k,v in metadata.items() if k.strip().casefold()==c),None)
            if entry is None:entry=next((v for k,v in metadata.items() if k.strip().casefold()==f'scoring{n}'),None)
            if entry is None and len(cols)==1:entry=next((v for k,v in metadata.items() if k.strip().casefold()=='scoring'),None)
            need(isinstance(entry,dict),'SCORING_METADATA_MISSING '+rel+' '+c)
            # Accept the identical EESM19 schema or a different explicitly documented
            # numeric mapping. All names must map to the locked binary categories.
            levels=entry.get('Levels',entry.get('levels',{}));need(isinstance(levels,dict) and levels,'SCORING_LEVELS_MISSING '+rel)
            schema={}
            for key,value in levels.items():
                code=r.numeric_stage_key(key);name=r.stage_name(value)
                need(name in r.STAGE_BINARY,'SCORING_LEVEL_UNKNOWN '+repr((key,value)))
                if code is None:need(r.stage_name(key)==name,'TEXT_LEVEL_CONFLICT '+repr((key,value)));continue
                need(code not in schema or schema[code]==name,'SCORING_LEVEL_CONFLICT');schema[code]=name
            schemas[n]=(c,schema);results[n]=[];labels[n]=Counter()
        for row in reader:
            t=float(row[fields['onset']]);d=float(row[fields['duration']]);need(math.isfinite(t) and abs(d-30)<1e-6,'SCORING_NOT_30S '+rel)
            for n,(c,schema) in schemas.items():
                v=row[fields[c]]
                if dual:
                    idx=r.numeric_stage_key(row[fields['scoring_idx']]);name=r.stage_name(v)
                    need(idx in schema and schema[idx]==name,'EESM23_INDEX_TEXT_DISAGREE '+rel+' '+repr((idx,v)))
                y=r.normalized_stage(v,schema);results[n].append((t,y));labels[n][v]+=1
    for n,seq in results.items():r.validate_native_grid(seq)
    return [(n,seq,dict(sorted(labels[n].items())),schemas[n][1],used) for n,seq in sorted(results.items())]

def audit(root,records,criteria):
    paths=[x['path'] for x in records if SCORE.fullmatch(x['path']) and x['path'].endswith('.tsv')];seen={};data=[];problems=[]
    for rel in paths:
        m=SCORE.fullmatch(rel);pid,ses=m.group(1,2)
        try:
            need(int(ses) in (1,2),'SCORING_OUTSIDE_DOCUMENTED_PSG_SESSIONS '+rel)
            for n,seq,counts,schema,used in parse_file(root,rel):
                key=(pid,int(ses),n);need(key not in seen,'DUPLICATE_SCORER_NIGHT '+rel);seen[key]=rel
                data.append({'analysis':s.L,'participant_id':pid,'night_index':int(ses),'scorer':n,'source':rel,'label_counts':counts,'label_schema':schema,'sidecars':used,**s.native(seq,criteria)})
        except Exception as ex:
            problems.append({'file':rel,'reason':str(ex),'first_20_lines':(root/rel).read_text(encoding='utf-8-sig',errors='replace').splitlines()[:20]})
    # Same primary eligibility rule as S3; no requirement for actigraphy.
    primary={(x['participant_id'],x['night_index']):x['eligible'] for x in data if x['scorer']==1}
    for x in data:
        x['native_eligible']=x['eligible']
        if x['scorer']==2 and not primary.get((x['participant_id'],x['night_index']),False):x['eligible']=False;x['reason']='PRIMARY_NIGHT_EXCLUDED'+(';' + x['reason'] if not x['native_eligible'] else '')
    return sorted(data,key=lambda x:(x['participant_id'],x['night_index'],x['scorer'])),problems

def overlap(root):
    # No shared-ID crosswalk has been established in the documented metadata.
    # Matching subject IDs, demographics or age is NOT evidence of identity.
    readme=root/'README';participants=root/'participants.tsv'
    fields=[];n=None
    if participants.is_file():
        with participants.open(encoding='utf-8-sig',newline='') as f:
            rr=csv.DictReader(f,delimiter='\t');fields=rr.fieldnames or [];n=sum(1 for _ in rr)
    return {'OVERLAP':'UNKNOWN','reason':'No verified cross-dataset participant identity crosswalk; dataset-local IDs alone are not evidence. No pooling.','README_present':readme.is_file(),'participants_tsv_present':participants.is_file(),'participants_tsv_columns':fields,'participants_tsv_rows':n}

def calculate(data,problems,ov,dest,work,mods,nboot):
    dest.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True)
    prim=s.groups_for(data,1);counts=Counter(x['participant_id'] for x in prim);both=sum(v>=2 for v in counts.values());scorers=sorted({x['scorer'] for x in data})
    # Audit-only export does not expose computed TST or stage-frequency outcome totals.
    auditrows=[]
    for x in data:
        z={k:v for k,v in x.items() if k not in ('TST_min','label_counts')};z['labels_present']=';'.join(sorted(x['label_counts']));z['label_schema']=json.dumps(z['label_schema'],sort_keys=True);z['sidecars']=';'.join(z['sidecars']);auditrows.append(z)
    fields=sorted({k for x in auditrows for k in x}) or ['analysis','participant_id','night_index','scorer','source','eligible','reason']
    s.csv_out(dest/'r3_audit.csv',auditrows,fields);s.csv_out(dest/'r3_excluded_nights.csv',[x for x in auditrows if not x['eligible']],fields)
    summary={'analysis':s.L,'dataset':'EESM23_ds005178','N':len(counts),'NIGHTS':len(prim),'subjects_with_two_eligible_nights':both,'subjects_with_scoring':len({x['participant_id'] for x in data}),'nights_with_primary_scoring':sum(x['scorer']==1 for x in data),'scorers':scorers,'n_scorers':len(scorers),'scoring_records_by_scorer':{str(n):sum(x['scorer']==n for x in data) for n in scorers},'missing_primary_slots_among_observed_subjects':[{'participant_id':pid,'night_index':j,'reason':'SCORING_FILE_MISSING'} for pid in sorted({x['participant_id'] for x in data}) for j in (1,2) if not any(x['participant_id']==pid and x['night_index']==j and x['scorer']==1 for x in data)],**ov,'INTER_SCORER':'NOT_AVAILABLE','no_pooling':True,'S3_source_sha256':sha(HERE/'r3.py')}
    if problems:summary['status']='FAIL';summary['reason']='SCORING_FORMAT_UNVERIFIED';r.put(dest/'r3_format_handoff.json',problems)
    elif both<8:summary['status']='NOT_RUN';summary['reason']='R3_EESM23=NOT_RUN_INSUFFICIENT'
    else:
        summary['status']='PASS';p,curve,fit=s.fit_signal(prim,'scorer1',work,mods,nboot);summary['scorer1']=p;curves=list(curve);fits={'scorer1':fit};sec=s.groups_for(data,2)
        if sum(v>=2 for v in Counter(x['participant_id'] for x in sec).values())>=2:
            p2,c2,f2=s.fit_signal(sec,'scorer2',work,mods,nboot);summary['scorer2']=p2;curves.extend(c2);fits['scorer2']=f2
            pairs=s.paired(data)
            if sum(v>=2 for v in Counter(x['participant_id'] for x in pairs).values())>=2:
                df,agreement,ff=s.fit_signal(pairs,'difference',work,mods,nboot);summary['INTER_SCORER']='AVAILABLE';summary['inter_scorer']=agreement;fits['difference']=ff;s.csv_out(dest/'r3_inter_scorer_nights.csv',pairs)
        for x in curves:x['model_based_extrapolation']=x['k_nights']>2
        s.csv_out(dest/'r3_eeg_nights_curve.csv',curves);s.csv_out(dest/'r3_native_TST.csv',[{k:v for k,v in x.items() if k not in ('label_counts','label_schema','sidecars')} for x in data if x['eligible']]);r.put(dest/'r3_point_fits.json',fits)
    r.put(dest/'r3_summary.json',summary);return summary

def stage(project,folder,raw,mf,runkey):
    rec=r.read(mf);verify_raw(raw,rec);crit=s.rule(project);work=folder/'checkpoints';work.mkdir(parents=True,exist_ok=True)
    x=r.cache(work/'native_audit.json',r.token(runkey,rec,crit),lambda:list(audit(raw,rec,crit)))
    calculate(*x,overlap(raw),folder/'publish',work,s.modules(project),s.NBOOT)
    log('P2_S4_STAGE_COMPLETE=PASS')

def synthetic():
    s.synthetic() # exact S3 end-to-end regression (same statistical functions)
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);raw=root/'raw';raw.mkdir();r.put(raw/'task-sleep_acq-scoring_events.json',{'scoring_idx':{'Levels':{'1':'Wake','2':'REM','3':'N1','4':'N2','5':'N3','6':'Artefact'}},'scoring':{'Levels':{k:'Description' for k in ['Wake','REM','N1','N2','N3','Artefact']}}});recs=[]
        for i in range(1,9):
            for j in (1,2):
                rel=f'sub-{i:03d}/ses-{j:03d}/eeg/sub-{i:03d}_ses-{j:03d}_task-sleep_acq-scoring_events.tsv';p=raw/rel;p.parent.mkdir(parents=True,exist_ok=True);sleep=300+15*i+(-1 if j==1 else 1)*(4+i%3)
                p.write_text('onset\tduration\tscoring_idx\tscoring\n'+''.join(f'{30*k+691.916}\t30\t{3 if k<sleep else 1}\t{"N1" if k<sleep else "Wake"}\n' for k in range(600)),encoding='utf8');recs.append({'path':rel})
        data,err=audit(raw,recs,s.rule());need(not err and len(data)==16,'TEST_NATIVE_AUDIT');mods=s.modules(s.REF,False)
        # Verified EESM23-specific dual-column encoding: code 6 is Artefact,
        # and index/text disagreement must fail closed with sample lines.
        q=raw/recs[0]['path'];original=q.read_text();lines=original.splitlines();lines[1]='691.916\t30\t6\tArtefact';q.write_text('\n'.join(lines)+'\n',encoding='utf8')
        _,seq,_,_,_=parse_file(raw,recs[0]['path'])[0];need(seq[0][1]==-1,'TEST_ARTEFACT_CODE6')
        lines[1]='691.916\t30\t6\tWake';q.write_text('\n'.join(lines)+'\n',encoding='utf8');_,bad=audit(raw,[recs[0]],s.rule());need(len(bad)==1 and len(bad[0]['first_20_lines'])==20 and 'INDEX_TEXT_DISAGREE' in bad[0]['reason'],'TEST_FORMAT_HANDOFF');q.write_text(original,encoding='utf8')
        z=calculate(data[:14],err,overlap(raw),root/'insufficient',root/'wi',mods,8)
        need(z['status']=='NOT_RUN' and not (root/'insufficient/r3_native_TST.csv').exists(),'TEST_INSUFFICIENT')
        dest=root/'publish';work=root/'work';z=calculate(data,err,overlap(raw),dest,work,mods,8);need(z['status']=='PASS' and z['INTER_SCORER']=='NOT_AVAILABLE' and z['subjects_with_two_eligible_nights']==8,'TEST_SINGLE_SCORER')
        old=r.inventory(dest);calculate(data,err,overlap(raw),dest,work,mods,8);need(old==r.inventory(dest),'TEST_RESUME')
        need(all(x['model_based_extrapolation']==str(int(x['k_nights'])>2) for x in s.rows(dest/'r3_eeg_nights_curve.csv')),'TEST_EXTRAPOLATION')
        need(not allowed('sub-001/ses-001/eeg/sub-001_ses-001_task-sleep_acq-PSG_eeg.set') and not allowed('code/example.tsv') and allowed(recs[0]['path']),'TEST_ALLOWLIST')
        log('P2_S4_SYNTHETIC_SHA256='+r.token(old));log('P2_S4_SYNTHETIC=PASS')

def snapshot(project):
    # Protect complete earlier P2 outputs, not only S3. No log modifications in S4.
    old={p:sha(p) for p in sorted((project/'outputs/P2').rglob('*')) if p.is_file() and 'EESM23' not in p.relative_to(project/'outputs/P2').parts}
    old.update(pre.accepted_c(project));old.update({p:sha(p) for p in (project/'plan').glob('P2*.md')});return old

def execute(project):
    before=None;old={};summary={};rc=40;t7='NOT_RUN';reason='TECHNICAL_FAILURE';raw=None;rec=None
    try:
        logs=[]
        for seed in (1,12345):
            env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};x=subprocess.run([sys.executable,str(HERE/'s4.py'),'--self-test'],cwd=project,env=env,check=True,capture_output=True);logs.append(x.stdout);print(x.stdout.decode(),end='',flush=True)
        need(logs[0]==logs[1],'SYNTHETIC_T7_MISMATCH');before=a.preflight(project);s.modules(project);s.rule(project)
        for name,v in s.LOCKED_ENV.items():need(__import__(name).__version__==v,'LOCKED_ENV_MISMATCH '+name)
        r.check_plan_v11(project);a.plan_check(project);old=snapshot(project)
        # Verify accepted S3 published files before using its implementation.
        src=project/'outputs/P2/EESM19/R3';m=r.read(src/'r3_t7_manifest.json');need(m['byte_identical'] is True and len(m['files'])==11 and all(sha(pre.safe(src,k))==v for k,v in m['files'].items()),'S3_ACCEPTED_MANIFEST_MISMATCH')
        raw=project.parent/'Shared_Data/raw/EESM23_ds005178';base=project/'.p2_s4_staging';dw=base/'download';rec=acquire(raw,dw);mf=dw/'download_manifest.json'
        key=r.token(rec,r.inventory(HERE),s.LOCKED_ENV,sha(project/'plan/P2_REPLICATION_PLAN_v1.1.md'));stages=[]
        for seed in (1,12345):
            folder=base/key[:20]/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);done=folder/'complete.json';pub=folder/'publish'
            if done.exists():need(r.read(done)==r.inventory(pub),'STAGE_MANIFEST_MISMATCH');log(f'P2_S4_STAGE_REUSED={seed}')
            else:
                env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};subprocess.run([sys.executable,str(HERE/'s4.py'),'--project',str(project),'--stage',str(folder),'--raw',str(raw),'--manifest',str(mf),'--runkey',key],cwd=project,env=env,check=True);r.put(done,r.inventory(pub))
            stages.append(pub)
        i1,i2=map(r.inventory,stages);need(i1 and i1==i2,'T7_BYTE_MISMATCH');t7=f'{len(i1)}/{len(i1)}';log('P2_S4_T7=PASS files='+t7)
        verify_raw(raw,rec);need(a.protected(project)==before and snapshot(project)==old,'PROTECTED_PREPUBLICATION_CHANGED');dest=project/'outputs/P2/EESM23';need(not dest.exists() or set(r.inventory(dest))<=set(i1)|{'r3_t7_manifest.json','download_manifest.json'},'UNEXPECTED_OUTPUTS')
        for k,v in i1.items():need(not (dest/k).exists() or sha(dest/k)==v,'PUBLICATION_CONFLICT '+k)
        for k in i1:once(dest/k,(stages[0]/k).read_bytes())
        r.put(dest/'download_manifest.json',rec);r.put(dest/'r3_t7_manifest.json',{'seeds':[1,12345],'byte_identical':True,'files':i1});summary=r.read(dest/'r3_summary.json');rc=0 if summary['status']=='PASS' else 30
        if summary['status']=='FAIL':
            for x in r.read(dest/'r3_format_handoff.json'):log('P2_S4_FORMAT_HANDOFF='+json.dumps(x,ensure_ascii=False,sort_keys=True))
    except Exception as e:traceback.print_exc();reason=str(e)
    finally:
        if before is not None:
            try:
                need(a.protected(project)==before and (not old or snapshot(project)==old),'PROTECTED_POST_CHANGED');log('P2_PROTECTED_POST=PASS files=2233');log('P2_PRIOR_ACCEPTED_UNCHANGED=YES')
                if rec is not None:verify_raw(raw,rec)
            except Exception:traceback.print_exc();rc=40;reason='POST_VERIFY_FAILED'
        log('UESTC=NOT_RUN');log('SIGNALS_DOWNLOADED=NONE');log('EXIT_CODE='+str(rc));p=summary.get('scorer1',{});ci=p.get('ICC_ci95',['NA','NA']);status=summary.get('status','FAIL') if rc!=40 else 'FAIL'
        log(f"P2_S4={status} N={summary.get('N','NA')} NIGHTS={summary.get('NIGHTS','NA')} ICC={p.get('ICC','NA')}[{ci[0]};{ci[1]}] SD_WITHIN={p.get('within_SD_min','NA')} OVERLAP={summary.get('OVERLAP','UNKNOWN')} T7={t7}"+(f' REASON={summary.get("reason",reason)}' if status!='PASS' else ''))
    return rc
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--stage',type=Path);p.add_argument('--raw',type=Path);p.add_argument('--manifest',type=Path);p.add_argument('--runkey');p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:synthetic();sys.exit(0)
    if args.stage:stage(args.project.resolve(),args.stage.resolve(),args.raw.resolve(),args.manifest.resolve(),args.runkey);sys.exit(0)
    sys.exit(execute(args.project.resolve()))
