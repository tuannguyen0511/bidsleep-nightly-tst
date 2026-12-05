"""Director-approved S5B. Read only selected CSV/TXT members, then QC, then unchanged S3 statistics."""
from __future__ import annotations
import argparse,csv,datetime as dt,hashlib,io,itertools,json,math,os,re,subprocess,sys,tempfile,traceback,zlib,zipfile,contextlib
from collections import Counter,defaultdict
from pathlib import Path,PurePosixPath
import audit as u
import s5 as s
import r3 as q
import pair_exception as pe
r=q.r; a=q.a; need=q.need; sha=q.sha; once=q.once; log=q.log
HERE=Path(__file__).resolve().parent
LABEL='PRESPECIFIED_R3'; NBOOT=2000; CAP=u.CAP
class Handoff(RuntimeError): pass
ORIGINAL_R3={'r3_native_qc_records.json': '37517e5f3dc66819f61f5a7bb8ace1921282415f10551d2defa5c3eb0985b570', 'input_manifest.json': '104ae75250182671aff85737ddeb760dc5379183b7936117b8761a57ad2f131f', 'r3_qc.json': 'c49075a0a961fd20799c0a8a9ed509ffd739bc1c05e5685d9461e68c025e11d3', 'r3_summary.json': 'adf97b3c258f86894aa22536d08bd83316a5d6c1a4253b61f0c004516e7f00a3', 'handoff.json': '5eb7a78c211e1f37891299fedeecbf26d5a30603b9e4142c68ca8b595d0afd19', 'r3_t7_manifest.json': '17d93461bb597530c362e01b50a6c15558272fa655134493c31587da14b4c608'}
RULE_SHA='2de7b9d3d33eccdf93b2276fc773ca24c708c44e671cf3f2178e8d4b5d1c2c15'
ORIGINAL_HF1={'handoff.json': '0ccd4de893aede45668c7b4f1a030d1a8e6378c028857de0adc5c568f01fc4c3', 'input_manifest.json': '104ae75250182671aff85737ddeb760dc5379183b7936117b8761a57ad2f131f', 'parser_correction.json': '94e97291f00d8564e01e8667dd2c0089a60b8511fffa1fffdc50b45e1f36bbfe', 'r3_native_qc.csv': '0bba254e8c7ffb0055cf2d7cd368642b1e6c382c196ace17f99325569e8feb9e', 'r3_native_qc_records.json': '48280d6019726220be64d32e47e53d6d21415bba5cfd7f7d22fb279036027a11', 'r3_qc.json': 'cca01f8eac470e5bc2e68a57892ea6f1ae30ab0725d16cdbe8f2feee287a376d', 'r3_summary.json': '1983fb06bafad026acfc3ea8ccdd712b0406464eb38376506235432f324d87da', 'r3_t7_manifest.json': '634b8e1706e004262f99832aecce338cee897dfd5707e9bac9a78d894f9db28b'}
CORRECTION={'classification': 'CORRECTION', 'scope': 'terminal zero-length Wake interval only', 'diagnostic_zip_sha256': '3e45b7e2c373bce1a9452416dd72f90049e587a17e3f133a873b82a988a6a8d8', 'original_hf1_s5b_py_sha256': 'ba3efcd24402b188426012282f46b3e39df756631781fc3b107b1e12842732c2', 'scorer_rule_sha256': '2de7b9d3d33eccdf93b2276fc773ca24c708c44e671cf3f2178e8d4b5d1c2c15', 'observed_key': 'SLP013/Day1/Expert2', 'observed_marker': 'Wake\t33660\t33660', 'rule': 'One final Wake marker [t,t) at preceding interval end on native grid has no duration and contributes zero epochs. Reject interior, multiple, off-grid, non-Wake or non-contiguous zero intervals. No endpoint or label change.', 'prior_outputs': 'R3 and R3/HF1 retained; output R3/HF2', 'thresholds_changed': False, 'model_changed': False, 'no_download': True}

HF3_RULING_SHA='65e4a6bea829f66181af0439cf242ac83d491b6400349f38b72747d4509651dd'
HF2_STAGE='.p2_s5b_staging/a764a965110ba31b96fa/seed_1'
CHECKPOINT_SHA={1:'650bc90dfc469626de1bc02268b218a6d5f97ea739273adb80eb997ead1cfd0b',2:'7e65babaab6b19e4262d92fd29013d674578e998e97e033cfe207f83d24138bb',3:'23763eb845193316f9d105f9c1ad93a7728fe07c87b50feb1c1caf3b11ea3836'}
EXCEPTION={'classification':'POST_OUTCOME_GATE_EXCEPTION','scope':'scorer-difference signals Pair12, Pair13, Pair23 only','threshold':0.10,'ruling_sha256':HF3_RULING_SHA,'threshold_changed':False,'formulas_changed':False,'failed_ICC_difference':'diagnostic only; model quantities flagged FAIL','checkpoint_sha256':{str(k):v for k,v in CHECKPOINT_SHA.items()},'T7':'seed 1 reuses verified HF2 bootstrap; seed 12345 independently computes; compare published bytes'}

def exception_log(project):
    need(sha(HERE/'DIRECTOR_RULING_HF3.md')==HF3_RULING_SHA,'DIRECTOR_RULING_SHA_MISMATCH')
    p=project/'logs/DEVIATION_LOG.md';raw=p.read_bytes();marker='P2-S5B-HF3_GATE_EXCEPTION';msg='Difference signals only: retain threshold 0.10 and estimators; failed ICC diagnostic only, model_gate=FAIL; continue all three pairs; Director ruling SHA256 '+HF3_RULING_SHA
    found=[line for line in raw.decode('utf-8-sig').splitlines() if marker in line]
    if found:need(len(found)==1 and msg in found[0] and '| POST_OUTCOME_GATE_EXCEPTION |' in found[0],'HF3_DEVIATION_CONFLICT')
    else:
        line=f'| {dt.datetime.now(dt.timezone.utc).date()} | {marker} | {msg} | Director P2-S5B-HF3 | After observed E1/E2/E3 and Pair12 | Director | POST_OUTCOME_GATE_EXCEPTION |\n'
        with p.open('ab') as f:f.write((b'' if raw.endswith(b'\n') else b'\n')+line.encode());f.flush();os.fsync(f.fileno())
    log('P2_S5B_HF3_DEVIATION_ROW=PASS SHA256='+sha(p));return sha(p)

def verify_checkpoints(project):
    root=project/HF2_STAGE/'checkpoints';need(root.is_dir(),'HF2_CHECKPOINTS_MISSING')
    for i,h in CHECKPOINT_SHA.items():
        p=root/f'scorer{i}'/f'scorer{i}_bootstrap.json';need(p.is_file() and not p.is_symlink() and sha(p)==h,'HF2_CHECKPOINT_SHA_MISMATCH '+str(i));d=r.read(p);need(len(d['records'])==NBOOT and all(x['draw']==j+1 for j,x in enumerate(d['records'])),'HF2_CHECKPOINT_DRAW_MISMATCH')
    log('P2_S5B_HF3_CHECKPOINT_SHA=PASS 3/3');return root

def reuse_bootstraps(project,work,seed,records,mods):
    old=verify_checkpoints(project)
    for i,h in CHECKPOINT_SHA.items():
        kind=f'scorer{i}';primary={(x['participant_id'],x['night_index']) for x in records if x['scorer']==1 and x['eligible']};data=[x for x in q.groups_for(records,i) if (x['participant_id'],x['night_index']) in primary];counts=Counter(x['participant_id'] for x in data);df=q.pd.DataFrame([{'participant_id':x['participant_id'],'y':x['y']} for x in data if counts[x['participant_id']]>=2]);token,_=mods[0].bootstrap_token(df,'p2_s3_'+kind,NBOOT,q.SEED);src=old/kind/(kind+'_bootstrap.json');need(r.read(src)['input_sha256']==token,'HF2_BOOTSTRAP_INPUT_MISMATCH '+kind)
        if seed==1:
            target=work/kind/src.name;once(target,src.read_bytes());need(sha(target)==h,'MIGRATION_SHA_MISMATCH '+kind)
    log('P2_S5B_HF3_BOOTSTRAP_REUSED='+('3/3' if seed==1 else '0/3 INDEPENDENT_T7'))

def verify_old_r3(dest):
    root=dest/'R3';need({p.name for p in root.iterdir() if p.is_file()}==set(ORIGINAL_R3),'ORIGINAL_R3_ROOT_FILES_CHANGED')
    for name,h in ORIGINAL_R3.items():need(sha(root/name)==h,'ORIGINAL_R3_SHA_CHANGED '+name)
    need(r.inventory(root/'HF1')==ORIGINAL_HF1,'HF1_OUTPUT_SHA_CHANGED')

def correction_log(project):
    p=project/'logs/DEVIATION_LOG.md';raw=p.read_bytes();marker='P2-S5B_HF2_TERMINAL_EMPTY_INTERVAL_CORRECTION'
    msg='Ignore one terminal zero-length Wake marker contiguous with preceding end on native grid; zero epochs; diagnostic SHA '+CORRECTION['diagnostic_zip_sha256']+'; original scorer_rule SHA '+RULE_SHA+'; no gate or formula changes; original and HF1 NOT_RUN preserved; output R3/HF2'
    found=[line for line in raw.decode('utf-8-sig').splitlines() if marker in line]
    if found:need(len(found)==1 and msg in found[0] and '| CORRECTION |' in found[0],'HF2_CORRECTION_LOG_CONFLICT')
    else:
        line=f'| {dt.datetime.now(dt.timezone.utc).date()} | {marker} | {msg} | Director P2-S5B / format diagnostic | After original QC HANDOFF | Executor | CORRECTION |\n'
        with p.open('ab') as f:f.write((b'' if raw.endswith(b'\n') else b'\n')+line.encode());f.flush();os.fsync(f.fileno())
    log('P2_S5B_HF2_CORRECTION_ROW=PASS')


def guard(ok,msg):
    if not ok: raise Handoff(msg)

def keyset():
    return {(f'SLP{p:03d}',d,e) for p in range(1,21) for d in (1,2,3) if not (p in (4,20) and d==2) for e in (1,2,3)}

def snapshot(project):
    out=project/'outputs/P2'; excluded={('UESTC','scorer_rule.json'),('UESTC','scorer_rule.sha256')}
    old={p:sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.relative_to(out).parts[:2]!=('UESTC','R3') and p.relative_to(out).parts not in excluded}
    old.update(q.pre.accepted_c(project));old.update({p:sha(p) for p in (project/'plan').glob('P2*.md')});return old

def source(project,raw):
    dest=project/'outputs/P2/UESTC'; prev=r.read(project/'.p2_s5_staging/acquisition.json'); inv=prev['inventory'];s.verify(raw,prev['records']);need(inv['node']['id']=='gx36m' and inv['node']['attributes']['public'] is True and inv['license']['attributes']['name']=='CC0 1.0 Universal','LICENSE_GATE')
    audit=dest/'S5A'; mf=r.read(audit/'audit_manifest.json');need(mf['analysis']=='AUDIT_ONLY' and mf['statistics']=='NONE','AUDIT_MANIFEST_GATE');need(all(sha(s.safe(audit,k))==v for k,v in mf['files'].items()),'S5A_MANIFEST_CHANGED')
    rec=r.read(audit/'input_manifest.json');u.verify_books(raw,rec);need({x['path'] for x in rec}==set(u.BOOKS+[u.README]),'BOOK_MANIFEST')
    docs=u.lines_of((raw/u.README).read_bytes());need(len(docs)>=17,'README_LINES_MISSING');za=r.read(audit/'zip_directory_audit.json');need(not za['stop'] and len(za['directories'])==20,'DIRECTORY_AUDIT_INCOMPLETE')
    return inv,rec,docs,za

def select(za):
    pairs={}; archives={}
    for ar in za['directories']:
        rel=ar['archive'];pid=PurePosixPath(rel).stem;need(rel in u.ZIPS and rel not in archives,'ARCHIVE_IDENTITY');archives[rel]=ar
        chosen=set(ar['scoring_candidates']);need(len(chosen)==len(ar['scoring_candidates']),'DUPLICATE_CANDIDATE')
        for m in ar['members']:
            if m['name'] not in chosen:continue
            ext=PurePosixPath(m['name'].replace('\\','/')).suffix.lower();k=u.member_key(pid,m['name']);need(ext in ('.csv','.txt') and k in keyset(),'INVALID_SCORING_MEMBER '+m['name']);need(not re.search(r'\.edf(?:\b|$)',m['name'],re.I),'EDF_FORBIDDEN')
            need(0<m['compressed_bytes']<=CAP and 0<m['uncompressed_bytes']<=CAP and not m['flags']&1 and m['method'] in (0,8),'MEMBER_CAP_OR_METHOD')
            kk=(*k,ext);need(kk not in pairs,'DUPLICATE_SCORING_MEMBER '+repr(kk));pairs[kk]=(rel,m)
        need(chosen=={m['name'] for rel2,m in pairs.values() if rel2==rel},'MISSING_CANDIDATE')
    need(set(archives)==set(u.ZIPS) and set(pairs)=={(*k,e) for k in keyset() for e in ('.csv','.txt')} and len(pairs)==348,'EXPECTED_348_LABEL_MEMBERS')
    return pairs,archives

def lock(dest,docs,za):
    rule={'analysis':LABEL,'director_order':'P2-S5B','primary':'Expert1','sensitivity':['Expert2','Expert3'],'consensus':'NONE','epoch_seconds':30,'binary_map':{'0':0,'1':1,'2':1,'3':1,'4':1,'other_or_blank':-1},'unknown_gate_strict_gt_fraction':.01,'night_order':'Day1<Day2<Day3; SLP004 and SLP020 lack Day2; never renumber','native_span':'TXT same scorer, explicit start/end unit or clock time; 30 s grid; missing CSV epochs invalid','eligible':{'reference_hours_min':4,'label_valid_pct_min':80},'duration_QC_strict_gt_epochs':1,'duration_QC_gate_strict_gt_fraction':.05,'TST_QC_strict_gt_min':1,'TST_QC_gate_strict_gt_fraction':.10,'min_people_two_eligible':8,'README_SHA256':u.README_SHA,'README_evidence':[{'file':u.README,'line':i,'quote':docs[i-1]} for i in (11,13,15,17)],'central_directory_payload_sha256':r.token(za),'csv_policy':'Explicit stage header or a single column of ordered labels; named epoch index or time when present. No choosing a map or column by TST agreement. Unresolvable layouts handoff.','txt_policy':'Explicit start/end with time units, clock times, or explicitly labelled time columns; do not infer numeric units or end convention from TST.','xlsx_policy':'TST(min) QC only; match participant/day by explicit identifiers, row/column/sheet headers; no row-order inference.'}
    r.put(dest/'scorer_rule.json',rule); h=sha(dest/'scorer_rule.json');once(dest/'scorer_rule.sha256',(h+'  scorer_rule.json\n').encode());log('P2_S5B_SCORER_RULE_LOCKED_SHA256='+h);return h

def verify_lock(dest,h):
    need(sha(dest/'scorer_rule.json')==h and (dest/'scorer_rule.sha256').read_text().split()[0]==h,'SCORER_RULE_CHANGED')

def extract_all(raw,base,inv,pairs,archives,h,request=u.fetch_range):
    by={x['path']:x for x in inv['files']}; result=[]; n=0
    for rel,ar in sorted(archives.items()):
        x=by[rel];need(x['size']==ar['size_bytes'] and x['download'],'REMOTE_ARCHIVE_CHANGED');get=lambda lo,hi:request(x['download'],x['size'],lo,hi)
        # Revalidate the central directory against S5A before any member content from this archive.
        current=u.central(get,x['size']);need(current==ar['members'],'CENTRAL_DIRECTORY_CHANGED '+rel)
        for k,(origin,m) in sorted(pairs.items()):
            if origin!=rel:continue
            pid,d,e,ext=k; path=f'S5B_labels/{pid}/Day{d}/Expert{e}{ext}';target=s.safe(raw,path);cp=base/'members'/(pid+f'_Day{d}_Expert{e}'+ext+'.json');meta={'path':path,'archive':rel,'member':m['name'],'size':m['uncompressed_bytes'],'crc32':m['crc32'],'scorer_rule_sha256':h,'central_member_sha256':r.token(m)}
            if cp.exists():
                rec=r.read(cp);need(all(rec.get(k0)==v for k0,v in meta.items()) and target.is_file() and sha(target)==rec['sha256'] and target.stat().st_size==meta['size'],'MEMBER_CHECKPOINT_CONFLICT '+path);need(f'{zlib.crc32(target.read_bytes())&0xffffffff:08x}'==meta['crc32'],'MEMBER_CACHE_CRC');status='REUSED'
            else:
                data=u.extract(get,m);u.lines_of(data);need(b'\x00' not in data,'NON_TEXT_MEMBER');once(target,data);rec={**meta,'sha256':sha(target)};r.put(cp,rec);status='EXTRACTED'
            result.append(rec);n+=1;log(f'P2_S5B_MEMBER={n}/348 {status} {path}')
    need(n==348,'MEMBER_COUNT');result.sort(key=lambda x:x['path']);once(raw/'SHA256_MANIFEST_S5B.txt',''.join(f'{x["sha256"]}  {x["path"]}\n' for x in result).encode());return result

def verify_members(raw,rec,h):
    need(len(rec)==348 and len({x['path'] for x in rec})==348,'MANIFEST_COUNT');need((raw/'SHA256_MANIFEST_S5B.txt').read_bytes()==''.join(f'{x["sha256"]}  {x["path"]}\n' for x in rec).encode(),'MEMBER_MANIFEST_CHANGED')
    for x in rec:
        p=s.safe(raw,x['path']);need(x['scorer_rule_sha256']==h and p.stat().st_size==x['size'] and sha(p)==x['sha256'],'MEMBER_SHA_MISMATCH '+x['path'])

def normal(x):return re.sub(r'[^a-z0-9]+',' ',re.sub(r'(?<=[a-z])(?=[A-Z])',' ',str(x if x is not None else '')).casefold()).strip()
def numeric(x):
    try:v=float(str(x).strip());return v if math.isfinite(v) else None
    except (ValueError,TypeError):return None

def stage_value(x):
    t=str(x).strip();v=numeric(t)
    if v==0:return 0,None
    if v in (1,2,3,4):return 1,None
    return -1,t or '<BLANK>'

def table(text):
    # Preserve blank rows as blank label epochs; only remove final newline through splitlines.
    lines=text.splitlines();guard(bool(lines),'EMPTY_TEXT');non=[x for x in lines if x.strip()];guard(bool(non),'EMPTY_TEXT')
    d=max((',', '\t',';'),key=lambda v:sum(x.count(v) for x in non[:20]));
    if not any(d in x for x in non[:20]):return [[x.strip()] for x in lines]
    rows=list(csv.reader(io.StringIO(text),delimiter=d));w=max(map(len,rows));guard(w<=32 and all(len(x) in (0,w) for x in rows),'RAGGED_TABLE');return [x if x else ['']*w for x in rows]

START=r'\b(?:start|onset|begin|from)\b'; END=r'\b(?:end|stop|finish|until|to)\b'
UNIT=r'\b(?:milliseconds?|msec|ms|seconds?|secs?|sec|s|minutes?|mins?|min|hours?|hrs?|hr|h)\b'
def factor(unit):
    t=unit.casefold();return .001 if t in ('ms','msec','millisecond','milliseconds') else 1 if t in ('s','sec','secs','second','seconds') else 60 if t in ('min','mins','minute','minutes') else 3600

def clock(x):
    t=str(x).strip();m=re.fullmatch(r'(\d{1,3}):(\d{2}):(\d{2}(?:\.\d+)?)',t)
    if m and int(m[2])<60 and float(m[3])<60:return int(m[1])*3600+int(m[2])*60+float(m[3]),'clock'
    m=re.fullmatch(r'(\d{1,2}):(\d{2})',t)
    if m and int(m[1])<24 and int(m[2])<60:return int(m[1])*3600+int(m[2])*60,'clock'
    for f in (None,'%Y/%m/%d %H:%M:%S','%Y/%m/%d %H:%M:%S.%f','%Y-%m-%d %H:%M:%S.%f','%Y-%m-%d %H:%M:%S','%Y/%m/%d %H:%M','%Y-%m-%d %H:%M'):
        try:
            z=dt.datetime.fromisoformat(t) if f is None else dt.datetime.strptime(t,f)
            if not re.search(r'\d:\d',t):continue
            return (z-dt.datetime(1970,1,1,tzinfo=z.tzinfo)).total_seconds(),'datetime'
        except ValueError:pass
    return None,None

def time_val(x,header,docunit=None):
    v,kind=clock(x)
    if kind:return v,kind
    x=str(x).strip();m=re.fullmatch(r'([-+]?\d+(?:\.\d+)?)\s*([a-zA-Z]+)?',x);guard(bool(m),'TIME_VALUE_NOT_READABLE '+repr(x));unit=m[2] or (re.search(UNIT,normal(header)).group() if re.search(UNIT,normal(header)) else docunit);guard(unit is not None and re.fullmatch(UNIT,unit,re.I),'NUMERIC_TIME_UNIT_UNDOCUMENTED '+repr(header));return float(m[1])*factor(unit),'relative'

def duration(start,end):
    v,k=start;w,l=end;guard(k==l,'MIXED_TIME_TYPES');delta=w-v
    if k=='clock' and delta<0:delta+=86400
    guard(0<delta<=48*3600,'NATIVE_DURATION_OUT_OF_RANGE');return delta

def txt_span(text,docs):
    # HF1: actual exported TXT: stage<TAB>start<TAB>end, numeric seconds.
    # Unit independently verified on all 18 diagnostic pairs: exact 30 s stage
    # expansion vs CSV, and exact TXT span/60 vs separately published TRT(min).
    rows=[line.split('\t') for line in text.splitlines() if line.strip()]
    if rows and all(len(row)==3 and re.fullmatch(r'[+-]?\d+(?:\.0+)?',row[1].strip()) and re.fullmatch(r'[+-]?\d+(?:\.0+)?',row[2].strip()) for row in rows):
        guard(len(docs)>=17 and 'start time and end time' in docs[10] and '30 seconds per epoch' in docs[10], 'TXT_README_EVIDENCE_MISSING')
        # First field is a text stage label; numeric stage tokens alone are not this layout.
        guard(all(re.fullmatch(r'[A-Za-z][A-Za-z0-9 _-]*',row[0].strip()) for row in rows),'TXT_STAGE_FIELD_UNRESOLVED')
        intervals=[(float(row[1]),float(row[2])) for row in rows]; first=intervals[0][0]; last=intervals[-1][1]
        guard(first>=0 and 0<last-first<=48*3600,'TXT_NATIVE_DURATION_OUT_OF_RANGE')
        # Empty terminal Wake marker [t,t) represents no epoch. Preserve native end.
        zero=[i for i,(a,b) in enumerate(intervals) if a==b]
        if zero:
            guard(zero==[len(intervals)-1] and len(intervals)>=2 and rows[-1][0].strip()=='Wake' and intervals[-2][1]==last,'TXT_ZERO_INTERVAL_UNRESOLVED')
            intervals=intervals[:-1]
        guard(all(a<b and (a-first)%30==0 and (b-first)%30==0 for a,b in intervals),'TXT_INTERVAL_NOT_30S_GRID')
        guard(all(b[0]>=a[1] for a,b in zip(intervals,intervals[1:])),'TXT_INTERVAL_ORDER')
        return last-first,(first,'relative'),'TXT_STAGE_START_END_SECONDS_HF2_TERMINAL_EMPTY_WAKE' if zero else 'TXT_STAGE_START_END_SECONDS_HF1'
    # Only an unambiguous unit from the TXT-format documentation may resolve numeric times.
    relevant=[docs[i-1] for i in (11,13,15,17) if i<=len(docs) and re.search(r'\btxt\b',docs[i-1],re.I)]
    units={factor(m.group()) for l in relevant for m in re.finditer(r'\b(?:milliseconds?|seconds?|minutes?|hours?)\b',l,re.I) if re.search(r'(?:start|end|time|unit)',l,re.I)}
    docunit={.001:'ms',1:'s',60:'min',3600:'h'}.get(next(iter(units))) if len(units)==1 else None
    # Key/value records: explicit start and end (not the first/last arbitrary number).
    kv={}
    for line in text.splitlines():
        m=re.match(r'^\s*(?P<key>[^:=\t]{1,70})\s*(?:[:=\t])\s*(?P<value>.+?)\s*$',line)
        if m:
            h=normal(m['key']);typ='start' if re.search(START,h) and not re.search(END,h) else 'end' if re.search(END,h) and not re.search(START,h) else None
            if typ and not re.search(r'epoch|stage|label',h):kv.setdefault(typ,[]).append((m['key'],m['value']))
    if set(kv)=={'start','end'} and all(len(v)==1 for v in kv.values()):
        h,x=kv['start'][0];j,y=kv['end'][0];st=time_val(x,h,docunit);en=time_val(y,j,docunit);return duration(st,en),st,'TXT_EXPLICIT_START_END'
    # Tabular intervals: explicit start and end columns; one or multiple rows.
    for sep in ('\t',',',';'):
        ll=[x for x in text.splitlines() if x.strip()];rows=list(csv.reader(ll,delimiter=sep))
        for i,row in enumerate(rows[:20]):
            hs=[normal(x) for x in row];st=[j for j,h in enumerate(hs) if re.search(START,h) and not re.search(END,h)];en=[j for j,h in enumerate(hs) if re.search(END,h) and not re.search(START,h)]
            if len(st)!=1 or len(en)!=1:continue
            j,k=st[0],en[0];data=rows[i+1:];guard(bool(data) and all(len(x)==len(row) for x in data),'TXT_INTERVAL_TABLE_RAGGED');pairs=[(time_val(x[j],row[j],docunit),time_val(x[k],row[k],docunit)) for x in data];first=pairs[0][0];last=pairs[-1][1];span=duration(first,last)
            offsets=[]
            for aa,bb in pairs:
                off=aa[0]-first[0];off=off+86400 if aa[1]=='clock' and off<0 else off;length=duration(aa,bb);offsets.append((off,off+length))
            guard(all(v>=0 and w<=span+1e-6 for v,w in offsets) and all(b[0]>=aa[1]-1e-6 for aa,b in zip(offsets,offsets[1:])),'TXT_INTERVAL_ORDER');return span,first,'TXT_START_END_COLUMNS'
    # Explicitly documented two clock times in a start/end record (no naked numeric unit guesses).
    if any(re.search(r'start|begin',l,re.I) and re.search(r'end|stop',l,re.I) for l in relevant):
        ll=[x.strip() for x in text.splitlines() if x.strip()]
        if len(ll)==2 and all(clock(x)[1] for x in ll):
            st,en=map(clock,ll);return duration(st,en),st,'TXT_DOCUMENTED_TWO_CLOCK_LINES'
    # Headerless annotation rows: require README to explicitly give the first two columns
    # as start and end, not merely mention both terms somewhere.
    order_doc=[l for l in relevant if re.search(r'(?:first\s+(?:two|2)\s+columns|columns?\s*(?:are|:|=)|format\s*(?:is|:|=))\s*(?:the\s+)?(?:start|begin)(?:\s+time)?(?:\s*\([^)]*\))?\s*[,;，/\t]\s*(?:end|stop)(?:\s+time)?',l,re.I)]
    if order_doc:
        ll=[x for x in text.splitlines() if x.strip()];rr=table('\n'.join(ll));guard(all(len(x)>=2 for x in rr),'TXT_DOCUMENTED_COLUMNS_MISSING');pp=[(time_val(x[0],'start',docunit),time_val(x[1],'end',docunit)) for x in rr];st=pp[0][0];en=pp[-1][1];span=duration(st,en);offsets=[]
        for aa,bb in pp:
            off=aa[0]-st[0];off=off+86400 if aa[1]=='clock' and off<0 else off;offsets.append((off,off+duration(aa,bb)))
        guard(all(v>=0 and w<=span+1e-6 for v,w in offsets) and all(b[0]>=aa[1]-1e-6 for aa,b in zip(offsets,offsets[1:])),'TXT_INTERVAL_ORDER');return span,st,'TXT_DOCUMENTED_HEADERLESS_START_END'
    raise Handoff('TXT_NATIVE_SPAN_UNRESOLVED')

STAGE_HEADERS={'stage','sleep stage','sleep stages','sleep staging','scoring','sleep scoring','score','label','labels','hypnogram','sleep stage label','sleep stage labels','stage label','stage code','sleep stage code','sleep state','class'}
def csv_labels(text,span,first,docs):
    rows=table(text);w=len(rows[0]);guard(w>0 and all(len(x)==w for x in rows),'CSV_WIDTH');h=[normal(v) for v in rows[0]];stage=[j for j,v in enumerate(h) if v in STAGE_HEADERS or re.fullmatch(r'(?:sleep )?stag(?:e|ing) (?:index|value|number|id)',v)];index=None;tim=None;skip=0
    if len(stage)==1:col=stage[0];skip=1
    elif w==1:
        col=0
        # Single-column numeric text is a sequence; ambiguous numeric first row is NOT silently removed.
        if h[0] in ('value','values','data','sleep label'):skip=1
        elif numeric(rows[0][0]) is None and rows[0][0].strip() and h[0] in STAGE_HEADERS:skip=1
    elif w==2 and h[0] in ('','index','unnamed 0','epoch','epoch index','epoch number') and h[1] in ('0','1','value','values'):
        col=1;skip=1;index=0 # explicit index plus pandas default numeric column header
    else:raise Handoff('CSV_STAGE_COLUMN_UNRESOLVED '+repr(rows[0]))
    if skip:
        ix=[j for j,v in enumerate(h) if j!=col and v in ('epoch','epoch index','epoch number','epoch no','index','unnamed 0','')];tx=[j for j,v in enumerate(h) if j!=col and re.search(r'\b(?:onset|start|time|timestamp)\b',v)]
        if index is None and len(ix)==1:index=ix[0]
        if len(tx)==1:tim=tx[0]
        guard(len(ix)<=1 and len(tx)<=1 and not (index is not None and tim is not None),'CSV_GRID_COLUMNS_AMBIGUOUS')
        guard(w==1+int(index is not None or tim is not None),'CSV_EXTRA_COLUMNS_UNRESOLVED')
    guard(skip or w==1,'CSV_HEADER_REQUIRED');data=rows[skip:];guard(bool(data),'EMPTY_CSV_LABELS');unknown=Counter();ys=[]
    for row in data:
        y,bad=stage_value(row[col]);ys.append(y)
        if bad is not None:unknown[bad]+=1
    if index is not None:
        raw=[numeric(row[index]) for row in data];guard(all(x is not None and x==int(x) for x in raw),'CSV_NONINTEGER_EPOCH_INDEX');start=raw[0];guard(start in (0,1),'CSV_INDEX_BASE_UNRESOLVED');positions=[int(x-start) for x in raw];mode='EXPLICIT_INDEX_0_OR_1'
    elif tim is not None:
        vals=[time_val(row[tim],rows[0][tim]) for row in data];guard(all(k==first[1] for _,k in vals),'CSV_TXT_TIME_TYPE_MISMATCH');offsets=[v-first[0] for v,k in vals];offsets=[v+86400 if first[1]=='clock' and v<0 else v for v in offsets];guard(all(abs(v/30-round(v/30))<1e-6 for v in offsets),'CSV_NON30S_GRID');positions=[int(round(v/30)) for v in offsets];mode='EXPLICIT_TIME'
    else:positions=list(range(len(data)));mode='ORDERED_VECTOR_FROM_TXT_START'
    guard(all(b>a for a,b in zip(positions,positions[1:])) and min(positions)>=0,'CSV_EPOCH_ORDER');return list(zip(positions,ys)),unknown,mode,skip

# Excel matching by literal SLP identifier or numeric ID under an explicit participant header.
def pidval(x,explicit=False):
    m=re.search(r'\bSLP[ _-]*0*(\d{1,3})(?!\d)',str(x),re.I)
    if m and 1<=int(m[1])<=20:return f'SLP{int(m[1]):03d}'
    v=numeric(x)
    if explicit and v is not None and v==int(v) and 1<=v<=20:return f'SLP{int(v):03d}'
    return None

def dayval(x,explicit=False):
    m=re.search(r'(?:day|night|session)[ _-]*0*([123])(?!\d)',str(x),re.I)
    if m:return int(m[1])
    if re.search(r'\b(?:first|second|third|1st|2nd|3rd)\s*(?:night|day|session)\b',str(x),re.I):return u.night(x)
    if explicit and numeric(x) in (1,2,3):return int(numeric(x))
    return None

def merged(rows,merges,i,j):
    if j in rows.get(i,{}):return rows[i][j]
    for v in merges:
        aa,bb=v.split(':');ra=int(re.search(r'\d+',aa)[0]);rb=int(re.search(r'\d+',bb)[0]);ca=u.cell_col(aa);cb=u.cell_col(bb)
        if ra<=i<=rb and ca<=j<=cb:return rows.get(ra,{}).get(ca)
    return None

def excel_qc(path,expert):
    found={}
    for name,rows,merges,forms in u.workbook(path.read_bytes()):
        if rows.get(1,{}).get(4)!='TST(min)':continue
        guard('D1:F1' in merges and rows.get(2,{}).get(1)=='Subjects ID' and [rows[2].get(j) for j in (4,5,6)]==['Day 1','Day 2','Day 3'],'XLSX_HF1_HEADER_UNRESOLVED')
        # A later merged metric block (e.g. WASO at D24:F24) repeats subject IDs.
        boundaries=[int(m[1]) for v in merges if (m:=re.fullmatch(r'D(\d+):F\1',v)) and int(m[1])>1]
        end=min(boundaries,default=max(rows)+1)
        for i,row in sorted(rows.items()):
            if i<=2 or i>=end:continue
            pid=pidval(row.get(1))
            if not pid:continue
            for j in (4,5,6):
                day=dayval(rows[2][j]);key=(pid,day,expert);v=numeric(row.get(j));loc=f'{name}!{u.colname(j)}{i}'
                if key not in keyset():
                    guard(v is None,'XLSX_UNEXPECTED_DAY_TST '+loc);continue
                guard(v is not None and 0<=v<=1440,'XLSX_TST_MISSING_OR_RANGE '+loc)
                guard(key not in found,'XLSX_DUPLICATE_TST '+repr(key))
                found[key]={'TST_min':v,'file':path.name,'cell':loc,'cached_formula':loc.split('!')[-1] in forms}
        # Only the first TST block with explicit hierarchical headers; no row-order matching.
        break
    if found:
        guard(set(found)=={k for k in keyset() if k[2]==expert},'XLSX_HF1_INCOMPLETE_KEYS')
        return found
    # Legacy explicit one-row header parser remains for synthetic regression.
    found={}
    for name,rows,merges,forms in u.workbook(path.read_bytes()):
        for hi,hdr in sorted(rows.items()):
            cols=[j for j,v in hdr.items() if re.search(r'(?:\btst\b|total\s+sleep\s+time)\s*[（(]?\s*min(?:ute)?s?\s*[）)]?',str(v),re.I)]
            if not cols:continue
            # Collect explicit ID/day column headers and any hierarchical day headers.
            ids=[j for j,v in hdr.items() if re.search(r'\b(?:subject|participant|patient|id|name|number|no)\b',normal(v))];days=[j for j,v in hdr.items() if normal(v) in ('day','night','session','day number','night number')]
            for j in cols:
                colday={d for i in range(max(1,hi-4),hi+1) if (d:=dayval(merged(rows,merges,i,j))) is not None};sd=dayval(name)
                if sd:colday.add(sd)
                guard(len(colday)<=1,'XLSX_DAY_HEADER_CONFLICT '+name)
                for i,row in sorted(rows.items()):
                    if i<=hi or j not in row:continue
                    v=numeric(row[j]);
                    if v is None:continue
                    pids={p for jj,x in row.items() if jj!=j and (p:=pidval(x,jj in ids))};pids|={p for jj in ids if (p:=pidval(merged(rows,merges,i,jj),True))}
                    # Subject may be a literal combined participant/day string in first columns, or sheet ID.
                    sp=pidval(name)
                    if sp:pids.add(sp)
                    dd=set(colday)|{d for jj,x in row.items() if jj!=j and (d:=dayval(x,jj in days)) is not None};dd|={d for jj in days if (d:=dayval(merged(rows,merges,i,jj),True)) is not None}
                    if len(pids)!=1 or len(dd)!=1:continue
                    key=(next(iter(pids)),next(iter(dd)),expert)
                    if key not in keyset():continue
                    loc=f'{name}!{u.colname(j)}{i}';guard(0<=v<=1440,'XLSX_TST_RANGE '+loc)
                    rec={'TST_min':v,'file':path.name,'cell':loc,'cached_formula':loc.split('!')[-1] in forms};guard(key not in found or found[key]==rec,'XLSX_DUPLICATE_TST '+repr(key));found[key]=rec
    return found

def qc_one(csvtext,txttext,docs):
    span,first,tm=txt_span(txttext,docs);guard(abs(span/30-round(span/30))<1e-6,'TXT_SPAN_NOT_30S_MULTIPLE '+str(span));n=int(round(span/30));guard(0<n<=5760,'TXT_EPOCH_COUNT_RANGE')
    values,bad,cm,skip=csv_labels(csvtext,span,first,docs);present={i:y for i,y in values if 0<=i<n};extra=len(values)-len(present)
    # Preserve missing positions as invalid. Count every original CSV token for mapping QC.
    seq=[(30*i,present.get(i,-1)) for i in range(n)];v=q.native(seq,q.rule());v.update(n_epochs_present=len(present),n_missing_epochs=n-len(present),n_masked_present=sum(y<0 for y in present.values()),first_onset_s=first[0],end_s=first[0]+span)
    return {**v,'csv_epochs':len(values),'txt_epochs':n,'csv_minus_txt_epochs':len(values)-n,'duration_mismatch_gt1':abs(len(values)-n)>1,'csv_epochs_outside_txt_span':extra,'unknown_csv_epochs':sum(bad.values()),'unknown_values':dict(sorted(bad.items())),'txt_format':tm,'csv_format':cm,'csv_header_rows':skip}

def qc(raw,docs):
    records=[];errors=[];xl={};unknown=Counter()
    for e,rel in enumerate(u.BOOKS,1):
        try:xl.update(excel_qc(raw/rel,e))
        except (Handoff,ValueError,RuntimeError,KeyError) as ex:errors.append({'file':rel,'reason':str(ex)})
    for p,d,e in sorted(keyset()):
        base=f'S5B_labels/{p}/Day{d}/Expert{e}';ca=raw/(base+'.csv');tx=raw/(base+'.txt');ct=ca.read_bytes();tt=tx.read_bytes();ct='\n'.join(u.lines_of(ct))+ ('\n' if ct.endswith((b'\n',b'\r')) else '');tt='\n'.join(u.lines_of(tt))
        try:z=qc_one(ct,tt,docs)
        except (Handoff,ValueError,RuntimeError,KeyError,IndexError) as ex:
            errors.append({'participant_id':p,'night_index':d,'scorer':e,'reason':str(ex),'csv_file':base+'.csv','txt_file':base+'.txt','csv_first_20_lines':ct.splitlines()[:20],'txt_first_20_lines':tt.splitlines()[:20]});continue
        unknown.update(z['unknown_values']);v=xl.get((p,d,e));delta=z['TST_min']-v['TST_min'] if v else None
        records.append({'analysis':LABEL,'participant_id':p,'night_index':d,'scorer':e,'csv_source':base+'.csv','txt_source':base+'.txt',**z,'native_eligible':z['eligible'],'published_TST_min':v['TST_min'] if v else None,'published_TST_cell':v['cell'] if v else None,'published_TST_file':v['file'] if v else None,'published_TST_cached_formula':v['cached_formula'] if v else None,'TST_QC_difference_min':delta,'TST_QC_mismatch_gt1':abs(delta)>1 if delta is not None else None})
    n=len(records);total=sum(x['csv_epochs'] for x in records);unk=sum(unknown.values());dur=[{k:x[k] for k in ('participant_id','night_index','scorer','csv_epochs','txt_epochs','csv_minus_txt_epochs','csv_source','txt_source')} for x in records if x['duration_mismatch_gt1']];bad=[{k:x[k] for k in ('participant_id','night_index','scorer','TST_min','published_TST_min','TST_QC_difference_min','published_TST_file','published_TST_cell')} for x in records if x['TST_QC_mismatch_gt1']];missing=sorted(keyset()-set(xl));reasons=[]
    if errors or n!=174:reasons.append('FORMAT_UNRESOLVED')
    if missing:reasons.append('PUBLISHED_TST_QC_IDENTITY_UNRESOLVED')
    if total and unk/total>.01:reasons.append('UNSCORED_CSV_GT_1_PERCENT')
    if n and len(dur)/n>.05:reasons.append('DURATION_MISMATCH_GT_5_PERCENT')
    if n and len(bad)/n>.10:reasons.append('TST_QC_MISMATCH_GT_10_PERCENT')
    summary={'analysis':LABEL,'expected_night_scorer_pairs':174,'parsed_pairs':n,'published_TST_pairs':len(xl),'published_TST_missing_keys':missing,'csv_epochs_total':total,'unknown_csv_epochs':unk,'unknown_csv_fraction':unk/total if total else None,'unknown_values':dict(sorted(unknown.items())),'duration_mismatch_count':len(dur),'duration_mismatch_fraction':len(dur)/n if n else None,'duration_mismatches':dur,'TST_QC_MISMATCH':len(bad),'TST_QC_mismatch_fraction':len(bad)/n if n else None,'TST_QC_mismatches':bad,'format_errors':errors,'status':'PASS' if not reasons else 'HANDOFF','reasons':reasons,'gates_evaluated_before_statistics':True,'unknown_fraction_denominator':'all original CSV label tokens; missing grid positions reported separately','duration_fraction_denominator':'CSV/TXT night-scorer pairs','TST_fraction_denominator':'night-scorer pairs; complete xlsx linkage required'}
    return records,summary

def publish_qc(dest,records,summ):
    r.put(dest/'r3_qc.json',summ);r.put(dest/'r3_native_qc_records.json',records)
    if records:
        out=[]
        for x in records:out.append({**x,'unknown_values':json.dumps(x['unknown_values'],ensure_ascii=False,sort_keys=True)})
        q.csv_out(dest/'r3_native_qc.csv',out)
    log('P2_S5B_QC_COVERAGE='+str(summ['parsed_pairs'])+'/'+str(summ['expected_night_scorer_pairs'])+' XLSX='+str(summ['published_TST_pairs'])+' UNKNOWN_FRACTION='+str(summ['unknown_csv_fraction'])); log('P2_S5B_QC='+summ['status']+' TST_QC_MISMATCH='+str(summ['TST_QC_MISMATCH'])+' DURATION_MISMATCH='+str(summ['duration_mismatch_count'])+' UNKNOWN_VALUES='+json.dumps(summ['unknown_values'],sort_keys=True))

def analysis(records,summ,dest,work,mods,nboot=NBOOT,minrep=8):
    counts=Counter(x['participant_id'] for x in records if x['scorer']==1 and x['eligible']);base={'analysis':LABEL,'status':'NOT_RUN','N':len(counts),'NIGHTS':sum(counts.values()),'SCORERS':3,'n_with_two_eligible':sum(v>=2 for v in counts.values()),'TST_QC_MISMATCH':summ['TST_QC_MISMATCH'],'no_pooling':True,'primary_scorer':'Expert1'}
    if summ['status']!='PASS':return {**base,'N':'NA','NIGHTS':'NA','reason':';'.join(summ['reasons']),'statistics_computed':False}
    eligible={(x['participant_id'],x['night_index']) for x in records if x['scorer']==1 and x['eligible']};rr=[]
    for x0 in records:
        x=x0.copy()
        if x['scorer']!=1 and (x['participant_id'],x['night_index']) not in eligible:
            x['eligible']=False;x['reason']='PRIMARY_NIGHT_EXCLUDED'+(';' + x['reason'] if not x['native_eligible'] else '')
        rr.append(x)
    def flat(x):return {**x,'unknown_values':json.dumps(x['unknown_values'],sort_keys=True)}
    q.csv_out(dest/'r3_nights.csv',[flat(x) for x in rr]);q.csv_out(dest/'r3_excluded_nights.csv',[flat(x) for x in rr if not x['eligible']],list(flat(rr[0])))
    if base['n_with_two_eligible']<minrep:return {**base,'reason':'NOT_RUN_INSUFFICIENT','statistics_computed':False}
    points={};curves=[];agreements={};pairrows=[];gates={};by={i:q.groups_for(rr,i) for i in (1,2,3)}
    for i,data in by.items():
        wd=work/f'scorer{i}';wd.mkdir(parents=True,exist_ok=True);nrep=sum(v>=2 for v in Counter(x['participant_id'] for x in data).values())
        if nrep<2:points[f'Expert{i}']={'status':'NOT_AVAILABLE_INSUFFICIENT_REPEATED'};continue
        p,c,_=q.fit_signal(data,f'scorer{i}',wd,mods,nboot);points[f'Expert{i}']=p;curves.extend([{**x,'scorer':f'Expert{i}'} for x in c])
    for i,j in itertools.combinations((1,2,3),2):
        l={(x['participant_id'],x['night_index']):x['y'] for x in by[i]};rrt={(x['participant_id'],x['night_index']):x['y'] for x in by[j]};name=f'Expert{i} minus Expert{j}';pairs=[{'participant_id':p,'night_index':d,'y':l[p,d]-rrt[p,d]} for p,d in sorted(l.keys()&rrt.keys())];pairrows.extend([{'pair':name,**x} for x in pairs]);wd=work/f'pair{i}{j}';wd.mkdir(parents=True,exist_ok=True)
        if sum(v>=2 for v in Counter(x['participant_id'] for x in pairs).values())<2:agreements[name]={'status':'NOT_AVAILABLE_INSUFFICIENT_REPEATED','n_pairs':len(pairs),'descriptive':q.desc([x['y'] for x in pairs]) if pairs else None};continue
        point,dd,fit,gate=pe.fit_difference(pairs,'difference',wd,mods,nboot);code=f'{i}{j}';gates[code]='P' if gate=='PASS' else 'F';agreements[name]=pe.pair_report(pairs,point,dd,fit,gate,code,dest);log(f'P2_S5B_HF3_PAIR{code}_GATE={gate}')
    r.put(dest/'r3_scorers.json',points);r.put(dest/'r3_inter_scorer.json',agreements);q.csv_out(dest/'r3_eeg_nights_curve.csv',curves);q.csv_out(dest/'r3_inter_scorer_nights.csv',pairrows,['pair','participant_id','night_index','y']);return {**base,'status':'PASS_WITH_EXCEPTION' if 'F' in gates.values() else 'PASS','reason':'NONE','statistics_computed':True,'primary':points['Expert1'],'PAIR_GATES':gates}

def stage(project,folder,bundle):
    b=r.read(bundle);raw=project.parent/'Shared_Data/raw/UESTC_gx36m';dest=project/'outputs/P2/UESTC';h=b['rule_sha256'];verify_lock(dest,h);verify_members(raw,b['members'],h);u.verify_books(raw,b['books']);docs=u.lines_of((raw/u.README).read_bytes());pub=folder/'publish';pub.mkdir(parents=True,exist_ok=True);work=folder/'checkpoints';work.mkdir(parents=True,exist_ok=True)
    # Each seed runs QC independently; per-fit S3 bootstrap checkpoint is resumeable.
    r.put(pub/'parser_correction.json',CORRECTION);records,summ=qc(raw,docs);prior=r.read(dest/'R3/HF1/r3_native_qc_records.json'); prior_by={(x['participant_id'],x['night_index'],x['scorer']):x for x in prior}; current_by={(x['participant_id'],x['night_index'],x['scorer']):x for x in records}; need(len(prior_by)==173 and all(current_by.get(k)==v for k,v in prior_by.items()),'HF1_PARSED_RECORDS_CHANGED'); log('P2_S5B_HF1_PARSED_RECORDS_UNCHANGED=173/173'); publish_qc(pub,records,summ);r.put(pub/'input_manifest.json',{'member_manifest':b['members'],'book_manifest':b['books'],'scorer_rule_sha256':h});need(summ['status']=='PASS' and summ['parsed_pairs']==174 and summ['published_TST_pairs']==174 and summ['TST_QC_MISMATCH']==0 and summ['duration_mismatch_count']==0 and summ['csv_epochs_total']==184549 and summ['unknown_csv_epochs']==818,'HF2_ACCEPTED_QC_CHANGED');oldstage=project/HF2_STAGE;need(r.read(oldstage/'publish/r3_qc.json')==summ and r.read(oldstage/'publish/r3_native_qc_records.json')==records,'HF2_NATIVE_RECORDS_CHANGED');mods=q.modules(project);reuse_bootstraps(project,work,int(folder.name.split('_')[-1]),records,mods);r.put(pub/'gate_exception.json',EXCEPTION);result=analysis(records,summ,pub,work,mods);need(result['status']=='PASS_WITH_EXCEPTION' and result['N']==20 and result['NIGHTS']==58 and result['PAIR_GATES'].get('12')=='F' and set(result['PAIR_GATES'])=={'12','13','23'},'HF3_EXPECTED_GATE_OR_COHORT_CHANGED');
    for i in (1,2,3):need(sha(work/f'scorer{i}'/f'scorer{i}_point.json')==sha(oldstage/'checkpoints'/f'scorer{i}'/f'scorer{i}_point.json'),'HF2_SINGLE_SCORER_POINT_CHANGED '+str(i))
    need(sha(work/'pair12/difference_point.json')==sha(oldstage/'checkpoints/pair12/difference_point.json'),'HF2_PAIR12_POINT_CHANGED');r.put(pub/'r3_summary.json',result)
    if result['status'] not in ('PASS','PASS_WITH_EXCEPTION'):r.put(pub/'handoff.json',{'reason':result['reason'],'qc':'r3_qc.json','statistics_computed':False})
    log('P2_S5B_STAGE_COMPLETE='+result['status'])

def synthetic():
    q.synthetic();newdocs=['']*17;newdocs[10]='stage label, start time and end time; 30 seconds per epoch';newdocs[12]='Wake NREM1 NREM2 NREM3 REM';newdocs[14]='0=Wake;1,2,3,4=sleep';newdocs[16]='missing days'
    z=qc_one('0\n1\n-1\n4\n','Wake\t0\t30\nNREM1\t30\t60\nNotScored\t60\t90\nREM\t90\t120',newdocs);need(z['txt_epochs']==4 and z['TST_min']==1 and z['unknown_values']=={'-1':1},'HF1_HEADERLESS_TXT')
    try:txt_span('Wake\t0\t31',newdocs)
    except Handoff:pass
    else:raise RuntimeError('HF1_NON30S_ACCEPTED')
    # HF2: final marker contributes no epoch, does not alter baseline metrics.
    base=qc_one('0\n4\n','Wake\t0\t30\nREM\t30\t60',newdocs)
    fixed=qc_one('0\n4\n','Wake\t0\t30\nREM\t30\t60\nWake\t60\t60',newdocs)
    need({k:v for k,v in base.items() if k!='txt_format'}=={k:v for k,v in fixed.items() if k!='txt_format'} and fixed['txt_epochs']==2 and fixed['TST_min']==.5,'HF2_TERMINAL_EMPTY_MARKER_REGRESSION')
    for invalid in ('Wake\t0\t0\nREM\t0\t60','REM\t0\t60\nWake\t60\t60\nWake\t60\t60','REM\t0\t60\nREM\t60\t60','REM\t0\t60\nWake\t90\t90','REM\t0\t61\nWake\t61\t61','REM\t0\t60\nWake\t60\t30'):
        try:txt_span(invalid,newdocs)
        except Handoff:pass
        else:raise RuntimeError('HF2_INVALID_INTERVAL_ACCEPTED')
    log('P2_S5B_HF2_TERMINAL_EMPTY_MARKER_TEST=PASS')
    docs=['']*17;docs[10]='CSV sleep stage per epoch';docs[12]='TXT start and end time in seconds';docs[14]='0 Wake; 1 2 3 4 sleep';docs[16]='30 seconds per epoch'
    x=qc_one('Stage\n'+'1\n'*300+'0\n'*300,'Start (s): 0\nEnd (s): 18000',docs);need(x['TST_min']==150 and x['eligible'] and x['csv_epochs']==600,'QC_SYNTHETIC')
    x=qc_one('epoch,stage\n0,0\n1,1\n3,4\n4,\n','Start time: 22:00:00\nEnd time: 02:00:00',docs);need(x['txt_epochs']==480 and x['n_missing_epochs']==476 and x['unknown_values']=={'<BLANK>':1} and not x['eligible'],'MISSING_NATIVE_GRID_TEST')
    x=qc_one('1\n2\n0\n','start time,end time\n22:00:00,22:00:30\n22:00:30,22:01:30',docs);need(x['TST_min']==1 and x['txt_epochs']==3,'INTERVAL_TEST')
    try:txt_span('1\n20',['']*17)
    except Handoff:pass
    else:raise RuntimeError('UNDOCUMENTED_TIME_ACCEPTED')
    need(len(keyset())==174 and ('SLP004',2,1) not in keyset(),'GEOMETRY_TEST')
    # Test explicit .csv/.txt pairs with synthetic central records; no real extraction.
    zz={'directories':[]}
    for pid in sorted({k[0] for k in keyset()}):
        mm=[{'name':f'{pid}_Day{d}/Expert{e}{ext}','compressed_bytes':10,'uncompressed_bytes':20,'flags':0,'method':8} for p,d,e in sorted(keyset()) if p==pid for ext in ('.csv','.txt')];zz['directories'].append({'archive':'osfstorage/'+pid+'.zip','members':mm,'scoring_candidates':[m['name'] for m in mm]})
    need(len(select(zz)[0])==348,'PAIR_SELECTION_TEST')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);f=root/'Expert1.xlsx';ns=u.NS['m'];rel='http://schemas.openxmlformats.org/package/2006/relationships'
        def c(addr,x):return f'<c r="{addr}" t="inlineStr"><is><t>{x}</t></is></c>'
        with zipfile.ZipFile(f,'w') as z:
            z.writestr('xl/workbook.xml',f'<workbook xmlns="{ns}" xmlns:r="{u.RNS[1:-1]}"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>');z.writestr('xl/_rels/workbook.xml.rels',f'<Relationships xmlns="{rel}"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>');row1=c('A1','Subject')+c('B1','Day')+c('C1','TST(min)');row2=c('A2','SLP001')+c('B2','Day1')+'<c r="C2"><v>150</v></c>';row3=c('A3','SLP004')+c('B3','Day3')+'<c r="C3"><v>125.5</v></c>';z.writestr('xl/worksheets/sheet1.xml',f'<worksheet xmlns="{ns}"><sheetData><row r="1">{row1}</row><row r="2">{row2}</row><row r="3">{row3}</row></sheetData></worksheet>')
        xx=excel_qc(f,1);need(set(xx)=={('SLP001',1,1),('SLP004',3,1)} and xx['SLP004',3,1]['TST_min']==125.5,'XLSX_KEY_QC_TEST')
        grid={1:{4:'TST(min)'},2:{1:'Subjects ID',4:'Day 1',5:'Day 2',6:'Day 3'}}
        for i,pid in enumerate(reversed(range(1,21)),3):
            grid[i]={1:f'SLP{pid:03d}',4:100+pid,6:110+pid}
            if pid not in (4,20):grid[i][5]=105+pid
        original_workbook=u.workbook
        try:
            grid[24]={4:'WASO(min)'};grid[25]={1:'Subjects ID',4:'Day 1',5:'Day 2',6:'Day 3'};grid[26]={1:'SLP001',4:15,5:16,6:17};u.workbook=lambda b:[('Synthetic',grid,['D1:F1','D24:F24'],[])];xx=excel_qc(f,1);need(len(xx)==58 and xx['SLP004',3,1]['TST_min']==114 and ('SLP004',2,1) not in xx,'HF1_MERGED_XLSX_TEST')
        finally:u.workbook=original_workbook

        # Full 348-member extraction via mocked 206 ranges, with signal exclusion and resume.
        raw=root/'raw';raw.mkdir();base=root/'checkpoint';fake={};iv={'files':[]};zdata={'directories':[]};ranges=[];signals={}
        for pid in sorted({x[0] for x in keyset()}):
            rel='osfstorage/'+pid+'.zip';b=io.BytesIO()
            with zipfile.ZipFile(b,'w',compression=zipfile.ZIP_DEFLATED) as z:
                z.writestr(pid+'/PSG.edf',b'not real PSG');
                for p,d,e in sorted(keyset()):
                    if p==pid:
                        z.writestr(f'{p}_Day{d}/Expert{e}.csv','0\n1\n');z.writestr(f'{p}_Day{d}/Expert{e}.txt','Start (s): 0\nEnd (s): 60')
            b=b.getvalue();fake[rel]=b;mm=u.central(lambda lo,hi:b[lo:hi+1],len(b));signals[rel]=next(m for m in mm if m['name'].endswith('.edf'));iv['files'].append({'path':rel,'size':len(b),'download':rel});zdata['directories'].append({'archive':rel,'size_bytes':len(b),'members':mm,'scoring_candidates':[m['name'] for m in mm if not m['name'].endswith('.edf')]})
        def request(url,total,lo,hi):
            ranges.append((url,lo,hi));need(lo>signals[url]['offset']+30+len(signals[url]['name'])+signals[url]['compressed_bytes']-1,'SYNTHETIC_SIGNAL_RANGE_TOUCHED');return fake[url][lo:hi+1]
        pairs,ars=select(zdata);h='synthetic-rule';
        with contextlib.redirect_stdout(io.StringIO()):rec=extract_all(raw,base,iv,pairs,ars,h,request);verify_members(raw,rec,h);ranges.clear();rec2=extract_all(raw,base,iv,pairs,ars,h,request)
        need(rec==rec2 and len(ranges)==40 and len(rec)==348,'RESUME_348_TEST')
        class Bad:
            status=200
            def __enter__(self):return self
            def __exit__(self,*a):pass
            def read(self,*a):raise AssertionError('HTTP200_BODY_READ')
        try:u.fetch_range('https://osf.io/example/',100,90,99,lambda *a,**kw:Bad())
        except u.RangeStop as ex:need(str(ex)=='HTTP_200_NOT_206','HTTP200_GATE')
        else:raise RuntimeError('HTTP200_NOT_STOPPED')
        pub=root/'pub';pub.mkdir();work=root/'fit';work.mkdir();recs=[]
        for p in range(1,9):
            for d in (1,2,3):
                for e in (1,2,3):
                    n=270+13*p+(d-2)*(6+p)+e*(p%3+d);x=qc_one('1\n'*n+'0\n'*(600-n),'Start (s): 0\nEnd (s): 18000',docs);recs.append({'participant_id':f'SLP{p:03d}','night_index':d,'scorer':e,'native_eligible':x['eligible'],**x})
        # Validate all three pairwise S3 fits, small bootstrap only.
        result=analysis(recs,{'status':'PASS','TST_QC_MISMATCH':0},pub,work,q.modules(q.REF,False),nboot=8);need(result['status'] in ('PASS','PASS_WITH_EXCEPTION') and len(r.read(pub/'r3_inter_scorer.json'))==3,'THREE_PAIR_TEST');log('P2_S5B_SYNTHETIC_SHA256='+r.token(r.inventory(pub)))
        blocked=analysis(recs,{'status':'HANDOFF','TST_QC_MISMATCH':20,'reasons':['TST_QC_MISMATCH_GT_10_PERCENT']},pub,work,None);need(not blocked['statistics_computed'],'PRE_STATISTICS_GATE_TEST')
    hf3_synthetic();log('P2_S5B_SYNTHETIC=PASS')

def hf3_synthetic():
    from types import SimpleNamespace
    mods=q.modules(q.REF,False);a2,core=mods
    pairs=[{'participant_id':f'P{p:02d}','night_index':d,'y':float(7*p+[0,2,-2][d-1])} for p in range(1,9) for d in (1,2,3)]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);old=root/'old';new=root/'new';bad=root/'bad';pub=root/'pub'
        for folder in (old,new,bad,pub):folder.mkdir()
        ref,refd,reffit=q.fit_signal(pairs,'difference',old,mods,8)
        point,dd,fit,gate=pe.fit_difference(pairs,'difference',new,mods,8)
        need(gate=='PASS' and (point,dd,fit)==(ref,refd,reffit) and r.inventory(old)==r.inventory(new),'HF3_PASS_NOT_S3_IDENTICAL')
        need(pe.pair_report(pairs,point,dd,fit,gate,'13',pub)==refd and not list(pub.iterdir()),'HF3_PASS_REPORT_CHANGED')
        def forced_anova(df):
            x=a2.anova_icc_oneway(df);return {**x,'icc_anova':0.0}
        proxy=SimpleNamespace(fit_lmm=a2.fit_lmm,anova_icc_oneway=forced_anova,boot_lmm=a2.boot_lmm)
        bp,bd,bf,bg=pe.fit_difference(pairs,'difference',bad,(proxy,core),8)
        need(bg=='FAIL' and bp['ICC']==point['ICC'] and bp['ICC_ANOVA']==0,'HF3_FAIL_NOT_CONTINUED')
        for code in ('12','13','23'):
            report=pe.pair_report(pairs,bp,bd,bf,bg,code,pub)
            need(report['status']=='LMM_ANOVA_GATE_FAIL' and report['model_gate']=='FAIL' and 'ICC_difference' not in report and 'ICC_difference_ci95' not in report,'HF3_FAILED_ICC_LEAK')
            need(report['descriptive_LoA_method']=='DESCRIPTIVE_UNADJUSTED_FOR_REPEATS' and report['bias_min']==refd['bias_min'] and report['bias_min_ci95']==refd['bias_min_ci95'] and report['LoA_lower_ci95']==refd['LoA_lower_ci95'],'HF3_REPORT_FORMULAS_CHANGED')
            need(len(q.rows(pub/f'diagnostic_pair{code}_largest_differences.csv'))==5 and len(q.rows(pub/f'diagnostic_pair{code}_nights_per_person.csv'))==8 and all(x['model_gate']=='FAIL' for x in q.rows(pub/f'pair{code}_model_quantities.csv')),'HF3_DIAGNOSTICS_INVALID')
        try:q.fit_signal(pairs,'scorer1',root/'strict',(proxy,core),8)
        except RuntimeError as e:need(str(e).startswith('LMM_ANOVA_GATE scorer1'),'HF3_SINGLE_SCORER_WRONG_ERROR')
        else:raise RuntimeError('HF3_SINGLE_SCORER_GATE_BYPASSED')
        source=old/'difference_bootstrap.json';target=root/'migration'/'checkpoint.json';once(target,source.read_bytes());need(sha(source)==sha(target),'HF3_MIGRATION_HASH')
        once(target,source.read_bytes())
        try:once(target,b'changed')
        except RuntimeError:pass
        else:raise RuntimeError('HF3_MIGRATION_OVERWRITE')
        log('P2_S5B_HF3_SYNTHETIC=PASS S3_PASS_IDENTICAL ALL_3_PAIR_FAIL_REPORTS STRICT_SINGLE_SCORER SHA_COPY_NO_OVERWRITE '+r.token(r.inventory(pub)))


def execute(project):
    before=None;old={};result={};rec=[];books=[];h=None;rc=40;t7='NOT_RUN';reason='TECHNICAL_FAILURE';raw=project.parent/'Shared_Data/raw/UESTC_gx36m';dest=project/'outputs/P2/UESTC';pub=dest/'R3/HF3';oldstage_hashes=None;deviation_sha=None
    try:
        tests=[]
        for seed in (1,12345):
            env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};pr=subprocess.run([sys.executable,str(HERE/'s5b.py'),'--self-test'],env=env,cwd=project,capture_output=True);print(pr.stdout.decode(),end='',flush=True);need(pr.returncode==0,'SYNTHETIC_FAIL '+pr.stderr.decode());tests.append(pr.stdout)
        need(tests[0]==tests[1],'SYNTHETIC_T7_MISMATCH');before=a.preflight(project);old=snapshot(project);q.modules(project);q.rule(project);r.check_plan_v11(project);a.plan_check(project)
        for name,v in q.LOCKED_ENV.items():need(__import__(name).__version__==v,'LOCKED_ENV_MISMATCH '+name)
        inv,books,docs,za=source(project,raw);pairs,archives=select(za);h=RULE_SHA;verify_lock(dest,h);verify_old_r3(dest);correction_log(project);deviation_sha=exception_log(project);verify_checkpoints(project);oldstage_hashes=r.inventory(project/HF2_STAGE)
        base=project/'.p2_s5b_staging';base.mkdir(parents=True,exist_ok=True);bundle=base/'acquisition.json'
        need(bundle.is_file(),'ACQUISITION_REQUIRED_NO_DOWNLOAD')
        b=r.read(bundle);need(b['rule_sha256']==h and b['books']==books,'ACQUISITION_CONFLICT');rec=b['members'];verify_members(raw,rec,h)
        need(r.read(dest/'R3/input_manifest.json')=={'member_manifest':rec,'book_manifest':books,'scorer_rule_sha256':h},'ORIGINAL_ACQUISITION_MANIFEST_CHANGED')
        by={x['path']:x for x in rec}
        for (pid,d,e,ext),(origin,m) in sorted(pairs.items()):
            rel=f'S5B_labels/{pid}/Day{d}/Expert{e}{ext}';x=by[rel];need(x['archive']==origin and x['member']==m['name'] and x['crc32']==m['crc32'] and x['size']==m['uncompressed_bytes'] and x['central_member_sha256']==r.token(m),'CENTRAL_MEMBER_METADATA_MISMATCH '+rel)
            need(f'{zlib.crc32(s.safe(raw,rel).read_bytes())&0xffffffff:08x}'==m['crc32'],'MEMBER_CRC_MISMATCH '+rel)
        log('P2_S5B_HF2_ACQUISITION_REUSED=348/348 SHA_CRC=PASS DOWNLOAD=NONE')
        runkey=r.token(sha(bundle),r.inventory(HERE),q.LOCKED_ENV);stages=[]
        for seed in (1,12345):
            need(sha(project/'logs/DEVIATION_LOG.md')==deviation_sha,'DEVIATION_LOG_CHANGED');folder=base/runkey[:20]/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);done=folder/'complete.json';stagepub=folder/'publish'
            if done.exists():need(r.read(done)==r.inventory(stagepub),'STAGE_MANIFEST_MISMATCH');log('P2_S5B_STAGE_REUSED='+str(seed))
            else:
                env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};subprocess.run([sys.executable,str(HERE/'s5b.py'),'--project',str(project),'--stage',str(folder),'--bundle',str(bundle)],env=env,cwd=project,check=True);r.put(done,r.inventory(stagepub))
            stages.append(stagepub)
        i1,i2=map(r.inventory,stages);need(i1 and i1==i2,'T7_BYTE_MISMATCH');t7=f'{len(i1)}/{len(i1)}';log('P2_S5B_T7=PASS files='+t7);need(a.protected(project)==before and snapshot(project)==old,'PROTECTED_PREPUBLICATION_CHANGED');need(r.inventory(project/HF2_STAGE)==oldstage_hashes and sha(project/'logs/DEVIATION_LOG.md')==deviation_sha,'HF2_OR_DEVIATION_CHANGED');verify_lock(dest,h);verify_members(raw,rec,h);u.verify_books(raw,books);verify_old_r3(dest)
        # Never overwrite previous outputs, including S5A Option C audit. Director ruling recorded in rule and delivery.
        need(not pub.exists() or set(r.inventory(pub))<=set(i1)|{'r3_t7_manifest.json','range_handoff.json'},'UNEXPECTED_R3_FILES')
        for k,v in i1.items():need(not (pub/k).exists() or sha(pub/k)==v,'PUBLICATION_CONFLICT '+k)
        for k in i1:once(pub/k,(stages[0]/k).read_bytes())
        r.put(pub/'r3_t7_manifest.json',{'seeds':[1,12345],'byte_identical':True,'files':i1,'scorer_rule_sha256':h});result=r.read(pub/'r3_summary.json');rc=0
    except Handoff as e:
        if result.get('status')=='NOT_RUN':rc=0
        else:traceback.print_exc();reason=str(e)
    except Exception as e:traceback.print_exc();reason=str(e)
    finally:
        if before is not None:
            try:
                need(a.protected(project)==before and snapshot(project)==old,'PROTECTED_POST_CHANGED');
                if books:u.verify_books(raw,books)
                if h:verify_lock(dest,h);verify_old_r3(dest)
                if rec:verify_members(raw,rec,h)
                if oldstage_hashes is not None:need(r.inventory(project/HF2_STAGE)==oldstage_hashes and sha(project/'logs/DEVIATION_LOG.md')==deviation_sha,'HF2_OR_DEVIATION_CHANGED');verify_checkpoints(project)
                log('P2_PROTECTED_POST=PASS files=2233');log('P2_PRIOR_ACCEPTED_UNCHANGED=YES')
            except Exception:traceback.print_exc();rc=40;reason='POST_VERIFY_FAILED'
        log('P2_DOWNLOAD=NONE');log('SIGNALS_DOWNLOADED=NONE');log('FULL_ARCHIVES_DOWNLOADED=NONE');log('POOLING=NONE');log('EXIT_CODE='+str(rc));p=result.get('primary',{});ci=p.get('ICC_ci95',['NA','NA']);sd=p.get('within_SD_ci95',['NA','NA']);status=result.get('status','FAIL') if rc==0 else 'FAIL';log(f'P2_S5B={status} N={result.get("N","NA")} NIGHTS={result.get("NIGHTS","NA")} TST_QC_MISMATCH={result.get("TST_QC_MISMATCH","NA")} ICC={p.get("ICC","NA")}[{ci[0]};{ci[1]}] SD_WITHIN={p.get("within_SD_min","NA")}[{sd[0]};{sd[1]}] PAIR_GATES=12:{result.get("PAIR_GATES",{}).get("12","NA")},13:{result.get("PAIR_GATES",{}).get("13","NA")},23:{result.get("PAIR_GATES",{}).get("23","NA")} T7={t7}'+(f' REASON={result.get("reason",reason)}' if status not in ('PASS','PASS_WITH_EXCEPTION') else ''))
    return rc

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--stage',type=Path);p.add_argument('--bundle',type=Path);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:synthetic();sys.exit(0)
    if args.stage:stage(args.project.resolve(),args.stage.resolve(),args.bundle.resolve());sys.exit(0)
    sys.exit(execute(args.project.resolve()))
