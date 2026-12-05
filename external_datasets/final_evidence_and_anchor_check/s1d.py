"""P2-S1: acquisition and blinded geometry/QC only; no sleep totals or modelling."""
from pathlib import Path, PurePosixPath
import argparse, csv, datetime as dt, gzip, hashlib, io, json, math, os, re, sys, tempfile, traceback
from collections import defaultdict
import numpy as np
import pandas as pd
PKG=Path(__file__).resolve().parent
PROTO='5d263d3fa9155acd728836eb2b8226e129b6785faee95a2c8f52c440d6ba9dc1'
NA={'','n/a','na','nan','none','null','unscored','s8','8','8.0'}
SCHEMA=['subject','session','psg_expected','scorer1_files','scorer2_files','acti_files','diary_files','acti_columns','acti_format','axis_units','hz_metadata','hz_observed','timestamp_units','acti_start','acti_end','acti_rows','acti_clock_reversals','acti_large_gaps','epoch_seconds','label_schema','scorer1_epochs','scorer2_epochs','scorer1_unscored_share','scorer2_unscored_share','scorer1_artifact_share','scorer2_artifact_share','scoring_start_relative_s','scoring_end_relative_s','scoring_anchor','scoring_anchor_source','scoring_start','scoring_end','overlap_minutes','overlap_fraction','qualifies','audit_notes']

def log(s): print(s,flush=True)
def need(b,m):
    if not b: raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for x in iter(lambda:f.read(2**20),b''):h.update(x)
    return h.hexdigest()
def jsonb(o):return (json.dumps(o,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode('utf8')
def write_once(p,b):
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():need(p.read_bytes()==b,'WRITE_ONCE_CONFLICT '+str(p));return
    with p.open('xb') as f:f.write(b)
def csvb(rows,fields):
    s=io.StringIO(newline='');w=csv.DictWriter(s,fieldnames=fields,lineterminator='\n');w.writeheader();w.writerows(rows);return s.getvalue().encode('utf8')
def protected(p):
    fs=[]
    for d in ('outputs/T02','outputs/T03','outputs/T03B'):
        q=p/d;need(q.is_dir(),'MISSING '+d);fs.extend(x for x in q.rglob('*') if x.is_file() or x.is_symlink())
    fs.extend(x for x in (p/'configs').glob('*') if x.is_file() and x.name!='t03c_config.json')
    fs.append(p/'plan/PROTOCOL_A02_v1.3.md')
    need(all(x.is_file() and not x.is_symlink() for x in fs),'PROTECTED_FILE_INVALID')
    return {x.relative_to(p).as_posix():sha(x) for x in sorted(set(fs))}
def preflight(p):
    need(p.name=='NCHU_5090_A02' and p==Path.cwd().resolve(),'WORKSPACE_MISMATCH')
    need(sha(p/'plan/PROTOCOL_A02_v1.3.md')==PROTO,'PROTOCOL_HASH_MISMATCH')
    before=protected(p);need(len(before)==2233,'PROTECTED_COUNT '+str(len(before)))
    refs=sorted((p/'logs').glob('NCHU_5090_A02-T03CA1_HF1_protected_*.json'))
    need(bool(refs) and all(json.loads(x.read_text(encoding='utf8'))==before for x in refs),'PROTECTED_HISTORICAL_HASH_MISMATCH')
    log('P2_PROTECTED_PREFLIGHT=PASS files=2233');return before

def read_json(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sidecar(root,p,kind):
    # BIDS inherited metadata, increasing specificity; no arbitrary EEG sidecars.
    names=['task-sleep_acq-acti_physio.json'] if kind=='acti' else ['task-sleep_events.json','task-sleep_acq-scoring_events.json']
    local=p.name.replace('.tsv.gz','.json').replace('.tsv','.json');q={};used=[]
    for f in [*(root/n for n in names),p.with_name(local)]:
        if f.is_file():q.update(read_json(f));used.append(f.relative_to(root).as_posix())
    return q,used

def finite(v):
    try:
        x=float(v);return x if math.isfinite(x) else None
    except (ValueError,TypeError):return None

def dn_iso(x):
    return (dt.datetime(1970,1,1)+dt.timedelta(days=x-719529)).isoformat(timespec='milliseconds')
def iso_dn(t):return 719529+(t-dt.datetime(1970,1,1)).total_seconds()/86400

def acti(root,p):
    m,used=sidecar(root,p,'acti');cols=m.get('Columns',[]);hz=finite(m.get('SamplingFrequency'));need(hz and hz>0,'ACTI_HZ_UNDOCUMENTED');need(isinstance(cols,list) and len(cols)>0,'ACTI_COLUMNS_UNDOCUMENTED')
    ti=next((i for i,c in enumerate(cols) if 'datenum' in c.lower() or c.lower() in ('time','times','timestamp')),None);need(ti is not None,'ACTI_TIME_COLUMN_MISSING')
    need('datenum' in (str(cols[ti])+str(m.get('Times',''))).lower(),'ACTI_TIME_UNIT_UNVERIFIED')
    axes=[next((c for c in cols if c.lower()==ax),None) for ax in ('xacc','yacc','zacc')];raw=all(axes);units={c:m.get(c,{}).get('Units',m.get(c,{}).get('units','not reported')) for c in axes if c}
    with gzip.open(p,'rt',encoding='utf-8-sig') as f:first=f.readline().rstrip('\r\n').split('\t')
    need(len(first)==len(cols),'ACTI_COLUMN_COUNT_MISMATCH');header=0 if finite(first[ti]) is None else None
    if header==0:need([c.strip().lower() for c in first]==[c.strip().lower() for c in cols],'ACTI_HEADER_MISMATCH')
    bi=next((i for i,c in enumerate(cols) if c.strip().lower()=='buttonpress'),None);need(bi is not None,'ACTI_BUTTONPRESS_COLUMN_MISSING')
    lo=math.inf;hi=-math.inf;count=rev=gaps=0;last=None;deltas=[];press_parts=[]
    for chunk in pd.read_csv(p,sep='\t',header=header,usecols=sorted([ti,bi]),chunksize=250000,dtype=float,float_precision='round_trip'):
        a=chunk.iloc[:,0 if ti<bi else 1].to_numpy();button=chunk.iloc[:,1 if ti<bi else 0].to_numpy();need(np.isfinite(button).all(),'ACTI_INVALID_BUTTONPRESS');press_parts.append(a[button!=0]);need(len(a) and np.isfinite(a).all(),'ACTI_INVALID_TIMESTAMP');need(np.min(a)>500000 and np.max(a)<1000000,'ACTI_DATENUM_RANGE')
        lo=min(lo,float(a.min()));hi=max(hi,float(a.max()));count+=len(a)
        d=np.diff(a if last is None else np.r_[last,a])*86400;last=float(a[-1]);rev+=int((d<0).sum());gaps+=int((d>3/hz).sum());pos=d[d>0]
        if len(pos):deltas.append(float(np.median(pos)))
    need(count>1 and hi>lo,'ACTI_EMPTY');observed=1/float(np.median(deltas)) if deltas else None
    presses=np.sort(np.concatenate(press_parts),kind='stable') if press_parts else np.array([],dtype=float)
    # MATLAB datenum precision is about 10 microseconds at this magnitude.
    clusters=presses[np.r_[True,np.diff(presses)*86400>5+2*np.spacing(float(hi))*86400]] if len(presses) else presses
    return {'press_clusters':clusters.tolist(),'cols':cols,'raw':raw,'units':units,'hz':hz,'observed':observed,'lo':lo,'hi':hi+1/hz/86400,'count':count,'rev':rev,'gaps':gaps,'meta':used}

def scoring(root,p,scorer):
    m,used=sidecar(root,p,'score');f=p.open(encoding='utf-8-sig',newline='');r=csv.DictReader(f,delimiter='\t');fields=r.fieldnames or []
    norm={x.lower().strip():x for x in fields};on=norm.get('onset');dur=norm.get('duration');label=norm.get('scoring'+str(scorer));need(on and dur and label,'SCORING_COLUMNS '+str(fields))
    n=un=artifact=0;starts=[];ends=[];ds=set()
    with f:
        for row in r:
            a=finite(row[on]);d=finite(row[dur]);need(a is not None and d is not None and d>0,'SCORING_TIME_INVALID')
            starts.append(a);ends.append(a+d);ds.add(d);n+=1
            v=(row[label] or '').strip().lower();number=finite(v);un+=int(v in NA or number==8);artifact+=int(v in {'7','7.0','s7','artefact','artifact'} or number==7)
    need(n>0,'SCORING_EMPTY');need(all(b>=a for a,b in zip(starts,starts[1:])),'SCORING_ONSET_ORDER')
    # Do not aggregate any valid stage counts or sleep outcomes.
    schema=m.get('Scoring'+str(scorer),{}).get('levels',{})
    return {'n':n,'un':un/n,'artifact':artifact/n,'lo':min(starts),'hi':max(ends),'dur':sorted(ds),'schema':schema,'meta':used}


EXTRA=['anchor_source','n_press_clusters','n_diary_trigger_events','n_press_matched','residual_median_s','residual_max_s','press_match_details','anchor_failure_reason','anchor_method','n_matched','resid_median_s','offset_vs_S1C_s','offset_vs_v1_s','candidate_event','candidate_cluster_index','candidate_offset_s_relative_first_press','invalid_onset_rows','n_standard_events_matched']
FIELDS=SCHEMA+EXTRA+['overlap_fraction_v1anchor']
STANDARD={'electrodetest','went to bed','lights out','got up'}
ALLOWED=STANDARD|{'sync'}
RULE='All valid pressedTrigger standard events including Sync; enumerate every event-cluster offset; one-to-one maximum-cardinality matching within +/-120 s, minimum median absolute residual; candidate tie prefers Sync, then chronological event and cluster order; anchor requires >=3 matches and median <=120 s; no fallback.'

def trigger_events(diaries):
    need(len(diaries)==1,'DIARY_FILE_COUNT='+str(len(diaries)))
    events=[];invalid=[]
    with diaries[0].open(encoding='utf-8-sig',newline='') as f:
        reader=csv.DictReader(f,delimiter='\t')
        keys={k.strip().lower():k for k in (reader.fieldnames or [])}
        need('pressedtrigger' in keys and 'onset' in keys,'DIARY_TRIGGER_COLUMNS_MISSING '+str(reader.fieldnames))
        for i,row in enumerate(reader,2):
            flag=str(row[keys['pressedtrigger']]).strip().lower()
            if flag not in ('true','1','1.0'):continue
            is_sync=any(str(v).strip().casefold()=='sync' for k,v in row.items() if k and k.lower() not in ('pressedtrigger','onset','duration','writtentime'))
            name=next((str(row[keys[k]]) for k in ('event','trial_type','eventtype','event_type','description','activity','diary') if k in keys and row[keys[k]]), 'Sync' if is_sync else 'trigger')
            if is_sync:name='Sync'
            if name.strip().casefold() not in ALLOWED:continue
            onset=finite(row[keys['onset']])
            if onset is None:invalid.append(i);continue
            events.append({'row':i,'onset_s':onset,'event':name,'sync':name.strip().casefold()=='sync'})
    return sorted(events,key=lambda e:(e['onset_s'],e['row'])),invalid

def match_candidate(events,times,offset):
    # Enumerate one-to-one assignments. A cardinality bound prunes branches;
    # among maximum-cardinality assignments use minimum median |residual|.
    opts=[]
    for e in events:
        target=e['onset_s']+offset
        opts.append(sorted((abs(t-target),j) for j,t in enumerate(times) if abs(t-target)<=120))
    order=sorted(range(len(events)),key=lambda i:(len(opts[i]),i))
    best=None;best_pairs={}
    def visit(k,used,pairs,errors):
        nonlocal best,best_pairs
        if best is not None and len(pairs)+len(order)-k < -best[0]:return
        if k==len(order):
            med=float(np.median(errors)) if errors else math.inf
            rank=(-len(pairs),med,tuple(sorted(pairs.items())))
            if best is None or rank<best:best=rank;best_pairs=dict(pairs)
            return
        i=order[k]
        for err,j in opts[i]:
            if j in used:continue
            used.add(j);pairs[i]=j;errors.append(err)
            visit(k+1,used,pairs,errors)
            errors.pop();del pairs[i];used.remove(j)
        visit(k+1,used,pairs,errors)
    visit(0,set(),{},[])
    return best_pairs,best[1]

def anchor(diaries,a):
    clusters=a['press_clusters'];result={k:None for k in EXTRA}
    result.update(anchor_source='FAILED_CONSENSUS',anchor_method='FAILED',n_press_clusters=len(clusters),n_press_matched=0,n_matched=0,n_standard_events_matched=0,press_match_details='[]')
    try:
        events,invalid=trigger_events(diaries);result.update(n_diary_trigger_events=len(events),invalid_onset_rows=json.dumps(invalid))
        need(bool(clusters),'NO_BUTTONPRESS_CLUSTERS');need(bool(events),'NO_VALID_STANDARD_EVENTS')
        times=[(x-clusters[0])*86400 for x in clusters]
        best=None;chosen=None
        for i,e in enumerate(events):
            for j,t in enumerate(times):
                offset=t-e['onset_s'];pairs,med=match_candidate(events,times,offset)
                rank=(-len(pairs),med,not e['sync'],i,j)
                if best is None or rank<best:best=rank;chosen=(offset,pairs,med,i,j)
        offset,pairs,med,i,j=chosen;details=[];res=[]
        for k,e in enumerate(events):
            c=pairs.get(k);residual=None if c is None else times[c]-(e['onset_s']+offset)
            if residual is not None:res.append(abs(residual))
            details.append({**e,'cluster_index':None if c is None else c+1,'cluster_clock':None if c is None else dn_iso(clusters[c]),'residual_s':residual})
        result.update(n_press_matched=len(pairs),n_matched=len(pairs),n_standard_events_matched=sum(not events[k]['sync'] for k in pairs),residual_median_s=med if res else None,resid_median_s=med if res else None,residual_max_s=max(res) if res else None,press_match_details=json.dumps(details,ensure_ascii=False,sort_keys=True,allow_nan=False),candidate_event=events[i]['event'],candidate_cluster_index=j+1,candidate_offset_s_relative_first_press=offset)
        if len(pairs)<3:result['anchor_failure_reason']='FEWER_THAN_THREE_MATCHED_EVENTS';return None,result
        if med>120:result['anchor_failure_reason']='RESIDUAL_MEDIAN_GT_120S';return None,result
        result.update(anchor_source='BUTTONPRESS_CONSENSUS',anchor_method='CONSENSUS');return clusters[0]+offset/86400,result
    except (RuntimeError,ValueError,OSError,UnicodeError) as e:
        result['anchor_failure_reason']=str(e);return None,result

def key(rel):
    m=re.match(r'^sub-([^/]+)/ses-([^/]+)/',rel)
    return m.groups() if m else None

def audit(root,objects,planhash,v1_overlap,v1_anchors,v3_anchors):
    groups=defaultdict(list)
    for x in objects:
        k=key(x['path'])
        if k and k[1] in ('001','002','003','004'):groups[k].append(root/x['path'])
    with (root/'participants.tsv').open(encoding='utf-8-sig') as f:
        subjects=[r['participant_id'].removeprefix('sub-') for r in csv.DictReader(f,delimiter='\t')]
    need(bool(subjects) and len(subjects)==len(set(subjects)),'PARTICIPANTS_INVALID')
    need(all(s in subjects for s,_ in groups),'UNLISTED_SUBJECT')
    for s in subjects:
        for i in range(1,5):groups.setdefault((s,f'{i:03d}'),[])
    rows=[];ok=defaultdict(int)
    for i,((s,ses),files) in enumerate(sorted(groups.items()),1):
        one=[p for p in files if re.search(r'acq-scoring1(?:_|\.)',p.name,re.I) and p.suffix=='.tsv'];two=[p for p in files if re.search(r'acq-scoring2(?:_|\.)',p.name,re.I) and p.suffix=='.tsv'];ac=[p for p in files if 'acti' in p.name.lower() and p.name.endswith('.tsv.gz')];di=[p for p in files if 'diary' in p.name.lower() and p.suffix=='.tsv']
        r={k:None for k in FIELDS};r.update(subject=s,session=ses,psg_expected=True,qualifies=False,anchor_source='FAILED_CONSENSUS',anchor_method='FAILED',scoring_anchor_source='FAILED_CONSENSUS',n_press_matched=0,n_matched=0);notes=[]
        for k,ps in [('scorer1_files',one),('scorer2_files',two),('acti_files',ac),('diary_files',di)]:r[k]=';'.join(p.relative_to(root).as_posix() for p in ps)
        a=q=None
        if len(ac)==1:
            try:
                a=acti(root,ac[0]);r.update(acti_columns=json.dumps(a['cols']),acti_format='raw 3-axis acceleration' if a['raw'] else 'unverified',axis_units=json.dumps(a['units']),hz_metadata=a['hz'],hz_observed=a['observed'],timestamp_units='MATLAB datenum days',acti_start=dn_iso(a['lo']),acti_end=dn_iso(a['hi']),acti_rows=a['count'],acti_clock_reversals=a['rev'],acti_large_gaps=a['gaps'])
            except Exception as e:notes.append('ACTI: '+str(e))
        else:notes.append('ACTI_FILE_COUNT='+str(len(ac)))
        for idx,ps in [(1,one),(2,two)]:
            if len(ps)!=1:notes.append(f'SCORER{idx}_FILE_COUNT={len(ps)}');continue
            try:
                v=scoring(root,ps[0],idx);r.update({f'scorer{idx}_epochs':v['n'],f'scorer{idx}_unscored_share':v['un'],f'scorer{idx}_artifact_share':v['artifact']})
                if idx==1:q=v;r.update(epoch_seconds=json.dumps(v['dur']),label_schema=json.dumps(v['schema']),scoring_start_relative_s=v['lo'],scoring_end_relative_s=v['hi'])
            except Exception as e:notes.append(f'SCORER{idx}: '+str(e))
        if a:
            t,info=anchor(di,a);r.update(info);r['scoring_anchor_source']=info['anchor_source']
            if t is not None:
                r['scoring_anchor']=dn_iso(t)
                for col,previous in [('offset_vs_S1C_s',v3_anchors),('offset_vs_v1_s',v1_anchors)]:
                    prev=previous.get((s,ses))
                    if prev:r[col]=(dt.datetime.fromisoformat(r['scoring_anchor'])-dt.datetime.fromisoformat(prev)).total_seconds()
                if q:
                    l=t+q['lo']/86400;h=t+q['hi']/86400;over=max(0,min(h,a['hi'])-max(l,a['lo']));frac=over/(h-l)
                    r.update(scoring_start=dn_iso(l),scoring_end=dn_iso(h),overlap_minutes=over*1440,overlap_fraction=frac,qualifies=bool(a['raw'] and frac>=.8))
            else:notes.append(info['anchor_source']+': '+str(info['anchor_failure_reason']))
        else:r['anchor_failure_reason']='ACTI_UNAVAILABLE_OR_INVALID'
        need((s,ses) in v1_overlap,'V1_NIGHT_MISSING '+s+'/'+ses);r['overlap_fraction_v1anchor']=v1_overlap[s,ses]
        r['audit_notes']='; '.join(notes);rows.append(r)
        if r['qualifies']:ok[s]+=1
        if i%10==0 or i==len(groups):log(f'P2_S1D_AUDIT_PROGRESS={i}/{len(groups)}')
    n=sum(v==4 for v in ok.values());meds=[r['residual_median_s'] for r in rows if r['residual_median_s'] is not None]
    summary={'plan_sha256':planhash,'subjects':len(subjects),'sessions':len(rows),'psg_expected_nights':len(rows),'scorer1_present_nights':sum(bool(r['scorer1_files']) for r in rows),'scorer2_present_nights':sum(bool(r['scorer2_files']) for r in rows),'paired_nights':sum(bool(r['scorer1_files'] and r['acti_files']) for r in rows),'anchored_nights':sum(r['anchor_source']=='BUTTONPRESS_CONSENSUS' for r in rows),'qualified_nights':sum(r['qualifies'] for r in rows),'subjects_with_four_qualified_nights':n,'residual_median_p50_s':float(np.percentile(meds,50)) if meds else None,'residual_median_p95_s':float(np.percentile(meds,95)) if meds else None,'status':'PASS' if n>=15 else 'FAIL','overlap_definition':'intersection of recording spans / scorer-1 span; internal gaps reported separately, unchanged from v1','anchor_rule':RULE,'R1_LABEL':'PRESPECIFIED' if n>=15 else 'EXPLORATORY','outcome_analysis':'NONE','unscored_definition':'missing or code 8; artefact code 7 separate; no valid-stage distribution'}
    return summary,rows

def plan_check(p):
    plan=p/'plan/P2_REPLICATION_PLAN_v1.0.md';h=sha(plan)
    need(h==sha(PKG/'P2_REPLICATION_PLAN_v1.0.md'),'P2_PLAN_HASH_MISMATCH')
    entries=[s for s in (p/'logs/DEVIATION_LOG.md').read_text(encoding='utf-8-sig').splitlines() if 'P2_REPLICATION_PLAN_v1.0' in s and 'PRE_OUTCOME' in s]
    need(len(entries)==1 and h in entries[0],'P2_PRE_OUTCOME_LOCK_MISSING')
    return h

def raw_check(root,out):
    need(root.is_dir(),'RAW_EESM19_MISSING')
    mf=read_json(out/'eesm19_download_manifest.json');need(isinstance(mf,list) and len(mf)>0,'S1_MANIFEST_EMPTY')
    paths=set()
    for x in mf:
        rel=x['path'];r=PurePosixPath(rel);need(not r.is_absolute() and '..' not in r.parts and '\\' not in rel and ':' not in rel and rel not in paths,'S1_MANIFEST_INVALID_PATH '+rel);paths.add(rel)
    expected=''.join(f'{r["sha256"]}  {r["path"]}\n' for r in mf).encode()
    need((root/'SHA256_MANIFEST.txt').read_bytes()==expected,'S1_RAW_MANIFEST_MISMATCH')
    # Verify only files required for this offline audit; do not open unrelated ear-EEG or code files.
    selected=[x for x in mf if x['path']=='participants.tsv' or ('/' not in x['path'] and x['path'].endswith('.json')) or (key(x['path']) and key(x['path'])[1] in ('001','002','003','004'))]
    for i,x in enumerate(selected,1):
        p=root/x['path'];need(p.resolve().is_relative_to(root.resolve()) and p.is_file() and not p.is_symlink(),'RAW_FILE_MISSING_OR_UNSAFE '+x['path']);need(p.stat().st_size==x['size'] and sha(p)==x['sha256'],'RAW_HASH_MISMATCH '+x['path'])
        if i%50==0 or i==len(selected):log(f'P2_S1D_RAW_VERIFY={i}/{len(selected)}')
    log(f'P2_S1D_RAW_PREFLIGHT=PASS verified={len(selected)} download=NONE')
    return selected

def hashes(p,out,root):
    paths=[p/'plan/P2_REPLICATION_PLAN_v1.0.md',out/'eesm19_audit.csv',out/'eesm19_audit.json',out/'eesm19_audit_v2.csv',out/'eesm19_audit_v2.json',out/'eesm19_audit_v3.csv',out/'eesm19_audit_v3.json',out/'eesm19_download_manifest.json',root/'SHA256_MANIFEST.txt']
    return {x:sha(x) for x in paths}

def read_v1_overlap(out):
    mapping={}
    with (out/'eesm19_audit.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            k=(row['subject'],row['session'])
            if k[1] not in ('001','002','003','004'):continue
            need(k not in mapping,'V1_DUPLICATE_NIGHT '+str(k))
            v=finite(row['overlap_fraction']);need(v is None or 0<=v<=1+1e-9,'V1_OVERLAP_INVALID')
            mapping[k]=v
    return mapping

def read_anchors(path):
    result={}
    with path.open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            k=(row['subject'],row['session'])
            if k[1] not in ('001','002','003','004'):continue
            need(k not in result,'DUPLICATE_PRIOR_NIGHT '+str(k))
            result[k]=row['scoring_anchor'] or None
    return result

ADDENDUM=b"# P2 anchor robustness addendum\n\nEXPLORATORY_PRESPECIFIED_BEFORE_OUTCOME\n\nR1 will add a robustness analysis that shifts the scoring by -60 s, +60 s, -120 s and +120 s. The locked replication plan v1.0 and primary eligibility gate remain unchanged. No TST or other outcome has been computed in P2-S1C.\n"
ADDENDUM_V11=ADDENDUM+b"\n## v1.1 - P2-S1D (final anchor correction; before outcome)\n\n"+RULE.encode()+b"\n\nDecision rule (Director):\n- SUBJECTS_4N >= 15: R1 = PRESPECIFIED (as plan v1.0).\n- SUBJECTS_4N < 15: R1 = EXPLORATORY: run on every subject with 4 anchored nights, same method, labelled EXPLORATORY in every table; R3 (EEG side) runs on all 20 subjects (it does not need actigraphy). No further anchor corrections.\n\nGate unchanged: at least 15 subjects with 4 qualifying nights, overlap >=80%. The original robustness shifts remain in force. No outcomes computed in S1D.\n"
def lock_addendum(p):
    target=p/'plan/P2_ADDENDUM_ANCHOR.md';archive=p/'plan/P2_ADDENDUM_ANCHOR_v1.0.md'
    need(target.is_file(),'S1C_ADDENDUM_MISSING');original=target.read_bytes()
    need(original in (ADDENDUM,ADDENDUM_V11),'ANCHOR_ADDENDUM_CONFLICT')
    if original==ADDENDUM_V11:need(archive.is_file() and archive.read_bytes()==ADDENDUM,'S1C_ADDENDUM_ARCHIVE_MISSING')
    else:
        write_once(archive,original)
        with tempfile.NamedTemporaryFile(dir=target.parent,delete=False) as f:
            temp=Path(f.name);f.write(ADDENDUM_V11);f.flush();os.fsync(f.fileno())
        try:
            need(target.read_bytes()==original,'ADDENDUM_CONCURRENT_CHANGE');os.replace(temp,target)
        finally:
            if temp.exists():temp.unlink()
    h=sha(target);need(h==hashlib.sha256(ADDENDUM_V11).hexdigest(),'ADDENDUM_V11_HASH');log('P2_ANCHOR_ADDENDUM_V1_1_SHA256='+h);return h

def publish(p,out,summary,rows,old,ah):
    csv4=out/'eesm19_audit_v4.csv';json4=out/'eesm19_audit_v4.json'
    v3csv=old[out/'eesm19_audit_v3.csv'];v3json=old[out/'eesm19_audit_v3.json']
    summary={**summary,'v1_csv_sha256':old[out/'eesm19_audit.csv'],'v1_json_sha256':old[out/'eesm19_audit.json'],'v2_csv_sha256':old[out/'eesm19_audit_v2.csv'],'v2_json_sha256':old[out/'eesm19_audit_v2.json'],'v3_csv_sha256':v3csv,'v3_json_sha256':v3json,'anchor_addendum_sha256':ah,'classification':'CORRECTION','plan_amended':False}
    cb=csvb(rows,FIELDS);jb=jsonb({'summary':summary,'rows':rows});c4=hashlib.sha256(cb).hexdigest();j4=hashlib.sha256(jb).hexdigest()
    d=p/'logs/DEVIATION_LOG.md';raw=d.read_bytes();txt=raw.decode('utf-8-sig');marker='P2-S1D_CONSENSUS_ANCHOR_FINAL'
    entries=[s for s in txt.splitlines() if marker in s]
    if entries:need(len(entries)==1 and all(x in entries[0] for x in (v3csv,v3json,c4,j4,ah,'CORRECTION')),'S1D_CORRECTION_ROW_CONFLICT')
    for target,blob in ((csv4,cb),(json4,jb)):
        if target.exists():need(target.read_bytes()==blob,'WRITE_ONCE_CONFLICT '+str(target))
    need(all(sha(x)==h for x,h in old.items()),'V1_V2_V3_OR_PLAN_CHANGED');need(sha(p/'plan/P2_ADDENDUM_ANCHOR.md')==ah,'ADDENDUM_CHANGED')
    write_once(csv4,cb);write_once(json4,jb)
    need(sha(csv4)==c4 and sha(json4)==j4,'V4_WRITE_HASH_MISMATCH')
    if not entries:
        date=dt.datetime.now(dt.timezone.utc).date().isoformat()
        row=f'| {date} | {marker} | Stray press assigned as Sync, missing Sync, invalid onset; consensus across all 80 nights; final anchor correction | Director P2-S1D order | v3 CSV SHA-256 {v3csv}; v3 JSON SHA-256 {v3json}; v4 CSV SHA-256 {c4}; v4 JSON SHA-256 {j4}; P2_ADDENDUM_ANCHOR.md v1.1 SHA-256 {ah} locked before re-audit; gate and plan v1.0 unchanged; no outcomes | Director | CORRECTION |\n'
        with d.open('ab') as f:f.write((b'' if raw.endswith(b'\n') else b'\n')+row.encode('utf8'))
    log('P2_S1D_V4_CSV_SHA256='+c4);log('P2_S1D_V4_JSON_SHA256='+j4);log('P2_S1D_CORRECTION_ROW=PASS')

def selftest():
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp);root=p/'raw';out=p/'outputs/P2';root.mkdir();out.mkdir(parents=True);objects=[]
        def add(rel,b):
            f=root/rel;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(b);objects.append({'path':rel,'size':len(b),'sha256':sha(f)})
        add('participants.tsv',b'participant_id\nsub-001\nsub-002\n')
        add('task-sleep_acq-acti_physio.json',jsonb({'Columns':['Times (datenum)','xacc','yacc','zacc','buttonPress'],'SamplingFrequency':1,'Times':{'description':'MATLAB datenum'}}))
        add('task-sleep_events.json',jsonb({'Scoring1':{'levels':{'s8':'Unscored'}},'Scoring2':{'levels':{'s8':'Unscored'}}}))
        for s in ('001','002'):
            for j in range(1,5):
                stem=f'sub-{s}_ses-{j:03d}_task-sleep';base=f'sub-{s}/ses-{j:03d}/';start=738000+j+23/24
                # Four clusters, the first consists of multiple nonzero samples 5 s apart.
                times={60,61,66,400,810,1300};a=''.join(f'{start+i/86400:.12f}\t0\t0\t1\t{int(i in times)}\n' for i in range(1500));add(base+'beh/'+stem+'_acq-acti_physio.tsv.gz',gzip.compress(a.encode(),mtime=0))
                for k in (1,2):add(base+'eeg/'+stem+f'_acq-scoring{k}_events.tsv',f'onset\tduration\tScoring{k}\n0\t30\t8\n30\t30\t1\n60\t30\t1\n90\t30\t1\n'.encode())
                add(base+'eeg/'+stem+'_acq-diary_events.tsv',b'onset\tduration\tevent\tpressedTrigger\twrittenTime\n60\t0\tSync\tTrue\t12:34\n80\t0\tIgnore\tFalse\t13:45\n400\t0\tElectrodetest\tTrue\t14:45\n810\t0\tLights Out\tTrue\t15:45\n1300\t0\tGot up\tTrue\t16:45\n')
        add('sub-001/ses-005/eeg/sub-001_ses-005_task-sleep_acq-scoring1_events.tsv',b'not read\n')
        v1_overlap={(s,f'{j:03d}'):0.9 for s in ('001','002') for j in range(1,5)}
        prev={k:None for k in v1_overlap}
        summary,rows=audit(root,objects,'test',v1_overlap,prev,prev);need(summary['subjects_with_four_qualified_nights']==2 and summary['qualified_nights']==8 and summary['R1_LABEL']=='EXPLORATORY','SYNTHETIC_GATE')
        need(all(r['n_press_clusters']==4 and r['n_matched']==4 and r['resid_median_s']<.001 and r['overlap_fraction']>.99 and r['overlap_fraction_v1anchor']==0.9 for r in rows),'SYNTHETIC_ANCHOR')
        di=root/rows[0]['diary_files'];aa=acti(root,root/rows[0]['acti_files']);t,info=anchor([di],aa);need(t is not None,'SYNTHETIC_SYNC')
        expected=t
        extra={**aa,'press_clusters':[aa['press_clusters'][0]-350/86400,*aa['press_clusters']]};t,info=anchor([di],extra);need(t is not None and abs(t-expected)*86400<.001 and info['n_matched']==4,'SYNTHETIC_STRAY_PRESS')
        t,info=anchor([di],{**aa,'press_clusters':aa['press_clusters'][:2]});need(t is None and info['anchor_method']=='FAILED','SYNTHETIC_TOO_FEW')
        t,info=anchor([] ,aa);need(t is None,'SYNTHETIC_NO_DIARY')
        original=di.read_text(encoding='utf8')
        di.write_text(original.replace('60\t0\tSync\tTrue\t12:34\n',''),encoding='utf8')
        t,info=anchor([di],aa);need(t is not None and info['n_matched']==3 and abs(t-expected)*86400<.001,'SYNTHETIC_NO_SYNC')
        di.write_text(original.replace('60\t0\tSync','n/a\t0\tSync')+'700\t0\tVågen\tTrue\t15:00\n',encoding='utf8')
        t,info=anchor([di],aa);need(t is not None and info['n_matched']==3 and info['invalid_onset_rows']=='[2]','SYNTHETIC_INVALID_ONSET')
        # Exact representable datenum steps: Sync is not the first event, yet wins a tie.
        di.write_text('onset\tduration\tevent\tpressedTrigger\n0\t0\tElectrodetest\tTrue\n337.5\t0\tSync\tTrue\n675\t0\tGot up\tTrue\n',encoding='utf8')
        t,info=anchor([di],{'press_clusters':[738000,738000+1/256,738000+2/256]});need(t==738000 and info['candidate_event']=='Sync' and info['n_matched']==3 and info['resid_median_s']==0,'SYNTHETIC_SYNC_TIE')
        # Maximum cardinality rather than a greedy match; Sync priority on exact candidate tie.
        pairs,med=match_candidate([{'onset_s':100},{'onset_s':0}],[0,200],0);need(len(pairs)==2 and pairs[1]==0,'SYNTHETIC_ONE_TO_ONE')
        pairs,med=match_candidate([{'onset_s':0},{'onset_s':200}],[120,320],0);need(len(pairs)==2 and med==120,'SYNTHETIC_RADIUS_INCLUSIVE')
        pairs,med=match_candidate([{'onset_s':0}],[120.01],0);need(not pairs,'SYNTHETIC_RADIUS_EXCLUSIVE')
        (p/'logs').mkdir();(p/'logs/DEVIATION_LOG.md').write_text('test\n');(p/'plan').mkdir();(p/'plan/P2_ADDENDUM_ANCHOR.md').write_bytes(ADDENDUM)
        old={}
        for name in ('eesm19_audit.csv','eesm19_audit.json','eesm19_audit_v2.csv','eesm19_audit_v2.json','eesm19_audit_v3.csv','eesm19_audit_v3.json'):
            f=out/name;f.write_text(name);old[f]=sha(f)
        ah=lock_addendum(p);publish(p,out,summary,rows,old,ah);before=(p/'logs/DEVIATION_LOG.md').read_bytes();publish(p,out,summary,rows,old,ah);need((p/'logs/DEVIATION_LOG.md').read_bytes()==before,'SYNTHETIC_IDEMPOTENCE')
        need(lock_addendum(p)==ah and all(sha(x)==h for x,h in old.items()) and (p/'plan/P2_ADDENDUM_ANCHOR_v1.0.md').read_bytes()==ADDENDUM,'SYNTHETIC_PROTECTED')
    log('P2_S1D_SYNTHETIC=PASS subjects=2 nights=8 consensus=PASS missing_sync=PASS invalid_onset=PASS idempotent=PASS')

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path);ap.add_argument('--self-test',action='store_true');args=ap.parse_args()
    if args.self_test:selftest();return 0
    p=args.project.resolve();before=None;old=None;summary=None;rc=40;status='FAIL'
    try:
        selftest();before=preflight(p);h=plan_check(p);out=p/'outputs/P2';root=p.parent/'Shared_Data/raw/EESM19_ds005185';old=hashes(p,out,root)
        v1=read_json(out/'eesm19_audit.json')['summary'];need(v1['plan_sha256']==h and v1['psg_expected_nights']==80 and v1['paired_nights']==80,'S1_V1_CONTEXT_MISMATCH')
        need(old[out/'eesm19_audit_v2.csv']=='1d39d70f2c4682ab3d806a6f01b6ff34ca77303ff5388184b05bfa18ed61c9ff' and old[out/'eesm19_audit_v2.json']=='128fbb434e4b7e329b5094a030a56078b5d085a57786071451640f5251198470','S1B_V2_HASH_MISMATCH')
        need(old[out/'eesm19_audit_v3.csv']=='aeb9619f7360686497c5ec4d46a482f1804623be0e9a40706f56555060375ebc' and old[out/'eesm19_audit_v3.json']=='fc41f675c8b0404e4f0af5943cf33e0eb3cad3c6014736e7b3e14edc86a1c113','S1C_V3_HASH_MISMATCH')
        v3=read_json(out/'eesm19_audit_v3.json')['summary'];need(v3['v1_csv_sha256']==old[out/'eesm19_audit.csv'] and v3['v1_json_sha256']==old[out/'eesm19_audit.json'] and v3['anchor_addendum_sha256']==hashlib.sha256(ADDENDUM).hexdigest(),'S1C_V3_CONTEXT_MISMATCH')
        ah=lock_addendum(p);old[p/'plan/P2_ADDENDUM_ANCHOR.md']=ah;old[p/'plan/P2_ADDENDUM_ANCHOR_v1.0.md']=hashlib.sha256(ADDENDUM).hexdigest()
        objects=raw_check(root,out);need(len(objects)==326,'RAW_SELECTED_COUNT_MISMATCH');v1_overlap=read_v1_overlap(out);need(len(v1_overlap)==80,'V1_PSG_COUNT_MISMATCH');v1_anchors=read_anchors(out/'eesm19_audit.csv');v3_anchors=read_anchors(out/'eesm19_audit_v3.csv');need(len(v1_anchors)==len(v3_anchors)==80,'PRIOR_ANCHOR_COUNT');summary,rows=audit(root,objects,h,v1_overlap,v1_anchors,v3_anchors);need(summary['subjects']==20 and len(rows)==80,'PSG_COHORT_COUNT_MISMATCH')
        need(protected(p)==before,'PROTECTED_PREPUBLICATION_MISMATCH');publish(p,out,summary,rows,old,ah)
        status=summary['status'];rc=0 if status=='PASS' else 30
    except Exception as e:traceback.print_exc();log('P2_S1D_ERROR='+str(e))
    finally:
        if before is not None:
            try:
                need(protected(p)==before,'PROTECTED_POST_MISMATCH');log('P2_PROTECTED_POST=PASS files=2233')
                if old is not None:need(all(sha(x)==v for x,v in old.items()),'S1_V1_OR_PLAN_CHANGED');log('P2_S1_V1_V2_V3_AND_PLAN_UNCHANGED=YES')
            except Exception as e:log('P2_INTEGRITY_POST=FAIL '+str(e));status='FAIL';rc=40
        log('P2_OUTCOME_ANALYSIS=NONE');log('P2_DOWNLOAD=NONE');log('EXIT_CODE='+str(rc))
        n=summary['subjects_with_four_qualified_nights'] if summary else 'NA';q=summary['qualified_nights'] if summary else 'NA'
        label=summary['R1_LABEL'] if summary and rc in (0,30) else 'NA'
        log(f'P2_S1D={status} SUBJECTS_4N={n} NIGHTS_OK={q}/80 R1_LABEL={label}')
    return rc
if __name__=='__main__':sys.exit(main())
