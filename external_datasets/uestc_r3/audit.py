"""S5A audit only. No scoring totals, no analysis or model calls."""
from __future__ import annotations
import argparse, csv, hashlib, io, json, os, re, struct, sys, tempfile, traceback, urllib.request, urllib.error, urllib.parse, zipfile, zlib, xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath
from collections import defaultdict, Counter
import s5 as s
r=s.r; a=s.a; need=s.need; sha=s.sha; once=s.once; log=s.log
HERE=Path(__file__).resolve().parent
README='osfstorage/Readme.txt'; README_SHA='64d6140dc30980a3ef26a864842485eecc921062fe32c3d73659e9291a8a5cf7'
BOOKS=[f'osfstorage/Details information for subjects by Expert{i}.xlsx' for i in (1,2,3)]
ZIPS=[f'osfstorage/SLP{i:03d}.zip' for i in range(1,21)]
CAP=5_000_000; CD_CAP=8_000_000
NS={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
RNS='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}'
ELIG=['Reference duration >=4 h','Valid labels >=80% on the native 30 s grid']

def put(p,x):r.put(p,x)
def norm(x):return re.sub(r'\s+',' ',str(x or '').replace('\n',' ')).strip()
def text(x):return isinstance(x,str) and bool(x.strip())
def lines_of(b):
    for enc in ('utf-8-sig','gb18030'):
        try:return b.decode(enc).splitlines()
        except UnicodeDecodeError:pass
    raise RuntimeError('UNRECOGNIZED_TEXT_ENCODING')
def doclines(lines,pattern):return [{'file':README,'line':i,'quote':v} for i,v in enumerate(lines,1) if re.search(pattern,v,re.I)]
def cell_col(addr):
    v=0
    for c in re.match(r'[A-Z]+',addr).group():v=v*26+ord(c)-64
    return v

def colname(i):
    ans=''
    while i:i,j=divmod(i-1,26);ans=chr(65+j)+ans
    return ans

def xmlread(z,p):
    inf=z.getinfo(p);need(inf.file_size<=32_000_000,'XLSX_XML_CAP');return ET.fromstring(z.read(p))

def workbook(b):
    # Standard OOXML only. No Excel execution, macros, external links, or formula evaluation.
    with zipfile.ZipFile(io.BytesIO(b)) as z:
        w=xmlread(z,'xl/workbook.xml');rel=xmlread(z,'xl/_rels/workbook.xml.rels');rels={x.attrib['Id']:x.attrib['Target'] for x in rel if x.attrib.get('TargetMode')!='External'}
        shared=[]
        if 'xl/sharedStrings.xml' in z.namelist():shared=[''.join(t.text or '' for t in si.findall('.//m:t',NS)) for si in xmlread(z,'xl/sharedStrings.xml').findall('m:si',NS)]
        out=[]
        for sheet in w.findall('m:sheets/m:sheet',NS):
            name=sheet.attrib['name'];target=rels[sheet.attrib[RNS+'id']];p=target.lstrip('/') if target.startswith('/') else 'xl/'+target;need(p.startswith('xl/worksheets/') and '..' not in PurePosixPath(p).parts,'UNSAFE_WORKSHEET_PATH')
            root=xmlread(z,p);rows={};forms=[]
            for row in root.findall('m:sheetData/m:row',NS):
                n=int(row.attrib['r']);need(n<=200000,'XLSX_ROW_CAP');d={}
                for c in row.findall('m:c',NS):
                    addr=c.attrib['r'];j=cell_col(addr);typ=c.attrib.get('t','n');v=c.find('m:v',NS);f=c.find('m:f',NS)
                    if f is not None:forms.append(addr)
                    if typ=='inlineStr':val=''.join(x.text or '' for x in c.findall('.//m:t',NS))
                    elif v is None or v.text is None:continue
                    elif typ=='s':val=shared[int(v.text)]
                    elif typ in ('str','e','b','d'):val=v.text
                    else:
                        try:val=float(v.text);val=int(val) if val.is_integer() else val
                        except ValueError:val=v.text
                    if val!='':d[j]=val
                if d:rows[n]=d
            merges=[x.attrib['ref'] for x in root.findall('m:mergeCells/m:mergeCell',NS)]
            out.append((name,rows,merges,forms))
        return out

PID_RE=r'\b(?:subject(?:\s*(?:id|no\.?|number))?|participant(?:\s*(?:id|no\.?|number))?|patient(?:\s*(?:id|no\.?|number))?|id|name)\b'
NIGHT_RE=r'\b(?:night|day|session|visit|recording)\b'
EPOCH_RE=r'\b(?:epoch(?:\s*(?:index|number|no\.?|start))?|onset|timestamp|time\s*point)\b'
LABEL_RE=r'\b(?:sleep\s*stag(?:e|ing)|stage|scoring|score|hypnogram|label)\b'
METRIC_RE=r'\b(?:tst|total\s+sleep\s+time|tib|time\s+in\s+bed|trt|total\s+recording\s+time|waso|wake\s+after\s+sleep\s+onset|sol|sleep\s+onset\s+latency|sleep\s+efficiency|se|rem\s+latency|nrem|rem|n[123]|s[1234]|wake|w|sleep\s+(?:time|duration|latency)|arousal(?:s|\s+index)?|awakening(?:s)?|spt|sleep\s+period\s+time|sws)\b'
TST_RE=r'\b(?:tst|total\s+sleep\s+time)\b'
MIN_RE=r'\b(?:min(?:ute)?s?\.?|minutes)\b'
UNIT_RE=r'\b(?:minutes?|mins?|seconds?|secs?|hours?|hrs?|epochs?|percent|percentage|times|count|hz|kg|cm|years?)\b|%|\((?:s|h|m)\)'

def subject(v,explicit=False):
    m=re.fullmatch(r'SLP[\s_-]*0*(\d+)',norm(v),re.I)
    if m:return f'SLP{int(m[1]):03d}'
    if explicit and re.fullmatch(r'\d+(?:\.0)?',norm(v)) and 1<=int(float(v))<=20:return f'ID:{int(float(v))}'
    return None

def night(v):
    x=norm(v).casefold();m=re.search(r'(?:night|day|session|visit|recording|ses)[ _-]*(\d+)',x)
    if m:return int(m[1])
    m=re.search(r'\b(first|second|third|fourth)\s*(?:night|day|session|recording)?\b',x)
    if m:return ['first','second','third','fourth'].index(m[1])+1
    m=re.search(r'\b(\d+)(?:st|nd|rd|th)\s*(?:night|day|session|recording)\b',x)
    if m:return int(m[1])
    if re.fullmatch(r'[1-4](?:\.0)?',x):return int(float(x))
    return None

def header_night(v):
    return night(v) if re.search(NIGHT_RE,str(v),re.I) or re.search(r'\b(?:first|second|third|fourth)\b',str(v),re.I) else None

def audit_book(path,b,docs,scorer):
    sheets=[];summary_keys=set();epoch_keys=set();unresolved=[]
    tst_def=doclines(docs,r'total\s+sleep\s+time');stage_def=doclines(docs,r'\b(?:N1|N2|N3|REM|NREM)\b');mins_doc=doclines(docs,r'\b(?:minutes?|mins?)\b')
    for name,rows,merges,forms in workbook(b):
        # Header evidence is retained verbatim; values of numeric sleep columns are never exported.
        candidates=[]
        for i,d in sorted(rows.items())[:20]:
            vals=[norm(v) for v in d.values() if text(v)]
            hits=sum(bool(re.search(METRIC_RE+'|'+LABEL_RE+'|'+EPOCH_RE,x,re.I)) for x in vals)
            identity=sum(bool(re.fullmatch(PID_RE+'|'+NIGHT_RE,x,re.I)) for x in vals)
            if hits or identity:candidates.append((hits+identity,i))
        hi=max(candidates,key=lambda x:(x[0],-x[1]))[1] if candidates else None
        maxcol=max((max(d) for d in rows.values()),default=0);need(maxcol<=512,'XLSX_COLUMN_CAP')
        hdr={};descs=[];nightcols={};epochcols=[];labelcols=[];tstcols=[];stagecols=[];pidcols=[];explicit_night=[]
        if hi:
            # Multirow and merged headers. Do not fill values across data rows.
            for j in range(1,maxcol+1):
                parts=[]
                for i in range(max(1,hi-3),hi+1):
                    v=rows.get(i,{}).get(j)
                    if v is None:
                        for mg in merges:
                            aa,bb=mg.split(':');ra=int(re.search(r'\d+',aa)[0]);rb=int(re.search(r'\d+',bb)[0]);ca=cell_col(aa);cb=cell_col(bb)
                            if ra<=i<=rb and ca<=j<=cb:v=rows.get(ra,{}).get(ca);break
                    if text(v) and not subject(v) and not re.fullmatch(r'[-+]?\d+(?:[.,]\d+)?%?',norm(v)):parts.append({'file':path,'sheet':name,'cell':f'{colname(j)}{i}','quote':v})
                h=' | '.join(norm(x['quote']) for x in parts);hdr[j]=h;leaf=norm(rows.get(hi,{}).get(j,''));n=header_night(h)
                if n:nightcols[j]=n
                if re.search(PID_RE,leaf,re.I):pidcols.append(j)
                if re.fullmatch(NIGHT_RE+r'(?:\s*(?:id|number|no\.?))?',leaf,re.I):explicit_night.append(j)
                if re.search(EPOCH_RE,leaf,re.I):epochcols.append(j)
                if re.search(LABEL_RE,leaf,re.I) and not re.search(METRIC_RE,leaf,re.I):labelcols.append(j)
                if re.search(METRIC_RE,h,re.I) or re.search(LABEL_RE,leaf,re.I):
                    units=re.findall(UNIT_RE,h,re.I);evidence=parts[:]
                    # Exact header is evidence for a column label, not an invented definition.
                    is_tst=bool(re.search(TST_RE,h,re.I));is_stage=bool(re.search(r'\b(?:N[123]|S[1234]|REM|NREM)\b',h,re.I))
                    if is_tst:evidence+=tst_def
                    elif is_stage:evidence+=stage_def
                    else:
                        matched=re.findall(METRIC_RE,h,re.I)
                        for term in matched:
                            if len(term)>1:evidence+=doclines(docs,r'(?<!\w)'+re.escape(term)+r'(?!\w)')
                    evidence=list({json.dumps(e,sort_keys=True):e for e in evidence}.values())
                    minute=bool(re.search(MIN_RE,h,re.I)) or bool(any(re.search(TST_RE,x['quote'],re.I) and re.search(MIN_RE,x['quote'],re.I) for x in mins_doc)) if is_tst else bool(re.search(MIN_RE,h,re.I))
                    defined=bool(re.search(r'total\s+sleep\s+time',h,re.I) or tst_def) if is_tst else bool(re.search(r'\b(?:N[123]|S[1234]|REM|NREM)\b',h,re.I) and stage_def)
                    descs.append({'column':colname(j),'header':h,'units_as_printed':units or ['NOT_REPORTED_IN_HEADER'],'definition_evidence':evidence,'definition_status':'TST_EXPLICIT' if is_tst and defined else 'STAGE_DOCUMENTED' if is_stage and defined else 'HEADER_ONLY_OR_NOT_REPORTED'})
                    if is_tst and minute and defined:tstcols.append(j)
                    if is_stage and minute and defined:stagecols.append(j)
            # Detect IDs from explicit columns or literal SLP IDs, not numeric sleep values.
            datarows=[(i,d) for i,d in sorted(rows.items()) if i>hi];last_pid=None;ids=set();keys=set();epochrows=0;amb=0
            for i,d in datarows:
                pids={subject(d.get(j),True) for j in pidcols if subject(d.get(j),True)}|{subject(v) for j,v in d.items() if j<=3 and subject(v)}
                if len(pids)>1:amb+=1;continue
                if pids:last_pid=next(iter(pids))
                elif not (last_pid and explicit_night):continue
                if not last_pid:continue
                ids.add(last_pid);ns={night(d.get(j)) for j in explicit_night if night(d.get(j))};sn=header_night(name)
                if not ns and sn:ns={sn}
                # Wide night blocks require a nonblank TST or per-stage cell in each block.
                if not ns:
                    ns={nightcols[j] for j in tstcols+stagecols if j in nightcols and j in d}
                if not ns:amb+=1
                for n in ns:
                    keys.add((last_pid,n))
                    if epochcols and labelcols and any(j in d for j in epochcols) and any(j in d for j in labelcols):epochrows+=1;epoch_keys.add((last_pid,n,scorer))
                    present_tst=any(j in d and (j not in nightcols or nightcols[j]==n) for j in tstcols)
                    present_stages={stage.upper() for j in stagecols if j in d and (j not in nightcols or nightcols[j]==n) for stage in re.findall(r'\b(?:N[123]|REM)\b',hdr[j],re.I)}
                    if present_tst or {'N1','N2','N3','REM'}<=present_stages:summary_keys.add((last_pid,n,scorer))
            row_kind='EPOCH_CANDIDATE' if epochrows else 'PERSON_NIGHT_OR_WIDE_PERSON' if keys else 'UNRESOLVED'
            if amb:unresolved.append({'sheet':name,'rows_with_unresolved_identity_or_night':amb})
        else:ids=set();keys=set();epochrows=0;row_kind='UNRESOLVED'
        sheets.append({'sheet':name,'nonempty_rows':len(rows),'nonempty_columns_max':maxcol,'header_row_candidate':hi,'row_kind':row_kind,'columns':[{'column':colname(j),'header':hdr.get(j,'')} for j in range(1,maxcol+1)],'sleep_columns':descs,'merged_ranges':merges,'formula_cell_count':len(forms),'identified_people':len(ids),'identified_person_nights':len(keys),'epoch_rows_with_identity':epochrows,'unresolved_rows':amb if hi else None})
    return {'file':path,'scorer_filename':scorer,'sheets':sheets,'unresolved':unresolved},summary_keys,epoch_keys

class RangeStop(RuntimeError):pass

def fetch_range(url,total,start,end,opener=urllib.request.urlopen):
    if not (0<=start<=end<total and end-start+1<total and end-start+1<=max(CD_CAP,CAP)):raise RangeStop('RANGE_BOUNDS')
    u=urllib.parse.urlsplit(url);need(u.scheme=='https' and u.hostname and (u.hostname=='osf.io' or u.hostname.endswith('.osf.io')),'NON_OSF_DOWNLOAD_LINK')
    req=urllib.request.Request(url,headers={'Range':f'bytes={start}-{end}','Accept-Encoding':'identity','User-Agent':'A02-P2-S5A/1.0'})
    try:
        with opener(req,timeout=60) as f:
            if f.status!=206:raise RangeStop(f'HTTP_{f.status}_NOT_206') # NO body read on 200
            if urllib.parse.urlsplit(f.geturl()).scheme!='https':raise RangeStop('INSECURE_REDIRECT')
            if f.headers.get('Content-Range')!=f'bytes {start}-{end}/{total}':raise RangeStop('CONTENT_RANGE_MISMATCH')
            if f.headers.get('Content-Encoding','identity').lower()!='identity':raise RangeStop('ENCODED_RANGE')
            size=end-start+1
            if f.headers.get('Content-Length') not in (None,str(size)):raise RangeStop('CONTENT_LENGTH_MISMATCH')
            b=f.read(size+1)
            if len(b)!=size:raise RangeStop('RANGE_LENGTH_MISMATCH')
            return b
    except (urllib.error.URLError,TimeoutError,OSError) as e:raise RangeStop('RANGE_REQUEST_FAILED '+str(e)) from e

def central(get,total):
    # EOCD exactly 22 bytes; fail closed on comments/ZIP64/multidisk rather than read an arbitrary tail.
    b=get(total-22,total-1);sig,disk,cd_disk,nd,n,sz,off,comment=struct.unpack('<4s4H2LH',b)
    if sig!=b'PK\x05\x06' or comment or disk or cd_disk or nd!=n or n==65535 or off==0xffffffff or sz==0xffffffff:raise RangeStop('UNSUPPORTED_EOCD_COMMENT_ZIP64_OR_MULTIDISK')
    if not (0<sz<=CD_CAP and 0<=off<total-22 and off+sz==total-22):raise RangeStop('CENTRAL_DIRECTORY_BOUNDS')
    data=get(off,off+sz-1);members=[];i=0
    for _ in range(n):
        if i+46>len(data) or data[i:i+4]!=b'PK\x01\x02':raise RangeStop('CENTRAL_DIRECTORY_SIGNATURE')
        v=struct.unpack_from('<4s6H3L5H2L',data,i);_,made,ver,flags,method,mt,md,crc,cs,us,fn,ex,co,ds,ia,ea,loc=v;j=i+46+fn+ex+co
        if j>len(data) or ds or any(x==0xffffffff for x in (cs,us,loc)):raise RangeStop('CENTRAL_MEMBER_BOUNDS_OR_ZIP64')
        name=data[i+46:i+46+fn].decode('utf8' if flags&2048 else 'cp437');i=j
        if '\x00' in name or loc>=off:raise RangeStop('INVALID_MEMBER')
        members.append({'name':name,'compressed_bytes':cs,'uncompressed_bytes':us,'crc32':f'{crc:08x}','flags':flags,'method':method,'offset':loc,'central_offset':off})
    if i!=len(data) or len({x['name'] for x in members})!=len(members):raise RangeStop('CENTRAL_TRAILING_OR_DUPLICATE')
    return members

def extract(get,m):
    cs=m['compressed_bytes'];us=m['uncompressed_bytes'];o=m['offset'];need(0<cs<=CAP and 0<us<=CAP and not m['flags']&1 and m['method'] in (0,8),'MEMBER_CAP_OR_METHOD')
    h=get(o,o+29);sig,ver,flags,method,mt,md,crc,lc,lu,fn,ex=struct.unpack('<4s5H3L2H',h);need(sig==b'PK\x03\x04' and flags==m['flags'] and method==m['method'],'LOCAL_HEADER_MISMATCH')
    need(fn>0 and o+30+fn+ex+cs<=m['central_offset'],'LOCAL_MEMBER_BOUNDS');name=get(o+30,o+30+fn-1).decode('utf8' if flags&2048 else 'cp437');need(name==m['name'],'LOCAL_NAME_MISMATCH')
    start=o+30+fn+ex;b=get(start,start+cs-1)
    if method==8:
        d=zlib.decompressobj(-15);v=d.decompress(b,us+1);need(d.eof and not d.unconsumed_tail and not d.unused_data,'DEFLATE_BOUNDARY')
    else:v=b
    need(len(v)==us and f'{zlib.crc32(v)&0xffffffff:08x}'==m['crc32'],'MEMBER_CRC_OR_SIZE');return v

SCORE_RE=r'(?:hypnogram|sleep[ _.-]*stag(?:e|ing)|stag(?:e|ing)|scor(?:e|ing)|labels?|annotation|expert[ _.-]*[123])'
SIGNAL_RE=r'(?:\b(?:edf|eeg|emg|eog|ecg|psg|signal|raw|channel|waveform)\b|\.edf|\.mat|\.bdf)'
def scoring_candidate(name,docs):
    p=PurePosixPath(name.replace('\\','/'));base=p.name;ext=p.suffix.casefold()
    if ext not in ('.txt','.csv','.tsv','.hyp','.xlsx') or re.search(r'readme|summary|macrostructure|feature|statistic|description|details',base,re.I):return False
    if re.search(SIGNAL_RE,base,re.I) and not re.search(r'hypnogram|scor(?:e|ing)|labels?|stag(?:e|ing)',base,re.I):return False
    # Only filenames/path components explicitly identifying scoring, with README corroboration.
    if not re.search(SCORE_RE,base,re.I) and not any(re.fullmatch(r'(?:hypnogram|sleep[ _.-]*stag(?:e|ing)s?|scor(?:e|ing)s?|labels?)',part,re.I) for part in p.parts[:-1]):return False
    return bool(doclines(docs,r'hypnogram|sleep\s*stag(?:e|ing)|scor(?:e|ing)|labels?|expert'))

def member_key(pid,name):
    x=name.replace('\\','/');ns=set(int(v) for v in re.findall(r'(?:night|day|session|ses|recording)[ _.-]*0*([1-4])(?:\D|$)',x,re.I));ns|={v for v,pat in [(1,r'first[ _.-]*night|1st[ _.-]*night'),(2,r'second[ _.-]*night|2nd[ _.-]*night'),(3,r'third[ _.-]*night|3rd[ _.-]*night')] if re.search(pat,x,re.I)}
    sc=set(int(v) for v in re.findall(r'(?:expert|scorer|rater)[ _.-]*([123])(?:\D|$)',x,re.I))
    return (pid,next(iter(ns)),next(iter(sc))) if len(ns)==len(sc)==1 else None

def geometry(keys):
    p=sorted({x[0] for x in keys});nights=sorted({(x[0],x[1]) for x in keys});sc=sorted({x[2] for x in keys});counts={k:len({n for q,n in nights if q==k}) for k in p};complete=bool(keys) and len(keys)==len(nights)*len(sc)
    return {'N':len(p),'NIGHTS':len(nights),'SCORERS':len(sc),'nights_per_person':counts,'all_scorers_per_night':complete}

def acquire_books(raw,base,inv):
    by={x['path']:x for x in inv['files']};need(set(BOOKS+[README]+ZIPS)<=set(by),'OSF_EXPECTED_FILES_MISSING');rec=[]
    q=s.safe(raw,README);need(q.is_file() and sha(q)==README_SHA,'S5_README_HASH_MISMATCH')
    rec.append({'path':README,'size':q.stat().st_size,'sha256':sha(q),'source':'S5_REUSE'})
    for i,rel in enumerate(BOOKS,1):
        x=by[rel];q=s.safe(raw,rel);need(isinstance(x['size'],int) and 0<x['size']<=CAP,'WORKBOOK_CAP');need(x['download'],'WORKBOOK_DOWNLOAD_LINK_MISSING')
        if q.exists():b=q.read_bytes()
        else:b=s.get(x['download'],x['size'])
        need(len(b)==x['size'],'WORKBOOK_SIZE_MISMATCH');need(b.startswith(b'PK\x03\x04'),'WORKBOOK_NOT_XLSX')
        for alg,h in x['hashes'].items():
            if alg in ('md5','sha1','sha256') and h:need(hashlib.new(alg,b).hexdigest().lower()==h.lower(),'WORKBOOK_REMOTE_HASH_MISMATCH')
        need(any(x['hashes'].get(alg) for alg in ('md5','sha1','sha256')),'WORKBOOK_REMOTE_HASH_MISSING')
        once(q,b);rec.append({'path':rel,'size':len(b),'sha256':sha(q),'source':'OSF','remote_hashes':x['hashes']});log(f'P2_S5A_WORKBOOK={i}/3 {rel}')
    once(raw/'SHA256_MANIFEST_S5A.txt',''.join(f'{x["sha256"]}  {x["path"]}\n' for x in rec).encode());return rec

def verify_books(raw,rec):
    for x in rec:need(sha(s.safe(raw,x['path']))==x['sha256'],'S5A_RAW_CHANGED '+x['path'])
    need((raw/'SHA256_MANIFEST_S5A.txt').read_bytes()==''.join(f'{x["sha256"]}  {x["path"]}\n' for x in rec).encode(),'S5A_MANIFEST_CHANGED')

def inspect_books(raw):
    docs=lines_of((raw/README).read_bytes());res=[];summary=set();epoch=set()
    for i,rel in enumerate(BOOKS,1):
        x,y,z=audit_book(rel,(raw/rel).read_bytes(),docs,i);res.append(x);summary|=y;epoch|=z
    return docs,res,summary,epoch

def inventory_zips(inv,docs,base,request=fetch_range):
    by={x['path']:x for x in inv['files']};out=[];samples=[];stop=None;keys=set();amb=[];sample_keys=set();sample_people=[]
    for rel in ZIPS:
        x=by[rel];pid=PurePosixPath(rel).stem;total=x['size'];need(isinstance(total,int) and total>22 and x['download'],'ZIP_METADATA_INVALID')
        get=lambda lo,hi:request(x['download'],total,lo,hi)
        try:members=central(get,total)
        except RangeStop as e:stop={'archive':rel,'reason':str(e)};break
        candidates=[m for m in members if scoring_candidate(m['name'],docs)]
        out.append({'archive':rel,'size_bytes':total,'members':members,'scoring_candidates':[m['name'] for m in candidates]})
        for m in candidates:
            key=member_key(pid,m['name'])
            if key is None or key in keys:amb.append({'archive':rel,'member':m['name'],'reason':'NIGHT_OR_SCORER_NOT_UNIQUE_FROM_EXPLICIT_NAMES'})
            else:keys.add(key)
        log(f'P2_S5A_CENTRAL_DIRECTORY={len(out)}/20 {pid} members={len(members)} candidates={len(candidates)}')
    # Stop all further Range requests on any non-206 or unsupported directory.
    if not stop:
        chosen=[x for x in out if x['scoring_candidates']][:2]
        sample_people=[PurePosixPath(x['archive']).stem for x in chosen];log('P2_S5A_NOMINATED_SAMPLE_PEOPLE='+','.join(sample_people))
        for rec in chosen:
            x=by[rec['archive']];pid=PurePosixPath(rec['archive']).stem;get=lambda lo,hi:request(x['download'],x['size'],lo,hi)
            for m in rec['members']:
                if m['name'] not in rec['scoring_candidates']:continue
                if not (0<m['compressed_bytes']<=CAP and 0<m['uncompressed_bytes']<=CAP and not m['flags']&1 and m['method'] in (0,8)):
                    samples.append({'archive':rec['archive'],'member':m['name'],'status':'SKIPPED_CAP_OR_METHOD'});continue
                try:v=extract(get,m)
                except (RangeStop,RuntimeError,ValueError,zlib.error,struct.error) as e:stop={'archive':rec['archive'],'member':m['name'],'reason':str(e)};break
                ext=PurePosixPath(m['name']).suffix.casefold();info={'archive':rec['archive'],'member':m['name'],'size_bytes':len(v),'sha256':hashlib.sha256(v).hexdigest(),'status':'FORMAT_SAMPLE_ONLY'}
                try:
                    if ext=='.xlsx':
                        wb=workbook(v);info['sheets']=[{'sheet':n,'rows':len(d),'columns':max((max(z) for z in d.values()),default=0)} for n,d,_,_ in wb]
                        # No cell values from a member workbook until epoch format is established.
                        info['epoch_like']=False
                    else:
                        ll=lines_of(v);nonempty=[t for t in ll if t.strip()];info['line_count']=len(ll)
                        # Samples are format evidence, not TST; do not output dense numeric signal-like rows.
                        cols=[re.split(r'[,;\t ]+',t.strip()) for t in nonempty[:20]]
                        # Require a plausible stage-label column, not merely a narrow numeric file.
                        vals={'W','WAKE','N1','N2','N3','N4','S1','S2','S3','S4','R','REM','NREM','UNSCORED','UNKNOWN','ARTEFACT','ARTIFACT','MOVEMENT','MT','?','NA','N/A'}
                        label_doc=bool(doclines(docs,r'\b(?:W|Wake|N1|N2|N3|REM)\b'))
                        numeric_doc=bool(doclines(docs,r'(?:[0-9]\s*[:=：-]\s*(?:W|Wake|N1|N2|N3|REM)\b|(?:W|Wake|N1|N2|N3|REM)\s*[:=：-]\s*[0-9])'))
                        rows_all=[re.split(r'[,;\t ]+',t.strip()) for t in nonempty[:1000]]
                        widths={len(z) for z in rows_all[1:]}
                        valid_cols=[]
                        if len(widths)==1 and 0<next(iter(widths))<=8:
                            for j in range(next(iter(widths))):
                                vv=[z[j].strip('\"').upper() for z in rows_all[1:]]
                                if (label_doc and all(v in vals for v in vv)) or (numeric_doc and all(re.fullmatch(r'-?[0-9](?:\.0)?',v) for v in vv)):valid_cols.append(j+1)
                        info['stage_label_column_candidates_1based']=valid_cols
                        info['epoch_like']=len(nonempty)>=100 and bool(valid_cols) and max(map(len,cols))<=8 and all(len(t)<=300 for t in nonempty[:20])
                        if info['epoch_like']:info['first_20_lines']=ll[:20]
                        else:info['status']='FORMAT_UNRESOLVED_NO_VALUES_EXPORTED'
                    if info['epoch_like']:
                        k=member_key(pid,m['name']);
                        if k:sample_keys.add(k)
                except (ValueError,RuntimeError,zipfile.BadZipFile,ET.ParseError,UnicodeError) as e:info['status']='FORMAT_UNRESOLVED';info['detail']=str(e);info['epoch_like']=False
                samples.append(info)
            if stop:break
    return {'directories':out,'stop':stop,'nominated_people':sample_people,'samples':samples,'ambiguous_members':amb},keys,sample_keys

def conclusion(docs,books,summary,epoch,zipaudit,keys,samplekeys):
    # Explicit evidence for duration, label mapping, and epoch records. No mapping of stage values.
    epoch_evidence=doclines(docs,r'(?:30\s*[- ]?\s*(?:s\b|sec(?:ond)?s?\b)|epoch\s*(?:length|duration))')
    label_evidence=doclines(docs,r'hypnogram|sleep\s*stag(?:e|ing)|scor(?:e|ing)|labels?|expert')
    night_evidence=doclines(docs,r'night|day|session|recording');g=geometry(keys);sg=geometry(summary);eg=geometry(epoch)
    # Two samples must cover every scorer and every identified night of each nominated person.
    nominees=set(zipaudit.get('nominated_people',[]));samples_complete=bool(nominees) and samplekeys=={k for k in keys if k[0] in nominees}
    # Coverage requires all 20 participants, complete three-scorer coverage for every night,
    # two observed nights minimum per participant, and no duplicate/ambiguous scoring members.
    # A is format accessibility, not eligibility or verification of unsampled member content.
    a_ok=(not zipaudit.get('stop') and len(zipaudit.get('directories',[]))==20 and g['N']==20 and g['SCORERS']==3 and g['all_scorers_per_night'] and min(g['nights_per_person'].values(),default=0)>=2 and not zipaudit.get('ambiguous_members') and len(nominees)==2 and samples_complete and bool(epoch_evidence) and bool(label_evidence) and bool(night_evidence))
    direct_ok=bool(epoch) and eg['N']==20 and min(eg['nights_per_person'].values(),default=0)>=2 and eg['SCORERS']==3 and eg['all_scorers_per_night'] and bool(epoch_evidence) and bool(label_evidence) and all(any(sh['row_kind']=='EPOCH_CANDIDATE' for sh in bk['sheets']) for bk in books)
    if a_ok or direct_ok:
        option='A';geom=eg if direct_ok else g;why='EPOCH_LABEL_ACCESSIBLE_FROM_WORKBOOK_STRUCTURE' if direct_ok else 'SEPARATE_EPOCH_CANDIDATES_ALL_ARCHIVES_WITH_TWO_PERSON_FORMAT_SAMPLES';cannot=['S3 eligibility not evaluated in audit. Full native epoch span, 30 s continuity and >=80% valid labels require all scoring members and documented label/missing mapping.']
    elif sg['N'] and sg['SCORERS']==3 and sg['all_scorers_per_night']:
        option='B';geom=sg;why='DOCUMENTED_PER_NIGHT_SUMMARY_TST_OR_STAGE_MINUTES_ONLY';cannot=ELIG+['Cannot verify 30 s native grid, missing epochs or unscored-label mapping from summary values alone.']
    else:
        option='C';geom={'N':'NA','NIGHTS':'NA','SCORERS':'NA','nights_per_person':{},'all_scorers_per_night':False};why='UESTC_CLOSED_NOT_RUN_DATA_FORMAT_LIMITATION';cannot=ELIG
    return {'option':option,**geom,'reason':why,'eligibility_not_assessed_or_not_applicable':cannot,'epoch_duration_evidence':epoch_evidence,'label_evidence':label_evidence,'night_evidence':night_evidence,'summary_geometry_candidate':sg,'epoch_workbook_geometry_candidate':eg,'archive_candidate_geometry':g,'samples_cover_nominated_people':samples_complete,'no_statistics':True,'TST_computed':False,'signals_downloaded':False,'full_archives_downloaded':False,'caveat':'Only documented structures and file coverage are audited; unsampled member contents and eligibility are not verified.'}

def snapshot(project):
    # Include S5 handoff and all prior accepted outputs, exclude only new audit subdirectory.
    out=project/'outputs/P2';old={p:sha(p) for p in sorted(out.rglob('*')) if p.is_file() and p.relative_to(out).parts[:2]!=('UESTC','S5A')};old.update(s.pre.accepted_c(project));old.update({p:sha(p) for p in (project/'plan').glob('P2*.md')});return old

def main(project):
    before=None;old={};rec=[];raw=project.parent/'Shared_Data/raw/UESTC_gx36m';rc=40;final={};reason='TECHNICAL_FAILURE'
    try:
        synthetic();before=a.preflight(project);old=snapshot(project);s.r.check_plan_v11(project);s.a.plan_check(project)
        src=project/'outputs/P2/UESTC';mf=r.read(src/'r3_t7_manifest.json');need(mf['byte_identical'] is True and len(mf['files'])==5 and all(sha(s.safe(src,k))==v for k,v in mf['files'].items()),'S5_HANDOFF_MANIFEST_CHANGED')
        oldbundle=project/'.p2_s5_staging/acquisition.json';prev=r.read(oldbundle);need(prev['reason']=='SCORING_NOT_SEPARATELY_AVAILABLE','S5_HANDOFF_REASON_MISMATCH');s.verify(raw,prev['records'])
        inv=prev['inventory'];need(inv['node']['id']=='gx36m' and inv['node']['attributes']['public'] is True and inv['license']['attributes']['name']=='CC0 1.0 Universal','S5_LICENSE_GATE');need(len(inv['files'])==27,'S5_INVENTORY_COUNT_CHANGED')
        base=project/'.p2_s5a_staging';base.mkdir(parents=True,exist_ok=True);rec=acquire_books(raw,base,inv);verify_books(raw,rec)
        docs,books,summary,epoch=inspect_books(raw);log('P2_S5A_WORKBOOK_SUMMARY_KEYS='+str(len(summary)));log('P2_S5A_WORKBOOK_EPOCH_KEYS='+str(len(epoch)))
        # Reuse an exact audit checkpoint on restart. Bind to workbook hashes, remote inventory and package code.
        key=r.token(rec,inv,r.inventory(HERE));checkpoint=base/(key+'.json')
        if checkpoint.exists():
            bundle=r.read(checkpoint);need(bundle['payload_sha256']==r.token(bundle['data']),'S5A_CHECKPOINT_HASH_MISMATCH');data=bundle['data'];za=data['zip'];keys={tuple(x) for x in data['keys']};samplekeys={tuple(x) for x in data['samplekeys']};log('P2_S5A_RANGE_CHECKPOINT_REUSED=YES')
        else:
            if epoch and geometry(epoch)['all_scorers_per_night'] and geometry(epoch)['N']==20:za={'directories':[],'stop':None,'nominated_people':[],'samples':[],'ambiguous_members':[],'step2':'SKIPPED_EPOCH_CANDIDATE_IN_WORKBOOK'};keys=set();samplekeys=set()
            else:za,keys,samplekeys=inventory_zips(inv,docs,base)
            data={'zip':za,'keys':sorted(keys),'samplekeys':sorted(samplekeys)};put(checkpoint,{'data':data,'payload_sha256':r.token(data)})
        final=conclusion(docs,books,summary,epoch,za,keys,samplekeys)
        if za.get('stop'):log('P2_S5A_RANGE_STOP='+json.dumps(za['stop'],ensure_ascii=False,sort_keys=True))
        dest=src/'S5A';files={'workbook_audit.json':books,'zip_directory_audit.json':za,'audit_conclusion.json':final,'input_manifest.json':rec,'readme_evidence.json':{'file':README,'sha256':README_SHA,'lines':[{'line':i,'quote':v} for i,v in enumerate(docs,1)]}}
        need(a.protected(project)==before and snapshot(project)==old,'PROTECTED_PREPUBLICATION_CHANGED');verify_books(raw,rec);s.verify(raw,prev['records'])
        for name,v in files.items():put(dest/name,v)
        manifest=r.inventory(dest);manifest.pop('audit_manifest.json',None);need(set(manifest)==set(files),'S5A_UNEXPECTED_OUTPUT_FILES');put(dest/'audit_manifest.json',{'files':manifest,'analysis':'AUDIT_ONLY','statistics':'NONE'})
        log('P2_S5A_AUDIT_OUTPUT='+str(dest));log('P2_S5A_ELIGIBILITY='+json.dumps(final['eligibility_not_assessed_or_not_applicable'],ensure_ascii=False));rc=0
    except Exception as e:traceback.print_exc();reason=str(e)
    finally:
        if before is not None:
            try:
                need(a.protected(project)==before and snapshot(project)==old,'PROTECTED_POST_CHANGED');
                if rec:verify_books(raw,rec)
                log('P2_PROTECTED_POST=PASS files=2233');log('P2_PRIOR_ACCEPTED_UNCHANGED=YES')
            except Exception:traceback.print_exc();rc=40;reason='POST_VERIFY_FAILED'
        log('SIGNALS_DOWNLOADED=NONE');log('FULL_ARCHIVES_DOWNLOADED=NONE');log('STATISTICS_COMPUTED=NONE');log('EXIT_CODE='+str(rc))
        if rc==0:log(f'P2_S5A=PASS OPTION={final["option"]} N={final["N"]} NIGHTS={final["NIGHTS"]} SCORERS={final["SCORERS"]}')
        else:log('P2_S5A=FAIL REASON='+reason)
    return rc

def synthetic():
    # A regular archive with signal member and separately named score. Confirm only directory
    # and selected member offsets are accessed. No real signal content is used here.
    f=io.BytesIO()
    with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as z:
        z.writestr('SLP001/night1/PSG.edf',b'synthetic-signal-placeholder'*200)
        z.writestr('SLP001/night1/Expert1_scoring.txt',b'W\nN2\n'*200)
    b=f.getvalue();calls=[]
    def get(lo,hi):calls.append((lo,hi));return b[lo:hi+1]
    mm=central(get,len(b));need(len(mm)==2 and len(calls)==2,'CENTRAL_TEST');docs=['30 second epochs, scoring by expert, first night and second night.']
    cand=[x for x in mm if scoring_candidate(x['name'],docs)];need(len(cand)==1,'SCORING_CANDIDATE_TEST');need(member_key('SLP001',cand[0]['name'])==('SLP001',1,1),'KEY_TEST');need(extract(get,cand[0])==b'W\nN2\n'*200,'RANGE_EXTRACT_TEST');need(all(x[0]>=cand[0]['offset'] for x in calls[2:]),'SIGNAL_TOUCHED_TEST')
    class Bad:
        status=200
        def __enter__(self):return self
        def __exit__(self,*a):pass
        def read(self,*a):raise AssertionError('HTTP200_BODY_READ')
    try:fetch_range('https://osf.io/example/',100,90,99,lambda *a,**kw:Bad())
    except RangeStop as e:need(str(e)=='HTTP_200_NOT_206','HTTP200_GATE')
    else:raise AssertionError('HTTP200_NOT_STOPPED')
    # Build minimal OOXML without requiring openpyxl on the operator's PC.
    f=io.BytesIO();ns=NS['m'];rel='http://schemas.openxmlformats.org/package/2006/relationships'
    with zipfile.ZipFile(f,'w') as z:
        z.writestr('xl/workbook.xml',f'<workbook xmlns="{ns}" xmlns:r="{RNS[1:-1]}"><sheets><sheet name="Data" sheetId="1" r:id="rId1"/></sheets></workbook>');z.writestr('xl/_rels/workbook.xml.rels',f'<Relationships xmlns="{rel}"><Relationship Id="rId1" Target="worksheets/sheet1.xml"/></Relationships>')
        def c(addr,x):return f'<c r="{addr}" t="inlineStr"><is><t>{x}</t></is></c>'
        row1=c('A1','Subject')+c('B1','Night')+c('C1','Total sleep time (min)');row2=c('A2','SLP001')+c('B2','Night 1')+'<c r="C2"><v>987654321</v></c>';row3=c('A3','SLP001')+c('B3','Night 2')+'<c r="C3"><v>987654321</v></c>'
        z.writestr('xl/worksheets/sheet1.xml',f'<worksheet xmlns="{ns}"><sheetData><row r="1">{row1}</row><row r="2">{row2}</row><row r="3">{row3}</row></sheetData></worksheet>')
    x,y,z=audit_book('synthetic.xlsx',f.getvalue(),docs,1);need(y=={('SLP001',1,1),('SLP001',2,1)} and not z and '987654321' not in json.dumps(x),'XLSX_SUMMARY_NO_VALUES_TEST')
    g=conclusion(docs,[x],{(p,n,s) for p,n,_ in y for s in (1,2,3)},set(),{},set(),set());need(g['option']=='B' and g['N']==1 and g['NIGHTS']==2,'B_CONCLUSION_TEST')
    need(conclusion(docs,[x],set(),set(),{},set(),set())['option']=='C','C_CONCLUSION_TEST')
    # Full synthetic 20-archive directory coverage; only two people may be sampled.
    fake={};inv={'files':[]};calls=[]
    for i,rel in enumerate(ZIPS,1):
        f=io.BytesIO();pid=f'SLP{i:03d}'
        with zipfile.ZipFile(f,'w',compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(f'{pid}/PSG.edf',b'synthetic signal placeholder'*200)
            for n in (1,2):
                for sc in (1,2,3):zf.writestr(f'{pid}/Night{n}/Expert{sc}_scoring.txt',b'W\nN2\n'*200)
        fake[rel]=f.getvalue();inv['files'].append({'path':rel,'size':len(fake[rel]),'download':rel})
    def request(url,total,lo,hi):calls.append((url,lo,hi));return fake[url][lo:hi+1]
    d=['30 second epochs, first night and second night. Scoring by Expert1, Expert2 and Expert3. Labels W Wake, N2.']
    za,kk,ss=inventory_zips(inv,d,None,request);need(len(za['directories'])==20 and len(za['samples'])==12 and len(kk)==120 and len(ss)==12,'A_COVERAGE_TEST')
    need(za['nominated_people']==['SLP001','SLP002'] and all(sum(x[0]==rel for x in calls)==2 for rel in ZIPS[2:]),'TWO_PEOPLE_ONLY_TEST')
    need(conclusion(d,[],set(),set(),za,kk,ss)['option']=='A','A_CONCLUSION_TEST')
    def fail_request(url,total,lo,hi):raise RangeStop('HTTP_200_NOT_206')
    za,kk,ss=inventory_zips(inv,d,None,fail_request);need(za['stop']['reason']=='HTTP_200_NOT_206' and not za['directories'] and not za['samples'],'STOP_ALL_TEST')
    log('P2_S5A_SYNTHETIC=PASS CENTRAL_DIRECTORY_ONLY HTTP200_NO_BODY SCORING_ONLY_CRC XLSX_NO_TST_VALUES A_B_C_GATE TWO_PEOPLE_ONLY')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:synthetic();sys.exit(0)
    sys.exit(main(args.project.resolve()))
