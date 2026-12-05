"""Read-only evidence collection. No statistics/model imports. Only S3 listing and metadata GET."""
import argparse,csv,datetime as dt,hashlib,io,json,math,os,re,sys,tempfile,traceback,urllib.request,urllib.parse,xml.etree.ElementTree as ET
from pathlib import Path,PurePosixPath
HERE=Path(__file__).resolve().parent
BASE='https://s3.amazonaws.com/openneuro.org/'
PREFIX='ds005185/'
PROTO='5d263d3fa9155acd728836eb2b8226e129b6785faee95a2c8f52c440d6ba9dc1'
ORDER='P2-S6_R2_NO_UPSTREAM_SCORER'
R1='PRESPECIFIED_R1';R3='PRESPECIFIED_R3';A8='PRESPECIFIED_SECONDARY_A8';SEN='SENSITIVITY';POST='EXPLORATORY_POSTHOC';PRE='EXPLORATORY_PRESPECIFIED_BEFORE_OUTCOME'
def need(b,m):
 if not b: raise RuntimeError(m)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(1048576),b''):h.update(x)
 return h.hexdigest()
def jb(x):return (json.dumps(x,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def csvread(p):
 with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def cb(rows,fields=None):
 f=io.StringIO(newline='');w=csv.DictWriter(f,fieldnames=fields or sorted({k for r in rows for k in r}),lineterminator='\n');w.writeheader();w.writerows(rows);return f.getvalue().encode('utf8')
def once(p,b):
 p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists():need(p.is_file() and not p.is_symlink() and p.read_bytes()==b,'WRITE_ONCE_CONFLICT '+str(p));return
 with tempfile.NamedTemporaryFile(dir=p.parent,delete=False) as f: tmp=Path(f.name);f.write(b);f.flush();os.fsync(f.fileno())
 try:
  try:os.link(tmp,p)
  except FileExistsError:need(p.read_bytes()==b,'WRITE_ONCE_CONFLICT '+str(p))
 finally:tmp.unlink()
def safe(root,rel):
 q=PurePosixPath(rel);need(not q.is_absolute() and '..' not in q.parts and '\\' not in rel and ':' not in rel,'UNSAFE_PATH '+rel);p=root/rel;need(p.is_file() and not p.is_symlink() and p.resolve().is_relative_to(root.resolve()),'MISSING_SOURCE '+str(p));return p
def log(x):print(x,flush=True)
def protected(p):
 paths=[]
 for d in ('outputs/T02','outputs/T03','outputs/T03B'):
  need((p/d).is_dir(),'MISSING '+d);paths.extend(x for x in (p/d).rglob('*') if x.is_file() or x.is_symlink())
 paths.extend(x for x in (p/'configs').glob('*') if x.is_file() and x.name!='t03c_config.json');paths.append(p/'plan/PROTOCOL_A02_v1.3.md')
 need(all(x.is_file() and not x.is_symlink() for x in paths),'PROTECTED_PATH_INVALID');return {x.relative_to(p).as_posix():sha(x) for x in sorted(set(paths))}
def preflight(p):
 need(p.name=='NCHU_5090_A02' and p==Path.cwd().resolve(),'WORKSPACE_MISMATCH');need(sha(p/'plan/PROTOCOL_A02_v1.3.md')==PROTO,'PROTOCOL_HASH_MISMATCH');a=protected(p);refs=sorted((p/'logs').glob('NCHU_5090_A02-T03CA1_HF1_protected_*.json'));need(len(a)==2233 and refs and all(read(x)==a for x in refs),'PROTECTED_HISTORICAL_HASH_MISMATCH');return a

def get(url,cap):
 req=urllib.request.Request(url,headers={'User-Agent':'A02-P2-S6/1.0','Accept-Encoding':'identity'})
 with urllib.request.urlopen(req,timeout=90) as r:
  need(r.status==200,'HTTP_NOT_200');n=r.headers.get('Content-Length');need(n is None or int(n)<=cap,'METADATA_CAP');data=r.read(cap+1);need(len(data)<=cap,'METADATA_CAP');return data

def listing(fetch=get):
 records=[];tokens=set();token=None
 while True:
  query={'list-type':'2','prefix':PREFIX,'max-keys':'1000'}
  if token:query['continuation-token']=token
  root=ET.fromstring(fetch(BASE+'?'+urllib.parse.urlencode(query),16*1024*1024));ns={'s':'http://s3.amazonaws.com/doc/2006-03-01/'}
  need(root.tag.endswith('ListBucketResult'),'NOT_S3_LIST');
  for x in root.findall('s:Contents',ns):
   key=x.findtext('s:Key',namespaces=ns);size=x.findtext('s:Size',namespaces=ns);etag=x.findtext('s:ETag',namespaces=ns);need(key and key.startswith(PREFIX) and size is not None and etag,'S3_RECORD_INVALID');records.append({'key':key,'size':int(size),'etag':etag})
  if root.findtext('s:IsTruncated',namespaces=ns)=='false':break
  token=root.findtext('s:NextContinuationToken',namespaces=ns);need(token and token not in tokens,'S3_PAGINATION_INVALID');tokens.add(token)
 need(records and len({x['key'] for x in records})==len(records),'S3_LIST_EMPTY_OR_DUPLICATE');return sorted(records,key=lambda x:x['key'])

def candidates(records):
 out=[]
 for x in records:
  rel=x['key'][len(PREFIX):];s=rel.lower();name=PurePosixPath(s).name
  if not name:continue
  # Code/weights or archive shipped with dataset, regardless of location.
  if re.search(r'(^|/)(code|scripts?|models?|weights?)(/|$)',s) or re.search(r'\.(py|m|ipynb|r|sh|pt|pth|ckpt|h5|hdf5|onnx|pkl|joblib|mat|npz|zip|tar|tgz|7z|rar)(\.gz)?$',s) or 'seqsleepnet' in s:
   out.append({**x,'reason':'SHIPPED_CODE_MODEL_OR_ARCHIVE_CANDIDATE'});continue
  islabel=bool(re.search(r'(events|hypnogram|stag(e|ing)|scor(e|ing)|prediction|labels?)',name)) and not name.endswith('.json')
  if islabel and (re.search(r'(ear[-_]?eeg|acq-ear|automatic|auto[-_]|predic|algorithm|seqsleepnet|derivatives/)',s) or not re.search(r'(acq-scoring|acq-psg|acq-acti|task-sleep_events)',s)):
   out.append({**x,'reason':'AUTOMATIC_OR_UNRESOLVED_LABEL_CANDIDATE'})
 return out

def check_r2(dest,fetch=get):
 records=listing(fetch);once(dest/'r2_s3_inventory.csv',cb(records,['key','size','etag']));digest=sha(dest/'r2_s3_inventory.csv');once(dest/'r2_s3_inventory.sha256',(digest+'  r2_s3_inventory.csv\n').encode());log('P2_S6_R2_LIST='+str(len(records)))
 cand=candidates(records);meta=[];quotes=[];errors=[];readmes=[]
 for x in records:
  rel=x['key'][len(PREFIX):];name=PurePosixPath(rel).name.lower()
  if not (name.endswith('.json') or name in ('readme','readme.md','readme.txt','readme.rst')):continue
  # JSON sidecars only; no JSON files whose names designate actual label data.
  if name.endswith('.json') and re.search(r'(predictions?|hypnogram|labels?)\.json$',name):
   cand.append({**x,'reason':'POSSIBLE_JSON_LABEL_CONTENT_NOT_READ'});continue
  try:
   need(x['size']<=8*1024*1024,'METADATA_TOO_LARGE');b=fetch(BASE+urllib.parse.quote(x['key'],safe='/'),8*1024*1024);need(len(b)==x['size'],'METADATA_SIZE_CHANGED')
   if re.fullmatch(r'"?[0-9a-fA-F]{32}"?',x['etag']):need(hashlib.md5(b).hexdigest()==x['etag'].strip('"').lower(),'METADATA_ETAG_MISMATCH')
   text=b.decode('utf-8-sig');meta.append({'key':x['key'],'sha256':hashlib.sha256(b).hexdigest(),'size':len(b)})
   if name.startswith('readme'):readmes.append(x['key'])
   for i,line in enumerate(text.splitlines(),1):
    if re.search(r'ear.?eeg|seqsleepnet|scor|hypnogram|stag(e|ing)|automatic|code|weight|derivative',line,re.I):quotes.append({'key':x['key'],'line':i,'quote':line})
   # Metadata can identify automatic staging even with otherwise generic filenames.
   if name.endswith('.json') and ('events' in name or 'scoring' in name) and re.search(r'\b(automatic(?:ally)?|algorithmic|predicted|model.generated)\b.{0,100}\b(stag|scor)|\b(stag|scor)\w*\b.{0,100}\b(automatic(?:ally)?|algorithmic|predicted|model.generated)\b',text,re.I|re.S) and re.search(r'ear.?eeg|seqsleepnet',text,re.I):cand.append({**x,'reason':'SIDECAR_AUTOMATIC_EAR_STAGING_EVIDENCE'})
  except Exception as e:errors.append({'key':x['key'],'error':str(e)})
 if not readmes:errors.append({'key':'README','error':'README_NOT_READ'})
 # Explicit README mentions of provided code/staging require review even if paths are unclear.
 for q in quotes:
  if PurePosixPath(q['key']).name.lower().startswith('readme') and re.search(r'\b(provided|included|available|released|contains|distributed|supplied|shipped)\b',q['quote'],re.I) and re.search(r'(seqsleepnet|automatic.{0,35}(stag|scor)|ear.?eeg.{0,35}(stag|scor)|scor.{0,20}(code|weight))',q['quote'],re.I):
   cand.append({'key':q['key'],'size':next(x['size'] for x in records if x['key']==q['key']),'reason':'README_UPSTREAM_CANDIDATE','line':q['line'],'quote':q['quote']})
 status='HANDOFF_UPSTREAM_CANDIDATE' if cand else ('HANDOFF_METADATA_UNRESOLVED' if errors else 'NOT_RUN_NO_UPSTREAM_SCORER')
 result={'R2':status,'inventory_sha256':digest,'objects':len(records),'metadata':meta,'quotes':quotes,'candidates':cand,'metadata_errors':errors,'signal_or_label_contents_downloaded':False}
 once(dest/'r2_audit.json',jb(result));return result

def append_r2(p,report):
 f=p/'logs/DEVIATION_LOG.md';raw=f.read_bytes();detail='R2=NOT_RUN_NO_UPSTREAM_SCORER; full ds005185 S3 inventory SHA-256 '+report['inventory_sha256']+'; no shipped automatic ear-EEG staging or scorer found; no signal or label content read; R4=NOT_RUN_DIRECTOR_DECISION (after R1/R3)'
 existing=[s for s in raw.decode('utf-8-sig').splitlines() if ORDER in s]
 if existing:need(len(existing)==1 and detail in existing[0],'R2_DEVIATION_CONFLICT')
 else:
  line=f'| {dt.datetime.now(dt.timezone.utc).date()} | {ORDER} | {detail} | Director P2-S6 | After R1/R3; R2 prespecified availability gate | Director | CORRECTION |\n'
  with f.open('ab') as w:w.write((b'' if raw.endswith(b'\n') else b'\n')+line.encode());w.flush();os.fsync(w.fileno())
 return f

def history(p):
 f=p/'logs/DEVIATION_LOG.md';res=[]
 for i,line in enumerate(f.read_text(encoding='utf-8-sig').splitlines(),1):
  if not line.startswith('|') or not re.search(r'\bP2(?:[-_ ]|\b)',line,re.I):continue
  cells=[x.strip() for x in line.strip().strip('|').split('|')]
  # Keep original rows and ordering; distinguish class from timing without inventing absent chronology.
  if len(cells)<7 or not re.match(r'\d{4}-\d{2}-\d{2}',cells[0]):continue
  # Older T03 rows merely mention 'before P2'; not a P2 work item.
  if not re.search(r'\bP2(?:[-_ ]|\b)',cells[1],re.I) and not re.search(r'P2_REPLICATION|P2_ADDENDUM',line):continue
  cls=cells[-1];timing='NOT_REPORTED'
  if 'POST_OUTCOME' in cls:timing='AFTER_OUTCOME'
  elif 'PRE_OUTCOME' in cls:timing='BEFORE_OUTCOME'
  elif re.search(r'after R1|after outcome|post.outcome|sau R1|sau outcome',line,re.I):timing='AFTER_OUTCOME'
  elif re.search(r'before outcome|pre.outcome|no outcomes|trước outcome|before re.audit',line,re.I):timing='BEFORE_OUTCOME'
  res.append({'date':cells[0],'task':cells[1],'class':cls,'before_after_outcome':timing,'original_timing':cells[-3],'source_line':i,'source_sha256':sha(f),'source_row':line})
 return sorted(res,key=lambda x:(x['date'],x['source_line']))

STAGES=[('S2A','EESM19/R1','r1_t7_manifest.json',17),('S2B','EESM19/R1B','r1b_t7_manifest.json',18),('S3','EESM19/R3','r3_t7_manifest.json',11),('S4','EESM23','r3_t7_manifest.json',6),('S5','UESTC','r3_t7_manifest.json',5),('S5B','UESTC/R3','r3_t7_manifest.json',5),('S5B-HF1','UESTC/R3/HF1','r3_t7_manifest.json',7),('S5B-HF3','UESTC/R3/HF3','r3_t7_manifest.json',21)]
class Evidence:
 def __init__(self,p):self.p=p;self.rows=[];self.missing=[];self.hashes={};self.verified={};self.docs={};self.mismatch=[]
 def rel(self,f):return f.relative_to(self.p).as_posix()
 def get(self,rel):
  if rel not in self.docs:
   f=safe(self.p,rel);self.hashes[rel]=sha(f);self.docs[rel]=read(f) if f.suffix=='.json' else csvread(f)
  return self.docs[rel]
 def t7(self):
  res={}
  for stage,root,name,n in STAGES:
   rel='outputs/P2/'+root+'/'+name
   try:
    d=self.get(rel);need(d['byte_identical'] is True and d['seeds']==[1,12345] and len(d['files'])==n,'T7_HEADER_MISMATCH');bad=[]
    for k,h in d['files'].items():
     q='outputs/P2/'+root+'/'+k
     try:actual=sha(safe(self.p,q))
     except Exception as e:bad.append({'file':q,'error':str(e)});continue
     if actual!=h:bad.append({'file':q,'expected':h,'actual':actual})
     else:self.verified[q]=h
    res[stage]={'status':'PASS' if not bad else 'FAIL','verified':n-len(bad),'expected':n,'manifest':rel,'sha256':self.hashes[rel],'mismatches':bad}
    if bad:self.mismatch.extend(bad)
   except Exception as e:res[stage]={'status':'MISSING_OR_UNVERIFIED','reason':str(e)};self.missing.append(rel)
  res['S1-S1D']={'status':'NOT_APPLICABLE_NO_T7_STATISTICS'};res['S5B-HF2']={'status':'NOT_RUN_GATE_HANDOFF'}
  for rel,h in {'outputs/P2/eesm19_audit_v4.csv':'73448dab42b6840fdebbc2facba9300f4c2001cec9a0d1f15c29bedc1a7f6f9b','outputs/P2/eesm19_audit_v4.json':'6a7d6b4cedb02ecb98a67abac35b94df81d681417cff6e9ccc9a111d51d11879','outputs/P2/EESM19/r1_cohort.csv':'d3cbb96e3c9a7708801e6e6e9450f35c8c38cc11423caffc2608c214ab77fa27'}.items():
   try:
    actual=sha(safe(self.p,rel));need(actual==h,'S1D_HASH_MISMATCH');self.verified[rel]=h;res['S1-S1D'].setdefault('verified_hashes',{})[rel]=h
   except Exception as ex:self.missing.append(rel+': '+str(ex))
  try:
   root='outputs/P2/UESTC/S5A/';f=root+'audit_manifest.json';d=self.get(f);need(d['analysis']=='AUDIT_ONLY' and d['statistics']=='NONE','S5A_MANIFEST_SCHEMA');bad=[]
   for k,h in d['files'].items():
    if sha(safe(self.p,root+k))!=h:bad.append(root+k)
    else:self.verified[root+k]=h
   res['S5A']={'status':'AUDIT_ONLY_NO_T7','manifest_verified':not bad,'files':len(d['files']),'manifest_sha256':self.hashes[f]};self.mismatch.extend({'source':x,'error':'S5A_HASH_MISMATCH'} for x in bad)
  except Exception as ex:res['S5A']={'status':'MISSING_OR_UNVERIFIED','reason':str(ex)};self.missing.append('S5A audit manifest: '+str(ex))
  return res
 def add(self,rel,path,analysis,dataset,label,metric,N='',nights='',gate='',ci=None,note=''):
  d=self.get(rel)
  def at(ptr):
   z=d
   for k in ptr:z=z[k]
   return z
  v=at(path);lo=hi='';loc=''
  if ci:lo,hi=(at(x) for x in ci);loc=json.dumps(ci,ensure_ascii=False)
  def val(x):return '' if x is None else str(x)
  self.rows.append({'analysis':analysis,'dataset':dataset,'N':val(N),'nights':val(nights),'metric':metric,'value':val(v),'CI_lower':val(lo),'CI_upper':val(hi),'label':label,'gate_status':gate,'source_file':rel,'source_SHA256':self.hashes[rel],'source_locator':json.dumps(path,ensure_ascii=False),'CI_locators':loc,'note':note,'source_hash_status':'VERIFIED_ACCEPTED_MANIFEST' if self.verified.get(rel)==self.hashes[rel] else 'CURRENT_SHA_ONLY_NO_ACCEPTED_HASH'})
 def obj(self,rel,path,analysis,dataset,label,N='',nights='',gate='',fields=None,skip=(),note=''):
  d=self.get(rel)
  for k in path:d=d[k]
  for k,v in sorted(d.items()):
   if k in skip or (fields is not None and k not in fields):continue
   if isinstance(v,bool) or not (isinstance(v,(int,float)) or v is None):continue
   if k.endswith(('ci95','CI95','_low','_high','_lower','_upper','_ci_low','_ci_high')):continue
   # endpoints for LoA lower/upper are scalar metrics, not CI bounds.
   ci=None
   for b in [k+'_ci95',k+'_CI95',k.replace('_min2','').replace('_min','')+'_ci95',k.replace('_min','')+'_CI95']:
    if isinstance(d.get(b),list) and len(d[b])==2:ci=[path+[b,0],path+[b,1]];break
   self.add(rel,path+[k],analysis,dataset,label,k,N,nights,gate,ci,note)
 def endpoints(self,rel,path,analysis,dataset,label,N,nights,gate=''):
  a=self.get(rel)
  for x in path:a=a[x]
  for i,d in enumerate(a):self.add(rel,path+[i,'value_min'],analysis,dataset,label,d['endpoint'],d.get('n_participants',N),nights,gate,[path+[i,'ci_lower_min'],path+[i,'ci_upper_min']])
 def point(self,rel,path,analysis,dataset,label):
  d=self.get(rel)
  for k in path:d=d[k]
  self.obj(rel,path,analysis,dataset,label,d['n_participants'],d['n_nights'],'PASS',skip=('n_participants','n_nights','n_participants_all_valid','n_nights_all_valid'))
 def agreement(self,rel,path,analysis,dataset,gate):
  d=self.get(rel)
  for k in path:d=d[k]
  n=d.get('n_paired_participants','');m=d.get('n_paired_nights','')
  for k,v in sorted(d.items()):
   if not isinstance(v,(float,int)) or isinstance(v,bool) or k in ('n_paired_participants','n_paired_nights'):continue
   if gate=='FAIL' and k.startswith('ICC_'):continue
   model=k.startswith(('LoA_','within_','between_','ICC_'));g=gate if model else 'MODEL_FREE';ci=None
   for c in (k+'_ci95',k.replace('_min2','').replace('_min','')+'_ci95'):
    if isinstance(d.get(c),list) and len(d[c])==2:ci=[path+[c,0],path+[c,1]];break
   self.add(rel,path+[k],analysis,dataset,SEN,k,n,m,g,ci,'DESCRIPTIVE_UNADJUSTED_FOR_REPEATS' if k.startswith('descriptive_LoA') else '')
 def verify_rows(self):
  bad=[]
  for r in self.rows:
   try:
    f=safe(self.p,r['source_file']);need(sha(f)==r['source_SHA256'],'SOURCE_HASH_CHANGED');d=read(f) if f.suffix=='.json' else csvread(f)
    def at(path):
     z=d
     for k in path:z=z[k]
     return '' if z is None else str(z)
    need(at(json.loads(r['source_locator']))==r['value'],'VALUE_MISMATCH')
    if r['CI_locators']:
     a,b=json.loads(r['CI_locators']);need(at(a)==r['CI_lower'] and at(b)==r['CI_upper'],'CI_MISMATCH')
   except Exception as e:bad.append({'source':r['source_file'],'metric':r['metric'],'error':str(e)})
  return bad

def collect(e,r2rel):
 p=e.p; r='outputs/P2/EESM19/R1/';b='outputs/P2/EESM19/R1B/';s='outputs/P2/EESM19/R3/';t='outputs/P2/EESM23/';u='outputs/P2/UESTC/R3/HF3/'
 # Fail closed on missing required inputs, but retain all available rows.
 def section(name,fn):
  try:fn()
  except Exception as ex:e.missing.append(name+': '+str(ex))
 def r1():
  d=e.get(r+'r1_summary.json');need(d['R1_REPLICATES']=='NO' and d['N']==19 and d['n_nights']==76,'R1_ACCEPTED_STATUS');e.endpoints(r+'r1_primary.json',['endpoints'],'R1_M1','EESM19',R1,19,76,'NOT_REPLICATED');e.obj(r+'r1_primary.json',['metrics'],'R1_epoch_metrics','EESM19',R1,19,76,'NOT_REPLICATED');e.add(r+'r1_summary.json',['R1_REPLICATES'],'R1_M1','EESM19',R1,'R1_REPLICATES',19,76,'NOT_REPLICATED')
  for k in ('margin_10','margin_15','margin_20','margin_30'):e.add(r+'r1_summary.json',[k],'R1_margin','EESM19',R1,k,19,76,'NOT_REPLICATED')
  v=r+'r1_variance.json';e.obj(v,[],'R1_variance','EESM19',R1,19,76,fields=('error_ICC','bootstrap_valid'));e.obj(v,['point'],'R1_curve_parameters','EESM19',R1,19,76)
  d=e.get(v)
  # CIs for curve point metrics live at top level, so attach them directly to rows.
  for row in e.rows:
   if row['source_file']==v and row['analysis']=='R1_curve_parameters':
    key=row['metric']+'_CI95';a=d.get(key)
    if isinstance(a,list) and len(a)==2:row.update(CI_lower='' if a[0] is None else str(a[0]),CI_upper='' if a[1] is None else str(a[1]),CI_locators=json.dumps([[key,0],[key,1]]))
  for i,k in enumerate(d['point']['ks']):
   for field in ('rmse_watch','rmse_eeg'):
    bounds=d.get(field+'_CI95');ci=[[field+'_CI95',0,i],[field+'_CI95',1,i]] if isinstance(bounds,list) and len(bounds)==2 else None
    e.add(v,['point',field,i],'R1_curve','EESM19',R1,f'{field}_k{k}',19,76,ci=ci)
  # Exact stored variance-component numbers, not optimizer diagnostics.
  for sig in ('error_min','TST_watch_min','TST_EEG_min'):e.obj(v,['fits',sig],'R1_LMM_'+sig,'EESM19',R1,19,76,fields=('variance_person','variance_residual','icc_lmm'))
 section('R1',r1)
 for scorer,shift in [(2,0),(1,-120),(1,-60),(1,60),(1,120)]:
  def sensitivity(scorer=scorer,shift=shift):
   f=r+f'r1_endpoint_s{scorer}_{shift}.json';label=SEN if scorer==2 else PRE;name=f'R1_scorer{scorer}_shift{shift}s';e.endpoints(f,['endpoints'],name,'EESM19',label,19,76);e.obj(f,['metrics'],name+'_epoch_metrics','EESM19',label,19,76)
  section(f'R1_s{scorer}_{shift}',sensitivity)
 section('TRANSFER',lambda:e.add(r+'r1_transfer.json',['status'],'R1_transfer','EESM19',SEN,'status',gate='NOT_RUN'))
 section('A8B',lambda:e.endpoints(r+'bidsleep_m1_pooling.json',['endpoints'],'A8B_M1','BIDSleep',SEN,41,''))
 def a8():
  for name in ('studies','pooled'):
   f=s+f'A8_M1_meta_{name}_corrected.csv';original=b+f'A8_M1_meta_{name}.csv';d=e.get(f);o=e.get(original);need(len(d)==len(o) and all(x['analysis']==A8 and {k:v for k,v in x.items() if k!='analysis'}=={k:v for k,v in y.items() if k!='analysis'} for x,y in zip(d,o)),'A8_LABEL_ONLY_CHECK')
   for i,x in enumerate(d):
    analysis='A8_'+x.get('method',x.get('study',''));ds=x.get('study','BIDSleep + EESM19');N=x.get('n','')
    for k in ('delta3_min','se_min','variance_min2','tau2_min2','Q','I2_percent','k'):
     if k in x:e.add(f,[i,k],analysis,ds,A8,k,N,'',ci=[[i,'ci95_lower_min'],[i,'ci95_upper_min']] if k=='delta3_min' else None,note='Supplement only; no pooled scientific conclusion')
 section('A8',a8)
 for x in ('X1','X2'):
  def explor(x=x):
   f=b+x+'_endpoint.json';e.endpoints(f,['endpoints'],x,'EESM19',POST,19,76);e.obj(f,[],x,'EESM19',POST,19,76,fields=('bias_nightly_min','bias_W3_Ref_min'));d=e.get(f);e.obj(f,['variance'],x+'_variance','EESM19',POST,19,76,d['variance']['ICC_ANOVA_GATE'],fields=('error_ICC',));
   if d['variance']['curve'] is not None:e.obj(f,['variance','curve'],x+'_curve_parameters','EESM19',POST,19,76,d['variance']['ICC_ANOVA_GATE'])
  section(x,explor)
 section('X2_excess',lambda:[e.obj(b+'X2_excess_removed.json',[k],'X2_'+k,'EESM19',POST,19,76) for k in e.get(b+'X2_excess_removed.json') if k!='analysis'])
 def geometry():
  f=b+'bidsleep_window_summary.json';d=e.get(f)
  for group in ('all_nights','primary_eligible_with_valid_dreem'):
   n=d[group]['n_nights'];e.obj(f,[group],'BIDSleep_window_'+group,'BIDSleep',POST,'',n)
   for k in ('raw_recording_outside_dreem_min','window_outside_dreem_min','bounded_recording_outside_dreem_min'):e.obj(f,[group,k],'BIDSleep_window_'+group+'_'+k,'BIDSleep',POST,'',n)
 section('BIDSleep_window',geometry)
 def r3ds(ds,root,points,agreement):
  summary=e.get(root+'r3_summary.json');need(summary['N']>0 and summary['NIGHTS']>0,'R3_COHORT_MISSING')
  for scorer,rel,path in points:e.point(rel,path,'R3_'+scorer,ds,R3 if scorer in ('scorer1','Expert1') else SEN)
  f=root+'r3_eeg_nights_curve.csv'
  for i,x in enumerate(e.get(f)):
   scorer=x['scorer'];lab=R3 if scorer in ('scorer1','Expert1') else SEN;match=[z for z in points if z[0]==scorer];need(len(match)==1,'CURVE_SCORER_UNRESOLVED');d=e.get(match[0][1]);
   for k in match[0][2]:d=d[k]
   e.add(f,[i,'RMSE_E_min'],'R3_'+scorer+'_curve',ds,lab,'RMSE_E_k'+x['k_nights']+'_min',d['n_participants'],d['n_nights'],'PASS',[[i,'ci95_low'],[i,'ci95_high']],note='model_based_extrapolation='+x['model_based_extrapolation'])
  for rel,path,name,gate in agreement:e.agreement(rel,path,name,ds,gate)
 section('R3_EESM19',lambda:r3ds('EESM19',s,[(k,s+'r3_summary.json',[k]) for k in ('scorer1','scorer2')],[(s+'r3_inter_scorer_summary.json',[],'R3_pair12','PASS')]))
 section('R3_EESM23',lambda:r3ds('EESM23',t,[('scorer1',t+'r3_summary.json',['scorer1'])],[]))
 section('R3_EESM23_inter_scorer',lambda:e.add(t+'r3_summary.json',['INTER_SCORER'],'R3_inter_scorer','EESM23',SEN,'status',gate='NOT_AVAILABLE'))
 def uestc():
  d=e.get(u+'r3_summary.json');need(d['status']=='PASS_WITH_EXCEPTION' and d['PAIR_GATES']=={'12':'F','13':'P','23':'F'},'UESTC_GATE_STATUS_CHANGED');ag=[]
  for code,gate in sorted(d['PAIR_GATES'].items()):
   name=f'Expert{code[0]} minus Expert{code[1]}';f=u+'r3_inter_scorer.json';ag.append((f,[name],'R3_pair'+code,'PASS' if gate=='P' else 'FAIL'));e.add(u+'r3_summary.json',['PAIR_GATES',code],'R3_pair'+code,'UESTC',SEN,'model_gate',gate='PASS' if gate=='P' else 'LMM_ANOVA_GATE_FAIL')
  r3ds('UESTC',u,[(k,u+'r3_scorers.json',[k]) for k in ('Expert1','Expert2','Expert3')],ag)
 section('R3_UESTC',uestc)
 def bids():
  f=s+'r3_bidsleep_comparison.csv'
  for i,x in enumerate(e.get(f)):
   e.add(f,[i,'BIDSleep_value'],'R3_BIDSleep_comparison','BIDSleep',SEN,x['metric'],'','','',[[i,'BIDSleep_ci95_low'],[i,'BIDSleep_ci95_high']],note=x['BIDSleep_source']+'; '+x['comparability_note']+(' ; NOT_REPORTED' if not x['BIDSleep_value'] else ''))
  # Verify underlying accepted source hashes, not just the comparison table.
  for rel,h in e.get(s+'r3_summary.json')['BIDSleep_accepted_source_sha256'].items():need(sha(safe(p,rel))==h,'BIDSLEEP_SOURCE_HASH_MISMATCH '+rel)
 section('BIDSleep_R3',bids)
 section('R2',lambda:e.add(r2rel,['R2'],'R2','EESM19',R1,'status',gate='NOT_RUN'))
 # R4 decision sourced to the exact Director order, via a machine-readable verbatim extract.
 section('R4',lambda:e.add('outputs/P2/FINAL/r4_director_decision.json',['R4'],'R4','BOAS (D4)',POST,'status',gate='NOT_RUN'))


def plan_audit(p):
 out=[];logtext=(p/'logs/DEVIATION_LOG.md').read_text(encoding='utf-8-sig')
 for ref in sorted(HERE.glob('P2_*.md')):
  target=p/'plan'/ref.name;expected=sha(ref);actual=sha(target) if target.is_file() else None;out.append({'file':target.relative_to(p).as_posix(),'expected_sha256':expected,'actual_sha256':actual,'status':'PASS' if expected==actual else 'MISSING_OR_MISMATCH','hash_in_deviation_log':expected in logtext})
 return out

def dataset_table(p,e):
 shared=p.parent/'Shared_Data/raw';out=[]
 specs=[('EESM19','ds005185','https://openneuro.org/datasets/ds005185','EESM19_ds005185','outputs/P2/eesm19_download_manifest.json'),('EESM23','ds005178','https://openneuro.org/datasets/ds005178','EESM23_ds005178','outputs/P2/EESM23/download_manifest.json'),('UESTC','gx36m','https://osf.io/gx36m/','UESTC_gx36m','outputs/P2/UESTC/R3/HF3/input_manifest.json'),('BIDSleep','NOT_REPORTED','NOT_REPORTED','BIDSleep_v1.0.1','outputs/T02/sealed_manifest.csv')]
 for name,access,url,dirname,manifest in specs:
  root=shared/dirname;docs=[];license='NOT_REPORTED';version='NOT_REPORTED';cites=[];source=[]
  if root.is_dir():
   for f in sorted(list(root.glob('README*'))+list(root.glob('Readme*'))+list(root.glob('dataset_description.json'))+list((root/'osfstorage').glob('Readme*'))):
    if not f.is_file():continue
    text=f.read_text(encoding='utf-8-sig',errors='replace');docs.append(str(f.relative_to(shared)));source.append(str(f.relative_to(shared))+' SHA256 '+sha(f))
    if f.suffix.lower()=='.json':
     d=read(f);license=d.get('License',license);version=d.get('DatasetVersion',d.get('Version',version));
     for k in ('HowToAcknowledge','ReferencesAndLinks','DatasetDOI'):
      if d.get(k):cites.append(json.dumps(d[k],ensure_ascii=False) if not isinstance(d[k],str) else d[k])
    else:
     lines=text.splitlines()
     for i,line in enumerate(lines):
      if re.search(r'\bcite\b|\bcitation\b|\bdoi\b|how to acknowledge|reference:',line,re.I):cites.append('\n'.join(lines[i:min(i+3,len(lines))]))
      if license=='NOT_REPORTED' and re.search(r'\blicen[cs]e\b',line,re.I):license=line
      if version=='NOT_REPORTED' and re.search(r'\b(dataset )?version\b',line,re.I):version=line
  if name=='UESTC':
   rel='outputs/P2/UESTC/license_and_description.json'
   try:d=e.get(rel);license=d['license']['attributes']['name'];source.append(rel+' SHA256 '+e.hashes[rel])
   except Exception as ex:e.missing.append(rel+': '+str(ex))
  if name=='BIDSleep':
   # version in locked dataset directory, not a claim about version metadata.
   if version=='NOT_REPORTED':version='v1.0.1 (accepted directory name)'
   # README may be at extracted root; no broad signal/label access.
   for f in sorted((root/'extracted').glob('README*')):
    if f.is_file():
     source.append(str(f.relative_to(shared))+' SHA256 '+sha(f));lines=f.read_text(encoding='utf-8-sig',errors='replace').splitlines();cites.extend('\n'.join(lines[i:i+3]) for i,x in enumerate(lines) if re.search(r'\bcite\b|\bcitation\b|\bdoi\b',x,re.I))
  mf=p/manifest;count='NOT_REPORTED';mh='MISSING'
  if mf.is_file():
   mh=sha(mf);data=read(mf) if mf.suffix=='.json' else csvread(mf);count=len(data) if isinstance(data,list) else 'see member_manifest and book_manifest';
  else:e.missing.append(manifest)
  out.append({'dataset':name,'accession':access,'URL':url,'license':license,'version':version,'files_used_manifest':manifest,'manifest_SHA256':mh,'manifest_records':count,'citation_verbatim':'\n'.join(dict.fromkeys(cites)) if cites else 'CITATION NEEDED','metadata_sources':'; '.join(source),'scope':'accepted existing inputs; acquisition manifest may also contain unused files','files_used_detail':{'EESM19':'EESM19/r1_cohort.csv; EESM19/R3/r3_cohort_qc.csv; R1B diagnostics','EESM23':'EESM23/r3_audit.csv','UESTC':'UESTC/R3/HF3/input_manifest.json; r3_native_qc_records.json','BIDSleep':'outputs/T02/sealed_manifest.csv; outputs/T02/windows_bidsleep.csv; outputs/T02/epoch_build_manifest.csv; outputs/T01/night_manifest_bidsleep.csv'}[name]})
 out.append({'dataset':'BOAS (D4)','accession':'ds005555','URL':'https://openneuro.org/datasets/ds005555','license':'NOT_REPORTED','version':'NOT_REPORTED','files_used_manifest':'NONE','manifest_SHA256':'NOT_APPLICABLE','manifest_records':0,'citation_verbatim':'CITATION NEEDED','metadata_sources':'Director plan; dataset not accessed','scope':'NOT_RUN_DIRECTOR_DECISION','files_used_detail':'NONE'})
 return out

def main(p):
 import anchor
 dest=p/'outputs/P2/FINAL';dest.mkdir(parents=True,exist_ok=True);before=None;old={};status='HANDOFF';r2='UNRESOLVED';anchor_status='NOT_RUN';a50=a95=gt120='NA';rows=0;mismatches='NA';pc='NA';rc=30
 try:
  before=preflight(p);pc=len(before);log('P2_PROTECTED_PREFLIGHT=PASS files=2233');
  # Snapshot accepted outputs; only FINAL and one deviation row may change.
  old={x:sha(x) for x in sorted((p/'outputs/P2').rglob('*')) if x.is_file() and not x.is_relative_to(dest)}
  for name in ('r2_audit.json','r2_s3_inventory.csv','r2_s3_inventory.sha256','r2_final_ruling.json','DIRECTOR_ORDER_HF1.md','anchor_check_nights.json','anchor_check_summary.json'):
   x=dest/name;old[x]=sha(x)
  prior=read(dest/'anchor_check_summary.json');prior_nights=read(dest/'anchor_check_nights.json');need(prior['ANCHOR_CHECK']=='HANDOFF_UNRESOLVED' and prior['checked']==0 and len(prior['errors'])==80 and all(x['reason'].startswith('SESSION_METADATA_ROW_UNRESOLVED ') for x in prior['errors']),'HF1_FAILURE_IDENTITY_MISMATCH');need(prior['night_evidence_sha256']==sha(dest/'anchor_check_nights.json') and prior['errors']==prior_nights['errors'],'HF1_EVIDENCE_MISMATCH');need(prior['night_evidence_sha256']=='0f2a7fd54836dfed91740750171a882aaf9345e8677851189cb19202a648d53a','HF1_LOG_SHA_MISMATCH');once(dest/'anchor_HF2_correction.json',jb({'class':'CORRECTION','scope':'metadata lookup fallback only','prior_summary_sha256':sha(dest/'anchor_check_summary.json'),'prior_nights_sha256':sha(dest/'anchor_check_nights.json'),'reason':'No exact session_id row in HF1; continue sidecar search and use EDF1 if documented time absent; duplicate rows remain unresolved.','gate_changed':False,'anchor_changed':False}));log('P2_S6_HF1_FAILURE_PRESERVED=PASS')
  inventory,audit=anchor.close_r2(p,dest);r2='NOT_RUN_NO_UPSTREAM_SCORER'
  once(dest/'DIRECTOR_ORDER_HF1.md',(HERE/'DIRECTOR_ORDER_HF1.md').read_bytes())
  report=anchor.run(p,dest,inventory,audit);anchor_status=report['ANCHOR_CHECK'];a50=report.get('abs_offset_p50_s','NA');a95=report.get('abs_offset_p95_s','NA');gt120=report.get('n_gt120','NA');log('P2_S6_HF2_ANCHOR_SUMMARY='+json.dumps(report,ensure_ascii=False))
  if anchor_status!='CONSISTENT':
   log('P2_S6_PART_B=NOT_RUN');return 30
  order=(HERE/'DIRECTOR_ORDER.md').read_text(encoding='utf8');line=next(x for x in order.splitlines() if x.startswith('R4 = NOT_RUN_DIRECTOR_DECISION'));once(dest/'r4_director_decision.json',jb({'R4':'NOT_RUN_DIRECTOR_DECISION','quote':line,'director_order_sha256':sha(HERE/'DIRECTOR_ORDER.md')}));once(dest/'DIRECTOR_ORDER.md',(HERE/'DIRECTOR_ORDER.md').read_bytes())
  e=Evidence(p);t7=e.t7();plans=plan_audit(p);
  for x in plans:
   if not x['hash_in_deviation_log']:x['deviation_log_hash_status']='NOT_FOUND_FULL_SHA; compared with exact delivered lock bytes'
  # T03C accepted manifest independently protects reference-noise comparisons.
  try:
   mf='outputs/T03C/t03c_output_sha256_manifest.csv';d=e.get(mf);checked=0
   for x in d:
    rel=x['path'];
    if not rel.startswith(('outputs/T03C/','figures/T03C/')):continue
    need(sha(safe(p,rel))==x['sha256'],'T03C_HASH_MISMATCH '+rel);checked+=1
   need(checked>0,'T03C_MANIFEST_EMPTY');t7['T03C_ACCEPTED_MANIFEST']={'status':'PASS','verified':checked,'sha256':e.hashes[mf]}
  except Exception as ex:e.missing.append('T03C_ACCEPTED_MANIFEST: '+str(ex))
  collect(e,'outputs/P2/FINAL/r2_final_ruling.json');e.add('outputs/P2/FINAL/anchor_check_summary_HF2.json',['ANCHOR_CHECK'],'ANCHOR_CHECK','EESM19','POST_OUTCOME_DIAGNOSTIC','status',19,76,gate=anchor_status,note='See anchor_check_summary_HF2.json and anchor_check_nights_HF2.json for the time-only diagnostic.');datasets=dataset_table(p,e);hist=history(p);need(hist,'P2_PROTOCOL_HISTORY_EMPTY')
  bad=e.verify_rows();rows=len(e.rows);mismatches=len(bad)+len(e.mismatch);need(rows>0,'NO_RESULTS_COLLECTED');
  # Preserve evidence even if incomplete; no misleading PASS with missing required source.
  once(dest/'p2_results_master.csv',cb(e.rows));need(csvread(dest/'p2_results_master.csv')==[{k:str(v) for k,v in row.items()} for row in e.rows],'MASTER_SERIALIZATION_MISMATCH');once(dest/'p2_protocol_history.csv',cb(hist));once(dest/'p2_datasets.csv',cb(datasets));
  need(protected(p)==before and all(sha(x)==h for x,h in old.items()),'ACCEPTED_OR_PROTECTED_CHANGED')
  audit={'T7':t7,'plan_hashes':plans,'protected_files':{'verified':2233,'historical_manifest_match':True,'unchanged':True},'source_rows':rows,'source_mismatches':mismatches,'mismatch_details':bad+e.mismatch,'missing_or_unverified_sources':e.missing,'source_SHA256':e.hashes,'rows_without_accepted_hash':sorted({r['source_file'] for r in e.rows if r['source_hash_status']!='VERIFIED_ACCEPTED_MANIFEST'}),'no_new_statistics':True,'accepted_outputs_unchanged':True,'R2':r2,'R4':'NOT_RUN_DIRECTOR_DECISION','ANCHOR_CHECK':anchor_status,'anchor_summary_sha256':sha(dest/'anchor_check_summary_HF2.json')}
  status='PASS' if not e.missing and not mismatches and all(x['status']=='PASS' for x in plans) else 'HANDOFF';audit['status']=status;once(dest/'p2_repro_audit.json',jb(audit));
  log('P2_S6_MISSING='+json.dumps(e.missing,ensure_ascii=False));log('P2_S6_PLAN_CHECK='+json.dumps(plans,ensure_ascii=False));rc=0 if status=='PASS' else 30
 except Exception as ex:traceback.print_exc();log('P2_S6_ERROR='+str(ex))
 finally:
  if before is not None:
   try:need(protected(p)==before,'PROTECTED_POST_CHANGED');need(all(x.is_file() and sha(x)==h for x,h in old.items()),'ACCEPTED_OUTPUT_POST_CHANGED');pc=2233;log('P2_PROTECTED_POST=PASS files=2233');log('P2_PRIOR_ACCEPTED_UNCHANGED=YES')
   except Exception as ex:status='HANDOFF';rc=40;pc='FAIL';log(str(ex))
  log('SIGNALS_DOWNLOADED=NONE');log('LABELS_DOWNLOADED=NONE');log('TST_DELTA3_RECOMPUTED=NONE');log('NEW_STATISTICS=NONE (except authorized time-only diagnostic)');log(f'P2_S6={status} R2={r2} ANCHOR_CHECK={anchor_status} ABS_OFFSET_P50_P95_S={a50},{a95} N_GT120={gt120}/76 ROWS={rows} SOURCE_MISMATCH={mismatches}')
 return rc


def selftest():
 with tempfile.TemporaryDirectory() as td:
  d=Path(td);xml=lambda rows,tr,token='':('<ListBucketResult xmlns="http://s3.amazonaws.com/doc/2006-03-01/">'+''.join(f'<Contents><Key>{k}</Key><Size>{len(v)}</Size><ETag>"{hashlib.md5(v).hexdigest()}"</ETag></Contents>' for k,v in rows)+f'<IsTruncated>{str(tr).lower()}</IsTruncated><NextContinuationToken>{token}</NextContinuationToken></ListBucketResult>').encode()
  items=[(PREFIX+'README',b'Manual PSG scoring. Ear-EEG recorded.'),(PREFIX+'task-sleep_acq-scoring_events.json',b'{"scoring":"Manual PSG scoring"}'),(PREFIX+'sub-001/eeg/sub-001_task-sleep_acq-scoring_events.tsv',b'FORBIDDEN'),(PREFIX+'sub-001/eeg/sub-001_task-sleep_eeg.edf',b'FORBIDDEN')];seen=[]
  def fake(url,cap):
   seen.append(url)
   if '?' in url:return xml(items[2:],False) if 'continuation-token' in url else xml(items[:2],True,'next')
   key=url[len(BASE):];need(key in dict(items) and key.endswith(('README','.json')),'FORBIDDEN_CONTENT_GET');return dict(items)[key]
  r=check_r2(d,fake);need(r['R2']=='NOT_RUN_NO_UPSTREAM_SCORER' and r['objects']==4 and len(seen)==4,'R2_TEST');need(candidates([{'key':PREFIX+'derivatives/ear_auto_events.tsv','size':1,'etag':'x'}]),'UPSTREAM_TEST');need(candidates([{'key':PREFIX+'code/SeqSleepNet.py','size':1,'etag':'x'}]),'MODEL_TEST')
  f=d/'test.json';f.write_bytes(jb({'v':1.234,'CI':[0.1,2.4],'pair':{'ICC_difference':.1,'LoA_lower_min':-2.,'LoA_lower_ci95':[-3.,-1.],'bias_min':.2,'n_paired_nights':4,'n_paired_participants':2}}));e=Evidence(d);e.add('test.json',['v'],'test','test',R1,'v',2,4,ci=[['CI',0],['CI',1]]);e.agreement('test.json',['pair'],'pair12','test','FAIL');need(not any(r['metric']=='ICC_difference' for r in e.rows),'FAILED_ICC_LEAK');need(any(r['metric']=='LoA_lower_min' and r['gate_status']=='FAIL' for r in e.rows),'FAILED_LOA_FLAG');need(not e.verify_rows(),'SOURCE_VERIFICATION_TEST');e.rows[0]['value']='wrong';need(len(e.verify_rows())==1,'MISMATCH_DETECTION_TEST');need(not any('FORBIDDEN' in x for x in seen),'NO_CONTENT_TEST')
 log('P2_S6_SYNTHETIC=PASS pagination metadata_only candidate_gate source_value_CI failed_pair_gate')
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path);ap.add_argument('--self-test',action='store_true');a=ap.parse_args();sys.exit((selftest() or 0) if a.self_test else main(a.project.resolve()))
