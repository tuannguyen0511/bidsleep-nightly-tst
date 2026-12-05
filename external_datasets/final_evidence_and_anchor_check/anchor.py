"""HF2 time-only audit. No signal, label, patient header or analysis access."""
import datetime as dt, csv, io, re, math, hashlib, urllib.request, urllib.parse, json
from collections import Counter
import s6 as s

AUDIT_SHA='8e8875efb1ce518d701e633cda4686e2c5b5defb35ba60571d5bfab3a4d5b9fc'
LOCKS={'eesm19_audit_v4.csv':'73448dab42b6840fdebbc2facba9300f4c2001cec9a0d1f15c29bedc1a7f6f9b','eesm19_audit_v4.json':'6a7d6b4cedb02ecb98a67abac35b94df81d681417cff6e9ccc9a111d51d11879','EESM19/r1_cohort.csv':'d3cbb96e3c9a7708801e6e6e9450f35c8c38cc11423caffc2608c214ab77fa27'}
RULING='R2=NOT_RUN_NO_UPSTREAM_SCORER APPROVED'
CONVERSION='EDF startdate/starttime in naive dataset wall clock (EDF century rule 1985–2084); scoring epoch origin = official recording start + stored scorer1 first onset; anchor v4 scoring start = stored consensus anchor + same onset. No timezone adjustment, no date correction, no rounding of offsets. Overlap = intersection of actigraphy and scoring recording spans / scoring span, as S1D.'

def close_r2(p,dest):
 a=dest/'r2_audit.json';inv=dest/'r2_s3_inventory.csv';s.need(s.sha(a)==AUDIT_SHA,'R2_AUDIT_SHA_MISMATCH');r=s.read(a);s.need(s.sha(inv)==r['inventory_sha256'],'R2_INVENTORY_SHA_MISMATCH');s.need((dest/'r2_s3_inventory.sha256').read_text(encoding='utf8').strip()==r['inventory_sha256']+'  r2_s3_inventory.csv','R2_INVENTORY_SHA_SIDECAR_MISMATCH');rows=s.csvread(inv);s.need(len(rows)==r['objects']==3549 and len({x['key'] for x in rows})==3549 and len(r['candidates'])==743,'R2_COUNTS_MISMATCH')
 order=s.HERE/'DIRECTOR_ORDER_HF1.md';s.need(RULING in order.read_text(encoding='utf8'),'DIRECTOR_R2_APPROVAL_MISSING')
 record={'R2':'NOT_RUN_NO_UPSTREAM_SCORER','original_audit_sha256':AUDIT_SHA,'inventory_sha256':r['inventory_sha256'],'objects':3549,'candidates_reviewed':743,'original_status':r['R2'],'director_order_sha256':s.sha(order),'approval':RULING,'candidate_resolution':'Director approved after candidate review and BIDS README metadata check; no automatic ear-EEG staging or shipped SeqSleepNet scorer confirmed.','BIDS_README_CHECK':'PASS (operator log; no local content or SHA supplied in that log)','no_signals_or_labels_downloaded':True}
 s.once(dest/'r2_final_ruling.json',s.jb(record));s.append_r2(p,record);s.log('P2_S6_R2=NOT_RUN_NO_UPSTREAM_SCORER INVENTORY_REUSED=3549');return {x['key']:{**x,'size':int(x['size'])} for x in rows},r

def timevalue(x):
 t=dt.datetime.fromisoformat(x);s.need(t.tzinfo is None,'EXPLICIT_TIMEZONE_UNRESOLVED');return t

def edftime(b):
 s.need(len(b)==16,'EDF_HEADER_LENGTH');v=b.decode('ascii');s.need(re.fullmatch(r'\d{2}\.\d{2}\.\d{2}\d{2}\.\d{2}\.\d{2}',v),'EDF_START_FORMAT');dd,mo,yy=map(int,v[:8].split('.'));hh,mm,ss=map(int,v[8:].split('.'));return dt.datetime((1900 if yy>=85 else 2000)+yy,mo,dd,hh,mm,ss)

def edf_range(item,opener=urllib.request.urlopen):
 key=item['key'];s.need(re.fullmatch(r'ds005185/sourcedata/sub-\d{3}/ses-00[1-4]/scoring/edf_used_to_score1\.edf',key),'EDF1_PATH_INVALID');req=urllib.request.Request(s.BASE+urllib.parse.quote(key,safe='/'),headers={'Range':'bytes=168-183','Accept-Encoding':'identity','If-Match':item['etag'],'User-Agent':'A02-P2-S6-HF1/1.0'})
 with opener(req,timeout=90) as r:
  s.need(r.status==206,'EDF_RANGE_NOT_206');s.need(r.headers.get('Content-Range')==f'bytes 168-183/{item["size"]}','EDF_CONTENT_RANGE_MISMATCH');s.need(r.headers.get('Content-Length')=='16','EDF_CONTENT_LENGTH_MISMATCH');s.need(r.headers.get('Content-Encoding','identity')=='identity','EDF_CONTENT_ENCODING');s.need(r.headers.get('ETag')==item['etag'],'EDF_ETAG_MISMATCH');b=r.read(16);s.need(len(b)==16,'EDF_SHORT_RANGE')
 return edftime(b),{'key':key,'etag':item['etag'],'size':item['size'],'method':'HTTP_RANGE_168_183','range_sha256':hashlib.sha256(b).hexdigest(),'header_ascii':b.decode('ascii'),'bytes_read':16,'HTTP':206}

def metadata(item):
 key=item['key'];name=key.rsplit('/',1)[-1];s.need(name=='sessions.json' or re.fullmatch(r'sub-\d{3}_sessions\.(tsv|json)',name) or (name.endswith('.json') and re.search(r'(?:_eeg|_events|_scans)\.json$',name)),'METADATA_PATH_FORBIDDEN');s.need(item['size']<=1048576,'METADATA_CAP');b=s.get(s.BASE+urllib.parse.quote(key,safe='/'),item['size']);s.need(len(b)==item['size'],'METADATA_SIZE_CHANGED');s.need(re.fullmatch(r'"[0-9a-f]{32}"',item['etag']) and hashlib.md5(b).hexdigest()==item['etag'].strip('"'),'METADATA_ETAG_CHANGED');return b.decode('utf-8-sig'),{'key':key,'sha256':hashlib.sha256(b).hexdigest(),'etag':item['etag'],'size':len(b)}

def documented_start(desc):
 # Only a full acquisition-start datetime explicitly documented as PSG recording start/EDF1.
 v=desc.get('Description','') if isinstance(desc,dict) else desc
 return isinstance(v,str) and bool(re.search(r'\b(start|starting|onset|beginning)\b',v,re.I)) and (bool(re.search(r'\b(edf1|scored edf)\b',v,re.I)) or (bool(re.search(r'\b(PSG|recording)\b',v,re.I)) and not bool(re.search(r'\b(diary|actigraph|ear.only|end|stop|duration)\b',v,re.I))))

def parse_meta_time(value):
 # Date + time mandatory; no guessing missing dates, no timezone conversion.
 if not isinstance(value,str) or not re.fullmatch(r'\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:\d{2})?',value.strip()):return None
 return timevalue(value.strip())

def official_meta(subject,session,inventory,cache):
 sub=f'sub-{subject}';ses=f'ses-{session}';base=f'ds005185/{sub}/';specific=base+ses+'/'
 keys=[s.PREFIX+'sessions.json',s.PREFIX+'task-sleep_events.json',s.PREFIX+'task-sleep_acq-scoring_events.json',base+sub+'_sessions.json',base+sub+'_sessions.tsv']
 # Look at per-session EEG/scoring metadata only, not label contents or all unrelated sidecars.
 keys+=sorted(k for k in inventory if k.startswith(specific) and k.endswith('.json') and re.search(r'(?:_eeg|_events|_scans)\.json$',k) and not re.search(r'(diary|acti|predic|hypnogram|labels)',k,re.I))
 docs={};sources=[];found=[]
 for k in keys:
  if k not in inventory:continue
  if k not in cache:cache[k]=metadata(inventory[k])
  text,info=cache[k];sources.append(info)
  if k.endswith('.json'):
   d=json.loads(text);s.need(isinstance(d,dict),'METADATA_JSON_SCHEMA');docs[k]=d
  else:
   reader=csv.DictReader(io.StringIO(text),delimiter='\t');rr=list(reader)
   # A missing matching row is not evidence of an official start. Continue checking
   # sidecars, then use the authoritative EDF1 header if no time is documented.
   # Do not guess identifier aliases or choose between duplicated matching rows.
   m=[x for x in rr if x.get('session_id')==ses];s.need(len(m)<=1,'SESSION_METADATA_ROW_AMBIGUOUS '+k+' '+ses)
   sources[-1]={**info,'session_lookup': 'MATCH' if m else 'NO_EXACT_SESSION_ID_MATCH','requested_session':ses,'metadata_columns':reader.fieldnames or []}
   if not m:continue
   defs={**docs.get(s.PREFIX+'sessions.json',{}),**docs.get(base+sub+'_sessions.json',{})}
   split_dates=[];split_times=[]
   for field,value in m[0].items():
    if not documented_start(defs.get(field,'')):continue
    t=parse_meta_time(value)
    if t is not None:found.append((t,{'key':k,'field':field,'value':value,'method':'DOCUMENTED_SESSION_METADATA','definition':defs[field],'sources':sources.copy()}))
    elif isinstance(value,str) and re.fullmatch(r'\d{4}-\d{2}-\d{2}',value.strip()):split_dates.append((field,value.strip()))
    elif isinstance(value,str) and re.fullmatch(r'\d{2}:\d{2}:\d{2}(?:\.\d+)?',value.strip()):split_times.append((field,value.strip()))
   if split_dates and split_times:
    s.need(len(split_dates)==len(split_times)==1,'METADATA_SPLIT_START_AMBIGUOUS');df,dv=split_dates[0];tf,tv=split_times[0];t=timevalue(dv+'T'+tv);found.append((t,{'key':k,'fields':[df,tf],'values':[dv,tv],'method':'DOCUMENTED_SESSION_METADATA_SPLIT_DATE_TIME','definitions':[defs[df],defs[tf]],'sources':sources.copy()}))
 for k,d in docs.items():
  if not k.startswith(specific):continue
  # Explicit EDF1/PSG datetime field names only; generic recording time may refer to another device.
  for field,value in d.items():
   if re.fullmatch(r'(?:PSG|EDF1|ScoredEDF)(?:Recording)?Start(?:DateTime|Time)',field,re.I):
    t=parse_meta_time(value)
    if t is not None:found.append((t,{'key':k,'field':field,'value':value,'method':'EXPLICIT_PSG_EDF1_SIDECAR','sources':sources.copy()}))
 if found:s.need(len({t for t,_ in found})==1,'METADATA_START_CONFLICT');return found[0][0],found[0][1],sources
 return None,None,sources

def pct(values,p):
 a=sorted(values);k=(len(a)-1)*p/100;i=math.floor(k);j=math.ceil(k);return a[i]+(a[j]-a[i])*(k-i)

def evaluate(row,t,in_r1):
 lo=float(row['scoring_start_relative_s']);hi=float(row['scoring_end_relative_s']);s.need(math.isfinite(lo) and math.isfinite(hi) and hi>lo,'SCORING_SPAN_INVALID');a=timevalue(row['acti_start']);b=timevalue(row['acti_end']);s.need(b>a,'ACTI_SPAN_INVALID');start=t+dt.timedelta(seconds=lo);end=t+dt.timedelta(seconds=hi);oldstart=row.get('scoring_start');offset=None
 if row.get('scoring_anchor'):
  anchor=timevalue(row['scoring_anchor']);old=timevalue(oldstart);oldend=timevalue(row['scoring_end']);s.need(abs((old-anchor).total_seconds()-lo)<=.002 and abs((oldend-anchor).total_seconds()-hi)<=.002,'ANCHOR_ORIGIN_INCONSISTENT');offset=(start-old).total_seconds();oldfrac=max(0,(min(oldend,b)-max(old,a)).total_seconds())/(oldend-old).total_seconds();s.need(abs(oldfrac-row['overlap_fraction'])<=1e-6,'OLD_OVERLAP_MISMATCH')
 else:s.need(not in_r1 and row['qualifies'] is False,'MISSING_R1_ANCHOR')
 frac=max(0,(min(end,b)-max(start,a)).total_seconds())/(hi-lo);raw=row['acti_format']=='raw 3-axis acceleration';new=raw and frac>=.8;oldqual=row['qualifies'];s.need(isinstance(oldqual,bool),'OLD_ELIGIBILITY_TYPE');return {'subject':row['subject'],'session':row['session'],'in_R1':in_r1,'official_recording_start':t.isoformat(),'official_scoring_start':start.isoformat(),'anchor_v4_scoring_start':oldstart,'offset_s':offset,'abs_offset_s':None if offset is None else abs(offset),'overlap_v4':row.get('overlap_fraction'),'overlap_official':frac,'eligible_v4':oldqual,'eligible_official':new,'eligibility_changed':oldqual!=new,'first_onset_s':lo,'last_end_s':hi}

def summarize(rows):
 r=[x for x in rows if x['in_R1']];s.need(len(r)==76 and all(x['offset_s'] is not None for x in r),'R1_NIGHT_COVERAGE');v=[x['offset_s'] for x in r];a=list(map(abs,v));n=sum(x>120 for x in a);changed=[{'subject':x['subject'],'session':x['session'],'in_R1':x['in_R1'],'eligible_v4':x['eligible_v4'],'eligible_official':x['eligible_official']} for x in rows if x['eligibility_changed']];return {'ANCHOR_CHECK':'CONSISTENT' if n/76<=.05 and not changed else 'DISCREPANT','label':'POST_OUTCOME_DIAGNOSTIC','N':19,'nights':76,'all_PSG_nights_checked':len(rows),'signed_median_s':pct(v,50),'abs_offset_p50_s':pct(a,50),'abs_offset_p95_s':pct(a,95),'abs_offset_max_s':max(a),'n_gt60':sum(x>60 for x in a),'n_gt120':n,'n_gt300':sum(x>300 for x in a),'eligibility_changed_nights':changed,'eligibility_changed_count':len(changed),'percentile_method':'linear interpolation (n-1)*p/100','time_conversion':CONVERSION,'gate':'n_gt120/76 <= 0.05 and no eligibility changes among all 80 PSG nights','anchor_modified':False,'TST_delta3_recomputed':False}

def run(p,dest,inventory,audit):
 out=p/'outputs/P2'
 for rel,h in LOCKS.items():s.need(s.sha(out/rel)==h,'ANCHOR_SOURCE_SHA_MISMATCH '+rel)
 quote=[q for q in audit['quotes'] if q['key']=='ds005185/README' and q['line']==16];s.need(len(quote)==1 and "scored edf file ('edf1')" in quote[0]['quote'],'EDF1_README_EVIDENCE_MISSING')
 v=s.read(out/'eesm19_audit_v4.json')['rows'];co=s.csvread(out/'EESM19/r1_cohort.csv');key=lambda x:(x['subject'],x['session']);ids={key(x) for x in co};s.need(len(ids)==len(co)==76 and len({x[0] for x in ids})==19 and all(n==4 for n in Counter(x[0] for x in ids).values()),'COHORT_76_INVALID');s.need(len(v)==len({key(x) for x in v})==80 and ids<={key(x) for x in v},'V4_80_INVALID')
 by={key(x):x for x in v};s.need(all(by[key(x)]['qualifies'] and by[key(x)]['scoring_anchor']==x['scoring_anchor'] for x in co),'COHORT_V4_INCONSISTENT');cache={};rows=[];errors=[]
 for i,row in enumerate(sorted(v,key=key),1):
  sub,ses=key(row);in_r1=(sub,ses) in ids
  try:
   t,source,checked=official_meta(sub,ses,inventory,cache)
   if t is None:
    prefix=f'ds005185/sourcedata/sub-{sub}/ses-{ses}/scoring/';matches=[x for k,x in inventory.items() if k.startswith(prefix) and re.fullmatch(r'edf_used_to_score1\.edf',k[len(prefix):])];s.need(len(matches)==1,'EDF1_IDENTITY_UNRESOLVED');t,source=edf_range(matches[0])
   result=evaluate(row,t,in_r1);result.update(source=source,metadata_checked=checked);rows.append(result)
  except Exception as ex:errors.append({'subject':sub,'session':ses,'in_R1':in_r1,'reason':str(ex)})
  if i%10==0:s.log(f'P2_S6_HF2_ANCHOR_PROGRESS={i}/80 checked={len(rows)} errors={len(errors)}')
 s.once(dest/'anchor_check_nights_HF2.json',s.jb({'rows':rows,'errors':errors,'source_hashes':LOCKS,'README_evidence':quote[0],'inventory_sha256':audit['inventory_sha256'],'metadata_checked_unique':[info for _,info in cache.values()]}));
 if errors:result={'ANCHOR_CHECK':'HANDOFF_UNRESOLVED','label':'POST_OUTCOME_DIAGNOSTIC','errors':errors,'checked':len(rows),'time_conversion':CONVERSION}
 else:result=summarize(rows)
 result['night_evidence_sha256']=s.sha(dest/'anchor_check_nights_HF2.json');s.once(dest/'anchor_check_summary_HF2.json',s.jb(result));return result
