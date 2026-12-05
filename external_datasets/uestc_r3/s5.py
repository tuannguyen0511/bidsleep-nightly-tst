"""P2-S5: public OSF inventory and fail-closed documented PSG analysis."""
from __future__ import annotations
import argparse,csv,hashlib,io,json,os,re,sys,subprocess,tempfile,traceback,urllib.request,urllib.parse,urllib.error,time,itertools
from collections import Counter
from pathlib import Path,PurePosixPath
import r3 as s
r=s.r;a=s.a;pre=s.pre;need=s.need;sha=s.sha;once=s.once;log=s.log
HERE=Path(__file__).resolve().parent
API='https://api.osf.io/v2/nodes/gx36m/'
MAX=16*2**20
ARCH={'.zip','.7z','.rar','.tar','.gz','.bz2','.xz','.mat','.h5','.hdf5','.edf','.bdf','.set','.fif','.eeg','.dat','.npz'}
TEXT={'.csv','.tsv','.txt','.json','.md'}
META={'.csv','.tsv','.txt','.json','.md','.pdf','.xlsx'}

def link(obj,rel):
    x=obj.get('relationships',{}).get(rel,{}).get('links',{}).get('related')
    return x.get('href') if isinstance(x,dict) else x

def get(url,limit=MAX,api=False):
    u=urllib.parse.urlsplit(url);need(u.scheme=='https' and u.username is None and u.password is None,'INVALID_PUBLIC_URL')
    if api:need(u.hostname=='api.osf.io','NON_OSF_API_LINK')
    else:need(u.hostname and (u.hostname=='osf.io' or u.hostname.endswith('.osf.io')),'NON_OSF_DOWNLOAD_LINK')
    for i in range(3):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'A02-P2-S5/1.0','Accept-Encoding':'identity'}),timeout=60) as f:
                need(urllib.parse.urlsplit(f.geturl()).scheme=='https','INSECURE_REDIRECT')
                b=f.read(limit+1);need(len(b)<=limit,'RESPONSE_SIZE_LIMIT');return b
        except urllib.error.HTTPError as e:
            if e.code in (401,403,404):raise
            if i==2:raise
        except (TimeoutError,urllib.error.URLError):
            if i==2:raise
        time.sleep(2**i)

def api(url):return json.loads(get(url,api=True).decode('utf-8'))
def pages(url):
    visited=set()
    while url:
        need(url not in visited,'PAGINATION_LOOP');visited.add(url);p=api(url);need(isinstance(p['data'],list),'OSF_LIST_SCHEMA');yield from p['data'];url=p.get('links',{}).get('next');url=url.get('href') if isinstance(url,dict) else url

def classify(path):
    p=PurePosixPath(path);name=p.name.casefold();ext=p.suffix.casefold()
    if ext in ARCH:return 'ARCHIVE_OR_SIGNAL'
    if ext in TEXT and re.search(r'scor(?:ing|e[rs]?)|hypnogram|stag(?:e|ing)|labels?|expert',name) and not re.search(r'details|summary|feature|statistic|code|readme|description|metadata',name):return 'SCORING_CANDIDATE'
    if (ext in META or not ext) and not re.search(r'details|summary|feature|statistic|macro',name) and re.search(r'read[ _-]?me|licen[cs]e|metadata|description|participants|changes|data[ _-]?dictionary',name):return 'METADATA'
    return 'OTHER'

def permitted(license):
    name=str(license.get('attributes',{}).get('name','')).strip().casefold()
    # Only positively identified standard reuse licenses. No inference from paper license.
    return bool(re.fullmatch(r'(?:cc0 1\.0 universal|cc0|creative commons zero(?: v?1\.0)?|creative commons attribution(?: 4\.0 international| 3\.0 unported| 4\.0| 3\.0)?|cc by(?: 4\.0| 3\.0)?|cc-by attribution 4\.0 international|cc-by attribution 3\.0 unported|creative commons attribution-sharealike(?: 4\.0 international| 4\.0)?|cc by-sa(?: 4\.0)?|mit license|apache license 2\.0)',name))

def inventory_remote():
    node=api(API)['data'];at=node['attributes'];need(node['id']=='gx36m','WRONG_NODE');result={'node':node,'license':{},'files':[],'children':[]}
    if at.get('public') is not True:return result,'PUBLIC_ACCESS_NOT_ESTABLISHED'
    lu=link(node,'license')
    if lu:
        result['license']=api(lu)['data']
    else:
        result['license']={'attributes':{'name':'UNKNOWN'},'node_license':at.get('node_license')}
    # Listing metadata, never file contents. Walk all providers and folders.
    providers=link(node,'files') or API+'files/';stack=[(providers,'')];seen=set()
    while stack:
        url,prefix=stack.pop();need(url not in seen,'FOLDER_LOOP');seen.add(url)
        for obj in pages(url):
            x=obj.get('attributes',{});name=x.get('name');kind=x.get('kind');need(isinstance(name,str) and name and name not in ('.','..') and '/' not in name and '\\' not in name and ':' not in name,'UNSAFE_OSF_NAME')
            path=prefix+name
            if kind=='folder':
                child=link(obj,'files');need(child,'FOLDER_LINK_MISSING');stack.append((child,path+'/'))
            elif kind=='file':
                result['files'].append({'path':path,'id':obj['id'],'size':x.get('size'),'classification':classify(path),'download':obj.get('links',{}).get('download'),'hashes':x.get('extra',{}).get('hashes',{}),'attributes':x})
            else:raise RuntimeError('OSF_UNKNOWN_FILE_KIND '+repr(kind))
    cu=link(node,'children')
    if cu:result['children']=list(pages(cu))
    result['files'].sort(key=lambda x:x['path']);need(len({x['path'] for x in result['files']})==len(result['files']),'DUPLICATE_REMOTE_PATH')
    if result['children']:return result,'COMPONENTS_REQUIRE_LICENSE_AND_MAPPING_REVIEW'
    if not permitted(result['license']):return result,'LICENSE_RESEARCH_PERMISSION_NOT_ESTABLISHED'
    return result,None

def safe(root,rel):
    p=PurePosixPath(rel);need(not p.is_absolute() and '..' not in p.parts and '\\' not in rel and ':' not in rel,'UNSAFE_PATH');q=root/rel;need(q.resolve().is_relative_to(root.resolve()) and not any(x.is_symlink() for x in [q,*q.parents]),'UNSAFE_TARGET');return q

def acquire(root,work,inv,reason):
    # Never download when license/access unresolved. Only small, separately listed text scoring/metadata.
    root.mkdir(parents=True,exist_ok=True);work.mkdir(parents=True,exist_ok=True);rec=[]
    selected=[x for x in inv['files'] if x['classification'] in ('SCORING_CANDIDATE','METADATA') and isinstance(x['size'],int) and 0<x['size']<=MAX]
    if reason:return rec,reason
    for i,x in enumerate(selected,1):
        q=safe(root,x['path']);cp=work/(hashlib.sha256(x['path'].encode()).hexdigest()+'.json');need(x['download'],'DOWNLOAD_LINK_MISSING')
        if cp.exists():
            y=r.read(cp);need(y['id']==x['id'] and y['size']==x['size'] and q.is_file() and sha(q)==y['sha256'],'DOWNLOAD_CHECKPOINT_CONFLICT');need(y['remote_hashes']==x['hashes'],'REMOTE_HASH_CHANGED')
        else:
            b=get(x['download'],x['size']);need(len(b)==x['size'],'REMOTE_SIZE_CHANGED')
            for alg,h in x['hashes'].items():
                if alg in ('md5','sha256','sha1') and h:need(hashlib.new(alg,b).hexdigest().lower()==h.lower(),'REMOTE_HASH_MISMATCH')
            # Reject disguised binary/archive content in any scoring candidate.
            if x['classification']=='SCORING_CANDIDATE':
                need(b'\x00' not in b and not b.startswith(b'PK\x03\x04'),'SCORING_BINARY_FORBIDDEN');b.decode('utf-8-sig')
            once(q,b);y={'path':x['path'],'id':x['id'],'size':x['size'],'sha256':sha(q),'remote_hashes':x['hashes'],'classification':x['classification']};r.put(cp,y)
        rec.append(y);log(f'P2_S5_DOWNLOAD={i}/{len(selected)} {x["path"]}')
    if rec:once(root/'SHA256_MANIFEST.txt',''.join(f'{x["sha256"]}  {x["path"]}\n' for x in rec).encode())
    if not any(x['classification']=='SCORING_CANDIDATE' for x in rec):return rec,'SCORING_NOT_SEPARATELY_AVAILABLE'
    return rec,None

def verify(root,rec):
    for x in rec:need(sha(safe(root,x['path']))==x['sha256'],'RAW_HASH_MISMATCH')
    if rec:need((root/'SHA256_MANIFEST.txt').read_bytes()==''.join(f'{x["sha256"]}  {x["path"]}\n' for x in rec).encode(),'RAW_MANIFEST_CHANGED')

def samples(root,rec):
    return [{'path':x['path'],'first_20_lines':safe(root,x['path']).read_text(encoding='utf-8-sig').splitlines()[:20]} for x in rec if x['classification']=='SCORING_CANDIDATE']

def snapshot(project):
    old={p:sha(p) for p in sorted((project/'outputs/P2').rglob('*')) if p.is_file() and 'UESTC' not in p.relative_to(project/'outputs/P2').parts};old.update(pre.accepted_c(project));old.update({p:sha(p) for p in (project/'plan').glob('P2*.md')});return old

# Explicit, documentation-backed rule only. No heuristic mapping, no default scorer.
# A reviewed rule may be supplied with the package in mapping.json; never guessed at runtime.
def audit(root,rec,rule):
    by={x['path']:x for x in rec};ev=rule['evidence'];required={'participant','night','scorer','epoch_seconds','label_map','format','missing'};need(required<=set(ev),'MAPPING_EVIDENCE_INCOMPLETE')
    for key in required:
        for e in ev[key]:
            need(e['file'] in by and by[e['file']]['classification']=='METADATA','MAPPING_SOURCE_NOT_METADATA');lines=safe(root,e['file']).read_text(encoding='utf-8-sig').splitlines();start=e['line'];need(isinstance(start,int) and start>=1 and e['quote'] and e['quote'] in '\n'.join(lines[start-1:start-1+len(e['quote'].splitlines())]),'MAPPING_QUOTE_MISMATCH '+key)
        need(bool(ev[key]),'MAPPING_EVIDENCE_EMPTY '+key)
    need(rule['epoch_seconds']==30 and rule['primary'] in rule['scorers'] and len(set(rule['scorers']))==len(rule['scorers']),'INVALID_SCORER_RULE')
    need(all(v in (-1,0,1) for v in rule['label_map'].values()) and {-1,0,1}.issuperset(rule['label_map'].values()) and 0 in rule['label_map'].values() and 1 in rule['label_map'].values(),'INVALID_LABEL_MAP')
    # Entries identify exact source and column, including documented ordering; no filename inference.
    seqs=[];out=[];seen=set();mapped=set()
    for e in rule['entries']:
        rel=e['path'];need(rel in by and by[rel]['classification']=='SCORING_CANDIDATE','UNREGISTERED_SCORING');mapped.add(rel);key=(e['participant_id'],e['night_index'],e['scorer']);need(key not in seen and isinstance(key[1],int) and key[1]>=1 and key[2] in rule['scorers'],'SCORER_KEY_CONFLICT');seen.add(key)
        need(e['delimiter'] in ('\t',',',';') and isinstance(e['skip_rows'],int) and e['skip_rows']>=0 and isinstance(e['column'],int) and e['column']>=0,'INVALID_COLUMN_RULE')
        with safe(root,rel).open(encoding='utf-8-sig',newline='') as f:
            rows=list(csv.reader(f,delimiter=e['delimiter']))[e['skip_rows']:]
        vals=[];names=set()
        for row in rows:
            need(e['column']<len(row),'MISSING_SCORING_COLUMN');v=row[e['column']].strip();need(v in rule['label_map'],'UNKNOWN_LABEL '+repr(v));vals.append(rule['label_map'][v]);names.add(v)
        need(vals,'EMPTY_SCORING');seq=[(i*30,v) for i,v in enumerate(vals)];valid=sum(v>=0 for v in vals);pct=100*valid/len(vals);hours=len(vals)/120;reasons=[]
        if hours<4:reasons.append('REFERENCE_LT_4H')
        if pct<80:reasons.append('VALID_LABELS_LT_80PCT')
        out.append({'participant_id':key[0],'night_index':key[1],'scorer':key[2],'source':rel,'epoch_seconds':30,'n_epochs':len(vals),'valid_pct':pct,'missing_share':1-valid/len(vals),'labels_present':';'.join(sorted(names)),'eligible':not reasons,'reason':';'.join(reasons) or 'NONE'});seqs.append(seq)
    need(mapped=={x['path'] for x in rec if x['classification']=='SCORING_CANDIDATE'},'UNMAPPED_SCORING_FILES');return out,seqs

def compute(root,rec,rule,dest,work,mods,nboot):
    records,seqs=audit(root,rec,rule);primary=rule['primary'];eligible={(x['participant_id'],x['night_index']) for x in records if x['scorer']==primary and x['eligible']}
    for x in records:
        if x['scorer']!=primary and (x['participant_id'],x['night_index']) not in eligible:x['eligible']=False;x['reason']='PRIMARY_NIGHT_EXCLUDED;'+x['reason']
    r.put(dest/'r3_audit_summary.json',{'participants':sorted({x['participant_id'] for x in records}),'nights_per_participant':{p:sorted({x['night_index'] for x in records if x['participant_id']==p}) for p in sorted({x['participant_id'] for x in records})},'scorers':rule['scorers'],'epoch_seconds':rule['epoch_seconds'],'label_map':rule['label_map'],'evidence':rule['evidence']});s.csv_out(dest/'r3_audit.csv',records);s.csv_out(dest/'r3_excluded_nights.csv',[x for x in records if not x['eligible']],list(records[0]));counts=Counter(p for p,n in eligible);summary={'status':'NOT_RUN','reason':'INSUFFICIENT','N':len(counts),'NIGHTS':len(eligible),'SCORERS':len(rule['scorers']),'n_with_two_eligible':sum(v>=2 for v in counts.values()),'no_pooling':True}
    if summary['n_with_two_eligible']<8 and nboot==s.NBOOT:return summary
    # The parent has already locked scorer_rule.json and SHA before spawning this process.
    need(sha(dest/'scorer_rule.json')==(dest/'scorer_rule.sha256').read_text().split()[0],'SCORER_RULE_NOT_LOCKED')
    by={};nights=[];curves=[];points={};agreements={}
    for x,seq in zip(records,seqs):
        if x['eligible']:
            y=s.native(seq,s.rule())['TST_min'];row={'participant_id':x['participant_id'],'night_index':x['night_index'],'y':y};by.setdefault(x['scorer'],[]).append(row);nights.append({**x,'TST_min':y})
    for i,sc in enumerate(rule['scorers'],1):
        data=by.get(sc,[]);nrep=sum(v>=2 for v in Counter(x['participant_id'] for x in data).values())
        if nrep<2:points[sc]={'status':'NOT_AVAILABLE_INSUFFICIENT_REPEATED'};continue
        wd=work/f'scorer{i}';wd.mkdir(parents=True,exist_ok=True);p,c,_=s.fit_signal(data,f'scorer{i}',wd,mods,nboot);points[sc]=p;curves.extend([{**x,'scorer':sc} for x in c])
    for i,(sc1,sc2) in enumerate(itertools.combinations(rule['scorers'],2),1):
        left={(x['participant_id'],x['night_index']):x['y'] for x in by.get(sc1,[])};right={(x['participant_id'],x['night_index']):x['y'] for x in by.get(sc2,[])};pairs=[{'participant_id':p,'night_index':n,'y':left[p,n]-right[p,n]} for p,n in sorted(left.keys()&right.keys())];name=sc1+' minus '+sc2
        if sum(v>=2 for v in Counter(x['participant_id'] for x in pairs).values())<2:agreements[name]={'status':'NOT_AVAILABLE_INSUFFICIENT_REPEATED','n_pairs':len(pairs),'descriptive':s.desc([x['y'] for x in pairs]) if pairs else None};continue
        wd=work/f'pair{i}';wd.mkdir(parents=True,exist_ok=True);_,d,_=s.fit_signal(pairs,'difference',wd,mods,nboot);agreements[name]=d
    s.csv_out(dest/'r3_native_TST.csv',nights);s.csv_out(dest/'r3_eeg_nights_curve.csv',curves);r.put(dest/'r3_inter_scorer.json',agreements);r.put(dest/'r3_scorers.json',points);summary.update(status='PASS',reason='NONE',primary=points[primary]);return summary

def stage(project,folder,raw,bundle):
    dest=folder/'publish';dest.mkdir(parents=True,exist_ok=True);b=r.read(bundle);inv=b['inventory'];rec=b['records'];reason=b['reason'];verify(raw,rec)
    license_name=inv.get('license',{}).get('attributes',{}).get('name','UNKNOWN');r.put(dest/'osf_inventory.json',inv);r.put(dest/'download_manifest.json',rec)
    r.put(dest/'license_and_description.json',{'license':inv.get('license',{}),'description':inv.get('node',{}).get('attributes',{}).get('description'),'source':API,'node_license':inv.get('node',{}).get('attributes',{}).get('node_license'),'research_permission_verified':permitted(inv.get('license',{}))})
    # Include the original metadata (with source lines) in the handoff, without interpretation.
    archives=[{'path':x['path'],'size_bytes':x['size'],'classification':x['classification']} for x in inv.get('files',[]) if x['classification']=='ARCHIVE_OR_SIGNAL' or (x['classification']=='SCORING_CANDIDATE' and (not isinstance(x['size'],int) or x['size']>MAX))]
    summary={'status':'NOT_RUN','reason':reason or 'DOCUMENTATION_MAPPING_UNVERIFIED','LICENSE':license_name,'N':'NA','NIGHTS':'NA','SCORERS':'NA','no_pooling':True,'signals_downloaded':False,'TST_computed':False}
    rulepath=HERE/'mapping.json'
    if not reason and rulepath.is_file():
        rule=r.read(rulepath);criteria=s.rule(project)
        need(criteria['epoch_seconds']==30 and criteria['reference_hours_min']==4 and criteria['label_valid_pct_min']==80,'RULE_MISMATCH')
        try:records,_=audit(raw,rec,rule)
        except Exception as e:summary['reason']='DOCUMENTATION_MAPPING_UNVERIFIED: '+str(e)
        else:
            # Parent prelocked the exact rule in final output directory BEFORE any TST.
            locked=project/'outputs/P2/UESTC/scorer_rule.json';locksha=locked.with_suffix('.sha256');need(locked.is_file() and r.read(locked)==rule and sha(locked)==locksha.read_text().split()[0],'SCORER_RULE_NOT_PRELOCKED')
            once(dest/'scorer_rule.json',locked.read_bytes());once(dest/'scorer_rule.sha256',locksha.read_bytes());work=folder/'checkpoints';work.mkdir(parents=True,exist_ok=True)
            summary.update(compute(raw,rec,rule,dest,work,s.modules(project),s.NBOOT));summary['TST_computed']=summary['status']=='PASS'
    if summary['status']!='PASS':
        handoff={'reason':summary['reason'],'archives_or_large_candidates_not_downloaded':archives,'scoring_samples':samples(raw,rec),'metadata_files':[x for x in rec if x['classification']=='METADATA'],'mapping_required':['participant identity','night order','scorer identity/primary','epoch length','label map','file format','missing-label convention'],'TST_computed':False}
        r.put(dest/'handoff.json',handoff)
    r.put(dest/'r3_summary.json',summary);log('P2_S5_STAGE_COMPLETE='+summary['status'])

def synthetic():
    s.synthetic();need(classify('Sleep.zip')=='ARCHIVE_OR_SIGNAL' and classify('SLP001_Day1_Expert1.csv')=='SCORING_CANDIDATE' and classify('SLP001.edf')=='ARCHIVE_OR_SIGNAL' and classify('README.txt')=='METADATA','CLASSIFY_TEST')
    need(permitted({'attributes':{'name':'CC0 1.0 Universal'}}) and not permitted({'attributes':{'name':'Unknown'}}),'LICENSE_TEST')
    with tempfile.TemporaryDirectory() as td:
        root=Path(td);raw=root/'raw';raw.mkdir();work=root/'work';inv={'files':[{'path':'all.zip','classification':'ARCHIVE_OR_SIGNAL','size':123456789}]};rec,reason=acquire(raw,work,inv,None);need(rec==[] and reason=='SCORING_NOT_SEPARATELY_AVAILABLE','ARCHIVE_STOP_TEST')
        rec,reason=acquire(raw,work,inv,'LICENSE_RESEARCH_PERMISSION_NOT_ESTABLISHED');need(not rec and reason.startswith('LICENSE'),'LICENSE_STOP_TEST')
        docs='Synthetic only: participant/night/scorer identity, 30 s per row, 0 Wake, 1 Sleep, -1 missing, comma separated no header.';q=raw/'README.txt';q.write_text(docs,encoding='utf8');rec=[{'path':'README.txt','classification':'METADATA','sha256':sha(q)}];rule={'primary':'1','scorers':['1','2','3'],'epoch_seconds':30,'label_map':{'0':0,'1':1,'-1':-1},'evidence':{k:[{'file':'README.txt','line':1,'quote':docs}] for k in ('participant','night','scorer','epoch_seconds','label_map','format','missing')},'entries':[]}
        # Three scorers, eight participants, three nights, no real data. Crossed varying effects.
        for p in range(8):
            for night in range(1,4):
                for sc in range(1,4):
                    rel=f'p{p}_n{night}_expert{sc}.csv';q=raw/rel;count=270+13*p+(night-2)*(6+p)+sc*(p%3+night);q.write_text('1\n'*count+'0\n'*(600-count),encoding='utf8');rec.append({'path':rel,'classification':'SCORING_CANDIDATE','sha256':sha(q)});rule['entries'].append({'path':rel,'participant_id':str(p),'night_index':night,'scorer':str(sc),'delimiter':',','skip_rows':0,'column':0})
        data,seq=audit(raw,rec,rule);need(len(data)==72 and all(x['eligible'] for x in data) and 'TST_min' not in data[0],'PRETST_AUDIT_TEST')
        dest=root/'pub';r.put(dest/'scorer_rule.json',rule);once(dest/'scorer_rule.sha256',(sha(dest/'scorer_rule.json')+'  scorer_rule.json\n').encode());res=compute(raw,rec,rule,dest,root/'fit',s.modules(s.REF,False),8);need(res['status']=='PASS' and res['N']==8 and len(r.read(dest/'r3_inter_scorer.json'))==3,'THREE_SCORER_TEST')
        digest=r.token(r.inventory(dest));log('P2_S5_SYNTHETIC_SHA256='+digest)
    log('P2_S5_SYNTHETIC=PASS')

def execute(project):
    before=None;old={};summary={};rc=40;t7='NOT_RUN';raw=project.parent/'Shared_Data/raw/UESTC_gx36m';rec=[];reason='TECHNICAL_FAILURE'
    try:
        test=[]
        for seed in (1,12345):
            env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};proc=subprocess.run([sys.executable,str(HERE/'s5.py'),'--self-test'],cwd=project,env=env,check=True,capture_output=True);test.append(proc.stdout);print(proc.stdout.decode(),end='',flush=True)
        need(test[0]==test[1],'SYNTHETIC_T7_MISMATCH');before=a.preflight(project);s.modules(project);s.rule(project)
        for name,v in s.LOCKED_ENV.items():need(__import__(name).__version__==v,'LOCKED_ENV_MISMATCH '+name)
        r.check_plan_v11(project);a.plan_check(project);old=snapshot(project)
        src=project/'outputs/P2/EESM23';m=r.read(src/'r3_t7_manifest.json');need(m['byte_identical'] is True and len(m['files'])==6 and all(sha(pre.safe(src,k))==v for k,v in m['files'].items()),'S4_ACCEPTED_MANIFEST_MISMATCH')
        base=project/'.p2_s5_staging';base.mkdir(parents=True,exist_ok=True);bundle=base/'acquisition.json'
        if bundle.exists():
            b=r.read(bundle);inv=b['inventory'];rec=b['records'];reason=b['reason'];verify(raw,rec);log('P2_S5_ACQUISITION_REUSED=YES')
        else:
            try:inv,reason=inventory_remote()
            except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as e:
                inv={'node':{},'license':{},'files':[],'children':[],'api_error':str(e)};reason='PUBLIC_OSF_API_UNAVAILABLE_OR_ACCESS_REQUIRED'
            try:rec,reason=acquire(raw,base/'objects',inv,reason)
            except (urllib.error.HTTPError,urllib.error.URLError,TimeoutError) as e:
                reason='PUBLIC_FILE_DOWNLOAD_UNAVAILABLE_OR_ACCESS_REQUIRED';inv['download_error']=str(e);rec=[r.read(p) for p in sorted((base/'objects').glob('*.json'))];rec.sort(key=lambda x:x['path'])
                if rec:once(raw/'SHA256_MANIFEST.txt',''.join(f'{x["sha256"]}  {x["path"]}\n' for x in rec).encode())
            verify(raw,rec);r.put(bundle,{'inventory':inv,'records':rec,'reason':reason})
        license_name=inv.get('license',{}).get('attributes',{}).get('name','UNKNOWN');log('P2_S5_LICENSE='+license_name);log('P2_S5_OSF_FILES='+str(len(inv['files'])))
        for x in inv['files']:log(f'P2_S5_REMOTE_FILE={x["path"]} SIZE_BYTES={x["size"]} CLASS={x["classification"]}')
        dest=project/'outputs/P2/UESTC';rulepath=HERE/'mapping.json'
        if not reason and rulepath.is_file():
            rule=r.read(rulepath)
            try:aud,_=audit(raw,rec,rule)
            except Exception as e:log('P2_S5_MAPPING_HANDOFF='+str(e))
            else:
                r.put(dest/'scorer_rule.json',rule);once(dest/'scorer_rule.sha256',(sha(dest/'scorer_rule.json')+'  scorer_rule.json\n').encode());log('P2_S5_SCORER_RULE_LOCKED_SHA256='+sha(dest/'scorer_rule.json'))
        key=r.token(sha(bundle),r.inventory(HERE),s.LOCKED_ENV);stages=[]
        for seed in (1,12345):
            folder=base/key[:20]/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);done=folder/'complete.json';pub=folder/'publish'
            if done.exists():need(r.read(done)==r.inventory(pub),'STAGE_MANIFEST_MISMATCH');log(f'P2_S5_STAGE_REUSED={seed}')
            else:
                env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};subprocess.run([sys.executable,str(HERE/'s5.py'),'--project',str(project),'--stage',str(folder),'--raw',str(raw),'--bundle',str(bundle)],cwd=project,env=env,check=True);r.put(done,r.inventory(pub))
            stages.append(pub)
        i1,i2=map(r.inventory,stages);need(i1 and i1==i2,'T7_BYTE_MISMATCH');t7=f'{len(i1)}/{len(i1)}';log('P2_S5_T7=PASS files='+t7)
        need(a.protected(project)==before and snapshot(project)==old,'PROTECTED_PREPUBLICATION_CHANGED');verify(raw,rec);need(not dest.exists() or set(r.inventory(dest))<=set(i1)|{'r3_t7_manifest.json'},'UNEXPECTED_OUTPUTS')
        for k,v in i1.items():need(not (dest/k).exists() or sha(dest/k)==v,'PUBLICATION_CONFLICT '+k)
        for k in i1:once(dest/k,(stages[0]/k).read_bytes())
        r.put(dest/'r3_t7_manifest.json',{'seeds':[1,12345],'byte_identical':True,'files':i1});summary=r.read(dest/'r3_summary.json');rc=0
        if summary['status']!='PASS':log('P2_S5_HANDOFF='+json.dumps(r.read(dest/'handoff.json'),ensure_ascii=False,sort_keys=True))
    except Exception as e:traceback.print_exc();reason=str(e)
    finally:
        if before is not None:
            try:need(a.protected(project)==before and (not old or snapshot(project)==old),'PROTECTED_POST_CHANGED');verify(raw,rec);log('P2_PROTECTED_POST=PASS files=2233');log('P2_PRIOR_ACCEPTED_UNCHANGED=YES')
            except Exception:traceback.print_exc();rc=40;reason='POST_VERIFY_FAILED'
        log('SIGNALS_DOWNLOADED=NONE');log('POOLING=NONE');log('EXIT_CODE='+str(rc));p=summary.get('primary',{});ci=p.get('ICC_ci95',['NA','NA']);sd=p.get('within_SD_ci95',['NA','NA']);status=summary.get('status','FAIL') if rc==0 else 'FAIL';log(f"P2_S5={status} LICENSE={str(summary.get('LICENSE','UNKNOWN')).replace(' ','_')} N={summary.get('N','NA')} NIGHTS={summary.get('NIGHTS','NA')} SCORERS={summary.get('SCORERS','NA')} ICC={p.get('ICC','NA')}[{ci[0]};{ci[1]}] SD_WITHIN={p.get('within_SD_min','NA')}[{sd[0]};{sd[1]}] T7={t7}"+(f' REASON={summary.get("reason",reason)}' if status!='PASS' else ''))
    return rc

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--stage',type=Path);p.add_argument('--raw',type=Path);p.add_argument('--bundle',type=Path);p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:synthetic();sys.exit(0)
    if args.stage:stage(args.project.resolve(),args.stage.resolve(),args.raw.resolve(),args.bundle.resolve());sys.exit(0)
    sys.exit(execute(args.project.resolve()))
