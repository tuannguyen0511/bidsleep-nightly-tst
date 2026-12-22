import os,sys,json,csv,subprocess,importlib.util,traceback
from pathlib import Path
import numpy as np
PROJECT='NCHU_5090_A02'; ORDER=PROJECT+'-R6B-S2B'; BASE='outputs/R6B_slamss_tst'
def need(x,m):
    if not x: raise RuntimeError(m)
def load(p,name):
    spec=importlib.util.spec_from_file_location(name,p); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
def calculate(ref,rows):
    ns=ref.ns; by={}
    for r in rows:
        p=r['participant_id']; n=int(r['night_index']); need(n not in by.setdefault(p,{}),'DUPLICATE'); by[p][n]=r
    need(set(by)==set(ns['by']) and sum(map(len,by.values()))==237,'COHORT')
    W={v:{} for v in ('WIN','LAB')}
    for p in sorted(by):
        rr=[by[p][n] for n in sorted(by[p])]; need(sorted(by[p])==[int(x['night_index']) for x in ns['by'][p]],'NIGHT_KEYS')
        for col,key in [('TST_EEG_min','E'),('TST_M2_min','W')]: need(np.array_equal(np.array([float(x[col]) for x in rr]),ns[key][p]),'REFERENCE_REPLAY')
        for v in W:
            a=np.array([float(x['TST_SLAMSS_'+v+'_min']) for x in rr]); need(np.isfinite(a).all() and (a>=0).all() and (a*2==np.floor(a*2)).all(),'TST_VALUES'); W[v][p]=a
    out={v:ref.endpoints(W[v]) for v in W}; del out['LAB']['all_subsets_ge4']
    loa={}
    for v,w in [('WIN',W['WIN']),('LAB',W['LAB']),('M2',ns['W'])]:
        e=np.array([w[p][:3].mean() for p in ns['ids']])-ns['ref']; mu=float(e.mean()); sd=float(e.std(ddof=1)); loa[v]=dict(n=41,mean_error=mu,sd=sd,loa_lower=mu-1.96*sd,loa_upper=mu+1.96*sd)
    c=out['WIN']['contrasts']; reading={k:'MET' if b else 'NOT_MET' for k,b in [('A',c['W3_S - E3']['hi']<15),('B',c['W3_S - W3_M2']['hi']<0),('C',c['W3_S - CONST']['hi']<0)]}
    return out,loa,reading
def run(root,dest,source):
    base=root/BASE; s1=load(base/'r6b_s1.py','s1'); sha=s1.sha; jr=s1.jr
    need(sha(base/'r6b_s1.py')=='99afa67d6238796e9af4d3ed92c94031573532fb35adafb4d3cf1247beba634a','S1_CODE')
    need(sha(base/'r6b_s2a.py')=='dc94dcc94ab09fe566fdcccf14e08a779dea6ac064ae443f6283947879f6cbe6','S2A_CODE')
    a=jr(base/'S1/s1_result.json'); b=jr(source/'s2a_result.json'); need(a['status']==b['status']=='PASS' and a['project']==b['project']==PROJECT and a['order']==PROJECT+'-R6B-S1' and b['order']==PROJECT+'-R6B-S2A','PRIOR_GATE'); need(jr(root/'outputs/R6A_slamss/r6a_result.json')['GATE']=='PASS','R6A_GATE')
    need(sha(source/'s2a_nights.csv')==b['night_csv_sha256'],'NIGHT_HASH'); need(all(sha(base/'S1'/p)==h for p,h in b['S1_sha256'].items()),'S1_HASH')
    before,_=s1.snapshot(root); need(all(before.get(p)==h for prior in (a,b) for p,h in prior['protected_sha256'].items()),'PROTECTED_BASELINE')
    sealed={str(p):sha(p) for d in (base/'S1',source) for p in sorted(d.iterdir()) if p.is_file()}
    for p,h in a['input_sha256'].items(): need(sha(root/p)==h,'INPUT_HASH '+p)
    refpath=base/'r6b_endpoints_reference.py'
    for p,h in PINS.items(): need(sha(root/p)==h,'PIN '+p)
    proc=subprocess.run([sys.executable,'-I','-B',str(refpath),str(root)],capture_output=True,text=True,check=True); print(proc.stdout,end=''); need(proc.stdout.splitlines()[-1]=='SKELETON_REPLAY=35/35','SKELETON_REPLAY')
    old=sys.argv; sys.argv=[str(refpath),str(root)]
    try: ref=load(refpath,'director_reference')
    finally: sys.argv=old
    out,loa,reading=calculate(ref,s1.rows(source/'s2a_nights.csv'))
    after,_=s1.snapshot(root); need(before==after and all(sha(Path(p))==h for p,h in sealed.items()),'PROTECTED_CHANGED')
    def fmt(x,k='estimate'): return f"{x[k]}[{x['lo']};{x['hi']}]"
    w=out['WIN']; c=w['contrasts']; line=f"R6B_S2B=PASS REPLAY=35/35 MAE_W3_WIN={w['MAE']['W3_S']['estimate']} D3_WIN={fmt(c['W3_S - E3'])} D3_LAB={fmt(out['LAB']['contrasts']['W3_S - E3'])} VS_M2_WIN={fmt(c['W3_S - W3_M2'])} VS_CONST_WIN={fmt(c['W3_S - CONST'])} R2_WIN={fmt(w['main_41']['R2_calibrated'])} D3_ALLSUBSETS_WIN={fmt(w['all_subsets_ge4'],'diff')} READ_A={reading['A']} READ_B={reading['B']} READ_C={reading['C']} PROTECTED={len(before)}/{len(before)}"
    labels={'WIN':'SLAMSS_IFS_REIMPL_WATCH_WINDOW','LAB':'SLAMSS_IFS_REIMPL_REFERENCE_CONDITIONAL'}
    payload=dict(project=PROJECT,order=ORDER,status='PASS',classification='EXPLORATORY_POST_HOC_AFTER_EXTERNAL_REVIEW',labels=labels,endpoints=out,loa=loa,reading=reading,training_seed='SINGLE_TRAINING_SEED',DECISIONS_TAKEN=['Director reference unchanged; R2 calibrated and r raw. LAB all-subsets not reported. LoA uses sample SD. S2A night CSV verified against its seal.'],S2A_sha256={p.name:sha(p) for p in sorted(source.iterdir()) if p.is_file()},protected_sha256=before,final_line=line)
    dest.mkdir(parents=True,exist_ok=False)
    with (dest/'r6b_result.json').open('x',encoding='utf-8') as f: json.dump(payload,f,sort_keys=True,indent=2,allow_nan=False)
    with (dest/'r6b_tables.csv').open('x',encoding='utf-8',newline='') as f:
        wr=csv.writer(f); wr.writerow(['variant','metric','estimate','lo','hi','details_json'])
        def emit(v,k,d):
            if isinstance(d,dict) and ('estimate' in d or 'diff' in d): wr.writerow([v,k,d.get('estimate',d.get('diff')),d.get('lo'),d.get('hi'),json.dumps(d,sort_keys=True)])
            elif isinstance(d,dict):
                for n,x in sorted(d.items()): emit(v,k+'/'+n,x)
            else: wr.writerow([v,k,d,'','',''])
        for v,d in out.items(): emit(labels[v],'endpoint',d)
        for v,d in loa.items(): emit(labels.get(v,v),'LoA',d)
    with (dest/'r6b_summary.md').open('x',encoding='utf-8') as f: f.write(f'PROJECT={PROJECT}\nORDER={ORDER}\nSINGLE_TRAINING_SEED\n{line}\n'+json.dumps(dict(endpoints=out,loa=loa,reading=reading,labels=labels,DECISIONS_TAKEN=payload['DECISIONS_TAKEN']),sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(line,flush=True)
PINS={'outputs/R4_posthoc_comparators/r4.py': 'f6aae6900c1dd6cdd54143059ff64e47a564f3557c05a35682e49f914fe83fb6', 'outputs/R4_posthoc_comparators/r4_result.json': 'ed7c0bac061c85325b77aeb86713aef8794b94c4bd98a377b62a072cc78b9b57', 'outputs/R5A_information_test/r5a.py': '9e257deeb2b525c3ba5530bc9fa2d126953ecab780ad3be54a775230293df25e', 'outputs/R5A_information_test/r5a_result.json': '2cb67bd5380cb53d12ec4c59cf7e19f504bdd79d784b3e0fb3abd0f4b7627fe8', 'outputs/R6B_slamss_tst/r6b_endpoints_reference.py': 'dd93de2ad2846aaf4ba77b2c15806a601c2357d3c19558afd705b694efe895e2'}
if __name__=='__main__':
    try:
        root=Path.cwd().resolve(); need(root.name==PROJECT,'ROOT'); need(Path(sys.executable).resolve()==(root/'.venv_t02/Scripts/python.exe').resolve(),'INTERPRETER'); need(sys.dont_write_bytecode and sys.flags.isolated and all(os.environ.get(k)=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')),'ENV'); base=root/BASE; need(not (base/'S2B').exists(),'OUTPUT_EXISTS'); run(root,base/'S2B',base/'S2A')
    except Exception:
        traceback.print_exc(); print('R6B_S2B=FAIL',flush=True); sys.exit(1)
