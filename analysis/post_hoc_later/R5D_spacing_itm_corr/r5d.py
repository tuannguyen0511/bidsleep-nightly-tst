"""PROJECT=NCHU_5090_A02 ORDER=NCHU_5090_A02-R5D. Read-only exploratory analysis."""
import argparse, csv, datetime as dt, hashlib, importlib.util, json, math, os, re, subprocess, sys
from pathlib import Path
import numpy as np
PROJECT='NCHU_5090_A02'; ORDER=PROJECT+'-R5D'
LABEL='EXPLORATORY_POST_HOC_AFTER_EXTERNAL_REVIEW'; SEED=20261121; B=2000; TOL=1e-6
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
A='outputs/R5A_information_test/'; F='outputs/R5B_consecutive_nights/'; R='outputs/R4_posthoc_comparators/'; S1='outputs/Q3/S1/'; S2='outputs/Q3/S2/'
GAP=F+'gaps_by_participant.csv'; THREADS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')
# Pinned input manifest follows (generated from supplied context).
EXPECTED = {'outputs/Q3/S1/joins/Bidslab17_night03.npz': '8903fa2dd975474e7d9fae21229d1a7b069e5ff99398a23974dfa8d7f02df260', 'outputs/Q3/S1/joins/Bidslab31_night03.npz': '1a6ce6a2601f047f299169006a78feb8ab4c62834c509aa988b7f41521aaf09b', 'outputs/Q3/S1/joins/Bidslab31_night05.npz': '9022d3159e194bc6bce41e10e15544393c50d7e247e214607cc38e923de12ecc', 'outputs/Q3/S1/joins/Bidslab41_night04.npz': '96a2d67292097e3f8685b1e268f92d52032ad6240b10dbd773ac03f28236ca13', 'outputs/Q3/S1/joins/Bidslab56_night04.npz': '1be971e10a59c5362fd5028b06b823eac8f49a454544036bb164415da55f9a61', 'outputs/Q3/S1/old_new_nights.csv': 'd6f187f4a9d439442f3947bb4bf95934603a4e5536cdce9f2c764569f78f7c50', 'outputs/Q3/S2/bootstrap_draws_primary.csv': '228293354f9bc8641e0d5e4ecbbeee65b60a653e157708a3dc26cd619cc1df6c', 'outputs/Q3/S2/per_night_errors.csv': '68b3d126959ac44ffd7aa352bd57d55b8db7df0e4d5d4804b5e282bb59d3a2d8', 'outputs/Q3/S2/per_person_errors.csv': '398e20a0bca3d2012328eb93e2160f554944be1ff92edac1167d3fbb62fad697', 'outputs/R4_posthoc_comparators/r4.py': 'f6aae6900c1dd6cdd54143059ff64e47a564f3557c05a35682e49f914fe83fb6', 'outputs/R4_posthoc_comparators/r4_result.json': 'ed7c0bac061c85325b77aeb86713aef8794b94c4bd98a377b62a072cc78b9b57', 'outputs/R5A_information_test/r5a.py': '9e257deeb2b525c3ba5530bc9fa2d126953ecab780ad3be54a775230293df25e', 'outputs/R5A_information_test/r5a_result.json': '2cb67bd5380cb53d12ec4c59cf7e19f504bdd79d784b3e0fb3abd0f4b7627fe8', 'outputs/R5B_consecutive_nights/r5b.py': '06be4ad12fa1a73d04a8c8f1db994673e771f7ddacebcb2f288841641db97bcc', 'outputs/R5B_consecutive_nights/r5b_result.json': '30d9da557a8ee7d70b6e6580ec92d8da99f52f58c776b5cfe10a0d09ac63f1e9', 'outputs/R5B_consecutive_nights/r5b_tables.csv': 'cd01fb7371162ee2f714b5aef960830f315119ba5907b83125c54d892a82386c', 'outputs/T02/split_manifest.csv': '8a7310d61d950c89fdafe7b14cf781d39836ba62ee65319b6806208857d86ecd', 'src/q3/__init__.py': '7ba9d1fa066ac2f2fca5936930fd03f71dd794443a7f882833ddbdd5df78ef59', 'src/q3/q3_s1.py': 'cd202fae507d157ecfebf2fdd0814eeb94dc4b3cb75d63671013e12dec61006f', 'src/q3/q3_s2.py': 'beff33fef7cf78eb554fab0bddbe314408ae9405d1d57827e34afa34feb5f569', 'src/q3/q3_s3.py': 'afdbb81143eaa002cbd69021df36c8230dcbb9375e6313c288c8a94da9db4a4f', 'src/q3/q3_s4a.py': '3acbb888be3f7ed28a17eb98d2ddb4e03777a06d879731ab33c5ef32c02a1fd7', 'src/q3/q3_s4b.py': 'bcb724b5a1d93c330026fd34fdd1d7e62539123e18dc2b46c5adb4746a8a1d18'}
DECISIONS=[
 'Replay uses full-precision accepted JSON values (1e-6); order values are checked at their stated three-decimal precision.',
 'Positive gap values come from the actual R5B gap CSV after verification against all eligible window timestamps. The largest-gap tie rule is stable accepted participant order; no ties at the removal boundary in the supplied context.',
 'R4/R5A resampling: main uses original R4 IDX; restricted cohorts use the R4 draws(n) generator restarted with the same seed, not filtered variable-length resamples.',
 'SD and Bland–Altman limits use sample SD (ddof=1); bootstrap duplicates count as sampled participants; percentile CIs conditional on fixed predictions.',
 'R5A calibrated predictions reconstructed from stored fold coefficients, no refit. R5B failed-night EEG TST uses accepted imputed rows, verified against pinned native expert labels on PC.',
 'ITMMAX: choose a common sign for all failed predictor nights of a participant to maximize absolute mean error; ties choose plus; target-only failed watch values do not enter predictions (plus by convention). No clipping to physiological range because ORDER specifies EEG +/- M.',
 'Complete-case training constant recomputed using remaining eligible main participants outside each test fold; entry/exit counts relative to original main and restored ITM cohort.',
 'Zou CI is Pearson only; Spearman difference uses paired bootstrap with average ranks recomputed in each draw. Undefined bootstrap correlations are counted, not redrawn.',
 'T7 uses isolated controller (-I -B); effective seed workers use -B -s -P with scrubbed PYTHON* environment, following R5B precedent and explicit T7 -B requirement; -I would ignore PYTHONHASHSEED.' ]

def req(ok,msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1048576),b''): h.update(c)
    return h.hexdigest()
def read(rel): return json.loads((ROOT/rel).read_text(encoding='utf-8-sig'))
def rows(rel):
    with (ROOT/rel).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def write(p,s):
    with p.open('x',encoding='utf-8',newline='\n') as f:f.write(s)
def dump(p,obj):write(p,json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n')
def eq(a,b,label):req(np.isfinite(a) and np.isfinite(b) and abs(a-b)<=TOL,'REPLAY_MISMATCH '+label+f' actual={a} expected={b}')
def match(a,b,label):
    for k in ('estimate','lo','hi'):eq(a[k],b[k],label+'/'+k)
def draw(n):return np.random.default_rng(SEED).integers(0,n,size=(B,n))
def group_draw(sel):
    """Indices local to a selected participant array; never resample full cohort then filter."""
    return draw(len(sel))
def stat(v,s):
    s=np.asarray(s,float);f=s[np.isfinite(s)];req(len(s)==B and np.isfinite(v) and len(f)>0,'undefined metric')
    l,h=np.percentile(f,[2.5,97.5]);return dict(estimate=float(v),lo=float(l),hi=float(h),undefined_draws=int(B-len(f)))
def mean(v,ix):return stat(v.mean(),v[ix].mean(axis=1))
def sd(v,ix):return stat(v.std(ddof=1),v[ix].std(axis=1,ddof=1))
def eval_mae(w,e,c,t,ix):
    er={k:abs(v-t) for k,v in [('W3',w),('E3',e),('NULL_target_mean',c)]}
    return {'n':len(t),'mae':{k:mean(v,ix) for k,v in er.items()},'contrasts':{a+' - '+b:mean(er[a]-er[b],ix) for a,b in [('W3','E3'),('W3','NULL_target_mean'),('E3','NULL_target_mean')]}}
def ols(x,y):
    xc=x-x.mean(axis=-1,keepdims=True);yc=y-y.mean(axis=-1,keepdims=True);den=(xc*xc).sum(axis=-1)
    with np.errstate(divide='ignore',invalid='ignore'): b=np.where(den>0,(xc*yc).sum(axis=-1)/den,np.nan)
    a=y.mean(axis=-1)-b*x.mean(axis=-1);return a,b
def fit(x,y,ix):
    a,b=ols(x,y);aa,bb=ols(x[ix],y[ix]);req(np.isfinite(aa).all() and np.isfinite(bb).all(),'undefined OLS bootstrap');return {'intercept':stat(a,aa),'slope':stat(b,bb)},(a,b,aa,bb)
def corr_rows(x,y):
    xc=x-x.mean(axis=-1,keepdims=True);yc=y-y.mean(axis=-1,keepdims=True);den=np.sqrt((xc*xc).sum(axis=-1)*(yc*yc).sum(axis=-1))
    with np.errstate(divide='ignore',invalid='ignore'): return np.where((den>0)&(np.ptp(x,axis=-1)>0)&(np.ptp(y,axis=-1)>0),np.clip((xc*yc).sum(axis=-1)/den,-1,1),np.nan)
def corr_draw(x,y,ix,spearman=False):
    x=np.vstack((x,x[ix]));y=np.vstack((y,y[ix]));
    if spearman:
        # Same average-rank rule as accepted R5A, including bootstrap ties.
        def ranks(a):return 1+(a[:,:,None]>a[:,None,:]).sum(axis=2)+.5*((a[:,:,None]==a[:,None,:]).sum(axis=2)-1)
        x=ranks(x);y=ranks(y)
    v=corr_rows(x,y);return v[0],v[1:]
def zou(r1,r2,r12,n):
    # Zou (2007), Psychological Methods 12:399-413, doi:10.1037/1082-989X.12.4.399.
    # Overlapping correlations: r1=r(E,T), r2=r(W,T), r12=r(E,W).
    # Fisher intervals l_i,u_i; covariance correlation c below.
    # L=d-sqrt((r1-l1)^2+(u2-r2)^2-2*c*(r1-l1)*(u2-r2));
    # U=d+sqrt((u1-r1)^2+(r2-l2)^2-2*c*(u1-r1)*(r2-l2)).
    req(n>3 and np.all(np.abs([r1,r2,r12])<1),'ZOU boundary correlation')
    z=1.959963984540054/np.sqrt(n-3)
    l1,u1=np.tanh(np.arctanh(r1)+np.array([-z,z]));l2,u2=np.tanh(np.arctanh(r2)+np.array([-z,z]))
    c=(r12*(1-r1*r1-r2*r2)-.5*r1*r2*(1-r1*r1-r2*r2-r12*r12))/((1-r1*r1)*(1-r2*r2))
    req(abs(c)<=1+1e-10,'ZOU invalid correlation covariance');c=np.clip(c,-1,1);d=r1-r2
    return float(d-np.sqrt(max(0,(r1-l1)**2+(u2-r2)**2-2*c*(r1-l1)*(u2-r2)))),float(d+np.sqrt(max(0,(u1-r1)**2+(r2-l2)**2-2*c*(u1-r1)*(r2-l2))))
def max_sign(w,e,failed,ref,M):
    base=w.copy();base[failed]=e[failed];d=base[:3].mean()-ref;sgn=1 if d>=0 else -1
    out=base.copy();out[failed & (np.arange(len(w))<3)]+=sgn*M;out[failed & (np.arange(len(w))>=3)]+=M
    return out

def synthetic():
    x=np.arange(9,dtype=float);a,b=ols(x,7-2.5*x);req(abs(a-7)<1e-12 and abs(b+2.5)<1e-12,'SYNTH_OLS')
    rng=np.random.default_rng(712);ncase=100
    for j in range(ncase):
        e=rng.uniform(100,500,6);w=e+rng.normal(0,20,6);f=np.zeros(6,bool);f[j%3]=True;f[(j+1)%3]=j%2==0;f[4]=True;t=e[3:].mean();m=200.
        out=max_sign(w,e,f,t,m);base=w.copy();base[f]=e[f];plus=base.copy();minus=base.copy();plus[f]+=m;minus[f]-=m
        req(abs(out[:3].mean()-t)>abs(base[:3].mean()-t) and abs(abs(out[:3].mean()-t)-max(abs(plus[:3].mean()-t),abs(minus[:3].mean()-t)))<1e-10,'SYNTH_SIGN')
    # Known positive-definite population correlation matrix, 5000 independent n=41 samples.
    cov=np.array([[1,.46,.30],[.46,1,.65],[.30,.65,1.]])
    rng=np.random.default_rng(123406);count=0;N=5000
    for z in rng.multivariate_normal(np.zeros(3),cov,size=(N,41)):
        c=np.corrcoef(z,rowvar=False);l,h=zou(c[0,1],c[0,2],c[1,2],41);count+=l<=.16<=h
    coverage=count/N;req(coverage>=.93,'SYNTH_ZOU coverage='+str(coverage))
    sel=np.array([2,5,8,10,12,14,20,25,27,30]);ix=group_draw(sel);actual=sel[ix];req(set(actual.ravel())==set(sel) and actual.shape==(B,len(sel)),'SYNTH_GROUP')
    return {'OLS':'PASS','SIGN':'PASS','ZOU':'PASS','ZOU_MC_n':41,'ZOU_MC_cohorts':N,'ZOU_MC_coverage':coverage,'GROUP':'PASS'}

def scopes(rel):
    p=rel.lower().split('/');s=set()
    for part in p:
        for name in ('r1_revision','q3','p2','r4','r5a','r5b','r5c'):
            if re.match('^'+name+r'(?:$|[_-])',part):s.add(name)
        if part.startswith('t0'):s.add('t0*')
        if re.match(r'^review_v[1-7](?!\d)',part):s.add('review')
        if part in ('release','releases','releases_context'):s.add('release')
    if p[0]=='plan' and any(k.startswith('protocol_a02_v') for k in p[1:]):s.add('protocol')
    if 'manuscript' in p and any(re.match(r'^sleepmed_v(?:1[01]|[1-9])(?!\d)',k) for k in p):s.add('manuscript')
    return s

def snapshot():
    out={};cov={k:0 for k in ('r1_revision','t0*','q3','p2','r4','r5a','r5b','r5c','protocol','manuscript','review','release')}
    for base,dirs,files in os.walk(ROOT,followlinks=False):
        p=Path(base);dirs[:]=sorted(d for d in dirs if p/d!=HERE and d!='.git' and not d.startswith('.venv'))
        for d in dirs:req(not ((p/d).is_symlink() and scopes((p/d).relative_to(ROOT).as_posix())),'protected symlink directory')
        for f in sorted(files):
            q=p/f;rel=q.relative_to(ROOT).as_posix();g=scopes(rel)
            if g:
                req(q.is_file() and not q.is_symlink(),'protected nonregular '+rel);out[rel]=sha(q)
                for k in g:cov[k]+=1
    return out,cov

def preflight():
    req(ROOT.name==PROJECT and HERE.name=='R5D_spacing_itm_corr','PROJECT/PATH mismatch')
    req(Path(sys.executable).resolve()==(ROOT/'.venv_t02/Scripts/python.exe').resolve(),'wrong Python executable')
    req(sys.dont_write_bytecode and all(os.environ.get(k)=='1' for k in THREADS),'environment mismatch')
    missing=[p for p in [*EXPECTED,GAP] if not (ROOT/p).is_file()];req(not missing,'MISSING_INPUT='+','.join(missing))
    hashes={p:sha(ROOT/p) for p in sorted([*EXPECTED,GAP])};req(all(hashes[p]==v for p,v in EXPECTED.items()),'INPUT_SHA_MISMATCH='+','.join(p for p,v in EXPECTED.items() if hashes[p]!=v))
    req(all(not (ROOT/p).is_symlink() for p in hashes),'input symlink');return hashes

def compute(hashes):
    tests=synthetic();print('SYNTHETIC=PASS 4/4',flush=True)
    rb=read(F+'r5b_result.json');ra=read(A+'r5a_result.json');req(rb['project_id']==ra['project_id']==PROJECT and rb['order_id']==PROJECT+'-R5B' and ra['order_id']==PROJECT+'-R5A','source identity')
    spec=importlib.util.spec_from_file_location('r5a_verified',ROOT/(A+'r5a.py'));mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    ns=mod.replay(hashes);ids=ns['ids'];E=ns['E'];W=ns['W'];fold=ns['fold'];pred=ns['pred'];t=ns['ref'];w=pred['W3'];e=pred['E3'];c=pred['NULL_target_mean'];ix=ns['IDX'];req(np.array_equal(ix,draw(41)),'R4 draws mismatch')
    nk={(r['participant_id'],int(r['night_index'])):r for r in rows(S2+'per_night_errors.csv')}; cr=rows(S1+'old_new_nights.csv');ck={(r['participant_id'],int(r['night_index'])):r for r in cr};req(len(ck)==len(cr) and len(nk)==237,'night keys')
    elig=lambda r:r['valid_expert']=='YES' and r['new_no_window']=='0' and r['new_window_overlap']=='0'
    req({k for k,r in ck.items() if elig(r)}==set(nk)=={k for k,r in ck.items() if r['new_eligible_expert']=='1'},'eligibility replay')
    def stamp(s):
        a=dt.datetime.fromisoformat(s.replace('Z','+00:00'));req(a.utcoffset()==dt.timedelta(0),'non-UTC');return a
    expected_gap_rows=[];gaps={}
    for p in sorted(ns['by']):
        v=ns['by'][p];ts=[stamp(ck[(p,int(r['night_index']))]['new_window_start_utc']) for r in v]
        for j,(r,tm) in enumerate(zip(v,ts)):
            g=(tm-ts[j-1]).total_seconds()/86400 if j else None
            if j: req(g>0,'nonpositive gap')
            if j==3:gaps[p]=g
            expected_gap_rows.append((p,int(r['night_index']),j+1,tm,g,g if j==3 else None))
    gr=rows(GAP);req(len(gr)==len(expected_gap_rows),'GAP rows count')
    for r,(p,n,j,tm,g,g34) in zip(gr,expected_gap_rows):
        req((r['participant_id'],int(r['night_index']),int(r['eligible_rank']),stamp(r['start_utc']))==(p,n,j,tm),'GAP row key/timestamp mismatch')
        for k,v in [('gap_from_previous_days',g),('gap_3_to_4_days',g34)]:
            if v is None:req(r[k]=='','GAP unexpected value')
            else:eq(float(r[k]),v,'GAP '+k)
        if j==4:gaps[p]=float(r['gap_3_to_4_days'])
    g=np.array([gaps[p] for p in ids]);req(len(g)==41 and sum(g>7.5)==rb['gaps']['gt7_5']==10,'GAP cohort')
    for k,v,rnd in [('median',np.median(g),1.992),('maximum',g.max(),213.059)]:eq(v,rb['gaps'][k],k);req(round(v,3)==rnd,'ORDER gap rounded mismatch')
    replay={}
    for name,sel,rnd in [('G2',g<=2,6.788),('G7',g<=7.5,.054)]:
        a=eval_mae(w[sel],e[sel],c[sel],t[sel],draw(int(sel.sum())));req(a['n']==rb['subsets'][name]['n'],'subset n');v=a['contrasts']['W3 - E3'];match(v,rb['subsets'][name]['contrasts']['W3 - E3'],name);req(round(v['estimate'],3)==rnd,'ORDER rounded '+name);replay[name]=v
    # Confirm R5B tidy CSV agrees with JSON for the required stored replay values.
    tab=rows(F+'r5b_tables.csv');
    for sec,grp,metric,v in [('gaps','','median',rb['gaps']['median']),('gaps','','maximum',rb['gaps']['maximum'])]:
        rr=[r for r in tab if (r['section'],r['group'],r['metric'])==(sec,grp,metric)];req(len(rr)==1,'R5B tidy gap metric');eq(float(rr[0]['value']),v,'R5B tidy '+metric)
    for sec,grp,v in [('subsets','G2/contrasts',rb['subsets']['G2']['contrasts']['W3 - E3']),('subsets','G7/contrasts',rb['subsets']['G7']['contrasts']['W3 - E3']),('ITM','contrasts',rb['ITM']['contrasts']['W3 - E3'])]:
        rr=[r for r in tab if (r['section'],r['group'],r['metric'])==(sec,grp,'W3 - E3')];req(len(rr)==1,'R5B tidy contrast '+grp);match(dict(estimate=float(rr[0]['value']),lo=float(rr[0]['ci_low']),hi=float(rr[0]['ci_high'])),v,'R5B tidy '+grp)
    fail={(r['participant_id'],int(r['night_index'])):r for r in rb['ITM']['imputed']};actual={k for k,r in ck.items() if r['valid_expert']=='YES' and r['new_no_window']=='1'}
    req(len(fail)==5 and set(fail)==actual and not actual&set(nk) and all(ck[k]['new_window_overlap']=='0' for k in fail),'ITM failed list mismatch')
    for k,r in fail.items():
        vals=[float(v['TST_watch_min']) for v in nk.values() if fold[v['participant_id']]!=fold[k[0]]];req(len(vals)==r['training_observed_nights'] and fold[k[0]]==r['outer_fold'],'ITM training cohort');eq(np.mean(vals),r['TST_watch_min'],'ITM imputation')
        rel=S1+f'joins/{k[0]}_night{k[1]:02d}.npz';req(rel in hashes and hashes[rel]==rb['input_sha256'][rel],'ITM label hash')
        with np.load(ROOT/rel,allow_pickle=False) as z: lab=z['native_expert_label'];req(lab.ndim==1 and len(lab)>0 and np.isin(lab,[-1,0,1]).all(),'ITM label schema');eq(.5*np.count_nonzero(lab==1),r['TST_EEG_min'],'ITM native TST')
    by={}
    for k,r in sorted({**nk,**fail}.items()):by.setdefault(k[0],[]).append((k,float(r['TST_watch_min']),float(r['TST_EEG_min']),k in fail))
    req(sum(map(len,by.values()))==242 and len(by)==47,'ITM restored eligibility')
    for r in nk.values():eq(float(r['TST_watch_min'])-float(r['TST_EEG_min']),float(r['error_min']),'nightly signed error')
    M=max(abs(float(r['TST_watch_min'])-float(r['TST_EEG_min'])) for r in nk.values())
    def scenario(mode):
        vals={};excluded=0;target_only=0;predictor_fail=0;retained_nights=0
        for p,v in sorted(by.items()):
            ww=np.array([q[1] for q in v]);ee=np.array([q[2] for q in v]);ff=np.array([q[3] for q in v],bool)
            if mode=='CC' and ff[:3].any():excluded+=1;continue
            retained_nights+=len(v)
            if len(v)<4:continue
            tt=ee[3:].mean();target_only+=int(ff[3:].sum());predictor_fail+=int(ff[:3].sum())
            if mode=='ITM0':ww[ff]=0
            if mode=='ITMMAX':ww=max_sign(ww,ee,ff,tt,M)
            vals[p]=(ww[:3].mean(),ee[:3].mean(),tt)
        ip=list(vals);arr=np.array(list(vals.values()));nn=np.array([np.mean([vals[q][2] for q in ip if fold[q]!=fold[p]]) for p in ip]);out=eval_mae(arr[:,0],arr[:,1],nn,arr[:,2],draw(len(ip)))
        out.update({'entered':len(set(ip)-set(ids)),'left':len(set(ids)-set(ip)),'excluded_participants_all':excluded,'n_eligible_nights':retained_nights,'target_only_failed_nights':target_only,'predictor_failed_nights':predictor_fail,'n_all_participants':len(by)-excluded});return out,ip,vals,nn
    base,ip,vals,nn=scenario('R5B');match(base['contrasts']['W3 - E3'],rb['ITM']['contrasts']['W3 - E3'],'ITM');req(round(base['contrasts']['W3 - E3']['estimate'],3)==-5.309,'ORDER ITM');req(base['n']==rb['ITM']['n'],'ITM n')
    for section in ('mae','contrasts'):
        for k,v in base[section].items():match(v,rb['ITM'][section][k],'ITM '+section+'/'+k)
    for r in rb['ITM']['participants']:
        p=r['participant_id'];req((p in vals)==r['itm_main'],'ITM participant membership')
        if p in vals:
            for k,v in zip(('W3','E3','Ref'),vals[p]):eq(v,r['itm_'+k],'ITM '+k)
            eq(nn[ip.index(p)],r['itm_NULL_target_mean'],'ITM constant')
    replay['ITM']=base['contrasts']['W3 - E3'];sel21=np.array([i for i,p in enumerate(ids) if len(E[p])>=6]);req(len(sel21)==21,'R5A subset size')
    for name,sel,idx,rnd in [('main_41',np.arange(41),ix,(.201,.240)),('ge6_eligible_nights',sel21,draw(21),(.302,.463))]:
        for k,v,rr in [('W3',w,rnd[0]),('E3',e,rnd[1])]:
            a,b=corr_draw(v[sel],t[sel],idx);z=stat(a,b);match(z,ra['cohorts'][name]['correlations'][k+'-Ref']['Pearson'],name+k);req(round(a,3)==rr,'ORDER rounded corr');replay[name+'_'+k]=z
    cal={}
    for k,v in [('W3',w),('E3',e)]:
        coeff=ra['coefficients_by_fold'][k+'_calibrated'];cal[k]=np.array([coeff[str(fold[p])]['a']+coeff[str(fold[p])]['b']*v[i] for i,p in enumerate(ids)])
    si=sel21;idx=draw(21);ae={k:abs(v[si]-t[si]) for k,v in {**cal,'constant':c}.items()};calr={}
    for k in ('E3','W3'):
        v=mean(ae[k]-ae['constant'],idx);match(v,ra['cohorts']['ge6_eligible_nights']['contrasts'][k+'_calibrated - NULL_target_mean'],'R5A calibrated '+k);calr[k+'cal - constant']=v
    v=mean(ae['W3']-ae['E3'],idx);match(v,ra['cohorts']['ge6_eligible_nights']['contrasts']['W3_calibrated - E3_calibrated'],'R5A cal pair');calr['E3cal - W3cal']=mean(ae['E3']-ae['W3'],idx)
    print('REPLAY=PASS R4=PASS R5B=PASS R5A=PASS',flush=True)
    # B
    x=np.log2(g);d=abs(w-t)-abs(e-t);ys={'delta':d,'signed_W3':w-t,'signed_E3':e-t,'signed_constant':c-t,'drift':t-e};fits={k:fit(x,y,ix)[0] for k,y in ys.items()};fw,ww=fit(x,abs(w-t),ix);fe,ee=fit(x,abs(e-t),ix);pr={}
    for day in (1,2,7,30,180):
        xx=np.log2(day);a,b,aa,bb=ww;u,v,uu,vv=ee;pw=a+b*xx;pe=u+v*xx;bw=aa+bb*xx;be=uu+vv*xx;pr[str(day)]={'MAE_W3':stat(pw,bw),'MAE_E3':stat(pe,be),'delta':stat(pw-pe,bw-be)}
    sp=stat(*corr_draw(d,g,ix,True));top=np.argsort(g,kind='stable')[-2:];sel=np.array([i for i in range(41) if i not in top]);sens={k:fit(x[sel],y[sel],draw(39))[0] for k,y in ys.items()}
    sectionB={'n':41,'regressions':fits,'absolute_error_lines':{'W3':fw,'E3':fe},'predicted_at_days':pr,'Spearman_delta_gap':sp,'remove_two_largest':{'n':39,'removed_gap_days':sorted(g[top].tolist()),'regressions':sens}}
    # C
    sectionC={}
    for name,sel in [('ALL',np.arange(41)),('LE7_5',np.flatnonzero(g<=7.5)),('GT7_5',np.flatnonzero(g>7.5))]:
        idx=group_draw(sel);out={'n':len(sel),'signed':{},'Bland_Altman':{}}
        for k,y in [('W3',w-t),('E3',e-t),('constant',c-t)]:
            z=y[sel];out['signed'][k]={'mean':mean(z,idx),'SD':sd(z,idx)}
            if k!='constant':
                mm=z.mean();ss=z.std(ddof=1);bm=z[idx].mean(axis=1);bs=z[idx].std(axis=1,ddof=1);out['Bland_Altman'][k]={'bias':mean(z,idx),'lower_LoA':stat(mm-1.96*ss,bm-1.96*bs),'upper_LoA':stat(mm+1.96*ss,bm+1.96*bs)}
        out['drift']=mean((t-e)[sel],idx);a=abs(pred['W3_offset'][sel]-t[sel]);b=abs(pred['E3_offset'][sel]-t[sel]);out['shifted']={'MAE_W3':mean(a,idx),'MAE_E3':mean(b,idx),'delta':mean(a-b,idx)};sectionC[name]=out
    # D
    sectionD={'M_min':float(M),'failed_nights':len(fail),'scenarios':{}}
    for mode in ('ITM0','ITMMAX','CC'):
        a,ip2,_,_=scenario(mode);a.update({'entered_vs_restored_ITM':len(set(ip2)-set(ip)),'left_vs_restored_ITM':len(set(ip)-set(ip2))});sectionD['scenarios'][mode]=a
    # E
    sectionE={}
    for name,sel in [('main_41',np.arange(41)),('target_ge3_21',sel21)]:
        idx=draw(len(sel));out={'n':len(sel)}
        for label,spearman in [('Pearson',False),('Spearman',True)]:
            a,aa=corr_draw(e[sel],t[sel],idx,spearman);b,bb=corr_draw(w[sel],t[sel],idx,spearman);r,rr=corr_draw(e[sel],w[sel],idx,spearman);out[label]={'r_E3_T':stat(a,aa),'r_W3_T':stat(b,bb),'r_E3_W3':stat(r,rr),'difference':stat(a-b,aa-bb)}
            if not spearman:
                l,h=zou(a,b,r,len(sel));out['Zou_Pearson']={'estimate':float(a-b),'lo':l,'hi':h}
        sectionE[name]=out
    sectionE['calibrated_21']=calr
    return {'project_id':PROJECT,'order_id':ORDER,'classification':LABEL,'review_date':'2026-12-08','review_points':['A2','B1','B3','B5'],'seed':SEED,'bootstrap_replicates':B,'synthetic':tests,'replay':replay,'B':sectionB,'C':sectionC,'D':sectionD,'E':sectionE,'DECISIONS_TAKEN':DECISIONS,'input_sha256':hashes}

def tidy(result):
    records=[]
    def walk(v,path):
        if isinstance(v,dict) and 'estimate' in v:
            records.append([PROJECT,ORDER,path[0],'/'.join(path[1:-1]),path[-1],v['estimate'],v.get('lo'),v.get('hi')]);
            if 'undefined_draws' in v:records.append([PROJECT,ORDER,path[0],'/'.join(path[1:]),'undefined_draws',v['undefined_draws'],None,None])
        elif isinstance(v,dict):
            for k in sorted(v):walk(v[k],path+[k])
        elif isinstance(v,list):
            for j,a in enumerate(v):walk(a,path+[str(j+1)])
        elif isinstance(v,(int,float)):records.append([PROJECT,ORDER,path[0],'/'.join(path[1:-1]),path[-1],v,None,None])
    for k in ('synthetic','replay','B','C','D','E'):walk(result[k],[k])
    return records

def save(dest,result):
    dest.mkdir(exist_ok=False)
    dump(dest/'r5d_result.json',result)
    records=tidy(result)
    with (dest/'r5d_tables.csv').open('x',encoding='utf-8',newline='') as f:
        w=csv.writer(f,lineterminator='\n');w.writerow(['project_id','order_id','section','group','metric','estimate','ci_low','ci_high']);w.writerows(records)
    lines=[f'# {PROJECT} | {ORDER}',LABEL,'Review: 2026-12-08; A2, B1, B3, B5',f'Bootstrap: {B}; seed: {SEED}', '','| Section | Group | Metric | Estimate | 95% CI |','|---|---|---|---:|---|']
    for _,_,s,g,k,v,l,h in records:lines.append(f'| {s} | {g} | {k} | {v:.12g} | '+(f'[{l:.12g}; {h:.12g}]' if l is not None else '')+' |')
    lines+=['','## DECISIONS_TAKEN']+['- '+s for s in DECISIONS]
    write(dest/'r5d_summary.md','\n'.join(lines)+'\n')
    write(dest/'input_sha256.txt',''.join(f'{v}  {p}\n' for p,v in sorted(result['input_sha256'].items())))

def worker(seed):
    req(not sys.flags.ignore_environment and not sys.flags.isolated and sys.flags.safe_path and sys.flags.no_user_site,'T7 flags')
    req(os.environ.get('PYTHONHASHSEED')==seed,'T7 seed environment')
    # CPython siphash13 64-bit fixed seed probes; different from random seed.
    expected={'1': (4572442816767967466, 376082278088226844), '12345': (-8957669436720254071, 8041344555299404571)}
    req(sys.implementation.name=='cpython' and sys.hash_info.algorithm=='siphash13' and sys.hash_info.width==64 and sys.hash_info.cutoff==0,'T7 unsupported hash configuration')
    req((hash(ORDER),hash('R5D-fixed-seed-probe'))==tuple(expected[seed]),'T7 seed probe mismatch')
    print('T7_EFFECTIVE_SEED='+seed,flush=True)
    h=preflight();result=compute(h)
    req(all(sha(ROOT/p)==v for p,v in h.items()),'INPUT_CHANGED')
    save(HERE/('t7_seed_'+seed),result)
    print('WORKER=PASS',flush=True)

def fmt(v):return f"{v['estimate']:.17g}[{v['lo']:.17g};{v['hi']:.17g}]"
def run():
    req(sys.flags.isolated and sys.dont_write_bytecode,'controller requires -I -B')
    before={};coverage={};stable=0;total=0;done=0;replay='FAIL';result=None;error=None
    names=['r5d_result.json','r5d_tables.csv','r5d_summary.md','input_sha256.txt']
    try:
        h=preflight();print(f'PREFLIGHT=PASS INPUTS={len(h)}',flush=True)
        before,coverage=snapshot();total=len(before);dump(HERE/'protected_before.json',{'project_id':PROJECT,'order_id':ORDER,'sha256':before,'coverage':coverage})
        req(all(v>0 for k,v in coverage.items() if k!='r5c'),'MISSING_PROTECTED_SCOPE='+','.join(k for k,v in coverage.items() if v==0 and k!='r5c'))
        print('PROTECTED_BEFORE='+str(total)+' COVERAGE='+json.dumps(coverage,sort_keys=True),flush=True)
        for seed in ('1','12345'):
            env={k:v for k,v in os.environ.items() if not k.upper().startswith('PYTHON')};env.update({k:'1' for k in THREADS});env['PYTHONHASHSEED']=seed
            # T7-specific non-isolated worker needed for effective PYTHONHASHSEED. Script is SHA-checked by caller.
            p=subprocess.run([sys.executable,'-B','-s','-P',str(HERE/'r5d.py'),'--worker',seed],cwd=HERE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,encoding='utf-8',errors='replace')
            write(HERE/f't7_seed_{seed}.log',p.stdout);print(p.stdout,end='',flush=True)
            if 'REPLAY=PASS R4=PASS R5B=PASS R5A=PASS' in p.stdout:replay='PASS'
            req(p.returncode==0 and 'WORKER=PASS' in p.stdout and 'T7_EFFECTIVE_SEED='+seed in p.stdout,'WORKER_FAIL '+seed);done+=1
        for n in names:req((HERE/'t7_seed_1'/n).read_bytes()==(HERE/'t7_seed_12345'/n).read_bytes(),'T7_BYTE_MISMATCH '+n)
        req(all(sha(ROOT/p)==v for p,v in h.items()),'INPUT_CHANGED')
        result=json.loads((HERE/'t7_seed_1/r5d_result.json').read_text(encoding='utf-8'));print('T7_BYTES=PASS JSON_SHA256='+sha(HERE/'t7_seed_1/r5d_result.json'),flush=True)
    except BaseException as exc:error=f'{type(exc).__name__}: {exc}';print('STOP-AND-REPORT '+error,flush=True)
    finally:
        if before:
            try:
                after,cov=snapshot();dump(HERE/'protected_after.json',{'project_id':PROJECT,'order_id':ORDER,'sha256':after,'coverage':cov});keys=set(before)|set(after);total=len(keys);stable=sum(before.get(k)==after.get(k) for k in keys)
                req(stable==total and coverage==cov,'PROTECTED_CHANGED '+str([k for k in sorted(keys) if before.get(k)!=after.get(k)][:10]))
            except BaseException as exc:error=(error+'; ' if error else '')+str(exc);print('STOP-AND-REPORT '+error,flush=True)
    passed=error is None and result is not None and done==2 and stable==total and total>0
    if passed:
        try:
            for n in names:
                with (HERE/n).open('xb') as f:f.write((HERE/'t7_seed_1'/n).read_bytes())
        except BaseException as exc:error=str(exc);passed=False;print('STOP-AND-REPORT '+error,flush=True)
    if passed:
        r=result;b=r['B'];c=r['C']['GT7_5'];d=r['D']['scenarios'];e=r['E'];z=e['target_ge3_21']['Zou_Pearson']
        metrics=f"SLOPE_DELTA={fmt(b['regressions']['delta']['slope'])} PRED_D3_2D={fmt(b['predicted_at_days']['2']['delta'])} PRED_D3_30D={fmt(b['predicted_at_days']['30']['delta'])} BIAS_W3_GT75={c['signed']['W3']['mean']['estimate']:.17g} BIAS_E3_GT75={c['signed']['E3']['mean']['estimate']:.17g} DRIFT_GT75={c['drift']['estimate']:.17g} ITM0_D3={fmt(d['ITM0']['contrasts']['W3 - E3'])} ITMMAX_D3={fmt(d['ITMMAX']['contrasts']['W3 - E3'])} CC_N={d['CC']['n']} CC_D3={fmt(d['CC']['contrasts']['W3 - E3'])} DR_41={fmt(e['main_41']['Pearson']['difference'])} DR_21={fmt(e['target_ge3_21']['Pearson']['difference'])} ZOU_21=[{z['lo']:.17g};{z['hi']:.17g}]"
    else:metrics=' '.join(k+'=NA' for k in 'SLOPE_DELTA PRED_D3_2D PRED_D3_30D BIAS_W3_GT75 BIAS_E3_GT75 DRIFT_GT75 ITM0_D3 ITMMAX_D3 CC_N CC_D3 DR_41 DR_21 ZOU_21'.split())
    print(f"R5D={'PASS' if passed else 'FAIL'} REPLAY={replay} {metrics} T7={done}/2 PROTECTED={stable}/{total}",flush=True)
    return 0 if passed else 1

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',choices=('1','12345'));a=p.parse_args();print(f'PROJECT={PROJECT} ORDER={ORDER}',flush=True)
    if a.worker:worker(a.worker)
    else:sys.exit(run())
