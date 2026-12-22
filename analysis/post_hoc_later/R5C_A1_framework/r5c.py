"""R5C + ADD1 + ADD2. Exploratory analytic model, no writes outside this directory."""
import argparse, ast, csv, hashlib, json, math, os, re, subprocess, sys, traceback
from pathlib import Path
from itertools import product, combinations
PROJECT='NCHU_5090_A02'; ORDER=PROJECT+'-R5C'; ADDENDA=[ORDER+'-ADD1',ORDER+'-ADD2']
HERE=Path(__file__).resolve().parent; ROOT=HERE.parents[1]
SEED=20261121; NB=2000; NS=5000; LABEL='EXPLORATORY_POST_HOC_AFTER_EXTERNAL_REVIEW'
THREADS=('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','PYTHONDONTWRITEBYTECODE')
# Pinned context manifest injected at packaging.
EXPECTED = {'outputs/P2/EESM19/R1/r1_nights.csv': '2532c4c4028e3ac3fc74ae361e6669ac0d3e993c194cd54bff7b8e23efdc746c', 'outputs/P2/EESM19/R3/r3_cohort_qc.csv': '1c998c65c3c3dac633885bd5919f37a06aac7ae80a710ba141e80c3b36a1e4d9', 'outputs/P2/EESM19/R3/r3_lmm_summary.json': 'f4ec1517ca474260e62c4da8b8e3377bedc4c5636c1020dfe7a93b11da254a67', 'outputs/P2/EESM19/R3/r3_native_TST.csv': '091e1ddd7fb32ea5a7030bb734d494dd96d584be02c5a6a1120116e84d52f2da', 'outputs/P2/EESM19/R3/r3_summary.json': 'c6a11f11971dd8e0a37d3ac8f3188c8f44e9a796563c0024bbc545fc6fe4c650', 'outputs/P2/EESM23/r3_excluded_nights.csv': '9aa4d071ec2ba0e3691ed860e474ab763f89fba9e2879c316d09375d39915ada', 'outputs/P2/EESM23/r3_native_TST.csv': '14b6cf157e59186d46bfaf2e2550b69b58eb3b94653077e8e9293211b88e3193', 'outputs/P2/EESM23/r3_point_fits.json': '0daf1abc93c2c5a3a0f01966e8e4e131f91a454ba7483d8e203f26a456c26b25', 'outputs/P2/EESM23/r3_summary.json': '7bd61a6689cef64f57d9fdd90ba2990d0ab452302d93c93bbc848da7eeae7916', 'outputs/P2/FINAL/p2_datasets.csv': '92d237e8ce1f03315a04a12ccd1326b72e336c1c724ff07c7e24904c0ff60514', 'outputs/P2/FINAL/p2_results_master.csv': '76b06705893a0d57a5e4342558eab823d079ebba17d47121bfa7349d9c4a5828', 'outputs/P2/UESTC/R3/HF3/r3_nights.csv': 'a6bb103a68397e9b48134d0420cc76390e80e05dda2ff115a5023d8a83b86146', 'outputs/P2/UESTC/R3/HF3/r3_summary.json': '2afa59dc0625fb99951a4c02c6b5718935833fa44b0748a9cfd479c4bf72ebe0', 'outputs/Q3/S2/bootstrap_draws_primary.csv': '228293354f9bc8641e0d5e4ecbbeee65b60a653e157708a3dc26cd619cc1df6c', 'outputs/Q3/S2/exploratory_A1.csv': '974dd64d617555ccafb1b3e562daa7ef2c315ef3256d7adee995d83169f576c6', 'outputs/Q3/S2/per_night_errors.csv': '68b3d126959ac44ffd7aa352bd57d55b8db7df0e4d5d4804b5e282bb59d3a2d8', 'outputs/Q3/S2/per_person_errors.csv': '398e20a0bca3d2012328eb93e2160f554944be1ff92edac1167d3fbb62fad697', 'outputs/R4_posthoc_comparators/r4.py': 'f6aae6900c1dd6cdd54143059ff64e47a564f3557c05a35682e49f914fe83fb6', 'outputs/R4_posthoc_comparators/r4_result.json': 'ed7c0bac061c85325b77aeb86713aef8794b94c4bd98a377b62a072cc78b9b57', 'outputs/R5A_information_test/r5a.py': '9e257deeb2b525c3ba5530bc9fa2d126953ecab780ad3be54a775230293df25e', 'outputs/R5A_information_test/r5a_result.json': '2cb67bd5380cb53d12ec4c59cf7e19f504bdd79d784b3e0fb3abd0f4b7627fe8', 'outputs/R5A_information_test/r5a_tables.csv': '91d8dcfcbe5c1f1404d0185e2740f72aa232cee4caebc89203e255f0a3d06b03', 'outputs/T02/split_manifest.csv': '8a7310d61d950c89fdafe7b14cf781d39836ba62ee65319b6806208857d86ecd', 'plan/task_orders/NCHU_5090_A02-R5C-ADD1_EESM_COHORTS.md': 'd93558bfd417a8f1f75d423784d8946ab7d06969738eec2b6378f4fffeeb41fe', 'plan/task_orders/NCHU_5090_A02-R5C-ADD2_COVARIANCE_POLICY.md': '0278025b45a39fd37fd64805b9cd7fa6495c36ff334cfd9086101486d1c6073f', 'plan/task_orders/NCHU_5090_A02-R5C_A1_DECISION_FRAMEWORK.md': '453707d592c4007a81e0d26ce8c6a61f60c5a38095d8e29a32c86f936fc866ed', 'plan/task_orders/NCHU_5090_A02-T03-A2_LMM_ACCEPTANCE_RULE.md': '27b71970c4a63e6f1ae9d46e0b9a55fa5f2a2ea31910c9fbbd2e3c95db94d573', 'src/q3/__init__.py': '7ba9d1fa066ac2f2fca5936930fd03f71dd794443a7f882833ddbdd5df78ef59', 'src/q3/q3_s1.py': 'cd202fae507d157ecfebf2fdd0814eeb94dc4b3cb75d63671013e12dec61006f', 'src/q3/q3_s2.py': 'beff33fef7cf78eb554fab0bddbe314408ae9405d1d57827e34afa34feb5f569', 'src/q3/q3_s3.py': 'afdbb81143eaa002cbd69021df36c8230dcbb9375e6313c288c8a94da9db4a4f', 'src/q3/q3_s4a.py': '3acbb888be3f7ed28a17eb98d2ddb4e03777a06d879731ab33c5ef32c02a1fd7', 'src/q3/q3_s4b.py': 'bcb724b5a1d93c330026fd34fdd1d7e62539123e18dc2b46c5adb4746a8a1d18', 'src/t02_pipeline/__init__.py': '3831b158bd2d3975316a35959b851ef51113f57b2b25436ecbe1eab97614374d', 'src/t02_pipeline/a4.py': 'eda01b2cfd1b387ed482d33383fac9ed4bf3d74ad71b6d7bb6df1d30692a3f28', 'src/t02_pipeline/a4_features.py': 'd169366bbf3b705feebf275d87af09671ea5b55c4ae7010965c764a0134bf36c', 'src/t02_pipeline/a4_models.py': '5aec9f509eef3904c0452614bb2d0220072ca9eea057e4bbabb016fc9b4e8973', 'src/t02_pipeline/a6.py': '861fc5a0c501489b5630cd6efd484991e8c2fd98bb52b7b191f6d3ac57db72f0', 'src/t02_pipeline/axis_e1.py': '975ddfe70bfa8dc6261d2de493b13b86ff505567575ea9adefcc7ee67d82daa1', 'src/t02_pipeline/hdcza.py': '495c8b8d91abcf50614a3698a6bc44cdd0e1f1b9b08d8cfe67c0a7c8a18d6272', 'src/t02_pipeline/models.py': '9258cbd43b48cd82ae702fdd1c0ef25e928fd7e235b306f01c4ba6390c04d74e', 'src/t02_pipeline/p6_a5.py': '826efe7ce7e765d3f290566b57bdaa3bed6ac018ab8d5715a4b9588b97b32ccc', 'src/t02_pipeline/qc_v2.py': 'b147a846a4cde7ae312f9af0333af34117b6585ecadcedacde243cf0e865e838', 'src/t02_pipeline/runner_a1.py': '47351cee33becc180b637f34b80d069c0c42e98eedefa3e0c33d3bbbc678f1e8', 'src/t02_pipeline/stage1.py': 'f7797fc84c7f57931f75823b97dc9018e413819819faa78b70ffb5adadf498fd', 'src/t03/__init__.py': 'bf16820a10fae5b0c052438bca1ee2cb328d58c2a419f54c05b46541f0acffab', 'src/t03/a1.py': 'abbde8dcdca745497ede0ddb12a214f63611efaf0a3485ad516acb8b00ab33cd', 'src/t03/a2.py': '3755d834131796b5cbe0ca62fa4848f35da6482d757804c794fd6fb91e0f22d2', 'src/t03/inputs.py': 'c39d53fec7aec4196ed1c38ae0624bcca13a45fdec2f8b05472a714501ab76b3', 'src/t03/runner.py': 'd509ea230b93fb71901e697366b9e26b006dc56232c2d1bf944c3b3a7a662b72', 'src/t03/statistics.py': '1fb344e45b1b780316b99b21a49c79c2d482c690ae722e6ea8d1ad88b08d4c6d'}
NAMES=['W3','E3','NULL_target_mean','W3_shrunk','E3_shrunk','W3_calibrated','E3_calibrated']
QUANT=NAMES+['W3 - E3','W3 - NULL_target_mean','E3 - NULL_target_mean']
DECISIONS=[
'ADD2 main uses one-way ANOVA moment variance components on rank-detrended EEG and watch-minus-EEG; REML and RAW_EEG are reported separately. The covariance uses unweighted person means, subtracting pooled within-person covariance times mean(1/n_i).',
'Accepted four-optimizer T03-A2 fits are used for point/replay fits. Bootstrap REML uses the equivalent one-dimensional profiled random-intercept restricted likelihood with explicit zero-variance boundary, checked against point fits; no invalid covariance draws are dropped.',
'Bootstrap trend is re-estimated by random-intercept REML profile on resampled raw EEG; each resample is then detrended using its own slope. The accepted linear rank slope defines delta_j=slope*(j-1).',
'Population estimators use target-specific mean and population coefficients, not re-estimated training folds; observed R4/R5A errors use finite-sample out-of-fold estimates. Predictive intervals condition on the observed number and order of eligible nights; calendar gaps are ignored.',
'External constant is the unweighted mean of other qualifying participants’ later-night means (leave-one-person-out); prediction uses the stipulated population constant, so finite-training error is not included.',
'All-subset analysis averages absolute differences over all three-night combinations within participant. Main order-averaged calculation sets delta=0 as specified; actual rank shifts are an additional sensitivity because averaging signed shifts does not eliminate their effect on absolute error.',
'For synthetic (a), scrambled Sobol randomized quasi-Monte Carlo (first 200000 of 2^18 points) reduces integration noise without changing 0.2% tolerance. Synthetic (c) uses a fixed unequal-night design, one randomized-QMC cross-check and 100 independent ordinary cohorts at n=2000 to estimate bias; (f) uses independent ordinary simulated cohorts. Synthetic (e) uses 5% relative agreement as an implementation check because the order did not specify a numerical tolerance. Synthetic (d) reports 500-cohort predictive coverage and equivalent pivot interval coverage of true MAE; approximate 95% criterion uses the central 99% binomial acceptance range.',
'Undefined raw r_bu at zero B or U is counted separately and omitted only from raw-correlation quantiles; the corresponding parameter draw remains in simulation with c=0. Infinite kstar for B=0 is represented explicitly as >finite or INF, never silently omitted.',
'Grid ties list all tied estimators, with tolerance 1e-10 min. If expected difference is >=15 min, or required n exceeds 5000, report >5000. Minimum n=2 for an estimable sample variance. Normal two-sided 95% CI upper limit uses z=.975 plus z=.8.',
'Bootstrap percentiles use NumPy linear quantiles for finite values; infinite kstar uses an order-statistic quantile (inverted CDF) when infinity occurs.'
]
def require(c,m):
    if not c: raise RuntimeError(m)
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for b in iter(lambda:f.read(1048576),b''):h.update(b)
    return h.hexdigest()
def write(p,s):
    with p.open('x',encoding='utf-8',newline='\n') as f:f.write(s)
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(v) for v in x]
    if 'np' in globals() and isinstance(x,np.ndarray):return clean(x.tolist())
    if 'np' in globals() and isinstance(x,np.generic):return clean(x.item())
    if isinstance(x,float) and not math.isfinite(x):return 'INF' if x>0 else ('-INF' if x<0 else None)
    return x
def dumps(x):return json.dumps(clean(x),sort_keys=True,indent=2,allow_nan=False)+'\n'
def csvwrite(p,rs,fields=None):
    require(bool(rs),'empty csv '+str(p))
    if fields is None:fields=list(rs[0])
    with p.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fields,lineterminator='\n');w.writeheader();w.writerows([{k:clean(v) for k,v in r.items()} for r in rs])
def groups_for(rel):
    parts=rel.lower().split('/');g=set()
    for p in parts:
        if p.startswith('r1_revision'):g.add('R1_revision')
        if p.startswith('t0'):g.add('T0*')
        for x in ('Q3','P2','R4','R5A','R5B'):
            if re.match('^'+x.lower()+r'($|[_-])',p):g.add(x)
        if re.match(r'^review_v[1-7](?!\d)',p):g.add('review_v1..v7')
        if p in ('release','releases','releases_context'):g.add('release')
    if parts[0]=='plan' and any(p.startswith('protocol_a02_v') for p in parts[1:]):g.add('protocol')
    if 'manuscript' in parts and any(re.match(r'^sleepmed_v(?:1[01]|[1-9])(?!\d)',p) for p in parts):g.add('manuscript')
    return g
PG=('R1_revision','T0*','Q3','P2','R4','R5A','R5B','protocol','manuscript','review_v1..v7','release')
def snapshot():
    h={};cov={k:0 for k in PG}
    for base,dirs,files in os.walk(ROOT,followlinks=False):
        b=Path(base);dirs[:]=sorted(d for d in dirs if b/d!=HERE and not d.startswith('.') and d!='__pycache__')
        for d in dirs:
            p=b/d;require(not(p.is_symlink() and groups_for(p.relative_to(ROOT).as_posix())), 'protected symlink directory')
        for f in sorted(files):
            p=b/f;rel=p.relative_to(ROOT).as_posix();g=groups_for(rel)
            if g:
                require(p.is_file() and not p.is_symlink(),'nonregular protected file '+rel);h[rel]=sha(p)
                for k in g:cov[k]+=1
    return h,cov
def preflight(local):
    require(ROOT.name==PROJECT and HERE.name=='R5C_A1_framework','project/output location')
    require(sys.dont_write_bytecode,'-B required')
    if not local:require(Path(sys.executable).resolve()==(ROOT/'.venv_t02/Scripts/python.exe').resolve(),'wrong environment')
    for k in THREADS:require(os.environ.get(k)=='1','env '+k)
    h={}
    for rel,want in EXPECTED.items():
        p=ROOT/rel
        if rel.startswith('plan/task_orders/') and not p.exists():
            print('ORDER_COPY_ABSENT_ON_PC='+rel,flush=True);continue
        require(p.is_file() and not p.is_symlink(),'MISSING_INPUT='+rel)
        got=sha(p);require(got==want,'INPUT_SHA_MISMATCH='+rel);h[rel]=got
    require(not (ROOT/'src/__init__.py').exists(),'UNPINNED src/__init__.py')
    print(f'PREFLIGHT=PASS INPUT_SHA={len(h)}/{len(h)}',flush=True);return h

def modules():
    global np,pd,ndtr,ndtri,norm,qmc,binom,minimize_scalar,a2
    import numpy as np
    import pandas as pd
    from scipy.special import ndtr,ndtri
    from scipy.stats import norm,qmc,binom
    from scipy.optimize import minimize_scalar
    sys.path.insert(0,str(ROOT))
    from src.t03 import a2

def read(rel):return pd.read_csv(ROOT/rel,dtype={'participant_id':str})
def js(rel):return json.loads((ROOT/rel).read_text(encoding='utf-8-sig'))
def ci(x):
    x=np.asarray(x)
    return np.quantile(x,[.025,.975],method='inverted_cdf' if np.isinf(x).any() else 'linear').tolist()
def stat(x,boot):return {'estimate':float(x),'lo':ci(boot)[0],'hi':ci(boot)[1]}
def indices(n,seed=SEED):return np.random.default_rng(seed).integers(0,n,(NB,n))

def moment_arrays(gs):
    n=np.asarray([len(x) for x in gs],float); means=np.asarray([x.mean(0) for x in gs]); grand=np.average(means,axis=0,weights=n)
    sw=sum((x-x.mean(0)).T@(x-x.mean(0)) for x in gs)/(n.sum()-len(n))
    msb=(means-grand).T@(n[:,None]*(means-grand))/(len(n)-1)
    n0=(n.sum()-np.sum(n*n)/n.sum())/(len(n)-1)
    between=(msb-sw)/n0
    corrected=np.cov(means.T,ddof=1)-sw*np.mean(1/n) if means.shape[1]>1 else None
    return between,sw,corrected

def clipcov(B,U,c):
    B=max(float(B),0.);U=max(float(U),0.);bound=np.sqrt(B*U)
    if bound==0:return 0.,None,False,True
    raw=float(c/bound);return float(np.clip(raw,-1,1)*bound),raw,abs(raw)>1,False

def moment(gs,slope=0.):
    gr=[np.column_stack((g[:,0]-slope*np.arange(len(g)),g[:,1])) for g in gs]
    b,w,c=moment_arrays(gr);B=max(b[0,0],0);U=max(b[1,1],0);C,raw,clipped,zero=clipcov(B,U,c[0,1])
    return dict(B=float(B),W=float(w[0,0]),U=float(U),D=float(w[1,1]),c=C,beta=float(np.concatenate([g[:,1] for g in gs]).mean()),slope=float(slope),raw_c=float(c[0,1]),raw_r=raw,clipped=clipped,zero_variance=zero,raw_B=float(b[0,0]),raw_U=float(b[1,1]),within_cov=float(w[0,1]))

def anova(gs):
    b,w,_=moment_arrays([np.asarray(g).reshape(-1,1) for g in gs]);return max(float(b[0,0]),0.),float(w[0,0])

def profile(gs,trend=False):
    # Exact profiled REML for V=scale*(I+theta*11'), sufficient statistics per cluster.
    n=np.array([len(g) for g in gs],float);N=int(n.sum());p=2 if trend else 1
    xs=[np.column_stack([np.ones(len(g)),np.arange(1,len(g)+1)]) if trend else np.ones((len(g),1)) for g in gs]
    y=[np.asarray(g,float) for g in gs]
    sx=np.array([x.sum(0) for x in xs]);sy=np.array([z.sum() for z in y]);xx=sum(x.T@x for x in xs);xy=sum(x.T@z for x,z in zip(xs,y));yy=sum(z@z for z in y)
    def calc(t):
        theta=np.expm1(t);a=theta/(1+theta*n)
        M=xx-sx.T@(a[:,None]*sx);v=xy-sx.T@(a*sy);q=yy-np.dot(a,sy**2)
        coef=np.linalg.solve(M,v);rss=q-v@coef;scale=rss/(N-p)
        if scale<=0:return np.inf,0.,0.,coef
        obj=(N-p)*np.log(scale)+np.log1p(theta*n).sum()+np.linalg.slogdet(M)[1]
        return obj,theta*scale,scale,coef
    opt=minimize_scalar(lambda t:calc(t)[0],bounds=(0,math.log1p(1e5)),method='bounded',options={'xatol':1e-9})
    require(opt.success,'profile optimizer failure');best=min([calc(0),calc(opt.x)],key=lambda a:a[0]);require(np.isfinite(best[0]),'invalid profile REML');return float(best[1]),float(best[2]),float(best[3][-1]) if trend else 0.

def lmm(gs,trend=False):
    df=pd.DataFrame([(str(i),float(y),j+1) for i,g in enumerate(gs) for j,y in enumerate(g)],columns=['participant_id','y','rank'])
    f=a2.fit_lmm(df,formula='y ~ 1 + rank' if trend else 'y ~ 1');require(f['converged'],'accepted LMM gate failed')
    b,w=f['variance_person'],f['variance_residual'];pr=profile(gs,trend)
    require(np.allclose([b,w],pr[:2],rtol=3e-3,atol=.05),'profile REML point mismatch')
    if trend:require(abs(f['rank_coef']-pr[2])<.02,'profile trend point mismatch')
    return dict(B=b,W=w,rho=f['icc_lmm'],slope=f['rank_coef'] if trend else 0.,optimizer=f['method'],llf=f['llf'],valid_methods=f['valid_method_count'],profile_crosscheck=list(pr))

def mae(a,s):
    a=np.asarray(a);s=np.asarray(s);z=np.divide(a,s,out=np.zeros(np.broadcast_shapes(a.shape,s.shape)),where=s>0)
    return np.where(s>0,s*np.sqrt(2/np.pi)*np.exp(-z*z/2)+a*(2*ndtr(z)-1),np.abs(a))
def coefficients(p,k):
    B,W,U,D,c=[p[x] for x in ('B','W','U','D','c')];vb=B+U+2*c;vw=W+D
    vb=np.maximum(vb,0);e=B+W/k;d=vb+vw/k
    le=np.divide(B,e,out=np.zeros_like(np.asarray(e,dtype=float)),where=e>0)
    lw=np.divide(vb,d,out=np.zeros_like(np.asarray(d,dtype=float)),where=d>0)
    cw=np.divide(B+c,d,out=np.zeros_like(np.asarray(d,dtype=float)),where=d>0)
    return le,lw,cw

def analytic(p,k,m,shift):
    B,W,U,D,c,beta=[p[x] for x in ('B','W','U','D','c','beta')];le,lw,cw=coefficients(p,k);vB=np.maximum(B+U+2*c,0)
    def v(a,device):return np.maximum(B+W/m+a*a*((vB+(W+D)/k) if device else (B+W/k))-2*a*((B+c) if device else B),0)
    arr=[mae(shift+beta,np.sqrt(U+D/k+W/k+W/m)),mae(shift,np.sqrt(W/k+W/m)),mae(0,np.sqrt(B+W/m)),mae(0,np.sqrt(v(lw,True))),mae(0,np.sqrt(v(le,False))),mae(0,np.sqrt(v(cw,True))),mae(0,np.sqrt(v(le,False)))]
    return np.stack(np.broadcast_arrays(*arr),axis=-1)
def withdiff(v):return np.concatenate([v,(v[...,0]-v[...,1])[...,None],(v[...,0]-v[...,2])[...,None],(v[...,1]-v[...,2])[...,None]],axis=-1)
def simulate(p,k,m,shift,z):
    # z independent standard normals: b,u residual,e_pred,e_target,d_pred.
    B,W,U,D,c,beta=[p[x] for x in ('B','W','U','D','c','beta')];le,lw,cw=coefficients(p,k)
    b=np.sqrt(B)*z[...,0];a=np.divide(c,np.sqrt(B),out=np.zeros_like(np.asarray(B,dtype=float)),where=B>0)
    u=a*z[...,0]+np.sqrt(np.maximum(U-a*a,0))*z[...,1]
    ep=np.sqrt(W/k)*z[...,2];et=np.sqrt(W/m)*z[...,3];d=np.sqrt(D/k)*z[...,4];x=b+ep;w=x+u+d;t=b+et
    return np.abs(np.stack(np.broadcast_arrays(shift+beta+w-t,shift+x-t,-t,lw*w-t,le*x-t,cw*w-t,le*x-t),axis=-1))

def generate(rng,n,p,qmc_mode=False):
    ns=2+np.arange(n)%6
    z=ndtri(qmc.Sobol(16,scramble=True,seed=SEED+int(rng.integers(1000000))).random_base2(int(np.ceil(np.log2(n))))[:n]) if qmc_mode else rng.normal(size=(n,16))
    b=np.sqrt(p['B'])*z[:,0];a=p['c']/np.sqrt(p['B']);u=a*z[:,0]+np.sqrt(max(p['U']-a*a,0))*z[:,1]
    return [np.column_stack((b[i]+np.sqrt(p['W'])*z[i,2:2+t]+p['slope']*np.arange(t),p['beta']+u[i]+np.sqrt(p['D'])*z[i,9:9+t])) for i,t in enumerate(ns)]

def synthetic_moment(rng,n,p):
    ns=2+np.arange(n)%6;mask=np.arange(7)[None,:]<ns[:,None];z=rng.normal(size=(n,16))
    b=np.sqrt(p['B'])*z[:,0];a=p['c']/np.sqrt(p['B']);u=a*z[:,0]+np.sqrt(max(p['U']-a*a,0))*z[:,1]
    vals=np.stack([b[:,None]+np.sqrt(p['W'])*z[:,2:9],u[:,None]+np.sqrt(p['D'])*z[:,9:16]],axis=-1)
    means=(vals*mask[:,:,None]).sum(1)/ns[:,None];center=(vals-means[:,None,:])*mask[:,:,None];v=center.reshape(-1,2);sw=v.T@v/(ns.sum()-n)
    grand=np.average(means,axis=0,weights=ns);msb=(means-grand).T@(ns[:,None]*(means-grand))/(n-1);n0=(ns.sum()-np.sum(ns*ns)/ns.sum())/(n-1);b=(msb-sw)/n0;c=(np.cov(means.T,ddof=1)-sw*np.mean(1/ns))[0,1]
    B=max(b[0,0],0);U=max(b[1,1],0);C,raw,clipped,zero=clipcov(B,U,c);return dict(B=B,W=float(sw[0,0]),U=U,D=float(sw[1,1]),c=C,clipped=clipped,zero_variance=zero)
def empirical(gs,k):
    pred=np.array([np.mean(g[:k]) for g in gs]);target=np.array([np.mean(g[k:]) for g in gs]);null=(target.sum()-target)/(len(gs)-1)
    return np.column_stack((abs(pred-target),abs(null-target)))

def synthetic():
    r=np.random.default_rng(SEED);rep={};errs=[]
    for i in range(10):
        B,W,U,D=r.uniform(300,3500,4);c=r.uniform(-.8,.8)*np.sqrt(B*U);p=dict(B=B,W=W,U=U,D=D,c=c,beta=r.uniform(-20,20),slope=0.);k=int(r.integers(1,8));m=int(r.integers(1,8));shift=r.uniform(-30,30)
        z=ndtri(qmc.Sobol(5,scramble=True,seed=SEED+i).random_base2(18)[:200000]);truth=analytic(p,k,m,shift);obs=simulate(p,k,m,shift,z).mean(0);er=np.max(abs(obs/truth-1));errs.append(float(er))
    rep['a']={'max_relative_error_by_set':errs,'pass':max(errs)<=.002}
    errors=[]
    for rho in [.05,.1,.2,.21,.3,.5,.6]:
        p=dict(B=rho,W=1-rho,U=0.,D=0.,c=0.,beta=0.);ks=np.linspace(.01,25,24991);v=analytic(p,ks,3,0);cross=ks[np.where(v[:,1]<=v[:,2])[0][0]];errors.append(abs(cross-(1-rho)/rho))
    rep['b']={'max_boundary_error':max(errors),'pass':max(errors)<=.00101}
    p=dict(B=1600.,W=2500.,U=900.,D=1225.,c=-600.,beta=10.,slope=-4.)
    est=moment(generate(r,2000,p,True),p['slope']);keys=['B','W','U','D','c'];er={k:abs((np.sqrt(est[k])/np.sqrt(p[k])-1) if k!='c' else (est[k]/p[k]-1)) for k in keys}
    rc=np.random.default_rng(SEED+303);cs=[synthetic_moment(rc,2000,p) for _ in range(100)];bias={k:float(np.mean([np.sqrt(v[k]) for v in cs])/np.sqrt(p[k])-1) if k!='c' else float(np.mean([v[k] for v in cs])/p[k]-1) for k in keys}
    rep['c']={'relative_errors_single_QMC_cohort':er,'relative_bias_100_independent_cohorts':bias,'cohorts_n2000':100,'pass':bool(max(er.values())<.05 and max(abs(v) for v in bias.values())<.05)}
    tr=float(analytic(p,3,3,0)[0]);vals=simulate(p,3,3,0,r.normal(size=(NS,41,5)))[:,:,0].mean(1);lo,hi=ci(vals);new=simulate(p,3,3,0,r.normal(size=(500,41,5)))[:,:,0].mean(1);n=int(((new>=lo)&(new<=hi)).sum());bounds=binom.ppf([.005,.995],500,.95)
    rep['d']={'coverage':n/500,'true_MAE_pivot_CI_coverage':float(np.mean((new-(hi-tr)<=tr)&(new-(lo-tr)>=tr))),'covered':n,'true_MAE':tr,'predictive_interval':[lo,hi],'acceptance_count_bounds':bounds.tolist(),'pass':bool(bounds[0]<=n<=bounds[1])}
    gs=generate(r,2000,p|{'slope':0.},True);g=[x[:,0] for x in gs if len(x)>=4];emp=empirical(g,3).mean(0);pred=analytic(p,3,np.array([len(x)-3 for x in g]),0).mean(0)[[1,2]];rep['e']={'empirical':emp.tolist(),'predicted':pred.tolist(),'max_relative_error':float(max(abs(emp/pred-1))),'pass':bool(max(abs(emp/pred-1))<.05)}
    out=[]
    for rr in [.95,.5,0.,-.5]:
        p2=p|{'c':rr*np.sqrt(p['B']*p['U']),'slope':0.};small=[synthetic_moment(r,41,p2) for _ in range(500)];large=[synthetic_moment(r,2000,p2) for _ in range(100)]
        def rs(xs):return np.array([x['c']/np.sqrt(x['B']*x['U']) if x['B']*x['U']>0 else 0 for x in xs])
        ss,ll=rs(small),rs(large);out.append({'true_r':rr,'clipping_rate':np.mean([x['clipped'] for x in small]),'zero_variance_rate':np.mean([x['zero_variance'] for x in small]),'mean_clipped_n41':ss.mean(),'mean_clipped_n2000':ll.mean(),'bias_n2000':ll.mean()-rr,'pass':bool(np.max(abs(ss))<=1+1e-14 and np.max(abs(ll))<=1+1e-14 and abs(ll.mean()-rr)<=.05)})
    rep['f']={'cohorts_n41':500,'cohorts_n2000':100,'rows':out,'pass':all(x['pass'] for x in out)}
    print('SYNTHETIC_DETAIL='+json.dumps(clean(rep),sort_keys=True),flush=True)
    require(all(x['pass'] for x in rep.values()),'SYNTHETIC_GATE_FAIL');print('SYNTHETIC=PASS REQUIRED=6/6',flush=True);return rep

def replay():
    rel='outputs/R4_posthoc_comparators/r4.py';path=ROOT/rel;tree=ast.parse(path.read_text(encoding='utf-8-sig'));nodes=[]
    for node in tree.body:
        if isinstance(node,ast.With):break
        nodes.append(node)
    require(any(isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='result' for t in n.targets) for n in nodes),'R4 replay source unexpected')
    g={'__file__':str(path),'__name__':'r4_readonly'};exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),g)
    expected=js('outputs/R4_posthoc_comparators/r4_result.json')
    for name in ['W3','E3','NULL_target_mean']:
        got=g['mae'][name]['MAE'];want=expected['mae'][name]['MAE'];require(abs(got-want)<=1e-6,f'REPLAY_MISMATCH R4 {name}: {got} != {want}')
    for k in ['mae','contrasts','night_order','more_target_nights']:
        def cmp(a,b,key):
            if isinstance(a,dict):
                require(set(a)==set(b),'REPLAY_MISMATCH keys '+key)
                for x in sorted(a):cmp(a[x],b[x],key+'/'+x)
            elif isinstance(a,(float,int)) and not isinstance(a,bool):require(abs(a-b)<=1e-6,f'REPLAY_MISMATCH {key}: {a} != {b}')
            else:require(a==b,'REPLAY_MISMATCH '+key)
        cmp(g['result'][k],expected[k],k)
    return g,expected

def summary_params(b,w):
    b=np.asarray(b);w=np.asarray(w);return {'sigma_B':np.sqrt(b),'sigma_W':np.sqrt(w),'rho':b/(b+w),'kstar':np.divide(w,b,out=np.full_like(w,np.inf,dtype=float),where=b>0)}
def param_report(b,w,bb,ww):
    p=summary_params(b,w);z=summary_params(bb,ww);return {k:stat(v,z[k]) for k,v in p.items()}
def get_external():
    result={};cohort={};paths=[('EESM19','R3/r3_native_TST.csv','scorer1',[1,2,3],20,77),('EESM23','r3_native_TST.csv','scorer1',[1,2],10,19),('UESTC','R3/HF3/r3_nights.csv','primary',[1,2],20,58)]
    for ds,rel,key,ks,n,nt in paths:
        path=f'outputs/P2/{ds}/{rel}';d=read(path);d=d[(d.scorer==1)&(d.eligible==True)].sort_values(['participant_id','night_index']);gs=[g.TST_min.to_numpy(float) for _,g in d.groupby('participant_id',sort=True)];require(len(gs)==n and sum(map(len,gs))==nt,'COHORT_MISMATCH '+ds);rep=[g for g in gs if len(g)>=2];f=lmm(rep);ref=js(str(Path(path).parent/'r3_summary.json'))[key];got=[f['rho'],np.sqrt(f['B']),np.sqrt(f['W'])];want=[ref['ICC'],ref['between_SD_min'],ref['within_SD_min']]
        require(max(abs(np.array(got)-want))<=1e-4,f'REPLAY_MISMATCH {ds} {got} {want}');result[ds]={'eligible_participants':n,'eligible_nights':nt,'LMM_participants':len(rep),'LMM_nights':sum(map(len,rep)),'REML_replay':f,'differences':list(np.array(got)-want),'qualifying':{str(k):sum(len(g)>=k+1 for g in gs) for k in ks}};cohort[ds]=(gs,rep,ks)
    qc=read('outputs/P2/EESM19/R3/r3_cohort_qc.csv');qc=qc[qc.scorer==1];ex=qc[qc.eligible==False];require(len(qc)==80 and len(ex)==3 and all(ex.reason=='VALID_LABELS_LT_80PCT'),'EESM19 eligibility replay');result['EESM19']['QC']={'before':80,'after':77,'exclusion_reason':'VALID_LABELS_LT_80PCT','excluded_valid_percentages':sorted(ex.valid_pct.tolist())}
    return result,cohort

def bootstrap_external(rep,fit):
    b,w=anova(rep);aa=[];rr=[]
    for idx in indices(len(rep)):
        gr=[rep[i] for i in idx];aa.append(anova(gr));rr.append(profile(gr)[:2])
    aa=np.array(aa);rr=np.array(rr);return {'ANOVA':param_report(b,w,aa[:,0],aa[:,1]),'REML':param_report(fit['B'],fit['W'],rr[:,0],rr[:,1])},(b,w),aa

def bootstrap_bids(gs,trend):
    raw=[g[:,0] for g in gs];detr=[g[:,0]-trend['slope']*np.arange(len(g)) for g in gs];err=[g[:,1] for g in gs];point=moment(gs,trend['slope']);rawpoint=moment(gs,0.);reml=lmm(detr);rraw=lmm(raw);rerr=lmm(err);bs=[];br=[];braw=[];brraw=[];berr=[]
    for j,idx in enumerate(indices(len(gs))):
        gr=[gs[i] for i in idx];ys=[g[:,0] for g in gr];es=[g[:,1] for g in gr];_,_,s=profile(ys,True);bs.append(moment(gr,s));braw.append(moment(gr,0.));br.append(profile([g[:,0]-s*np.arange(len(g)) for g in gr])[:2]);brraw.append(profile(ys)[:2]);berr.append(profile(es)[:2]);
        if (j+1)%500==0:print(f'BIDS_PARAMETER_BOOTSTRAP={j+1}/{NB}',flush=True)
    def arr(k,seq=bs):return np.array([x[k] for x in seq])
    rawrs=[x['raw_r'] for x in bs if x['raw_r'] is not None];br=np.array(br);brraw=np.array(brraw);berr=np.array(berr)
    def moment_report(p,seq):return {k:stat(p[k],arr(k,seq)) for k in ['B','W','U','D','c','beta','slope','raw_c','raw_B','raw_U','within_cov']}
    def diag(seq):
        rs=np.array([x['raw_r'] for x in seq if x['raw_r'] is not None]);return {'clipped_draws':sum(x['clipped'] for x in seq),'clipped_share':np.mean([x['clipped'] for x in seq]),'zero_variance_draws':sum(x['zero_variance'] for x in seq),'zero_variance_share':np.mean([x['zero_variance'] for x in seq]),'raw_r_defined':len(rs),'raw_r_quantiles_2_5_50_97_5':np.quantile(rs,[.025,.5,.975]).tolist(),'draws':len(seq)}
    result={'ANOVA':param_report(point['B'],point['W'],arr('B'),arr('W')),'REML':param_report(reml['B'],reml['W'],br[:,0],br[:,1]),'RAW_EEG':{'ANOVA':param_report(rawpoint['B'],rawpoint['W'],arr('B',braw),arr('W',braw)),'REML':param_report(rraw['B'],rraw['W'],brraw[:,0],brraw[:,1]),'moments':moment_report(rawpoint,braw),'point':rawpoint,'covariance_bootstrap':diag(braw)},'device':moment_report(point,bs),'device_REML':{'sigma_U':stat(np.sqrt(rerr['B']),np.sqrt(berr[:,0])),'sigma_D':stat(np.sqrt(rerr['W']),np.sqrt(berr[:,1]))},'device_SD':{'sigma_U':stat(np.sqrt(point['U']),np.sqrt(arr('U'))),'sigma_D':stat(np.sqrt(point['D']),np.sqrt(arr('D')))},'point':point,'covariance_bootstrap':diag(bs),'delta_j':{str(j):stat(point['slope']*(j-1),arr('slope')*(j-1)) for j in range(1,8)},'detrended_REML_fit':reml,'raw_REML_fit':rraw,'error_REML_fit':rerr,'accepted_trend':trend,'n_participants':len(gs),'n_nights':sum(map(len,gs))}
    return result,point,bs

def parameter_arrays(bs,count,seed=SEED):
    idx=np.random.default_rng(seed).integers(0,len(bs),count);return {k:np.array([bs[i][k] for i in idx])[:,None] for k in ['B','W','U','D','c','beta','slope']}
def predictive(p,k,ms,shift,seed=SEED):
    z=np.random.default_rng(seed).normal(size=(NS,len(ms),5));return withdiff(simulate(p,k,ms,shift,z).mean(axis=1))
def compare(estimate,fixed,uncertain,obs,obsci=None):
    lo,hi=ci(fixed);pl,ph=ci(uncertain);return {'estimate':float(estimate),'lo':lo,'hi':hi,'param_lo':pl,'param_hi':ph,'observed':float(obs),'observed_ci':obsci,'inside_param_interval':bool(pl<=obs<=ph)}

def obs_for(g,r5,mask,cohort):
    obs={};errors=g['err'];idx=g['draws'](int(mask.sum()))
    for name in NAMES:
        if name in errors:
            v=errors[name][mask];obs[name]=(float(v.mean()),ci(v[idx].mean(1)))
        else:
            v=r5['cohorts'][cohort]['metrics'][name]['MAE'];obs[name]=(v['estimate'],[v['lo'],v['hi']])
    for a,b in [('W3','E3'),('W3','NULL_target_mean'),('E3','NULL_target_mean')]:
        d=(errors[a]-errors[b])[mask];obs[a+' - '+b]=(float(d.mean()),ci(d[idx].mean(1)))
    return obs

def section_c(point,bs,g,r5,zero=False):
    p=point.copy();boot=parameter_arrays(bs,NS)
    if zero:p['c']=0.;boot['c']=np.zeros_like(boot['c'])
    n=np.array([len(g['E'][x]) for x in g['ids']]);out={};signs=[];outside=[];inside=total=0
    for name,mask in [('main_41',n>=4),('ge6_eligible_nights',n>=6)]:
        ns=n[mask];ms=ns-3;shift=-p['slope']*ns/2.;an=withdiff(analytic(p,3,ms,shift).mean(0));fix=predictive(p,3,ms,shift);unc=predictive(boot,3,ms,-boot['slope']*ns/2.);obs=obs_for(g,r5,mask,name);r={q:compare(an[i],fix[:,i],unc[:,i],*obs[q]) for i,q in enumerate(QUANT)}
        for q,v in r.items():
            total+=1;inside+=v['inside_param_interval'];
            if not v['inside_param_interval']:outside.append(name+': '+q)
            if q in QUANT[-2:]:signs.append(bool(np.sign(v['estimate'])==np.sign(v['observed'])))
        out[name]={'n':int(mask.sum()),'m_counts':{str(i):int(sum(ms==i)) for i in sorted(set(ms.tolist()))},'metrics':r}
    # Simulate jointly across all combinations for each participant. 0 trend main as requested.
    def allsubset(p,actual):
        rng=np.random.default_rng(SEED);a=np.zeros(NS);an=0.;B,W,U,D,c,beta=[p[x] for x in ['B','W','U','D','c','beta']]
        for ni in sorted(set(n.tolist())):
            count=int(sum(n==ni));z=rng.normal(size=(NS,count,2+2*ni));b=np.sqrt(B)*z[:,:,0];co=np.divide(c,np.sqrt(B),out=np.zeros_like(np.asarray(B,dtype=float)),where=B>0);u=co*z[:,:,0]+np.sqrt(np.maximum(U-co*co,0))*z[:,:,1];E=np.sqrt(W)[...,None]*z[:,:,2:2+ni] if np.ndim(W) else np.sqrt(W)*z[:,:,2:2+ni];Derr=np.sqrt(D)[...,None]*z[:,:,2+ni:] if np.ndim(D) else np.sqrt(D)*z[:,:,2+ni:];
            combos=list(combinations(range(ni),3));total0=np.zeros((NS,count));analytic0=0.
            for cc in combos:
                rest=[i for i in range(ni) if i not in cc];sh=p['slope']*(np.mean(cc)-np.mean(rest)) if actual else 0.;ee=E[:,:,cc].mean(2)-E[:,:,rest].mean(2)+sh;ww=ee+beta+u+Derr[:,:,cc].mean(2);total0+=abs(ww)-abs(ee)
                if not np.ndim(B):
                    aa=analytic(p,3,ni-3,sh);analytic0+=float(aa[0]-aa[1])
            a+=total0.mean(1)*count/len(combos)
            if not np.ndim(B):an+=analytic0*count/len(combos)
        return an/len(n),a/len(n)
    obs=g['order']['all_3_night_subsets_ge4'];
    for label,actual in [('order_averaged_delta_zero',False),('order_averaged_actual_rank_sensitivity',True)]:
        av,fixed=allsubset(p,actual);_,unc=allsubset(boot,actual);out[label]=compare(av,fixed,unc,obs['diff'],[obs['lo'],obs['hi']])
    out['criterion']={'inside':inside,'total':total,'outside':outside,'signs_agree':all(signs),'sign_checks':signs,'consistent':inside/total>=.8 and all(signs)};return out

def external_eval(cohort,params):
    out={};inside=total=0;signs=[];outside=[];sign_mismatches=[]
    for ds,(gs,rep,ks) in cohort.items():
        point,bb=params[ds];p=dict(B=point[0],W=point[1],U=0.,D=0.,c=0.,beta=0.,slope=0.);idx=np.random.default_rng(SEED).integers(0,NB,NS);boot=p|{'B':bb[idx,0,None],'W':bb[idx,1,None]};out[ds]={}
        for k in ks:
            elig=[g for g in gs if len(g)>=k+1];nn=len(elig)
            if nn<2:out[ds][str(k)]={'n':nn,'status':'NOT_APPLICABLE'};continue
            ms=np.array([len(g)-k for g in elig]);emp=empirical(elig,k);emp=np.column_stack((emp,emp[:,0]-emp[:,1]));idx=indices(nn);an=withdiff(analytic(p,k,ms,0).mean(0))[[1,2,9]];fix=predictive(p,k,ms,0)[:,[1,2,9]];unc=predictive(boot,k,ms,0)[:,[1,2,9]];result={q:compare(an[i],fix[:,i],unc[:,i],emp[:,i].mean(),ci(emp[idx,i].mean(1))) for i,q in enumerate(['E_k','constant','E_k - constant'])};out[ds][str(k)]={'n':nn,'metrics':result}
            for q,v in result.items():
                total+=1;inside+=v['inside_param_interval'];
                if not v['inside_param_interval']:outside.append(f'{ds} k={k} {q}')
                if q=='E_k - constant':
                    ok=bool(np.sign(v['estimate'])==np.sign(v['observed']));signs.append(ok)
                    if not ok:sign_mismatches.append(f'{ds} k={k}')
    out['criterion']={'inside':inside,'total':total,'outside':outside,'signs_agree':all(signs),'sign_mismatches':sign_mismatches,'consistent':inside/total>=.8 and all(signs)};return out

def grid_calc(table,g):
    r=np.random.default_rng(SEED);grid=[];rhos=[.05,.1,.15,.2,.25,.3,.4,.5,.6];marks={x:min(rhos,key=lambda t:abs(t-v['ANOVA']['rho']['estimate'])) for x,v in table.items()};names=['W_k','E_k','constant','W_k_shrunk','E_k_shrunk','W_k_calibrated','E_k_calibrated'];zcrit=norm.ppf(.975)+norm.ppf(.8)
    for rho,sd,k,m,d,u,beta in product(rhos,[45,65],[1,2,3,5,7,10,14],[1,3,7],[0,30,60],[0,20],[0,15]):
        p=dict(B=rho*sd**2,W=(1-rho)*sd**2,U=u*u,D=d*d,c=0.,beta=float(beta));a=analytic(p,k,m,0);delta=float(a[0]-a[1]);z=r.normal(size=(20000,3));e=np.sqrt(p['W']*(1/k+1/m))*z[:,0];w=e+beta+u*z[:,1]+d/np.sqrt(k)*z[:,2];s=float(np.std(abs(w)-abs(e),ddof=1));need=max(2,math.ceil((zcrit*s/(15-delta))**2)) if delta<15 else 5001;best='|'.join(names[i] for i in [0,1,2,3,4,6] if abs(a[i]-min(a[[0,1,2,3,4,6]]))<1e-10);row=dict(rho=rho,total_SD=sd,k=k,m=m,sigma_D=d,sigma_U=u,beta=beta,**{names[i]:float(a[i]) for i in [0,1,2,3,4,6]},best=best,delta=delta,SD_paired_difference=s,n_needed=need if need<=5000 else '> 5000',dataset_nearest_rho='|'.join(x for x in marks if marks[x]==rho));grid.append(row)
    main=[]
    for block in ['no_device','device']:
        for rho in [.1,.2,.3,.5]:
            row={'block':block,'rho':rho}
            for k in [1,3,7,14]:
                rr=next(x for x in grid if x['rho']==rho and x['k']==k and x['m']==3 and x['total_SD']==65 and x['beta']==0 and x['sigma_D']==(0 if block=='no_device' else 30) and x['sigma_U']==(0 if block=='no_device' else 20))
                row['k'+str(k)]=(f"{rr['best']}; E/constant={rr['E_k']/rr['constant']:.8f}" if block=='no_device' else f"W/E={rr['W_k']/rr['E_k']:.8f}; n={rr['n_needed']}")
            main.append(row)
    fig=[]
    def figrow(kind,dataset='',rho=None,k=None,quantity='',est=None,lo=None,hi=None):fig.append(dict(kind=kind,dataset=dataset,rho=rho,k=k,quantity=quantity,estimate=est,lo=lo,hi=hi))
    for rho,k in product([.1,.21,.3,.5],range(1,15)):
        a=analytic(dict(B=rho*65**2,W=(1-rho)*65**2,U=0.,D=0.,c=0.,beta=0.),k,3,0)
        figrow('curve',rho=rho,k=k,quantity='E_k/constant',est=a[1]/a[2]);figrow('curve',rho=rho,k=k,quantity='shrunk_E_k/constant',est=a[4]/a[2])
    for ds,v in table.items():
        for method in ['ANOVA','REML']:
            for q in ['rho','kstar']:
                a=v[method][q];figrow(method,ds,rho=v[method]['rho']['estimate'],quantity=q,est=a['estimate'],lo=a['lo'],hi=a['hi'])
    e,n=g['err']['E3'],g['err']['NULL_target_mean'];rat=e[g['IDX']].mean(1)/n[g['IDX']].mean(1);l,h=ci(rat);figrow('observed','BIDSleep',k=3,quantity='E3/constant',est=e.mean()/n.mean(),lo=l,hi=h)
    require(len(grid)==4536,'grid size');return grid,main,fig,marks

def calculate(hashes):
    synth=synthetic();g,r4=replay();r5=js('outputs/R5A_information_test/r5a_result.json');p=read('outputs/Q3/S2/per_night_errors.csv').sort_values(['participant_id','night_index']);require(len(p)==237 and p.participant_id.nunique()==47 and all((p.model=='M2')&(p.window_type=='watch_primary')&(p.label_source=='expert_label')),'BIDS cohort/row type');require(np.max(abs(p.error_min-(p.TST_watch_min-p.TST_EEG_min)))<1e-12,'stored error mismatch');gs=[d[['TST_EEG_min','error_min']].to_numpy(float) for _,d in p.groupby('participant_id',sort=True)];raw=lmm([g[:,0] for g in gs]);require(round(raw['rho'],2)==.21,'REPLAY_MISMATCH BIDSleep raw ICC');trend=lmm([g[:,0] for g in gs],True);a1=read('outputs/Q3/S2/exploratory_A1.csv');stored=a1[a1.metric=='EEG_TST_rank_slope'];
    # Accepted A2 trend stored label checked by exact source lookup below.
    require(len(stored)==1,'missing accepted trend row');require(abs(float(stored.value.iloc[0])-trend['slope'])<1e-6,'REPLAY_MISMATCH trend')
    replays,cohort=get_external();print('REPLAY=PASS R4=PASS BIDS_ICC=PASS EXTERNAL=3/3',flush=True)
    table={};table['BIDSleep'],point,bs=bootstrap_bids(gs,trend);params={}
    for ds,(allg,rep,ks) in cohort.items():
        table[ds],pt,boot=bootstrap_external(rep,replays[ds]['REML_replay']);table[ds].update({'eligible_participants':len(allg),'eligible_nights':sum(map(len,allg)),'n_participants':len(rep),'n_nights':sum(map(len,rep))});params[ds]=(pt,boot);print('PARAMETER_BOOTSTRAP=PASS DATASET='+ds,flush=True)
    master=read('outputs/P2/FINAL/p2_results_master.csv');msd={'BIDSleep':62.1,'EESM19':41.7,'EESM23':32.3,'UESTC':51.6};master_anal={'BIDSleep':'R3_BIDSleep_comparison','EESM19':'R3_scorer1','EESM23':'R3_scorer1','UESTC':'R3_Expert1'}
    for ds,v in table.items():
        m=master[(master.dataset==ds)&(master.metric=='within_SD_min')&(master.analysis==master_anal[ds])];mv=float(m.value.iloc[0]) if len(m)==1 else None;v['crosscheck']={'manuscript_within_SD':msd[ds],'master_within_SD':mv,'REML_minus_manuscript':v['REML']['sigma_W']['estimate']-msd[ds],'ANOVA_minus_manuscript':v['ANOVA']['sigma_W']['estimate']-msd[ds],'REML_minus_master':None if mv is None else v['REML']['sigma_W']['estimate']-mv,'ANOVA_minus_master':None if mv is None else v['ANOVA']['sigma_W']['estimate']-mv}
    for ds,v in table.items():
        m=master[(master.dataset==ds)&(master.analysis==master_anal[ds])];checks={}
        for field,metric in [('rho','ICC_TST' if ds=='BIDSleep' else 'ICC'),('sigma_B','between_SD_min'),('sigma_W','within_SD_min'),('variance_B','between_variance_min2'),('variance_W','within_variance_min2')]:
            val=m[m.metric==metric].value
            ref=float(val.iloc[0]) if len(val)==1 else np.nan
            if not np.isfinite(ref):continue
            for method in ['ANOVA','REML']:
                a=v[method];est=a[field]['estimate'] if field in a else a['sigma_'+field[-1]]['estimate']**2
                checks[method+'_'+field]={'estimate':est,'master':ref,'difference':est-ref}
        av=m[m.metric=='ICC_ANOVA'].value
        if len(av)==1 and np.isfinite(float(av.iloc[0])):checks['ANOVA_rho_vs_ANOVA_master']={'estimate':v['ANOVA']['rho']['estimate'],'master':float(av.iloc[0]),'difference':v['ANOVA']['rho']['estimate']-float(av.iloc[0])}
        v['master_all_available_parameters']=checks
    c=section_c(point,bs,g,r5);cz=section_c(point,bs,g,r5,True);d=external_eval(cohort,params);grid,main,fig,marks=grid_calc(table,g)
    result={'project_id':PROJECT,'order_id':ORDER,'addenda':ADDENDA,'classification':LABEL,'seed':SEED,'bootstrap_draws':NB,'parametric_draws':NS,'input_sha256':hashes,'synthetic':synth,'replay':{'R4':'PASS','BIDSleep_raw_ICC':raw,'external':replays},'B':table,'C':c,'C_ZERO':cz,'D':d,'E':{'grid_cells':len(grid),'nearest_grid_rho':marks,'outside_grid_rho_range':[ds for ds,v in table.items() if not .05<=v['ANOVA']['rho']['estimate']<=.6]},'DECISIONS_TAKEN':DECISIONS,'covariance_unstable':table['BIDSleep']['covariance_bootstrap']['clipped_share']>.2}
    return result,grid,main,fig

def outputs(dest,result,grid,main,fig):
    dest.mkdir(exist_ok=False);write(dest/'r5c_result.json',dumps(result));csvwrite(dest/'grid.csv',grid);csvwrite(dest/'table_main.csv',main);csvwrite(dest/'fig_framework.csv',fig)
    rs=[]
    def row(sec,ds,co,q,v):
        rs.append(dict(section=sec,dataset=ds,cohort=co,quantity=q,estimate=v.get('estimate'),lo=v.get('lo'),hi=v.get('hi'),observed=v.get('observed'),inside_param_interval=v.get('inside_param_interval'),param_lo=v.get('param_lo'),param_hi=v.get('param_hi'),observed_lo=(v.get('observed_ci') or [None,None])[0],observed_hi=(v.get('observed_ci') or [None,None])[1]))
    def flatten(sec,ds,co,tree,prefix=''):
        if isinstance(tree,dict):
            if 'estimate' in tree:row(sec,ds,co,prefix,tree)
            else:
                for k,v in tree.items():flatten(sec,ds,co,v,prefix+'/'+k if prefix else k)
        elif isinstance(tree,(int,float,bool)) or isinstance(tree,str) and tree in ['INF','-INF']:row(sec,ds,co,prefix,{'estimate':tree})
        elif isinstance(tree,list):
            for i,v in enumerate(tree):flatten(sec,ds,co,v,prefix+'/'+str(i))
    for k,v in result['B'].items():flatten('B',k,'all',v)
    for sec in ['C','C_ZERO']:
        for co,v in result[sec].items():flatten(sec,'BIDSleep',co,v)
    for ds,v in result['D'].items():flatten('D',ds,'external',v)
    flatten('Synthetic','','',result['synthetic']);flatten('Replay','','',result['replay'])
    csvwrite(dest/'r5c_tables.csv',rs)
    summary=['# '+ORDER+' numerical summary','', 'Classification: '+LABEL,'','| Section | Dataset | Cohort | Quantity | Estimate | Lo | Hi | Observed | Parameter lo | Parameter hi | Inside |','|---|---|---|---|---|---|---|---|---|---|---|']
    for r in rs:
        summary.append('| '+' | '.join('' if r[k] is None else str(clean(r[k])) for k in ['section','dataset','cohort','quantity','estimate','lo','hi','observed','param_lo','param_hi','inside_param_interval'])+' |')
    summary.extend(['','## DECISIONS_TAKEN']+['- '+s for s in DECISIONS]);write(dest/'r5c_summary.md','\n'.join(summary)+'\n');write(dest/'input_sha256.txt',''.join(f'{v}  {k}\n' for k,v in sorted(result['input_sha256'].items())))

def seed_check(seed):
    probes={'1':(7843235101144486910,7408949535631366513),'12345':(-6865108591882903346,-8557841863100854239)}
    require(os.environ.get('PYTHONHASHSEED')==seed and not sys.flags.ignore_environment and not sys.flags.isolated,'T7 environment ignored');require(sys.implementation.name=='cpython' and sys.hash_info.algorithm=='siphash13' and sys.hash_info.width==64,'unsupported CPython hash algorithm');got=(hash('NCHU_5090_A02-R5B'),hash('R5B-fixed-seed-probe'));require(got==probes[seed],'effective seed mismatch');print(f'T7_EFFECTIVE_FIXED_SEED={seed} HASH_PROBES={got} VERIFIED=YES',flush=True)
def worker(seed,local):
    seed_check(seed);h=preflight(local);modules();result,grid,main,fig=calculate(h)
    for rel,want in h.items():require(sha(ROOT/rel)==want,'input changed '+rel)
    outputs(HERE/('t7_seed_'+seed),result,grid,main,fig);print('WORKER=PASS SEED='+seed,flush=True)
def fmt(v):return f"{v['estimate']:.17g}[{v['lo']:.17g};{v['hi']:.17g}]"
def run(local):
    require(sys.flags.isolated and sys.dont_write_bytecode,'controller requires -I -B');before,coverage=snapshot();write(HERE/'protected_before.json',dumps({'sha256':before,'coverage':coverage}));print(f'PROTECTED_BEFORE={len(before)} COVERAGE={json.dumps(coverage,sort_keys=True)}',flush=True);absent=[k for k,v in coverage.items() if not v];print('PROTECTED_SCOPE_ABSENT='+(','.join(absent) if absent else 'NONE'),flush=True)
    done=0;stable=0;total=len(before);err=None;r=None;replay_ok=False;synth_count=0;files=['r5c_result.json','r5c_tables.csv','grid.csv','table_main.csv','fig_framework.csv','r5c_summary.md','input_sha256.txt']
    try:
        require(local or not absent,'missing protected group '+str(absent));preflight(local)
        for seed in ['1','12345']:
            env={k:v for k,v in os.environ.items() if not k.upper().startswith('PYTHON')};env.update({k:'1' for k in THREADS});env['PYTHONHASHSEED']=seed;cmd=[sys.executable,'-B','-P','-s',str(Path(__file__).resolve()),'--worker',seed]+(['--local-context'] if local else [])
            log=HERE/f't7_seed_{seed}.log'
            with log.open('x',encoding='utf-8',newline='\n') as f:
                proc=subprocess.Popen(cmd,cwd=HERE,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf-8',errors='replace')
                for line in proc.stdout:print(line,end='',flush=True);f.write(line);f.flush()
                rc=proc.wait()
            text=log.read_text(encoding='utf-8');replay_ok='REPLAY=PASS R4=PASS BIDS_ICC=PASS EXTERNAL=3/3' in text;synth_count=6 if 'SYNTHETIC=PASS REQUIRED=6/6' in text else 0
            require(rc==0 and replay_ok and synth_count==6 and f'T7_EFFECTIVE_FIXED_SEED={seed}' in text,'worker failed '+str(rc));done+=1
        for name in files:require((HERE/'t7_seed_1'/name).read_bytes()==(HERE/'t7_seed_12345'/name).read_bytes(),'T7_BYTE_MISMATCH '+name)
        print('T7_BYTES=PASS JSON_SHA256='+sha(HERE/'t7_seed_1/r5c_result.json'),flush=True);r=json.loads((HERE/'t7_seed_1/r5c_result.json').read_text(encoding='utf-8'))
    except BaseException as e:err=f'{type(e).__name__}: {e}';print('ERROR='+err,flush=True)
    finally:
        try:
            after,cov=snapshot();write(HERE/'protected_after.json',dumps({'sha256':after,'coverage':cov}));keys=set(before)|set(after);total=len(keys);changed=sorted(k for k in keys if before.get(k)!=after.get(k));stable=total-len(changed);require(not changed and cov==coverage,'protected mismatch '+str(changed[:10]))
            if not err and r is not None:
                for name in files:
                    with (HERE/name).open('xb') as f:f.write((HERE/'t7_seed_1'/name).read_bytes())
        except BaseException as e:err=(err+'; ' if err else '')+str(e);print('ERROR='+err,flush=True)
    ok=not err and done==2 and r is not None and stable==total
    write(HERE/'r5c_validation.json',dumps({'project_id':PROJECT,'order_id':ORDER,'scope':'LOCAL_CONTEXT' if local else 'REAL_PC','status':'PASS' if ok else 'FAIL','T7_completed':done,'protected_stable':stable,'protected_total':total,'error':err}))
    print('VALIDATION_SCOPE='+('LOCAL_CONTEXT' if local else 'REAL_PC'),flush=True)
    line='RHO_BIDS=NA KSTAR_BIDS=NA RHO_EESM19=NA RHO_EESM23=NA RHO_UESTC=NA C_CONSISTENT=NA SIGNS=NA D_CONSISTENT=NA PRED_D3=NA OBS_D3=-5.39 GRID_CELLS=NA'
    flag=''
    if ok:
        b=r['B'];c=r['C']['criterion'];d=r['D']['criterion'];p=r['C']['main_41']['metrics']['W3 - E3'];line=f"RHO_BIDS={fmt(b['BIDSleep']['ANOVA']['rho'])} KSTAR_BIDS={b['BIDSleep']['ANOVA']['kstar']['estimate']} RHO_EESM19={b['EESM19']['ANOVA']['rho']['estimate']} RHO_EESM23={b['EESM23']['ANOVA']['rho']['estimate']} RHO_UESTC={b['UESTC']['ANOVA']['rho']['estimate']} C_CONSISTENT={c['inside']}/{c['total']} SIGNS={'PASS' if c['signs_agree'] else 'FAIL'} D_CONSISTENT={d['inside']}/{d['total']} PRED_D3={p['estimate']:.17g}[{p['param_lo']:.17g};{p['param_hi']:.17g}] OBS_D3=-5.39 GRID_CELLS={r['E']['grid_cells']}";flag=' C_UNSTABLE' if r['covariance_unstable'] else ''
    print(f"R5C={'PASS' if ok else 'FAIL'} REPLAY={'PASS' if replay_ok else 'FAIL'} {line} SYNTH={synth_count}/6 T7={done}/2 PROTECTED={stable}/{total}{flag}",flush=True);return 0 if ok else 1
if __name__=='__main__':
    pa=argparse.ArgumentParser();pa.add_argument('--worker',choices=['1','12345']);pa.add_argument('--local-context',action='store_true');a=pa.parse_args();print(f'PROJECT_ID={PROJECT} ORDER_ID={ORDER} ADDENDA={ADDENDA}',flush=True)
    try:
        if a.worker:worker(a.worker,a.local_context)
        else:sys.exit(run(a.local_context))
    except Exception:traceback.print_exc();sys.exit(1)
