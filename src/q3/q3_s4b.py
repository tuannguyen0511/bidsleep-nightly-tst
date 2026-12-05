"""Director Q3-S4B. Read accepted inputs; all new outputs confined to S4B."""
from __future__ import annotations
import argparse, csv, datetime as dt, hashlib, json, math, os, subprocess, sys, traceback
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
from src.q3 import q3_s1 as s1, q3_s2 as q, q3_s3 as s3, q3_s4a as s4
from src.t03 import runner as t, inputs as inp, statistics as st
from src.t03c import core, walch_c1 as w
from src.t02_pipeline import a4_models as mm, p6_a5 as a5, qc_v2
PROJECT='NCHU_5090_A02'; ORDER=PROJECT+'-Q3-S4B'; BASE='outputs/Q3/S4B'; NEW='src/q3/q3_s4b.py'
SEED=20261121; NBOOT=2000; TOL=1e-6; NN='Neural Net'; CLASS='POST_OUTCOME_CORRECTION'; OLD='SUPERSEDED_NONCONFORMANT'
need=q.need; rows=q.rows; read=q.read; sha=q.sha; checked=q.checked; put=q.put; jput=q.jput; log=q.log; key=q.key; inv=q.inv

def table(p, rr):
    rr=list(rr); need(rr,'EMPTY_TABLE '+str(p)); fields=list(dict.fromkeys(k for r in rr for k in r)); q.table(p,rr,fields)
def eq(a,b,where):
    if a is None:a=''
    if b is None:b=''
    try:
        x,y=float(a),float(b); good=math.isfinite(x) and math.isfinite(y) and abs(x-y)<=TOL
    except (ValueError,TypeError):good=str(a)==str(b)
    need(good,f'FIRST_DIFFERENCE {where}: expected={a!r} actual={b!r}')
def binary_equal(old,new,where):
    old,new=np.asarray(old),np.asarray(new);need(old.shape==new.shape,'FIRST_DIFFERENCE ' +where+' shape');bad=np.flatnonzero(old!=new);need(not len(bad),'FIRST_DIFFERENCE '+where+ (f' index={bad[0]} old={old.flat[bad[0]]} new={new.flat[bad[0]]}' if len(bad) else ''))

def compare(a,b,keys,where,fields=None):
    def idx(rr):
        z={tuple(str(r[k]) for k in keys):r for r in rr};need(len(z)==len(rr),'DUPLICATE '+where);return z
    aa,bb=idx(a),idx(b);need(aa.keys()==bb.keys(),'FIRST_DIFFERENCE '+where+' keys '+repr(sorted(aa.keys()^bb.keys())[:1]))
    for k in sorted(aa):
        for f in fields or aa[k]:
            need(f in bb[k],'MISSING_FIELD '+where+' '+f);eq(aa[k][f],bb[k][f],f'{where}/{k}/{f}')
def one(rr,**kw):
    a=[x for x in rr if all(x.get(k)==v for k,v in kw.items())];need(len(a)==1,'ROW_NOT_UNIQUE '+str(kw));return a[0]
def manifest_file(p,rel,manifest,col):
    z={x[col]:x['sha256'] for x in rows(p/manifest)};need(rel in z,'MISSING_MANIFEST_ENTRY '+rel);checked(p/rel,z[rel]);return p/rel

def draws(path):
    checked(path);r=rows(path);need(len(r)==NBOOT and [int(x['draw']) for x in r]==list(range(NBOOT)),'DRAW_COUNT_OR_ORDER '+str(path));v=np.array([float(x['DELTA3']) for x in r]);need(np.isfinite(v).all(),'DRAW_NONFINITE');return v

def endpoint(r):return float(r['value_min']),float(r['ci_lower_min']),float(r['ci_upper_min']),int(r['n_participants'])
def comparator(r):return float(r['DELTA3_min']),float(r['DELTA3_ci_low']),float(r['DELTA3_ci_high']),int(r['n_participants'])
def check_ci(v,d,where):
    for a,b,k in zip(v[1:3],np.percentile(d,[2.5,97.5]),('lo','hi')):eq(a,b,where+'/'+k)
def night_rows(path):
    return [{**r,'night_index':int(r['night_index']),**{k:float(r[k]) for k in ('TST_watch_min','TST_EEG_min','SE_watch')}} for r in rows(path)]

def equiv_sources(p,corrected):
    s2=p/'outputs/Q3/S2';s4a=p/'outputs/Q3/S4A';old=p/'outputs/T03';m2=s2 if corrected else s2/'replay';b=s4a/('corrected' if corrected else 'replay');result={}
    data=q.load_data(p,corrected);sealroot=s2 if corrected else p/'outputs/T02';frames=q.sealed_read(sealroot,rows(sealroot/('prediction_manifest.csv' if corrected else 'sealed_manifest.csv')));cat,elig,folds,windows,labels=q.catalog_from(data,frames);mainn=t.night_measurements(cat,elig,windows,labels)
    variants={'MAIN_41_M2':(mainn,4),'S1_EXPERT_GE5':(mainn,5),'S2_DREEM_GE4':(t.night_measurements(cat,elig,windows,labels,source='dreem_label'),4),'S3_DREEM_WINDOW':(t.night_measurements(cat,elig,windows,labels,kind='dreem_sensitivity'),4),'S5_M1':(t.night_measurements(cat,elig,windows,labels,model='M1'),4),'S5_B0':(t.night_measurements(cat,elig,windows,labels,model='B0'),4),'S4_BASELINE_OUTERTRAIN':(q.stable_baseline(mainn,folds),4)}
    for name,(nn,mn) in variants.items():
        main=name=='MAIN_41_M2';fn='endpoints_primary.csv' if main else 'sensitivity.csv';kw={'endpoint':'DELTA3',**({} if main else {'analysis':name})};accepted=endpoint(one(rows((s2 if corrected else old)/fn),**kw));pp=t.aggregate_people(nn,mn);bs=st.person_bootstrap(pp,NBOOT,SEED);d=np.array([x['DELTA3'] for x in bs]);v=(st.primary_from_person(pp)['DELTA3'],*st.interval(d),len(pp));saved=draws(m2/('bootstrap_draws_primary.csv' if main else f'bootstrap_{name}.csv'));result[name]=(v,accepted,d,saved)
    for name,cohort in [('HGB_MAIN_41','MAIN_41'),('HGB_S1_GE5','S1_GE5_29')]:
        a=comparator(one(rows((b/'B1b_HGB/comparators.csv') if corrected else p/'outputs/T03B/comparators.csv'),cohort=cohort,model='B1b_HGB'));pp=t.aggregate_people(night_rows(b/'B1b_HGB/per_night_errors.csv'),4 if cohort=='MAIN_41' else 5);d=np.array([x['DELTA3'] for x in st.person_bootstrap(pp,NBOOT,SEED)]);saved=draws(b/'B1b_HGB/bootstrap'/f'{cohort}.csv');v=(st.primary_from_person(pp)['DELTA3'],*st.interval(d),len(pp));result[name]=(v,a,d,saved)
    oldwalch=p/'outputs/T03C/walch_classifier_table.csv';newwalch=p/'outputs/Q3/S3/PRIMARY/walch_classifier_table.csv';a=comparator(one(rows(newwalch if corrected else oldwalch),model=NN,cohort='MAIN_41'))
    # S4A already replayed Walch B2 from the accepted S3 replayed OOF. Independently aggregate the saved nights.
    ns=night_rows(b/'Walch_NN/per_night_errors.csv');pp=t.aggregate_people(ns,4);v=st.primary_from_person(pp)['DELTA3'];d=np.array([x['DELTA3'] for x in st.person_bootstrap(pp,NBOOT,SEED)]);saved=draws(b/'Walch_NN/bootstrap/MAIN_41.csv');result['WALCH_BEST']=((v,*st.interval(d),len(pp)),a,d,saved)
    return result

def equivalence(p,out,corrected):
    historical=rows(p/'outputs/T03C/equivalence.csv');source=equiv_sources(p,corrected);rr=[];conflicts=[]
    for old in historical:
        n=old['cohort'];v,a,d,saved=source[n]
        try:
            bad=np.flatnonzero(~np.isclose(d,saved,atol=TOL,rtol=0));need(not len(bad),'FIRST_DIFFERENCE '+n+' DRAW '+(f'{bad[0]} old={saved[bad[0]]} replay={d[bad[0]]}' if len(bad) else ''))
            for x,y,k in zip(a,v,('point','lo','hi','N')):eq(x,y,n+'/'+k)
            check_ci(v,d,n);z=core.c2_from_draws(v[0],d,v[3],n,old['source'] if not corrected else 'Q3_ACCEPTED_DRAW_SOURCE');
            if not corrected:compare([old],[z],('cohort',),'EQUIV_OLD')
            else:z.update(label=CLASS,conditional_label='REFERENCE_CONDITIONAL_SENSITIVITY' if n=='S3_DREEM_WINDOW' else '')
            rr.append(z)
        except Exception as e:
            if not corrected:raise
            conflicts.append({'cohort':n,'first_difference':str(e)});rr.append({'cohort':n,'analysis':core.DECLARATION,'status':'CONFLICT_NO_EQUIVALENCE_STATEMENT','label':CLASS})
    table(out/'equivalence.csv',rr);jput(out/'conflicts.json',conflicts);return {'status':'FAIL' if conflicts else 'PASS','conflicts':conflicts}

def pool(studies):
    y=np.array([float(x['delta3_min']) for x in studies]);v=np.array([float(x['variance_min2']) for x in studies]);need(len(y)==2 and np.all(v>0),'META_INPUT');wf=1/v;mu=np.dot(wf,y)/sum(wf);Q=float(np.dot(wf,(y-mu)**2));C=float(sum(wf)-np.dot(wf,wf)/sum(wf));dl=max(0.,(Q-1)/C);reml=max(0.,((y[0]-y[1])**2-v.sum())/2);I2=max(0.,(Q-1)/Q)*100 if Q>0 else 0.;rr=[]
    for method,tau in [('DL',dl),('REML',reml)]:
        ww=1/(v+tau);m=float(np.dot(ww,y)/sum(ww));se=float(np.sqrt(1/sum(ww)));rr.append(dict(method=method,tau2_min2=float(tau),delta3_min=m,se_min=se,ci95_lower_min=m-norm.ppf(.975)*se,ci95_upper_min=m+norm.ppf(.975)*se,Q=Q,I2_percent=I2,k=2))
    return rr

def meta(p,out,corrected):
    base=p/'outputs/P2/EESM19/R1B';s2=p/'outputs/Q3/S2';s2=s2 if corrected else s2/'replay';orig=rows(base/'A8_M1_meta_studies.csv');d=draws(s2/'bootstrap_S5_M1.csv');sens=rows(s2/'sensitivity.csv');e=[one(sens,analysis='S5_M1',endpoint=k) for k in ('DELTA3','MAE_W3','MAE_E3')];v=endpoint(e[0]);check_ci(v,d,'A8B');se=float(np.std(d,ddof=1));study={'study':'BIDSleep_M1','delta3_min':v[0],'ci95_lower_min':v[1],'ci95_upper_min':v[2],'n':v[3],'se_min':se,'variance_min2':se**2};other=one(read(base/'A8_M1_meta_supplement.json')['studies'],study='EESM19_M1');ss=[study,other];po=pool(ss)
    if not corrected:
        compare(orig,ss,('study',),'A8_STUDIES',list(study));compare(rows(base/'A8_M1_meta_pooled.csv'),po,('method',),'A8_POOL',list(po[0]));old=read(base/'A8_M1_meta_supplement.json');compare(old['studies'],ss,('study',),'A8_JSON_STUDIES');compare(old['pooled'],po,('method',),'A8_JSON_POOL');r3=p/'outputs/P2/EESM19/R3';compare(rows(r3/'A8_M1_meta_studies_corrected.csv'),ss,('study',),'A8_R3_STUDIES',list(study));compare(rows(r3/'A8_M1_meta_pooled_corrected.csv'),po,('method',),'A8_R3_POOL',list(po[0]));a8b=read(p/'outputs/P2/EESM19/R1/bidsleep_m1_pooling.json');original_draws=np.array([x['DELTA3'] for x in st.person_bootstrap(a8b['people'],NBOOT,SEED)]);need(np.allclose(original_draws,d,atol=TOL,rtol=0),'A8B_OLD_DRAW_REPLAY_DIFF');compare(a8b['endpoints'],e,('endpoint',),'A8B_ENDPOINT',['value_min','ci_lower_min','ci_upper_min','n_participants'])
    label='PRESPECIFIED_SECONDARY_A8';table(out/'A8_M1_meta_studies.csv',[{'analysis':label,**x} for x in ss]);table(out/'A8_M1_meta_pooled.csv',[{'analysis':label,**x} for x in po]);table(out/'A8B_M1_endpoints.csv',e);jput(out/'A8_M1_meta_supplement.json',{'design':label,'class':CLASS if corrected else 'REPLAY','R1_TRANSFER':'NOT_RUN','studies':ss,'pooled':po,'limitation':'Two studies only; supplement only; no X1/X2 pooling.'});return {'status':'PASS','m1':ci(v[:3]),'pool':ci([po[0][k] for k in ('delta3_min','ci95_lower_min','ci95_upper_min')]),'I2':po[0]['I2_percent']}

def secs(x):return t.parse_time(x) if x not in ('',None) else None
def iso(x):return dt.datetime.fromtimestamp(x,dt.timezone.utc).isoformat() if x is not None else None
def span(lo,hi):return (hi-lo)/60 if lo is not None and hi is not None else None
def outside(lo,hi,a,b):return max(0.,hi-lo-max(0.,min(hi,b)-max(lo,a)))/60 if all(v is not None for v in (lo,hi,a,b)) else None
def raw_span(path,t0):
    lo=math.inf;hi=-math.inf;bl=math.inf;bh=-math.inf;n=0
    for ch in pd.read_csv(path,header=None,chunksize=180000,encoding='utf-8-sig'):
        need(ch.shape[1]==4,'MOTION_SCHEMA '+str(path));v=ch.apply(pd.to_numeric,errors='coerce').to_numpy(float);ts=v[np.isfinite(v).all(axis=1),0];n+=len(ts)
        if len(ts):lo=min(lo,float(ts.min()));hi=max(hi,float(ts.max()))
        if t0 is not None:
            g=ts[(ts>=t0)&(ts<t0+57600)]
            if len(g):bl=min(bl,float(g.min()));bh=max(bh,float(g.max()))
    return {'lo':lo if n else None,'hi':hi if n else None,'n':n,'bounded_lo':bl if math.isfinite(bl) else None,'bounded_hi':bh if math.isfinite(bh) else None}
def win_summary(rr):
    result={}
    for name,items in [('all_nights',rr),('primary_eligible_with_valid_dreem',[r for r in rr if q.eligible(r) and r['valid_dreem']=='YES'])]:
        z={'n_nights':len(items)}
        for k in ('raw_recording_outside_dreem_min','window_outside_dreem_min','bounded_recording_outside_dreem_min'):
            a=[float(x[k]) for x in items if x[k] is not None];z[k]={'n':len(a),'median':float(np.median(a)) if a else None,'p95':float(np.percentile(a,95)) if a else None,'n_zero':sum(v<=1e-6 for v in a)}
        z.update(n_window_within_full_recording=sum(x['window_within_full_recording'] is True for x in items),n_window_geometry_available=sum(x['window_within_full_recording'] is not None for x in items),n_window_near_full_bounded_support=sum(int(x['near_full'])==1 for x in items if x['window_length_min'] is not None),n_window_end_at_bounded_data_edge=sum(int(x['end_at_data_edge'])==1 for x in items if x['window_length_min'] is not None));result[name]=z
    return result

def geometry(p,out,corrected,token):
    old=p/'outputs/T02';r1=p/'outputs/P2/EESM19/R1B';s=p/'outputs/Q3/S1';raw=p.parent/'Shared_Data/raw/BIDSleep_v1.0.1/extracted';wins=rows(old/'windows_bidsleep.csv');wm={key(r):r for r in rows(s/'watch_windows.csv')};oldqc={key(r):r for r in rows(old/'window_qc_v2.csv')};nm={key(r):r for r in rows(p/'outputs/T01/night_manifest_bidsleep.csv')};lab=inp.load_p1_labels(p,p.parent/'Shared_Data',wins,rows(old/'epoch_build_manifest.csv'));rr=[];orig=rows(r1/'bidsleep_window_geometry.csv');om={key(r):r for r in orig};cm={key(r):r for r in rows(s/'cache_manifest.csv')};need(len(wins)==len(wm)==len(lab)==len(om)==253,'WINDOW_COUNT')
    for i,ww in enumerate(sorted(wins,key=key),1):
        k=key(ww);pid,night=k; nw=wm[k];oldr=om[k];l=lab[k];ts=l['time'];d=l['dreem_label'];n=int(d['span']);ix=np.flatnonzero(np.asarray(d['values'])>=0);d0=float(ts[0]) if n else None;d1=d0+30*n if n else None;vd0=float(ts[ix[0]]) if len(ix) else None;vd1=float(ts[ix[-1]]+30) if len(ix) else None;rel=f"{pid}/{nm[k]['source_night_folder']}/motion.csv";path=q.file_under(raw,rel);checked(path,oldr['raw_motion_sha256']);m=cm[k];wj=q.file_under(s,str(Path(m['watch_npz']).with_suffix('.json').as_posix()));checked(wj,m['watch_json_sha256']);t0=read(wj)['t0'];eq(secs(nw['search_start_utc']),t0,'S1_T0 '+str(k));cache=out.parent.parent/'raw_span_cache'/out.name/f'{pid}_{night}.json';rawinfo=q.checkpoint(cache,token+oldr['raw_motion_sha256']+str(t0),lambda:raw_span(path,t0));lo,hi=rawinfo['lo'],rawinfo['hi'];win={**ww,**nw} if corrected else ww;ws,we=secs(win['window_start_utc']),secs(win['window_end_utc']);oq=oldqc[k]
        if corrected:
            rs0,rs1=rawinfo['bounded_lo'],rawinfo['bounded_hi'];h=float(nw['real_valid_hours']);wh=span(ws,we);near=int(wh is not None and h>0 and wh/60/h>=.95);start=int(ws is not None and rs0 is not None and abs(ws-rs0)<=300);end=int(we is not None and rs1 is not None and abs(we-rs1)<=300)
        else:rs0,rs1=secs(oq['real_first_utc']),secs(oq['real_last_utc']);h=oq['real_valid_hours'];near=oq['near_full'];start=oq['start_at_data_edge'];end=oq['end_at_data_edge']
        z=dict(participant_id=pid,night_index=night,valid_expert=ww['valid_expert'],valid_dreem=ww['valid_dreem'],raw_motion_file=rel,raw_motion_sha256=oldr['raw_motion_sha256'],raw_motion_finite_rows=rawinfo['n'],raw_record_start_utc=iso(lo),raw_record_end_utc=iso(hi),raw_record_length_min=span(lo,hi),window_start_utc=win['window_start_utc'],window_end_utc=win['window_end_utc'],window_length_min=span(ws,we),dreem_native_start_utc=iso(d0),dreem_native_end_utc=iso(d1),dreem_native_length_min=span(d0,d1),dreem_valid_label_start_utc=iso(vd0),dreem_valid_label_end_utc=iso(vd1),raw_recording_outside_dreem_min=outside(lo,hi,d0,d1),window_outside_dreem_min=outside(ws,we,d0,d1),bounded_record_start_utc=iso(rs0),bounded_record_end_utc=iso(rs1),bounded_recording_outside_dreem_min=outside(rs0,rs1,d0,d1),real_valid_hours=h,near_full=near,start_at_data_edge=start,end_at_data_edge=end,no_window=win['no_window'],window_overlap=win['window_overlap'],window_within_full_recording=bool(ws>=lo-5 and we<=hi+5) if all(x is not None for x in (lo,hi,ws,we)) else None,R1B_scope=oldr['R1B_scope'],analysis='EXPLORATORY_POSTHOC');rr.append(z)
        fields=[f for f in oldr if f.startswith(('raw_','dreem_'))] if corrected else list(oldr)
        for f in fields:eq(oldr[f],z[f],f'WINDOW/{k}/{f}')
        if corrected:z.update(t0_utc=nw['search_start_utc'],search_end_utc=nw['search_end_utc'],label=CLASS)
        if i%25==0 or i==253:log(f'Q3_S4B_WINDOW={i}/253 corrected={corrected}')
    sm=win_summary(rr)
    if not corrected:
        ref=read(r1/'bidsleep_window_summary.json')
        for group,x in sm.items():
            for k,v in x.items():
                if isinstance(v,dict):
                    for f,y in v.items():eq(ref[group][k][f],y,group+'/'+k+'/'+f)
                else:eq(ref[group][k],v,group+'/'+k)
    table(out/'bidsleep_window_geometry.csv',rr);jput(out/'bidsleep_window_summary.json',{'analysis':'EXPLORATORY_POSTHOC','class':CLASS if corrected else 'REPLAY',**sm});v=sm['all_nights']['window_outside_dreem_min'];return {'status':'PASS','med_p95':f"{v['median']},{v['p95']}"}

def reference(p,out):
    ww=rows(p/'outputs/T02/windows_bidsleep.csv');nw={key(r):r for r in rows(p/'outputs/Q3/S1/watch_windows.csv')};need(len(ww)==len(nw)==253 and {key(r) for r in ww}==nw.keys(),'REFNOISE_COVERAGE');old=sorted(key(r) for r in ww if q.eligible(r) );new=sorted(key(r) for r in ww if q.eligible({**r,**nw[key(r)]}));ok=len(old)==len(new)==237 and old==new;jput(out/'reference_noise_verification.json',{'UNAFFECTED':'YES' if ok else 'NO','old':old,'new':new,'recomputed':False});need(ok,'REFNOISE_LIST_DIFFERENCE '+repr(sorted(set(old)^set(new))[:1]));return {'status':'PASS','unaffected':'YES'}

def ci(v):return f'{v[0]}[{v[1]};{v[2]}]'
def sa_seals(p):
    root=p/'outputs/T02';qc=rows(root/'sleepaccel_qc.csv');mf=rows(root/'sleepaccel_sealed_manifest.csv');need(len(qc)==31 and len(mf)==27 and sum(int(x['excluded']) for x in qc)==4,'SA_QC_COUNTS');out={}
    for x in mf:
        f=q.file_under(root,x['path']);checked(f,x['sha256']);need(x['model']=='M2' and x['participant_id'] not in out,'SA_SEAL_MODEL_OR_DUP');df=pd.read_parquet(f,engine='pyarrow');need(len(df)==int(x['rows']) and set(df.participant_id.astype(str))=={x['participant_id']},'SA_SEAL_SCHEMA');out[x['participant_id']]=df
    need(set(out)=={x['participant_id'] for x in qc if not int(x['excluded'])},'SA_QC_SEAL_COVERAGE');return qc,out

def grid_audit(p,out):
    import inspect
    qc,seals=sa_seals(p);report=[];defect=False
    for r in qc:
        if int(r['excluded']):continue
        pid=r['participant_id'];df=seals[pid]
        for typ in ('watch_primary','psg_sensitivity'):
            g=df[df.window_type==typ].epoch_relative_s.to_numpy(float);left,right=(float(r['window_start_s']),float(r['window_end_s'])) if typ=='watch_primary' else (0.,float(r['label_last_epoch_end_s']));expected=s1.lattice(0.,left,right);ok=np.array_equal(g,expected);defect|=not ok and typ=='watch_primary';report.append({'participant_id':pid,'window_type':typ,'start_s':left,'end_s':right,'t0_s':0,'expected_epochs':len(expected),'actual_epochs':len(g),'grid_exact':ok,'epochs_after_psg':int(np.sum(g>=float(r['label_last_epoch_end_s']))),'first_grid_difference':next((f'{i}:{a}!={b}' for i,(a,b) in enumerate(zip(expected,g)) if a!=b),'length mismatch' if len(expected)!=len(g) else '')})
    # Check code paths explicitly, with actual source line ranges and source hashes.
    from src.t02_pipeline import a4_features as ft, a6
    evidence=[]
    for fn,statement in [(a5.read_filtered,'Sensor crop is fixed relative PSG clock [0,57600], not label extent.'),(a5.epoch_signals,'Fixed 30 s grid: default 57600 s and origin 0.'),(a5.extract_session,'Primary HDCZA uses full present sensor support; label_end only defines sensitivity and historical duration QC.'),(ft.feature_packet,'Primary features select complete epochs inside supplied window.'),(a6.run_p6,'Historical QC uses the PSG label endpoint for the sensitivity path; use sealed QC endpoint, not stage values, in this adapter.'),(w.qc_window_bounds,'Walch uses accepted sealed grid with explicit QC bounds.'),(w.features,'Walch features use passed grid, no label extent.'),(w.external,'Walch external iterates sealed grids; no label restriction before prediction.')]:
        src,line=inspect.getsourcelines(fn);f=Path(inspect.getsourcefile(fn));evidence.append({'source':f.relative_to(p).as_posix(),'start_line':line,'end_line':line+len(src)-1,'sha256':sha(f),'finding':statement})
    table(out/'grid_audit.csv',report);jput(out/'grid_audit.json',{'SA_GRID_DEFECT':'YES' if defect else 'NO','C1':'NO (fixed relative clock t0=0, documented PSG start by T02-A5; dataset anchor property, not inferred from scored label extent)','M1':'YES' if defect else 'NO','QC_note':'Historical A5 duration QC uses label endpoint; exclusions are frozen, not redefined. Sensitivity window intentionally reference-conditional. No repair.','code_evidence':evidence,'all_grids_exact':all(x['grid_exact'] for x in report)})
    return 'YES' if defect else 'NO'

def walch_records(p,data,corrected):
    records=data[0];root=p/'outputs/Q3/S3'/('corrected_features' if corrected else 'replay')/'feature_checkpoints';rr=[]
    for r in records:
        path=root/f'{r["pid"]}_night{int(r["night_index"]):02d}.json';checked(path,path.with_suffix('.json.sha256').read_text().strip());d=read(path)['result'];X=np.asarray(d['X'],dtype=float);g=r['primary_epoch'];y=r['primary_y'];need(X.shape==(len(g),3) and len(y)==len(g),'WALCH_TRAIN_FEATURE_SHAPE '+str(path));rr.append(dict(pid=r['pid'],night=r['night_index'],X=X,time=g,y=y))
    need(len(rr)==237 and len({x['pid'] for x in rr})==47,'WALCH_FULL_TRAIN_COHORT');return rr

def sa_score(p,out,preds,qc,model,selection):
    # All prediction payloads are write-once and authenticated BEFORE loading PSG stage codes.
    mf=rows(out/'prediction_manifest.csv');checked(out/'prediction_manifest.csv',(out/'prediction_manifest.sha256').read_text().strip());need(len(mf)==27,'SA_PREDICTION_MANIFEST_COUNT')
    for x in mf:
        checked(out/x['path'],x['sha256']);need(x['selection_sha256']==sha(out/'selection.json'),'SA_SELECTION_CHAIN');r=rows(out/x['path']);pid=x['participant_id'];need(len(r)==int(x['rows'])==len(preds[pid]),'SA_SEALED_ROWS');frame=preds[pid].copy()
        for kind in ('watch_primary','psg_sensitivity'):
            rr=[a for a in r if a['window_type']==kind];ix=frame.index[frame.window_type==kind];need(len(rr)==len(ix) and np.array_equal([float(a['epoch_relative_s']) for a in rr],frame.loc[ix,'epoch_relative_s'].to_numpy(float)),'SA_SEALED_GRID');binary_equal(frame.loc[ix,'pred_sleep'].to_numpy(int),[int(a['pred_sleep']) for a in rr],'SA_SEALED_BINARY '+pid+' '+kind);frame.loc[ix,'pred_sleep']=[int(a['pred_sleep']) for a in rr];frame.loc[ix,'p_sleep']=[float(a['p_sleep']) for a in rr]
        preds[pid]=frame
    measures,ep=t.external_measures(p.parent/'Shared_Data',p,preds,qc);rr=[];extra=[];by={x['participant_id']:x for x in qc}
    for typ in ('watch_primary','psg_sensitivity'):
        vals=[x for x in measures if x['window_type']==typ];need(len(vals)==27,'SA_SESSION_COUNT');e=np.asarray([x['error_min'] for x in vals]);b=float(np.mean(e));sd=float(np.std(e,ddof=1));y=[x['y'] for x in ep if x['window_type']==typ];pr=[x['pred'] for x in ep if x['window_type']==typ];met=st.epoch_metrics(y,pr);v={'window_type':typ,'n_sessions':27,'bias_min':b,'MAE_min':float(np.mean(abs(e))),'LoA_lower_min':b-1.96*sd,'LoA_upper_min':b+1.96*sd,**met,'WSS_kappa_band':st.kappa_wss(met['kappa'])}
        if model==NN:v.update(n_excluded_a5=4,accuracy=float(np.mean(np.asarray(y)==pr)),threshold=selection['threshold'],inner_macro_F1=selection['mean_macro_f1'])
        rr.append(v)
    for pid,df in preds.items():
        z=df[df.window_type=='watch_primary'];end=float(by[pid]['label_last_epoch_end_s']);g=z.epoch_relative_s.to_numpy(float);pred=z.pred_sleep.to_numpy(int);extra.append({'participant_id':pid,'PSG_end_s':end,'predicted_sleep_after_PSG_min':float(np.sum((g>=end)&(pred==1))*.5),'epochs_after_PSG':int(np.sum(g>=end))})
    return rr,measures,extra

def external(p,out,corrected,model,token):
    from src.t03c.walch_adapter import adapt_motion_hr
    from sklearn.model_selection import KFold
    data=q.load_data(p,corrected);records=data[0];cfg=data[-1];need(len(records)==237 and len({x['pid'] for x in records})==47,'SA_FULL_TRAIN_COHORT');qc,seals=sa_seals(p);by={x['participant_id']:x for x in qc};sources,_=a5.source_paths(p.parent/'Shared_Data');sources={pid:(mo,hr) for pid,mo,hr,_ in sources};need(len(sources)==31,'SA_SOURCE_COUNT')
    if model=='M2':
        group=mm.inner_participant_folds({x['pid'] for x in records},0,cfg,external=True)
        tuned=q.checkpoint(out/'tuning_checkpoint.json',token+'M2',lambda:mm.tune(records,group,'M2',cfg,outer_fold=5));sel={'model':'M2','params':tuned['params'],'mean_macro_f1':tuned['mean_macro_f1'],'n_participants':47,'n_nights':237,'inner_folds':group}
        if not corrected:
            old=read(p/'outputs/T02/a6_full_bidsleep_tuning.json');need(sel['params']==old['params'],'FIRST_DIFFERENCE SA_M2_PARAMS expected='+str(old['params'])+' actual='+str(sel['params']));eq(old['mean_macro_f1'],sel['mean_macro_f1'],'SA_M2_INNER_MEAN')
        X,y=mm.training_xy(records,'M2');fit=mm.fit_lr(X,y,'M2',sel['params']['C'])
    else:
        checkout,_=s3.upstream(p);api=w.imports(checkout);factory=s3.factories_for(p,api)[NN];records=walch_records(p,data,corrected);pids=sorted({x['pid'] for x in records});group={}
        for k,(_,va) in enumerate(KFold(n_splits=cfg['external_inner']['n_splits'],shuffle=True,random_state=SEED).split(pids)):
            for i in va:group[pids[int(i)]]=k
        def tuning():
            th,score,folds=w.tune(factory,records,group,cfg['probability_thresholds'],s3.score);return {'threshold':float(th),'mean_macro_f1':float(score),'inner_scores':[float(x) for x in folds]}
        tuned=q.checkpoint(out/'tuning_checkpoint.json',token+'WALCH',tuning);sel={'model':NN,'params':factory.get_params(deep=False),**tuned,'n_participants':47,'n_nights':237,'inner_folds':group}
        if not corrected:
            old=one(rows(p/'outputs/T03C/walch_sleepaccel.csv'),window_type='watch_primary');eq(old['threshold'],sel['threshold'],'SA_WALCH_THRESHOLD');eq(old['inner_macro_F1'],sel['mean_macro_f1'],'SA_WALCH_INNER_MEAN')
        fit=w.fit(factory,records);sel['params']=fit.get_params(deep=False)
    sel.update(label=CLASS if corrected else 'REPLAY',analysis='PRESPECIFIED_EXTERNAL_TRANSFER' if model=='M2' else 'EXPLORATORY',input_token=token);jput(out/'selection.json',sel);h=sha(out/'selection.json');put(out/'selection.sha256',(h+'\n').encode());log('Q3_S4B_SA_SELECTION_SHA '+model+' '+h)
    preds={};manifest=[];geometries=[]
    for pid in sorted(seals):
        ref=seals[pid];qr=by[pid];mo,hr=sources[pid];f=out/'prediction_checkpoints'/f'{pid}.json'
        def predict_one():
            chunks=[];geo=[];end=float(qr['label_last_epoch_end_s'])
            if model=='M2':
                accel,_=a5.read_filtered(mo,4,r'\s+');heart,_=a5.read_filtered(hr,2,',');gen,packet=a5.extract_session(pid,accel,heart,end);need(packet is not None and not gen['excluded'],'SA_FROZEN_QC_DIFF '+pid)
                for col in ('window_start_s','window_end_s','window_hours','real_valid_hours','real_first_s','real_last_s','no_window','excluded','label_last_epoch_end_s'):eq(qr[col],gen[col],'SA_QC/'+pid+'/'+col)
            for kind,prefix in [('watch_primary','primary'),('psg_sensitivity','sensitivity')]:
                frame=ref[ref.window_type==kind];g=frame.epoch_relative_s.to_numpy(float);need(len(g)>0,'SA_EMPTY_GRID '+pid)
                if model=='M2':
                    gg=packet[prefix+'_epoch'];need(np.array_equal(gg,g),'SA_M2_GRID_FIRST_DIFF '+pid+' '+kind);prob=mm.predict_lr(fit,packet[prefix+'_X']);pred=mm.smooth((prob>=sel['params']['threshold']).astype(np.int8),sel['params']['smoothing'])
                else:
                    left,right,source=w.qc_window_bounds(qr,kind,g);audit={};xx=w.features((mo,r'\s+'),(hr,','),g,left,right,api,out,adapt_motion_hr,audit);need(np.isfinite(xx).all(axis=1).any(),'SA_WALCH_ADDITIONAL_EXCLUSION '+pid);prob=w.predict(fit,{'X':xx});pred=(prob>=sel['threshold']).astype(np.int8);geo.append({'participant_id':pid,'window_type':kind,'window_start_s':left,'window_end_s':right,'geometry_source':source,**audit})
                if not corrected and model=='M2':
                    old=frame.pred_sleep.to_numpy(np.int8);binary_equal(old,pred,'SA_M2_BINARY '+pid+' '+kind);oldp=frame.p_sleep.to_numpy(float);badp=np.flatnonzero(~np.isclose(oldp,prob,atol=TOL,rtol=0));need(not len(badp),'FIRST_DIFFERENCE SA_M2_PROB '+pid+' '+kind+' '+(str(badp[0]) if len(badp) else ''))
                chunks.append({'window_type':kind,'epoch_relative_s':g.tolist(),'p_sleep':prob.tolist(),'pred_sleep':pred.astype(int).tolist()})
            return {'chunks':chunks,'geometry':geo}
        val=q.checkpoint(f,token+h+pid,predict_one);frame=ref.copy();geometries+=val['geometry'];flat=[]
        for x in val['chunks']:
            ix=frame.index[frame.window_type==x['window_type']];g=frame.loc[ix,'epoch_relative_s'].to_numpy(float);need(np.array_equal(g,x['epoch_relative_s']),'SA_CHECKPOINT_GRID');pr=np.asarray(x['pred_sleep'],dtype=np.int8);need(np.isin(pr,[0,1]).all(),'SA_PREDICTION_NONBINARY');frame.loc[ix,'pred_sleep']=pr;frame.loc[ix,'p_sleep']=x['p_sleep'];flat.extend({'participant_id':pid,'window_type':x['window_type'],'epoch_relative_s':float(a),'p_sleep':float(b),'pred_sleep':int(c)} for a,b,c in zip(g,x['p_sleep'],pr))
        dest=out/'predictions'/f'{pid}.csv';table(dest,flat);manifest.append({'participant_id':pid,'model':model,'path':dest.relative_to(out).as_posix(),'sha256':sha(dest),'rows':len(flat),'selection_sha256':h});preds[pid]=frame;log('Q3_S4B_SA_SESSION '+model+' '+pid)
    table(out/'prediction_manifest.csv',manifest);put(out/'prediction_manifest.sha256',(sha(out/'prediction_manifest.csv')+'\n').encode());log('Q3_S4B_SA_PREDICTION_SHA '+model+' '+sha(out/'prediction_manifest.csv'))
    rr,meas,extra=sa_score(p,out,preds,qc,model,sel)
    if not corrected:
        target=p/('outputs/T03/sleepaccel.csv' if model=='M2' else 'outputs/T03C/walch_sleepaccel.csv');compare(rows(target),rr,('window_type',),'SA_REPLAY_'+model)
        if model==NN:
            target=p/'outputs/T03C/walch_sleepaccel_window_geometry.csv';compare(rows(target),geometries,('participant_id','window_type'),'SA_WALCH_GEOMETRY')
    for x in rr:x.update(label=CLASS if corrected else 'REPLAY',conditional_label='REFERENCE_CONDITIONAL_SENSITIVITY' if x['window_type']=='psg_sensitivity' else '',analysis=sel['analysis'])
    table(out/'sleepaccel.csv',rr);table(out/'per_session.csv',meas);table(out/'post_psg_sleep.csv',extra)
    if geometries:table(out/'window_geometry.csv',geometries)
    v=next(x for x in rr if x['window_type']=='watch_primary');return {'status':'PASS','bias':v['bias_min'],'mae':v['MAE_min'],'kappa':v['kappa']}

def numeric(x):
    try:
        z=float(x);return z if math.isfinite(z) else None
    except (ValueError,TypeError):return None

def comparison(old,new,keys,item,source):
    aa={tuple(str(x[k]) for k in keys):x for x in old};bb={tuple(str(x[k]) for k in keys):x for x in new};rr=[]
    for k in sorted(aa.keys()|bb.keys()):
        a=aa.get(k,{});b=bb.get(k,{})
        for f in sorted(set(a)|set(b)):
            if f in keys:continue
            x,y=a.get(f,''),b.get(f,'');v,z=numeric(x),numeric(y)
            if v is None and z is None:continue
            rr.append({'item':item,'source':source,'key':json.dumps(k),'field':f,'old':x,'new':y,'difference':z-v if v is not None and z is not None else None,'old_label':OLD,'new_label':CLASS,'status':'COMPUTED' if z is not None else 'NOT_AVAILABLE'})
    return rr

def flatten(d,prefix=''):
    rr=[]
    for k,v in sorted(d.items()):
        path=prefix+'/'+str(k)
        if isinstance(v,dict):rr.extend(flatten(v,path))
        elif not isinstance(v,list):rr.append({'key':path,'value':v})
    return rr

def superseded(p,out,status):
    rr=[];root=p/'outputs/P2/FINAL/p2_results_master.csv';a=out/'B/corrected';c=out/'C/corrected';sm=read(c/'bidsleep_window_summary.json') if status['C']['status']=='PASS' else None;studies=rows(a/'A8_M1_meta_studies.csv') if status['B']['status']=='PASS' else None;pooled=rows(a/'A8_M1_meta_pooled.csv') if studies is not None else None;end=rows(a/'A8B_M1_endpoints.csv') if studies is not None else None
    for i,x in enumerate(rows(root),1):
        name=x['analysis'];metric=x['metric'];old=x['value'];oldlo=x['CI_lower'];oldhi=x['CI_upper'];new=old;lo=oldlo;hi=oldhi;dep=False;reason='Independent of corrected BIDSleep watch pipeline';state='UNAFFECTED';loc=json.loads(x['source_locator'])
        if name=='A8B_M1':
            dep=True;reason='BIDSleep watch M1 endpoint';z=one(end,endpoint=metric) if end is not None else None
            new=z['value_min'] if z else '';lo=z['ci_lower_min'] if z else '';hi=z['ci_upper_min'] if z else ''
        elif name=='A8_BIDSleep_M1' or name in ('A8_DL','A8_REML'):
            dep=True;reason='BIDSleep M1 study or pooled A8';z=(one(studies,study='BIDSleep_M1') if name=='A8_BIDSleep_M1' else one(pooled,method=name[3:])) if studies is not None else None;new=z[metric] if z else '';lo=z['ci95_lower_min'] if z and metric=='delta3_min' else oldlo if z else '';hi=z['ci95_upper_min'] if z and metric=='delta3_min' else oldhi if z else ''
        elif name.startswith('BIDSleep_window_'):
            dep='raw_recording_outside_dreem_min' not in name and metric not in ('n_nights',);reason='Corrected watch geometry' if dep else 'Full raw recording and native Dreem span unchanged (or cohort count unchanged)';z=sm
            if z is not None:
                for k in loc:z=z[k]
                new=z
                if not dep:eq(old,new,'P2_UNAFFECTED_WINDOW '+name+' '+metric)
            elif dep:new=''
        elif name=='R3_BIDSleep_comparison':reason='Only native EEG/reference labels, unchanged cohort';state='UNAFFECTED' if status['E']['status']=='PASS' else 'UNVERIFIED_REFERENCE_COHORT'
        elif name=='A8_EESM19_M1':reason='EESM19 R1 independent: R1_TRANSFER=NOT_RUN'
        if dep:state=OLD if new!='' else 'SUPERSEDED_NEW_NOT_AVAILABLE'
        rr.append({'master_row_1based':i,'dataset':x['dataset'],'analysis':name,'metric':metric,'source_file':x['source_file'],'source_locator':x['source_locator'],'old_value':old,'new_value':new,'old_CI_lower':oldlo,'old_CI_upper':oldhi,'new_CI_lower':lo,'new_CI_upper':hi,'status':state,'reason':reason})
    table(out/'p2_superseded_rows.csv',rr)

def final_comparisons(p,out,status):
    rr=[]
    if (out/'A/corrected/equivalence.csv').is_file():rr+=comparison(rows(p/'outputs/T03C/equivalence.csv'),rows(out/'A/corrected/equivalence.csv'),('cohort',),'A','equivalence.csv')
    if status['B']['status']=='PASS':
        for f,keys in [('A8_M1_meta_studies.csv',('study',)),('A8_M1_meta_pooled.csv',('method',)),('A8B_M1_endpoints.csv',('endpoint',))]:
            old=read(p/'outputs/P2/EESM19/R1/bidsleep_m1_pooling.json')['endpoints'] if f=='A8B_M1_endpoints.csv' else rows(p/'outputs/P2/EESM19/R1B'/f);rr+=comparison(old,rows(out/'B/corrected'/f),keys,'B',f)
    if status['C']['status']=='PASS':
        rr+=comparison(rows(p/'outputs/P2/EESM19/R1B/bidsleep_window_geometry.csv'),rows(out/'C/corrected/bidsleep_window_geometry.csv'),('participant_id','night_index'),'C','bidsleep_window_geometry.csv')
        rr+=comparison(flatten(read(p/'outputs/P2/EESM19/R1B/bidsleep_window_summary.json')),flatten(read(out/'C/corrected/bidsleep_window_summary.json')),('key',),'C','bidsleep_window_summary.json')
    if status['D']['status']=='PASS':
        for lane,target in [('M2','outputs/T03/sleepaccel.csv'),('Walch','outputs/T03C/walch_sleepaccel.csv')]:
            old=out/'D/replay'/lane;new=out/'D/corrected'/lane;rr+=comparison(rows(p/target),rows(new/'sleepaccel.csv'),('window_type',),'D',lane+'/sleepaccel.csv');rr+=comparison(flatten(read(old/'selection.json')),flatten(read(new/'selection.json')),('key',),'D',lane+'/selection.json')
            for f,keys in [('per_session.csv',('participant_id','window_type')),('post_psg_sleep.csv',('participant_id',))]:rr+=comparison(rows(old/f),rows(new/f),keys,'D',lane+'/'+f)
    if rr:table(out/'old_new_comparison.csv',rr)
    else:jput(out/'old_new_comparison_unavailable.json',{'reason':'No successful comparable results'})
    superseded(p,out,status)

def snapshot(p):
    z={}
    for d in ('src','outputs','plan','configs','audit','reports','logs','figures','tests','release','manuscript'):
        for f in sorted((p/d).rglob('*')):
            if not (f.is_file() or f.is_symlink()):continue
            rel=f.relative_to(p).as_posix()
            if rel.startswith(BASE+'/') or '__pycache__' in f.parts:continue
            z[rel]=checked(f)
    z['PROJECT_STATE.md']=checked(p/'PROJECT_STATE.md');z.update(s1.historical(p));return z

def preflight(p,bundle):
    s4.check_env(False,p);raw=q.preflight(p,bundle);s1.apis(p)
    for stage,nr,nc in [('S2',58,92),('S3',586,690),('S4A',105,95)]:
        root=p/'outputs/Q3'/stage;d=read(root/'t7_manifest.json');need(d['seeds']==[1,12345] and d['byte_identical'] is True and len(d['replay_files'])==nr and len(d['corrected_files'])==nc,'T7_NOT_ACCEPTED '+stage)
        for k,h in d['corrected_files'].items():checked(q.file_under(root/('corrected' if stage=='S4A' else ''),k),h)
        for k,h in d['replay_files'].items():checked(q.file_under(root/('replay' if stage!='S3' else ''),k),h)
    need(read(p/'outputs/Q3/S4A/summary.json')['status']=='PASS','S4A_NOT_PASS');need('Q3-S4A ACCEPTED' in (p/'reports/DIRECTOR_REVIEW_Q3_S4A_2026-12-03.md').read_text(encoding='utf8'),'S4A_DIRECTOR_ACCEPTANCE_MISSING')
    for rel,h in inp.LOCKS.items():checked(p/rel,h)
    for f in ('equivalence.csv','walch_sleepaccel.csv','walch_sleepaccel_window_geometry.csv','walch_source_audit_v2.json'):manifest_file(p,'outputs/T03C/'+f,'outputs/T03C/t03c_output_sha256_manifest.csv','path')
    for rel,h in sorted({(x['source_file'],x['source_SHA256']) for x in rows(p/'outputs/P2/FINAL/p2_results_master.csv')}):checked(p/rel,h)
    qc,seals=sa_seals(p);del seals
    sources,sa=a5.source_paths(p.parent/'Shared_Data');raw_sa={str(path.relative_to(p.parent/'Shared_Data/raw').as_posix()):sa[(pid,kind)] for pid,mo,hr,lab in sources for kind,path in [('motion',mo),('hr',hr),('labels',lab)]};need(len(raw_sa)==93,'SA_RAW_COUNT')
    checkout,up=s3.upstream(p);py=p/s3.ENVROOT/'.venv_t03ca2_walch/Scripts/python.exe';checked(py);subprocess.run([str(py),'-m','src.q3.q3_s4b','--project',str(p),'--phase','env'],cwd=p,check=True)
    log('Q3_S4B_PREFLIGHT=PASS S1_S2_S3_S4A_SHA=PASS RAW_BIDSLEEP='+str(len(raw))+' RAW_SLEEPACCEL='+str(len(raw_sa)))
    return {**{'BIDSleep_v1.0.1/extracted/'+k:h for k,h in raw.items()},**raw_sa},py,checkout,up

def stage_diff(p,before):
    a=p/'outputs/Q3/S4A/protected_before.json';b=p/'outputs/Q3/S4A/protected_after.json';need(read(a)==read(b),'S4A_OWN_PROTECTION_MISMATCH');prev=read(b);mutable=lambda r:r=='PROJECT_STATE.md' or r.startswith(('reports/','plan/task_orders/'));diff=[]
    for rel,h in sorted(prev.items()):
        if before.get(rel)!=h:
            need(mutable(rel),'PRIOR_PROTECTED_SHA_MISMATCH '+rel);diff.append({'path':rel,'previous_sha256':h,'current_sha256':before.get(rel),'reason':'Director inter-stage mutable file'})
    for rel,h in sorted(before.items()):
        if rel not in prev and mutable(rel):diff.append({'path':rel,'previous_sha256':None,'current_sha256':h,'reason':'Director inter-stage addition'})
    return diff

def synthetic(p):
    s1.apis(p)
    # Numerical tests include true failure cases; old A8 values are independently known in shipped context.
    need(outside(0,180,30,120)==1.5 and outside(0,60,0,60)==0 and outside(0,60,90,120)==1,'OUTSIDE_SPAN_TEST')
    need(np.array_equal(s1.lattice(0,5,95),np.array([30.,60.])), 'FULL_EPOCH_TEST')
    need(np.array_equal(s1.lattice(0,0,120),np.array([0.,30.,60.,90.])), 'FIXED_GRID_TEST')
    ss=[{'delta3_min':0,'variance_min2':1},{'delta3_min':4,'variance_min2':1}];po=pool(ss);need(abs(po[0]['delta3_min']-2)<1e-12 and abs(po[0]['tau2_min2']-7)<1e-12 and abs(po[1]['tau2_min2']-7)<1e-12,'META_ANALYTIC_TEST')
    if (p/'outputs/P2/EESM19/R1B/A8_M1_meta_studies.csv').is_file():
        old=rows(p/'outputs/P2/EESM19/R1B/A8_M1_meta_studies.csv');want=rows(p/'outputs/P2/EESM19/R1B/A8_M1_meta_pooled.csv');compare(want,pool(old),('method',),'SYNTHETIC_META_REFERENCE',list(po[0]))
    d=np.linspace(-10,10,2000);z=core.c2_from_draws(0,d,41,'test','synthetic');need(z['ci95_vs_10min']=='COMPLETELY_BELOW' and z['bootstrap_replicates']==2000,'EQUIV_TEST')
    try:eq(0,1e-5,'MUTATION');raise AssertionError('REPLAY_GATE_DID_NOT_FAIL')
    except RuntimeError as ex:need('FIRST_DIFFERENCE' in str(ex),'REPLAY_MUTATION_TEST')
    need(q.eligible({'valid_expert':'YES','no_window':0,'window_overlap':0}) and not q.eligible({'valid_expert':'YES','no_window':1,'window_overlap':0}),'COHORT_TEST')
    # Test binary and mask rule using original T03 native TST adapter.
    binary_equal([0,1,0],[0,1,0],'SYNTHETIC_BINARY')
    try:binary_equal([0,1,0],[0,0,0],'SYNTHETIC_BINARY');raise AssertionError('BINARY_GATE_DID_NOT_FAIL')
    except RuntimeError as ex:need('index=1' in str(ex),'BINARY_MUTATION_TEST')
    log('Q3_S4B_SYNTHETIC=PASS outside_geometry full_epoch fixed_grid meta_analytic meta_old_reference equivalence replay_mutation eligibility binary_exact')

def do_stage(p,out,item,phase,token):
    corrected=phase=='corrected';out.mkdir(parents=True,exist_ok=True);s1.apis(p)
    if item=='A':return equivalence(p,out,corrected)
    if item=='B':return meta(p,out,corrected)
    if item=='C':return geometry(p,out,corrected,token)
    if item=='E':return reference(p,out)
    if item=='D0':return {'status':'PASS','grid_defect':grid_audit(p,out)}
    if item=='D_M2':return external(p,out,corrected,'M2',token)
    if item=='D_Walch':return external(p,out,corrected,NN,token)
    raise RuntimeError('UNKNOWN_ITEM '+item)

def child(p,out,item,phase,token):
    if phase=='corrected':
        root=p/BASE
        if item in ('D_M2','D_Walch'):
            gate=read(root/'D/replay_gate.json');need(gate['status']=='PASS' and gate['token']==token,'SA_REPLAY_GATE_MISSING')
            for lane in ('M2','Walch'):need(inv(root/'D/replay'/lane)==gate['files'][lane],'SA_REPLAY_GATE_SHA '+lane)
        else:
            gate=read(root/item/'replay_gate.json');need(gate['status']=='PASS' and gate['token']==token and inv(root/item/'replay')==gate['files'],'REPLAY_GATE_MISSING_OR_SHA '+item)
    # Stage-level checkpoints are verified against all emitted payloads. A failed or incomplete stage is not a PASS checkpoint.
    marker=out/'complete.json';out.mkdir(parents=True,exist_ok=True)
    if marker.exists():
        d=read(marker);need(d['token']==token and d['files']=={k:h for k,h in inv(out).items() if k!='complete.json'},'CHECKPOINT_SHA '+str(marker));return d['result']
    result=do_stage(p,out,item,phase,token);jput(marker,{'token':token,'result':result,'files':inv(out)});return result

def run_child(p,out,item,phase,token,seed,exe):
    env={**os.environ,'PYTHONHASHSEED':str(seed)};cmd=[str(exe),'-m','src.q3.q3_s4b','--project',str(p),'--stage',str(out),'--phase',phase,'--item',item,'--token',token]
    # Stream output, preserve first explicit failure from child.
    proc=subprocess.Popen(cmd,cwd=p,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,encoding='utf8',errors='replace',bufsize=1);first=None
    for line in proc.stdout:
        print(line,end='',flush=True)
        if line.startswith('Q3_S4B_ITEM_FAILURE=') and first is None:first=line.rstrip().split('=',1)[1]
    rc=proc.wait();need(rc==0,first or f'CHILD_EXIT {item} {phase} rc={rc}');d=read(out/'complete.json');need(d['token']==token and d['files']=={k:h for k,h in inv(out).items() if k!='complete.json'},'CHILD_CHECKPOINT_SHA');return d['result']

def t7_pair(p,stage,item,phase,token,exe):
    roots=[stage/f'seed_{seed}' for seed in (1,12345)];res=[];files=[]
    for seed,root in zip((1,12345),roots):
        log(f'Q3_S4B_PHASE={item}/{phase} seed={seed}');res.append(run_child(p,root,item,phase,token,seed,exe));files.append(inv(root))
    diff=[k for k in sorted(files[0].keys()|files[1].keys()) if files[0].get(k)!=files[1].get(k)];need(not diff,'T7_FIRST_DIFFERENCE '+repr(diff[:1]));need(res[0]==res[1] and files[0],'T7_RESULT_MISMATCH');log(f'Q3_S4B_T7={item}/{phase} PASS files={len(files[0])}/{len(files[0])}');return res[0],files[0],roots[0]

def publish(root,src,files):
    for k,h in sorted(files.items()):f=src/k;checked(f,h);put(root/k,f.read_bytes())

def execute(p,bundle):
    out=p/BASE;before=None;raw=None;up=None;checkout=None;overall='FAIL';prot='NA/NA';n=0;stat={x:{'status':'FAIL','replay':'NOT_RUN','reason':'NOT_RUN'} for x in 'ABCDE'};grid='NA';sa_replay='FAIL';failure=None;gatefiles={}
    log('PROJECT_ID='+PROJECT+' ORDER_ID='+ORDER)
    try:
        raw,py,checkout,up=preflight(p,bundle);before=snapshot(p);diff=stage_diff(p,before);out.mkdir(parents=True,exist_ok=True);jput(out/'protected_before.json',before);jput(out/'director_interstage_differences.json',diff);log('Q3_S4B_DIRECTOR_INTERSTAGE_CHANGES='+str(len(diff)));[log('DIRECTOR_INTERSTAGE_PATH='+x['path']) for x in diff]
        token=hashlib.sha256(q.jb({'context':read(bundle/'context_sha256.json'),'protected':before,'raw':raw,'upstream':up,'adapter':sha(Path(__file__))})).hexdigest();jput(out/'input_manifest.json',{'token':token,'raw':raw,'upstream':up,'adapter_sha256':sha(Path(__file__))});synthetic(p)
        work=out/'work'/token
        for item in ('A','B','C','D','E'):
            try:
                if item=='D':
                    z,f,r=t7_pair(p,work/'D0','D0','replay',token,sys.executable);n+=len(f);grid=z['grid_defect'];publish(out/'D/grid_check',r,f);gatefiles['D0']=f
                    lanes=[('M2','D_M2',sys.executable),('Walch','D_Walch',py)];replayed={}
                    for lane,it,exe in lanes:
                        z,f,r=t7_pair(p,work/'D'/lane/'replay',it,'replay',token,exe);need(z['status']=='PASS','SA_REPLAY_FAILED '+lane);n+=len(f);publish(out/'D/replay'/lane,r,f);gatefiles[it+'_replay']=f;replayed[lane]=f
                    sa_replay='PASS';jput(out/'D/replay_gate.json',{'status':'PASS','token':token,'files':replayed});stat[item]['replay']='PASS';result={}
                    for lane,it,exe in lanes:
                        need(read(out/'D/replay_gate.json')['files'][lane]==inv(out/'D/replay'/lane),'SA_REPLAY_GATE_SHA');z,f,r=t7_pair(p,work/'D'/lane/'corrected',it,'corrected',token,exe);need(z['status']=='PASS','SA_CORRECTED_FAILED '+lane);n+=len(f);publish(out/'D/corrected'/lane,r,f);gatefiles[it+'_corrected']=f;result[lane]=z
                    stat[item]={'status':'PASS','replay':'PASS',**result}
                elif item=='E':
                    z,f,r=t7_pair(p,work/'E','E','replay',token,sys.executable);n+=len(f);publish(out/'E',r,f);gatefiles['E']=f;stat[item]={'replay':'NOT_APPLICABLE',**z}
                else:
                    z,f,r=t7_pair(p,work/item/'replay',item,'replay',token,sys.executable);need(z['status']=='PASS','REPLAY_FAILED '+item);n+=len(f);publish(out/item/'replay',r,f);gatefiles[item+'_replay']=f;stat[item]['replay']='PASS';jput(out/item/'replay_gate.json',{'token':token,'status':'PASS','files':f});need(inv(out/item/'replay')==read(out/item/'replay_gate.json')['files'],'REPLAY_GATE_SHA '+item)
                    z,f,r=t7_pair(p,work/item/'corrected',item,'corrected',token,sys.executable);n+=len(f);publish(out/item/'corrected',r,f);gatefiles[item+'_corrected']=f;stat[item]={'replay':'PASS',**z}
                log('Q3_S4B_ITEM='+item+' '+stat[item]['status'])
            except Exception as e:
                stat[item].update(status='FAIL',reason=str(e));log('Q3_S4B_ITEM_STOP '+item+' '+str(e));log('Q3_S4B_CONTINUE_OTHER_ITEMS')
        final_comparisons(p,out,stat);jput(out/'t7_manifest.json',{'seeds':[1,12345],'verified_files':gatefiles,'file_count':n,'note':'Only successfully matched pairs included; failed items retain their first difference.'});overall='PASS' if all(x['status']=='PASS' for x in stat.values()) else 'PARTIAL';jput(out/'summary.json',{'PROJECT_ID':PROJECT,'ORDER_ID':ORDER,'status':overall,'items':stat,'SA_GRID_DEFECT':grid,'SA_REPLAY':sa_replay,'T7':f'{n}/{n}'})
    except Exception as e:failure=str(e);traceback.print_exc();log('Q3_S4B_FATAL='+failure)
    finally:
        if before is not None:
            try:
                after=snapshot(p);prot=f'{sum(after.get(k)==v for k,v in before.items())}/{len(before)}';jput(out/'protected_after.json',after);need(after==before,'PROTECTED_CHANGED '+repr([k for k in sorted(set(after)|set(before)) if after.get(k)!=before.get(k)][:1]));
                for rel,h in raw.items():checked(p.parent/'Shared_Data/raw'/rel,h)
                for rel,h in up.items():checked(checkout/rel,h)
                log('Q3_PROTECTED_POST=PASS files='+prot);log('Q3_RAW_POST=PASS files='+str(len(raw)))
            except Exception as e:overall='FAIL';failure=str(e);log('Q3_S4B_POST_FAILURE='+failure)
        log('=== DIRECTOR HANDOFF ===');log('PROJECT_ID='+PROJECT+' ORDER_ID='+ORDER);log('CLASS='+CLASS+' OLD='+OLD);log('DOWNLOAD=NONE PACKAGE_INSTALL=NONE DEVIATION_LOG=UNCHANGED P2_EDIT=NONE SCOPE=Q3_S4B_ONLY');log('ITEM_STATUS='+json.dumps(stat,sort_keys=True));log('SA_WALCH_OLD_BINARY_SEAL=NOT_REPORTED_IN_ACCEPTED_SOURCE; old table, threshold, inner mean and geometry replay required');log('UNVERIFIED_OR_NOT_RUN='+str(failure or [k for k,v in stat.items() if v['status']!='PASS']));
        b=stat['B'];c=stat['C'];d=stat['D'];m=d.get('M2',{});w0=d.get('Walch',{});na='NA[NA;NA]';log(f"Q3_S4B={overall} EQUIV={stat['A']['status']} A8={b['status']} M1_DELTA3={b.get('m1',na)} POOLED={b.get('pool',na)} I2={b.get('I2','NA')} WINDOW={c['status']} WIN_OUT_MED_P95={c.get('med_p95','NA,NA')} SA_REPLAY={sa_replay} SA_M2_BIAS={m.get('bias','NA')} SA_M2_MAE={m.get('mae','NA')} SA_M2_KAPPA={m.get('kappa','NA')} SA_WALCH_BIAS={w0.get('bias','NA')} SA_WALCH_MAE={w0.get('mae','NA')} SA_WALCH_KAPPA={w0.get('kappa','NA')} SA_GRID_DEFECT={grid} REFNOISE_UNAFFECTED={stat['E'].get('unaffected','NO')} T7={n}/{n} PROTECTED={prot}")
    return 0 if overall=='PASS' else 41 if overall=='PARTIAL' else 40

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--project',type=Path,required=True);ap.add_argument('--bundle',type=Path);ap.add_argument('--stage',type=Path);ap.add_argument('--item');ap.add_argument('--token');ap.add_argument('--phase',choices=['env','replay','corrected','synthetic']);a=ap.parse_args();p=a.project.resolve()
    if a.phase=='env':s4.check_env(True,p);return 0
    if a.phase=='synthetic':synthetic(p);return 0
    if a.phase:
        try:
            need(a.stage.resolve().is_relative_to((p/BASE).resolve()),'STAGE_PATH_ESCAPE');s4.check_env(a.item=='D_Walch',p);child(p,a.stage,a.item,a.phase,a.token);return 0
        except Exception as e:log('Q3_S4B_ITEM_FAILURE='+str(e));traceback.print_exc();return 41
    return execute(p,a.bundle.resolve())
if __name__=='__main__':sys.exit(main())
