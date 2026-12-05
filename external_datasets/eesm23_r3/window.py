"""P2-S2B only. Reuse published R1 OOF binary predictions. No feature extraction or fitting classifiers."""
from __future__ import annotations
import argparse,csv,datetime as dt,gzip,hashlib,json,math,os,sys,subprocess,traceback,tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE/'hf3'))
import r1_m1 as r
import s1d as a
import r1_preflight as pre
L='EXPLORATORY_POSTHOC'; SEED=20261121; NBOOT=2000
need=r.need; sha=r.sha; log=r.log; once=r.once
BASE_DELTA=228.28070175438594; BIDS_DELTA=-8.040650406504064
GGIR_URL='https://wadpac.github.io/GGIR/articles/chapter3_QualityAssessment.html'

def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def writej(p,x):r.put(p,{'analysis':L,**x})
def writecsv(p,x):
    need(bool(x),'EMPTY_CSV '+str(p)); out=[{**d,'analysis':L} for d in x];cols=sorted({k for d in out for k in d});once(p,a.csvb(out,cols))
def key(x):return str(x['pid']),int(x['night'])
def inv(p):return r.inventory(p)
def iso(x):return dt.datetime.fromtimestamp(x,dt.timezone.utc).isoformat() if x is not None else None
def duration_outside(lo,hi,a0,a1):return max(0.,hi-lo-max(0.,min(hi,a1)-max(lo,a0)))/60
def after(lo,hi,t):return None if t is None else max(0.,hi-max(lo,t))/60

def lock(project):
    p=project/'plan/P2_ADDENDUM_R1_WINDOW.md';b=(HERE/p.name).read_bytes();once(p,b);h=sha(p)
    lp=project/'logs/DEVIATION_LOG.md';raw=lp.read_bytes();lines=raw.decode('utf-8-sig').splitlines();marker='P2-S2B_R1_WINDOW_ADDENDUM'
    detail=f'SHA-256 {h}; EXPLORATORY_POSTHOC; accepted R1 unchanged; fixed OOF; X1/X2 window diagnostic; A8 M1-M1 secondary as previously locked'
    found=[x for x in lines if marker in x]
    if found:need(len(found)==1 and detail in found[0] and '| POST_OUTCOME_EXPLORATORY |' in found[0],'S2B_LOG_CONFLICT')
    else:
        line=f'| {dt.datetime.now(dt.timezone.utc).date()} | {marker} | {detail} | Director P2-S2B | post-outcome window analysis | Director | POST_OUTCOME_EXPLORATORY |\n'
        with lp.open('ab') as f:f.write((b'' if raw.endswith(b'\n') else b'\n')+line.encode());f.flush();os.fsync(f.fileno())
    log('P2_S2B_ADDENDUM_SHA256='+h);log('P2_S2B_POST_OUTCOME_EXPLORATORY=PASS');return h

def accepted(project):
    root=project/'outputs/P2/EESM19/R1'; mf=root/'r1_t7_manifest.json';d=r.read(mf)
    need(d['byte_identical'] is True and d['seeds']==[1,12345] and len(d['files'])==17,'R1_T7_MANIFEST_INVALID')
    old={mf:sha(mf)}
    for rel,h in sorted(d['files'].items()):
        q=pre.safe(root,rel);need(sha(q)==h,'R1_ACCEPTED_HASH_CHANGED '+rel);old[q]=h
    need(inv(root)=={**d['files'],'r1_t7_manifest.json':old[mf]},'R1_ACCEPTED_INVENTORY_CHANGED')
    s=r.read(root/'r1_summary.json');need(s['analysis']=='PRESPECIFIED' and s['model']=='M1' and s['N']==19 and s['n_nights']==76 and s['R1_REPLICATES']=='NO' and s['cohort_sha256']==r.COHORT and s['plan_sha256']==r.PLAN_V11,'R1_SUMMARY_CHANGED')
    need(s['delta3']['value_min']==BASE_DELTA and s['BIDSLEEP_M1_DELTA3']==BIDS_DELTA,'R1_RESULT_CHANGED')
    return root,old

def records(project,root,raw,mods):
    # Reconstruct exact original wearable grid from immutable published QC bounds
    # using HF3's geometry, not its feature/model code. Validate against full accepted endpoints.
    co=rows(project/'outputs/P2/EESM19/r1_cohort.csv');qc={(x['subject'],int(x['night'])):x for x in rows(root/'r1_input_qc.csv')};pred=r.read(root/'r1_oof.json');pm={key(x):x for x in pred}
    need(len(co)==len(qc)==len(pm)==len(pred)==76,'R1_OOF_GEOMETRY')
    out=[]
    for x in co:
        k=x['subject'],int(x['session']);q=qc[k];p=pm[k];one=r.scoring(raw,x['scorer1_files'],1);two=r.scoring(raw,x['scorer2_files'],2);r.phase_difference(one,two)
        start=float(q['start_s']);end=min(float(q['end_s'])+.01,start+57600);phase=one[0][0];left=float(q['window_start_s']);right=float(q['window_end_s'])
        grid0=phase+30*math.floor((start-phase)/30);full=grid0+30*np.arange(int(math.floor((end-grid0)/30+1e-8)));t=full[(full>=left-1e-6)&(full+30<=right+1e-6)]
        need(len(t)==len(p['pred'])==len(p['p']) and np.isin(p['pred'],[0,1]).all(),'R1_OOF_EPOCH_COUNT '+str(k))
        out.append(dict(pid=k[0],night=k[1],time=t.tolist(),labels1=one,labels2=two,window={j:float(q[j]) for j in ('window_start_s','window_end_s','window_length_min')},qc=q,source=x))
    base=r.endpoints(out,pred,mods);orig=r.read(root/'r1_primary.json')
    need(r.enc(base)==r.enc(orig),'ACCEPTED_PRIMARY_RECONSTRUCTION_MISMATCH')
    log('P2_S2B_ACCEPTED_OOF_RECONSTRUCTION=PASS nights=76');return out,pm,orig

def diary(raw,rel):
    found={'lights out':[],'got up':[]}
    with pre.safe(raw,rel).open(encoding='utf-8-sig',newline='') as f:
        rd=csv.DictReader(f,delimiter='\t');keys={k.strip().lower():k for k in rd.fieldnames or []};need('onset' in keys,'DIARY_ONSET_MISSING')
        for x in rd:
            name=next((str(x[keys[k]]).strip().casefold() for k in ('event','trial_type','eventtype','event_type','description','activity','diary') if k in keys and x[keys[k]]),'')
            if name in found:
                v=a.finite(x[keys['onset']]);
                if v is not None:found[name].append(v)
    return {k:sorted(set(v)) for k,v in found.items()}

def raw_acti(raw,rec):
    x=rec['source'];p=pre.safe(raw,x['acti_files']);m,_=a.sidecar(raw,p,'acti');cols=[str(c).strip().lower() for c in m['Columns']];hz=float(m['SamplingFrequency']);need(hz==100,'ACTI_HZ_CHANGED')
    ti=next(i for i,c in enumerate(cols) if 'datenum' in c or c in ('time','times','timestamp'));ix=[ti]+[cols.index(c) for c in ('xacc','yacc','zacc')];temp=[i for i,c in enumerate(cols) if 'temp' in c];need(len(temp)<=1,'AMBIGUOUS_TEMPERATURE_COLUMN');tc=temp[0] if temp else None
    with gzip.open(p,'rt',encoding='utf-8-sig') as f:first=f.readline().rstrip('\r\n').split('\t')
    header=0 if a.finite(first[ti]) is None else None;need(len(first)==len(cols) and (header is None or [v.strip().lower() for v in first]==cols),'ACTI_HEADER_CHANGED')
    selected=sorted(ix+temp);base=a.iso_dn(dt.datetime.fromisoformat(x['scoring_anchor']));chunks=[]
    for ch in pd.read_csv(p,sep='\t',header=header,usecols=selected,dtype=float,chunksize=250000,float_precision='round_trip'):
        v=ch.to_numpy()[:,[selected.index(i) for i in ix+temp]];v[:,0]=(v[:,0]-base)*86400;v=v[np.isfinite(v[:,:4]).all(axis=1)];chunks.append(v)
    v=np.concatenate(chunks);del chunks;need(len(v)>1,'NO_ACTI_SAMPLES');v=v[np.argsort(v[:,0],kind='stable')];v=v[np.r_[True,np.diff(v[:,0])!=0]]
    q=rec['qc'];need(len(v)==int(q['kept']) and abs(v[0,0]-float(q['start_s']))<1e-6 and abs(v[-1,0]-float(q['end_s']))<1e-6,'ACTI_PREPROCESS_GEOMETRY_CHANGED')
    divisor=float(q['unit_divisor']);need(divisor in (1.,9.81),'ACCEPTED_UNIT_DIVISOR_INVALID');v[:,1:4]/=divisor
    tdesc=m.get(m['Columns'][tc],{}) if tc is not None else {};unit=(tdesc.get('Units',tdesc.get('units','not reported')) if isinstance(tdesc,dict) else 'not reported') if tc is not None else None
    return v,hz,unit

def nonwear(v,hz,clock0):
    # Modern GGIR Part 1: any positive 60-min window labels its 4 constituent
    # 15-min blocks. Director specifies AND for SD/range on same >=2 axes.
    # Anchor to local recording clock quarter-hour boundaries, not PSG phase.
    t=v[:,0];start=900*math.ceil((t[0]+clock0-1e-6)/900)-clock0;end=t[-1]+1/hz
    starts=np.arange(start,end-3600+1e-6,900);flags=[];stats=[]
    for left in starts:
        edges=np.searchsorted(t,left+np.arange(5)*900);counts=np.diff(edges);n=int(edges[-1]-edges[0]);valid=bool(np.all(counts>=2))
        if valid:
            z=v[edges[0]:edges[-1],1:4];sd=np.std(z,axis=0,ddof=1)*1000;rg=np.ptp(z,axis=0)*1000;flag=bool(np.count_nonzero((sd<13)&(rg<50))>=2)
        else:sd=rg=[None]*3;flag=False
        stats.append({'start_s':float(left),'end_s':float(left+3600),'n_samples':n,'nominal_coverage':n/(3600*hz),'valid':valid,'sd_mg':list(sd),'range_mg':list(rg),'nonwear':flag})
        if flag:flags.append((float(left),float(left+3600)))
    merged=[]
    for lo,hi in flags:
        if merged and lo<=merged[-1][1]+1e-6:merged[-1][1]=max(merged[-1][1],hi)
        else:merged.append([lo,hi])
    return merged,stats

def mask_mid(t,intervals):
    m=np.zeros(len(t),dtype=bool)
    for lo,hi in intervals:m|=(t+15>=lo)&(t+15<hi)
    return m

def night_diag(raw,rec,p,diary_rel):
    t=np.asarray(rec['time']);pred=np.asarray(p['pred']);w=rec['window'];lo=w['window_start_s'];hi=w['window_end_s'];lab=rec['labels1'];sl=lab[0][0];sh=lab[-1][0]+30;valid=r.lookup(t,lab);exclude=(t>=sl)&(t<sh)&(valid<0);eligible=(pred==1)&~exclude
    d=diary(raw,diary_rel);got=d['got up'][0] if len(d['got up'])==1 else None;lights=d['lights out'][0] if len(d['lights out'])==1 else None
    v,hz,tempunit=raw_acti(raw,rec);anchor=dt.datetime.fromisoformat(rec['source']['scoring_anchor']);clock0=(anchor-dt.datetime(1970,1,1)).total_seconds();intervals,stats=nonwear(v,hz,clock0);nw=mask_mid(t,intervals);inside=(t>=sl-1e-6)&(t+30<=sh+1e-6)
    def mins(m):return float(np.count_nonzero(m)*.5)
    q={'participant_id':rec['pid'],'night_index':rec['night'],'anchor_clock':rec['source']['scoring_anchor'],'window_start_s':lo,'window_end_s':hi,'psg_start_s':sl,'psg_end_s':sh,'lights_out_s':lights,'got_up_s':got,'lights_out_candidates':d['lights out'],'got_up_candidates':d['got up'],'window_after_psg_end_min':after(lo,hi,sh),'window_after_got_up_min':after(lo,hi,got),'window_outside_psg_min':duration_outside(lo,hi,sl,sh),'primary_watch_min':mins(eligible),'X1_watch_min':mins(eligible&inside),'X2_watch_min':mins(eligible&~nw),'nonwear_watch_epoch_min':mins(nw),'excess_sleep_outside_psg_min':mins(eligible&~inside),'excess_sleep_outside_psg_removed_min':mins(eligible&~inside&nw),'excess_sleep_after_psg_min':mins(eligible&(t+15>=sh)),'excess_sleep_after_psg_removed_min':mins(eligible&(t+15>=sh)&nw),'post_got_up_n':0,'post_got_up_sd_x_mg':None,'post_got_up_sd_y_mg':None,'post_got_up_sd_z_mg':None,'post_got_up_norm_sd_mg':None,'post_got_up_temperature_median':None,'post_got_up_temperature_first':None,'post_got_up_temperature_last':None,'post_got_up_temperature_n':0,'temperature_unit':tempunit,'SUSPECTED_NONWEAR':'NOT_EVALUABLE','nonwear_60min_windows':len(stats),'nonwear_positive_windows':sum(z['nonwear'] for z in stats),'nonwear_min_nominal_coverage':min((z['nominal_coverage'] for z in stats),default=None)}
    # Exact geometric minutes outside PSG that are removed by nonwear mask.
    q['excess_window_outside_psg_removed_min']=sum(duration_outside(max(lo,l),min(hi,h),sl,sh) for l,h in intervals if min(hi,h)>max(lo,l))
    if got is not None:
        aa,bb=np.searchsorted(v[:,0],[got,got+1800]);z=v[aa:bb];q['post_got_up_n']=len(z);q['post_got_up_nominal_coverage']=len(z)/(1800*hz)
        if len(z)>=2:
            sd=np.std(z[:,1:4],axis=0,ddof=1)*1000
            for k,val in zip('xyz',sd):q['post_got_up_sd_'+k+'_mg']=float(val)
            q['post_got_up_norm_sd_mg']=float(np.std(np.linalg.norm(z[:,1:4],axis=1),ddof=1)*1000)
            q['SUSPECTED_NONWEAR']='YES' if any(min(got+1800,h)>max(got,l) for l,h in intervals) else 'NO'
        if z.shape[1]==5:
            temp=z[:,4];temp=temp[np.isfinite(temp)];q['post_got_up_temperature_n']=len(temp);q['post_got_up_temperature_median']=float(np.median(temp)) if len(temp) else None;q['post_got_up_temperature_first']=float(temp[0]) if len(temp) else None;q['post_got_up_temperature_last']=float(temp[-1]) if len(temp) else None
    else:q['post_got_up_nominal_coverage']=None
    for k in ('window_start','window_end','psg_start','psg_end','lights_out','got_up'):
        s=q[k+'_s'];q[k+'_clock']=(anchor+dt.timedelta(seconds=s)).isoformat() if s is not None else None
    return {'diagnostic':q,'intervals':intervals,'stats':stats,'mask':nw.tolist()}

def modified(base,diagnostics,which,mods,nboot=NBOOT):
    t03=mods[4];qm={(x['participant_id'],int(x['night_index'])):x for x in diagnostics};ns=[]
    for n in base['nights']:
        q=qm[n['participant_id'],int(n['night_index'])];need(float(n['TST_watch_min'])==q['primary_watch_min'],'PRIMARY_NIGHT_TST_MISMATCH');watch=q[which+'_watch_min'];ns.append({**n,'TST_watch_min':watch,'error_min':watch-n['TST_EEG_min'],'SE_watch':watch/n['window_length_min']})
    people=t03.aggregate_people(ns,4);need(len(people)==len(base['people']),'X_COHORT_CHANGED');ep,_=t03.endpoint_primary(people,nboot,SEED)
    return {'nights':ns,'people':people,'endpoints':ep,'bias_nightly_min':float(np.mean([n['error_min'] for n in ns])),'bias_W3_Ref_min':float(np.mean([x['error_W3_Ref'] for x in people]))}

def varpoint(nights,mods):
    # Point ICC and k* requested. Use exact locked four-optimizer A2 rule;
    # no new bootstrap for these point diagnostics (endpoint CI uses 2000).
    a2=mods[6];core=mods[8];fits={};anova=None
    for sig in ('error_min','TST_watch_min','TST_EEG_min'):
        df=pd.DataFrame([{'participant_id':n['participant_id'],'y':n[sig]} for n in nights]);fits[sig]=a2.fit_lmm(df)
        if sig=='error_min':anova=a2.anova_icc_oneway(df)
    e,w,g=(fits[x] for x in ('error_min','TST_watch_min','TST_EEG_min'));icc=e['icc_lmm'];gate=icc is not None and anova['icc_anova'] is not None and abs(icc-anova['icc_anova'])<=.1
    result={'fits':fits,'anova':anova,'error_ICC':icc,'ICC_ANOVA_GATE':'PASS' if gate else 'FAIL','curve':None,'status':'NOT_ESTIMABLE'}
    if all(f['converged'] for f in fits.values()):
        result['curve']=core.curve_from_variances(float(np.mean([n['error_min'] for n in nights])),e['variance_person'],w['variance_residual'],g['variance_residual']);result['status']='COMPLETED' if gate else 'ICC_ANOVA_DISAGREEMENT_REPORTED'
    return result

def meta(base,b,mods,nboot=NBOOT):
    st=mods[5];need(b['status']=='COMPLETED','A8B_NOT_AVAILABLE');studies=[]
    for name,doc in [('BIDSleep_M1',b),('EESM19_M1',base)]:
        val=doc['endpoints'][0]['value_min'];draws=st.person_bootstrap(doc['people'],nboot,SEED);se=float(np.std([x['DELTA3'] for x in draws],ddof=1));need(se>0 and math.isfinite(se),'META_SE_INVALID');studies.append({'study':name,'delta3_min':val,'se_min':se,'variance_min2':se**2,'n':len(doc['people']),'ci95_lower_min':doc['endpoints'][0]['ci_lower_min'],'ci95_upper_min':doc['endpoints'][0]['ci_upper_min']})
    y=np.array([s['delta3_min'] for s in studies]);v=np.array([s['variance_min2'] for s in studies]);wf=1/v;mu=np.dot(wf,y)/sum(wf);Q=float(np.dot(wf,(y-mu)**2));C=float(sum(wf)-np.dot(wf,wf)/sum(wf));dl=max(0.,(Q-1)/C);reml=max(0.,((y[0]-y[1])**2-v.sum())/2);I2=max(0.,(Q-1)/Q)*100 if Q>0 else 0.
    out=[]
    for name,tau in [('DL',dl),('REML',reml)]:
        w=1/(v+tau);m=float(np.dot(w,y)/sum(w));se=float(np.sqrt(1/sum(w)));out.append({'method':name,'tau2_min2':float(tau),'delta3_min':m,'se_min':se,'ci95_lower_min':m-norm.ppf(.975)*se,'ci95_upper_min':m+norm.ppf(.975)*se,'Q':Q,'I2_percent':I2,'k':2})
    return {'design':'PRESPECIFIED_SECONDARY_A8','studies':studies,'pooled':out,'method':'SE = sample SD of 2000 locked participant bootstrap draws; inverse-variance random effects, normal CI; REML closed form for k=2','limitation':'Two studies only; heterogeneity and pooled interval unstable; no posthoc X1/X2 pooled.'}

def raw_motion_span(path):
    # Full raw finite-row span, NOT the already bounded P2/A6 search interval.
    lo=math.inf;hi=-math.inf;n=0
    for ch in pd.read_csv(path,header=None,chunksize=180000,encoding='utf-8-sig'):
        need(ch.shape[1]==4,'BIDSLEEP_MOTION_SCHEMA');v=ch.apply(pd.to_numeric,errors='coerce').to_numpy(dtype=float);t=v[np.isfinite(v).all(axis=1),0];n+=len(t)
        if len(t):lo=min(lo,float(t.min()));hi=max(hi,float(t.max()))
    return {'start':lo if n else None,'end':hi if n else None,'finite_rows':n}

def bidsleep_geometry(project,mods,work):
    io=mods[7];t03=mods[4];out=project/'outputs/T02';shared=project.parent/'Shared_Data';raw=shared/'raw/BIDSleep_v1.0.1';windows=io.rows(out/'windows_bidsleep.csv');qc={(x['participant_id'],int(x['night_index'])):x for x in io.rows(out/'window_qc_v2.csv')};t01={(x['participant_id'],int(x['night_index'])):x for x in io.rows(project/'outputs/T01/night_manifest_bidsleep.csv')}
    labels=io.load_p1_labels(project,shared,windows,io.rows(out/'epoch_build_manifest.csv'));need(len(windows)==len(qc)==len(labels)==len(t01)==253,'BIDSLEEP_GEOMETRY_COUNT')
    import importlib
    s1=importlib.import_module('src.t02_pipeline.stage1');registry=s1.checksum_table(raw/'SHA256SUMS.txt')
    rs=[]
    for i,w in enumerate(sorted(windows,key=lambda x:(x['participant_id'],int(x['night_index']))),1):
        pid=w['participant_id'];night=int(w['night_index']);k=pid,night;q=qc[k];label=labels[k];ts=label['time'];d=label['dreem_label'];span=int(d['span']);validix=np.flatnonzero(np.asarray(d['values'])>=0);d0=float(ts[0]) if span else None;d1=d0+30*span if span else None;vd0=float(ts[validix[0]]) if len(validix) else None;vd1=float(ts[validix[-1]]+30) if len(validix) else None
        rel=f"{pid}/{t01[k]['source_night_folder']}/motion.csv";p=pre.safe(raw/'extracted',rel);need(rel in registry and sha(p)==registry[rel],'BIDSLEEP_RAW_MOTION_HASH_MISMATCH '+rel)
        spanraw=r.cache(work/(pid+'_'+str(night)+'.json'),r.token('raw_motion_span_v1',registry[rel]),lambda:raw_motion_span(p));lo=spanraw['start'];hi=spanraw['end'];ws=t03.parse_time(w['window_start_utc']) if w['window_start_utc'] else None;we=t03.parse_time(w['window_end_utc']) if w['window_end_utc'] else None;rs0=t03.parse_time(q['real_first_utc']) if q['real_first_utc'] else None;rs1=t03.parse_time(q['real_last_utc']) if q['real_last_utc'] else None
        def outside(l,h):return duration_outside(l,h,d0,d1) if all(v is not None for v in (l,h,d0,d1)) else None
        def spanmin(l,h):return (h-l)/60 if l is not None and h is not None else None
        rr={'participant_id':pid,'night_index':night,'valid_expert':w['valid_expert'],'valid_dreem':w['valid_dreem'],'raw_motion_file':rel,'raw_motion_sha256':registry[rel],'raw_motion_finite_rows':spanraw['finite_rows'],'raw_record_start_utc':iso(lo),'raw_record_end_utc':iso(hi),'raw_record_length_min':spanmin(lo,hi),'window_start_utc':w['window_start_utc'],'window_end_utc':w['window_end_utc'],'window_length_min':spanmin(ws,we),'dreem_native_start_utc':iso(d0),'dreem_native_end_utc':iso(d1),'dreem_native_length_min':spanmin(d0,d1),'dreem_valid_label_start_utc':iso(vd0),'dreem_valid_label_end_utc':iso(vd1),'raw_recording_outside_dreem_min':outside(lo,hi),'window_outside_dreem_min':outside(ws,we),'bounded_record_start_utc':iso(rs0),'bounded_record_end_utc':iso(rs1),'bounded_recording_outside_dreem_min':outside(rs0,rs1),'real_valid_hours':q['real_valid_hours'],'near_full':q['near_full'],'start_at_data_edge':q['start_at_data_edge'],'end_at_data_edge':q['end_at_data_edge'],'no_window':w['no_window'],'window_overlap':w['window_overlap'],'R1B_scope':'all original BIDSleep nights; summary reports all usable and original primary eligibility separately'}
        if all(v is not None for v in (lo,hi,ws,we)):
            rr['window_within_full_recording']=bool(ws>=lo-5 and we<=hi+5) # HDCZA uses 5 s bins
        else:rr['window_within_full_recording']=None
        rs.append(rr)
        if i%25==0 or i==len(windows):log(f'P2_S2B_BIDSLEEP_GEOMETRY={i}/{len(windows)}')
    def summary(items):
        res={'n_nights':len(items)}
        for k in ('raw_recording_outside_dreem_min','window_outside_dreem_min','bounded_recording_outside_dreem_min'):
            vals=[x[k] for x in items if x[k] is not None];res[k]={'n':len(vals),'median':float(np.median(vals)) if vals else None,'p95':float(np.percentile(vals,95)) if vals else None,'n_zero':sum(v<=1e-6 for v in vals)}
        res['n_window_within_full_recording']=sum(x['window_within_full_recording'] is True for x in items);res['n_window_geometry_available']=sum(x['window_within_full_recording'] is not None for x in items);res['n_window_near_full_bounded_support']=sum(int(x['near_full'])==1 for x in items if x['window_length_min'] is not None);res['n_window_end_at_bounded_data_edge']=sum(int(x['end_at_data_edge'])==1 for x in items if x['window_length_min'] is not None)
        return res
    # Reference interval uses native Dreem span, not TST or first/last sleep epoch.
    prim=[x for x in rs if x['valid_expert']=='YES' and x['valid_dreem']=='YES' and not int(x['no_window']) and not int(x['window_overlap'])]
    ans=summary(rs);ps=summary(prim);v=ans['window_outside_dreem_min'];rawv=ans['raw_recording_outside_dreem_min'];note=(f"Of {ans['n_window_geometry_available']} nights with both raw recording and HDCZA geometry, {ans['n_window_within_full_recording']} windows lie inside the full motion span (5 s bin tolerance). {ans['n_window_near_full_bounded_support']} windows were near-full relative to the existing bounded recording support. Full raw motion span outside native Dreem interval: median {rawv['median']} min, P95 {rawv['p95']} min; HDCZA outside native Dreem interval: median {v['median']} min, P95 {v['p95']} min. Raw and search boundaries are different: the latter were already anchored to first joint HR/motion epoch and capped at 16 h. Geometry quantifies how much boundaries constrained the window; it does not prove a causal mechanism. Native Dreem span includes unscored epochs; valid-label span is provided separately.")
    return rs,{'all_nights':ans,'primary_eligible_with_valid_dreem':ps,'answer':note,'recording_definition':'first to last finite motion timestamp, full raw source; no gap imputation or duration subtraction; not QC bounded support','dreem_definition':'native label grid from T03 input loader; endpoint = start + 30 * native span','window_definition':'frozen A6 HDCZA window bounds'}

def stage(project,folder,key0):
    mods=r.api(project);root,_=accepted(project);raw=project.parent/'Shared_Data/raw/EESM19_ds005185';dest=folder/'publish';work=folder/'cache';work.mkdir(parents=True,exist_ok=True);dest.mkdir(parents=True,exist_ok=True)
    recs,pm,base=records(project,root,raw,mods);v4=r.read(project/'outputs/P2/eesm19_audit_v4.json')['rows'];di={(x['subject'],int(x['session'])):x['diary_files'] for x in v4};ds=[];stats=[];masks=[]
    for i,rec in enumerate(recs,1):
        k=key(rec);s=rec['source'];p=pm[k];fn=work/'EESM19'/f'{k[0]}_{k[1]}.json';fn.parent.mkdir(parents=True,exist_ok=True)
        z=r.cache(fn,r.token(key0,'night',k,p,rec,di[k]),lambda:night_diag(raw,rec,p,di[k]));ds.append(z['diagnostic']);stats.extend({'participant_id':k[0],'night_index':k[1],**q} for q in z['stats']);masks.append({'participant_id':k[0],'night_index':k[1],'epochs':len(z['mask']),'nonwear_epoch_mask':z['mask'],'intervals_s':z['intervals']});log(f'P2_S2B_EESM19_DIAGNOSTIC={i}/76')
    writecsv(dest/'r1b_window_diagnostic.csv',ds);writecsv(dest/'r1b_nonwear_windows.csv',stats);writej(dest/'r1b_nonwear_masks.json',{'nights':masks,'method':'GGIR modern 60-min windows at clock quarter-hour steps, union of positive windows; midpoint maps to 30 s OOF epoch; no refit'})
    results={}
    for which,method in [('X1','ORACLE_PSG_WINDOW'),('X2','NONWEAR_MASK')]:
        z=modified(base,ds,which,mods);v=varpoint(z['nights'],mods);z.update(method=method,variance=v,deployable=(which!='X1'),original_R1_unchanged=True,endpoint_CI='2000 participant bootstrap draws; locked seed',variance_CI='not requested; point estimates from A2 fit',SE_watch_definition='predicted sleep divided by original HDCZA minutes; retained only to satisfy unchanged T03 aggregation, not a new sleep efficiency endpoint');writej(dest/f'{which}_endpoint.json',z);writecsv(dest/f'{which}_nights.csv',z['nights']);writecsv(dest/f'{which}_people.csv',z['people']);writecsv(dest/f'{which}_endpoints.csv',z['endpoints']);results[which]={'delta3':z['endpoints'][0],'MAE_W3':z['endpoints'][1],'MAE_E3':z['endpoints'][2],'bias_nightly_min':z['bias_nightly_min'],'bias_W3_Ref_min':z['bias_W3_Ref_min'],'error_ICC':v['error_ICC'],'kstar':v['curve']['kstar_e_to_w3'] if v['curve'] else None,'variance_status':v['status']};log('P2_S2B_'+which+'_ENDPOINT=COMPLETE')
    def share(num,den):
        n=float(sum(x[num] for x in ds));d=float(sum(x[den] for x in ds));return {'removed_min':n,'excess_min':d,'fraction':n/d if d>0 else None}
    excess={'predicted_sleep_outside_PSG':share('excess_sleep_outside_psg_removed_min','excess_sleep_outside_psg_min'),'predicted_sleep_after_PSG':share('excess_sleep_after_psg_removed_min','excess_sleep_after_psg_min'),'geometric_HDCZA_outside_PSG':share('excess_window_outside_psg_removed_min','window_outside_psg_min')};writej(dest/'X2_excess_removed.json',excess)
    bdwork=work/'BIDSleep';bdwork.mkdir(exist_ok=True);br,bs=bidsleep_geometry(project,mods,bdwork);writecsv(dest/'bidsleep_window_geometry.csv',br);writej(dest/'bidsleep_window_summary.json',bs)
    b=r.read(root/'bidsleep_m1_pooling.json');need(b['endpoints'][0]['value_min']==BIDS_DELTA,'A8B_ACCEPTED_RESULT_CHANGED');m=meta(base,b,mods);writej(dest/'A8_M1_meta_supplement.json',m);writecsv(dest/'A8_M1_meta_studies.csv',m['studies']);writecsv(dest/'A8_M1_meta_pooled.csv',m['pooled']);
    summary={'original_R1':{'label':'PRESPECIFIED','result':'NOT_REPLICATED','delta3':base['endpoints'][0]},'N':19,'n_nights':76,'X1':results['X1'],'X2':results['X2'],'X2_excess_removed':excess,'BIDSleep':bs,'A8':m,'implementation_choices':{'nonwear':'Director AND threshold on same >=2 axes; GGIR 2023+ union of qualifying full 60-min windows starting at absolute clock quarter hours; complete outer bounds, >=2 observed samples in each 15-min block; no interpolation/edge extrapolation, no extra GGIR part-2 rules; sample SD; midpoint membership of fixed 30 s epoch','GGIR_reference':GGIR_URL,'suspected_nonwear':'any qualifying nonwear interval intersects first 30 min after unique diary Got up; temperature and movement SD descriptive, no invented temperature cutoff; missing/ambiguous diary or insufficient samples NOT_EVALUABLE','X1':'only full original OOF epochs within native PSG scoring span; preserves exclusion for unscored epochs; reference TST unchanged; oracle, not deployable','X2':'remove original OOF epochs with nonwear midpoint, no relabeling or recomputing smoothing; same reference and original unscored exclusion','A8':'prespecified M1 vs M1 using original accepted R1 and A8B, not X1/X2','R3':'NOT_RUN'}};writej(dest/'r1b_summary.json',summary);log('P2_S2B_STAGE_COMPLETE=PASS')

def synthetic():
    mods=r.api(HERE/'hf3/reference',verify=False);tmp=tempfile.TemporaryDirectory();d=Path(tmp.name);p=d/'fixture.csv';p.write_text('2,1,0,0\n1,0,1,0\n99,nan,0,0\n',encoding='utf8');need(raw_motion_span(p)=={'start':1.,'end':2.,'finite_rows':2},'TEST_FULL_RAW_SPAN')
    # Four low-motion 15-min bins followed by movement: explicit 60-min window logic.
    t=np.arange(0,7200,1.);z=np.zeros((len(t),4));z[:,0]=t;z[:,1]=1.;z[t>=3600,1:4]=np.column_stack([.2*np.sin(t[t>=3600]),.2*np.cos(t[t>=3600]),.2*np.sin(t[t>=3600]*.7)])
    intervals,stats=nonwear(z,1.,0.);need(intervals==[[0.,3600.]] and sum(x['nonwear'] for x in stats)==1,'TEST_GGIR_UNION');need(mask_mid(np.array([-15.,-30.,3570.,3585.,3600.]),intervals).tolist()==[True,False,True,False,False],'TEST_EPOCH_MASK')
    # Overlapping positive windows merge, no edge extension; SD AND range on same axes.
    z[:,1:]=[1.,0.,0.];iv,_=nonwear(z,1.,0.);need(iv==[[0.,7200.]],'TEST_OVERLAPPING_WINDOWS');z[:,2]=np.where(np.arange(len(z))%2==0,.02,-.02);z[:,3]=0.;iv,_=nonwear(z,1.,0.);need(iv==[[0.,7200.]],'TEST_TWO_AXES');z[:,3]=z[:,2];iv,_=nonwear(z,1.,0.);need(not iv,'TEST_AND_CRITERION');z[:,1:]=[1.,0.,0.];iv,_=nonwear(z[(t<900)|(t>=1800)],1.,0.);need(iv==[[1800.,7200.]],'TEST_EMPTY_QUARTER_NOT_NONWEAR')
    # Native-grid oracle + nonwear masks with excluded in-span epochs, 2 x 4 nights.
    recs=[];pred=[];diagn=[]
    for i in range(2):
        for j in range(4):
            time=np.arange(-30,180,30,dtype=float);y=[1,0,-1,1];lab=list(zip([0.,30.,60.,90.],y));pr=np.ones(len(time),dtype=int);pr[(j+i)%len(time)]=0
            rr={'pid':str(i),'night':j+1,'time':time.tolist(),'labels1':lab,'labels2':lab,'window':{'window_length_min':3.5}};pp={'pid':str(i),'night':j+1,'pred':pr.tolist()};recs.append(rr);pred.append(pp);v=r.lookup(time,lab);keep=(pr==1)&~((time>=0)&(time<120)&(v<0));inside=(time>=0)&(time+30<=120);nw=time>=120
            diagn.append({'participant_id':str(i),'night_index':j+1,'primary_watch_min':float(keep.sum()*.5),'X1_watch_min':float((keep&inside).sum()*.5),'X2_watch_min':float((keep&~nw).sum()*.5)})
    base=r.endpoints(recs,pred,mods,nboot=2000);x1=modified(base,diagn,'X1',mods);x2=modified(base,diagn,'X2',mods);need(len(x1['people'])==len(x2['people'])==2 and all(n['TST_EEG_min']==1. for n in x1['nights']),'TEST_FIXED_REFERENCE');need(all(a0['TST_watch_min']<=b0['TST_watch_min'] for a0,b0 in zip(x1['nights'],base['nights'])),'TEST_ORACLE_MASK')
    # Nondegenerate independent synthetic studies to verify DL and REML k=2 identity.
    fake={'status':'COMPLETED','people':[{'W1':30.,'W3':30.+i,'E3':29.+i*.1,'Ref':29.} for i in range(1,6)]};fake['endpoints']=mods[4].endpoint_primary(fake['people'],NBOOT,SEED)[0];f2={'status':'COMPLETED','people':[{'W1':30.,'W3':60.+i*3,'E3':29.+i*.1,'Ref':29.} for i in range(1,6)]};f2['endpoints']=mods[4].endpoint_primary(f2['people'],NBOOT,SEED)[0];m=meta(fake,f2,mods);need(abs(m['pooled'][0]['tau2_min2']-m['pooled'][1]['tau2_min2'])<1e-9 and m['pooled'][0]['I2_percent']>0,'TEST_META_K2')
    need(duration_outside(0,120,30,90)==1 and after(0,120,150)==0,'TEST_GEOMETRIC_OUTSIDE')
    # Run raw parser, diary, temperature, mask and CSV/JSON publication on a fixture.
    raw=d/'raw';raw.mkdir();anchor='2020-01-01T00:00:00.000';dn=a.iso_dn(dt.datetime.fromisoformat(anchor));ts=np.arange(12000)/100;v=np.c_[dn+ts/86400,np.ones(len(ts)),np.zeros((len(ts),2)),np.full(len(ts),30.)];v[5,4]=np.nan;v[8,1]=np.nan
    with gzip.open(raw/'acti.tsv.gz','wt') as f:np.savetxt(f,v,delimiter='\t',fmt='%.17g')
    (raw/'acti.json').write_text(json.dumps({'Columns':['Times','xAcc','yAcc','zAcc','Temperature'],'SamplingFrequency':100,'Temperature':{'Units':'degC'}}),encoding='utf8');(raw/'diary.tsv').write_text('onset\tevent\tpressedTrigger\n0\tLights Out\tTrue\n60\tGot up\tTrue\n',encoding='utf8')
    rec={'pid':'fixture','night':1,'source':{'acti_files':'acti.tsv.gz','scoring_anchor':anchor},'qc':{'kept':len(v)-1,'start_s':0.,'end_s':float((v[-1,0]-dn)*86400),'unit_divisor':1.},'time':[0.,30.,60.,90.],'window':{'window_start_s':0.,'window_end_s':120.,'window_length_min':2.},'labels1':[(0.,1),(30.,-1)]};pp={'pred':[1,1,1,1]};z=night_diag(raw,rec,pp,'diary.tsv');q=z['diagnostic'];need(q['primary_watch_min']==1.5 and q['X1_watch_min']==.5 and q['X2_watch_min']==1.5 and q['post_got_up_temperature_median']==30. and q['SUSPECTED_NONWEAR']=='NO','TEST_RAW_DIARY_MASK');writecsv(d/'diag.csv',[q]);writej(d/'diag.json',z);need(r.read(d/'diag.json')['analysis']==L,'TEST_OUTPUT_LABEL')
    rng=np.random.default_rng(20261121);nn=[]
    for i in range(10):
        pers=rng.normal(0,12);err=rng.normal(0,6)
        for j in range(4):
            e=float(400+pers+rng.normal(0,10));w=float(e+err+rng.normal(0,5));nn.append({'participant_id':str(i),'night_index':j+1,'TST_EEG_min':e,'TST_watch_min':w,'error_min':w-e})
    fit=varpoint(nn,mods);need(fit['status']=='COMPLETED' and fit['curve'] is not None and 0<=fit['error_ICC']<=1,'TEST_VARIANCE');writej(d/'variance.json',fit)
    log('P2_S2B_SYNTHETIC_SHA256='+r.token(base,x1,x2,m,z,fit));log('P2_S2B_SYNTHETIC=PASS subjects=2 nights=8');tmp.cleanup()

def execute(project):
    before=None;old={};summary=None;rc=40;k='NOT_RUN';reason='TECHNICAL_FAILURE'
    try:
        r.api(project);before=a.preflight(project);out=project/'outputs/P2';raw=project.parent/'Shared_Data/raw/EESM19_ds005185';old=a.hashes(project,out,raw);old.update(pre.accepted_c(project));root,accepted_hashes=accepted(project);old.update(accepted_hashes)
        for rel,h in [('eesm19_audit_v4.csv',pre.V4CSV),('eesm19_audit_v4.json',pre.V4JSON),('EESM19/r1_cohort.csv',r.COHORT)]:p=out/rel;need(sha(p)==h,'P2_FROZEN_INPUT_CHANGED '+rel);old[p]=h
        p=project/'plan/P2_REPLICATION_PLAN_v1.1.md';need(r.check_plan_v11(project)==r.PLAN_V11 and sha(p)==r.PLAN_V11,'PLAN_V11_CHANGED');old[p]=r.PLAN_V11;add=project/'plan/P2_ADDENDUM_ANCHOR.md';need(add.read_bytes()==a.ADDENDUM_V11,'ANCHOR_ADDENDUM_CHANGED');old[add]=sha(add)
        # Verify all data needed by EESM19 without downloading. BIDSleep raw motion
        # and reference label/cache hashes are verified in each independent stage.
        need(len(a.raw_check(raw,out))==326,'RAW_COUNT_CHANGED');h=lock(project);old[project/'plan/P2_ADDENDUM_R1_WINDOW.md']=h
        # Run the same synthetic tests in independent processes before outcome computation.
        logs=[]
        for seed in (1,12345):
            env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};run=subprocess.run([sys.executable,str(HERE/'window.py'),'--self-test'],cwd=project,env=env,check=True,capture_output=True);logs.append(run.stdout);print(run.stdout.decode('utf8'),end='',flush=True)
        need(logs[0]==logs[1],'SYNTHETIC_HASHSEED_MISMATCH')
        runkey=r.token(h,r.COHORT,accepted_hashes[root/'r1_t7_manifest.json'],inv(HERE));base=project/'.p2_s2b_staging'/runkey[:20];stages=[]
        for seed in (1,12345):
            folder=base/f'seed_{seed}';folder.mkdir(parents=True,exist_ok=True);done=folder/'complete.json';publish=folder/'publish'
            if done.exists():need(r.read(done)==inv(publish),'S2B_STAGE_HASH_MISMATCH');log(f'P2_S2B_STAGE_REUSED={seed}')
            else:
                env={**os.environ,'PYTHONHASHSEED':str(seed),'PYTHONDONTWRITEBYTECODE':'1'};subprocess.run([sys.executable,str(HERE/'window.py'),'--project',str(project),'--stage',str(folder),'--runkey',runkey],cwd=project,env=env,check=True);r.put(done,inv(publish))
            stages.append(publish)
        i1,i2=map(inv,stages);need(bool(i1) and i1==i2,'S2B_T7_BYTE_MISMATCH');k=f'{len(i1)}/{len(i1)}';log('P2_S2B_T7=PASS files='+k)
        accepted(project);need(a.protected(project)==before and all(sha(p)==v for p,v in old.items()),'S2B_PROTECTED_PREPUBLICATION_CHANGED');dest=out/'EESM19/R1B';expected=set(i1)|{'r1b_t7_manifest.json'};need(not dest.exists() or set(inv(dest))<=expected,'S2B_UNEXPECTED_PUBLICATION_FILES')
        for rel,v in i1.items():q=dest/rel;need(not q.exists() or sha(q)==v,'S2B_PUBLICATION_CONFLICT '+rel)
        for rel in i1:once(dest/rel,(stages[0]/rel).read_bytes())
        writej(dest/'r1b_t7_manifest.json',{'seeds':[1,12345],'files':i1,'byte_identical':True});summary=r.read(dest/'r1b_summary.json');rc=0;reason='NONE'
    except Exception as ex:traceback.print_exc();reason=str(ex)
    finally:
        if before is not None:
            try:accepted(project);need(a.protected(project)==before and all(sha(p)==v for p,v in old.items()),'S2B_PROTECTED_POST_CHANGED');log('P2_PROTECTED_POST=PASS files=2233');log('P2_R1_ACCEPTED_UNCHANGED=YES')
            except Exception:traceback.print_exc();rc=40
        log('M1_REFIT=NONE');log('THRESHOLD_CHANGE=NONE');log('R3=NOT_RUN');log('P2_DOWNLOAD=NONE');log('EXIT_CODE='+str(rc))
        if rc==0 and summary:
            x=summary['X1']['delta3'];y=summary['X2']['delta3'];b=summary['BIDSleep']['all_nights']['window_outside_dreem_min'];log(f"P2_S2B=PASS X1_DELTA3={x['value_min']}[{x['ci_lower_min']};{x['ci_upper_min']}] X2_DELTA3={y['value_min']}[{y['ci_lower_min']};{y['ci_upper_min']}] BIDSLEEP_WINDOW_OUTSIDE_DREEM_MED_P95={b['median']},{b['p95']} T7={k}")
        else:log(f'P2_S2B=FAIL X1_DELTA3=NOT_PUBLISHED X2_DELTA3=NOT_PUBLISHED BIDSLEEP_WINDOW_OUTSIDE_DREEM_MED_P95=NA,NA T7={k} REASON={reason}')
    return rc

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path);p.add_argument('--stage',type=Path);p.add_argument('--runkey');p.add_argument('--self-test',action='store_true');args=p.parse_args()
    if args.self_test:synthetic();sys.exit(0)
    if args.stage:stage(args.project.resolve(),args.stage.resolve(),args.runkey);sys.exit(0)
    sys.exit(execute(args.project.resolve()))
