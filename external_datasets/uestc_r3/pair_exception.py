"""S3 difference computation, only gate continuation authorized by HF3.
S3 source r3.py is unchanged. No change to any estimator, cohort, bootstrap or threshold.
"""
from r3 import Counter,np,pd,math,need,output,log,ci,desc,SEED,NBOOT,L

def fit_difference(data,kind,work,mods,nboot=NBOOT):
    need(kind=='difference','EXCEPTION_SCOPE_DIFFERENCE_ONLY')
    a2,core=mods; counts=Counter(x['participant_id'] for x in data);ids=sorted(k for k,v in counts.items() if v>=2);drop=sorted(k for k,v in counts.items() if v<2)
    use=[x for x in data if x['participant_id'] in ids];need(len(ids)>=2,'ICC_INSUFFICIENT_REPEATED_PARTICIPANTS '+kind)
    df=pd.DataFrame([{'participant_id':x['participant_id'],'y':x['y']} for x in use]);fit=a2.fit_lmm(df);an=a2.anova_icc_oneway(df)
    output(work/(kind+'_point.json'),{'fit':fit,'anova':an,'single_night_participants_not_in_LMM':drop})
    need(fit['converged'],'LMM_POINT_FAILED '+kind)
    # Record the ANOVA comparison explicitly. A2 uses a 0.10 gate; do not select by ANOVA.
    gap=abs(fit['icc_lmm']-an['icc_anova']);need(math.isfinite(gap),'LMM_ANOVA_NONFINITE'); model_gate='PASS' if gap<=.10 else 'FAIL'
    draws,icc_ci=a2.boot_lmm(df,'p2_s3_'+kind,work/(kind+'_bootstrap.json'),n=nboot,seed=SEED,progress=lambda i,n:log(f'P2_S3_BOOTSTRAP_{kind}={i}/{n}'))
    valid=[x for x in draws if x['converged'] and x['icc'] is not None];vw=[float(x['variance_residual']) for x in valid];vb=[float(x['variance_person']) for x in valid]
    point={'analysis':L,'signal':kind,'n_participants':len(ids),'n_nights':len(use),'n_participants_all_valid':len(counts),'n_nights_all_valid':len(data),'single_night_participants_not_in_LMM':drop,'ICC':fit['icc_lmm'],'ICC_ci95':list(icc_ci),'ICC_ANOVA':an['icc_anova'],'ICC_ANOVA_abs_difference':gap,'within_variance_min2':fit['variance_residual'],'within_variance_ci95':ci(vw),'between_variance_min2':fit['variance_person'],'between_variance_ci95':ci(vb),'within_SD_min':math.sqrt(fit['variance_residual']),'within_SD_ci95':ci(np.sqrt(vw)),'between_SD_min':math.sqrt(fit['variance_person']),'between_SD_ci95':ci(np.sqrt(vb)),'optimizer':fit['method'],'bootstrap_valid':len(valid),'bootstrap_total':nboot}
    # C3 difference ICC, repeated-measures LoA use total random-intercept variance.
    # Descriptive bias/MAD/shares include all eligible paired nights, even singletons.
    allgroups={p:[x['y'] for x in data if x['participant_id']==p] for p in sorted(counts)}
    repeated={p:[x['y'] for x in use if x['participant_id']==p] for p in ids}
    all_y=[x['y'] for x in data];d=desc(all_y);d['n_paired_nights']=len(data);d['n_paired_participants']=len(counts)
    center=float(df['y'].mean());sd=math.sqrt(fit['variance_person']+fit['variance_residual']);d.update(LoA_center_min=center,LoA_lower_min=center-1.96*sd,LoA_upper_min=center+1.96*sd,LoA_marginal_SD_min=sd,LoA_method='random intercept difference model; repeated-night cohort; marginal variance=between+within',ICC_definition='C3 ICC of within-night scorer differences, not inter-rater absolute-agreement ICC')
    rng=np.random.default_rng(SEED);bootdesc=[];allids=list(allgroups)
    for _ in range(nboot):
        sample=rng.integers(0,len(allids),len(allids));bootdesc.append(desc([v for i in sample for v in allgroups[allids[int(i)]]]))
    for field in ('bias_min','MAD_mean_absolute_difference_min','share_abs_gt15_min','share_abs_gt30_min'):d[field+'_ci95']=ci([x[field] for x in bootdesc])
    rng=np.random.default_rng(SEED);low=[];high=[]
    for draw in draws:
        sample=rng.integers(0,len(ids),len(ids)); y=[v for i in sample for v in repeated[ids[int(i)]]]
        if draw['converged'] and draw['icc'] is not None:
            c=float(np.mean(y));s=math.sqrt(draw['variance_person']+draw['variance_residual']);low.append(c-1.96*s);high.append(c+1.96*s)
    d['LoA_lower_ci95']=ci(low);d['LoA_upper_ci95']=ci(high);d['ICC_difference']=point['ICC'];d['ICC_difference_ci95']=point['ICC_ci95'];d['analysis']=L
    return point,d,fit,model_gate


def pair_report(pairs,point,dd,fit,gate,code,pub):
    """Failed difference ICC stays in diagnostics; report model-based LoA with FAIL."""
    import r3 as q
    if gate=='PASS':return dd
    q.need(gate=='FAIL' and point['ICC_ANOVA_abs_difference']>.10,'PAIR_GATE_INCONSISTENT')
    q.r.put(pub/f'diagnostic_pair{code}_icc.json',{'pair':code,'status':'LMM_ANOVA_GATE_FAIL','classification':'POST_OUTCOME_GATE_EXCEPTION','ICC_difference_REML':point['ICC'],'ICC_difference_ANOVA':point['ICC_ANOVA'],'ICC_difference_ci95':point['ICC_ci95'],'absolute_gap':point['ICC_ANOVA_abs_difference'],'threshold':.10,'not_reportable':True,'optimizer_attempts':fit['attempts']})
    d={k:v for k,v in dd.items() if not k.startswith('ICC_')}
    d.update(status='LMM_ANOVA_GATE_FAIL',model_gate='FAIL',ICC_difference_status='NOT_REPORTABLE',classification='POST_OUTCOME_GATE_EXCEPTION')
    fields=('within_variance_min2','within_variance_ci95','between_variance_min2','between_variance_ci95','within_SD_min','within_SD_ci95','between_SD_min','between_SD_ci95')
    d.update({k:point[k] for k in fields})
    # Ordinary sample SD over nights, explicitly unadjusted for repeats.
    y=np.asarray([x['y'] for x in pairs],float);sd=float(np.std(y,ddof=1));mean=float(y.mean())
    d.update(descriptive_LoA_lower_min=mean-1.96*sd,descriptive_LoA_upper_min=mean+1.96*sd,descriptive_LoA_SD_min=sd,descriptive_LoA_method='DESCRIPTIVE_UNADJUSTED_FOR_REPEATS')
    model_fields=list(fields)+[k for k in dd if k.startswith('LoA_') and k!='LoA_method']
    q.csv_out(pub/f'pair{code}_model_quantities.csv',[{'pair':code,'metric':k,'value':d[k],'model_gate':'FAIL'} for k in model_fields],['pair','metric','value','model_gate'])
    counts=Counter(x['participant_id'] for x in pairs)
    q.csv_out(pub/f'diagnostic_pair{code}_nights_per_person.csv',[{'participant_id':p,'n_paired_nights':n} for p,n in sorted(counts.items())])
    top=sorted(pairs,key=lambda x:(-abs(x['y']),x['participant_id'],x['night_index']))[:5]
    q.csv_out(pub/f'diagnostic_pair{code}_largest_differences.csv',[{**x,'abs_difference_min':abs(x['y']),'diagnosis_only':True} for x in top])
    return d
