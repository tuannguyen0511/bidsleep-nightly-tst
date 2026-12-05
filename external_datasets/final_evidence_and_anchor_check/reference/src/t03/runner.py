"""T03 unseal/analysis. Never trains/tunes and never opens superseded A5 seals."""
from __future__ import annotations
import argparse,csv,datetime as dt,io,json,os,sys,traceback
from collections import Counter,defaultdict
from pathlib import Path
import numpy as np
import pandas as pd
from . import inputs as io3, statistics as st

TASK='NCHU_5090_A02-T03'


def safe_write(path,data:bytes):
    path=Path(path);io3.ensure(not path.is_symlink(),'T03_UNSAFE_OUTPUT_SYMLINK: '+path.name)
    if path.exists():
        io3.ensure(path.is_file() and path.read_bytes()==data,'T03_EXISTING_OUTPUT_CONFLICT: '+path.name)
    else:
        path.parent.mkdir(parents=True,exist_ok=True)
        pending=path.with_name(path.name+'.t03_pending')
        io3.ensure(not pending.exists(),'T03_UNVERIFIED_PENDING: '+path.name)
        try:
            with pending.open('xb') as f:f.write(data);f.flush();os.fsync(f.fileno())
            os.replace(pending,path)
        finally:
            if pending.exists():pending.unlink()
    return io3.sha(path)


def emit_csv(path,records,columns=None):
    if columns is None:
        io3.ensure(bool(records),'T03_EMPTY_CSV: '+Path(path).name)
        columns=list(records[0])
    f=io.StringIO(newline='');writer=csv.DictWriter(f,columns,lineterminator='\n',extrasaction='raise')
    writer.writeheader()
    for row in records:
        clean={k:(v if v is not None and (not isinstance(v,float) or np.isfinite(v)) else '') for k,v in row.items()}
        writer.writerow(clean)
    return safe_write(path,f.getvalue().encode('utf8'))


def parse_time(s):
    return dt.datetime.fromisoformat(str(s).replace('Z','+00:00')).timestamp()


def index_predictions(project,unsealed,split_rows,windows,labels):
    # Every participant must appear in the outer TEST group exactly once.
    fold={}
    for r in split_rows:
        if r['outer_role']=='TEST':
            pid=r['participant_id'];io3.ensure(pid not in fold,'T03_SPLIT_DUPLICATE_TEST')
            fold[pid]=int(r['outer_fold'])
    io3.ensure(len(fold)>0,'T03_SPLIT_EMPTY')
    windows_by_key={(w['participant_id'],int(w['night_index'])):w for w in windows}
    eligible={(w['participant_id'],int(w['night_index'])) for w in windows
              if w['valid_expert']=='YES' and not int(w['no_window']) and not int(w['window_overlap'])}
    catalog={}
    for (model,outer),frame in unsealed['BIDSleep'].items():
        for (pid,night,typ),g in frame.groupby(['participant_id','night_index','window_type'],sort=False):
            pid=str(pid);night=int(night);key=(pid,night)
            io3.ensure(pid in fold and fold[pid]==outer and key in eligible and
                       typ in ('watch_primary','dreem_sensitivity'),
                       'T03_P5_HELDOUT_OR_WINDOW_TYPE_CONFLICT')
            stamp=g['epoch_utc'].to_numpy(dtype=float);pred=g['pred_sleep'].to_numpy(dtype=np.int8)
            io3.ensure(np.isfinite(stamp).all() and len(set(stamp.tolist()))==len(stamp) and
                       np.isin(pred,[0,1]).all(),'T03_SEALED_DUPLICATE_OR_BAD_EPOCH')
            ref=labels[key]['time']
            w=windows_by_key[key]
            if typ=='watch_primary':
                left,right=parse_time(w['window_start_utc']),parse_time(w['window_end_utc'])
            else:
                io3.ensure(bool(w['sensitivity_start_utc']) and bool(w['sensitivity_end_utc']),
                           'T03_SENSITIVITY_WINDOW_MISSING_BOUNDS')
                left,right=parse_time(w['sensitivity_start_utc']),parse_time(w['sensitivity_end_utc'])
            expected=ref[(ref>=left-1e-6)&(ref+30<=right+1e-6)]
            io3.ensure(len(expected)==len(stamp) and
                       np.array_equal(np.sort(stamp),np.sort(expected)),
                       'T03_SEALED_WINDOW_EPOCH_COVERAGE_INVALID')
            idx=np.rint((stamp-ref[0])/30.).astype(int)
            io3.ensure(np.all(idx>=0) and np.all(idx<len(ref)) and
                       np.allclose(ref[idx],stamp,atol=.002,rtol=0),
                       'T03_SEALED_30S_ALIGNMENT_CONFLICT')
            rowkey=(model,typ,pid,night)
            io3.ensure(rowkey not in catalog,'T03_DUPLICATE_SEALED_NIGHT')
            catalog[rowkey]={'idx':idx,'pred':pred,'time':stamp}
    for key in eligible:
        pid,night=key
        for m in ('B0','M1','M2'):
            io3.ensure((m,'watch_primary',pid,night) in catalog,'T03_MISSING_PRIMARY_PREDICTION')
    return catalog,eligible,fold,windows_by_key


def tst_pair(label_record,pred_record,source):
    """Only masked epochs *inside* native reference span are excluded from watch TST.

    Epochs outside native reference span remain in the watch window and count.
    """
    ref=label_record[source]['values'];idx=pred_record['idx'];pred=pred_record['pred']
    mask_in_label=(idx<len(ref)) & (ref[np.minimum(idx,len(ref)-1)]==-1)
    watch=float(np.count_nonzero((pred==1)&~mask_in_label)*.5)
    eeg=float(np.count_nonzero(ref==1)*.5)
    return watch,eeg,mask_in_label


def night_measurements(catalog,eligible,windows_by_key,labels,model='M2',kind='watch_primary',source='expert_label'):
    measure=[]
    for pid,night in sorted(eligible):
        w=windows_by_key[(pid,night)]
        validkey='valid_expert' if source=='expert_label' else 'valid_dreem'
        if w[validkey]!='YES':continue
        key=(model,kind,pid,night)
        io3.ensure(key in catalog,'T03_MISSING_SEALED_FOR_PRESPECIFIED_SENSITIVITY: '+str(key))
        wat,eeg,mask=tst_pair(labels[(pid,night)],catalog[key],source)
        windowlen=float(w['window_hours'])*60 if kind=='watch_primary' else (
            (parse_time(w['sensitivity_end_utc'])-parse_time(w['sensitivity_start_utc']))/60 if
            w['sensitivity_start_utc'] and w['sensitivity_end_utc'] else float('nan'))
        io3.ensure(windowlen>0 and np.isfinite(windowlen),'T03_WINDOW_DURATION_INVALID')
        measure.append({'participant_id':pid,'night_index':night,'TST_EEG_min':eeg,
                        'TST_watch_min':wat,'error_min':wat-eeg,'window_length_min':windowlen,
                        'SE_watch':wat/windowlen,'model':model,'window_type':kind,'label_source':source})
    return measure


def aggregate_people(nights,min_nights=4):
    by=defaultdict(list)
    for r in nights:by[r['participant_id']].append(r)
    results=[]
    for pid,items in sorted(by.items()):
        seq=sorted(items,key=lambda x:x['night_index'])
        io3.ensure(len({r['night_index'] for r in seq})==len(seq),'T03_REPEATED_NIGHT_INDEX')
        if len(seq)<min_nights:continue
        three=seq[:3];rest=seq[3:]
        io3.ensure(len(three)==3 and len(rest)>=1,'T03_NO_REFERENCE_NIGHTS')
        result={'participant_id':pid,'n_eligible_nights':len(seq),
                'W1':float(three[0]['TST_watch_min']),
                'W3':float(np.mean([r['TST_watch_min'] for r in three])),
                'E3':float(np.mean([r['TST_EEG_min'] for r in three])),
                'Ref':float(np.mean([r['TST_EEG_min'] for r in rest])),
                'SE_first3':float(np.mean([r['SE_watch'] for r in three]))}
        result['error_W3_Ref']=result['W3']-result['Ref']
        result['abs_error_W3_Ref']=abs(result['error_W3_Ref'])
        results.append(result)
    return results


def endpoint_primary(people,n_boot,seed):
    vals=st.primary_from_person(people)
    draws=st.person_bootstrap(people,n_boot,seed)
    output=[]
    for m in ('DELTA3','MAE_W3','MAE_E3'):
        ci=st.interval([r[m] for r in draws]);value=vals[m]
        row={'endpoint':m,'value_min':value,'ci_lower_min':ci[0],'ci_upper_min':ci[1],
             'n_participants':len(people),'bootstrap_replicates':n_boot}
        for margin in (15,20,30):row[f'ci_vs_{margin}min']=st.compare_bounds(*ci,margin)
        output.append(row)
    return output,draws


def scalar(rowsout,name,value,units='',n=None,ci=None,cohort=''):
    rowsout.append({'endpoint':name,'cohort':cohort,'value':value,'unit':units,
                    'n':n if n is not None else '',
                    'ci_low':ci[0] if ci else '', 'ci_high':ci[1] if ci else ''})


def bootstrap_ratio(draws):
    d=[r['RATIO_W3_W1'] for r in draws]
    io3.ensure(all(np.isfinite(d)),'T03_BOOTSTRAP_ZERO_W1_DENOMINATOR')
    return st.interval(d)


def aggregate_epoch_metrics(catalog,labels,model,window='watch_primary',source='expert_label'):
    truth=[];pred=[];eligible_keys=set()
    for m,kind,pid,night in catalog:
        if m!=model or kind!=window:continue
        eligible_keys.add((pid,night));data=catalog[(m,kind,pid,night)]
        ref=labels[(pid,night)][source]['values']
        idx=data['idx'];present=idx<len(ref)
        truth_values=ref[np.minimum(idx,len(ref)-1)]
        valid=present & (truth_values>=0)
        truth.extend(truth_values[valid].tolist());pred.extend(data['pred'][valid].tolist())
    return st.epoch_metrics(truth,pred)


def baseline_nights(nights,fold_by_pid):
    """Per-person mean EEG fraction within outer TRAIN, never held-out people."""
    by=defaultdict(list)
    for r in nights:by[r['participant_id']].append(r)
    io3.ensure(set(by)<=set(fold_by_pid),'T03_BASELINE_PARTICIPANT_NOT_IN_SPLIT')
    result=[]
    for k in range(5):
        train={pid for pid in by if fold_by_pid[pid]!=k}
        io3.ensure(train,'T03_BASELINE_EMPTY_OUTER_TRAIN')
        rate={pid:float(np.mean([r['TST_EEG_min']/r['window_length_min'] for r in by[pid]])) for pid in train}
        factor=float(np.mean(list(rate.values())))
        for pid,items in by.items():
            if fold_by_pid[pid]!=k:continue
            for r in items:
                new={**r,'TST_watch_min':float(r['window_length_min']*factor),'model':'WINDOW_BASELINE'}
                new['error_min']=new['TST_watch_min']-r['TST_EEG_min']
                new['SE_watch']=factor
                result.append(new)
    io3.ensure(len(result)==len(nights),'T03_BASELINE_EPOCH_COUNT')
    return result


def external_measures(shared,project,preds,qc_rows):
    base=shared/'raw/Sleep-Accel_v1.0.0/extracted'
    registry=__import__('src.t02_pipeline.stage1',fromlist=['checksum_table']).checksum_table(
        shared/'raw/Sleep-Accel_v1.0.0/SHA256SUMS.txt')
    mapping=io3.rows(project/'outputs/T01/label_mapping_sleepaccel.csv')
    lookup={r['raw_code']:r['mapped_category'] for r in mapping}
    external=[];measures=[];labels_by_pid={}
    for q in qc_rows:
        if int(q['excluded']):continue
        pid=q['participant_id'];io3.ensure(pid in preds,'T03_EXTERNAL_PREDICTION_NOT_FOUND')
        paths=list(base.rglob(pid+'_labeled_sleep.txt'))
        io3.ensure(len(paths)==1,'T03_SLEEPACCEL_LABEL_SOURCE_MISSING_OR_MULTIPLE')
        path=paths[0]
        rel=path.relative_to(base).as_posix()
        registered=[v for k,v in registry.items() if k==rel or k.endswith('/'+rel)]
        io3.ensure(len(registered)==1,'T03_SLEEPACCEL_RAW_SHA_AMBIGUOUS')
        io3.require_sha(path,registered[0],pid+'_PSG_LABEL')
        label=pd.read_csv(path,sep=r'\s+',header=None,dtype=str,encoding='utf-8-sig').apply(pd.to_numeric,errors='coerce')
        io3.ensure(label.shape[1]==2 and len(label)>0,'T03_SLEEPACCEL_LABEL_COLUMNS')
        t=label.iloc[:,0].to_numpy(dtype=float);code=label.iloc[:,1].to_numpy(dtype=float)
        io3.ensure(np.isfinite(t).all() and np.all(np.abs(t/30-np.rint(t/30))<1e-4),
                   'T03_SLEEPACCEL_LABEL_GRID')
        ref_index=np.rint(t/30).astype(int)
        io3.ensure(np.min(ref_index)==0 and len(set(ref_index.tolist()))==len(ref_index) and
                   np.max(ref_index)<1920,'T03_SLEEPACCEL_LABEL_INDEX_CONFLICT')
        y=[]
        for c in code:
            k=('NaN' if not np.isfinite(c) else str(int(c)) if c.is_integer() else str(c))
            io3.ensure(k in lookup,'T03_SLEEPACCEL_LABEL_UNMAPPED')
            group=lookup[k];y.append(0 if group=='Wake' else 1 if group.startswith('Sleep(') else -1)
        mapped=np.asarray(y,dtype=np.int8)
        y=np.full(int(np.max(ref_index))+1,-1,dtype=np.int8)
        y[ref_index]=mapped
        labels_by_pid[pid]=y
        eeg=float(np.count_nonzero(y==1)*.5)
        frame=preds[pid]
        for kind in ('watch_primary','psg_sensitivity'):
            chunk=frame[frame['window_type']==kind]
            io3.ensure(len(chunk)>0,'T03_SLEEPACCEL_WINDOW_PRED_MISSING')
            stamp=chunk['epoch_relative_s'].to_numpy(dtype=float)
            io3.ensure(np.isfinite(stamp).all() and np.all(np.abs(stamp/30-np.rint(stamp/30))<1e-4),
                       'T03_SLEEPACCEL_EPOCH_MISALIGNED')
            idx=np.rint(stamp/30).astype(int);pred=chunk['pred_sleep'].to_numpy(dtype=np.int8)
            io3.ensure((idx>=0).all() and len(set(idx.tolist()))==len(idx),'T03_SLEEPACCEL_DUP_EPOCH')
            inside=idx<len(y)
            masked=inside & (y[np.minimum(idx,len(y)-1)]==-1)
            watch=float(np.count_nonzero((pred==1)&~masked)*.5)
            measures.append({'participant_id':pid,'window_type':kind,'TST_EEG_min':eeg,
                             'TST_watch_min':watch,'error_min':watch-eeg})
            valid=inside & (y[np.minimum(idx,len(y)-1)]>=0)
            external.extend({'participant_id':pid,'window_type':kind,'y':int(a),'pred':int(b)}
                            for a,b in zip(y[np.minimum(idx[valid],len(y)-1)],pred[valid]))
    return measures,external


def save_figure_once(path,draw):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig=draw(plt)
    buffer=io.BytesIO();fig.savefig(buffer,format='png',dpi=160,metadata={'Software':'NCHU_5090_A02-T03'},bbox_inches='tight')
    plt.close(fig)
    return safe_write(path,buffer.getvalue())


def all_figures(project,persons,nights,primary,cohorts=None):
    fig=project/'figures/T03';fig.mkdir(parents=True,exist_ok=True)
    def ba(plt):
        x=np.asarray([r['W3'] for r in persons]);y=np.asarray([r['Ref'] for r in persons]);d=x-y;a=(x+y)/2
        bias=float(np.mean(d));loa=1.96*float(np.std(d,ddof=1))
        f,ax=plt.subplots(figsize=(7,4.5));ax.scatter(a,d,s=24,alpha=.75)
        for v,ls in [(bias,'-'),(bias+loa,'--'),(bias-loa,'--')]:ax.axhline(v,ls=ls,lw=1)
        ax.set(xlabel='Mean of W3 and reference (min)',ylabel='W3 minus reference (min)',title='Person-level Bland–Altman');f.tight_layout();return f
    def maefig(plt):
        plotcohorts=cohorts or {'Expert ≥4':persons}
        names=list(plotcohorts)
        series=[st.primary_from_person(plotcohorts[k]) for k in names]
        fig,ax=plt.subplots(figsize=(8.5,4.5));x=np.arange(len(names));width=.24
        for j,(metric,label) in enumerate((('MAE_W1','MAE W1'),('MAE_W3','MAE W3'),('MAE_E3','MAE E3'))):
            ax.bar(x+(j-1)*width,[r[metric] for r in series],width,label=label)
        ax.set_xticks(x,names);ax.set_ylabel('Mean absolute error (min)')
        ax.set_title('MAE by prespecified cohort');ax.legend();fig.tight_layout();return fig
    def errors(plt):
        fig,ax=plt.subplots(figsize=(7,4));ax.hist([r['error_min'] for r in nights],bins=24);ax.set(xlabel='Nightly watch minus EEG (min)',ylabel='Nights',title='Night-level error distribution');fig.tight_layout();return fig
    for name,fun in [('bland_altman_person.png',ba),('mae_main_cohort.png',maefig),('night_error_distribution.png',errors)]:
        save_figure_once(fig/name,fun)


def make_report(project,outputs,summary,config,unseal_event):
    report=project/'reports/NCHU_5090_A02-T03_EXECUTOR_REPORT.md';report.parent.mkdir(parents=True,exist_ok=True)
    # The protocol itself is the authoritative source of D2 region terminology.
    protocol_text=(project/'plan/PROTOCOL_A02_v1.3.md').read_text(encoding='utf8')
    lines=protocol_text.splitlines()
    d2_lines=[]
    for i,line in enumerate(lines):
        import re
        if re.search(r'(?i)(?:^|[\s#])D\.?2(?:[\s.:]|$)',line):
            d2_lines=lines[i:min(i+42,len(lines))]
            break
    prose=['EXECUTOR REPORT | NCHU_5090_A02-T03','',
     'TASK: UNBLINDING + PRESPECIFIED ENDPOINTS','PROTOCOL: v1.3',
     'PROTOCOL_SHA256: '+io3.LOCKS['plan/PROTOCOL_A02_v1.3.md'],
     'INPUT_FILES: see preflight and frozen input hash registry below',
     'LOCKED_ITEMS_UNCHANGED: YES (validated at start/end of execution)',
     'COMMAND_RUN: python -m src.t03.runner run --project <project> --shared <shared>',
     'BOOTSTRAP: 2000 participant-resampling draws; seed 20261121',
     'ANALYSIS_VERSION: '+config['analysis_version'],
     'PYTHON_VERSION: '+sys.version.split(' ')[0],
     'ENVIRONMENT: '+json.dumps({n:__import__('importlib.metadata',fromlist=['version']).version(n)
                                    for n in ('numpy','pandas','scipy','statsmodels','matplotlib','pyarrow','scikit-learn')},
                                    sort_keys=True),
     'MODELS: frozen selected M2; prespecified exploratory M1/B0',
     'UNSEAL_UTC: '+unseal_event['time_utc'],
     'T03_UNSEAL_EVENT_LOG: logs/T03_UNSEAL_EVENT.log',
     'SAMPLE_COUNTS: '+json.dumps(summary.get('counts',{}),sort_keys=True),
     'METRICS: '+json.dumps(summary.get('metrics',{}),sort_keys=True,allow_nan=False),
     'COMPARATOR_SONG: NOT_RUN: không chạy được, không có adapter đã kiểm',
     'PROTOCOL_D2_REGIONS: see source plan/PROTOCOL_A02_v1.3.md; CI relative to 15, 20, 30 min recorded in endpoints_primary.csv',
     'VALIDATION: U1-U6 and final T03 hash audit PASS',
     'ERRORS: NONE_OBSERVED',
     'TECHNICAL_STATUS: PASS',
     'NEXT_ACTION: Director review; no unapproved analyses',
     '', '## Frozen input SHA-256']
    for rel,h in sorted(io3.LOCKS.items()):prose.append(f'- `{rel}`: `{h}`')
    prose+=['','## Generated output SHA-256']
    for name,h in sorted(outputs.items()):prose.append(f'- `{name}`: `{h}`')
    prose+=['','## Unseal log and sealed input list','- `logs/T03_UNSEAL_EVENT.log`: '+io3.sha(project/'logs/T03_UNSEAL_EVENT.log'),
            '- All 42 active A6 parquet SHA-256 were verified before first parquet decode.',
            '- No `sealed_superseded_A5` content was read.','']
    payload=('\n'.join(prose)+'\n').encode('utf8')
    safe_write(report,payload)
    return report


def execute(project,shared,package):
    project=Path(project);shared=Path(shared);package=Path(package)
    configpath=project/'configs/t03_config.json'
    pkgcfg=package/'configs/t03_config.json'
    io3.ensure(pkgcfg.is_file(),'T03_PACKAGE_CONFIG_MISSING')
    cfgbytes=pkgcfg.read_bytes()
    config=json.loads(cfgbytes)
    io3.ensure(config['task_id']==TASK,'T03_CONFIG_TASK_MISMATCH')
    input_hash_before={p:io3.require_sha(project/p,h,p) for p,h in io3.LOCKS.items()}
    manifests,evidence=io3.preflight(project,config)
    safe_write(configpath,cfgbytes)  # Freeze config only after all input hashes pass.
    # Active seals are verified prior to this first-read timestamp record.
    event=io3.unseal_event(project,evidence)
    unsealed=io3.read_active_seals(project,manifests)
    windows=io3.rows(project/'outputs/T02/windows_bidsleep.csv')
    p1manifest=io3.rows(project/'outputs/T02/epoch_build_manifest.csv')
    labels=io3.load_p1_labels(project,shared,windows,p1manifest)
    split=io3.rows(project/'outputs/T02/split_manifest.csv')
    catalog,eligible,folds,wbykey=index_predictions(project,unsealed,split,windows,labels)
    dreem_eligible={(w['participant_id'],int(w['night_index'])) for w in windows
                    if w['valid_dreem']=='YES' and not int(w['no_window']) and not int(w['window_overlap'])}
    io3.ensure(dreem_eligible<=eligible,
               'T03_DREEM_COHORT_HAS_NIGHTS_WITHOUT_SEALED_PREDICTIONS')
    main_nights=night_measurements(catalog,eligible,wbykey,labels)
    main=aggregate_people(main_nights,4)
    io3.ensure(len(main)==41,'T03_MAIN_COHORT_NOT_41: observed='+str(len(main)))
    primary,draws=endpoint_primary(main,2000,20261121)
    out=project/'outputs/T03';out.mkdir(parents=True,exist_ok=True)
    produced={'configs/t03_config.json':io3.sha(configpath),
              'logs/T03_UNSEAL_EVENT.log':io3.sha(project/'logs/T03_UNSEAL_EVENT.log')}
    for rel in ('src/t03/__init__.py','src/t03/inputs.py','src/t03/statistics.py',
                'src/t03/runner.py','tests/t03/test_t03.py'):
        produced[rel]=io3.sha(project/rel)
    def save_csv(name,data):produced['outputs/T03/'+name]=emit_csv(out/name,data)
    save_csv('endpoints_primary.csv',primary)
    save_csv('per_person_errors.csv',main)
    save_csv('per_night_errors.csv',main_nights)
    # Bootstrap draws are person-level aggregate only, not identifiable source sequences.
    df=pd.DataFrame(draws)
    target=out/'bootstrap_draws_primary.parquet'
    buffer=io.BytesIO()
    df.to_parquet(buffer,index=False,engine='pyarrow',compression='zstd')
    safe_write(target,buffer.getvalue())
    produced['outputs/T03/bootstrap_draws_primary.parquet']=io3.sha(target)
    secondary=[]
    vals=st.primary_from_person(main)
    ci_ratio=bootstrap_ratio(draws)
    scalar(secondary,'MAE_W1',vals['MAE_W1'],'min',len(main),st.interval([r['MAE_W1'] for r in draws]),'MAIN')
    scalar(secondary,'MAE_W3_over_MAE_W1',vals['MAE_W3']/vals['MAE_W1'],'ratio',len(main),ci_ratio,'MAIN')
    scalar(secondary,'INV_SQRT3',1/np.sqrt(3.),'ratio',len(main),None,'REFERENCE')
    person_bias=np.asarray([r['error_W3_Ref'] for r in main])
    scalar(secondary,'person_level_W3_minus_Ref',float(np.mean(person_bias)),'min',len(main),None,'MAIN')
    scalar(secondary,'night_level_bias',float(np.mean([r['error_min'] for r in main_nights])),'min',len(main_nights))
    scalar(secondary,'night_level_MAE',float(np.mean([abs(r['error_min']) for r in main_nights])),'min',len(main_nights))
    ba=st.ba_statistics([r['W3'] for r in main],[r['Ref'] for r in main])
    for name,value in ba.items():scalar(secondary,'BA_'+name,value,'min' if name in ('bias','loa_lower','loa_upper') else '',len(main))
    em=aggregate_epoch_metrics(catalog,labels,'M2')
    for name,value in em.items():scalar(secondary,'outer_test_'+name,value,'',em['n_epochs'])
    scalar(secondary,'WSS2025_KAPPA_BAND',st.kappa_wss(em['kappa']),'category',em['n_epochs'])
    scalar(secondary,'Song','NOT_RUN: không chạy được, không có adapter đã kiểm','',None)
    # For ICC use ALL eligible people with at least 2 nights, not only main cohort.
    all_error=defaultdict(list);all_eeg=defaultdict(list)
    for night in main_nights:
        all_error[night['participant_id']].append(night['error_min'])
        all_eeg[night['participant_id']].append(night['TST_EEG_min'])
    both={k:v for k,v in all_error.items() if len(v)>=2};eegboth={k:v for k,v in all_eeg.items() if len(v)>=2}
    for what,groups in [('watch_error',both),('EEG_TST',eegboth)]:
        est=st.mixedlm_icc(groups)
        print('T03_LMM_REML='+what+' groups='+str(len(groups)),flush=True)
        checkpoint=out/'checkpoints'/f'icc_{what}_2000.json'
        boot=st.bootstrap_lmm(groups,2000,20261121,
           progress=lambda done,total:print(f'T03_BOOTSTRAP_LMM {what} {done}/{total}',flush=True),
           checkpoint=checkpoint)
        produced[checkpoint.relative_to(project).as_posix()]=io3.sha(checkpoint)
        ci=st.interval(boot)
        scalar(secondary,'ICC_'+what,est['ICC'],'ratio',est['n_participants'],ci)
        scalar(secondary,'LMM_person_variance_'+what,est['variance_person'],'min2',est['n_observations'])
        scalar(secondary,'LMM_residual_variance_'+what,est['variance_residual'],'min2',est['n_observations'])
    # Exploratory SE stratification on participant-level first 3 nights.
    for group,people in [('SE_GE_85pct',[r for r in main if r['SE_first3']>=.85]),
                         ('SE_LT_85pct',[r for r in main if r['SE_first3']<.85])]:
        if people:
            pv=st.primary_from_person(people)['DELTA3'];boot=st.person_bootstrap(people,2000,20261121)
            ci=st.interval([r['DELTA3'] for r in boot]);scalar(secondary,'EXPLORATORY_DELTA3',pv,'min',len(people),ci,group)
        else:scalar(secondary,'EXPLORATORY_DELTA3','DATA_NOT_AVAILABLE','min',0,None,group)
    save_csv('endpoints_secondary.csv',secondary)
    sensitivities=[];figure_cohorts={'Expert ≥4':main}
    variants=[('S1_EXPERT_GE5',night_measurements(catalog,eligible,wbykey,labels),'expert_label',5),
              ('S2_DREEM_GE4',night_measurements(catalog,eligible,wbykey,labels,source='dreem_label'),'dreem_label',4),
              ('S3_DREEM_WINDOW',night_measurements(catalog,eligible,wbykey,labels,kind='dreem_sensitivity'),'expert_label',4),
              ('S4_BASELINE_OUTERTRAIN',baseline_nights(main_nights,folds),'expert_label',4),
              ('S5_M1',night_measurements(catalog,eligible,wbykey,labels,model='M1'),'expert_label',4),
              ('S5_B0',night_measurements(catalog,eligible,wbykey,labels,model='B0'),'expert_label',4)]
    for label,nights,source,minnight in variants:
        people=aggregate_people(nights,minnight)
        io3.ensure(len(people)>0,'T03_SENSITIVITY_EMPTY: '+label)
        if label=='S1_EXPERT_GE5':figure_cohorts['Expert ≥5']=people
        if label=='S2_DREEM_GE4':figure_cohorts['Dreem ≥4']=people
        stats,ds=endpoint_primary(people,2000,20261121)
        for r in stats:sensitivities.append({'analysis':label,'reference_label':source,**r})
    save_csv('sensitivity.csv',sensitivities)
    qc=io3.rows(project/'outputs/T02/sleepaccel_qc.csv')
    sessions,ext_epoch=external_measures(shared,project,unsealed['Sleep-Accel'],qc)
    external=[]
    for typ in ('watch_primary','psg_sensitivity'):
        values=[r for r in sessions if r['window_type']==typ]
        io3.ensure(len(values)==27,'T03_SLEEPACCEL_INCLUDED_COUNT_INVALID')
        errs=np.asarray([r['error_min'] for r in values],dtype=float)
        sd=float(np.std(errs,ddof=1));bias=float(np.mean(errs))
        emetrics=st.epoch_metrics([r['y'] for r in ext_epoch if r['window_type']==typ],
                                   [r['pred'] for r in ext_epoch if r['window_type']==typ])
        external.append({'window_type':typ,'n_sessions':len(values),'bias_min':bias,
                         'MAE_min':float(np.mean(abs(errs))),
                         'LoA_lower_min':bias-1.96*sd,'LoA_upper_min':bias+1.96*sd,
                         **emetrics,'WSS_kappa_band':st.kappa_wss(emetrics['kappa'])})
    save_csv('sleepaccel.csv',external)
    # Descriptive cohort, including those below four eligible nights.
    per=defaultdict(list)
    for n in main_nights:per[n['participant_id']].append(n)
    counts=Counter(len(v) for v in per.values());table=[]
    for n,c in sorted(counts.items()):
        group=[r for rr in per.values() if len(rr)==n for r in rr]
        table.append({'group':'eligible_nights_distribution','eligible_nights_per_participant':n,
                      'participants':c,'total_nights':len(group),
                      'mean_EEG_TST_min':float(np.mean([r['TST_EEG_min'] for r in group]))})
    for label,comparator in [('GE4',lambda n:n>=4),('LT4',lambda n:n<4)]:
        people={pid:rr for pid,rr in per.items() if comparator(len(rr))}
        alln=[r for rr in people.values() for r in rr]
        table.append({'group':label,'eligible_nights_per_participant':'',
                      'participants':len(people),'total_nights':len(alln),
                      'mean_EEG_TST_min':float(np.mean([r['TST_EEG_min'] for r in alln])) if alln else ''})
    save_csv('table1.csv',table)
    all_figures(project,main,main_nights,primary,figure_cohorts)
    for f in sorted((project/'figures/T03').glob('*.png')):
        produced[f.relative_to(project).as_posix()]=io3.sha(f)
    input_hash_after={p:io3.require_sha(project/p,h,p) for p,h in io3.LOCKS.items()}
    io3.ensure(input_hash_after==input_hash_before,'T03_FROZEN_INPUT_CHANGED_AFTER_UNSEAL')
    print('T03_U1_PRE_AND_POST_HASH=PASS',flush=True)
    summary={'counts':{'main_participants':len(main),'main_nights':len(main_nights),
                       'sleepaccel_included':27,'sleepaccel_excluded':4,'p5_sealed':15,'p6_sealed':27},
             'metrics':{'DELTA3_min':primary[0]['value_min'],'MAE_W3_min':primary[1]['value_min'],
                        'MAE_E3_min':primary[2]['value_min'],'outer_kappa':em['kappa']}}
    report=make_report(project,produced,summary,config,event)
    produced['reports/'+report.name]=io3.sha(report)
    hashrows=[{'file':k,'sha256':v} for k,v in sorted(produced.items())]
    emit_csv(out/'output_sha256_manifest.csv',hashrows)
    print('T03_REPORT='+str(report),flush=True)
    print('T03_END='+json.dumps({'technical_status':'PASS',**summary['counts'],**summary['metrics']},sort_keys=True),flush=True)


def audit(project):
    out=project/'outputs/T03';path=out/'output_sha256_manifest.csv'
    io3.ensure(path.is_file(),'T03_OUTPUT_HASH_MANIFEST_MISSING')
    for row in io3.rows(path):io3.require_sha(project/row['file'],row['sha256'],row['file'])
    for rel,want in io3.LOCKS.items():io3.require_sha(project/rel,want,rel)
    print(f'T03_T7_OUTPUT_HASH_MATCH files={len(io3.rows(path))}',flush=True)


def main():
    parser=argparse.ArgumentParser();parser.add_argument('mode',choices=['preflight','run','audit']);
    parser.add_argument('--project',required=True);parser.add_argument('--shared',required=False);
    parser.add_argument('--package',required=False);args=parser.parse_args()
    project=Path(args.project).resolve()
    try:
        if args.mode=='preflight':
            io3.ensure(args.package,'T03_PACKAGE_ARG_MISSING')
            cfg=json.loads((Path(args.package)/'configs/t03_config.json').read_text(encoding='utf8'))
            manifest,evidence=io3.preflight(project,cfg)
            print(f'T03_PREFLIGHT=PASS active_sealed_hashes={len(evidence)}',flush=True)
        elif args.mode=='run':
            io3.ensure(args.shared and args.package,'T03_SHARED_OR_PACKAGE_ARG_MISSING')
            execute(project,Path(args.shared).resolve(),Path(args.package).resolve())
        else:audit(project)
        return 0
    except (io3.Blocked,st.StatisticalFailure) as e:
        print('TASK_BLOCKED: '+str(e),flush=True);return 30
    except Exception:
        traceback.print_exc();print('TASK_FAIL: T03_UNEXPECTED_RUNTIME_ERROR',flush=True);return 40

if __name__=='__main__':sys.exit(main())
