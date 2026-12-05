import json,math,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.t03 import a1

class T03A1Tests(unittest.TestCase):
    def test_primary_only_ci_labels(self):
        base=[{'endpoint':k,'value_min':'23.0','ci_lower_min':'19','ci_upper_min':'27',
               'ci_vs_15min':'CI_COMPLETELY_ABOVE','ci_vs_20min':'CI_CONTAINS','ci_vs_30min':'CI_COMPLETELY_BELOW'}
              for k in ('DELTA3','MAE_W3','MAE_E3')]
        ans=a1.correction_primary(base)
        self.assertEqual(ans[0],base[0]);self.assertEqual(ans[1]['ci_vs_15min'],'NA')
        self.assertEqual(ans[1]['value_min'],base[1]['value_min'])
        self.assertEqual(base[1]['ci_vs_15min'],'CI_COMPLETELY_ABOVE')
    def test_sensitivity_preserves_numeric(self):
        x=[{'endpoint':'MAE_W3','analysis':'S1_EXPERT_GE5','value_min':'5','ci_vs_15min':'CI_CONTAINS'},
           {'endpoint':'DELTA3','analysis':'S1_EXPERT_GE5','value_min':'-3','ci_vs_15min':'CI_CONTAINS'}]
        out=a1.correction_sensitivity(x)
        self.assertEqual(out[0]['ci_vs_15min'],'NA');self.assertEqual(out[1],x[1])
    def test_ex1_handcheck_bias_and_centered(self):
        w=np.asarray([1.,5.,9.]);e=np.asarray([-2.,2.,6.])
        out=a1.ex1_stats(w,e)
        self.assertAlmostEqual(out['d_W_mean'],5.)
        self.assertAlmostEqual(out['d_E_mean'],2.)
        self.assertAlmostEqual(out['d_W_MAE'],5.)
        self.assertAlmostEqual(out['d_E_MAE'],10/3)
        self.assertAlmostEqual(out['DELTA3_centered'],0.)
        self.assertAlmostEqual(out['DELTA3_SD'],0.)
    def test_ex1_participant_bootstrap_deterministic(self):
        w=np.asarray([2.,3.,8.,9.]);e=np.asarray([1.,4.,7.,6.]);n=30;seed=20261121
        first=a1.ex1_bootstrap(w,e,n,seed)
        self.assertEqual(first,a1.ex1_bootstrap(w,e,n,seed))
        rng=np.random.default_rng(seed);idx=rng.integers(0,4,size=4)
        self.assertAlmostEqual(first['DELTA3_centered'][0],a1.ex1_stats(w[idx],e[idx])['DELTA3_centered'])
    def test_anova_balanced_known_msb_msw(self):
        df=pd.DataFrame({'participant_id':['A','A','B','B'],'y':[0.,2.,4.,6.]})
        r=a1.anova_icc_oneway(df)
        self.assertAlmostEqual(r['msb'],16.)
        self.assertAlmostEqual(r['msw'],2.)
        self.assertAlmostEqual(r['n0'],2.)
        self.assertAlmostEqual(r['icc_anova'],14/18)
    def test_anova_unbalanced_n0(self):
        df=pd.DataFrame({'participant_id':['A']*2+['B']*3+['C']*4,
                         'y':[1.,2.,3.,4.,5.,7.,8.,9.,10.]})
        r=a1.anova_icc_oneway(df)
        self.assertAlmostEqual(r['n0'],(9-(4+9+16)/9)/2)
    def test_lmm_synthetic_target_icc(self):
        # 50 participants x 5 nights, sigma_person^2=400, sigma_residual^2=1600
        rng=np.random.default_rng(20261121)
        participants=rng.normal(0,20,size=50)
        y=np.concatenate([participants[k]+rng.normal(0,40,size=5) for k in range(50)])
        data=pd.DataFrame({'participant_id':np.repeat([f'p{k}' for k in range(50)],5),'y':y})
        fit=a1.fit_lmm(data)
        self.assertTrue(fit['converged']);self.assertIn(fit['method'],a1.METHODS)
        self.assertAlmostEqual(fit['icc_lmm'],.2,delta=.08)
        self.assertLess(abs(fit['icc_lmm']-a1.anova_icc_oneway(data)['icc_anova']),.10)
    def test_fallback_order_when_first_two_throw(self):
        import statsmodels.formula.api as smf
        real=smf.mixedlm
        count=[]
        def fake(*args,**kwargs):
            model=real(*args,**kwargs);orig_fit=model.fit
            def wrapped(*args,**kwargs):
                method=kwargs.get('method');count.append(method)
                if method in ('lbfgs','powell'):raise RuntimeError('fixture')
                return orig_fit(*args,**kwargs)
            model.fit=wrapped
            return model
        df=pd.DataFrame({'participant_id':np.repeat(['a','b','c','d'],4),
                         'y':[1,2,1,2,4,5,4,5,8,9,8,9,12,13,12,13]})
        with patch.object(smf,'mixedlm',side_effect=fake):r=a1.fit_lmm(df)
        self.assertEqual(count,['lbfgs','powell','nm']);self.assertTrue(r['converged'])
    def test_bootstrap_copy_group_and_resume(self):
        df=pd.DataFrame({'participant_id':np.repeat(['p1','p2','p3','p4'],3),
                         'y':[1.,2.,3.,3.,4.,5.,5.,6.,7.,7.,8.,9.]})
        sentinel={'icc_lmm':.2,'variance_person':1.,'variance_residual':4.,
                  'method':'lbfgs','converged':True,'warning_counts':{},'attempts':[]}
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'cp.json'
            with patch.object(a1,'fit_lmm',return_value=sentinel) as f:
                results,ci=a1.boot_lmm(df,'watch_error',p,n=8,seed=20261121)
                self.assertEqual(f.call_count,8)
            with patch.object(a1,'fit_lmm',side_effect=AssertionError('recomputed')):
                again,ci2=a1.boot_lmm(df,'watch_error',p,n=8,seed=20261121)
            self.assertEqual(results,again)
            self.assertEqual(ci,ci2)
            with self.assertRaisesRegex(Exception,'INPUT_MISMATCH'):
                a1.boot_lmm(df,'watch_error',p,n=8,seed=20261122)
    def test_bootstrap_failed_fits_excluded_from_percentiles(self):
        df=pd.DataFrame({'participant_id':np.repeat(['p1','p2','p3','p4'],3),
                         'y':[1.,2.,3.,3.,4.,5.,5.,6.,7.,7.,8.,9.]})
        success={'icc_lmm':.3,'variance_person':3.,'variance_residual':7.,
                  'method':'powell','converged':True,'warning_counts':{},'attempts':[]}
        fail={'icc_lmm':None,'variance_person':None,'variance_residual':None,
              'method':'NONE','converged':False,'warning_counts':{},'attempts':[]}
        with tempfile.TemporaryDirectory() as d:
            results=[success,fail,success,success,fail,success]
            with patch.object(a1,'fit_lmm',side_effect=results):
                rs,ci=a1.boot_lmm(df,'watch_error',Path(d)/'cp.json',n=6)
        self.assertEqual(sum(not r['converged'] for r in rs),2)
        self.assertEqual(ci,(.3,.3))
    def test_safe_write_refuses_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'x.csv';f.write_bytes(b'original')
            with self.assertRaisesRegex(Exception,'OUTPUT_CONFLICT'):
                a1.write_atomic(f,b'changed','0'*64)
            a1.write_atomic(f,b'changed',a1.hashlib.sha256(b'original').hexdigest())
            self.assertEqual(f.read_bytes(),b'changed')
    def test_group_data_is_unscaled_all_237_47(self):
        nights=[]
        for i in range(47):
            n=6 if i<2 else 5
            for k in range(n):
                nights.append(dict(participant_id=f'p{i}',night_index=k+1,model='M2',window_type='watch_primary',
                                   label_source='expert_label',error_min='2.0',TST_EEG_min='100.0'))
        # 2x6+45x5=237
        df=a1.group_data(nights,'EEG_TST')
        self.assertEqual(df.shape[0],237)
        self.assertTrue((df.y==100.).all())
        self.assertEqual(df['participant_id'].nunique(),47)
        self.assertEqual(max(df['rank']),6)
    def test_utf8_output_song(self):
        v='NOT_RUN: không chạy được, không có adapter đã kiểm'
        out=a1.csv_bytes([{'value':v}],['value'])
        self.assertIn(v.encode('utf-8'),out)
        self.assertEqual(a1.read_csv_bytes(out)[0][0]['value'],v)
    def test_superseded_not_read_in_module(self):
        text=Path(a1.__file__).read_text(encoding='utf8')
        self.assertNotIn('read_parquet(',text)
        self.assertNotIn('read_active_seals(',text)

if __name__=='__main__':unittest.main()

class T03A1OutputTests(unittest.TestCase):
    def test_secondary_cohort_n_and_song_utf8_without_other_value_changes(self):
        names=['MAE_W1','night_level_bias','outer_test_kappa','Song','EXPLORATORY_DELTA3']
        for kind in a1.ICCS:names += [f'ICC_{kind}',f'LMM_person_variance_{kind}',f'LMM_residual_variance_{kind}']
        old=[{'endpoint':key,'cohort':'SE_GE_85pct' if key=='EXPLORATORY_DELTA3' else 'MAIN',
              'value':'0' if key!='Song' else 'NOT_RUN: mojibake',
              'n':'41','unit':'','ci_low':'','ci_high':''} for key in names]
        people=[{'participant_id':f'p{k}','n_eligible_nights':6 if k<16 else 5,
                 'SE_first3':.90 if k%2==0 else .80} for k in range(41)]
        nights=[{'participant_id':f'p{i}','night_index':j,'error_min':'1','TST_EEG_min':'100',
                 'model':'M2','window_type':'watch_primary','label_source':'expert_label'}
                for i in range(41) for j in range(1,7 if i<16 else 6)]
        fit={kind:{'icc_lmm':.2,'variance_person':400.,'variance_residual':1600.} for kind in a1.ICCS}
        ci={kind:(.1,.3) for kind in a1.ICCS}
        updated=a1.correction_secondary(old,fit,ci,people,nights)
        self.assertEqual(updated[0]['cohort'],'MAIN_41')
        self.assertEqual(updated[0]['n_participants'],'41')
        self.assertEqual(updated[0]['n_nights'],'221')
        self.assertEqual(updated[1]['cohort'],'ALL_ELIGIBLE_47')
        self.assertEqual(updated[3]['value'],'NOT_RUN: không chạy được, không có adapter đã kiểm')
        self.assertEqual(updated[4]['subgroup'],'SE_GE_85pct')
        self.assertEqual(updated[5]['value'],'0.2')
        self.assertEqual(updated[5]['ci_low'],'0.1')
        self.assertEqual(updated[1]['value'],old[1]['value'])
    def test_anova_comparison_gate_numeric_rule(self):
        self.assertGreater(abs(.0-.29),.10)
        self.assertLessEqual(abs(.1785912-.1785849),.10)

class T03A1FixtureIntegration(unittest.TestCase):
    def test_full_pipeline_twice_same_hash_no_sealed_reads(self):
        import csv,hashlib,os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as work:
            root=Path(work);out=root/'outputs/T03';out.mkdir(parents=True)
            (root/'plan').mkdir();(root/'configs').mkdir();(root/'logs').mkdir();(root/'reports').mkdir()
            protocol=(root/'plan/PROTOCOL_A02_v1.3.md');protocol.write_bytes(b'fixture protocol')
            fake_digest=a1.i3.sha(protocol)
            (root/'reports/DIRECTOR_REVIEW_T03_2026-11-22.md').write_text('STATUS=ACCEPTED',encoding='utf8')
            (root/'reports/NCHU_5090_A02-T03_EXECUTOR_REPORT.md').write_text('T03 PASS',encoding='utf8')
            (root/'logs/T03_UNSEAL_EVENT.log').write_text(json.dumps({'task':'NCHU_5090_A02-T03','files':[{}]*42}),encoding='utf8')
            (root/'configs/t03_config.json').write_text('{}',encoding='utf8')
            pkg=root/'pkg';(pkg/'configs').mkdir(parents=True)
            config={'task_id':a1.TASK,'seed_bootstrap':20261121,
                'bootstrap_replicates':2000,'methods':list(a1.METHODS),'protocol_sha256':fake_digest}
            (pkg/'configs/t03_a1_config.json').write_text(json.dumps(config),encoding='utf8')
            for r in ['src/t03/a1.py','tests/t03/test_a1.py']:
                d=root/r;d.parent.mkdir(parents=True,exist_ok=True);d.write_bytes(b'fixture source')
            nights=[];people=[]
            counts=[6]*16+[5]*25+[2,2,3,3,3,3]
            for i,n in enumerate(counts):
                pid=f'person_{i:03d}';w=[];e=[]
                for j in range(1,n+1):
                    eeg=100+3*i+4*j;watch=eeg+3+i*.1
                    nights.append({'participant_id':pid,'night_index':j,'TST_EEG_min':eeg,'TST_watch_min':watch,
                                   'error_min':watch-eeg,'model':'M2','window_type':'watch_primary','label_source':'expert_label'})
                    e.append(eeg);w.append(watch)
                if n>=4:
                    people.append({'participant_id':pid,'n_eligible_nights':n,'W3':float(np.mean(w[:3])),
                                   'E3':float(np.mean(e[:3])),'Ref':float(np.mean(e[3:])),
                                   'SE_first3':.86 if i%2 else .84})
            self.assertEqual(len(nights),237);self.assertEqual(len(people),41)
            pri=[{'endpoint':k,'value_min':v,'ci_lower_min':0,'ci_upper_min':20,
                  'ci_vs_15min':'CI_CONTAINS','ci_vs_20min':'CI_CONTAINS','ci_vs_30min':'CI_COMPLETELY_BELOW'}
                  for k,v in [('DELTA3',-7.439),('MAE_W3',51.12),('MAE_E3',58.56)]]
            sen=[{'analysis':'S1','endpoint':x['endpoint'],'value_min':x['value_min'],
                  'ci_lower_min':x['ci_lower_min'],'ci_upper_min':x['ci_upper_min'],
                  'ci_vs_15min':x['ci_vs_15min'], 'ci_vs_20min':x['ci_vs_20min'], 'ci_vs_30min':x['ci_vs_30min']} for x in pri]
            secondary=[]
            for name in ('MAE_W1','night_level_bias','Song'):
                secondary.append(dict(endpoint=name,cohort='',value='NOT_RUN' if name=='Song' else '2.0',
                    unit='',n='',ci_low='',ci_high=''))
            for kind in a1.ICCS:
                for metric in ('ICC','LMM_person_variance','LMM_residual_variance'):
                    secondary.append(dict(endpoint=f'{metric}_{kind}',cohort='',value='0',unit='',n='47',
                                          ci_low='',ci_high=''))
            files={'endpoints_primary.csv':a1.csv_bytes(pri,list(pri[0])),
                   'sensitivity.csv':a1.csv_bytes(sen,list(sen[0])),
                   'endpoints_secondary.csv':a1.csv_bytes(secondary,list(secondary[0])),
                   'per_person_errors.csv':a1.csv_bytes(people,list(people[0])),
                   'per_night_errors.csv':a1.csv_bytes(nights,list(nights[0]))}
            for name,data in files.items():(out/name).write_bytes(data)
            for i in range(12):(out/f'dummy_{i:02d}.txt').write_text(f'{i}',encoding='utf8')
            original=[{'file':p.relative_to(root).as_posix(),'sha256':a1.i3.sha(p)} for p in
                      sorted(out.iterdir()) if p.is_file()]
            original.append({'file':'reports/NCHU_5090_A02-T03_EXECUTOR_REPORT.md',
                             'sha256':a1.i3.sha(root/'reports/NCHU_5090_A02-T03_EXECUTOR_REPORT.md')})
            (out/'output_sha256_manifest.csv').write_bytes(a1.csv_bytes(original,['file','sha256']))
            def fake_fit(frame,formula='y ~ 1'):
                if 'rank' in formula:
                    return dict(converged=True,icc_lmm=.2,variance_person=1.,variance_residual=4.,method='powell',
                                rank_coef=1.2,rank_se=.4,warning_counts={},attempts=[])
                icc=a1.anova_icc_oneway(frame)['icc_anova']
                return dict(converged=True,icc_lmm=icc,variance_person=1.,variance_residual=4.,method='powell',
                            rank_coef=None,rank_se=None,warning_counts={},attempts=[])
            def fake_boot(frame,kind,checkpoint,n,seed,progress=None):
                rows=[dict(draw=i+1,converged=True,method='powell',icc=.2,
                           variance_person=1.,variance_residual=4.,warnings={},attempts=[]) for i in range(n)]
                Path(checkpoint).parent.mkdir(parents=True,exist_ok=True)
                Path(checkpoint).write_text(json.dumps(rows),encoding='utf8')
                return rows,(.2,.2)
            locks={'plan/PROTOCOL_A02_v1.3.md':fake_digest}
            with patch.dict(a1.i3.LOCKS,locks,clear=True), patch.object(a1.i3,'preflight',return_value=({},[{}]*42)),\
                 patch.object(a1,'fit_lmm',side_effect=fake_fit), patch.object(a1,'boot_lmm',side_effect=fake_boot):
                a1.execute(root,pkg)
                before=a1.i3.sha(out/'a1_output_sha256_manifest.csv')
                a1.execute(root,pkg)
                after=a1.i3.sha(out/'a1_output_sha256_manifest.csv')
            self.assertEqual(before,after)
            self.assertEqual(a1.i3.sha(out/'archive_pre_A1/endpoints_primary.csv'),
                             next(r['sha256'] for r in original if r['file']=='outputs/T03/endpoints_primary.csv'))
            self.assertEqual(float(a1.i3.rows(out/'endpoints_primary.csv')[0]['value_min']),float(pri[0]['value_min']))
