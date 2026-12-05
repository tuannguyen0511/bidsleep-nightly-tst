"""T03-A2 tests: four independent REML fits, finite likelihood selection, bootstrap integrity."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
from src.t03 import a2


def frame():
    return pd.DataFrame({'participant_id':['p0']*3+['p1']*3,
                         'y':[1.,2.,3.,2.,3.,4.],
                         'rank':[1,2,3]*2})


def fitted(llf,vg,vr,conv=True,rank=False):
    class Result:
        converged=conv
        scale=vr
        cov_re=pd.DataFrame([[vg]])
        params={'rank':1.4} if rank else {}
        bse={'rank':0.2} if rank else {}
    x=Result();x.llf=llf
    return x


def mock_fit(values):
    # Return four independent candidates with their own exact likelihoods.
    def factory(*args,**kwargs):
        class Model:
            def fit(self,method,**kw):
                assert method in values, method
                return values[method]
        return Model()
    return factory


class A2FiniteLikelihoodTests(unittest.TestCase):
    def test_nonfinite_lbfgs_is_rejected_even_when_converged(self):
        values={'lbfgs':fitted(float('inf'),0.,1306.52),
                'powell':fitted(-1236.02,685.4,1628.8),
                'nm':fitted(-1236.03,685.5,1628.7),
                'bfgs':fitted(-1236.04,685.3,1629.)}
        with patch('statsmodels.formula.api.mixedlm',side_effect=mock_fit(values)) as mm:
            result=a2.fit_lmm(frame())
        self.assertEqual(mm.call_count,4)
        self.assertEqual(result['method'],'powell')
        self.assertEqual(result['valid_method_count'],3)
        self.assertEqual(result['attempts'][0]['exclusion_reason'],'NONFINITE_REML_LLF')
        self.assertFalse(result['attempts'][0]['valid'])
        self.assertEqual(result['attempts'][0]['llf_observed'],'inf')
        self.assertAlmostEqual(result['icc_lmm'],685.4/(685.4+1628.8))
        self.assertTrue(all(a['method']==b for a,b in zip(result['attempts'],a2.METHODS)))

    def test_selection_is_highest_finite_llf_not_first_valid(self):
        values={'lbfgs':fitted(-105,3.,4.),'powell':fitted(-103,2.,5.),
                'nm':fitted(-101,1.,6.),'bfgs':fitted(-102,3.,4.)}
        with patch('statsmodels.formula.api.mixedlm',side_effect=mock_fit(values)):
            result=a2.fit_lmm(frame())
        self.assertEqual(result['method'],'nm')
        self.assertEqual(result['valid_method_count'],4)
        self.assertAlmostEqual(result['max_valid_icc_difference'],2/7)

    def test_rejects_zero_residual_nonfinite_and_negative_person_variance(self):
        values={'lbfgs':fitted(float('-inf'),2.,3.),
                'powell':fitted(-100,3.,0.),'nm':fitted(-101,-1.,5.),
                'bfgs':fitted(-102,0.,4.,conv=False)}
        with patch('statsmodels.formula.api.mixedlm',side_effect=mock_fit(values)):
            result=a2.fit_lmm(frame())
        self.assertFalse(result['converged'])
        self.assertEqual(result['method'],'NONE')
        self.assertEqual([a['exclusion_reason'] for a in result['attempts']],
                         ['NONFINITE_REML_LLF','INVALID_VARIANCE_RESIDUAL',
                          'INVALID_VARIANCE_PERSON','NOT_CONVERGED'])

    def test_rank_uses_same_rule_and_finite_coefficient(self):
        values={'lbfgs':fitted(float('inf'),0.,3.,rank=True),
                'powell':fitted(-10,1.,3.,rank=True),
                'nm':fitted(-9,1.,3.,rank=True),
                'bfgs':fitted(-11,1.,3.,rank=True)}
        with patch('statsmodels.formula.api.mixedlm',side_effect=mock_fit(values)):
            result=a2.fit_lmm(frame(),formula='y ~ 1 + rank')
        self.assertEqual(result['method'],'nm')
        self.assertEqual((result['rank_coef'],result['rank_se']),(1.4,.2))

    def test_tie_follows_locked_method_order(self):
        values={m:fitted(-10,1.,4.) for m in a2.METHODS}
        with patch('statsmodels.formula.api.mixedlm',side_effect=mock_fit(values)):
            result=a2.fit_lmm(frame())
        self.assertEqual(result['method'],'lbfgs')
        self.assertEqual(result['valid_method_count'],4)
        self.assertEqual(result['max_valid_icc_difference'],0)

    def test_diagnostic_rows_one_per_method(self):
        values={'lbfgs':fitted(float('inf'),0.,3.),'powell':fitted(-20,1.,2.),
                'nm':fitted(-21,1.,2.),'bfgs':fitted(-22,1.,2.)}
        with patch('statsmodels.formula.api.mixedlm',side_effect=mock_fit(values)):
            result=a2.fit_lmm(frame())
        rows=a2.fit_diagnostic_rows('watch_error','MAIN',None,result,2,6)
        self.assertEqual(len(rows),4)
        self.assertEqual(rows[0]['exclusion_reason'],'NONFINITE_REML_LLF')
        self.assertEqual(rows[0]['reml_llf'],'inf')
        self.assertEqual(sum(x['selected'] for x in rows),1)
        self.assertEqual(sum(x['valid'] for x in rows),3)

    def test_synthetic_known_icc_and_anova(self):
        rng=np.random.default_rng(20261121)
        mu=rng.normal(0,20,size=50)
        y=np.concatenate([mu[i]+rng.normal(0,40,size=5) for i in range(50)])
        d=pd.DataFrame({'participant_id':np.repeat([f'p{i}' for i in range(50)],5),'y':y})
        fit=a2.fit_lmm(d);an=a2.anova_icc_oneway(d)
        self.assertTrue(fit['converged'])
        self.assertAlmostEqual(fit['icc_lmm'],.2,delta=.08)
        self.assertLessEqual(abs(fit['icc_lmm']-an['icc_anova']),.10)
        self.assertEqual(len(fit['attempts']),4)


class A2BootstrapTests(unittest.TestCase):
    def attempt(self,converged=True,icc=.2):
        return {'converged':converged,'method':'powell' if converged else 'NONE',
                'icc_lmm':icc if converged else None,
                'variance_person':400. if converged else None,
                'variance_residual':1600. if converged else None,
                'llf':-10. if converged else None,
                'valid_method_count':3 if converged else 0,
                'max_valid_icc_difference':.005 if converged else None,
                'warning_counts':{},'attempts':[{'method':'lbfgs','valid':False,
                    'exclusion_reason':'NONFINITE_REML_LLF'},
                    {'method':'powell','valid':converged,'exclusion_reason':''}]}
    def test_95pct_bootstrap_gate_exact_boundary_and_deterministic_checkpoint(self):
        with tempfile.TemporaryDirectory() as tmp:
            cp=Path(tmp)/'a2.json'
            outcomes=[self.attempt(i!=4) for i in range(20)]
            with patch.object(a2,'fit_lmm',side_effect=outcomes):
                rows,ci=a2.boot_lmm(frame(),'watch_error',cp,n=20,seed=20261121)
            self.assertEqual(len(rows),20)
            self.assertEqual(sum(r['converged'] for r in rows),19)
            self.assertEqual(ci,(.2,.2))
            with patch.object(a2,'fit_lmm',side_effect=AssertionError('should reuse checkpoint')):
                reused,again=a2.boot_lmm(frame(),'watch_error',cp,n=20,seed=20261121)
            self.assertEqual(rows,reused)
            self.assertEqual(ci,again)
    def test_below_95pct_blocks(self):
        with tempfile.TemporaryDirectory() as tmp:
            outcomes=[self.attempt(i>=2) for i in range(20)]
            with patch.object(a2,'fit_lmm',side_effect=outcomes):
                with self.assertRaisesRegex(Exception,'BOOTSTRAP_VALID_BELOW_95_PERCENT'):
                    a2.boot_lmm(frame(),'watch_error',Path(tmp)/'a2.json',n=20,seed=20261121)

    def test_checkpoint_token_changed_from_A1(self):
        token,_=a2.bootstrap_token(frame(),'watch_error',2000,20261121)
        self.assertEqual(len(token),64)
        self.assertEqual(a2.METHODS,('lbfgs','powell','nm','bfgs'))

    def test_no_parquet_or_superseded_read(self):
        code=Path(a2.__file__).read_text(encoding='utf-8')
        self.assertNotIn('read_parquet(',code)
        self.assertNotIn('sealed_superseded_A5/',code)
        self.assertIn('archive_pre_A1',code)

if __name__=='__main__':unittest.main()

class T03A2FixtureIntegration(unittest.TestCase):
    def test_full_pipeline_twice_same_hash_no_sealed_reads(self):
        import csv,hashlib,os
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as work:
            root=Path(work);out=root/'outputs/T03';out.mkdir(parents=True)
            (root/'plan').mkdir();(root/'configs').mkdir();(root/'logs').mkdir();(root/'reports').mkdir()
            protocol=(root/'plan/PROTOCOL_A02_v1.3.md');protocol.write_bytes(b'fixture protocol')
            fake_digest=a2.i3.sha(protocol)
            (root/'reports/DIRECTOR_REVIEW_T03_2026-11-22.md').write_text('STATUS=ACCEPTED',encoding='utf8')
            (root/'reports/NCHU_5090_A02-T03_EXECUTOR_REPORT.md').write_text('T03 PASS',encoding='utf8')
            (root/'logs/T03_UNSEAL_EVENT.log').write_text(json.dumps({'task':'NCHU_5090_A02-T03','files':[{}]*42}),encoding='utf8')
            (root/'configs/t03_config.json').write_text('{}',encoding='utf8')
            pkg=root/'pkg';(pkg/'configs').mkdir(parents=True)
            config={'task_id':a2.TASK,'seed_bootstrap':20261121,
                'bootstrap_replicates':2000,'methods':list(a2.METHODS),'protocol_sha256':fake_digest}
            (pkg/'configs/t03_a2_config.json').write_text(json.dumps(config),encoding='utf8')
            for r in ['src/t03/a2.py','tests/t03/test_a2.py']:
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
            for kind in a2.ICCS:
                for metric in ('ICC','LMM_person_variance','LMM_residual_variance'):
                    secondary.append(dict(endpoint=f'{metric}_{kind}',cohort='',value='0',unit='',n='47',
                                          ci_low='',ci_high=''))
            files={'endpoints_primary.csv':a2.csv_bytes(pri,list(pri[0])),
                   'sensitivity.csv':a2.csv_bytes(sen,list(sen[0])),
                   'endpoints_secondary.csv':a2.csv_bytes(secondary,list(secondary[0])),
                   'per_person_errors.csv':a2.csv_bytes(people,list(people[0])),
                   'per_night_errors.csv':a2.csv_bytes(nights,list(nights[0]))}
            for name,data in files.items():(out/name).write_bytes(data)
            for i in range(12):(out/f'dummy_{i:02d}.txt').write_text(f'{i}',encoding='utf8')
            original=[{'file':p.relative_to(root).as_posix(),'sha256':a2.i3.sha(p)} for p in
                      sorted(out.iterdir()) if p.is_file()]
            original.append({'file':'reports/NCHU_5090_A02-T03_EXECUTOR_REPORT.md',
                             'sha256':a2.i3.sha(root/'reports/NCHU_5090_A02-T03_EXECUTOR_REPORT.md')})
            (out/'output_sha256_manifest.csv').write_bytes(a2.csv_bytes(original,['file','sha256']))
            def fake_fit(frame,formula='y ~ 1'):
                if 'rank' in formula:
                    icc=.2
                else:icc=a2.anova_icc_oneway(frame)['icc_anova']
                cand=[dict(method=m,converged=True,accepted=True,valid=True,
                           llf=-100+i,variance_person=1.,variance_residual=4.,icc=icc,
                           exclusion_reason='',warning_counts={},exception_type='')
                      for i,m in enumerate(a2.METHODS)]
                return dict(converged=True,icc_lmm=icc,variance_person=1.,variance_residual=4.,
                            method='bfgs',llf=-97,valid_method_count=4,max_valid_icc_difference=0.,
                            rank_coef=1.2 if 'rank' in formula else None,
                            rank_se=.4 if 'rank' in formula else None,
                            warning_counts={},attempts=cand)
            def fake_boot(frame,kind,checkpoint,n,seed,progress=None):
                fit=fake_fit(frame)
                rows=[dict(draw=i+1,converged=True,method='bfgs',icc=.2,
                           variance_person=1.,variance_residual=4.,llf=-97,
                           valid_method_count=4,max_valid_icc_difference=0.,
                           warnings={},attempts=fit['attempts']) for i in range(n)]
                Path(checkpoint).parent.mkdir(parents=True,exist_ok=True)
                Path(checkpoint).write_text(json.dumps(rows),encoding='utf8')
                return rows,(.2,.2)
            locks={'plan/PROTOCOL_A02_v1.3.md':fake_digest}
            with patch.dict(a2.i3.LOCKS,locks,clear=True), patch.object(a2.i3,'preflight',return_value=({},[{}]*42)),\
                 patch.object(a2,'fit_lmm',side_effect=fake_fit), patch.object(a2,'boot_lmm',side_effect=fake_boot):
                a2.execute(root,pkg)
                before=a2.i3.sha(out/'a2_output_sha256_manifest.csv')
                a2.execute(root,pkg)
                after=a2.i3.sha(out/'a2_output_sha256_manifest.csv')
            self.assertEqual(before,after)
            self.assertEqual(a2.i3.sha(out/'archive_pre_A1/endpoints_primary.csv'),
                             next(r['sha256'] for r in original if r['file']=='outputs/T03/endpoints_primary.csv'))
            self.assertEqual(float(a2.i3.rows(out/'endpoints_primary.csv')[0]['value_min']),float(pri[0]['value_min']))

