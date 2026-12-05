import csv,hashlib,json,math,os,tempfile,unittest
from pathlib import Path
import numpy as np
from src.t03 import inputs,statistics,runner

class PrespecifiedEndpointsTests(unittest.TestCase):
    def sample(self):
        # Exactly three participants, each has 3 early nights and 1 reference night.
        return [dict(participant_id='p1',W1=4.,W3=6.,E3=5.,Ref=8.),
                dict(participant_id='p2',W1=16.,W3=14.,E3=13.,Ref=12.),
                dict(participant_id='p3',W1=20.,W3=17.,E3=19.,Ref=16.)]
    def test_U3_delta3_manual_three_people(self):
        # |6-8|, |14-12|, |17-16| -> (2+2+1)/3 = 5/3;
        # |5-8|, |13-12|, |19-16| -> (3+1+3)/3 = 7/3, Delta = -2/3.
        r=statistics.primary_from_person(self.sample())
        self.assertAlmostEqual(r['MAE_W3'],5/3)
        self.assertAlmostEqual(r['MAE_E3'],7/3)
        self.assertAlmostEqual(r['DELTA3'],-2/3)
    def test_U4_bootstrap_is_at_participant_level(self):
        base=self.sample();draws=statistics.person_bootstrap(base,2000,20261121)
        self.assertEqual(len(draws),2000)
        rng=np.random.default_rng(20261121)
        idx=rng.integers(0,3,size=3)
        selected=[base[int(i)] for i in idx]
        self.assertAlmostEqual(draws[0]['DELTA3'],statistics.primary_from_person(selected)['DELTA3'])
        self.assertEqual(draws,statistics.person_bootstrap(base,2000,20261121))
    def test_U6_same_nights_for_EEG_and_watch(self):
        nights=[dict(participant_id='p1',night_index=i,TST_EEG_min=i+1.,TST_watch_min=i+2.,SE_watch=.8)
                for i in (1,2,3,4,5)]
        p=runner.aggregate_people(nights)
        self.assertEqual(p[0]['n_eligible_nights'],5)
        self.assertAlmostEqual(p[0]['W3'],4.)
        self.assertAlmostEqual(p[0]['E3'],3.)
        self.assertAlmostEqual(p[0]['Ref'],5.5)
    def test_MASK_inside_label_removed_but_outside_counted(self):
        # native label span covers epochs 0..3; epoch 4 is outside, not Mask
        item={'expert_label':{'values':np.asarray([1,-1,0,1],dtype=np.int8)}}
        pred={'idx':np.arange(5),'pred':np.ones(5,dtype=np.int8)}
        watch,eeg,mask=runner.tst_pair(item,pred,'expert_label')
        self.assertEqual(watch,2.) # 4 of 5 epoch predictions count
        self.assertEqual(eeg,1.) # two EEG Sleep epochs
        self.assertEqual(mask.tolist(),[False,True,False,False,False])
    def test_U1_wrong_hash_blocks_before_unseal(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'x';f.write_bytes(b'abc')
            with self.assertRaisesRegex(inputs.Blocked,'T03_HASH_MISMATCH'):
                inputs.require_sha(f,'0'*64,'dummy')
    def test_U2_identical_bytes_reused_and_conflict_blocks(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'result.csv'
            rows=[{'a':1,'b':2},{'a':3,'b':4}]
            first=runner.emit_csv(f,rows)
            again=runner.emit_csv(f,rows)
            self.assertEqual(first,again)
            with self.assertRaisesRegex(inputs.Blocked,'T03_EXISTING_OUTPUT_CONFLICT'):
                runner.emit_csv(f,[{'a':5,'b':6}])
    def test_U5_superseded_A5_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)
            (target/'sealed_superseded_A5').mkdir()
            (target/'sealed_superseded_A5/old.parquet').write_text('garbage')
            with self.assertRaisesRegex(inputs.Blocked,'T03_BAD_SEALED_PATH'):
                inputs.safe_path(target,'sealed_superseded_A5/old.parquet')
    def test_t3_t8_outer_heldout_validation(self):
        import pandas as pd
        window={'participant_id':'p1','night_index':'1','valid_expert':'YES',
                'no_window':'0','window_overlap':'0','window_start_utc':'1970-01-01T00:00:00Z',
                'window_end_utc':'1970-01-01T00:01:30Z',
                'sensitivity_start_utc':'','sensitivity_end_utc':''}
        labels={('p1',1):{'time':np.asarray([0.,30.,60.]),
                    'expert_label':{'values':np.asarray([0,1,1],dtype=np.int8)}}}
        frame=pd.DataFrame([{'participant_id':'p1','night_index':1,'epoch_utc':float(k*30),
                'window_type':'watch_primary','p_sleep':.6,'pred_sleep':1} for k in range(3)])
        splits=[{'participant_id':'p1','outer_role':'TEST','outer_fold':'0'}]
        catalog,eligible,fold,winmap=runner.index_predictions(Path('.'),
                   {'BIDSleep':{(m,0):frame for m in ('B0','M1','M2')},'Sleep-Accel':{}},splits,[window],labels)
        self.assertEqual(len(eligible),1)
        self.assertEqual(fold['p1'],0)
        with self.assertRaisesRegex(inputs.Blocked,'HELDOUT_OR_WINDOW_TYPE_CONFLICT'):
            runner.index_predictions(Path('.'),
                {'BIDSleep':{('M2',1):frame},'Sleep-Accel':{}},splits,[window],labels)
    def test_seal_manifest_bad_path_and_link_safety(self):
        for name in ('sealed_superseded_A5/x.parquet','sealed/../x.parquet',
                     '../sealed/x.parquet','sealed\\x.parquet'):
            with self.assertRaises(inputs.Blocked):inputs.safe_path(Path('.'),name)
    def test_lmm_checkpoint_reuses_and_does_not_repeat_fits(self):
        from unittest.mock import patch
        groups={'p1':[1.,2.,3.],'p2':[3.,4.,5.],'p3':[2.,3.,4.]}
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'icc.json'
            with patch.object(statistics,'mixedlm_icc',return_value={'ICC':.6}) as fn:
                one=statistics.bootstrap_lmm(groups,6,20261121,checkpoint=path)
                self.assertEqual(fn.call_count,6)
            with patch.object(statistics,'mixedlm_icc',side_effect=AssertionError('recompute')):
                two=statistics.bootstrap_lmm(groups,6,20261121,checkpoint=path)
            self.assertEqual(one,two)
    def test_compare_bounds_exact_threshold_is_contains(self):
        self.assertEqual(statistics.compare_bounds(10,15,15),'CI_CONTAINS')
        self.assertEqual(statistics.compare_bounds(15,22,15),'CI_CONTAINS')
    def test_wss_intervals(self):
        self.assertEqual(statistics.kappa_wss(.76),'GE_0.75')
        self.assertEqual(statistics.kappa_wss(.58),'0.55_TO_0.70')
        self.assertEqual(statistics.kappa_wss(.40),'BETWEEN_BANDS')
        self.assertEqual(statistics.kappa_wss(.20),'LT_0.35')
    def test_primary_ci_threshold_comparison(self):
        self.assertEqual(statistics.compare_bounds(2,12,15),'CI_COMPLETELY_BELOW')
        self.assertEqual(statistics.compare_bounds(16,18,15),'CI_COMPLETELY_ABOVE')
        self.assertEqual(statistics.compare_bounds(14,17,15),'CI_CONTAINS')
    def test_baseline_train_only_folds(self):
        nights=[{'participant_id':f'p{i}','night_index':1,'TST_EEG_min':float(i+1)*10,
                 'TST_watch_min':1.,'window_length_min':100.,'error_min':0.,'SE_watch':.01}
                 for i in range(5)]
        mapping={f'p{i}':i for i in range(5)}
        baseline=runner.baseline_nights(nights,mapping)
        bp={r['participant_id']:r for r in baseline}
        self.assertAlmostEqual(bp['p0']['TST_watch_min'],(20+30+40+50)/4)
    def test_unseal_event_is_once_and_deterministic(self):
        with tempfile.TemporaryDirectory() as d:
            a=inputs.unseal_event(Path(d),[{'path':'outputs/T02/sealed/test.parquet','sha256':'x','rows':2}])
            b=inputs.unseal_event(Path(d),[{'path':'outputs/T02/sealed/test.parquet','sha256':'x','rows':2}])
            self.assertEqual(a,b)
            with self.assertRaisesRegex(inputs.Blocked,'PREVIOUS_UNSEAL_EVENT_CONFLICT'):
                inputs.unseal_event(Path(d),[{'path':'tampered','sha256':'x','rows':2}])

if __name__=='__main__':unittest.main()
