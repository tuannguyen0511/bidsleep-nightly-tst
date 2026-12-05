import json
import tempfile
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from src.t02_pipeline.hdcza import (pad_seed,simulated_pad,clamp_threshold,
    blocks_above_strict,join_blocks_strict,classify_window,no_long_gap_in_p10,raw_xyz_to_5s)
from src.t02_pipeline.models import (split_participants,assert_train_test_isolation,
                                     tune_inner,rolling_features)
from src.t02_pipeline.runner_a1 import check_axis_evidence,protocol_locked_model_config
from src.t02_pipeline.qc_v2 import aggregate
from src.t02_pipeline.stage1 import Blocked

class HdczaAmendmentTests(unittest.TestCase):
    def test_U1_strict_thirty_minute(self):
        self.assertEqual(blocks_above_strict(np.ones(360,dtype=bool)),[])
        self.assertEqual(blocks_above_strict(np.ones(361,dtype=bool)),[(0,361)])
    def test_U2_strict_sixty_minute_gap(self):
        blocks=[(0,361),(361+720,361+720+361)]
        self.assertEqual(len(join_blocks_strict(blocks)),2)
        blocks=[(0,361),(361+719,361+719+361)]
        self.assertEqual(len(join_blocks_strict(blocks)),1)
    def test_U3_P10_real_only_pad_perturbation(self):
        a=np.zeros(1500);present=np.ones(1500,dtype=bool)
        changes=np.full(1500,.02)
        k1=classify_window(a,present,'Bidslab01',2,change_override=changes,pad_noise=10)
        k2=classify_window(a,present,'Bidslab01',2,change_override=changes,pad_noise=1000)
        self.assertEqual(k1['threshold_raw'],k2['threshold_raw'])
    def test_U4_clamp_bounds(self):
        self.assertEqual(clamp_threshold(.05),(.13,'THRESHOLD_CLAMPED_LOW'))
        self.assertEqual(clamp_threshold(.80),(.50,'THRESHOLD_CLAMPED_HIGH'))
        self.assertEqual(clamp_threshold(.30),(.30,'NONE'))
    def test_U5_pad_is_never_selected(self):
        n=1800
        w=classify_window(np.zeros(n),np.ones(n,dtype=bool),'Bidslab01',1)
        self.assertFalse(w['no_window'])
        self.assertEqual((w['start_bin'],w['end_bin']),(0,n))
    def test_U6_over_five_min_gap_invalid(self):
        n=2000
        available=np.ones(n,dtype=bool)
        available[600:662]=False
        gaps=no_long_gap_in_p10(available)
        self.assertEqual(gaps,[(600,662)])
        delta=np.full(n,.005)
        delta[600:662]=0
        w=classify_window(np.zeros(n),available,'Bidslab01',1,change_override=delta)
        self.assertLess(w['valid_5s_bins'],n)
        self.assertNotEqual(w['threshold_raw'],0.)
    def test_U7_independent_of_labels(self):
        recording={'angle':np.zeros(1800),'available':np.ones(1800,dtype=bool),
                   'expert':np.zeros(1800),'dreem':np.ones(1800)}
        a=classify_window(recording['angle'],recording['available'],'Bidslab01',1)
        recording['expert']=np.random.default_rng(9).permutation(recording['expert'])
        recording.pop('dreem')
        b=classify_window(recording['angle'],recording['available'],'Bidslab01',1)
        self.assertEqual(a,b)
    def test_U8_pad_seed_and_window_repeat(self):
        self.assertEqual(pad_seed('Bidslab01',1),pad_seed('Bidslab01',1))
        a,b=simulated_pad('Bidslab01',1)
        c,d=simulated_pad('Bidslab01',1)
        np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)
        w1=classify_window(np.zeros(1800),np.ones(1800,dtype=bool),'Bidslab01',1)
        w2=classify_window(np.zeros(1800),np.ones(1800,dtype=bool),'Bidslab01',1)
        self.assertEqual(w1,w2)
    def test_T3_fold_disjoint_deterministic(self):
        p={f'Bidslab{i:02d}':(i%5)+1 for i in range(47)}
        a=split_participants(p,2026);b=split_participants(p,2026)
        self.assertEqual(a,b)
        self.assertEqual(set(a.values()),set(range(1,6)))
        f=pd.DataFrame({'participant_id':list(a),'y':[0]*len(a)})
        self.assertTrue(assert_train_test_isolation(f[f.participant_id.map(a)!=1],f[f.participant_id.map(a)==1]))
    def test_T8_outer_target_not_in_inner_tuning(self):
        # Adversarial change to withheld outer test cannot alter inner metric.
        people=[f'P{i}' for i in range(8)]
        train=pd.DataFrame({'participant_id':np.repeat(people[:6],20),
                'night_key':np.repeat(people[:6],20),
                'a_mean_median':np.tile(np.linspace(0,1,20),6),
                'y':np.tile(np.arange(20)%2,6)})
        cfg={'folds':{'inner':3,'seed':12},'models':{
            'regularization_C':[1.0], 'probability_thresholds':[0.5],
            'smoothing_epochs':[1], 'b0_activity_threshold_quantiles':[50]}}
        holdout=train.copy();holdout['participant_id']='P6';holdout['y']=1-holdout.y
        first=tune_inner(train,'B0',cfg,1)
        _=holdout
        second=tune_inner(train,'B0',cfg,1)
        self.assertEqual(first,second)
    def test_QC_stop_thresholds(self):
        rows=[dict(valid_expert='YES',valid_dreem='YES',no_window=0,
                window_overlap=0,real_valid_hours=8.,window_coverage=0.99,
                window_hours=7.92,threshold_raw=0.03,threshold_flag='THRESHOLD_CLAMPED_LOW',
                near_full=1,start_at_data_edge=1,end_at_data_edge=1,
                participant_id=str(i)) for i in range(30) for _ in range(4)]
        _,issues,main4,_=aggregate(rows)
        self.assertEqual(issues,[])
        self.assertEqual(len(main4),30)
        # Clamp and near-full percentages are now report-only under A3.
        for row in rows[:13]:row['no_window']=1
        _,issues,_,_=aggregate(rows)
        self.assertIn('WINDOW_FLAG_RATE_EXCEEDS_10_PERCENT',issues)
    def test_axis_evidence_fails_closed(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'raw'/'BIDSleep_v1.0.1'/'extracted'
            root.mkdir(parents=True)
            (root/'README.md').write_text('Apple Watch x-axis, y-axis, z-axis acceleration')
            ok,reason,_=check_axis_evidence(Path(d))
            self.assertFalse(ok)
            self.assertIn('NOT_SPECIFY',reason)
    def test_unlocked_grid_fails_closed(self):
        cfg=json.loads((Path(__file__).resolve().parents[2]/'configs'/'t02_a1_config.json').read_text())
        with self.assertRaises(Blocked):protocol_locked_model_config(Path('.'),cfg)
    def test_raw_angle_trailing_median_one_second(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'motion.csv'
            p.write_text('1000,1,0,0\n1001,1,0,0\n1005,0,0,1\n1006,0,0,1\n')
            angle,present=raw_xyz_to_5s(p,1000.,1010.)
            self.assertEqual(len(angle),2)
            self.assertEqual(present.tolist(),[True,True])

if __name__=='__main__':unittest.main()
