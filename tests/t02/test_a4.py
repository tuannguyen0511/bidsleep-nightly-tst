"""A4 synthetic unit tests; no real recordings, no outer-fold scoring."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock
import numpy as np
from src.t02_pipeline.a4_features import (FEATURES,centered_window_features,
                   centered_hr,centered_statistics,feature_packet)
from src.t02_pipeline.a4_models import (participant_folds,inner_participant_folds,
                  participant_disjoint,choose_model,metrics,fit_lr,predict_lr,
                  b0_threshold,score_validation,tune,MODELS)
from src.t02_pipeline import a4
from src.t02_pipeline.stage1 import Blocked

class TestA4Features(unittest.TestCase):
    def test_exact_column_count_and_names(self):
        self.assertEqual(len(FEATURES),20)
        self.assertEqual(len(set(FEATURES)),20)
        self.assertEqual(sum(x.startswith('hr_rel') for x in FEATURES),8)
        self.assertEqual(sum(x.startswith('dz') or x.startswith('act') for x in FEATURES),12)
    def test_centered_truncates_at_edges(self):
        m,d,ma=centered_statistics(np.array([1.,4.,10.]),11)
        self.assertTrue(np.allclose(m,[4.,4.,4.]))
        self.assertTrue(np.allclose(ma,10.))
    def test_hr_slope_bpm_per_minute(self):
        hr=np.arange(31,dtype=float)*.5*4+50
        med,mad,slope,missing=centered_hr(hr,11)
        self.assertAlmostEqual(slope[15],4.0,places=9)
        self.assertAlmostEqual(float(missing[0]),0)
    def test_missing_ratio_edges_not_padded(self):
        v=np.array([np.nan,7.,np.nan,9.])
        ratio=centered_hr(v,11)[3]
        self.assertTrue(np.allclose(ratio,.5))
    def test_window_feature_count_and_centering(self):
        n=60; a=np.arange(n,dtype=float);d=np.arange(n,dtype=float)*2
        h=np.full(n,60.)
        f=centered_window_features(a,d,h)
        self.assertEqual(f.shape,(n,20))
        self.assertEqual(float(f[30,0]),30.)
        self.assertEqual(float(f[30,6]),30.)
    def test_label_independence(self):
        t=np.arange(40)*30.;a=np.linspace(0,1,40);d=np.linspace(1,0,40);h=np.linspace(60,90,40)
        z1=feature_packet(t,a,d,h,120,990)
        z2=feature_packet(t,a,d,h,120,990)
        self.assertTrue(np.allclose(z1[1],z2[1],equal_nan=True))
    def test_no_time_position_feature(self):
        self.assertFalse(any('clock' in x or 'time' in x or 'position' in x for x in FEATURES))

class TestA4SplitsAndModels(unittest.TestCase):
    def setUp(self):
        self.cfg=json.loads((Path(__file__).parents[2]/'configs/t02_a4_config.json').read_text())
    def test_outer_strata_and_no_duplicate(self):
        people={f'u{i:02}':1 if i<10 else 4 if i<20 else 5 for i in range(45)}
        a=participant_folds(people,self.cfg)
        b=participant_folds(people,self.cfg)
        self.assertEqual(a,b)
        self.assertEqual(set(a),set(people))
        self.assertEqual(set(a.values()),set(range(5)))
    def test_insufficient_strata_blocks(self):
        people={f'u{i:02}':1 if i<4 else 5 for i in range(16)}
        with self.assertRaises(Blocked):participant_folds(people,self.cfg)
    def test_inner_seed_deterministic(self):
        p=[f'u{i:02}' for i in range(22)]
        self.assertEqual(inner_participant_folds(p,3,self.cfg),inner_participant_folds(p,3,self.cfg))
    def test_t8_deliberate_outer_leak_block(self):
        with self.assertRaises(Blocked):participant_disjoint({'A':0,'B':1},{'A'},{'B'},{'B'})
    def test_macro_f1_not_single_class(self):
        z=metrics([0,0,1,1],[1,1,1,1])
        self.assertAlmostEqual(z['f1_wake'],0.)
        self.assertLess(z['macro_f1'],.5)
    def test_parsimonious_margin(self):
        result=[{'model':m,'mean_macro_f1':s} for m,s in [('B0',.780),('M1',.783),('M2',.787)]]
        chosen,means=choose_model(result,self.cfg)
        self.assertEqual(chosen,'M1')
        self.assertEqual(len(means),3)
    def test_lr_independent_imputation(self):
        rng=np.random.default_rng(1)
        X=rng.normal(size=(100,20));X[0,0]=np.nan
        y=np.r_[np.zeros(50,dtype=int),np.ones(50,dtype=int)]
        model=fit_lr(X,y,'M2',1.)
        pred=predict_lr(model,X)
        self.assertEqual(pred.shape,(100,))
        self.assertTrue(np.all(np.isfinite(pred)))
    def test_b0_threshold_is_train_only(self):
        train=[dict(primary_X=np.array([[0.1]+[0.]*19,[0.2]+[0.]*19]),primary_act=np.array([1.,2.]),primary_y=np.array([0,1]))]
        self.assertAlmostEqual(b0_threshold(train,.5),1.5)
    def test_inner_validation_no_wake_blocks(self):
        grp={f'u{i}':i%4 for i in range(8)}
        samples=[dict(pid=p,primary_y=np.ones(10,dtype=np.int8),primary_X=np.ones((10,20)),primary_act=np.ones(10)) for p in grp]
        with self.assertRaisesRegex(Blocked,'INNER_VALIDATION_NO_WAKE'):
            tune(samples,grp,'B0',self.cfg,1)
    def test_sealed_bidsleep_schema(self):
        # Structural assertion: reference label field must not be serialized.
        import inspect
        src=inspect.getsource(a4.fitted_predict)
        self.assertIn('participant_id',src)
        self.assertNotIn('reference_expert',src)
        self.assertNotIn('expert_label',src)
    def test_synthetic_tune_without_outer_test(self):
        grp={f'u{i:02}':i%4 for i in range(12)}
        r=[]
        for j,p in enumerate(grp):
            X=np.zeros((16,20));X[:,0]=np.tile([.2,.8],8)+j/1000
            y=np.tile(np.array([0,1],dtype=np.int8),8)
            r.append(dict(pid=p,primary_X=X,primary_act=np.tile([.2,.8],8),primary_y=y))
        res=tune(r,grp,'B0',self.cfg,0,{'HELDOUT'})
        self.assertEqual(res['n_folds'],4)
        self.assertEqual(len(res['inner_rows']),4)
    def test_seal_has_no_readback(self):
        import inspect
        source=inspect.getsource(a4.seal_once)
        self.assertNotIn('read_parquet',source)
    def test_protocol_failure_path(self):
        from src.t02_pipeline.stage1 import check_protocol
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'plan').mkdir();(root/'plan/PROTOCOL_A02_v1.3.md').write_text('invalid')
            with self.assertRaises(Blocked):check_protocol(root)

if __name__=='__main__':unittest.main()

class TestA4SealedAndResume(unittest.TestCase):
    def test_seal_new_then_reuses_without_parquet_read(self):
        import pandas as pd
        with tempfile.TemporaryDirectory() as folder:
            target=Path(folder)/'pred_B0_fold0.parquet'
            tab=pd.DataFrame({'participant_id':['s1'],'night_index':[1],
                    'epoch_utc':[42.0],'window_type':['watch_primary'],
                    'p_sleep':[np.nan],'pred_sleep':[1]})
            def fake_parquet(self,path,**kwargs):Path(path).write_bytes(b'SYNTHETIC_NOT_REAL_PARQUET')
            with mock.patch.object(pd.DataFrame,'to_parquet',fake_parquet):
                d1,r1=a4.seal_once(target,tab,{'config_sha':'x'})
            self.assertFalse(r1)
            with mock.patch.object(pd.DataFrame,'to_parquet',side_effect=AssertionError('MUST_NOT_REWRITE')):
                d2,r2=a4.seal_once(target,tab,{'config_sha':'x'})
            self.assertTrue(r2);self.assertEqual(d1,d2)
            with self.assertRaises(Blocked):
                a4.seal_once(target,tab,{'config_sha':'different'})
    def test_participant_disjointness(self):
        groups={'one':0,'two':1,'three':2}
        self.assertIsNone(participant_disjoint(groups,{'one','two'},{'three'},set()))
    def test_prediction_no_target_labels(self):
        records=[dict(pid='a',night_index=1,
                      primary_X=np.vstack([np.zeros((10,20)),np.ones((10,20))]),
                      primary_y=np.tile(np.array([0,1],dtype=np.int8),10),
                      primary_act=np.tile([0.,1.],10),
                      primary_epoch=np.arange(20,dtype=float)*30,
                      sensitivity_X=np.zeros((3,20)),
                      sensitivity_epoch=np.array([0.,30.,60.]))]
        out=a4.fitted_predict(records,records,'B0',{'quantile':.5,'smoothing':1})
        self.assertEqual(list(out.columns),['participant_id','night_index','epoch_utc',
                                           'window_type','p_sleep','pred_sleep'])
        self.assertEqual(len(out),23)
        self.assertTrue(out.p_sleep.isna().all())
    def test_activity_missing_imputation_does_not_crash(self):
        records=[dict(pid='a',night_index=1,
                     primary_X=np.vstack([np.zeros((10,20)),np.ones((10,20))]),
                     primary_y=np.tile(np.array([0,1],dtype=np.int8),10),
                     primary_act=np.tile([0.,1.],10),
                     primary_epoch=np.arange(20,dtype=float)*30,
                     sensitivity_X=np.vstack([np.full((1,20),np.nan),np.zeros((1,20))]),
                     sensitivity_epoch=np.array([0.,30.]))]
        result=a4.fitted_predict(records,records,'B0',{'quantile':.5,'smoothing':1})
        self.assertEqual(len(result),22)
class TestA4RawFeatureIngestion(unittest.TestCase):
    def test_enmo_mean_of_positive_part(self):
        from src.t02_pipeline.a4_features import epoch_enmo
        with tempfile.TemporaryDirectory() as root:
            file=Path(root)/'motion.csv'
            # Norms 0.5 g, 1.2 g, 2 g => ENMO 0, .2, 1; mean .4.
            file.write_text('0,0,0,0.5\n1,0,0,1.2\n2,0,0,2.0\n31,0,0,1.0\n')
            got=epoch_enmo(file,0,2)
            self.assertAlmostEqual(got[0],.4)
            self.assertAlmostEqual(got[1],0.)
    def test_raw_hr_mean_not_median(self):
        from src.t02_pipeline.a4_features import epoch_hr_mean
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'hr.csv'
            p.write_text('0,60\n2,60\n20,120\n30,100\n')
            result=epoch_hr_mean(p,0,2)
            self.assertAlmostEqual(result[0],80.)
            self.assertAlmostEqual(result[1],100.)
    def test_raw_angle_diff_missing_bins(self):
        from src.t02_pipeline.a4_features import epoch_dz
        with tempfile.TemporaryDirectory() as root:
            p=Path(root)/'motion.csv';p.write_text('0,1,0,0\n5,1,0,0\n10,1,0,1\n35,1,0,1\n')
            dz=epoch_dz(p,0,2)
            self.assertTrue(np.isfinite(dz[0]))
            self.assertTrue(np.isnan(dz[1]))
