"""T03B fixture tests only; never open research sealed files."""
import unittest,math,inspect,tempfile,json,hashlib
from pathlib import Path
import numpy as np
from src.t03b import core,gb,runner

class T03BNumericTests(unittest.TestCase):
    def test_01_rmse_formula(self):
        np.testing.assert_allclose(core.rmse_w([1,2,3],10,400,900),
                                   np.sqrt(np.array([1400,950,800])))
        np.testing.assert_allclose(core.rmse_e([1,4,9],1600),[40,20,40/3])
    def test_02_floor_and_kstar(self):
        x=core.curve_from_variances(10,400,900,1600)
        self.assertAlmostEqual(x['floor_rmse_min'],math.sqrt(500))
        self.assertEqual(x['kstar_e_to_w3'],2)
        self.assertEqual(x['kstar_e_to_wfloor'],4)
        self.assertEqual(len(x['rmse_watch']),14)
    def test_03_kstar_zero_target(self):
        self.assertIsNone(core.k_eeg_to_target(0,100))
        self.assertEqual(core.k_eeg_to_target(0,0),1)
    def test_04_invalid_variance_gate(self):
        with self.assertRaises(core.Blocked):core.rmse_w([0],10,400,500)
        with self.assertRaises(core.Blocked):core.rmse_e([1],-1)
    def test_05_song_binary_map(self):
        np.testing.assert_array_equal(core.song_4_to_2([0,1,2,3]),[0,1,1,1])
        with self.assertRaises(core.Blocked):core.song_4_to_2([4])
    def test_06_61_feature_columns_and_edge_truncation(self):
        utc=np.arange(11,dtype=float)*30
        act=np.arange(11,dtype=float)/10
        dz=np.arange(11,dtype=float)/2
        hr=np.full(11,60.)
        epochs,features,baseline,mask=gb.with_61(utc,act,dz,hr,0,330)
        self.assertEqual(features.shape,(11,30))
        self.assertTrue(np.isfinite(features[:,12]).all())
        self.assertEqual(baseline,60.)
        self.assertAlmostEqual(features[0,20],np.median(act))
    def test_07_train_test_participant_disjoint(self):
        fold={f'P{i:02d}':i%5 for i in range(30)}
        from src.t02_pipeline import a4_models as mm
        cfg={'outer':{'seed':20261121}}
        inner,test=runner.split_inner(fold,2,cfg)
        self.assertFalse(set(inner)&test)
        self.assertEqual(len(inner)+len(test),30)
        self.assertEqual(set(inner.values()),set(range(4)))
    def test_08_inner_tuning_rejects_outer_ids(self):
        with self.assertRaises(core.Blocked):gb.tune([],{'A':0,'B':1,'C':2,'D':3}, {'A'},[0.5],[1])
    def test_09_hgb_predict_simple_fixture(self):
        rng=np.random.default_rng(11)
        X=rng.normal(size=(50,30))
        Y=(X[:,0]>0).astype(np.int8)
        rec={'primary_XB':X,'primary_y':Y,'pid':'P0'}
        clf=gb.fit([rec],.1,15,20)
        prob=gb.predict(clf,X)
        self.assertEqual(prob.shape,(50,))
        self.assertTrue(((prob>=0)&(prob<=1)).all())
    def test_10_no_a6_sealed_content_reader(self):
        src=inspect.getsource(runner)
        self.assertNotIn('pd.read_parquet(',src)
        self.assertNotIn('read_active_seals(',src)
        self.assertIn('preflight(project,cfg_t03)',src)
    def test_11_atomic_repeat_hash(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/'new.csv'
            h1=runner.write_csv(f,[{'a':1,'b':'EXPLORATORY'}])
            h2=runner.write_csv(f,[{'a':1,'b':'EXPLORATORY'}])
            self.assertEqual(h1,h2)
            with self.assertRaises(core.Blocked):runner.write_csv(f,[{'a':2,'b':'EXPLORATORY'}])
    def test_12_protected_hash_snapshot(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'outputs/T02').mkdir(parents=True)
            (p/'outputs/T03').mkdir(parents=True)
            (p/'configs').mkdir();(p/'plan').mkdir()
            (p/'outputs/T02/frozen.txt').write_text('original')
            (p/'outputs/T03/frozen.txt').write_text('other')
            (p/'configs/t03_config.json').write_text('{}')
            (p/'plan/PROTOCOL_A02_v1.3.md').write_text('locked')
            before=runner.verified_snapshot(p)
            self.assertEqual(len(before),4)
            (p/'outputs/T03B').mkdir()
            (p/'outputs/T03B/new.txt').write_text('new')
            self.assertEqual(before,runner.verified_snapshot(p))
            (p/'outputs/T03/frozen.txt').write_text('changed')
            self.assertNotEqual(before,runner.verified_snapshot(p))
    def test_13_cohort_47_and_237(self):
        nights=[]
        counts=[6]*16+[5]*25+[3]*4+[2]*2
        self.assertEqual(sum(counts),237)
        for i,count in enumerate(counts):
            for j in range(count):
                nights.append({'participant_id':f'P{i:02d}','night_index':j+1,
                               'TST_watch_min':200+j,'TST_EEG_min':210+j,'error_min':-10.})
        empirical=core.empirical_k(nights)
        self.assertEqual([v['k'] for v in empirical],[1,2,3])
        self.assertTrue(all(v['n_participants']==41 for v in empirical))
    def test_14_scientific_no_outside_analysis(self):
        self.assertEqual(runner.DECLARATION,'EXPLORATORY: declared after unblinding on 2026-11-22')
        self.assertEqual(runner.REPO_COMMIT,'088e363873b4ac5b27bc23fb038abc052889698c')
    def test_15_comparator_tie_deterministic(self):
        a={'threshold':.4,'smoothing':1,'max_leaf_nodes':15,'max_iter':200,'learning_rate':.05}
        b={**a,'threshold':.7}
        self.assertGreater(gb.rank(a,.6),gb.rank(b,.6))


    def test_16_mask_alignment_native_span(self):
        from src.t03 import runner as old
        reference={'expert_label':{'values':np.array([0,1,-1,1],dtype=np.int8)}}
        pred={'idx':np.array([0,1,2,3,4,5]),
              'pred':np.ones(6,dtype=np.int8)}
        watch,eeg,mask=old.tst_pair(reference,pred,'expert_label')
        self.assertEqual(watch,2.5) # 6 watch epochs minus only native mask index 2
        self.assertEqual(eeg,1.)
        self.assertEqual(int(mask.sum()),1)

    def test_17_figures_identical_hash(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            curves=[]
            for model in ('M2','B1b_HGB'):
                for k in range(1,15):
                    curves.append({'model':model,'k_nights':k,
                        'RMSE_W_min':40+10/k,'RMSE_W_ci_low':38+10/k,'RMSE_W_ci_high':42+10/k,
                        'RMSE_E_min':30/(k**.5),'RMSE_E_ci_low':28/(k**.5),
                        'RMSE_E_ci_high':32/(k**.5), 'RMSE_watch_floor_min':40})
            comps=[{'model':name,'cohort':'MAIN_41','DELTA3_min':v,
                    'DELTA3_ci_low':v-2,'DELTA3_ci_high':v+2,
                    'kappa':.2} for name,v in [('M2',-7),('M1',-8),('B0',-4),('B1b_HGB',-6)]]
            first=runner.make_figures(p,comps,curves)
            second=runner.make_figures(p,comps,curves)
            self.assertEqual(first,second)
            self.assertEqual(len(first),3)

    def test_18_tuning_respects_no_outer_holdout(self):
        from unittest.mock import patch
        participants=[]
        for i in range(12):
            x=np.tile(np.arange(30,dtype=float),(10,1))
            y=np.asarray([0,1]*5,dtype=np.int8)
            participants.append({'pid':f'P{i:02d}','primary_XB':x,'primary_y':y})
        inner={r['pid']:i%4 for i,r in enumerate(participants)}
        class Fake:
            def predict_proba(self,X):
                return np.stack([np.full(len(X),.45),np.full(len(X),.55)],axis=1)
        with patch.object(gb,'fit',return_value=Fake()) as spy:
            sel=gb.tune(participants,inner,{'HELDOUT'},[.2,.5,.8],[1,3])
        self.assertEqual(sel['inner_n'],4)
        self.assertEqual(sel['grid_candidates'],48)
        self.assertEqual(spy.call_count,32) # 8 model configs *4 folds

    def test_19_b1b_tuning_deterministic(self):
        from unittest.mock import patch
        records=[]
        for i in range(8):
            rng=np.random.default_rng(i)
            X=rng.normal(size=(12,30));Y=np.asarray([0,1]*6,dtype=np.int8)
            records.append({'pid':f'P{i:02d}','primary_XB':X,'primary_y':Y})
        inner={r['pid']:i%4 for i,r in enumerate(records)}
        class Fake:
            def predict_proba(self,X):
                return np.stack([np.full(len(X),.45),np.full(len(X),.55)],axis=1)
        with patch.object(gb,'fit',return_value=Fake()):
            a=gb.tune(records,inner,set(),[.2,.5],[1])
            b=gb.tune(records,inner,set(),[.2,.5],[1])
        self.assertEqual(a,b)

    def test_20_source_data_unmodified_in_manifest(self):
        import inspect
        src=inspect.getsource(runner)
        self.assertIn("DATA_ROOTS=('outputs/T02','outputs/T03')",src)
        self.assertIn('PROTECTED_OUTPUTS_MODIFIED',src)
        self.assertIn('SEALED_FILE_COUNT_NOT_42',src)

if __name__=='__main__':unittest.main()
