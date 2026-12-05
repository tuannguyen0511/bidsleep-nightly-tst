"""T03-C source-only tests. Fixture data are synthetic, never real participants."""
from __future__ import annotations
import hashlib,json,os,pathlib,sys,tempfile,unittest
import numpy as np
from src.t03c import core,walch_adapter,open_package

class TestT03C(unittest.TestCase):
    def test_01_seed(self):self.assertEqual((core.SEED,core.NBOOT),(20261121,2000))
    def test_02_exploratory(self):self.assertIn('2026-11-23',core.DECLARATION)
    def test_03_c2_percentiles(self):
        arr=np.linspace(-20,20,2000)
        r=core.c2_from_draws(-1,arr,41,'TEST','FIXTURE')
        self.assertAlmostEqual(r['ci90_high'],np.percentile(arr,95))
        self.assertAlmostEqual(r['one_sided_upper95_min'],np.percentile(arr,95))
        self.assertAlmostEqual(r['p_bootstrap_one_sided_H0_delta_ge_15'],np.mean(arr>=15))
    def test_04_margin_strict(self):
        arr=np.full(2000,15.)
        r=core.c2_from_draws(15,arr,41,'TEST','FIXTURE')
        self.assertEqual(r['ci95_vs_15min'],'CONTAINS_OR_ABOVE')
        self.assertEqual(r['ci95_vs_20min'],'COMPLETELY_BELOW')
    def test_05_accepted_m2_mismatch_gate(self):
        arr=np.zeros(2000)
        with self.assertRaises(core.Blocked):core.compare_accepted_m2(arr,(-20.68,4.10))
    def test_06_equal_accepted_m2(self):
        arr=np.linspace(-2,5,2000);q=np.percentile(arr,[2.5,97.5])
        self.assertEqual(core.compare_accepted_m2(arr,q),tuple(q))
    def test_07_leakage(self):
        core.ensure_disjoint(['AA','BB'],['CC'])
        with self.assertRaises(core.Blocked):core.ensure_disjoint(['AA','BB'],['BB'])
    def test_08_adapter_times_and_counts(self):
        t0=100.
        mo=np.column_stack([np.arange(95,121,dtype=float),np.ones((26,3))])
        hr=np.column_stack([np.arange(95,121,dtype=float),np.ones(26)*70])
        o=walch_adapter.adapt_motion_hr(mo,hr,t0,t0,120.)
        self.assertEqual(o['count_motion_after'],20)
        self.assertTrue(np.allclose(o['motion'][:,0],np.arange(20)))
        self.assertEqual(o['count_hr_after'],20)
    def test_09_adapter_reject_unsorted(self):
        mo=np.array([[0,1,2,3],[0,1,2,3],[1,1,2,3]])
        hr=np.array([[0,65],[1,65],[2,65]])
        with self.assertRaises(core.Blocked):walch_adapter.adapt_motion_hr(mo,hr,0,0,3)
    def test_10_label_t0_independent(self):
        a=walch_adapter.adapt_labels([120,150,180],[0,1,-1],100)
        self.assertEqual(a[:,0].tolist(),[20,50,80])
        self.assertEqual(a[:,1].tolist(),[0,1,-1])
    def test_11_upstream_scalar_audit(self):
        with tempfile.TemporaryDirectory() as t:
            p=pathlib.Path(t)/'impl.py'
            p.write_text('def get_window():\n return indices_in_range[0][0]\n',encoding='utf8')
            self.assertTrue(walch_adapter.published_window_index_audit(p))
    def test_12_reference_stats(self):
        pairs=[{'participant_id':str(i%47),'difference_min':10.} for i in range(237)]
        r=core.paired_reference_stats(pairs)
        self.assertEqual(r['n_participants'],47)
        self.assertEqual(r['MAE_min'],10)
        self.assertEqual(r['SD_min'],0)
    def test_13_reference_bad_count(self):
        with self.assertRaises(core.Blocked):core.paired_reference_stats([{'participant_id':'a','difference_min':1.}])
    def test_14_release_abs_path_scrub(self):
        b=open_package.safe_text(b'path="C:\\Users\\example\\repo\\f.py"')
        self.assertNotIn(b'C:\\Users',b)
    def test_15_release_secret_gate(self):
        with self.assertRaises(core.Blocked):open_package.safe_text(b'API_KEY=' + b'abcdefghijklmnopqrstuvwxyz0123')
    def test_16_release_forbidden(self):
        self.assertIn('.parquet',open_package.FORBIDDEN)
        self.assertIn('.npz',open_package.FORBIDDEN)
    def test_17_no_plain_pid_data_file(self):
        self.assertNotIn('.csv',open_package.ALLOWED)
    def test_18_ci_needs_2000_draws(self):
        with self.assertRaises(core.Blocked):core.c2_from_draws(1,[1.,2.],41,'TEST','X')
    def test_19_nan_bootstrap(self):
        d=np.zeros(2000);d[-1]=float('nan')
        with self.assertRaises(core.Blocked):core.c2_from_draws(1,d,41,'TEST','X')
    def test_20_time_is_strict(self):
        mo=np.array([[0,1,2,3],[1,1,2,3],[2,1,2,3]])
        hr=np.array([[0,60],[1,60],[2,60]])
        with self.assertRaises(core.Blocked):walch_adapter.adapt_motion_hr(mo,hr,10,0,3)
    def test_21_open_science_package_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            proj=pathlib.Path(tmp)/'p'
            for sub in ('src','tests','configs','plan','logs'):(proj/sub).mkdir(parents=True)
            for i in range(4):
                (proj/'src'/f'm{i}.py').write_text('x=1\n',encoding='utf8')
                (proj/'tests'/f't{i}.py').write_text('assert True\n',encoding='utf8')
            (proj/'configs'/'test.json').write_text('{}\n',encoding='utf8')
            (proj/'plan'/'PROTOCOL_A02_v1.3.md').write_text('p\n',encoding='utf8')
            package=proj/'release/A02_open_package'
            r1=open_package.create(proj,package,'test_digest')
            r2=open_package.create(proj,package,'test_digest')
            self.assertEqual(r1['files'],r2['files'])
            self.assertTrue((package/'LICENSE_TBD').exists())
            self.assertIn('NOT PUBLISHED',(package/'README_START_HERE.md').read_text(encoding='utf8'))
    def test_22_open_science_omit_binary(self):
        self.assertIn('.pkl',open_package.FORBIDDEN)
        self.assertIn('.mat',open_package.FORBIDDEN)
    def test_23_c2_two_side_boundaries(self):
        arr=np.full(2000,14.999)
        r=core.c2_from_draws(14.999,arr,41,'TEST','X')
        self.assertEqual(r['ci95_vs_15min'],'COMPLETELY_BELOW')
        self.assertEqual(r['p_bootstrap_one_sided_H0_delta_ge_15'],0.)
    def test_24_c2_95one_sided_different(self):
        arr=np.linspace(-10,30,2000)
        r=core.c2_from_draws(10,arr,41,'TEST','X')
        self.assertLess(r['one_sided_upper95_min'],r['ci95_high'])
    def test_25_adapter_no_label_anchor(self):
        data=walch_adapter.adapt_labels(np.array([10,40]),np.array([1,0]),watch_t0=0.)
        self.assertEqual(data[:,0].tolist(),[10,40])

if __name__=='__main__':unittest.main(verbosity=2)
