"""P6 A5 isolated tests. No data source, protected project, or sealed file is opened."""
import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.t02_pipeline import p6_a5 as a5
from src.t02_pipeline import stage1 as s1


class TestA5Read(unittest.TestCase):
    def _data(self,motion='-604800 9 9 9\n0 0 0 1\n30 0 0 1\n57600 0 0 1\n57630 9 9 9\n'):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup)
        p=Path(t.name)/'motion.txt';p.write_text(motion)
        return p

    def test_relative_crop_removes_pre_and_post_psg(self):
        out,meta=a5.read_filtered(self._data(),4,r'\s+')
        self.assertEqual(out[:,0].tolist(),[0.,30.,57600.])
        self.assertEqual(meta['out_of_range'],2)

    def test_exact_duplicate_time_keeps_first(self):
        out,meta=a5.read_filtered(self._data('30 1 0 0\n0 0 0 1\n30 0 0 1\n'),4,r'\s+')
        self.assertEqual(meta['reversals'],1)
        self.assertEqual(meta['duplicate_times_dropped'],1)
        self.assertEqual(out[:,0].tolist(),[0.,30.])
        self.assertEqual(out[-1,1],1.)

    def test_nonnumeric_rows_tracked(self):
        out,m=a5.read_filtered(self._data('date x y z\n0 0 0 1\n'),4,r'\s+')
        self.assertEqual(m['nonfinite'],1)
        self.assertEqual(len(out),1)

    def test_hr_csv_and_stable_sort(self):
        p=self._data('30,80\n-300,75\n0,65\n30,81\n')
        a,m=a5.read_filtered(p,2,',')
        self.assertEqual(a[:,1].tolist(),[65,80])
        self.assertEqual(m['duplicate_times_dropped'],1)

    def test_label_mapping_minus_one_and_no_stage_aggregate(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        base=Path(temp.name)
        mapping=base/'map.csv';mapping.write_text('label_source,raw_code,mapped_category,n_epochs\npsg_label,0,Wake,1\npsg_label,1,Sleep(N1),1\n')
        lab=base/'label.txt';lab.write_text('0 0\n30 -1\n60 1\n')
        self.assertEqual(a5.label_end_and_map(lab,mapping),90.)
        lab.write_text('0 -1\n30 1\n60 0\n')
        self.assertEqual(a5.label_end_and_map(lab,mapping),90.)

    def test_label_nonzero_origin_blocks(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        base=Path(temp.name)
        mapping=base/'m.csv';mapping.write_text('label_source,raw_code,mapped_category,n_epochs\npsg_label,0,Wake,1\n')
        lab=base/'l.txt';lab.write_text('30 0\n60 0\n')
        with self.assertRaises(s1.Blocked):a5.label_end_and_map(lab,mapping)

    def test_label_outside_search_blocks(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        base=Path(temp.name)
        mapping=base/'m.csv';mapping.write_text('label_source,raw_code,mapped_category,n_epochs\npsg_label,0,Wake,1\n')
        lab=base/'l.txt';lab.write_text('0 0\n57600 0\n')
        with self.assertRaises(s1.Blocked):a5.label_end_and_map(lab,mapping)


class TestA5Window(unittest.TestCase):
    @staticmethod
    def signals(hours=5., motion_times=None, hr_times=None):
        if motion_times is None:motion_times=np.arange(0,hours*3600,5.)
        if hr_times is None:hr_times=np.arange(0,hours*3600,30.)
        acc=np.column_stack((motion_times,np.zeros(len(motion_times)),
                              np.zeros(len(motion_times)),np.ones(len(motion_times))))
        hr=np.column_stack((hr_times,np.full(len(hr_times),70.)))
        return acc,hr

    def test_epoch_grid_fixed_zero_and_max_1920(self):
        acc,hr=self.signals(hours=1.)
        angle,present=a5.motion_angle_bins(acc)
        t,act,dz,bpm=a5.epoch_signals(acc,hr,angle,present)
        self.assertEqual(len(t),1920)
        self.assertEqual(float(t[0]),0.)
        self.assertEqual(float(t[-1]),57570.)
        self.assertTrue(np.isnan(bpm[-1]))

    def test_e1_real_acceleration_pass(self):
        acc,hr=self.signals()
        qc,packet=a5.extract_session('fixture',acc,hr,18000.)
        self.assertEqual(qc['e1_pass'],1)
        self.assertEqual(qc['excluded'],0)
        self.assertIsNotNone(packet)
        self.assertEqual(qc['threshold_flag'],'THRESHOLD_CLAMPED_LOW')
        self.assertGreater(qc['window_hours'],4.)

    def test_e1_user_accel_fails(self):
        acc,hr=self.signals();acc[:,3]=0.02
        qc,packet=a5.extract_session('fixture',acc,hr,18000.)
        self.assertEqual(qc['e1_pass'],0)
        self.assertIn('E1_FAIL',qc['exclusion_reasons'])
        self.assertIsNone(packet)

    def test_four_hour_boundary(self):
        acc,hr=self.signals(hours=4.)
        qc,_=a5.extract_session('fixture',acc,hr,14400.)
        self.assertNotIn('ACCEL_UNDER_4H',qc['exclusion_reasons'])
        # 1 bin less than four hours.
        acc=acc[:-1]
        qc,_=a5.extract_session('fixture',acc,hr,14400.)
        self.assertIn('ACCEL_UNDER_4H',qc['exclusion_reasons'])

    def test_more_than_five_minute_gap_not_supported(self):
        p=np.zeros(3600,dtype=bool);p[:1000]=True;p[1062:]=True
        h,first,last,gaps=a5.support(p,18000.)
        self.assertEqual(gaps,1)
        self.assertAlmostEqual(h,(3600-62)*5/3600)
        p=np.zeros(3600,dtype=bool);p[:1000]=True;p[1060:]=True
        h,first,last,gaps=a5.support(p,18000.)
        self.assertEqual(gaps,0)

    def test_exact_half_hr_missing_is_permitted(self):
        acc,hr=self.signals()
        hr=hr[::2]
        qc,p=a5.extract_session('fixture',acc,hr,18000.)
        self.assertAlmostEqual(qc['hr_missing_fraction_primary'],.5)
        self.assertEqual(qc['excluded'],0)
        hr=hr[:-1]
        qc,p=a5.extract_session('fixture',acc,hr,18000.)
        self.assertIn('HR_MISSING_OVER_50_PERCENT',qc['exclusion_reasons'])

    def test_window_independent_of_stage_codes(self):
        acc,hr=self.signals()
        qa,pa=a5.extract_session('fixture',acc,hr,18000.)
        qb,pb=a5.extract_session('fixture',acc,hr,18000.)
        self.assertEqual((qa['window_start_s'],qa['window_end_s']),
                         (qb['window_start_s'],qb['window_end_s']))
        self.assertTrue(np.array_equal(pa['primary_X'],pb['primary_X'],equal_nan=True))

    def test_z_sign_and_xy_swap_invariance(self):
        acc,hr=self.signals()
        angle,pres=a5.motion_angle_bins(acc)
        other=acc.copy();other[:,3]*=-1
        angle2,pres2=a5.motion_angle_bins(other)
        from src.t02_pipeline.hdcza import classify_window
        a=classify_window(angle,pres,'fixture',1)
        b=classify_window(angle2,pres2,'fixture',1)
        self.assertEqual((a['start_bin'],a['end_bin']),(b['start_bin'],b['end_bin']))
        swapped=acc.copy();swapped[:,[1,2]]=swapped[:,[2,1]]
        angle3,pres3=a5.motion_angle_bins(swapped)
        self.assertTrue(np.array_equal(angle,angle3,equal_nan=True))


class TestA5Output(unittest.TestCase):
    def test_consistent_csv_rerun_and_conflict(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        file=Path(temp.name)/'qc.csv'
        a=a5.write_consistent(file,['a'],[{'a':2}])
        b=a5.write_consistent(file,['a'],[{'a':2}])
        self.assertEqual(a,b)
        with self.assertRaises(s1.Blocked):
            a5.write_consistent(file,['a'],[{'a':4}])

    def test_no_sealed_parquet_readback(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        root=Path(temp.name);dest=root/'outputs/T02/sealed/pred_M2_sleepaccel_123.parquet'
        dest.parent.mkdir(parents=True)
        dest.write_bytes(b'opaque sealed bytes - must never be parsed')
        side=dest.with_suffix('.parquet.seal.json')
        side.write_text(json.dumps({'input':{'approved':True},'sha256':'known',
                                    'bytes':dest.stat().st_size,'rows':8}))
        digest,rows,reused=a5.seal_packet(root,'123',None,None,{}, {'approved':True})
        self.assertEqual((digest,rows,reused),('known',8,True))

    def test_no_label_in_sealed_schema(self):
        self.assertEqual(a5.SEAL_COLUMNS,['participant_id','night_index','epoch_utc',
                'window_type','p_sleep','pred_sleep','epoch_relative_s'])
        self.assertNotIn('expert_label',a5.SEAL_COLUMNS)
        self.assertNotIn('psg_label',a5.SEAL_COLUMNS)

    def test_blinding_tokens_not_in_report_schema(self):
        self.assertIsNone(a5.BANNED.search(' '.join(a5.QC_COLUMNS)))
        self.assertIsNone(a5.BANNED.search(' '.join(a5.SEAL_COLUMNS)))

    def test_p7_inner_summary_only(self):
        temp=tempfile.TemporaryDirectory();self.addCleanup(temp.cleanup)
        root=Path(temp.name);out=root/'outputs/T02';out.mkdir(parents=True)
        fields=['outer_fold','model','inner_fold','row_kind','accuracy','sensitivity','specificity','macro_f1','f1_sleep','f1_wake','kappa']
        with (out/'model_selection_inner.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=fields);w.writeheader()
            for outer in range(5):
                for model in ('B0','M1','M2'):
                    for k in range(4):
                        w.writerow(dict(outer_fold=outer,model=model,inner_fold=k,
                                        row_kind='VALIDATION',**{x:.5 for x in fields[4:]}))
        h=a5.p7_inner_only(root)
        self.assertEqual(len(a5.csv_read(out/'a5_p7_inner_only.csv')),15)
        self.assertEqual(h,a5.p7_inner_only(root))

if __name__=='__main__':unittest.main()

class TestA5EndToEndSynthetic(unittest.TestCase):
    def test_p6_p7_resumes_seals_without_parquet_read(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as temp:
            project=Path(temp)/'proj';shared=Path(temp)/'shared'
            (project/'outputs/T02').mkdir(parents=True)
            (project/'outputs/T01').mkdir(parents=True)
            shared.mkdir()
            mapping=project/'outputs/T01/label_mapping_sleepaccel.csv'
            mapping.write_text('label_source,raw_code,mapped_category,n_epochs\npsg_label,0,Wake,1\npsg_label,1,Sleep(N1),1\n')
            source=[];shas={}
            for pid,valid in [('111',True),('222',False)]:
                sourcefiles=[]
                for suffix in ('_acceleration.txt','_heartrate.txt','_labeled_sleep.txt'):
                    path=Path(temp)/(pid+suffix);sourcefiles.append(path)
                times=np.arange(0,5*3600,5,dtype=int)
                z=1. if valid else .02
                sourcefiles[0].write_text(''.join(f'{t} 0 0 {z}\n' for t in times))
                sourcefiles[1].write_text(''.join(f'{t},70\n' for t in range(0,18000,30)))
                sourcefiles[2].write_text(''.join(f'{t} {int(t//30)%2}\n' for t in range(0,18000,30)))
                source.append((pid,*sourcefiles))
                for name,p in zip(('motion','hr','labels'),sourcefiles):
                    shas[(pid,name)]=s1.sha256(p)
            sourcefile=project/'outputs/T02/model_selection_inner.csv'
            metrics=['accuracy','sensitivity','specificity','macro_f1','f1_sleep','f1_wake','kappa']
            with sourcefile.open('w',newline='') as f:
                writer=csv.DictWriter(f,fieldnames=['outer_fold','model','inner_fold','row_kind']+metrics)
                writer.writeheader()
                for outer in range(5):
                    for model in ('B0','M1','M2'):
                        for k in range(4):
                            writer.writerow(dict(outer_fold=outer,model=model,inner_fold=k,
                                     row_kind='VALIDATION',**{m:.5 for m in metrics}))
            original_to_parquet=pd.DataFrame.to_parquet
            def dummy_parquet(self,path,**kwargs):
                Path(path).write_bytes(b'non-readable-sealed-fixture')
            def predict(fitted,X):return np.full(len(X),.6)
            dummy_rec=dict(pid='Bidslab00',night_index=1,
                primary_X=np.ones((4,20)),primary_y=np.array([0,1,0,1],dtype=np.int8))
            data_hash={'model_selection_inner':s1.sha256(sourcefile),'p2_windows':'locked'}
            with patch.object(a5.s1,'check_environment'),\
                 patch('importlib.metadata.version',return_value='19.0.1'),\
                 patch.object(a5,'sha_set',return_value=(data_hash,{},{})),\
                 patch.object(a5,'source_paths',return_value=(source,shas)),\
                 patch.object(a5,'load_cached_bidsleep',return_value=([dummy_rec],'cache')) ,\
                 patch.object(a5,'tune_full_bidsleep',return_value=({'C':1.,'threshold':.5,'smoothing':1},.5,True)),\
                 patch.object(a5.mm,'training_xy',return_value=(np.ones((4,20)),np.array([0,1,0,1]))),\
                 patch.object(a5.mm,'fit_lr',return_value=object()),\
                 patch.object(a5.mm,'predict_lr',side_effect=predict),\
                 patch.object(pd.DataFrame,'to_parquet',new=dummy_parquet):
                r1=a5.run(project,shared)
                self.assertEqual((r1['p6_sessions'],r1['p6_excluded'],r1['p6_sealed']),(2,1,1))
                self.assertEqual(len(a5.csv_read(project/'outputs/T02/sleepaccel_qc.csv')),2)
                r2=a5.run(project,shared)
                self.assertEqual(r1['p6_manifest_sha256'],r2['p6_manifest_sha256'])


class TestA5WindowsNewlineRegression(unittest.TestCase):
    """Portable byte-level CSV tests; source files and existing results remain read-only."""

    def test_csv_bytes_are_lf_even_if_text_writer_would_translate(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'a5_p7_inner_only.csv'
            # write_consistent must never call stage1's platform-dependent text writer.
            with patch.object(a5.s1,'atomic_write',side_effect=AssertionError('TEXT_IO_USED')):
                h1=a5.write_consistent(target,['outer_fold','model'],
                                       [{'outer_fold':0,'model':'M2'}])
                h2=a5.write_consistent(target,['outer_fold','model'],
                                       [{'outer_fold':0,'model':'M2'}])
            self.assertEqual(h1,h2)
            self.assertEqual(target.read_bytes(),b'outer_fold,model\n0,M2\n')

    def test_legacy_windows_crlf_output_preserved_unmodified(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'a5_p7_inner_only.csv'
            legacy=b'outer_fold,model\r\n0,M2\r\n'
            target.write_bytes(legacy)
            before=a5.sha(target)
            after=a5.write_consistent(target,['outer_fold','model'],
                                      [{'outer_fold':0,'model':'M2'}])
            self.assertEqual(before,after)
            self.assertEqual(target.read_bytes(),legacy)

    def test_existing_data_conflict_remains_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'a5_p7_inner_only.csv'
            target.write_bytes(b'outer_fold,model\r\n0,M1\r\n')
            with self.assertRaisesRegex(s1.Blocked,'A5_EXISTING_OUTPUT_CONFLICT'):
                a5.write_consistent(target,['outer_fold','model'],
                                    [{'outer_fold':0,'model':'M2'}])

    def test_interrupted_pending_checkpoint_resume(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'a5_p7_inner_only.csv'
            pending=Path(d)/'a5_p7_inner_only.csv.a5_hf1_pending'
            pending.write_bytes(b'outer_fold,model\n0,M2\n')
            a5.write_consistent(target,['outer_fold','model'],
                                [{'outer_fold':0,'model':'M2'}])
            self.assertFalse(pending.exists())
            self.assertEqual(target.read_bytes(),b'outer_fold,model\n0,M2\n')

    def test_mismatched_pending_checkpoint_blocks_without_overwrite(self):
        with tempfile.TemporaryDirectory() as d:
            target=Path(d)/'a5_p7_inner_only.csv'
            pending=Path(d)/'a5_p7_inner_only.csv.a5_hf1_pending'
            old=b'wrong-data\n'
            pending.write_bytes(old)
            with self.assertRaisesRegex(s1.Blocked,'A5_PENDING_OUTPUT_CONFLICT'):
                a5.write_consistent(target,['outer_fold','model'],
                                    [{'outer_fold':0,'model':'M2'}])
            self.assertEqual(pending.read_bytes(),old)
            self.assertFalse(target.exists())
