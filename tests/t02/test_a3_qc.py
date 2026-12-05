"""A3 QC geometry and launcher regression tests; synthetic, label-blind."""
from __future__ import annotations
import csv
import hashlib
import json
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.t02_pipeline import qc_v2
from src.t02_pipeline import stage1 as s1
from src.t02_pipeline.hdcza import raw_xyz_to_5s, classify_window


class A3QCReportTests(unittest.TestCase):
    def row(self,pid='P0',night=1,**extra):
        r=dict(participant_id=pid,night_index=night,valid_expert='YES',valid_dreem='YES',
               real_valid_hours=8.,real_first_utc='2026-11-20T00:00:00.000000Z',
               real_last_utc='2026-11-20T08:00:00.000000Z',window_hours=7.9,
               window_coverage=0.9875,near_full=1,start_at_data_edge=1,
               end_at_data_edge=1,threshold_raw=0.01,threshold_used=0.13,
               threshold_flag='THRESHOLD_CLAMPED_LOW',no_window=0,window_overlap=0,
               invalid_gap_gt_5min_count=0,invalid_gap_gt_5min_hours=0.)
        r.update(extra)
        return r

    def test_Q1_exact_five_minute_gap_not_excluded(self):
        mask=np.ones(180,dtype=bool)
        mask[20:80]=False  # 60 * 5 = 300 s, not strictly greater
        ans=qc_v2.support_duration(mask)
        self.assertEqual(ans['invalid_gap_gt_5min_count'],0)
        self.assertAlmostEqual(ans['real_valid_hours'],180*5/3600)

    def test_Q2_over_five_minute_gap_is_excluded(self):
        mask=np.ones(180,dtype=bool)
        mask[20:81]=False  # 61 * 5 s is strictly greater
        ans=qc_v2.support_duration(mask)
        self.assertEqual(ans['invalid_gap_gt_5min_count'],1)
        self.assertAlmostEqual(ans['real_valid_hours'],119*5/3600)

    def test_Q3_true_support_not_sixteen_hour_search(self):
        mask=np.zeros(11520,dtype=bool)
        mask[50:50+8*720]=True
        ans=qc_v2.support_duration(mask)
        self.assertEqual(ans['real_valid_hours'],8.)
        self.assertEqual(ans['first_bin'],50)
        self.assertEqual(ans['last_bin'],50+8*720-1)

    def test_Q4_edges_and_near_full_geometry(self):
        base=self.row()
        base.update(window_start_utc='2026-11-20T00:01:00.000000Z',
                    window_end_utc='2026-11-20T07:55:00.000000Z',window_hours=7.9)
        real=dict(real_valid_hours=8.,invalid_gap_gt_5min_count=0,
                  invalid_gap_gt_5min_hours=0.)
        obj=qc_v2.qc_record(base,real,s1.parse_time("2026-11-20T00:00:00Z"),s1.parse_time("2026-11-20T08:00:00Z"),.04,.13)
        self.assertTrue(obj['near_full'])
        self.assertEqual(obj['start_at_data_edge'],1)
        self.assertEqual(obj['end_at_data_edge'],1)
        self.assertAlmostEqual(obj['window_coverage'],.9875)
        self.assertEqual(obj['threshold_raw'],.04)
        self.assertEqual(obj['threshold_used'],.13)

    def test_Q5_high_clamp_and_near_full_are_report_only(self):
        rows=[self.row(str(i),k,threshold_flag='THRESHOLD_CLAMPED_HIGH',
                       threshold_raw=.8,threshold_used=.50)
              for i in range(25) for k in range(4)]
        stats,issues,main4,main5=qc_v2.aggregate(rows)
        self.assertEqual(issues,[])
        self.assertEqual(stats['near_full_eligible'],100)
        self.assertEqual(stats['clamped_high_eligible'],100)
        self.assertEqual(len(main4),25)
        self.assertEqual(len(main5),0)
        self.assertEqual(stats['threshold_raw_percentiles_eligible']['p50'],.8)

    def test_Q6_cohort_counts_exact_four_and_five(self):
        rows=[self.row(str(i),k) for i in range(26) for k in range(4+(i%2))]
        stats,issues,main4,main5=qc_v2.aggregate(rows)
        self.assertEqual(issues,[])
        self.assertEqual(len(main4),26)
        self.assertEqual(len(main5),13)
        self.assertEqual(stats['cohort_ge5_participants'],13)

    def test_Q7_cohort_below_twentyfive_is_gate(self):
        rows=[self.row(str(i),k) for i in range(24) for k in range(4)]
        _,issues,_,_=qc_v2.aggregate(rows)
        self.assertIn('MAIN_COHORT_GE4_BELOW_25',issues)

    def test_Q8_real_valid_lt_three_hours_gate(self):
        rows=[self.row(str(i),k) for i in range(25) for k in range(4)]
        for row in rows[:11]:row['real_valid_hours']=2.9
        _,issues,_,_=qc_v2.aggregate(rows)
        self.assertIn('REAL_VALID_LT3H_RATE_EXCEEDS_10_PERCENT',issues)

    def test_Q9_no_window_overlap_combined_gate(self):
        rows=[self.row(str(i),k) for i in range(25) for k in range(4)]
        for row in rows[:11]:row['window_overlap']=1
        _,issues,_,_=qc_v2.aggregate(rows)
        self.assertIn('WINDOW_FLAG_RATE_EXCEEDS_10_PERCENT',issues)

    def test_Q10_cannot_hide_recalculated_boundary_difference(self):
        old=self.row()
        old.update(no_window='0',window_start_utc='2026-11-20T00:00:00.000000Z',
                   window_end_utc='2026-11-20T00:31:00.000000Z',threshold_flag='NONE')
        t0=s1.parse_time(old['window_start_utc'])
        w=dict(no_window=False,clamp='NONE',start_bin=0,end_bin=372)
        self.assertTrue(qc_v2.verify_unchanged_window(old,w,t0))
        w['end_bin']=373
        with self.assertRaises(s1.Blocked):qc_v2.verify_unchanged_window(old,w,t0)

    def test_Q11_nonnumeric_rows_ignored_and_time_order_independent(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'motion.csv'
            p.write_text('not,a,measurement,here\n1002,0,0,1\n1000,0,0,1\n1001,0,0,1\n')
            self.assertEqual(qc_v2.raw_first_last_valid(p,999.,1005.),(1000.,1002.))

    def test_Q12_source_window_file_is_not_rewritten(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'windows_bidsleep.csv'
            header=['participant_id','night_index','valid_expert','valid_dreem',
                    'window_start_utc','window_end_utc','window_hours','search_start_utc',
                    'search_end_utc','no_window','window_overlap','threshold_flag',
                    'sensitivity_start_utc','sensitivity_end_utc']
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=header);w.writeheader();w.writerow({
                    'participant_id':'P0','night_index':'1','valid_expert':'YES',
                    'valid_dreem':'YES','window_start_utc':'','window_end_utc':'',
                    'window_hours':'','search_start_utc':'','search_end_utc':'',
                    'no_window':'1','window_overlap':'0','threshold_flag':'NONE',
                    'sensitivity_start_utc':'','sensitivity_end_utc':''})
            digest=hashlib.sha256(p.read_bytes()).hexdigest()
            rows,newsha=qc_v2.load_windows(p,expected_count=1,require_director_hash=False)
            self.assertEqual(len(rows),1)
            self.assertEqual(newsha,digest)
            self.assertEqual(hashlib.sha256(p.read_bytes()).hexdigest(),digest)

    def test_Q13_percentile_denominator_omits_no_window_coverage(self):
        rows=[self.row(str(i),k) for i in range(25) for k in range(4)]
        rows[0]['window_coverage']='';rows[0]['near_full']=0;rows[0]['no_window']=1
        res,issues,_,_=qc_v2.aggregate(rows)
        self.assertEqual(res['window_coverage_percentiles_eligible']['n'],99)
        self.assertEqual(res['eligible_nights'],100)

    def test_Q14_windows_not_regenerated_in_A3_runner(self):
        from src.t02_pipeline import runner_a1
        source=Path(runner_a1.__file__).read_text(encoding='utf8')
        fn=source[source.index('def run('):source.index('\ndef main():')]
        self.assertIn('qc_v2.load_windows',fn)
        self.assertNotIn('make_windows(',fn)

    def test_Q15_no_unapproved_model_defaults(self):
        from src.t02_pipeline.runner_a1 import protocol_locked_model_config
        config={'folds':{'seed':None,'inner':None},'models':{
            'feature_window_epochs':None,'regularization_C':None,
            'probability_thresholds':None,'smoothing_epochs':None,
            'b0_activity_threshold_quantiles':None}}
        with self.assertRaises(s1.Blocked):protocol_locked_model_config(Path('.'),config)

    def test_Q17_qc_reuses_checkpoint_and_preserves_windows(self):
        import datetime as dt
        from src.t02_pipeline.hdcza import classify_window, raw_xyz_to_5s
        with tempfile.TemporaryDirectory() as d:
            home=Path(d);project=home/'A02';shared=home/'Shared_Data'
            data=shared/'raw/BIDSleep_v1.0.1/extracted/Bidslab00/1/motion.csv'
            data.parent.mkdir(parents=True)
            t0=1700000000.0
            samples=np.column_stack([t0+5*np.arange(3000,dtype=float),
                np.zeros(3000),np.zeros(3000),np.ones(3000)])
            np.savetxt(data,samples,delimiter=',',fmt='%.6f')
            angle,mask=raw_xyz_to_5s(data,t0,t0+57600)
            classification=classify_window(angle,mask,'Bidslab00',1)
            self.assertFalse(classification['no_window'])
            def iso(t):
                return dt.datetime.fromtimestamp(t,dt.timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
            original=dict(participant_id='Bidslab00',night_index='1',
                valid_expert='YES',valid_dreem='YES',
                window_start_utc=iso(t0+5*classification['start_bin']),
                window_end_utc=iso(t0+5*classification['end_bin']),
                window_hours=round((classification['end_bin']-classification['start_bin'])*5/3600,6),
                search_start_utc=iso(t0),search_end_utc=iso(t0+57600),
                no_window='0',window_overlap='0',threshold_flag=classification['clamp'],
                sensitivity_start_utc='',sensitivity_end_utc='')
            out=project/'outputs/T02';out.mkdir(parents=True)
            old=out/'windows_bidsleep.csv'
            s1.write_csv(old,list(original),[original])
            oldhash=s1.sha256(old)
            st=data.stat();digest=s1.sha256(data)
            s1.atomic_write(out/'p0_verified_sources_a1.json',json.dumps({'Bidslab00/1/motion.csv':
                {'size':st.st_size,'mtime_ns':st.st_mtime_ns,'sha256':digest}}))
            names=[dict(participant_id='Bidslab00',night_index='1',source_night_folder='1')]
            one,p,reused=qc_v2.collect(project,shared,[original],oldhash,names)
            filehash=s1.sha256(p)
            two,p,reused2=qc_v2.collect(project,shared,[original],oldhash,names)
            self.assertEqual(one,two)
            self.assertEqual(reused2,1)
            self.assertEqual(s1.sha256(p),filehash)
            self.assertEqual(s1.sha256(old),oldhash)
            self.assertAlmostEqual(float(one[0]['real_valid_hours']),3000*5/3600,places=4)

    def test_Q16_threshold_clamp_does_not_change_hdcza(self):
        from src.t02_pipeline.hdcza import clamp_threshold
        self.assertEqual(clamp_threshold(.05),(.13,'THRESHOLD_CLAMPED_LOW'))
        self.assertEqual(clamp_threshold(.80),(.50,'THRESHOLD_CLAMPED_HIGH'))
        self.assertEqual(clamp_threshold(.30),(.30,'NONE'))

if __name__=='__main__':unittest.main()
