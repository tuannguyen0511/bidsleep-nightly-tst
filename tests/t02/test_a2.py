"""A2 regression tests. All fixtures synthetic; no reference outcome scoring."""
import tempfile
import unittest
from pathlib import Path
import numpy as np
from src.t02_pipeline import axis_e1
from src.t02_pipeline.hdcza import raw_xyz_to_5s, classify_window
from src.t02_pipeline.runner_a1 import check_axis_evidence,verification_doc

class A2PreWindowTests(unittest.TestCase):
    def test_U9_sign_z_and_swapped_xy_retain_exact_window(self):
        with tempfile.TemporaryDirectory() as d:
            base=Path(d)
            t=1700000000 + np.arange(3000,dtype=float)*5.0
            # Moderate periodic motion for first 35 minutes and last 40 minutes;
            # a continuous stationary middle interval is longer than 30 minutes.
            moving=(np.arange(len(t))<420)|(np.arange(len(t))>=2520)
            x=np.where(moving,.12+.26*np.sin(np.arange(len(t))*.7), .11)
            y=np.where(moving,.16+.24*np.sin(np.arange(len(t))*.5), .13)
            z=np.where(moving,.94+.18*np.sin(np.arange(len(t))*.9), .98)
            signals=[(x,y,z),(x,y,-z),(y,x,z)]
            outputs=[]
            for j,(ax,ay,az) in enumerate(signals):
                p=base/f'transform_{j}.csv'
                data=np.column_stack([t,ax,ay,az])
                np.savetxt(p,data,delimiter=',',fmt='%.10f')
                angle,valid=raw_xyz_to_5s(p,t[0],t[-1]+5)
                outputs.append(classify_window(angle,valid,'Bidslab01',2))
            self.assertFalse(outputs[0]['no_window'])
            self.assertEqual(outputs[0],outputs[1])
            self.assertEqual(outputs[0],outputs[2])

    def test_E1_unit_norm_and_z_dominance(self):
        t=np.arange(30,dtype=float)
        vals=np.column_stack([t,np.zeros(30),np.zeros(30),np.ones(30)])
        summary=axis_e1.gravity_qc_from_array(vals)
        self.assertTrue(summary['e1_night_pass'])
        self.assertEqual(summary['raw_valid_samples'],30)
        self.assertEqual(summary['quiet_5s_bins'],6)
        self.assertEqual(summary['quiet_z_dominant_5s_bins'],6)
        self.assertEqual(summary['quiet_z_dominant_fraction'],1.)
        self.assertEqual([summary[k] for k in ('norm_p5_g','norm_median_g','norm_p95_g')],[1.,1.,1.])

    def test_E1_gravity_removed_signal_fails(self):
        t=np.arange(30,dtype=float)
        a=np.column_stack([t,np.zeros(30),np.zeros(30),np.zeros(30)])
        summary=axis_e1.gravity_qc_from_array(a)
        self.assertFalse(summary['e1_night_pass'])
        self.assertEqual(summary['norm_median_g'],0.)

    def test_E1_nights_95_percent_boundary(self):
        yes={'e1_night_pass':True};no={'e1_night_pass':False}
        self.assertTrue(axis_e1.gate([yes]*19+[no])['pass_gate'])
        self.assertFalse(axis_e1.gate([yes]*18+[no]*2)['pass_gate'])
        self.assertFalse(axis_e1.gate([])['pass_gate'])

    def test_E1_file_schema_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'motion.csv'
            p.write_text('100,0,0,1\n101,xx,0,1\n102,0,0,1\n',encoding='utf8')
            item=axis_e1.gravity_qc_file(p)
            self.assertEqual(item['raw_total_rows'],3)
            self.assertEqual(item['raw_valid_samples'],2)
            self.assertEqual(item['norm_median_g'],1.)

    def test_E1_resume_and_source_integrity_fixture(self):
        import hashlib
        import json
        with tempfile.TemporaryDirectory() as d:
            root=Path(d); project=root/'A02'; shared=root/'Shared_Data'
            motion=shared/'raw'/'BIDSleep_v1.0.1'/'extracted'/'Bidslab01'/'1'/'motion.csv'
            motion.parent.mkdir(parents=True)
            motion.write_text('100,0,0,1\n101,0,0,1\n102,0,0,1\n')
            digest=hashlib.sha256(motion.read_bytes()).hexdigest()
            sums=motion.parents[3]/'SHA256SUMS.txt'
            # motion.parents[3] points to raw/BIDSleep_v1.0.1
            self.assertEqual(sums.parent.name,'BIDSleep_v1.0.1')
            sums.write_text(digest+'  Bidslab01/1/motion.csv\n')
            out=project/'outputs'/'T02';out.mkdir(parents=True)
            st=motion.stat()
            cp={'Bidslab01/1/motion.csv':{'sha256':digest,
                'size':st.st_size,'mtime_ns':st.st_mtime_ns}}
            (out/'p0_verified_sources_a1.json').write_text(json.dumps(cp))
            rows=[dict(participant_id='Bidslab01',night_index='1',source_night_folder='1')]
            first=axis_e1.collect_all(project,shared,rows)
            second=axis_e1.collect_all(project,shared,rows)
            self.assertTrue(first['pass_gate'])
            self.assertEqual(first,second)
            self.assertEqual(hashlib.sha256(motion.read_bytes()).hexdigest(),digest)

    def test_A2_provenance_accepts_manufacturer_and_dataset_xyz_g(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            path=p/'raw'/'BIDSleep_v1.0.1'/'extracted'/'README.md'
            path.parent.mkdir(parents=True)
            path.write_text('Apple Watch dataset. motion.csv: `x`, `y`, `z` in units of gravitational acceleration, g.')
            ok,note,src=check_axis_evidence(p)
            self.assertTrue(ok)
            self.assertEqual(src,path)

    def test_A2_verification_doc_only_marks_complete_after_E1(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            f=verification_doc(p,True,'APPLE_AND_DATASET_XYZ',Path('README.md'))
            self.assertNotIn('P2_AXES_AND_E1_VERIFIED=PASS',f.read_text())
            qc=dict(nights_total=20,nights_pass=19,fraction_pass=.95,pass_gate=True)
            f=verification_doc(p,True,'APPLE_AND_DATASET_XYZ',Path('README.md'),qc)
            self.assertIn('P2_AXES_AND_E1_VERIFIED=PASS',f.read_text())
            self.assertNotIn('DIRECTOR_HANDOFF_REQUIRED',f.read_text())

if __name__=='__main__':unittest.main()
