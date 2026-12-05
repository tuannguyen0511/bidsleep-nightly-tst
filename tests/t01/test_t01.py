import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
import zipfile

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
import numpy as np
from t01_audit import pipeline as p

class T01UnitTests(unittest.TestCase):
    def test_coded_label_maps_are_dataset_specific(self):
        self.assertEqual(p.code_map('4','bidsleep'), 'Sleep(REM)')
        self.assertEqual(p.code_map('4','sleepaccel'), 'OutOfRange')
        self.assertEqual(p.code_map('5','sleepaccel'), 'Sleep(REM)')
        self.assertEqual(p.code_map('5','bidsleep'), 'Unknown')
        self.assertEqual(p.code_map('NaN','bidsleep'), 'SignalLoss')

    def test_validity_boundary_exactly_four_hours(self):
        n=480
        start=1700000000
        t=start+np.arange(n*3)*10+1
        inf={'first':float(t.min()),'last':float(start+EPOCH*n+1) if (EPOCH:=30) else None}
        result=p.epoch_metrics(np.zeros(n,dtype=int),start,t,t,inf,inf)
        # Last complete epoch omitted because valid sensor timestamps do not extend past it.
        self.assertEqual(result['epochs'], 479)
        self.assertEqual(p.decide_valid(result),'NO')
        n=600
        t=start+np.arange(n*3+1)*10+1
        inf={'first':float(start),'last':float(start+n*30+30)}
        result=p.epoch_metrics(np.zeros(n,dtype=int),start,t,t,inf,inf)
        self.assertEqual(result['epochs'], n)
        self.assertEqual(p.decide_valid(result),'YES')

    def test_timezone_numeric_and_missing(self):
        self.assertEqual(p.recstart_to_utc(None,np.array([]),np.array([]))[1],'UNRESOLVED_RECSTART')
        self.assertEqual(p.recstart_to_utc(np.array([[1700000000.0]]),np.array([]),np.array([]))[1],'UTC_NUMERIC_UNIX')
        self.assertEqual(p.recstart_to_utc(np.array(['2021-12-02 23:11:25']),np.array([]),np.array([]))[1],'ET_RESOLVED')

    def test_zip_path_security(self):
        for name in ('../evil','C:/evil','/absolute','x/../../escape','CON.txt','a\\..\\b'):
            with self.assertRaises(p.TaskFailed, msg=name): p.safe_rel(name)

    def test_integrity_tiny_fixture_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d)
            root=home/'raw'/'BIDSleep_v1.0.1';root.mkdir(parents=True)
            data=b'123\n';key='Bidslab00/1/hr.csv'
            checksum=hashlib.sha256(data).hexdigest()
            (root/'SHA256SUMS.txt').write_text(f'{checksum}  {key}\n')
            z=root/'small.zip'
            with zipfile.ZipFile(z,'w') as f:f.writestr('bidsleep-dataset-1.0.1/'+key,data)
            specs={'BIDSleep_v1.0.1':dict(zip='small.zip',bytes=z.stat().st_size,url='test://')}
            result=p.integrity(home,home/'checksums',specs)
            self.assertEqual(result['BIDSleep_v1.0.1']['new'],1)
            result2=p.integrity(home,home/'checksums',specs)
            self.assertEqual(result2['BIDSleep_v1.0.1']['reused'],1)
            self.assertTrue((home/'checksums'/'BIDSleep_v1.0.1.sha256').is_file())
            dest=root/'extracted'/key
            dest.write_bytes(b'wrong')
            with self.assertRaises(p.TaskFailed):p.integrity(home,home/'checksums',specs)

    def test_hash_mismatch_fails_before_extract_commit(self):
        with tempfile.TemporaryDirectory() as d:
            home=Path(d);root=home/'raw'/'BIDSleep_v1.0.1';root.mkdir(parents=True)
            key='Bidslab00/1/hr.csv'
            (root/'SHA256SUMS.txt').write_text(f'{"0"*64}  {key}\n')
            z=root/'small.zip'
            with zipfile.ZipFile(z,'w') as f:f.writestr(key,'different')
            specs={'BIDSleep_v1.0.1':dict(zip='small.zip',bytes=z.stat().st_size,url='test://')}
            with self.assertRaises(p.TaskFailed):p.integrity(home,home/'checksums',specs)
            self.assertFalse((root/'extracted'/key).exists())

    def test_missing_zip_blocks_not_fails(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(p.TaskBlocked,'MISSING_ZIP'):
                p.integrity(Path(d),Path(d)/'checksums')

    def test_aggregate_exclusion_reasons_nonexclusive(self):
        m={'epochs':500,'valid_pct':40.,'both_pct':30.,'reference_hours':3.0}
        r={'participant_id':'Bidslab01','night_index':1,'night_order_status':'CHRONOLOGICAL_UTC',
           'valid_expert':'NO','valid_dreem':'NO',
           '_metrics':{'expert_label':m,'dreem_label':m}}
        hist,reasons,overview=p.validity_reports([r])
        names=[x['reason'] for x in reasons]
        self.assertIn('REFERENCE_LT4H',names)
        self.assertIn('VALID_LABEL_LT80PCT',names)
        self.assertIn('SENSOR_BOTH_LT80PCT',names)
        self.assertEqual(overview['expert_label']['people_ge4_confirmed'],0)

    def test_blinding_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            folder=Path(d)
            for name in ('night_manifest_bidsleep.csv','validity_summary.csv','exclusion_reasons.csv',
                         'label_mapping_bidsleep.csv','label_mapping_sleepaccel.csv','schema_inventory.md','sleepaccel_inventory.csv'):
                (folder/name).write_text('safe\n')
            (folder/'schema_inventory.md').write_text('FORBIDDEN: WASO')
            with self.assertRaisesRegex(p.TaskFailed,'T6_'):p.verify_output_paths(folder)

if __name__=='__main__':unittest.main()

class T01SyntheticIntegration(unittest.TestCase):
    def test_two_dataset_blinded_audit_and_hash_rerun(self):
        import datetime as dt
        from zoneinfo import ZoneInfo
        from scipy.io import savemat
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            base=root/'raw/BIDSleep_v1.0.1/extracted'
            start=dt.datetime(2021,12,2,23,0,0,tzinfo=ZoneInfo('America/New_York')).timestamp()
            # Intentionally create source folder indices not equal to chronological order.
            for dirname,offset in [('2',0),('1',86400)]:
                folder=base/'Bidslab00'/dirname;folder.mkdir(parents=True)
                t=start+offset+np.arange(-60,5*3600+60,10,dtype=np.float64)
                np.savetxt(folder/'hr.csv',np.column_stack([t,np.full(t.shape,70)]),delimiter=',')
                a=start+offset+np.arange(-60,5*3600+60,5,dtype=np.float64)
                np.savetxt(folder/'motion.csv',np.column_stack([a,np.zeros((len(a),3))]),delimiter=',')
                local=(dt.datetime.fromtimestamp(start+offset,ZoneInfo('America/New_York'))
                       .strftime('%Y-%m-%d %H:%M:%S'))
                savemat(folder/'labels.mat',{'recStart':np.array([local]),
                        'expert_label':np.ones((1,600),dtype=np.int16),
                        'dreem_label':np.ones((1,600),dtype=np.int16)})
            sa=root/'raw/Sleep-Accel_v1.0.0/extracted'
            for sub in ['heart_rate','motion','labels']:(sa/sub).mkdir(parents=True)
            t=np.arange(-30,1830,10)
            np.savetxt(sa/'heart_rate'/'123_heartrate.txt',np.column_stack([t,np.ones(len(t))*60]),delimiter=',')
            np.savetxt(sa/'motion'/'123_acceleration.txt',np.column_stack([t,np.zeros((len(t),3))]))
            t=np.arange(0,1800,30)
            np.savetxt(sa/'labels'/'123_labeled_sleep.txt',np.column_stack([t,np.ones(len(t))*5]))
            out=root/'out'
            summary=p.audit(root,out)
            self.assertEqual(summary['bidsleep_nights'],2)
            self.assertEqual(summary['sleepaccel_nights'],1)
            with (out/'night_manifest_bidsleep.csv').open(newline='') as f:
                import csv
                rows=list(csv.DictReader(f))
            self.assertEqual({r['source_night_folder']:r['night_index'] for r in rows}, {'2':'1','1':'2'})
            self.assertTrue(all(r['valid_expert']=='YES' for r in rows))
            a=p.verify_output_paths(out)
            self.assertEqual(a,p.deterministic_rerun(root,out))
            self.assertEqual(len(a),7)
            text=(out/'label_mapping_sleepaccel.csv').read_text()
            self.assertIn('5,Sleep(REM)',text)
