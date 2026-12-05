import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from scipy.io import savemat

from src.t02_pipeline.stage1 import (
    Blocked, Failed, PROTOCOL_HASH, BANNED, aggregate_hr,
    aggregate_accel, map_labels, safe_rel, checksum_table,
    check_protocol, prepare_night, hdcza_report, locked_snapshot,
)


class T02PreWindowTests(unittest.TestCase):
    def test_t9_missing_protocol_is_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(Blocked):
                check_protocol(Path(d))

    def test_t1_wrong_protocol_hash_is_blocked(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'plan').mkdir()
            (p/'plan'/'PROTOCOL_A02_v1.3.md').write_text('wrong')
            with self.assertRaisesRegex(Blocked,'PROTOCOL_SHA256_MISMATCH'):
                check_protocol(p)

    def test_reject_path_traversal(self):
        for p in ('../hello','/a','C:/path','x//y','x/./y'):
            with self.subTest(p=p),self.assertRaises(Failed):safe_rel(p)

    def test_t2_checksum_registry_parse(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'SHA256SUMS.txt'
            p.write_text('a'*64+'  Bidslab00/1/hr.csv\n')
            obj=checksum_table(p)
            self.assertEqual(obj['Bidslab00/1/hr.csv'],'a'*64)

    def test_label_mapping_preserves_mask(self):
        m={('expert_label','0'):'Wake',('expert_label','1'):'Sleep(N1)',
           ('expert_label','5'):'Unknown',('expert_label','-1'):'SignalLoss'}
        np.testing.assert_array_equal(map_labels(np.array([0,1,5,-1]),m,'expert_label'),[0,1,-1,-1])

    def test_epoch_alignment_counts(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            (p/'hr.csv').write_text('1000,55\n1010,56\n1030,59\n')
            (p/'motion.csv').write_text('1000,0,0,1\n1015,0,0,1\n1040,0,1,0\n')
            hc,hm,mad=aggregate_hr(p/'hr.csv',1000.,2)
            ac,xyz,mean,sd=aggregate_accel(p/'motion.csv',1000.,2)
            np.testing.assert_array_equal(hc,[2,1])
            np.testing.assert_array_equal(ac,[2,1])
            self.assertAlmostEqual(hm[0],55.5)
            self.assertAlmostEqual(mean[1],1.)

    def test_t7_cache_reuse_with_integrity(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)
            raw=p/'Bidslab01'/'1';raw.mkdir(parents=True)
            (raw/'hr.csv').write_text('1000,60\n1010,65\n1040,62\n')
            (raw/'motion.csv').write_text('1000,0,0,1\n1030,0,0,1\n')
            savemat(raw/'labels.mat',dict(recStart=np.array(['1970-01-01']),
                expert_label=np.array([0,1]),dreem_label=np.array([0,1])))
            files={}
            for name in ('hr.csv','motion.csv','labels.mat'):
                f=raw/name
                files[f'Bidslab01/1/{name}']=(f,hashlib.sha256(f.read_bytes()).hexdigest())
            r={'participant_id':'Bidslab01','night_index':'1','source_night_folder':'1',
               'labels_start_utc':'1970-01-01T00:16:40.000000Z'}
            m={(source,str(i)):('Wake' if i==0 else 'Sleep(N1)')
               for source in ('expert_label','dreem_label') for i in (0,1)}
            a=prepare_night(r,files,m,p/'cache')
            b=prepare_night(r,files,m,p/'cache')
            self.assertFalse(a[3]);self.assertTrue(b[3])
            self.assertEqual(a[2],b[2]);self.assertEqual(a[0],b[0])
            with np.load(a[1],allow_pickle=False) as data:
                np.testing.assert_array_equal(data['expert_label'],[0,1])
                np.testing.assert_array_equal(data['dreem_label'],[0,1])

    def test_hdcza_gate_doc_and_blinding(self):
        with tempfile.TemporaryDirectory() as d:
            target=hdcza_report(Path(d))
            content=target.read_text()
            self.assertIn('DIFFERENT_BOUNDARY',content)
            self.assertFalse(BANNED.search(content))

    def test_locked_snapshot_does_not_modify_sources(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'plan').mkdir();(p/'plan'/'x').write_text('frozen')
            shared=p/'shared';shared.mkdir()
            before=locked_snapshot(p,shared)
            self.assertEqual(before,locked_snapshot(p,shared))

    def test_no_scientific_model_or_sealed_artifact(self):
        src=Path(__file__).resolve().parents[2]/'src'/'t02_pipeline'/'stage1.py'
        text=src.read_text()
        self.assertNotIn('LogisticRegression(',text)
        self.assertNotIn('pred_model_',text)

if __name__=='__main__':unittest.main()

class T02SyntheticFullEpochIntegration(unittest.TestCase):
    def test_p1_253_nights_47_participants_rerun(self):
        import csv
        import contextlib
        import io
        from unittest import mock
        from src.t02_pipeline.stage1 import stage1, sha256
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);project=root/'A02';shared=root/'Shared_Data'
            (project/'outputs'/'T01').mkdir(parents=True)
            (project/'plan').mkdir()
            raw=shared/'raw'/'BIDSleep_v1.0.1'
            extracted=raw/'extracted';extracted.mkdir(parents=True)
            manifest=[];checks=[]
            for i in range(253):
                pid=f'Bidslab{i%47:02d}';night=str(i//47+1)
                rdir=extracted/pid/night;rdir.mkdir(parents=True)
                t=1000+i*100
                (rdir/'hr.csv').write_text(f'{t},60\n{t+32},63\n',encoding='utf-8')
                (rdir/'motion.csv').write_text(f'{t},0,0,1\n{t+32},0,0,1\n',encoding='utf-8')
                savemat(rdir/'labels.mat',dict(recStart=np.array(['1970-01-01']),
                    expert_label=np.array([0,1]),dreem_label=np.array([0,1])))
                for f in rdir.iterdir():
                    rel=f.relative_to(extracted).as_posix()
                    checks.append(f'{sha256(f)}  {rel}')
                from datetime import datetime, timezone
                stamp=datetime.fromtimestamp(t,timezone.utc).strftime('%Y-%m-%dT%H:%M:%S.%fZ')
                manifest.append(dict(participant_id=pid,night_index=int(night),
                    source_night_folder=night,labels_start_utc=stamp,
                    valid_expert='YES',valid_dreem='YES',night_order_status='CHRONOLOGICAL_UTC'))
            (raw/'SHA256SUMS.txt').write_text('\n'.join(sorted(checks))+'\n')
            p=project/'outputs'/'T01'/'night_manifest_bidsleep.csv'
            with p.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=list(manifest[0]));w.writeheader();w.writerows(manifest)
            mp=project/'outputs'/'T01'/'label_mapping_bidsleep.csv'
            with mp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['label_source','raw_code','mapped_category','n_epochs']);w.writeheader()
                for source in ('expert_label','dreem_label'):
                    for c,cat in [('0','Wake'),('1','Sleep(N1)')]:
                        w.writerow(dict(label_source=source,raw_code=c,mapped_category=cat,n_epochs=253))
            (project/'outputs'/'T01'/'label_mapping_sleepaccel.csv').write_text('label_source,raw_code,mapped_category,n_epochs\n')
            with mock.patch('src.t02_pipeline.stage1.check_environment'),mock.patch('src.t02_pipeline.stage1.check_protocol',return_value='fixture'):
                with contextlib.redirect_stdout(io.StringIO()):
                    first=stage1(project,shared)
                    second=stage1(project,shared)
            self.assertEqual(first,second)
            with (project/'outputs'/'T02'/'epoch_build_manifest.csv').open(newline='') as f:
                rows=list(csv.DictReader(f))
            self.assertEqual(len(rows),253)
            self.assertEqual(len({r['participant_id'] for r in rows}),47)
            self.assertEqual(len(list((project/'outputs'/'T02'/'cache').glob('*.npz'))),253)
