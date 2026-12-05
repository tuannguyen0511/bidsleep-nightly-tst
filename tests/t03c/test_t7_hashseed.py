"""T03-C-A1 deterministic S4, byte T7, explicit archive safety (synthetic fixtures)."""
import csv,hashlib,io,os,pathlib,subprocess,sys,tempfile,unittest
import numpy as np
from src.t03c import a1_migrate,a1_runner,baseline_det,core

class A1Tests(unittest.TestCase):
    def test_01_exact_hashseed_independence_s4(self):
        script=r'''
import hashlib,json
from src.t03c.baseline_det import baseline_nights
nights=[]
for k in range(12):
 pid=f'P{k:02d}'
 for n in range(4):
  nights.append(dict(participant_id=pid,night_index=n,TST_EEG_min=(10000. if k%3==0 else .000013)*(n+1)+k,
                     TST_watch_min=100.,window_length_min=250.,SE_watch=.2))
fold={f'P{k:02d}':k%5 for k in range(12)}
rows=baseline_nights(nights,fold)
blob=json.dumps(rows,sort_keys=True,separators=(',',':')).encode('utf8')
print(hashlib.sha256(blob).hexdigest())
'''
        hashes=[]
        for seed in ('1','12345'):
            env=os.environ.copy();env['PYTHONHASHSEED']=seed
            p=subprocess.run([sys.executable,'-c',script],env=env,capture_output=True,text=True)
            self.assertEqual(p.returncode,0,p.stderr)
            hashes.append(p.stdout.strip())
        self.assertEqual(hashes[0],hashes[1])
    def test_02_s4_logic_preserved(self):
        nights=[dict(participant_id=f'p{k}',night_index=n,TST_EEG_min=k+n+15.,
                     TST_watch_min=0.,window_length_min=600.,SE_watch=0.)
                for k in range(10) for n in range(4)]
        folds={f'p{k}':k%5 for k in range(10)}
        res=baseline_det.baseline_nights(nights,folds)
        self.assertEqual(len(res),len(nights))
        self.assertEqual({r['model'] for r in res},{'WINDOW_BASELINE'})
        for r in res:
            self.assertAlmostEqual(r['error_min'],r['TST_watch_min']-r['TST_EEG_min'])
    def test_03_migration_requires_approval(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(core.Blocked):a1_migrate.migrate(pathlib.Path(d),'v1','NOT_APPROVED')
    def test_04_archive_migration_and_resume(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)
            for sub in ('outputs/T03C/cache','figures/T03C','release/A02_open_package','reports'):
                (root/sub).mkdir(parents=True)
            eq=b'cohort,DELTA3_min\nS4,-4.5\n'
            (root/'outputs/T03C/equivalence.csv').write_bytes(eq)
            (root/'outputs/T03C/cache/a.json').write_text('{}\n')
            (root/'figures/T03C/F.png').write_bytes(b'fakepng')
            (root/'release/A02_open_package/README.md').write_text('open package v1')
            (root/'reports/NCHU_5090_A02-T03C_EXECUTOR_REPORT.md').write_text('v1 report')
            expected=hashlib.sha256(eq).hexdigest()
            old=a1_migrate.V1_EQ_SHA
            try:
                a1_migrate.V1_EQ_SHA=expected
                r=a1_migrate.migrate(root,'v1','T03-C-A1')
                self.assertEqual(r['files'],5)
                self.assertFalse((root/'outputs/T03C/equivalence.csv').exists())
                self.assertEqual((r['archive']/'outputs/T03C/equivalence.csv').read_bytes(),eq)
                again=a1_migrate.migrate(root,'v1','T03-C-A1')
                self.assertEqual(r['sha256'],again['sha256'])
            finally:
                a1_migrate.V1_EQ_SHA=old
    def test_05_t7_identical_full_files(self):
        with tempfile.TemporaryDirectory() as d:
            p=pathlib.Path(d);a=p/'a';b=p/'b'
            for root in (a,b):
                a1_runner.write_once(root/'outputs/T03C/x.csv',b'header\n1\n')
            self.assertEqual(len(a1_runner.identical(a,b)),1)
            (b/'outputs/T03C/x.csv').write_bytes(b'header\n2\n')
            with self.assertRaises(core.Blocked):a1_runner.identical(a,b)
    def test_06_v1_vs_v2_nons4_gate(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d);ar=root/'outputs/T03C/_superseded_v1';st=root/'test'
            (ar/'outputs/T03C').mkdir(parents=True);(st/'outputs/T03C').mkdir(parents=True)
            (root/'outputs/T03').mkdir(parents=True)
            f='cohort,DELTA3_min\nMAIN_41_M2,-7.4\nS4_BASELINE_OUTERTRAIN,-4.5\n'
            (ar/'outputs/T03C/equivalence.csv').write_text(f)
            (st/'outputs/T03C/equivalence.csv').write_text(f.replace('-7.4','-7.3'))
            (root/'outputs/T03/sensitivity.csv').write_text('analysis,endpoint,value_min\nS4_BASELINE_OUTERTRAIN,DELTA3,-4.5\n')
            with self.assertRaises(core.Blocked):a1_runner.check_equivalence(root,ar,st)
    def test_07_new_runner_routes_output_root(self):
        from pathlib import Path
        x=Path(__file__).resolve().parents[2]/'src/t03c/runner.py'
        script=x.read_text(encoding='utf8')
        self.assertIn('baseline_det.baseline_nights(base,folds)',script)
        self.assertIn('destination_root',script)
        self.assertNotIn('b=t03.baseline_nights(base,folds)',script)
    def test_08_open_package_notes_and_no_publication(self):
        from pathlib import Path
        src=(Path(__file__).resolve().parents[2]/'src/t03c/open_package.py').read_text(encoding='utf8')
        self.assertIn('PYTHONHASHSEED=0',src)
        self.assertIn('frozen T03 S4',src)
        self.assertIn('No external publishing or upload',src)
    def test_09_explicit_c1_separate_handoff(self):
        txt=a1_runner.c1_report().decode()
        self.assertIn('rejected that diagnosis',txt)
        self.assertIn('not an Executor environment test',txt)
        self.assertIn('c357a9a26bdb26c3ca0c25fe3df374fdefe92564',txt)
    def test_11_migration_resumes_after_partial_v2_publishing(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d)
            for sub in ('outputs/T03C','figures/T03C','release/A02_open_package','reports'):
                (root/sub).mkdir(parents=True)
            eq=b'cohort,DELTA3_min\nS4,-4.5\n'
            old=a1_migrate.V1_EQ_SHA
            try:
                a1_migrate.V1_EQ_SHA=hashlib.sha256(eq).hexdigest()
                (root/'outputs/T03C/equivalence.csv').write_bytes(eq)
                (root/'figures/T03C/a.txt').write_bytes(b'a')
                (root/'release/A02_open_package/readme.md').write_bytes(b'a')
                a1_migrate.migrate(root,'v1','T03-C-A1')
                # A verified candidate v2 may already exist after a partial transfer.
                candidate=root/'.t03ca1_staging/seed_1/outputs/T03C/equivalence.csv'
                candidate.parent.mkdir(parents=True)
                candidate.write_bytes(b'cohort,DELTA3_min\nS4,-4.500000000000001\n')
                (root/'outputs/T03C/equivalence.csv').write_bytes(candidate.read_bytes())
                a1_migrate.migrate(root,'v1','T03-C-A1')
            finally:a1_migrate.V1_EQ_SHA=old
    def test_12_full_t7_report_self_hash_exclusion_and_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            root=pathlib.Path(d);a=root/'seed1';b=root/'seed12345'
            for stage in (a,b):
                a1_runner.write_once(stage/'outputs/T03C/equivalence.csv',b'x\n1\n')
                a1_runner.write_once(stage/'figures/T03C/fig.png',b'pngfixture')
            result=a1_runner.add_derived(a,b,'a'*64)
            self.assertTrue(all((a/p).is_file() for p in result))
            self.assertTrue(all((b/p).is_file() for p in result))
            report=(a/'outputs/T03C/t7_report.csv').read_text()
            self.assertIn('figures/T03C/fig.png',report)
            self.assertIn('SHARED_ARCHIVE',report)
            self.assertNotIn('T03C/t7_report.csv,',report)
            self.assertEqual(a1_runner.inventory(a),a1_runner.inventory(b))
    def test_10_audit_reports_original_code(self):
        audit=a1_runner.nondeterminism_rows()
        self.assertTrue(any('set train' in x['pattern'] for x in audit))
        self.assertTrue(any('t03b' in x['source'] for x in audit))

if __name__=='__main__':unittest.main(verbosity=2)
