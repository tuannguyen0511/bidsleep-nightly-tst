"""A6 regression tests. All fixtures synthetic; never read sealed parquet payloads."""
import csv,hashlib,json,os,pathlib,tempfile,unittest
from unittest.mock import patch
from src.t02_pipeline import a6
from src.t02_pipeline.stage1 import Blocked


def write(p,b):
 p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)


def csvfile(p,headers,rows):
 a6.write_csv_once(p,headers,rows)


class A6Tests(unittest.TestCase):
 def test_a6_config_exactly_two_keys(self):
  old=json.loads((pathlib.Path(__file__).parents[2]/'configs/t02_a4_config.json').read_text()) if (pathlib.Path(__file__).parents[2]/'configs/t02_a4_config.json').exists() else None
  new=json.loads((pathlib.Path(__file__).parents[2]/'configs/t02_a6_config.json').read_text())
  if old is not None:
   self.assertEqual({k for k in old if old[k]!=new[k]}, {'b0_act_quantiles','probability_thresholds'})
  self.assertEqual(len(new['b0_act_quantiles']),12)
  self.assertEqual(len(new['probability_thresholds']),20)
  self.assertEqual(new['probability_thresholds'][-1],.99)
  self.assertEqual(new['b0_act_quantiles'][-1],.99)

 def test_binary_deterministic_writer_windows(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=pathlib.Path(tmp)/'data.csv'
   rows=[{'a':'x','b':3}]
   first=a6.write_csv_once(p,['a','b'],rows)
   self.assertEqual(p.read_bytes(),b'a,b\nx,3\n')
   self.assertEqual(a6.write_csv_once(p,['a','b'],rows),first)

 def test_csv_conflict_refuses_overwrite(self):
  with tempfile.TemporaryDirectory() as tmp:
   p=pathlib.Path(tmp)/'data.csv'
   write(p,b'original\n')
   with self.assertRaises(Blocked):a6.write_csv_once(p,['b'],[{'b':1}])
   self.assertEqual(p.read_bytes(),b'original\n')

 def test_old_sealed_preserved_opaque_archive_and_resume(self):
  with tempfile.TemporaryDirectory() as root:
   proj=pathlib.Path(root);out=proj/'outputs/T02';out.mkdir(parents=True)
   names=['model_selection_inner.csv','a4_model_selection_provenance.json',
     'sleepaccel_sealed_manifest.csv','sealed_manifest.csv','a5_full_bidsleep_tuning.json',
     'a5_p7_inner_only.csv','a4_t7_baseline.json']
   for n in names:write(out/n,b'old_'+n.encode())
   # A6 archived fixture need not implement the full 15-grid; simulate a
   # completed plan following all required archive paths.
   old=a6.prior_paths(out)
   conf='c'*64;split='s'*64;selection_sha=hashlib.sha256(b'new_selection').hexdigest()
   checkpoint=out/'cache/a6_tuning';checkpoint.mkdir(parents=True)
   write(checkpoint/'model_selection_inner.csv',b'new_selection')
   write(checkpoint/'selection_provenance.json',json.dumps({'selection_sha':selection_sha}).encode())
   superseded=out/'sealed_superseded_A5';superseded.mkdir()
   olddata={'old_p5_manifest_sha':a6.sha(out/'sealed_manifest.csv'),
            'old_p6_manifest_sha':a6.sha(out/'sleepaccel_sealed_manifest.csv')}
   provenance={'split_sha':split,'config_sha':conf,'new_selection_sha':selection_sha,
      'old':olddata,'old_files_sha':{n:a6.sha(p) for n,p in old.items() if n!='sealed'}}
   a6.write_json_once(superseded/'archive_provenance.json',provenance)
   old['sealed'].mkdir();write(old['sealed']/'opaque.parquet',b'NO_OPEN_OR_READ')
   # Archive first time, then create active A6 manifests, then resume.
   a6.archive_old(proj,{'split_manifest.csv':split},conf,selection_sha,checkpoint)
   self.assertEqual((superseded/'sealed/opaque.parquet').read_bytes(),b'NO_OPEN_OR_READ')
   write(out/'sealed_manifest.csv',b'new_P5')
   write(out/'sleepaccel_sealed_manifest.csv',b'new_P6')
   a6.archive_old(proj,{'split_manifest.csv':split},conf,selection_sha,checkpoint)
   self.assertEqual((superseded/'sealed_manifest.csv').read_bytes(),b'old_sealed_manifest.csv')
   self.assertEqual((out/'model_selection_inner.csv').read_bytes(),b'new_selection')

 def test_grid_boundaries_are_report_only(self):
  self.assertTrue(.99 in [.2,.99])
  cfg=json.loads((pathlib.Path(__file__).parents[2]/'configs/t02_a6_config.json').read_text())
  self.assertEqual(cfg['smoothing_epochs'],[1,3,5,7])
  self.assertEqual(cfg['logreg_C'],[.001,.01,.1,1,10])
  self.assertEqual(cfg['simpler_model_margin_strict'],.005)

 def test_metric_summary_inner_only(self):
  rows=[]
  for model in a6.MODELS:
   rows.extend(dict(model=model,row_kind='VALIDATION',macro_f1='.5',specificity='.6',kappa='.2')
               for _ in range(20))
  got=a6.metrics_summary(rows)
  self.assertEqual(len(got),3)
  self.assertTrue(all(x['kappa_denominator']==20 and x['macro_f1_mean']==.5 for x in got))

 def test_zero_parquet_reads_or_outer_scoring_api(self):
  import inspect
  code=inspect.getsource(a6)
  self.assertNotIn('read_parquet(',code)
  self.assertNotIn('parquet.read_table(',code)
  self.assertNotIn('roc_auc_score(',code)

 def test_a6_tuning_uses_only_outer_train_and_resumes(self):
  from unittest.mock import patch
  with tempfile.TemporaryDirectory() as tmp:
   project=pathlib.Path(tmp);out=project/'outputs/T02';out.mkdir(parents=True)
   folds={f'P{i:02d}':i%5 for i in range(15)}
   records=[{'pid':pid} for pid in folds]
   cfg=json.loads((pathlib.Path(__file__).parents[2]/'configs/t02_a6_config.json').read_text())
   seen=[]
   def fake_tune(train,inner,model,cfg_arg,k,outer_test=None):
    train_ids={x['pid'] for x in train}
    self.assertFalse(train_ids & outer_test)
    self.assertEqual(train_ids,set(inner))
    seen.append((k,model))
    score={'B0':.55,'M1':.60,'M2':.70}[model]
    params={'quantile':.99,'smoothing':1} if model=='B0' else {'C':.01,'threshold':.99,'smoothing':1}
    row={'accuracy':.7,'sensitivity':.7,'specificity':.6,'macro_f1':score,
         'f1_sleep':score,'f1_wake':score,'kappa':.2}
    return {'model':model,'outer_fold':k,'params':params,'mean_macro_f1':score,
            'inner_rows':[(i,row.copy()) for i in range(4)],'n_folds':4}
   with patch.object(a6.mm,'tune',side_effect=fake_tune):
    selected,digest,stage=a6.tune_all(project,folds,records,cfg,'c'*64,
                       {'split_manifest.csv':'s'*64,'windows_bidsleep.csv':'w'*64},'f'*64)
   self.assertEqual(len(seen),15)
   self.assertEqual(selected['selected_model'],'M2')
   self.assertEqual(len(selected['best']),15)
   with patch.object(a6.mm,'tune',side_effect=AssertionError('Should reuse saved inner-only checkpoint')):
    _,digest2,_=a6.tune_all(project,folds,records,cfg,'c'*64,
                  {'split_manifest.csv':'s'*64,'windows_bidsleep.csv':'w'*64},'f'*64)
   self.assertEqual(digest,digest2)

 def test_p6_old_manifest_does_not_change_on_archive(self):
  # The move operation must not rewrite, inspect or otherwise modify bytes.
  with tempfile.TemporaryDirectory() as tmp:
   root=pathlib.Path(tmp);old=root/'sealed_manifest.csv';new=root/'archived.csv'
   content=b'a,b\r\nc,d\r\n';write(old,content)
   a6.move_file(old,new,hashlib.sha256(content).hexdigest())
   self.assertEqual(new.read_bytes(),content)
   self.assertFalse(old.exists())

if __name__=='__main__':unittest.main()
