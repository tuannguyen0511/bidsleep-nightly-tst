import datetime as dt
import unittest
from unittest.mock import patch
import anchor as a
import s6 as s

class FakeResponse:
 def __init__(self,status=206,body=b'31.12.1923.59.30',headers=None):
  self.status=status;self.body=body;self.headers=headers if headers is not None else {'Content-Range':'bytes 168-183/12345','Content-Length':'16','ETag':'"abc"'};self.reads=[]
 def __enter__(self):return self
 def __exit__(self,*args):return False
 def read(self,n):self.reads.append(n);return self.body[:n]

class Tests(unittest.TestCase):
 def test_range(self):
  item={'key':'ds005185/sourcedata/sub-001/ses-001/scoring/edf_used_to_score1.edf','size':12345,'etag':'"abc"'}
  r=FakeResponse()
  def op(req,timeout):
   self.assertEqual(req.get_header('Range'),'bytes=168-183');self.assertEqual(req.get_header('If-match'),'"abc"');self.assertEqual(req.full_url,s.BASE+item['key']);return r
  t,ev=a.edf_range(item,op);self.assertEqual(t,dt.datetime(2019,12,31,23,59,30));self.assertEqual(r.reads,[16]);self.assertEqual(ev['bytes_read'],16)
  for bad in (FakeResponse(status=200),FakeResponse(headers={'Content-Length':'16','Content-Range':'bytes 0-15/12345','ETag':'"abc"'}),FakeResponse(headers={'Content-Length':'17','Content-Range':'bytes 168-183/12345','ETag':'"abc"'}),FakeResponse(headers={'Content-Length':'16','Content-Range':'bytes 168-183/12345','ETag':'"wrong"'})):
   with self.assertRaises(RuntimeError):a.edf_range(item,lambda *args,**kw:bad)
   self.assertEqual(bad.reads,[])
  with self.assertRaises(RuntimeError):a.edf_range(item,lambda *args,**kw:FakeResponse(body=b'123'))
  with self.assertRaises(RuntimeError):a.edf_range({**item,'key':item['key'].replace('score1','score2')},op)
 def test_time(self):
  self.assertEqual(a.edftime(b'01.01.8500.00.00').year,1985);self.assertEqual(a.edftime(b'01.01.8400.00.00').year,2084)
  with self.assertRaises(RuntimeError):a.timevalue('2019-01-01T10:00:00+01:00')
  row={'subject':'001','session':'001','scoring_anchor':'2019-12-31T23:59:00.000','scoring_start':'2019-12-31T23:59:30.000','scoring_end':'2020-01-01T00:49:30.000','scoring_start_relative_s':30,'scoring_end_relative_s':3030,'acti_start':'2019-12-31T23:59:30.000','acti_end':'2020-01-01T00:49:30.000','overlap_fraction':1.,'acti_format':'raw 3-axis acceleration','qualifies':True}
  t=dt.datetime(2019,12,31,23,59,0);r=a.evaluate(row,t,True);self.assertEqual(r['offset_s'],0);self.assertFalse(r['eligibility_changed']);self.assertEqual(r['overlap_official'],1)
  r=a.evaluate(row,t+dt.timedelta(hours=1),True);self.assertEqual(r['offset_s'],3600);self.assertTrue(r['eligibility_changed']);self.assertEqual(r['overlap_official'],0)
  r=a.evaluate(row,t+dt.timedelta(seconds=600),True);self.assertAlmostEqual(r['overlap_official'],.8);self.assertFalse(r['eligibility_changed'])
  r=a.evaluate(row,t+dt.timedelta(seconds=601),True);self.assertTrue(r['eligibility_changed'])
 def test_gate(self):
  rows=[{'subject':str(i//4),'session':str(i%4+1),'in_R1':i<76,'offset_s':121 if i<3 else 0,'eligibility_changed':False,'eligible_v4':True,'eligible_official':True} for i in range(80)]
  self.assertEqual(a.summarize(rows)['ANCHOR_CHECK'],'CONSISTENT');rows[3]['offset_s']=121;self.assertEqual(a.summarize(rows)['ANCHOR_CHECK'],'DISCREPANT');rows[3]['offset_s']=120;self.assertEqual(a.summarize(rows)['ANCHOR_CHECK'],'CONSISTENT');rows[79]['eligibility_changed']=True;rows[79]['eligible_official']=False;self.assertEqual(a.summarize(rows)['ANCHOR_CHECK'],'DISCREPANT')
 def test_metadata(self):
  base='ds005185/';doc=base+'sessions.json';tsv=base+'sub-001/sub-001_sessions.tsv';inventory={k:{'key':k} for k in (doc,tsv)}
  def fake(x):
   return ('{"start":{"Description":"PSG recording start time from edf1"}}' if x['key']==doc else 'session_id\tstart\nses-001\t2019-12-31T23:59:30\n',{'key':x['key']})
  with patch.object(a,'metadata',fake):t,e,_=a.official_meta('001','001',inventory,{})
  self.assertEqual(t,dt.datetime(2019,12,31,23,59,30));self.assertEqual(e['method'],'DOCUMENTED_SESSION_METADATA')
  with patch.object(a,'metadata',lambda x: ('{}' if x['key']==doc else 'session_id\tstart\nses-001\t2019-12-31T23:59:30\n',{'key':x['key']})):
   t,_,_=a.official_meta('001','001',inventory,{})
  self.assertIsNone(t)

 def test_missing_session_fallback(self):
  base='ds005185/';doc=base+'sessions.json';tsv=base+'sub-001/sub-001_sessions.tsv';side=base+'sub-001/ses-001/eeg/sub-001_ses-001_eeg.json';inventory={k:{'key':k} for k in (doc,tsv,side)}
  for table in ('session_id\tstart\nses-002\t2019-12-31T23:59:30\n','Session\tstart\n1\t2019-12-31T23:59:30\n'):
   with patch.object(a,'metadata',lambda x: (table if x['key']==tsv else '{}',{'key':x['key']})):
    t,_,checked=a.official_meta('001','001',inventory,{})
    self.assertIsNone(t);self.assertEqual(checked[1]['session_lookup'],'NO_EXACT_SESSION_ID_MATCH');self.assertEqual(checked[-1]['key'],side)
   with patch.object(a,'metadata',lambda x: (table if x['key']==tsv else '{"EDF1StartDateTime":"2019-12-31T23:59:30"}' if x['key']==side else '{}',{'key':x['key']})):
    t,e,_=a.official_meta('001','001',inventory,{})
    self.assertEqual(t,dt.datetime(2019,12,31,23,59,30));self.assertEqual(e['method'],'EXPLICIT_PSG_EDF1_SIDECAR')
  with patch.object(a,'metadata',lambda x: ('session_id\tstart\nses-001\tx\nses-001\ty\n' if x['key']==tsv else '{}',{'key':x['key']})):
   with self.assertRaisesRegex(RuntimeError,'SESSION_METADATA_ROW_AMBIGUOUS'):a.official_meta('001','001',inventory,{})

if __name__=='__main__':unittest.main()
