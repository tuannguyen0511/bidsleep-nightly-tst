"""A2-HF1 streaming UTC chronological indexing tests, synthetic only."""
import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
from src.t02_pipeline.hdcza import raw_xyz_to_5s, classify_window


class A2HF1TimeOrderTests(unittest.TestCase):
    def make_file(self, directory, name, records):
        p=Path(directory)/name
        with p.open('w', encoding='utf8') as f:
            for r in records:
                if isinstance(r,str):f.write(r+'\n')
                else:f.write(','.join(str(x) for x in r)+'\n')
        return p

    def test_backwards_timestamp_is_reindexed_without_touching_source(self):
        with tempfile.TemporaryDirectory() as d:
            t=1700000000.0
            ordered=[(t+j*0.5, 0.21+0.03*np.sin(j), 0.12, 0.96) for j in range(150)]
            reversed_rows=ordered[:40]+ordered[60:105]+ordered[40:60]+ordered[105:]
            a=self.make_file(d,'ordered.csv',ordered)
            b=self.make_file(d,'disordered.csv',reversed_rows)
            digest=hashlib.sha256(b.read_bytes()).hexdigest()
            report={}
            aw,av=raw_xyz_to_5s(a,t,t+90,chunksize=15)
            bw,bv=raw_xyz_to_5s(b,t,t+90,chunksize=15,audit_info=report)
            np.testing.assert_array_equal(av,bv)
            np.testing.assert_allclose(aw,bw,rtol=0,atol=1e-10,equal_nan=True)
            self.assertGreater(report['timestamp_reversals'],0)
            self.assertTrue(report['chronological_reindex_applied'])
            self.assertTrue(report['source_untouched'])
            self.assertEqual(digest,hashlib.sha256(b.read_bytes()).hexdigest())

    def test_boundary_lookback_not_double_counted(self):
        with tempfile.TemporaryDirectory() as d:
            t=1700000000.0
            records=[(t+j*.7,float(.1*np.sin(j*.17)),.2,.96+float(.1*np.sin(j*.05))) for j in range(153)]
            p=self.make_file(d,'motion.csv',records)
            small,smask=raw_xyz_to_5s(p,t,t+110,chunksize=7)
            full,fmask=raw_xyz_to_5s(p,t,t+110,chunksize=1000)
            np.testing.assert_array_equal(smask,fmask)
            np.testing.assert_allclose(small,full,rtol=0,atol=1e-10,equal_nan=True)

    def test_mixed_metadata_not_used_as_samples(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.make_file(d,'mixed.csv',[
                'Timestamp,x,y,z',
                (1000,0,0,1),
                (1001,0.2,0.1,.95),
                'bad,field,does,notparse',
                (1002,0.3,0,.9),
            ])
            audit={}
            angle,mask=raw_xyz_to_5s(p,1000.,1010.,audit_info=audit,chunksize=2)
            self.assertEqual(audit['raw_rows'],5)
            self.assertEqual(audit['nonfinite_rows'],2)
            self.assertEqual(audit['timestamp_reversals'],0)
            self.assertEqual(mask.tolist(),[True,False])
            self.assertTrue(np.isfinite(angle[0]))

    def test_decreasing_chunk_boundary_is_detected(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.make_file(d,'motion.csv',[(1000,0,0,1),(1001,0,0,1),
                (999,0,0,1),(1002,0,0,1)])
            audit={}
            raw_xyz_to_5s(p,999.,1004.,chunksize=2,audit_info=audit)
            self.assertEqual(audit['timestamp_reversals'],1)
            self.assertEqual(audit['first_reversal'],[1001.,999.])

    def test_sign_and_axis_invariance_with_source_disorder(self):
        with tempfile.TemporaryDirectory() as d:
            t=1700000000.
            times=np.arange(2700,dtype=float)*5+t
            j=np.arange(len(times))
            active=(j<400)|(j>2200)
            x=np.where(active,.14+np.sin(j*.2)*.2,.12)
            y=np.where(active,.12+np.sin(j*.3)*.2,.11)
            z=np.where(active,.97+.2*np.sin(j*.31),.98)
            order=np.arange(len(j));order[300:600]=order[300:600][::-1]
            results=[]
            for i,(ax,ay,az) in enumerate([(x,y,z),(x,y,-z),(y,x,z)]):
                p=Path(d)/f'v{i}.csv'
                np.savetxt(p,np.column_stack([times,ax,ay,az])[order],delimiter=',',fmt='%.12f')
                angles,valid=raw_xyz_to_5s(p,t,t+len(times)*5,chunksize=300)
                results.append(classify_window(angles,valid,'Bidslab01',3))
            self.assertFalse(results[0]['no_window'])
            self.assertEqual(results[0],results[1])
            self.assertEqual(results[0],results[2])

    def test_repeated_sorted_reindex_hash_stable(self):
        with tempfile.TemporaryDirectory() as d:
            p=self.make_file(d,'motion.csv',[(10,0,0,1),(13,0,.2,.9),
                (12,0,.3,.9),(14,0,.4,.8),(15,0,.2,1)])
            audit1={};audit2={}
            a,av=raw_xyz_to_5s(p,10.,20.,chunksize=2,audit_info=audit1)
            b,bv=raw_xyz_to_5s(p,10.,20.,chunksize=3,audit_info=audit2)
            np.testing.assert_array_equal(a,b)
            np.testing.assert_array_equal(av,bv)
            self.assertEqual(audit1,audit2)

if __name__=='__main__':unittest.main()
