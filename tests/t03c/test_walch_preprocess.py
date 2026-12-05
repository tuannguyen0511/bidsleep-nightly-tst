from pathlib import Path
import tempfile
import numpy as np
import walch_c1 as c

def test():
    a=np.array([[2,20],[1,10],[2,24],[3,np.nan],[4,30],[np.nan,4],[0,9],[5,40]])
    old=a.copy();b,q=c.prepare_sensor(a,2,1,5)
    np.testing.assert_array_equal(b,[[1,10],[2,20],[4,30]])
    np.testing.assert_array_equal(a,old)
    assert q['n_rows_raw']==8 and q['n_nonfinite_removed']==2 and q['n_duplicate_ts_removed']==1 and q['n_order_reversals']==2 and q['n_rows_kept']==3 and q['n_outside_window']==2
    mo=np.array([[2,1,2,3],[1,3,4,5],[2,5,6,7],[2,1,2,3],[3,1,np.inf,4]])
    b,q=c.prepare_sensor(mo,4,1,4);np.testing.assert_array_equal(b,[[1,3,4,5],[2,1,2,3]])
    assert q['n_duplicate_ts_removed']==2
    clean=np.array([[1,2],[2,3],[3,4]])
    b,q=c.prepare_sensor(clean,2,1,4);np.testing.assert_array_equal(b,clean)
    assert q['n_rows_kept']==3
    r=c.input_qc_row('BIDSleep','fake',1,{p+k:v for p in ('motion_','hr_') for k,v in q.items()});assert r['n_rows_raw']==6
    b,q=c.prepare_sensor(clean,2,5,6);assert b.shape==(0,2)
    with tempfile.TemporaryDirectory() as d:
        p=Path(d)/'hr.csv';p.write_text('t,hr\n1,11\n2,12\n3,bad\n4,14\n')
        b,q=c.prepare_sensor(p,2,1,4);np.testing.assert_array_equal(b,[[1,11],[2,12]])
        assert q['n_rows_raw']==5 and q['n_nonfinite_removed']==2
    print('HF4_PREPROCESS_SYNTHETIC=PASS',flush=True)
if __name__=='__main__':test()
