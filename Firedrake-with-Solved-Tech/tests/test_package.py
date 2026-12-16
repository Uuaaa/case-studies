"""Focused regression checks for serialization and result acceptance."""
import importlib.util,unittest,tempfile,struct
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def module(name,file):
    spec=importlib.util.spec_from_file_location(name,ROOT/file);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
export=module('export_inputs','scripts/export-inputs.py').export
verify=module('verify_results','scripts/verify-results.py')
class PackageChecks(unittest.TestCase):
    def test_binary_layout_and_non_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'matrix.csr'
            export(p,np.array([0,2,4]),np.array([0,1,0,1]),np.array([2.,-1.,-1.,2.]),np.array([1.,0.]))
            data=p.read_bytes();self.assertEqual(struct.unpack('<ii',data[:8]),(2,4));self.assertEqual(len(data),12+12*(2+4))
            with self.assertRaises(FileExistsError):export(p,np.array([0,1]),np.array([0]),np.array([1.]),np.array([1.]))
    def test_reject_invalid_csr(self):
        with tempfile.TemporaryDirectory() as folder:
            for ptr,col,val,rhs in [(np.array([0,1]),np.array([1]),np.array([1.]),np.array([1.])),(np.array([0,1]),np.array([0]),np.array([float('nan')]),np.array([1.]))]:
                with self.assertRaises(ValueError):export(Path(folder)/'bad',ptr,col,val,rhs)
    def test_bad_residual_and_duplicate_process_rejected(self):
        pair=[dict(case='a',backend='cpu',run=i,pid=i,setup_ms=1.,solve_ms=2.,iters=3,reported=1e-9,true_residual=1e-9) for i in (1,2)]
        self.assertEqual(verify.aggregate(pair,['a'],['cpu'])[0]['total_ms'],3.)
        pair[1]['true_residual']=1e-3
        with self.assertRaises(ValueError):verify.aggregate(pair,['a'],['cpu'])
        pair[1]['true_residual']=1e-9;pair[1]['pid']=1
        with self.assertRaises(ValueError):verify.aggregate(pair,['a'],['cpu'])
    def test_frozen_reference_statistics(self):verify.verify_reference()
    def test_single_run_is_explicit_and_has_no_second_measurement(self):
        record=dict(case='p1',backend='cpu',run=1,pid=9001,setup_ms=1.,solve_ms=2.,iters=3,reported=1e-9,true_residual=1e-9)
        with self.assertRaises(ValueError):verify.aggregate([record],['p1'],['cpu'])
        result=verify.aggregate([record],['p1'],['cpu'],repetitions=1)[0]
        self.assertEqual(result['total_ms'],3.)
        self.assertEqual((result['total2'],result['it2']),('',''))
if __name__=='__main__':unittest.main()
