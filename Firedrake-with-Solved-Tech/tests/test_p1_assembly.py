"""Check strip assembly against a complete Firedrake P1 assembly.
Run inside the locked Firedrake environment; this is not a performance test.
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'examples'))
from generate_system import build_system
from p1_strip import build_p1_strip
import firedrake as fd

mesh,V,A,B,M,b=build_system('poisson2d_p1_3072',small=True)
coords=[np.rint(fd.Function(V).interpolate(c).dat.data_ro*96).astype(int) for c in fd.SpatialCoordinate(mesh)]
order=np.argsort(coords[0]+97*coords[1])
strip,rhs=build_p1_strip(small=True)
matrix_error=float(abs(M[order,:][:,order]-strip).max())
rhs_error=float(abs(b[order]-rhs).max())
assert matrix_error<1e-12 and rhs_error<1e-12,(matrix_error,rhs_error)
assert strip.shape==(9409,9409) and np.all(rhs.reshape(97,97)[[0,-1],:]==0)
print('P1 strip/full assembly matches:',matrix_error,rhs_error)
