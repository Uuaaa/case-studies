"""Firedrake 2026.10.0 assembly for the four published cases.
SPDX-License-Identifier: LGPL-3.0-or-later
See upstream.lock.json and LICENSE-NOTICE.md for model provenance.
"""
import argparse
import importlib.metadata
import json
from pathlib import Path
import numpy as np
import scipy.sparse as sp
ROOT = Path(__file__).resolve().parents[1]
CASES = {c['id']: c for c in json.loads((ROOT/'examples/cases.json').read_text(encoding='utf-8'))}

def build_system(case, small=False):
    import firedrake as fd
    from firedrake import grad, inner, dx, sin, cos, pi
    if importlib.metadata.version('firedrake') != '2026.10.0':
        raise RuntimeError('Use the locked Firedrake 2026.10.0 environment')
    if fd.COMM_WORLD.size != 1:
        raise ValueError('Assembly and adapter support one MPI rank')
    spec = CASES[case]
    grid = spec['small_grid' if small else 'grid']
    mass, k, degree = 0., 1., 1
    if case.startswith('heated'):
        mesh = fd.ExtrudedMesh(fd.UnitIntervalMesh(grid[0]), grid[1])
        x,y = fd.SpatialCoordinate(mesh)
        mass,k = 1.,0.01
        source = fd.exp(-100*((x-0.35)**2+(y-0.55)**2))
        bcids = ['on_boundary','top','bottom']
    elif case == 'poisson2d_p1_3072':
        mesh = fd.UnitSquareMesh(*grid)
        x,y = fd.SpatialCoordinate(mesh)
        source = -0.5*pi*pi*(4*cos(pi*x)-5*cos(pi*x*0.5)+2)*sin(pi*y)
        bcids = [1,2,3,4]
    elif case.startswith('poisson2d'):
        mesh = fd.UnitSquareMesh(*grid)
        degree = 2
        x,y = fd.SpatialCoordinate(mesh)
        source = sin(pi*x)*sin(2*pi*y)
        bcids = [1]  # Solve w=u-2; recover u by adding 2 after residual verification.
    else:
        mesh = fd.ExtrudedMesh(fd.UnitSquareMesh(*grid[:2],quadrilateral=True),grid[2])
        source = fd.Constant(1.)
        bcids = ['on_boundary','top','bottom']
    V = fd.FunctionSpace(mesh,'CG',degree)
    u,v = fd.TrialFunction(V),fd.TestFunction(V)
    a = k*inner(grad(u),grad(v))*dx
    if mass: a += mass*u*v*dx
    bcs = [fd.DirichletBC(V,0,i) for i in bcids]
    A = fd.assemble(a,bcs=bcs,mat_type='aij')
    B = fd.assemble((source if case == 'poisson2d_p1_3072' else fd.Function(V).interpolate(source))*v*dx)
    with B.dat.vec_ro as bv: b = bv.array_r.copy()
    if case.startswith('poisson3d'):
        b = np.random.default_rng(20261214).uniform(-1,1,len(b))
    for bc in bcs: b[bc.nodes] = 0.
    ia,ja,data = A.petscmat.getValuesCSR()
    M = sp.csr_matrix((data,ja,ia),shape=(len(b),len(b)))
    M.eliminate_zeros(); M.sort_indices()
    if not (np.isfinite(M.data).all() and np.isfinite(b).all() and np.all(M.diagonal()>0) and np.linalg.norm(b)>0):
        raise ValueError('Invalid assembled system')
    if abs(M-M.T).max()/abs(M.data).max() >= 1e-12:
        raise ValueError('Expected symmetric assembly')
    if not small and (M.shape[0],M.nnz) != (spec['n'],spec['nnz']):
        raise ValueError('Target matrix dimensions differ from the locked reference')
    with B.dat.vec_wo as bv: bv.array[:] = b
    return mesh,V,A,B,M,b

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('case',choices=CASES)
    p.add_argument('--output',type=Path,default=ROOT/'work/systems')
    p.add_argument('--small',action='store_true',help='Interface check only; not the published matrix sizes')
    args = p.parse_args()
    import sys
    sys.argv[:] = sys.argv[:1]  # Application arguments are not PETSc options.
    if args.case == 'poisson2d_p1_3072':
        from p1_strip import build_p1_strip
        M,b = build_p1_strip(args.small)
    else:
        mesh,V,A,B,M,b = build_system(args.case,args.small)
    args.output.mkdir(parents=True,exist_ok=True)
    target = args.output/(args.case+'.npz')
    if target.exists(): raise FileExistsError(target)
    np.savez(target,indptr=M.indptr,indices=M.indices,data=M.data,b=b,shape=M.shape)
    info = dict(case=args.case,mesh_mode='small' if args.small else 'target',n=len(b),nnz=M.nnz,
                firedrake=importlib.metadata.version('firedrake'))
    target.with_suffix('.json').write_text(json.dumps(info,indent=2)+'\n')
    print(json.dumps(info))
if __name__ == '__main__': main()
