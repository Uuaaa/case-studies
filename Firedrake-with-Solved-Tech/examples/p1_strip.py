"""Assemble the P1 Poisson input in strips, retaining the original CSR ordering.
SPDX-License-Identifier: LGPL-3.0-or-later
Model: upstream/geometric_multigrid.py.rst, locked in upstream.lock.json.
"""
import importlib.metadata
import numpy as np
import scipy.sparse as sp

def build_p1_strip(small=False):
    import firedrake as fd
    from firedrake import grad,inner,dx,sin,cos,pi
    if importlib.metadata.version('firedrake')!='2026.10.0' or fd.COMM_WORLD.size!=1:
        raise RuntimeError('Requires locked Firedrake 2026.10.0 and one MPI rank')
    n,h=(96,12) if small else (3072,96)
    mesh=fd.RectangleMesh(n,h,1.,h/n)
    V=fd.FunctionSpace(mesh,'CG',1)
    x,y=fd.SpatialCoordinate(mesh);u,v=fd.TrialFunction(V),fd.TestFunction(V)
    offset=fd.Constant(0.)
    f=-0.5*pi*pi*(4*cos(pi*x)-5*cos(pi*x*0.5)+2)*sin(pi*(y+offset))
    A=fd.assemble(inner(grad(u),grad(v))*dx,mat_type='aij')
    ia,ja,data=A.petscmat.getValuesCSR()
    xx,yy=[np.rint(fd.Function(V).interpolate(z).dat.data_ro*n).astype(np.int32) for z in (x,y)]
    ids=xx+(n+1)*yy
    if not np.array_equal(np.sort(ids),np.arange((n+1)*(h+1))):raise ValueError('Unexpected strip nodes')
    T=sp.csr_matrix((data,ja,ia),shape=(len(ids),)*2);T.eliminate_zeros();T=T.tocoo()
    N=(n+1)**2;b=np.zeros(N);rows=[];cols=[];vals=[]
    inside=np.ones((n+1,n+1),bool);inside[[0,-1],:]=False;inside[:,[0,-1]]=False;inside=inside.ravel()
    for j in range(0,n,h):
        offset.assign(j/n);B=fd.assemble(f*v*dx);g=ids+j*(n+1)
        b[g]+=B.dat.data_ro
        rr,cc=g[T.row],g[T.col];keep=inside[rr]&inside[cc]
        rows.append(rr[keep]);cols.append(cc[keep]);vals.append(T.data[keep])
    bc=np.flatnonzero(~inside).astype(np.int32);b[bc]=0
    rows.append(bc);cols.append(bc);vals.append(np.ones(len(bc)))
    M=sp.coo_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(N,N)).tocsr()
    M.eliminate_zeros();M.sort_indices()
    if M.nnz!=N+4*(n-1)*(n-2) or abs(M-M.T).max()>=1e-12:raise ValueError('Unexpected P1 matrix')
    if not np.isfinite(M.data).all() or not np.isfinite(b).all() or np.linalg.norm(b)==0:raise ValueError('Invalid P1 input')
    return M,b
