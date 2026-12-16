"""Single-rank FP64 Firedrake AIJ -> native LinglongAMG FGMRES, fixed A."""
from pathlib import Path
import ctypes as C
import os
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
P, I, D = C.c_void_p, C.c_int, C.c_double

def bindings():
    lib = C.CDLL(str(Path(os.environ.get('FIREDRAKE_LINGLONGAMG_LIBRARY', ROOT/'work/build/firedrake_linglongamg.so'))))
    lib.fd_error.restype = C.c_char_p
    lib.fd_setup.argtypes = [I,I,P,P,P,P,C.c_char_p,C.POINTER(D)]
    lib.fd_setup.restype = P
    lib.fd_solve.argtypes = [P,P,P,C.POINTER(D),C.POINTER(I)]
    lib.fd_solve.restype = I
    lib.fd_close.argtypes = [P]
    lib.fd_close.restype = None
    return lib

class LinglongAMGSolver:
    """Assemble A and impose boundary data before construction. Rebuild on any change to A."""
    def __init__(self, A, config=None):
        from scipy.sparse import csr_matrix
        config = Path(config or os.environ.get('LINGLONGAMG_CONFIG', ROOT/'examples/configs/linglongamg.json'))
        if not config.is_file():
            raise FileNotFoundError(config)
        mat = A.petscmat
        n,m = mat.getSize()
        if mat.comm.size != 1 or n!=m or mat.getType()!='seqaij':
            raise ValueError("Expected a single-rank assembled square AIJ matrix")
        ia,ja,values=mat.getValuesCSR()
        if values.dtype!=np.float64 or max(n,len(values))>=2**31:
            raise ValueError("FP64 with 32-bit CSR indices required")
        M=csr_matrix((values,ja,ia),shape=(n,n))
        M.eliminate_zeros()
        M.sort_indices()
        self.n=n
        self.lib=bindings()
        zeros=np.zeros(n)
        ms=D()
        self.handle=self.lib.fd_setup(n,M.nnz,M.indptr.ctypes.data,M.indices.ctypes.data,
                                      M.data.ctypes.data,zeros.ctypes.data,os.fsencode(config),C.byref(ms))
        if not self.handle:
            raise RuntimeError(self.lib.fd_error().decode())
        self.setup_ms=ms.value

    def solve(self, b, u):
        """b is the assembled Cofunction and u is a Function on the same primal space."""
        if not self.handle:
            raise RuntimeError("Closed solver")
        with b.dat.vec_ro as bv:
            rhs=bv.array_r.copy()
        if rhs.dtype!=np.float64 or rhs.size!=self.n or u.function_space().dim()!=self.n:
            raise ValueError("Incompatible vectors")
        sol=np.empty_like(rhs)
        ms,it=D(),I()
        if self.lib.fd_solve(self.handle,rhs.ctypes.data,sol.ctypes.data,C.byref(ms),C.byref(it)):
            raise RuntimeError(self.lib.fd_error().decode())
        with u.dat.vec_wo as uv:
            uv.array[:]=sol
        self.solve_ms=ms.value
        self.iterations=it.value
        return u

    def close(self):
        if self.handle:
            self.lib.fd_close(self.handle)
            self.handle=None

    def __enter__(self): return self
    def __exit__(self,*args): self.close()
