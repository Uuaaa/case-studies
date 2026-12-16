"""Exercise the actual Firedrake -> LinglongAMG -> Function adapter."""
import argparse,json,sys
from pathlib import Path
import numpy as np
from generate_system import build_system,CASES
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'adapter'))
from firedrake_linglongamg import LinglongAMGSolver
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--case',choices=CASES,default='heated2d_1024_rebuilt')
p.add_argument('--target',action='store_true',help='Use published sizes; default is the small interface test')
p.add_argument('--output',type=Path,required=True)
args=p.parse_args()
sys.argv[:] = sys.argv[:1]
import firedrake as fd
if args.output.exists():raise FileExistsError(args.output)
args.output.mkdir(parents=True)
mesh,V,A,B,M,b=build_system(args.case,not args.target)
u=fd.Function(V,name='solution')
with LinglongAMGSolver(A) as solver:
    solver.solve(B,u)
    with u.dat.vec_ro as uv: sol=uv.array_r.copy()
    residual=float(np.linalg.norm(b-M@sol)/np.linalg.norm(b))
    if not np.isfinite(residual) or residual>1e-8:raise RuntimeError('Independent residual check failed')
    info=dict(case=args.case,mesh_mode='target' if args.target else 'small',true_residual=residual,
              iterations=solver.iterations,setup_ms=solver.setup_ms,solve_ms=solver.solve_ms)
# Recover the original variable only after checking the translated linear system.
if args.case.startswith('poisson2d'):
    with u.dat.vec_wo as uv: uv.array[:]+=2
fd.VTKFile(str(args.output/'solution.pvd')).write(u)
(args.output/'status.json').write_text(json.dumps(info,indent=2)+'\n')
print(json.dumps(info))
