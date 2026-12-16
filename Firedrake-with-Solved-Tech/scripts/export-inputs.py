"""Export validated FP64/int32 CSR files; no Firedrake import required."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]

def export(path,ptr,col,data,b):
    n,nz=len(b),len(data)
    if n<1 or nz<1 or len(ptr)!=n+1 or ptr[0]!=0 or ptr[-1]!=nz or nz!=len(col):
        raise ValueError('Inconsistent CSR dimensions')
    if max(n,nz)>=2**31 or not np.issubdtype(ptr.dtype,np.integer) or not np.issubdtype(col.dtype,np.integer):
        raise ValueError('Expected 32-bit-compatible integer indices')
    if np.any(np.diff(ptr)<=0) or col.min()<0 or col.max()>=n:
        raise ValueError('Invalid CSR indices or empty row')
    if np.iscomplexobj(data) or np.iscomplexobj(b) or not np.isfinite(data).all() or not np.isfinite(b).all() or np.linalg.norm(b)==0:
        raise ValueError('Expected finite real values and nonzero RHS')
    with open(path,'xb') as out:
        for a,dt in [([n,nz],'<i4'),(ptr,'<i4'),(col,'<i4'),(data,'<f8'),(b,'<f8')]:
            np.asarray(a,dtype=dt).tofile(out)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--systems-dir',type=Path,default=ROOT/'work/systems')
    p.add_argument('--output',type=Path,default=ROOT/'work/inputs')
    args=p.parse_args()
    if args.output.exists():raise FileExistsError(args.output)
    inputs=sorted(args.systems_dir.glob('*.npz'))
    if not inputs:raise ValueError('No assembled systems')
    args.output.mkdir(parents=True)
    records=[]
    for path in inputs:
        info=json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        dest=args.output/(path.stem+'.csr')
        with np.load(path,allow_pickle=False) as z:
            if tuple(z['shape'])!=(len(z['b']),len(z['b'])):raise ValueError('Expected square system')
            export(dest,z['indptr'],z['indices'],z['data'],z['b'])
        info['sha256']=hashlib.sha256(dest.read_bytes()).hexdigest()
        records.append(info)
    (args.output/'manifest.json').write_text(json.dumps(records,indent=2)+'\n')
    print('Exported',len(records),'CSR systems')
if __name__=='__main__':main()
