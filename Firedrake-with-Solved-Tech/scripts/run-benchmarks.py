"""Run two fresh processes per case/backend, without warmup or hierarchy reuse."""
import argparse,csv,hashlib,json,os,subprocess,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
CASE_IDS=[c['id'] for c in json.loads((ROOT/'examples/cases.json').read_text(encoding='utf-8'))]
BACKENDS=['hypre_cpu','hypre_gpu','linglongamg']

def physical_cores(count):
    if not hasattr(os,'sched_getaffinity'):raise RuntimeError('Linux CPU affinity is required')
    chosen=[];seen=set()
    for cpu in sorted(os.sched_getaffinity(0)):
        t=Path('/sys/devices/system/cpu')/f'cpu{cpu}'/'topology'
        identity=((t/'physical_package_id').read_text(encoding='utf-8').strip(),(t/'core_id').read_text(encoding='utf-8').strip())
        if identity not in seen:chosen.append(cpu);seen.add(identity)
        if len(chosen)==count:return chosen
    raise RuntimeError(f'Need {count} distinct available physical cores; found {len(chosen)}')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--cases',nargs='+',choices=CASE_IDS,default=CASE_IDS)
    p.add_argument('--backends',nargs='+',choices=BACKENDS,default=BACKENDS)
    p.add_argument('--input-dir',type=Path,default=ROOT/'work/inputs')
    p.add_argument('--build-dir',type=Path,default=Path(os.environ.get('FIREDRAKE_ADAPTER_BUILD_DIR',ROOT/'work/build')))
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--threads',type=int,default=20)
    args=p.parse_args()
    if args.threads<1 or len(set(args.cases))!=len(args.cases) or len(set(args.backends))!=len(args.backends):
        p.error('Positive thread count and unique case/backend lists required')
    if args.output.exists():raise FileExistsError(args.output)
    entries={e['case']:e for e in json.loads((args.input_dir/'manifest.json').read_text(encoding='utf-8'))}
    inputs={}
    for case in args.cases:
        path=(args.input_dir/(case+'.csr')).resolve()
        if hashlib.sha256(path.read_bytes()).hexdigest()!=entries[case]['sha256']:
            raise ValueError('Input checksum mismatch: '+case)
        inputs[case]=path
    for backend in args.backends:
        if not (args.build_dir/backend).is_file():raise FileNotFoundError(args.build_dir/backend)
    modes={entries[c]['mesh_mode'] for c in args.cases}
    if len(modes)!=1:raise ValueError('Do not mix small and target inputs')
    cores=physical_cores(args.threads if 'hypre_cpu' in args.backends else 1)
    args.output.mkdir(parents=True)
    status=dict(cases=args.cases,backends=args.backends,repetitions=2,mesh_mode=modes.pop(),
                cpu_threads=args.threads,gpu_host_threads=1,physical_cores=cores,
                inputs=[entries[c] for c in args.cases],complete=False)
    def save():(args.output/'status.json').write_text(json.dumps(status,indent=2)+'\n')
    save()
    try:
        # Match the reference ordering: complete pass one before beginning pass two.
        for run in (1,2):
            for case in args.cases:
                for backend in args.backends:
                    stem=f'{backend}__{case}__{run}'
                    target=(args.output/(stem+'.csv')).resolve()
                    env=dict(os.environ,OMP_NUM_THREADS=str(args.threads if backend=='hypre_cpu' else 1),
                             OMP_DYNAMIC='FALSE',OMP_PROC_BIND='true',OMP_PLACES='threads',
                             OPENBLAS_NUM_THREADS='1',COARSE_SIZE='8',SMOOTH='6',COARSE_SWEEPS='6',
                             STRENGTH='0.5',WEIGHT='1.0')
                    affinity=cores if backend=='hypre_cpu' else cores[:1]
                    cmd=[str((args.build_dir/backend).resolve()),str(inputs[case]),str(target),
                         str(ROOT/'examples/configs/linglongamg.json'),str(run)]
                    with (args.output/(stem+'.log')).open('w') as log:
                        subprocess.run(cmd,check=True,env=env,stdout=log,stderr=subprocess.STDOUT,
                                       preexec_fn=lambda cpus=affinity:os.sched_setaffinity(0,cpus))
                    print(stem,flush=True)
        status['complete']=True
    finally:save()
    subprocess.run([sys.executable,str(ROOT/'scripts/verify-results.py'),str(args.output)],check=True)
if __name__=='__main__':main()
