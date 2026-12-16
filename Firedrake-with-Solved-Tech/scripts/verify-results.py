"""Validate every independent process and export explicit one/two-run statistics."""
import argparse,csv,json,math
from pathlib import Path
from statistics import fmean
ROOT=Path(__file__).resolve().parents[1]

def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def aggregate(records,cases,backends,repetitions=2):
    if repetitions not in (1,2):raise ValueError('One or two explicit repetitions required')
    groups={};pids=set()
    for r in records:
        if r['case'] not in cases or r['backend'] not in backends:raise ValueError('Unexpected result group')
        run=int(r['run']);pid=int(r['pid']);it=int(r['iters'])
        times=[float(r[k]) for k in ('setup_ms','solve_ms')]
        residual=float(r['true_residual']);reported=float(r['reported'])
        if run not in range(1,repetitions+1) or pid<=0 or pid in pids or not 1<=it<=500:
            raise ValueError('Invalid repetition, process identity or iteration count')
        if not all(math.isfinite(v) and v>0 for v in times) or not math.isfinite(reported) or not math.isfinite(residual) or not 0<=residual<=1e-8:
            raise ValueError('Invalid time or failed independent residual')
        key=(r['case'],r['backend'],run)
        if key in groups:raise ValueError('Duplicate run')
        pids.add(pid);groups[key]=r
    if len(groups)!=len(cases)*len(backends)*repetitions:raise ValueError('Missing independent runs')
    result=[]
    for case in cases:
        paired={}
        for backend in backends:
            pair=[groups[case,backend,run] for run in range(1,repetitions+1)]
            setup=fmean(float(r['setup_ms']) for r in pair)
            solve=fmean(float(r['solve_ms']) for r in pair)
            record=dict(case=case,backend=backend,setup_ms=setup,solve_ms=solve,total_ms=setup+solve,
                        total1=sum(float(pair[0][k]) for k in ('setup_ms','solve_ms')),
                        total2=sum(float(pair[1][k]) for k in ('setup_ms','solve_ms')) if repetitions==2 else '',
                        it1=int(pair[0]['iters']),it2=int(pair[1]['iters']) if repetitions==2 else '',
                        max_residual=max(float(r['true_residual']) for r in pair))
            paired[backend]=record
        for backend in backends:
            record=paired[backend]
            for reference in ('hypre_cpu','hypre_gpu'):
                if reference in paired:record['speedup_vs_'+reference]=paired[reference]['total_ms']/record['total_ms']
            result.append(record)
    return result

def verify_reference():
    folder=ROOT/'reference-results'
    with (folder/'runs.csv').open(newline='',encoding='utf-8-sig') as f:records=list(csv.DictReader(f))
    with (folder/'summary.csv').open(newline='',encoding='utf-8-sig') as f:expected=list(csv.DictReader(f))
    if len({int(x['pid']) for x in records})!=len(records):raise ValueError('Repeated reference process identity')
    summary=[]
    for spec in json.loads((ROOT/'examples/cases.json').read_text(encoding='utf-8')):
        subset=[x for x in records if x['case']==spec['id']]
        summary.extend(aggregate(subset,[spec['id']],['hypre_cpu','hypre_gpu','linglongamg'],spec.get('reference_repetitions',2)))
    if len(records)!=sum(spec.get('reference_repetitions',2)*3 for spec in json.loads((ROOT/'examples/cases.json').read_text(encoding='utf-8'))):raise ValueError('Unexpected reference record count')
    bykey={(r['case'],r['backend']):r for r in expected}
    if len(expected)!=len(summary) or len(bykey)!=len(summary):raise ValueError('Reference summary group count')
    for actual in summary:
        old=bykey[actual['case'],actual['backend']]
        for key,value in actual.items():
            if value=='' and old[key]!='':raise ValueError('Single-run reference contains a fabricated second run')
            if isinstance(value,(int,float)) and not math.isclose(value,float(old[key]),rel_tol=1e-12,abs_tol=1e-12):
                raise ValueError(f'Reference mismatch: {actual["case"]}/{actual["backend"]}/{key}')
    print(f'Verified {len(records)} reference processes and all {len(summary)} reference summaries')

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('output',type=Path,nargs='?')
    p.add_argument('--reference',action='store_true')
    args=p.parse_args()
    if args.reference:return verify_reference()
    if args.output is None:p.error('Provide an output directory or --reference')
    folder=args.output;meta=json.loads((folder/'status.json').read_text(encoding='utf-8'))
    if not meta['complete']:raise ValueError('Benchmark run did not complete')
    if list(folder.glob('*.error')):raise ValueError('Backend error file found')
    records=[]
    for case in meta['cases']:
        for backend in meta['backends']:
            for run in (1,2):
                path=folder/f'{backend}__{case}__{run}.csv'
                with path.open(newline='') as f:rows=list(csv.DictReader(f))
                if len(rows)!=1 or int(rows[0]['run'])!=run:raise ValueError('Unexpected per-process CSV')
                records.append(dict(case=case,backend=backend,**rows[0]))
    if len(list(folder.glob('*__*__*.csv')))!=len(records):raise ValueError('Unexpected result files')
    summary=aggregate(records,meta['cases'],meta['backends'])
    write_csv(folder/'runs.csv',records);write_csv(folder/'summary.csv',summary)
    print('Verified',len(records),'independent process solves; wrote runs.csv and summary.csv')
if __name__=='__main__':main()
