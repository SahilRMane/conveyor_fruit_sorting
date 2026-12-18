"""Measure only NOT_RUN cases after a recorded timing stop, preserving every failure."""
import argparse
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'control_comparison'))
from benchmark import freeze, execute
from conditions import comparison
import run_seeded_m5 as batch

require = batch.require


def verified_stop(row, report):
    handling=report.get('failure_handling',{})
    require(row['status']=='FAIL' and report['status']=='FAIL'
            and str(report.get('error')).startswith('Joint feedback became stale:')
            and report['final_owner']=='HOLD' and report['overlap_violations']==0
            and handling.get('hold')=='PASS' and handling.get('paused') is True
            and report['physical_grasp']=='NOT_RUN' and report['placement_status']=='NOT_RUN'
            and row['teardown']['status']=='PASS' and row['teardown']['forced_termination'] is False,
            'Supplement requires verified pre-grasp feedback stop, pause, HOLD and teardown')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('suite-dir','m4-batch-dir','left-report','right-report','m5f-dir','plan-dir','out'):
        parser.add_argument('--'+name, type=Path,required=True)
    parser.add_argument('--prior',type=Path,action='append',default=[])
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    args.profile='held-out'
    frozen=freeze(args,False)
    plan=args.plan_dir/'plan.json'
    require(batch.read(plan)==frozen,'Original plan differs')
    frozen['inputs'][str(plan)]=batch.sha(plan)
    cases=frozen['cases']
    attempted=[]
    for i, folder in enumerate([args.plan_dir/'runs',*args.prior]):
        manifest=folder/'manifest.json'
        summary=folder/'summary.json'
        previous=batch.read(summary)
        require(batch.read(manifest)==frozen and previous['manifest_sha256']==batch.sha(manifest)
                and previous['status']=='FAIL' and 'error' not in previous,
                'Missing or changed batch evidence')
        stopped=False
        for row,case in zip(previous['cases'],frozen['cases'],strict=True):
            require(case.items()<=row.items(), 'Case order changed')
            if stopped:
                require(row['status']=='NOT_RUN','Unexpected result after stop')
                continue
            path=row['report_path']
            require(batch.sha(path)==row['report_sha256'] and row['teardown']['status']=='PASS',
                    'Report or teardown proof differs')
            report=batch.read(path)
            if row['status']=='FAIL':
                verified_stop(row,report)
                stopped=True
            else:
                require(row['status']=='PASS' and not batch.check_episode(
                    report,case,frozen,checkpoint='matched-episode'), 'Earlier pass differs')
            attempted.append(row)
            frozen['inputs'][path]=row['report_sha256']
        require(stopped and len(attempted)<len(cases),'No eligible outstanding cases')
        for path in (manifest,summary,Path(__file__)):
            frozen['inputs'][str(path)]=batch.sha(path)
        # New, separately identified manifest. Original evidence remains read-only.
        frozen.update(checkpoint='held-out-supplement',cases=cases[len(attempted):])
    print('Retained',len(attempted),'attempts. Outstanding',len(frozen['cases']),flush=True)
    if args.check:
        return 0
    require(os.environ.get('DISPLAY'),'Desktop required')
    batch.run(args,frozen,args.out,execute=execute,summarize=lambda rows: {})
    rows=attempted+batch.read(args.out/'summary.json')['cases']
    result=dict(status='FAIL',scope='Original series including failures and supplements',
                cases=rows,**comparison(rows))
    batch.write_json(args.out/'cumulative.json',result)
    print(result['by_mode'])
    return 1  # The first failure always counts.


if __name__=='__main__':
    raise SystemExit(main())
