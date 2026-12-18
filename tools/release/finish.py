"""Complete coverage after stopped batches without replacing any scored episode."""
import argparse
import os
from pathlib import Path
import sys
from report import audit

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'control_comparison'))
from benchmark import freeze, execute
from conditions import comparison
import run_seeded_m5 as batch

require = batch.require


def stop_proof(row, report):
    handling=report.get('failure_handling',{})
    require(report.get('status')=='FAIL' and row['status']=='FAIL'
            and str(report.get('error')).startswith(('Joint feedback became stale:',
                'Stationary timing admission failed:', 'Camera timing failed before execution'))
            and report['final_owner']=='HOLD' and report['overlap_violations']==0
            and handling.get('hold')=='PASS' and handling.get('paused') is True
            and report['physical_grasp']=='NOT_RUN' and report['placement_status']=='NOT_RUN'
            and row['teardown']['status']=='PASS' and row['teardown']['forced_termination'] is False,
            'No verified pre-grasp timing stop and clean teardown')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('suite-dir','m4-batch-dir','left-report','right-report','m5f-dir','plan-dir','out'):
        parser.add_argument('--'+name, type=Path,required=True)
    parser.add_argument('--prior',type=Path,action='append',default=[])
    args=parser.parse_args()
    args.profile='held-out'
    frozen=freeze(args,False)
    plan=args.plan_dir/'plan.json'
    require(os.environ.get('DISPLAY') and batch.read(plan)==frozen,'Missing display or original plan differs')
    original=frozen['cases']
    inputs=frozen['inputs']
    inputs[str(plan)]=batch.sha(plan)
    retained=[]
    for folder in [args.plan_dir/'runs',*args.prior]:
        manifest=folder/'manifest.json'
        summary=folder/'summary.json'
        audit(summary)
        archive=batch.read(manifest)
        previous=batch.read(summary)
        require(archive['cases']==original[len(retained):] and previous['status']=='FAIL'
                and 'error' not in previous and archive['ros_domain_id']==frozen['ros_domain_id']
                and archive['environment']==frozen['environment']
                and all(archive['inputs'].get(k)==v for k,v in inputs.items())
                and all(batch.sha(k)==v for k,v in archive['inputs'].items()),
                'Prior evidence, runtime or schedule differs')
        stopped=False
        for row in previous['cases']:
            if stopped:
                require(row['status']=='NOT_RUN','Invalid tail')
                continue
            path=row['report_path']
            report=batch.read(path)
            if row['status']=='FAIL':
                stop_proof(row, report)
                stopped=True
            else:
                require(row['status']=='PASS' and not batch.check_episode(
                    report,row,frozen,checkpoint='matched-episode'),'Earlier pass differs')
            retained.append(row)
            inputs[path]=row['report_sha256']
        require(stopped and len(retained)<len(original),'Missing stop or no outstanding cases')
        inputs[str(manifest)]=batch.sha(manifest)
        inputs[str(summary)]=batch.sha(summary)
    for path in [Path(__file__),Path(__file__).with_name('report.py')]:
        inputs[str(path)]=batch.sha(path)
    frozen.update(checkpoint='supplemental-coverage',cases=original[len(retained):])
    status=batch.run(args,frozen,args.out,execute=execute,summarize=lambda rows:{})
    rows=retained+batch.read(args.out/'summary.json')['cases']
    batch.write_json(args.out/'cumulative.json',dict(status='FAIL',cases=rows,**comparison(rows)))
    print('Supplement exit',status,'Original gate FAIL')
    return 1


if __name__=='__main__':
    raise SystemExit(main())
