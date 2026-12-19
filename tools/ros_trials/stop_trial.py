"""Verify the failing episode and its safe stop without overriding the failure."""
from argparse import Namespace
from pathlib import Path
import sys
from trial import launch, freeze, batch, require, HERE, TOOLS

out = Path(sys.argv[1]).resolve()
out.mkdir(parents=True)
root = Path('results/selector-02').resolve()
args = Namespace(suite_dir=root/'suite',m4_batch_dir=Path('results/validation-04/m4').resolve(),
                 left_report=root/'left/summary.json',right_report=root/'right/summary.json',
                 m5f_dir=root/'m5f-04',profile='inbound',headless=True,plan_dir=out)
plan = freeze(args,True)
case, = [c for c in plan['cases'] if c['control_mode']=='recovery' and c['fixture']=='green_clear']
for name in ('outage.py','trial.py','recovery.py','stop_trial.py'):
    plan['inputs'][str(HERE/name)] = batch.sha(HERE/name)
batch.write_json(out/'inputs.json',plan)
folder = out/'exercise'
try:
    launch(args,case,folder,'outage',TOOLS/'control_comparison/held_out.launch.py',HERE/'outage.py')
except (ValueError,RuntimeError) as error:
    print(error)
else:
    raise RuntimeError('A sustained outage must not sort')
report = batch.read(folder/'result/summary.json')
proof = batch.read(folder/'result/outage.json')
handling = report['failure_handling']
trace = batch.read(folder/'result/physical-trace.json')
teardown = batch.read(folder/'teardown.json')
require(report['status']=='FAIL' and 'stale or future target feedback' in report['error']
        and report['final_owner']=='HOLD' and report['overlap_violations']==0
        and report['physical_grasp']==report['placement_status']=='NOT_RUN'
        and handling['hold']=='PASS' and handling['paused'] is True
        and teardown['status']=='PASS' and not teardown['forced_termination']
        and proof['zeros'] and len(proof['withheld'])>=2 and trace
        and all(max(row['left_force_N'],row['right_force_N'])<.1 for row in trace),
        'Missing safe precontact stop evidence')
require(all(batch.sha(path)==sha for path,sha in plan['inputs'].items()),'Changed inputs')
batch.write_json(out/'verified.json',dict(negative_test='PASS',episode_status=report['status'],
    error=report['error'],interruption=proof,final_owner='HOLD',paused=True,overlaps=0,
    contact_samples=len(trace),report_sha256=batch.sha(folder/'result/summary.json')))
