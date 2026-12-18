"""Audit archived episode hashes and summarize all attempts without pooling them."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean

FIELDS = ('tracking_rms_mm','tracking_p95_mm','closure_xy_mm','command_compute_us_p95',
          'interception_s','saturation_fraction','camera_age_ms_p95','sigma_xy_mm_p95')


def checked(path, expected):
    data = Path(path).read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f'Changed evidence: {path}')
    return json.loads(data)


def audit(path):
    summary = json.loads(path.read_text())
    manifest = checked(path.parent/'manifest.json',summary['manifest_sha256'])
    rows = summary['cases']
    if len(rows) != summary['planned_episodes']:
        raise ValueError('Missing episodes')
    for row, case in zip(rows,manifest['cases'],strict=True):
        if not case.items() <= row.items():
            raise ValueError('Condition changed')
        if 'report_path' in row:
            report = checked(row['report_path'],row['report_sha256'])
            if row['status']=='PASS':
                if (report['status']!='PASS' or report['final_owner']!='HOLD'
                        or report['overlap_violations']!=0 or report['final_reset_status']!='PASS'
                        or row['teardown']['status']!='PASS' or report['action']!=case['expected_action']):
                    raise ValueError('Inconsistent successful outcome')
        elif row['status']=='PASS':
            raise ValueError('Unverified success')
    result = {}
    for mode in ('baseline','predictive','recovery'):
        trials=[r for r in rows if r.get('control_mode','baseline')==mode]
        if not trials:
            continue
        ok=[r for r in trials if r['status']=='PASS']
        sorts=[r for r in ok if r['action']=='PICK_PLACE']
        result[mode]=dict(planned=len(trials),passed=len(ok),
                          failed=sum(r['status']=='FAIL' for r in trials),
                          not_run=sum(r['status']=='NOT_RUN' for r in trials),
                          verified_sorts=len(sorts),verified_exits=len(ok)-len(sorts),
                          recoveries=sum(r['recoveries'] for r in sorts),
                          **{k:mean(r[k] for r in sorts) if sorts else None for k in FIELDS})
    return dict(status=summary['status'],manifest_sha256=summary['manifest_sha256'],modes=result)


def plot(summaries, output):
    import matplotlib.pyplot as plt
    groups=[(key,value['modes']) for key,value in summaries.items()
            if value['status']=='PASS' and len(value['modes'])==3]
    if not groups:
        return
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,key,title in zip(axes,('tracking_rms_mm','closure_xy_mm'),
                            ('Camera tracking RMS','Physical closure error')):
        for i,(mode,color) in enumerate(zip(('baseline','predictive','recovery'),('#125569','#269573','#cc6125'))):
            ax.bar([j+.24*(i-1) for j in range(len(groups))],
                   [v[mode][key] for _,v in groups],width=.22,label=mode,color=color)
        ax.set_xticks(range(len(groups)),[k for k,_ in groups])
        ax.set_ylabel('Mean per verified sort (mm)')
        ax.set_title(title)
        ax.spines[['right','top']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.savefig(output,dpi=150)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path)
    parser.add_argument('batches',type=Path,nargs='+')
    args=parser.parse_args()
    args.out.mkdir(parents=True)
    data={}
    for folder in args.batches:
        key=folder.parent.name if folder.name=='runs' else folder.name
        if key in data:
            raise ValueError('Use unique run names')
        data[key]=audit(folder/'summary.json')
    (args.out/'metrics.json').write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    plot(data,args.out/'comparison.png')
