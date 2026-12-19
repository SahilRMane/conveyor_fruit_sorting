"""Audit a complete held-out run and export a portable record without host paths."""
import argparse
import hashlib
import json
from pathlib import Path

from report import audit, checked, FIELDS


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(folder):
    folder = folder.resolve()
    runs = folder / 'runs'
    path = runs / 'summary.json'
    metrics = audit(path)
    summary = json.loads(path.read_text())
    manifest = checked(runs / 'manifest.json', summary['manifest_sha256'])
    plan_path = folder / 'plan.json'
    plan = checked(plan_path, manifest['inputs'][str(plan_path)])
    expected = dict(plan, inputs={**plan['inputs'], str(plan_path): digest(plan_path)})
    require(expected == manifest and summary['checkpoint'] == manifest['checkpoint'] == 'matched-held-out',
            'Run differs from the frozen held-out plan')
    for name, sha in manifest['inputs'].items():
        require(digest(Path(name)) == sha, f'Input changed: {name}')
    require(summary['status'] == 'PASS' and summary['planned_episodes'] == summary['successful_episodes'] == 33
            and summary['failed_episodes'] == summary['not_run_episodes'] == summary['safe_policy_misses'] == 0
            and summary['matched_sort_count'] == 5, 'Incomplete comparison')
    rows = []
    groups = {}
    for i, row in enumerate(summary['cases'], 1):
        report = checked(row['report_path'], row['report_sha256'])
        require(row['status'] == 'PASS' and report['acceptance_passed'] is True
                and row['index'] == report['case_index'] == i
                and report['camera_only'] is True and report['final_hold_status'] == 'PASS'
                and all(report[key]['status'] == 'PASS' for key in
                        ('inspection_isolation', 'pickup_isolation', 'reset', 'timing'))
                and all(report[key] == row[key] for key in
                        ('control_mode', 'condition_id', 'scene_sha256', 'action', 'placement_status',
                         'physical_grasp', 'final_owner', 'overlap_violations', 'final_reset_status'))
                and not row['teardown']['forced_termination'], f'Episode {i} did not verify')
        if row['action'] == 'PICK_PLACE':
            target = {'red_fruit': 'bin_a', 'green_fruit': 'bin_b'}[row['expected_class']]
            require(row['physical_grasp'] == row['placement_status'] == 'PASS'
                    and report['physical']['selected_bin'] == row['selected_bin'] == target
                    and report['wrist_timing']['status'] == 'PASS', f'Placement {i} did not verify')
        else:
            require(row['action'] == 'PASS' and row['selected_bin'] is None, f'Unexpected action {i}')
        group = (row['condition_id'], row['scene_sha256'], row['appearance_seed'])
        groups.setdefault(group, set()).add(row['control_mode'])
        record = {key: row.get(key) for key in (
            'index','condition_id','control_mode','appearance_seed','scene_sha256','expected_action',
            'action','selected_view','selected_bin','physical_grasp','placement_status','final_owner',
            'overlap_violations','final_reset_status','recovery_attempts','status','report_sha256',*FIELDS)}
        record['max_delivery_ms'] = 1000*report['timing']['maximum_delivery_age_s']
        rows.append(record)
    require(len(groups) == 11 and all(modes == {'baseline','predictive','recovery'}
                                      for modes in groups.values()), 'Unmatched conditions')
    return dict(plan_sha256=digest(plan_path), summary_sha256=digest(path),
                environment=manifest['environment'], headless=manifest['headless'],
                input_count=len(manifest['inputs']), metrics=metrics, episodes=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    parser.add_argument('out', type=Path)
    args = parser.parse_args()
    evidence = verify(args.folder)
    args.out.write_text(json.dumps(evidence, indent=2, allow_nan=False)+'\n')
    print(f"Verified {len(evidence['episodes'])} episodes and {evidence['input_count']} inputs")
