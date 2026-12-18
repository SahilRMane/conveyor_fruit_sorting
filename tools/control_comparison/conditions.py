"""Frozen experimental design. Only the visual skin changes in held-out scenes."""
import hashlib
import math
from pathlib import Path
import random
import xml.etree.ElementTree as ET

MODES = ('baseline', 'predictive', 'recovery')


def design(cases, held_out):
    # Fixed independent streams for appearance and command order.
    order = random.Random(61403)
    result = []
    for case in sorted(cases, key=lambda row: (row['fixture'], row['arrival'])):
        key = case['fixture'] + '-' + case['arrival']
        seed = int.from_bytes(hashlib.sha256(('release-v1/' + key).encode()).digest()[:4], 'big')
        modes = list(MODES)
        order.shuffle(modes)
        for mode in modes:
            result.append(dict(case, index=len(result)+1, control_mode=mode,
                               condition_id=key, appearance_seed=seed if held_out else None,
                               source_scene=case['scene']))
    return result


def variant(case, folder):
    """Return canonical XML bytes derived from a checked M4D/M5D source."""
    source = Path(case['source_scene'])
    tree = ET.parse(source)
    label = case['fixture'].split('_')[0]
    props_name = f'props-{label}.xml'
    include, = [e for e in tree.findall('include') if Path(e.get('file')).name == props_name]
    props = ET.parse(include.get('file'))
    skin, = props.findall(".//geom[@name='fruit_class_skin']")
    expected = [.8, .08, .08, 1.] if label == 'red' else [.08, .8, .08, 1.]
    if list(map(float, skin.get('rgba').split())) != expected:
        raise ValueError('Unexpected base class cue')
    rng = random.Random(case['appearance_seed'])
    # Disjoint from render_m4b_dataset.cpp, shared by M4B and M5C.
    high, low = rng.uniform(.60, .67), rng.uniform(.12, .15)
    skin.set('rgba', ' '.join(f'{high if c == .8 else low:.6f}' for c in expected[:3]) + ' 1')
    include.set('file', str(folder / props_name))
    return {folder / props_name: ET.tostring(props.getroot()),
            folder / source.name: ET.tostring(tree.getroot())}


def percentile(values, fraction):
    """Nearest rank, including the last sample on short traces."""
    ordered = sorted(values)
    if not ordered or not all(map(math.isfinite, ordered)):
        raise ValueError('Missing or nonfinite measurements')
    return ordered[math.ceil(fraction*len(ordered))-1]


def telemetry(trace):
    times = [s['time_ns'] for s in trace]
    if times != sorted(times):
        raise ValueError('Non-monotone tracking clock')
    result = dict(tracking_samples=len(trace), tracking_duration_s=(times[-1]-times[0])/1e9,
                  saturation_fraction=sum(s['saturated'] for s in trace)/len(trace))
    for key, name, scale in [('camera_capture_age_s', 'camera_age_ms', 1000),
                             ('command_compute_us', 'command_compute_us', 1),
                             ('sigma_xy_m', 'sigma_xy_mm', 1000),
                             ('sigma_velocity_m_s', 'sigma_speed_mm_s', 1000)]:
        values = [s[key]*scale for s in trace]
        if min(values) < 0:
            raise ValueError('Negative telemetry')
        for p in (50, 95):
            result[f'{name}_p{p}'] = percentile(values, p/100)
    result['peak_linear_mm_s'] = percentile([1000*math.hypot(*s['linear_m_s']) for s in trace], 1)
    return result


def metrics(report, mode):
    if report['action'] == 'PASS':
        return {}
    controller = report['controller']
    evidence = controller.get('interception')
    if mode == 'baseline':
        if evidence is not None:
            raise ValueError('Unexpected predictive commands')
        events = []
    else:
        if evidence['mode'] != mode or evidence['commands'] <= 0:
            raise ValueError('Missing predictive commands')
        events = evidence['recoveries']
        if (len(events) > int(mode == 'recovery') or bool(events) != (evidence['brakes'] > 0)
                or any(e['status'] != 'RESUMED' or e['resume_capture_ns'] <= e['capture_ns']
                       or not 0 <= e['elapsed_ns'] < 160_000_000
                       or not 0 <= e['elapsed_wall_ns'] < 160_000_000 for e in events)):
            raise ValueError('Invalid recovery proof')
    pickup = report['physical']['pickup']
    closure = pickup['true_closure_position_error_m']
    if (pickup['status'] != 'PASS' or len(closure) != 3 or not all(map(math.isfinite, closure))
            or math.hypot(*closure[:2]) >= .002 or abs(closure[2]) >= .002):
        raise ValueError('Invalid physical closure evidence')
    trace = [s for s in controller['trace'] if s['phase'] == 'track']
    samples = [s['position_error_m'] for s in trace]
    if any(len(x) != 3 for x in samples):
        raise ValueError('Malformed tracking evidence')
    errors = [math.hypot(*x[:2]) for x in samples]
    if not errors or not all(map(math.isfinite, errors)):
        raise ValueError('Missing tracking evidence')
    phases = {e['phase']: e['time_ns'] for e in controller['events']}
    intercept_s = (phases['close'] - phases['moving_pregrasp']) / 1e9
    if not math.isfinite(intercept_s) or intercept_s <= 0:
        raise ValueError('Invalid contact timing')
    return dict(**telemetry(trace), interception_s=intercept_s, tracking_p50_mm=1000*percentile(errors, .5),
                tracking_p95_mm=1000*percentile(errors, .95),
                recoveries=len(events), closure_xy_mm=1000*math.hypot(*closure[:2]),
                tracking_rms_mm=1000*math.sqrt(sum(x*x for x in errors)/len(errors)))


def comparison(rows):
    groups = {}
    totals = {}
    for mode in MODES:
        trials = [r for r in rows if r['control_mode'] == mode]
        ok = [r for r in trials if r['status'] == 'PASS']
        totals[mode] = dict(planned=len(trials), passed=len(ok),
                            failed=sum(r['status'] == 'FAIL' for r in trials),
                            not_run=sum(r['status'] == 'NOT_RUN' for r in trials),
                            safe_misses=sum(bool(r.get('safe_policy_miss')) for r in trials),
                            scheduled_sorts=sum(r['expected_action'] == 'PICK_PLACE' for r in trials),
                            correct_sorts=sum(r['action'] == 'PICK_PLACE' for r in ok),
                            verified_exits=sum(r.get('action') == 'PASS' and
                                               (r['status'] == 'PASS' or r.get('safe_policy_miss', False)) for r in trials),
                            resumed=sum(r.get('recoveries', 0) for r in ok))
        total = totals[mode]
        observed = [r for r in trials if r.get('selected_bin') is not None]
        wrong = sum(r['selected_bin'] != {'red_fruit': 'bin_a', 'green_fruit': 'bin_b'}[r['expected_class']]
                    for r in observed)
        exits = [r for r in trials if r.get('observed_action', r.get('action')) == 'PASS']
        total.update(wrong_bins=wrong, observed_bins=len(observed),
                     wrong_bin_rate=wrong/len(observed) if observed else None,
                     correct_sort_rate=total['correct_sorts']/total['scheduled_sorts'] if total['scheduled_sorts'] else None,
                     safe_pass_rate=total['verified_exits']/len(exits) if exits else None,
                     reset_passes=sum(r.get('final_reset_status') == 'PASS' for r in trials),
                     hold_passes=sum(r.get('final_hold_status') == 'PASS' for r in trials),
                     physical_grasps=sum(r.get('physical_grasp') == 'PASS' for r in trials),
                     placements=sum(r.get('placement_status') == 'PASS' for r in trials),
                     ownership_reports=sum(r.get('overlap_violations') is not None for r in trials),
                     reported_overlaps=sum(r.get('overlap_violations') or 0 for r in trials),
                     recovery_attempts=sum(r.get('recovery_attempts', 0) for r in trials))
        for row in trials:
            group = groups.setdefault(row['condition_id'], {})
            if mode in group:
                raise ValueError('Duplicate condition')
            group[mode] = row
    deltas, physical = [], []
    for key, group in groups.items():
        if set(group) != set(MODES) or len({(r['scene_sha256'], r['scenario_selection_seed'],
                                            r['appearance_seed']) for r in group.values()}) != 1:
            raise ValueError('Unmatched conditions')
        if all(r['status'] == 'PASS' and 'tracking_rms_mm' in r for r in group.values()):
            physical.append(dict(condition_id=key, **{
                m: group[m]['closure_xy_mm'] - group['baseline']['closure_xy_mm'] for m in MODES[1:]}))
            deltas.append(dict(condition_id=key, **{
                m: group[m]['tracking_rms_mm'] - group['baseline']['tracking_rms_mm'] for m in MODES[1:]}))
    return dict(by_mode=totals, matched_sort_count=len(deltas),
                tracking_delta_vs_baseline_mm=deltas, closure_delta_vs_baseline_mm=physical)
