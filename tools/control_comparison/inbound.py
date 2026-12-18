"""Camera-guided pickup along the middle of the table, moving toward the Panda."""
from pathlib import Path
import xml.etree.ElementTree as ET

SPEED = -.002
TRIGGER = .548
EXIT = .48


def configure(config):
    config.update(belt_speed_m_s=SPEED, assess_trigger_x_m=.615, capture_trigger_x_m=TRIGGER, exit_x_m=EXIT,
                  entry_wait_sim_s=98.0, entry_wait_wall_s=115.0)


def inbound_cases(cases):
    # The M5F late fixtures start at x=.73. Their physical arrival is now early.
    chosen = []
    for case in cases:
        if case['arrival'] == 'late' and case['fixture'] in ('red_clear', 'green_clear'):
            chosen.append(dict(case, inbound=True, expected_action='PICK_PLACE',
                               expected_path='direct', baseline=None))
    if {r['fixture'] for r in chosen} != {'red_clear', 'green_clear'} or len(chosen) != 2:
        raise ValueError('Both far-end clear scenes required')
    return chosen


def inbound_variant(case, folder):
    source = Path(case['source_scene'])
    tree = ET.parse(source)
    props_name = 'props-'+case['fixture'].split('_')[0]+'.xml'
    include, = [e for e in tree.findall('include') if Path(e.get('file')).name == props_name]
    props = ET.parse(include.get('file'))
    tray = props.find(".//body[@name='tray']")
    if list(map(float, tray.get('pos').split())) != [.73, 0., .307]:
        raise ValueError('Unexpected inbound start')
    # Retain the single physical support and belt contact pair. Contrasting
    # table shoulders distinguish the centered belt without changing collisions.
    support = props.find(".//body[@name='stationary_support']")
    for side in (-1, 1):
        ET.SubElement(support, 'geom', name='shoulder_'+str(side), type='box',
                      pos=f'.65 {side*.205} .3001', size='.35 .045 .0001',
                      rgba='.49 .52 .54 1', contype='0', conaffinity='0', mass='0')
    custom = ET.SubElement(tree.getroot(), 'custom')
    ET.SubElement(custom, 'numeric', name='inbound_conveyor', data='1')
    include.set('file', str(folder / props_name))
    return {folder / props_name: ET.tostring(props.getroot()),
            folder / source.name: ET.tostring(tree.getroot())}


def verify_inbound(transport, start_ns, close_ns):
    supported = [r for r in transport if start_ns+1_000_000_000 <= round(r['sim_time']*1e9) < close_ns
                 and r['support_force_N'] > .5]
    if len(supported) < 10:
        raise ValueError('Missing inbound observations')
    start = supported[0]['tray_xyz'][0]
    end = supported[-1]['tray_xyz'][0]
    if not (.72 < start < .74 and EXIT < end < TRIGGER and start-end > .17
            and all(abs(r['tray_xyz'][1]) < .02 and r['tray_vx_m_s'] < 0 for r in supported)):
        raise ValueError('Tray did not approach the Panda along the centerline')
    return dict(status='PASS', start_x_m=start, closure_x_m=end, travel_m=start-end)
