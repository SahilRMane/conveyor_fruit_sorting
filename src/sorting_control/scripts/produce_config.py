"""Opt-in three-bin station geometry shared by planning and classification."""
from copy import deepcopy

CENTRE_C = (.11, .42, .3059)
ROUTES = {'ripe': 'bin_a', 'raw': 'bin_b', 'rotten': 'bin_c'}
LABELS = [f'{fruit}_{state}' for fruit in ('apple','banana','orange') for state in ROUTES]


def configure_produce(config):
    config['bins']['bin_c'] = dict(deepcopy(config['bins']['bin_a']), index=2, center=list(CENTRE_C))
    config['class_ids'] = list(LABELS)
    config['class_to_bin'] = {label: ROUTES[label.split('_')[1]] for label in LABELS}


def add_bin_c(template):
    objects = template.world.collision_objects
    source = [box for box in objects if box.id.startswith('bin_a_')]
    if len(source) != 5 or any(box.id.startswith('bin_c_') for box in objects):
        raise ValueError('Expected the original five bin A boxes and no bin C')
    floor, = [box for box in source if box.id == 'bin_a_floor']
    origin = floor.primitive_poses[0].position
    for original in source:
        obj = deepcopy(original)
        obj.id = obj.id.replace('bin_a_', 'bin_c_')
        p = obj.primitive_poses[0].position
        p.x += CENTRE_C[0] - origin.x
        p.y += CENTRE_C[1] - origin.y
        objects.append(obj)
