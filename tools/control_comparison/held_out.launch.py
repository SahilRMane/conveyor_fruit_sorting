"""Use the checked M4D graph with an appearance-only scene substitution."""
import importlib.util
from pathlib import Path
import sys
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, TimerAction
from launch.substitutions import LaunchConfiguration

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / 'M5D-live-selector')]
from conditions import variant
from inbound import inbound_variant
from prepare_m5d import load_case, read, require, sha


def setup(context):
    case = read(LaunchConfiguration('case_file').perform(context))
    right = case['fixture'] == 'green_right_reveal'
    suite, source = load_case(Path(LaunchConfiguration('suite_dir').perform(context)),
                              'right' if right else 'left')
    fixture = source['fixture'] if right else case['fixture']
    label = fixture.split('_')[0]
    paths = read(Path(suite['preflight']) / 'inspection/preflight.json')['scene_paths']
    base = source['scene'] if right else paths[fixture + ':' + case['arrival']]
    scene = Path(case['scene'])
    derive = inbound_variant if case.get('inbound') else variant
    require(case['source_scene'] == base and scene.name == f'scene-{label}.xml'
            and sha(scene) == case['scene_sha256']
            and all(p.read_bytes() == data for p, data in derive(case, scene.parent).items()),
            'Unexpected derived scene change')
    headless = LaunchConfiguration('headless').perform(context)
    require(headless in ('true','false'), 'Invalid viewer mode')
    context.launch_configurations.update(preflight_dir=suite['preflight'], fixture=fixture,
                                         arrival=case['arrival'], headless=headless)
    spec = importlib.util.spec_from_file_location('selector_launch', HERE.parent / 'M5D-live-selector/m5d.launch.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    nodes = module.installed_launch('panda_m4d.launch.py').setup(context)
    replacements = module.installed_launch('panda_m4a.launch.py').build_nodes(scene.parent, label, headless)
    for index in (0, 3, 4):
        require(nodes[index].node_executable == replacements[index].node_executable, 'Launch order differs')
        nodes[index] = replacements[index]
    if headless:
        # The first valid target publishes the complete collision scene. Later
        # updates only move existing objects. Give the planning-scene endpoints
        # a discovery window before allowing that first target. The command
        # gate still verifies the actual objects before authorizing motion.
        # Start the gate after Servo has had time to advertise its single
        # output publisher. Its controller and ownership checks stay mandatory.
        delayed = [node for node in nodes if node.node_executable in
                    ('arm_command_gate.py', 'handle_localizer.py', 'm4d_filter.py')]
        require(len(delayed) == 3, 'Expected gate and both tracking nodes')
        nodes = [node for node in nodes if node not in delayed]
        nodes.append(TimerAction(period=2.5, actions=delayed))
    return nodes


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('suite_dir'), DeclareLaunchArgument('case_file'),
                              DeclareLaunchArgument('headless', default_value='false'),
                              OpaqueFunction(function=setup)])
