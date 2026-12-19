"""Three-bin station with the M4D camera, planning, Servo and ownership nodes."""
import importlib.util
import json
from pathlib import Path
import sys
from ament_index_python.packages import get_package_prefix, get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, Shutdown, TimerAction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def setup(context):
    sys.path.insert(0,str(Path(get_package_prefix('sorting_supervisor'))/'lib/sorting_supervisor'))
    from m4a_common import share
    from classifier_core import digest
    case = json.loads(Path(LaunchConfiguration('case_file').perform(context)).read_text())
    for name,expected in case['inputs'].items():
        if digest(Path(name))!=expected:
            raise ValueError(f'Changed station input {name}')
    folder = Path(case['inspection_dir'])
    scene = Path(case['scene'])
    source = share('sorting_supervisor')/'launch/panda_m4a.launch.py'
    spec = importlib.util.spec_from_file_location('base_launch',source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    headless = 'false' if case['viewer'] else LaunchConfiguration('headless').perform(context)
    base = module.build_nodes(scene.parent,'red',headless)
    control = share('sorting_control')/'config'
    controllers = str(share('sorting_description')/'config/panda_controllers.yaml')
    common = dict(output='screen')
    sim = Node(package='mujoco_ros2_control',executable='ros2_control_node',on_exit=Shutdown(),
               parameters=[controllers,str(control/'wrist_sensor.yaml'),str(folder/'camera_plugins.yaml'),
                           {'use_sim_time':True,'mujoco_plugins.camera_evidence.enable_evaluator':True}],**common)
    settings = {'use_sim_time':True,'produce_station':True}
    targets = ('/sorting/targets','/sorting/m4c/targets')
    scene_node = Node(package='sorting_control',executable='camera_sort_scene.py',
                      parameters=[settings],remappings=[targets],**common)
    gate = Node(package='sorting_control',executable='arm_command_gate.py',
                parameters=[str(control/'ownership.yaml'),dict(settings,planning_scene_service='/get_planning_scene',
                            preserve_hold_reference=True)],**common)
    localizer = Node(package='sorting_perception',executable='handle_localizer.py',
        parameters=[dict(use_sim_time=True,timing_trace=True,process_period_s=.002,
                         camera_config=str(folder/'cameras.yaml'),localization_config='m3b_localization.yaml')],**common)
    tracker = Node(package='sorting_supervisor',executable='m4d_filter.py',
        parameters=[dict(use_sim_time=True,timing_trace=True,filter_config=str(folder/'filter.yaml'))],
        remappings=[targets,('/sorting/perception/filter_status','/sorting/m4c/filter_status'),
                    ('/sorting/perception/filter_timing','/sorting/m4c/filter_timing')],**common)
    return [base[0],sim,*base[2:5],scene_node,TimerAction(period=2.5,actions=[gate,localizer,tracker])]


def generate_launch_description():
    return LaunchDescription([DeclareLaunchArgument('suite_dir'),DeclareLaunchArgument('case_file'),
                              DeclareLaunchArgument('headless',default_value='true'),OpaqueFunction(function=setup)])
