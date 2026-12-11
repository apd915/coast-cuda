"""Live demo: Livox Mid-360 -> voxel map (GPU and/or CPU), optionally shown in RViz.

    ros2 launch launch/voxelmap_demo.launch.py                       # GPU only, timings in the terminal
    ros2 launch launch/voxelmap_demo.launch.py rviz:=true            # + RViz on this machine
    ros2 launch launch/voxelmap_demo.launch.py cpu:=true             # GPU and CPU on the same scans
    ros2 launch launch/voxelmap_demo.launch.py gpu:=false cpu:=true  # CPU only
    ros2 launch launch/voxelmap_demo.launch.py publish:=true         # publish for RViz on another machine
    ros2 launch launch/voxelmap_demo.launch.py rviz:=true replay:=results/bench_room.cvms   # recorded scans

Arguments:
    gpu, cpu       which map implementations run on every scan (default: gpu only)
    rviz           start RViz with launch/voxelmap_demo.rviz (implies publish)
    publish        publish /voxelmap/* topics and the timing label (default: same as rviz)
    show           whose map RViz shows when both run: gpu (default) or cpu
    phases         time each phase and print a CPU-vs-GPU table on Ctrl-C (default true)
    driver         start the Livox driver too (default true; false if it already runs)
    replay         path to a .cvms recording: stream it as the LiDAR (10 Hz, looping) instead of
                   starting the driver, so separate runs (e.g. gpu-only, then cpu-only) see
                   exactly the same scans. Relative paths are taken from the repository root.
    memory_mode    GPU memory mode: explicit | zerocopy | managed
    resolution, inflation, heat, window   map size, metres (default 0.5, 0.79, 1.0, 15 as in COAST);
                   RViz draws boxes of `resolution`. Fine example for a small room:
                   resolution:=0.05 inflation:=0.12 heat:=0.25 window:=5
    queue_depth    scans queued while one is processed (default 2: skip stale scans when slow)
    sensor_position_ned, sensor_rpy_deg   static LiDAR pose (NED metres, degrees)
    build_dir      where voxelmap_live was built (default: <repo>/build)

Needs ROS 2 and ~/livox_ws sourced. The map is published in a "ned" frame, attached to RViz's
"map" frame by a static transform so it shows right side up.
"""
import os
import tempfile

from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription,
                            OpaqueFunction)
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration, PythonExpression
from launch_ros.actions import Node

HERE = os.path.dirname(os.path.realpath(__file__))
REPO = os.path.dirname(HERE)


def generate_launch_description():
    arg = LaunchConfiguration
    rviz = arg('rviz')
    # publish defaults to rviz: publishing only makes sense if something displays it.
    publish = PythonExpression(["'", arg('publish'), "' == 'true' or ('", arg('publish'),
                                "' == '' and '", rviz, "' == 'true')"])

    node = ExecuteProcess(
        cmd=[[arg('build_dir'), '/voxelmap_live'], '--ros-args',
             '-p', ['gpu:=', arg('gpu')],
             '-p', ['cpu:=', arg('cpu')],
             '-p', ['publish:=', publish],
             '-p', ['publish_source:=', arg('show')],
             '-p', ['phase_table:=', arg('phases')],
             '-p', ['memory_mode:=', arg('memory_mode')],
             '-p', ['sensor_position_ned:=', arg('sensor_position_ned')],
             '-p', ['sensor_rpy_deg:=', arg('sensor_rpy_deg')],
             '-p', ['voxel_resolution:=', arg('resolution')],
             '-p', ['inflation_radius:=', arg('inflation')],
             '-p', ['heat_radius:=', arg('heat')],
             '-p', ['map_window_radius:=', arg('window')],
             '-p', ['queue_depth:=', arg('queue_depth')]],
        output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('gpu', default_value='true'),
        DeclareLaunchArgument('cpu', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('publish', default_value=''),
        DeclareLaunchArgument('show', default_value='gpu'),
        DeclareLaunchArgument('replay', default_value=''),
        DeclareLaunchArgument('phases', default_value='true'),
        DeclareLaunchArgument('driver', default_value='true'),
        DeclareLaunchArgument('memory_mode', default_value='explicit'),
        DeclareLaunchArgument('sensor_position_ned', default_value='[0.0, 0.0, -1.0]'),
        DeclareLaunchArgument('sensor_rpy_deg', default_value='[0.0, 0.0, 0.0]'),
        DeclareLaunchArgument('build_dir', default_value=os.path.join(REPO, 'build')),
        DeclareLaunchArgument('resolution', default_value='0.5'),
        DeclareLaunchArgument('inflation', default_value='0.79'),
        DeclareLaunchArgument('heat', default_value='1.0'),
        DeclareLaunchArgument('window', default_value='15.0'),
        DeclareLaunchArgument('queue_depth', default_value='2'),

        # The live LiDAR, unless a recording is replayed instead.
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(HERE, 'mid360_pointcloud.launch.py')),
            condition=IfCondition(PythonExpression(
                ["'", arg('driver'), "' == 'true' and '", arg('replay'), "' == ''"]))),
        OpaqueFunction(function=start_replay),

        node,

        # RViz's "map" frame is z-up (ENU); the voxel map is NED. A 180 deg rotation about
        # (1, 1, 0)/sqrt(2) takes NED x (north) -> map y, NED y (east) -> map x, NED z (down) -> -z.
        Node(package='tf2_ros', executable='static_transform_publisher', name='map_to_ned',
             arguments=['--qx', '0.7071067811865476', '--qy', '0.7071067811865476',
                        '--qz', '0', '--qw', '0', '--frame-id', 'map', '--child-frame-id', 'ned'],
             condition=IfCondition(publish)),

        OpaqueFunction(function=start_rviz),
    ])


def start_rviz(context):
    """RViz with voxelmap_demo.rviz, its voxel boxes resized to the map's resolution."""
    if LaunchConfiguration('rviz').perform(context).lower() != 'true':
        return []
    res = float(LaunchConfiguration('resolution').perform(context))
    with open(os.path.join(HERE, 'voxelmap_demo.rviz')) as f:
        layout = f.read().replace('Size (m): 0.5', f'Size (m): {res}')
    out = tempfile.NamedTemporaryFile('w', suffix='.rviz', prefix='voxelmap_demo_', delete=False)
    out.write(layout)
    out.close()
    return [Node(package='rviz2', executable='rviz2', name='rviz2', arguments=['-d', out.name])]


def start_replay(context):
    """tools/replay_lidar.py streaming the recording given as replay:=..., if any."""
    path = LaunchConfiguration('replay').perform(context)
    if not path:
        return []
    if not os.path.isabs(path):
        path = os.path.join(REPO, path)
    if not os.path.isfile(path):
        raise RuntimeError(f'replay: {path} does not exist')
    return [ExecuteProcess(cmd=['python3', os.path.join(REPO, 'tools', 'replay_lidar.py'), path],
                           output='screen')]
