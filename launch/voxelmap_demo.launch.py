"""Live demo: Livox Mid-360 -> voxel map (GPU and/or CPU), optionally shown in RViz.

    ros2 launch launch/voxelmap_demo.launch.py                       # GPU only, timings in the terminal
    ros2 launch launch/voxelmap_demo.launch.py rviz:=true            # + RViz on this machine
    ros2 launch launch/voxelmap_demo.launch.py cpu:=true             # GPU and CPU on the same scans
    ros2 launch launch/voxelmap_demo.launch.py gpu:=false cpu:=true  # CPU only
    ros2 launch launch/voxelmap_demo.launch.py publish:=true         # publish for RViz on another machine

Arguments:
    gpu, cpu       which map implementations run on every scan (default: gpu only)
    rviz           start RViz with launch/voxelmap_demo.rviz (implies publish)
    publish        publish /voxelmap/* topics and the timing label (default: same as rviz)
    driver         start the Livox driver too (default true; false if it already runs)
    memory_mode    GPU memory mode: explicit | zerocopy | managed
    sensor_position_ned, sensor_rpy_deg   static LiDAR pose (NED metres, degrees)
    build_dir      where voxelmap_live was built (default: <repo>/build)

Needs ROS 2 and ~/livox_ws sourced. The map is published in a "ned" frame, attached to RViz's
"map" frame by a static transform so it shows right side up.
"""
import os

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, IncludeLaunchDescription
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
             '-p', ['memory_mode:=', arg('memory_mode')],
             '-p', ['sensor_position_ned:=', arg('sensor_position_ned')],
             '-p', ['sensor_rpy_deg:=', arg('sensor_rpy_deg')]],
        output='screen')

    return LaunchDescription([
        DeclareLaunchArgument('gpu', default_value='true'),
        DeclareLaunchArgument('cpu', default_value='false'),
        DeclareLaunchArgument('rviz', default_value='false'),
        DeclareLaunchArgument('publish', default_value=''),
        DeclareLaunchArgument('driver', default_value='true'),
        DeclareLaunchArgument('memory_mode', default_value='explicit'),
        DeclareLaunchArgument('sensor_position_ned', default_value='[0.0, 0.0, -1.0]'),
        DeclareLaunchArgument('sensor_rpy_deg', default_value='[0.0, 0.0, 0.0]'),
        DeclareLaunchArgument('build_dir', default_value=os.path.join(REPO, 'build')),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(HERE, 'mid360_pointcloud.launch.py')),
            condition=IfCondition(arg('driver'))),

        node,

        # RViz's "map" frame is z-up (ENU); the voxel map is NED. A 180 deg rotation about
        # (1, 1, 0)/sqrt(2) takes NED x (north) -> map y, NED y (east) -> map x, NED z (down) -> -z.
        Node(package='tf2_ros', executable='static_transform_publisher', name='map_to_ned',
             arguments=['--qx', '0.7071067811865476', '--qy', '0.7071067811865476',
                        '--qz', '0', '--qw', '0', '--frame-id', 'map', '--child-frame-id', 'ned'],
             condition=IfCondition(publish)),

        Node(package='rviz2', executable='rviz2', name='rviz2',
             arguments=['-d', os.path.join(HERE, 'voxelmap_demo.rviz')],
             condition=IfCondition(rviz)),
    ])
