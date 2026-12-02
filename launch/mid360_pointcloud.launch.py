"""Livox Mid-360 driver publishing sensor_msgs/PointCloud2 on /livox/lidar, without RViz.

Same settings as livox_ros_driver2's rviz_MID360s_launch.py (MID360s_config.json, 10 Hz,
xfer_format 0 = PointCloud2, the format COAST's lidar_preprocessor and voxelmap_live expect),
minus the RViz window, which would compete with the benchmark for CPU and GPU.

    ros2 launch launch/mid360_pointcloud.launch.py
"""
import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(get_package_share_directory('livox_ros_driver2'),
                          'config', 'MID360s_config.json')
    return LaunchDescription([
        Node(
            package='livox_ros_driver2',
            executable='livox_ros_driver2_node',
            name='livox_lidar_publisher',
            output='screen',
            parameters=[{
                'xfer_format': 0,        # 0 = PointCloud2, 1 = Livox CustomMsg
                'multi_topic': 0,
                'data_src': 0,
                'publish_freq': 10.0,
                'output_data_type': 0,
                'frame_id': 'livox_frame',
                'user_config_path': config,
                'cmdline_input_bd_code': 'livox0000000001',
            }],
        ),
    ])
