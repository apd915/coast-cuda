#!/usr/bin/env python3
"""Stream a .cvms recording as if it were the live LiDAR.

Publishes each recorded scan as sensor_msgs/PointCloud2 on /livox/lidar (frame livox_frame) at a
fixed rate, looping, so voxelmap_live processes exactly the same scans every run. That makes
head-to-head comparisons fair: run the GPU-only demo, then the CPU-only demo, on identical data.

The recording stores what update_from_scan received: the sensor origin and the returns in world
NED. They are converted back to the sensor's FLU frame (relative to the origin, identity
attitude), i.e. what the Livox driver would have published; voxelmap_live's preprocessing then
reproduces the recorded points when given the same sensor pose (the default [0, 0, -1] matches
the recordings made with voxelmap_live's README command).

    python3 tools/replay_lidar.py results/bench_room.cvms [--rate 10] [--once]

Usually started by launch/voxelmap_demo.launch.py replay:=results/bench_room.cvms.
"""
import argparse
import struct

import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import create_cloud_xyz32
from std_msgs.msg import Header


def load_cvms(path):
    """List of (origin, hits) arrays from a .cvms file (see common/scan_io.hpp)."""
    with open(path, 'rb') as f:
        data = f.read()
    if data[:4] != b'CVMS':
        raise ValueError(f'{path} is not a .cvms recording')
    _version, count = struct.unpack_from('<II', data, 4)
    off, scans = 12, []
    for _ in range(count):
        origin = np.frombuffer(data, '<f8', 3, off)
        off += 24
        (n,) = struct.unpack_from('<I', data, off)
        off += 4
        hits = np.frombuffer(data, '<f8', 3 * n, off).reshape(n, 3)
        off += 24 * n
        scans.append((origin, hits))
    return scans


class ReplayLidar(Node):
    def __init__(self, scans, rate, once, topic, frame):
        super().__init__('replay_lidar')
        self.frame = frame
        self.once = once
        self.i = 0
        # NED offsets from the sensor -> FLU (x forward, y left, z up): negate y and z.
        self.clouds = [np.stack([h[:, 0] - o[0], -(h[:, 1] - o[1]), -(h[:, 2] - o[2])], 1)
                       .astype(np.float32) for o, h in scans]
        self.pub = self.create_publisher(PointCloud2, topic, 10)
        self.create_timer(1.0 / rate, self.tick)
        self.get_logger().info(f'Replaying {len(self.clouds)} scans on {topic} at {rate:g} Hz'
                               f'{"" if once else ", looping"}')

    def tick(self):
        if self.i >= len(self.clouds):
            if self.once:
                self.get_logger().info('End of recording')
                raise SystemExit
            self.i = 0
        header = Header()
        header.stamp = self.get_clock().now().to_msg()
        header.frame_id = self.frame
        self.pub.publish(create_cloud_xyz32(header, self.clouds[self.i]))
        self.i += 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('recording')
    ap.add_argument('--rate', type=float, default=10.0, help='scans per second (10)')
    ap.add_argument('--once', action='store_true', help='stop at the end instead of looping')
    ap.add_argument('--topic', default='/livox/lidar')
    ap.add_argument('--frame', default='livox_frame')
    args, ros_args = ap.parse_known_args()
    rclpy.init(args=ros_args)
    node = ReplayLidar(load_cvms(args.recording), args.rate, args.once, args.topic, args.frame)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, SystemExit):
        pass
    node.destroy_node()
    rclpy.try_shutdown()


if __name__ == '__main__':
    main()
