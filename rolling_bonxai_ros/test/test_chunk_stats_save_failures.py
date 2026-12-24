"""The server publishes save failures in chunk_stats, and its 1 s timer retries failed saves once scans stop.

Runs the server node, drives a synthetic sensor along x so chunks leave the window, makes the chunk folder
read-only for a while, then writable again with no more scans.
"""
import os
import shutil
import signal
import subprocess
import tempfile
import time

import pytest
import rclpy
from geometry_msgs.msg import TransformStamped
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rolling_bonxai_msgs.msg import ChunkStats
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from tf2_ros import TransformBroadcaster

NODE_EXE = os.environ.get('RB_SERVER_EXE', '')


def chunk_files(folder):
    return [f for f in os.listdir(folder) if f.endswith('.rbc')]


@pytest.mark.skipif(os.geteuid() == 0, reason='root ignores a read-only folder')
def test_save_failures_published_and_retried_without_scans():
    assert NODE_EXE and os.path.exists(NODE_EXE), 'RB_SERVER_EXE must point to rolling_bonxai_server_node'
    folder = tempfile.mkdtemp(prefix='rb_chunk_stats_')
    params = {
        'frame_id': 'map', 'topic_in': '/rb_test/points', 'qos_reliable': 'true',
        'occupancy.resolution': '0.1', 'sensor_model.max_range': '1.5',
        'rolling.coordinate_system.chunk_size': '2.0', 'rolling.transition_manager.hysteresis_ratio': '0.15',
        'rolling.loading_policy.neighborhood.radius': '1', 'rolling.storage.full_save_folder_path': folder,
        'rolling.flush_interval_sec': '0.0', 'stats.publish_rate': '5.0',
        'stats.publish_occupied_voxels': 'false',
    }
    cmd = [NODE_EXE, '--ros-args'] + sum((['-p', f'{k}:={v}'] for k, v in params.items()), [])
    server = subprocess.Popen(cmd)

    rclpy.init()
    node = rclpy.create_node('rb_chunk_stats_test')
    tfb = TransformBroadcaster(node)
    pub = node.create_publisher(PointCloud2, '/rb_test/points', QoSProfile(depth=50, reliability=ReliabilityPolicy.RELIABLE))
    last = {}
    node.create_subscription(ChunkStats, '/rolling_bonxai/chunk_stats', lambda m: last.update(msg=m), 10)
    # a ring of returns 1 m around the sensor
    ring = [(c, s, 0.0) for c, s in ((1, 0), (0, 1), (-1, 0), (0, -1), (0.7, 0.7), (-0.7, 0.7), (0.7, -0.7), (-0.7, -0.7))]

    def spin(seconds):
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            rclpy.spin_once(node, timeout_sec=0.05)

    def drive(x0, x1, step=0.25):
        x = x0
        while x <= x1:
            stamp = node.get_clock().now().to_msg()
            t = TransformStamped()
            t.header.stamp = stamp
            t.header.frame_id = 'map'
            t.child_frame_id = 'rb_test_sensor'
            t.transform.translation.x = x
            t.transform.translation.y = 0.3
            t.transform.translation.z = 0.3
            t.transform.rotation.w = 1.0
            tfb.sendTransform(t)
            spin(0.03)
            cloud = point_cloud2.create_cloud_xyz32(t.header, ring)
            cloud.header.frame_id = 'rb_test_sensor'
            pub.publish(cloud)
            spin(0.07)
            x += step

    def wait_for(pred, timeout):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            spin(0.2)
            if 'msg' in last and pred(last['msg']):
                return True
        return False

    try:
        assert wait_for(lambda m: True, 15.0), 'no chunk_stats from the server'
        assert pub.get_subscription_count() > 0 or wait_for(lambda m: pub.get_subscription_count() > 0, 10.0)

        # 1. folder writable: chunks that leave the window are saved
        drive(0.0, 12.0)
        assert wait_for(lambda m: m.active_chunk_count > 0 and m.pending_save_count == 0, 10.0)
        saved_before = len(chunk_files(folder))
        assert saved_before > 0
        assert last['msg'].save_failures == 0

        # 2. folder read-only: saves fail, the counters must show it
        os.chmod(folder, 0o555)
        drive(12.25, 24.0)
        assert wait_for(lambda m: m.save_failures > 0 and m.pending_save_count > 0, 10.0), str(last.get('msg'))
        failures = last['msg'].save_failures
        print(f'read-only: save_failures {failures}, pending {last["msg"].pending_save_count}, files {saved_before}')
        assert len(chunk_files(folder)) == saved_before

        # 3. writable again and no more scans: the 1 s timer writes every pending chunk
        os.chmod(folder, 0o755)
        assert wait_for(lambda m: m.pending_save_count == 0, 20.0), str(last.get('msg'))
        assert last['msg'].save_failures >= failures
        assert len(chunk_files(folder)) > saved_before
        print(f'writable, no scans: pending 0, save_failures {last["msg"].save_failures}, files {len(chunk_files(folder))}')
        assert last['msg'].failed_chunk_count == 0 and last['msg'].load_io_errors == 0
    finally:
        os.chmod(folder, 0o755)
        server.send_signal(signal.SIGINT)
        try:
            code = server.wait(timeout=20)
        except subprocess.TimeoutExpired:
            server.kill()
            code = 'killed'
        node.destroy_node()
        rclpy.shutdown()
        shutil.rmtree(folder, ignore_errors=True)
    assert code == 0
