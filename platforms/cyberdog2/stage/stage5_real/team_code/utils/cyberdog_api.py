#!/usr/bin/env python3
"""ROS 2 control and safety layer for the physical CyberDog 2."""
import math
import threading
import time
import rclpy
from nav_msgs.msg import Odometry
from geometry_msgs.msg import Twist
from protocol.msg import BmsStatus, MotionServoCmd, MotionStatus
from protocol.srv import MotionResultCmd
from rclpy.node import Node

DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"
MOTOR_NORMAL = -2147483648
BMS_FAULT_FIELDS = (
    "charge_over_current", "discharge_over_current", "cell_over_voltage",
    "cell_under_voltage", "cell_volt_abnormal", "mos_over_temp",
    "discharge_short", "fuse", "discharge_over_tmp", "discharge_under_tmp",
    "charge_over_temp", "charge_under_temp", "chg_mos_fault", "dsg_mos_fault",
)

class Pose2D:
    def __init__(self, x=0.0, y=0.0, z=0.0, roll=0.0, pitch=0.0, yaw=0.0):
        self.x = x
        self.y = y
        self.z = z
        self.roll = roll
        self.pitch = pitch
        self.yaw = yaw

def wrap_to_pi(angle):
    return (angle + math.pi) % (2.0 * math.pi) - math.pi

def clamp(value, low, high):
    return max(low, min(high, value))

def quaternion_to_rpy(q):
    sinr = 2.0 * (q.w * q.x + q.y * q.z)
    cosr = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
    roll = math.atan2(sinr, cosr)
    sinp = 2.0 * (q.w * q.y - q.z * q.x)
    pitch = math.copysign(math.pi / 2.0, sinp) if abs(sinp) >= 1.0 else math.asin(sinp)
    siny = 2.0 * (q.w * q.z + q.x * q.y)
    cosy = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return roll, pitch, math.atan2(siny, cosy)

class CyberDogAPI(Node):
    """Publish one direct MotionServoCmd path and gate it with fresh status."""
    def __init__(self, namespace=DEFAULT_NS, minimum_soc=40,
                 virtual_start=(3.086, 7.318, math.radians(90.36))):
        super().__init__("stage5_real_controller")
        self.namespace = namespace.rstrip("/")
        self.minimum_soc = int(minimum_soc)
        self.virtual_start = virtual_start
        self.publisher = self.create_publisher(MotionServoCmd, self.namespace + "/motion_servo_cmd", 10)
        self.zero_twist_publisher = self.create_publisher(
            Twist, self.namespace + "/cmd_vel", 10)
        self.motion_client = self.create_client(
            MotionResultCmd, self.namespace + "/motion_result_cmd")
        self.create_subscription(Odometry, self.namespace + "/odom_out", self._on_odom, 10)
        self.create_subscription(MotionStatus, self.namespace + "/motion_status", self._on_motion, 10)
        self.create_subscription(BmsStatus, self.namespace + "/bms_status", self._on_bms, 10)
        self.lock = threading.RLock()
        self.raw_pose = None
        self.anchor = None
        self.pose_at = 0.0
        self.motion = None
        self.motion_at = 0.0
        self.bms = None
        self.bms_at = 0.0
        self.spin_thread = None
        self.stop_requested = threading.Event()

    def _on_odom(self, msg):
        point = msg.pose.pose.position
        roll, pitch, yaw = quaternion_to_rpy(msg.pose.pose.orientation)
        with self.lock:
            self.raw_pose = Pose2D(point.x, point.y, point.z, roll, pitch, yaw)
            self.pose_at = time.monotonic()
            if self.anchor is None:
                self.anchor = Pose2D(point.x, point.y, point.z, roll, pitch, yaw)

    def _on_motion(self, msg):
        with self.lock:
            self.motion = msg
            self.motion_at = time.monotonic()

    def _on_bms(self, msg):
        with self.lock:
            self.bms = msg
            self.bms_at = time.monotonic()

    def start(self):
        self.spin_thread = threading.Thread(target=rclpy.spin, args=(self,), daemon=True)
        self.spin_thread.start()
        deadline = time.monotonic() + 12.0
        while time.monotonic() < deadline:
            try:
                self.assert_safe(require_normal=True)
                self.get_pose()
                return
            except RuntimeError:
                time.sleep(0.1)
        self.assert_safe(require_normal=True)
        self.get_pose()

    def assert_safe(self, require_normal=False):
        now = time.monotonic()
        with self.lock:
            motion, motion_age = self.motion, now - self.motion_at
            bms, bms_age = self.bms, now - self.bms_at
        if motion is None or motion_age > 1.0:
            raise RuntimeError("motion_status missing or stale")
        allowed = (MotionStatus.NORMAL,) if require_normal else (MotionStatus.NORMAL, MotionStatus.TRANSITIONING)
        if motion.switch_status not in allowed:
            raise RuntimeError("unsafe motion switch_status=%d" % motion.switch_status)
        motor_faults = [value for value in motion.motor_error
                        if value not in (0, MOTOR_NORMAL)]
        if motion.ori_error or motion.footpos_error or motor_faults:
            raise RuntimeError("motion fault ori=%d foot=%d motors=%s" % (
                motion.ori_error, motion.footpos_error, motor_faults))
        if bms is None or bms_age > 3.0:
            raise RuntimeError("bms_status missing or stale")
        if bms.power_wired_charging or bms.power_wp_charging:
            raise RuntimeError("charging must be disconnected")
        if not bms.power_normal:
            raise RuntimeError("BMS power_normal=false")
        if bms.batt_soc < self.minimum_soc:
            raise RuntimeError("battery %d%% below %d%%" % (bms.batt_soc, self.minimum_soc))
        bms_faults = [name for name in BMS_FAULT_FIELDS if getattr(bms, name)]
        if bms_faults:
            raise RuntimeError("BMS faults: %s" % ", ".join(bms_faults))
        if self.stop_requested.is_set():
            raise RuntimeError("operator stop requested")

    def request_stop(self):
        self.stop_requested.set()

    def get_pose(self):
        now = time.monotonic()
        with self.lock:
            raw, anchor, age = self.raw_pose, self.anchor, now - self.pose_at
        if raw is None or anchor is None or age > 0.5:
            raise RuntimeError("odom_out missing or stale")
        sx, sy, syaw = self.virtual_start
        dx, dy = raw.x - anchor.x, raw.y - anchor.y
        rotation = syaw - anchor.yaw
        return Pose2D(
            sx + math.cos(rotation) * dx - math.sin(rotation) * dy,
            sy + math.sin(rotation) * dx + math.cos(rotation) * dy,
            raw.z - anchor.z, raw.roll, raw.pitch,
            wrap_to_pi(syaw + raw.yaw - anchor.yaw))

    def stabilize_and_reset_anchor(self, duration_s=0.6, max_position_span=0.02,
                                   max_yaw_span=math.radians(1.0)):
        """Require stationary odometry, then anchor the virtual course to its last sample."""
        deadline = time.monotonic() + max(0.2, duration_s)
        samples = []
        while time.monotonic() < deadline:
            self.assert_safe(require_normal=True)
            with self.lock:
                raw = self.raw_pose
                age = time.monotonic() - self.pose_at
                if raw is not None:
                    sample = Pose2D(raw.x, raw.y, raw.z, raw.roll, raw.pitch, raw.yaw)
                else:
                    sample = None
            if sample is None or age > 0.5:
                raise RuntimeError("odom_out missing or stale during stability check")
            samples.append(sample)
            time.sleep(0.05)
        if len(samples) < 3:
            raise RuntimeError("not enough odometry samples for stability check")
        xy_span = max(math.hypot(p.x - samples[0].x, p.y - samples[0].y)
                      for p in samples)
        yaw_span = max(abs(wrap_to_pi(p.yaw - samples[0].yaw)) for p in samples)
        if xy_span > max_position_span or yaw_span > max_yaw_span:
            raise RuntimeError("robot/odometry not stationary: span=%.3fm yaw=%.2fdeg" % (
                xy_span, math.degrees(yaw_span)))
        with self.lock:
            self.anchor = samples[-1]
        return xy_span, yaw_span

    def format_pose(self, precision=3):
        p = self.get_pose()
        return ("x={0:.{n}f}, y={1:.{n}f}, z={2:.{n}f}, roll={3:.{n}f}, "
                "pitch={4:.{n}f}, yaw={5:.{n}f}").format(
                    p.x, p.y, p.z, p.roll, p.pitch, p.yaw, n=precision)

    @staticmethod
    def _message(motion_id, vel=None, pos=None, step=None, cmd_type=0):
        msg = MotionServoCmd()
        msg.motion_id = int(motion_id)
        msg.cmd_type = int(cmd_type)
        msg.cmd_source = MotionServoCmd.APP
        msg.value = 2 if pos is not None else 0
        msg.vel_des = [] if vel is None else list(map(float, vel))
        msg.rpy_des = []
        msg.pos_des = [] if pos is None else list(map(float, pos))
        msg.acc_des = []
        msg.ctrl_point = []
        msg.foot_pose = []
        msg.step_height = [] if step is None else list(map(float, step))
        return msg

    def recovery_stand(self, body_height=0.255, settle_s=3.6):
        del body_height
        self.assert_safe(require_normal=True)
        self.official_motion(111, timeout_s=max(20.0, settle_s + 10.0))

    def locomotion_command(self, *, vx, vy, wz, gait_id=26,
                           body_height=0.255, step_height=(0.08, 0.08)):
        del gait_id, body_height
        self.assert_safe(require_normal=False)
        self.publisher.publish(self._message(
            304, (vx, vy, wz), None, step_height,
            cmd_type=MotionServoCmd.SERVO_START))

    def official_motion(self, motion_id, timeout_s=20.0):
        """Run an explicitly selected official motion and wait for completion."""
        self.assert_safe(require_normal=True)
        if not self.motion_client.wait_for_service(timeout_sec=3.0):
            raise RuntimeError("motion_result_cmd service unavailable")
        request = MotionResultCmd.Request()
        request.motion_id = int(motion_id)
        request.cmd_source = MotionResultCmd.Request.APP
        request.duration = 0
        future = self.motion_client.call_async(request)
        start = time.monotonic()
        while not future.done() and time.monotonic() - start < timeout_s:
            time.sleep(0.05)
        if not future.done():
            future.cancel()
            raise RuntimeError("official motion %d service timeout" % motion_id)
        if future.exception() is not None:
            raise RuntimeError("official motion %d service error: %s" % (
                motion_id, future.exception()))
        response = future.result()
        if response is None or not response.result:
            raise RuntimeError("official motion %d rejected code=%s" % (
                motion_id, "?" if response is None else response.code))
        seen = False
        while time.monotonic() - start < timeout_s:
            with self.lock:
                status = self.motion
            if status is not None and status.motion_id == motion_id:
                seen = True
                if status.order_process_bar >= 95:
                    return True
            time.sleep(0.05)
        raise RuntimeError("official motion %d %s within %.1fs" % (
            motion_id, "did not finish" if seen else "was not accepted", timeout_s))

    def wait(self, seconds):
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            if self.stop_requested.is_set():
                raise RuntimeError("operator stop requested")
            time.sleep(min(0.05, deadline - time.monotonic()))

    def stop(self, recover=True):
        zero_start = self._message(
            304, (0.0, 0.0, 0.0), None, (0.06, 0.06),
            cmd_type=MotionServoCmd.SERVO_START)
        zero_end = self._message(
            304, (0.0, 0.0, 0.0), None, (0.0, 0.0),
            cmd_type=MotionServoCmd.SERVO_END)
        for _ in range(6):
            self.publisher.publish(zero_start)
            time.sleep(0.05)
        for _ in range(6):
            self.publisher.publish(zero_end)
            self.zero_twist_publisher.publish(Twist())
            time.sleep(0.03)
        if recover:
            try:
                self.official_motion(111, timeout_s=20.0)
            except RuntimeError:
                pass

    def shutdown(self):
        if rclpy.ok():
            rclpy.shutdown()
        if self.spin_thread:
            self.spin_thread.join(timeout=2.0)
        self.destroy_node()
