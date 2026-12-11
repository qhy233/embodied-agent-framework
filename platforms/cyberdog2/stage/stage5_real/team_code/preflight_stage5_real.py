#!/usr/bin/env python3
"""Read-only Stage 5 physical-robot preflight."""
import argparse
import math
import threading
import time
import rclpy
from nav_msgs.msg import Odometry
from protocol.msg import BmsStatus, MotionStatus
from rclpy.node import Node

MOTOR_NORMAL = -2147483648
BMS_FAULT_FIELDS = (
    "charge_over_current", "discharge_over_current", "cell_over_voltage",
    "cell_under_voltage", "cell_volt_abnormal", "mos_over_temp",
    "discharge_short", "fuse", "discharge_over_tmp", "discharge_under_tmp",
    "charge_over_temp", "charge_under_temp", "chg_mos_fault", "dsg_mos_fault",
)

class Preflight(Node):
    def __init__(self, namespace):
        super().__init__("stage5_real_preflight")
        ns = namespace.rstrip("/")
        self.odom = None
        self.motion = None
        self.bms = None
        self.create_subscription(Odometry, ns + "/odom_out", self.on_odom, 10)
        self.create_subscription(MotionStatus, ns + "/motion_status", self.on_motion, 10)
        self.create_subscription(BmsStatus, ns + "/bms_status", self.on_bms, 10)
    def on_odom(self, msg): self.odom = msg
    def on_motion(self, msg): self.motion = msg
    def on_bms(self, msg): self.bms = msg

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--namespace", default="/mi_desktop_48_b0_2d_7a_ff_fe")
    parser.add_argument("--minimum-soc", type=int, default=40)
    args = parser.parse_args()
    rclpy.init()
    node = Preflight(args.namespace)
    thread = threading.Thread(target=rclpy.spin, args=(node,))
    thread.daemon = True
    thread.start()
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline and (node.odom is None or node.motion is None or node.bms is None):
        time.sleep(0.05)
    errors = []
    if node.odom is None: errors.append("odom_out missing")
    if node.motion is None: errors.append("motion_status missing")
    if node.bms is None: errors.append("bms_status missing")
    if node.motion is not None:
        print("motion id=%d progress=%d switch=%d ori=%d foot=%d motors=%s" % (
            node.motion.motion_id, node.motion.order_process_bar, node.motion.switch_status,
            node.motion.ori_error, node.motion.footpos_error, list(node.motion.motor_error)))
        if node.motion.switch_status != MotionStatus.NORMAL: errors.append("motion switch is not NORMAL")
        motor_faults = [v for v in node.motion.motor_error if v not in (0, MOTOR_NORMAL)]
        if node.motion.ori_error or node.motion.footpos_error or motor_faults:
            errors.append("motion fault present")
    if node.bms is not None:
        print("battery=%d%% normal=%s wired=%s wireless=%s" % (
            node.bms.batt_soc, node.bms.power_normal,
            node.bms.power_wired_charging, node.bms.power_wp_charging))
        if node.bms.batt_soc < args.minimum_soc: errors.append("battery below minimum")
        if not node.bms.power_normal: errors.append("BMS power_normal=false")
        if node.bms.power_wired_charging or node.bms.power_wp_charging: errors.append("charging connected")
        bms_faults = [name for name in BMS_FAULT_FIELDS if getattr(node.bms, name)]
        if bms_faults: errors.append("BMS faults: " + ", ".join(bms_faults))
    if node.odom is not None:
        p = node.odom.pose.pose.position
        q = node.odom.pose.pose.orientation
        yaw = math.atan2(2.0 * (q.w*q.z + q.x*q.y), 1.0 - 2.0 * (q.y*q.y + q.z*q.z))
        print("odom x=%.3f y=%.3f z=%.3f yaw=%.3f" % (p.x, p.y, p.z, yaw))
    rclpy.shutdown()
    thread.join(timeout=2.0)
    node.destroy_node()
    if errors:
        print("PREFLIGHT FAILED: " + "; ".join(errors))
        return 2
    print("PREFLIGHT OK (read-only; no motion command sent)")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
