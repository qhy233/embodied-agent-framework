#!/usr/bin/env python3
"""Shared safety and status helpers for physical CyberDog motion trials."""

import time

import rclpy
from protocol.msg import MotionStatus
from protocol.srv import BmsInfo, MotionResultCmd
from rclpy.node import Node


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"
MOTOR_NORMAL = -2147483648

BMS_FAULT_FIELDS = (
    "charge_over_current",
    "discharge_over_current",
    "cell_over_voltage",
    "cell_under_voltage",
    "cell_volt_abnormal",
    "mos_over_temp",
    "discharge_short",
    "fuse",
    "discharge_over_tmp",
    "discharge_under_tmp",
    "charge_over_temp",
    "charge_under_temp",
    "chg_mos_fault",
    "dsg_mos_fault",
)


class RobotMotionNode(Node):
    def __init__(self, node_name, namespace):
        Node.__init__(self, node_name)
        self.namespace = namespace.rstrip("/")
        self.motion_client = self.create_client(
            MotionResultCmd, self.namespace + "/motion_result_cmd")
        self.bms_client = self.create_client(
            BmsInfo, self.namespace + "/bms_info")
        self.last_status = None
        self.create_subscription(
            MotionStatus,
            self.namespace + "/motion_status",
            self._status_callback,
            10,
        )

    def _status_callback(self, message):
        self.last_status = message

    def wait_core_services(self, timeout=6.0):
        if not self.motion_client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError("motion_result_cmd service is unavailable")
        if not self.bms_client.wait_for_service(timeout_sec=timeout):
            raise RuntimeError("bms_info service is unavailable")

    def _call(self, client, request, timeout, label):
        future = client.call_async(request)
        rclpy.spin_until_future_complete(self, future, timeout_sec=timeout)
        if not future.done():
            future.cancel()
            return None
        if future.exception() is not None:
            raise RuntimeError("%s failed: %s" % (label, future.exception()))
        return future.result()

    def read_bms(self):
        response = self._call(
            self.bms_client, BmsInfo.Request(), 6.0, "bms_info")
        if response is None:
            raise RuntimeError("bms_info timed out")
        if response.code != 0:
            raise RuntimeError("bms_info returned code %d" % response.code)
        return response.msg

    def wait_first_status(self, timeout=4.0):
        deadline = time.monotonic() + timeout
        while self.last_status is None and time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
        if self.last_status is None:
            raise RuntimeError("no motion_status received")
        return self.last_status

    def status_line(self, status=None):
        status = status or self.last_status
        if status is None:
            return "motion_status=unavailable"
        return (
            "motion=%d progress=%d switch=%d ori_error=%d "
            "foot_error=%d motor_errors=%s" % (
                status.motion_id,
                status.order_process_bar,
                status.switch_status,
                status.ori_error,
                status.footpos_error,
                list(status.motor_error),
            )
        )

    def validate_status(self, status, allow_transition=False):
        allowed = (MotionStatus.NORMAL,)
        if allow_transition:
            allowed = (MotionStatus.NORMAL, MotionStatus.TRANSITIONING)
        if status.switch_status not in allowed:
            raise RuntimeError(
                "unsafe switch_status=%d" % status.switch_status)
        if status.ori_error != 0 or status.footpos_error != 0:
            raise RuntimeError(
                "orientation/foot error: ori=%d foot=%d" % (
                    status.ori_error, status.footpos_error))
        motor_faults = [
            value for value in status.motor_error
            if value not in (0, MOTOR_NORMAL)
        ]
        if motor_faults:
            raise RuntimeError("motor error active: %s" % motor_faults)

    def wait_motion_complete(self, motion_id, timeout, min_progress=95):
        deadline = time.monotonic() + timeout
        last_print = 0.0
        while time.monotonic() < deadline:
            rclpy.spin_once(self, timeout_sec=0.1)
            status = self.last_status
            if status is None:
                continue
            self.validate_status(status, allow_transition=True)
            now = time.monotonic()
            if now - last_print >= 1.0:
                print("[status] " + self.status_line(status), flush=True)
                last_print = now
            if (
                status.motion_id == motion_id
                and status.switch_status == MotionStatus.NORMAL
                and status.order_process_bar >= min_progress
            ):
                return status
        raise RuntimeError(
            "motion %d did not reach progress >= %d: %s" % (
                motion_id, min_progress, self.status_line()))

    def send_motion(self, motion_id, timeout, duration=0):
        request = MotionResultCmd.Request()
        request.motion_id = int(motion_id)
        request.cmd_source = MotionResultCmd.Request.APP
        request.duration = int(duration)
        response = self._call(
            self.motion_client,
            request,
            timeout,
            "motion %d" % motion_id,
        )
        if response is None:
            return None
        if not response.result:
            raise RuntimeError(
                "motion %d rejected: code=%d" % (motion_id, response.code))
        print(
            "[motion] id=%d result=%s code=%d returned_id=%d" % (
                motion_id,
                response.result,
                response.code,
                response.motion_id,
            ),
            flush=True,
        )
        return response


def validate_bms(bms, minimum_soc):
    print(
        "[bms] soc=%d%% voltage=%.3fV current=%.3fA health=%d normal=%s" % (
            bms.batt_soc,
            bms.batt_volt / 1000.0,
            bms.batt_curr / 1000.0,
            bms.batt_health,
            bms.power_normal,
        ),
        flush=True,
    )
    if bms.batt_soc < minimum_soc:
        raise RuntimeError(
            "battery must be at least %d%%" % minimum_soc)
    if bms.power_wired_charging or bms.power_wp_charging:
        raise RuntimeError("disconnect charging equipment before motion")
    if not bms.power_normal:
        raise RuntimeError("BMS reports power_normal=false")
    faults = [name for name in BMS_FAULT_FIELDS if getattr(bms, name)]
    if faults:
        raise RuntimeError("BMS faults: %s" % ", ".join(faults))

