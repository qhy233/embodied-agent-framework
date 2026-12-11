#!/usr/bin/env python3
"""Reusable online speech announcements for competition detections."""

import argparse
import sys
import time

import rclpy
from protocol.action import Speech
from rclpy.action import ActionClient
from rclpy.node import Node


DEFAULT_NS = "/mi_desktop_48_b0_2d_7a_ff_fe"

ANNOUNCEMENTS = {
    "height_bar": "识别到限高杆",
    "blocked_obstacle": "识别到无法跨越障碍",
    "football": "识别到足球",
    "cola_bottle": "识别到可乐瓶",
    "orange_ball": "识别到橙色小球",
}


class CompetitionVoice(object):
    """Send the five competition announcements through speech_text_action."""

    def __init__(self, node, namespace=DEFAULT_NS,
                 module_name="codex_stage4", online=True):
        self.node = node
        self.namespace = namespace.rstrip("/")
        self.module_name = module_name
        self.online = bool(online)
        self.client = ActionClient(
            node, Speech, self.namespace + "/speech_text_action")
        self.pending = False
        self.done = False
        self.status = None
        self.current_key = None
        self.announced_keys = set()
        self.last_feedback_time = 0.0

    def announce(self, key, once=True, server_timeout=2.0):
        if key not in ANNOUNCEMENTS:
            raise ValueError("unknown announcement key: %s" % key)
        if once and key in self.announced_keys:
            return False
        if self.pending:
            print("[voice] another announcement is still active", flush=True)
            return False
        if not self.client.wait_for_server(timeout_sec=server_timeout):
            print("[voice] speech_text_action unavailable", flush=True)
            return False

        text = ANNOUNCEMENTS[key]
        goal = Speech.Goal()
        goal.module_name = self.module_name
        goal.is_online = self.online
        goal.speech.module_name = self.module_name
        goal.speech.play_id = 0
        goal.text = text

        self.pending = True
        self.done = False
        self.status = None
        self.current_key = key
        print("[voice] sending: %s" % text, flush=True)
        future = self.client.send_goal_async(
            goal, feedback_callback=self._feedback)
        future.add_done_callback(self._goal_response)
        return True

    def _feedback(self, message):
        # 语音服务反馈频率很高，限制日志频率避免淹没运动状态。
        now = time.monotonic()
        if now - self.last_feedback_time >= 0.5:
            print("[voice] talking=%s" % message.feedback.talking, flush=True)
            self.last_feedback_time = now

    def _goal_response(self, future):
        try:
            goal_handle = future.result()
        except Exception as error:
            print("[voice] goal request failed: %s" % error, flush=True)
            self.pending = False
            self.done = True
            self.status = -1
            return
        if not goal_handle.accepted:
            print("[voice] goal rejected", flush=True)
            self.pending = False
            self.done = True
            self.status = -1
            return
        print("[voice] goal accepted", flush=True)
        result_future = goal_handle.get_result_async()
        result_future.add_done_callback(self._result)

    def _result(self, future):
        try:
            result = future.result().result
            self.status = int(result.status)
        except Exception as error:
            print("[voice] result failed: %s" % error, flush=True)
            self.status = -1
        if self.status == 0 and self.current_key is not None:
            self.announced_keys.add(self.current_key)
        print("[voice] status=%s" % self.status, flush=True)
        self.pending = False
        self.done = True

    def wait(self, timeout=12.0):
        deadline = time.monotonic() + timeout
        while rclpy.ok() and self.pending and time.monotonic() < deadline:
            rclpy.spin_once(self.node, timeout_sec=0.1)
        if self.pending:
            print("[voice] timeout", flush=True)
            return False
        return self.done and self.status == 0

    def announce_height_bar(self, **kwargs):
        return self.announce("height_bar", **kwargs)

    def announce_blocked_obstacle(self, **kwargs):
        return self.announce("blocked_obstacle", **kwargs)

    def announce_football(self, **kwargs):
        return self.announce("football", **kwargs)

    def announce_cola_bottle(self, **kwargs):
        return self.announce("cola_bottle", **kwargs)

    def announce_orange_ball(self, **kwargs):
        return self.announce("orange_ball", **kwargs)

    def destroy(self):
        """在所属 ROS 节点销毁前释放 ActionClient。"""
        self.client.destroy()


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Play one packaged competition announcement")
    parser.add_argument("announcement", choices=sorted(ANNOUNCEMENTS))
    parser.add_argument("--namespace", default=DEFAULT_NS)
    parser.add_argument("--timeout", type=float, default=12.0)
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(sys.argv[1:] if argv is None else argv)
    rclpy.init()
    node = Node("competition_voice_test")
    voice = CompetitionVoice(node, args.namespace)
    try:
        if not voice.announce(args.announcement):
            return 2
        return 0 if voice.wait(args.timeout) else 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
