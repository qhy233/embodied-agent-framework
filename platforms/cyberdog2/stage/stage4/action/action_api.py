#!/usr/bin/env python3
"""Process-level interfaces for the verified Stage 4 robot actions."""

import json
import os
import signal
import subprocess
import sys
import threading
import time


ACTION_DIR = os.path.dirname(os.path.abspath(__file__))

# 第四关直接使用 cyberdog_control_frontend 当前的低位姿实现，
# 不再维护 stage4 内的步态副本。
CODEX_WORK_DIR = os.path.dirname(os.path.dirname(ACTION_DIR))
# 动作源文件保持独立，总控只通过本文件的接口启停它们。
LOW_PROFILE_SCRIPT = os.path.join(
    ACTION_DIR, "low_profile_forward", "run_low_profile_sequence_v4.py")
LOW_PROFILE_DAEMON = os.path.join(
    CODEX_WORK_DIR, "cyberdog_control_frontend",
    "low_profile_keyboard_daemon.py")
REACH_HIGH_SCRIPT = os.path.join(
    ACTION_DIR, "reach_high_60cm_v3", "run_reach_high_v3.py")

LOW_PROFILE_AUTHORIZATION = "RUN-LOW-PROFILE-V4"
LOW_PROFILE_DAEMON_AUTHORIZATION = "RUN-LOW-KEYBOARD-DAEMON-V1"
REACH_HIGH_AUTHORIZATION = "RUN-REACH-HIGH-V3"


class ActionProcess(object):
    """Run one verified action while forwarding output and exposing readiness."""

    def __init__(self, name, command, ready_marker=None):
        self.name = name
        self.command = command
        self.ready_marker = ready_marker
        self.process = None
        self.ready = threading.Event()
        self.reader = None

    def start(self):
        # 新建进程组，便于异常时把动作及其子进程一起停下。
        if self.process is not None:
            raise RuntimeError("%s is already started" % self.name)
        print("[action] start %s: %s" % (
            self.name, " ".join(self.command)), flush=True)
        self.process = subprocess.Popen(
            self.command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            preexec_fn=os.setsid,
        )
        self.reader = threading.Thread(target=self._forward_output)
        self.reader.daemon = True
        self.reader.start()
        return self

    def _forward_output(self):
        # 保留原动作日志，并支持可选的就绪标记。
        for line in iter(self.process.stdout.readline, ""):
            line = line.rstrip("\n")
            print("[%s] %s" % (self.name, line), flush=True)
            if self.ready_marker and self.ready_marker in line:
                self.ready.set()
        self.process.stdout.close()

    def poll(self):
        return self.process.poll() if self.process is not None else None

    def wait_ready(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.ready.wait(timeout=0.1):
                return
            return_code = self.poll()
            if return_code is not None:
                raise RuntimeError(
                    "%s exited before ready, code=%d" % (
                        self.name, return_code))
        raise RuntimeError("%s readiness timed out" % self.name)

    def wait(self, timeout=None, require_success=True):
        try:
            return_code = self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            raise RuntimeError("%s timed out" % self.name)
        if require_success and return_code != 0:
            raise RuntimeError("%s exited with code %d" % (
                self.name, return_code))
        return return_code

    def interrupt(self, timeout=8.0):
        if self.process is None or self.process.poll() is not None:
            return self.poll()
        print("[action] interrupt %s" % self.name, flush=True)
        os.kill(self.process.pid, signal.SIGINT)
        try:
            return self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            print("[action] %s did not stop; terminating process group" % (
                self.name), flush=True)
            os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
            try:
                return self.process.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                return self.process.wait(timeout=2.0)


class LowProfileForwardAction(ActionProcess):
    """已验证的低位姿前进封装。

    总状态机已自带 BMS、运控状态、中断和恢复保护，因此直接进入
    AbilitySet sequence worker，避免再启动一层 ROS 安全父进程与总控竞争服务。
    """
    def __init__(self, cycles=32, speed=0.20, body_offset_z=-0.06,
                 stride=0.025, swing_height=0.020):
        command = [
            sys.executable,
            LOW_PROFILE_SCRIPT,
            "--sequence-worker",
            "--cycles", str(cycles),
            "--speed", str(speed),
            "--body-offset-z", str(body_offset_z),
            "--stride", str(stride),
            "--swing-height", str(swing_height),
            "--confirm",
            "--authorization", LOW_PROFILE_AUTHORIZATION,
        ]
        ActionProcess.__init__(self, "low-profile", command)


class ReachHighAction(ActionProcess):
    """已验证的橙色球高位触达动作封装。"""
    def __init__(self):
        command = [
            sys.executable,
            REACH_HIGH_SCRIPT,
            "--confirm",
            "--authorization", REACH_HIGH_AUTHORIZATION,
        ]
        ActionProcess.__init__(self, "reach-high", command)


class PersistentLowProfileController(object):
    """第四关使用的常驻低位姿调度器封装。"""

    PREFIX = "[low-keyboard] "
    FAIL_EVENTS = ("FAULT", "ERROR", "FATAL", "EXCEPTION", "REJECTED")

    def __init__(self, namespace, startup_timeout=50.0):
        self.namespace = namespace.rstrip("/")
        self.startup_timeout = float(startup_timeout)
        self.process = None
        self.reader = None
        self.condition = threading.Condition()
        self.events = []
        # 当前低位姿前进命令对应的事件起点。heartbeat 会从这里检查
        # 后续 ERROR/FAULT，避免动作已经停止后状态机仍继续等待雷达。
        self.active_event_index = None

    def start(self):
        if self.process is not None:
            raise RuntimeError("low-profile daemon is already started")
        command = [
            sys.executable,
            LOW_PROFILE_DAEMON,
            "--namespace", self.namespace,
            "--backward-profile", "rapid",
            "--turn-profile", "balanced",
            "--authorization", LOW_PROFILE_DAEMON_AUTHORIZATION,
        ]
        print("[action] start persistent low-profile controller", flush=True)
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            universal_newlines=True,
            bufsize=1,
            preexec_fn=os.setsid,
        )
        self.reader = threading.Thread(target=self._read_output)
        self.reader.daemon = True
        self.reader.start()
        event = self._wait_event(("READY",) + self.FAIL_EVENTS, 0,
                                 self.startup_timeout)
        self._raise_if_failure(event)
        print("[action] persistent low-profile controller ready", flush=True)
        return self

    def _read_output(self):
        for line in iter(self.process.stdout.readline, ""):
            line = line.rstrip("\n")
            print("[low-daemon] %s" % line, flush=True)
            if not line.startswith(self.PREFIX):
                continue
            try:
                event = json.loads(line[len(self.PREFIX):])
            except (TypeError, ValueError):
                continue
            with self.condition:
                self.events.append(event)
                self.condition.notify_all()
        try:
            self.process.stdout.close()
        except Exception:
            pass
        with self.condition:
            self.condition.notify_all()

    def _wait_event(self, names, start_index, timeout):
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                for event in self.events[start_index:]:
                    if event.get("event") in names:
                        return event
                if self.process is not None and self.process.poll() is not None:
                    raise RuntimeError(
                        "low-profile daemon exited with code %d" %
                        self.process.returncode)
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    raise RuntimeError(
                        "low-profile daemon event timeout: %s" %
                        ",".join(names))
                self.condition.wait(timeout=min(0.2, remaining))

    def _wait_event_with_heartbeat(
            self, names, start_index, timeout, heartbeat):
        """Wait for a daemon event while servicing a bounded main-loop task."""
        deadline = time.monotonic() + timeout
        while True:
            with self.condition:
                for event in self.events[start_index:]:
                    if event.get("event") in names:
                        return event
                if self.process is not None and self.process.poll() is not None:
                    raise RuntimeError(
                        "low-profile daemon exited with code %d" %
                        self.process.returncode)
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                raise RuntimeError(
                    "low-profile daemon event timeout: %s" %
                    ",".join(names))
            heartbeat()
            with self.condition:
                self.condition.wait(timeout=min(0.05, remaining))

    @staticmethod
    def _raise_if_failure(event):
        if event.get("event") in PersistentLowProfileController.FAIL_EVENTS:
            raise RuntimeError(
                "low-profile daemon %s: %s code=%s" % (
                    event.get("event"),
                    event.get("error") or event.get("describe") or "",
                    event.get("code", "")))

    def _send(self, payload, check_active=True):
        if check_active:
            self.check()
        elif self.process is None or self.process.poll() is not None:
            raise RuntimeError("low-profile daemon is not running")
        with self.condition:
            start_index = len(self.events)
        line = json.dumps(payload, separators=(",", ":")) + "\n"
        self.process.stdin.write(line)
        self.process.stdin.flush()
        return start_index

    def move_forward(self, timeout=8.0):
        start_index = self._send({"command": "move", "direction": "forward"})
        event = self._wait_event(
            ("START",) + self.FAIL_EVENTS, start_index, timeout)
        self._raise_if_failure(event)
        if event.get("direction") != "forward":
            raise RuntimeError("unexpected low-profile direction")
        self.active_event_index = start_index
        print("[action] persistent low-profile forward started", flush=True)

    def move_forward_distance(self, distance, timeout=45.0,
                              heartbeat=None):
        """Execute one bounded forward motion-400 trajectory, exactly once."""
        start_index = self._send({
            "command": "precision", "direction": "forward",
            "value": float(distance),
        })
        accepted = self._wait_event(
            ("PRECISION_ACCEPTED",) + self.FAIL_EVENTS,
            start_index, 12.0)
        self._raise_if_failure(accepted)
        started = self._wait_event(
            ("START",) + self.FAIL_EVENTS, start_index, 12.0)
        self._raise_if_failure(started)
        if started.get("direction") != "forward":
            raise RuntimeError("unexpected low-profile precision direction")
        self.active_event_index = start_index
        terminal_names = ("DONE", "INTERRUPTED") + self.FAIL_EVENTS
        if heartbeat is None:
            terminal = self._wait_event(
                terminal_names, start_index, float(timeout))
        else:
            terminal = self._wait_event_with_heartbeat(
                terminal_names, start_index, float(timeout), heartbeat)
        self._raise_if_failure(terminal)
        if terminal.get("event") != "DONE" or not terminal.get("result"):
            raise RuntimeError(
                "low-profile precision did not complete: %s" % terminal)
        self.active_event_index = None
        print(
            "[action] one-shot low-profile forward %.3fm completed" %
            float(distance), flush=True)

    def stop_and_wait(self, timeout=30.0):
        # 即使当前动作刚刚报告 ERROR，也必须允许 STOP 完成收尾。
        start_index = self._send(
            {"command": "stop"}, check_active=False)
        # AbilitySet/run_sequence 偶尔会让守护进程的 stdin 事件延迟超过
        # 5 秒；实际 STOP_ACCEPTED 与 DONE 随后仍会正常到达。这里使用
        # 总安全收尾时间的一半（上限 15 秒），避免把晚到的正常停止
        # 误判为 lifted protection。
        accept_timeout = min(15.0, max(8.0, float(timeout) * 0.5))
        accepted = self._wait_event(
            ("STOP_ACCEPTED",) + self.FAIL_EVENTS,
            start_index, accept_timeout)
        self._raise_if_failure(accepted)
        if accepted.get("idle"):
            self.active_event_index = None
            return
        terminal = self._wait_event(
            ("DONE", "INTERRUPTED") + self.FAIL_EVENTS,
            start_index, timeout)
        self._raise_if_failure(terminal)
        self.active_event_index = None
        print("[action] persistent low-profile stopped event=%s" %
              terminal.get("event"), flush=True)

    def check(self):
        if self.process is None:
            raise RuntimeError("low-profile daemon is not started")
        if self.process.poll() is not None:
            raise RuntimeError("low-profile daemon exited with code %d" %
                               self.process.returncode)
        if self.active_event_index is None:
            return
        with self.condition:
            active_events = list(self.events[self.active_event_index:])
        for event in active_events:
            if event.get("event") in self.FAIL_EVENTS:
                self._raise_if_failure(event)

    def close(self):
        if self.process is None:
            return
        if self.process.poll() is None:
            try:
                self.process.stdin.write('{"command":"shutdown"}\n')
                self.process.stdin.flush()
                self.process.wait(timeout=10.0)
            except Exception:
                try:
                    os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
                    self.process.wait(timeout=3.0)
                except Exception:
                    try:
                        os.killpg(os.getpgid(self.process.pid), signal.SIGKILL)
                    except Exception:
                        pass
        try:
            self.process.stdin.close()
        except Exception:
            pass
        self.process = None


def validate_action_files():
    required = (LOW_PROFILE_DAEMON, REACH_HIGH_SCRIPT)
    missing = [path for path in required if not os.path.isfile(path)]
    if missing:
        raise RuntimeError("missing action files: %s" % ", ".join(missing))
