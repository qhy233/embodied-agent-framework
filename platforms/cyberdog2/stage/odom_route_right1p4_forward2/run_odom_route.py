#!/usr/bin/env python3
"""Run a normal-pose route, then finish with odometry-guarded low reverse.

The script is an orchestrator for the already reviewed frontend control paths.
It does not implement a second ROS controller and never estimates distance
from speed multiplied by time.  Each segment establishes a fresh, stable
odom_out origin inside the frontend and must complete before the next begins.

Low-profile route reverse uses the frontend's precision-distance endpoint.
The daemon builds the complete 3.15 m reverse as one motion-400 trajectory,
which is the same path used by the frontend's quantitative low-pose control.
"""

from __future__ import print_function

import argparse
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


AUTHORIZATION = "RUN-ODOM-RIGHT1P4-FORWARD2-V1"
FRONTEND_DIR = "/home/mi/codex_work/cyberdog_control_frontend"
FRONTEND_APP = FRONTEND_DIR + "/app.py"
FRONTEND_LOG = FRONTEND_DIR + "/one_command_frontend.log"
REQUIRED_LOW_ROUTE_REVISION = "route-finish-v11-wave-450deg"


def wrap_angle(value):
    return (float(value) + math.pi) % (2.0 * math.pi) - math.pi


def local_delta(origin, current):
    dx = current["x"] - origin["x"]
    dy = current["y"] - origin["y"]
    yaw = math.radians(origin["yaw_deg"])
    return (
        math.cos(yaw) * dx + math.sin(yaw) * dy,
        -math.sin(yaw) * dx + math.cos(yaw) * dy,
        math.degrees(wrap_angle(
            math.radians(current["yaw_deg"] - origin["yaw_deg"]))),
    )


class FrontendClient(object):
    def __init__(self, base_url, timeout):
        self.base_url = base_url.rstrip("/")
        self.timeout = float(timeout)
        self.token = ""

    def _open(self, request, timeout=6.0):
        try:
            response = urlopen(request, timeout=timeout)
            return response.read()
        except HTTPError as error:
            body = error.read().decode("utf-8", "replace")
            try:
                message = json.loads(body).get("error", body)
            except Exception:
                message = body
            raise RuntimeError("HTTP %d: %s" % (error.code, message))
        except URLError as error:
            raise RuntimeError("无法连接前端：%s" % error)

    def connect(self):
        page = self._open(Request(self.base_url + "/")).decode(
            "utf-8", "replace")
        match = re.search(
            r'<meta\s+name=["\']control-token["\']\s+'
            r'content=["\']([^"\']+)["\']', page)
        if match is None:
            raise RuntimeError("前端页面中没有找到控制令牌")
        self.token = match.group(1)
        return self.status()

    def status(self):
        payload = json.loads(self._open(
            Request(self.base_url + "/api/status")).decode("utf-8"))
        if not payload.get("ok"):
            raise RuntimeError(payload.get("error", "状态读取失败"))
        return payload["state"]

    def post(self, path, payload):
        data = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        request = Request(
            self.base_url + path, data=data,
            headers={
                "Content-Type": "application/json",
                "X-Control-Token": self.token,
            })
        result = json.loads(self._open(request).decode("utf-8"))
        if not result.get("ok"):
            raise RuntimeError(result.get("error", "控制请求失败"))
        return result

    def stop_and_lock(self):
        try:
            self.post("/api/stop", {})
        except Exception as error:
            print("[route] 警告：停止请求失败：%s" % error, file=sys.stderr)


def _frontend_processes():
    """Return exact app.py processes without using a broad pkill pattern."""
    result = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            command = open("/proc/%s/cmdline" % name, "rb").read().split(b"\0")
        except OSError:
            continue
        decoded = [item.decode("utf-8", "replace") for item in command if item]
        if FRONTEND_APP in decoded:
            result.append(int(name))
    return result


def _backend_busy(state):
    return bool(
        state.get("direction") or state.get("precision_action") or
        state.get("timed_action") or state.get("stance_action") or
        state.get("official_action") or state.get("replay_active") or
        state.get("normal_active") or state.get("low_active"))


def ensure_backend(base_url, timeout=35.0):
    """Start the reviewed headless backend when it is not already running."""
    status_url = base_url.rstrip("/") + "/api/status"
    try:
        payload = json.loads(urlopen(
            Request(status_url), timeout=2.0).read().decode("utf-8"))
        state = payload.get("state") or {}
        revision = state.get("low_route_revision") or ""
        if revision == REQUIRED_LOW_ROUTE_REVISION:
            print("[route] 后台已加载无回中帧低位轨迹：%s" % revision,
                  flush=True)
            return None
        if base_url.rstrip("/") != "http://127.0.0.1:8780":
            raise RuntimeError(
                "远端后台低位轨迹版本不匹配：%s（需要 %s）" %
                (revision or "旧版/未知", REQUIRED_LOW_ROUTE_REVISION))
        if _backend_busy(state):
            raise RuntimeError("旧版后台仍有动作，拒绝自动重启")
        pids = _frontend_processes()
        if not pids:
            raise RuntimeError("检测到旧版后台，但无法确定其进程")
        print("[route] 检测到驻留旧版后台，运动前安全重启：PID %s" %
              ",".join(str(pid) for pid in pids), flush=True)
        for pid in pids:
            os.kill(pid, signal.SIGTERM)
        stop_deadline = time.monotonic() + 15.0
        while time.monotonic() < stop_deadline:
            try:
                urlopen(Request(status_url), timeout=0.5).read()
            except Exception:
                break
            time.sleep(0.2)
        else:
            raise RuntimeError("旧版后台未能安全退出")
    except Exception:
        # No listener is the normal path. Preserve deliberate safety errors.
        if sys.exc_info()[1] is not None and isinstance(
                sys.exc_info()[1], RuntimeError):
            raise
    if not os.path.isfile(FRONTEND_APP):
        raise RuntimeError("缺少后台控制服务：" + FRONTEND_APP)
    log_stream = open(FRONTEND_LOG, "ab", buffering=0)
    process = subprocess.Popen(
        [sys.executable, FRONTEND_APP, "--camera-mode", "none"], cwd=FRONTEND_DIR,
        stdin=subprocess.DEVNULL, stdout=log_stream,
        stderr=subprocess.STDOUT, preexec_fn=os.setsid,
        close_fds=True)
    log_stream.close()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                "后台控制服务启动失败 code=%s；日志=%s" %
                (process.returncode, FRONTEND_LOG))
        try:
            payload = json.loads(urlopen(
                Request(status_url), timeout=2.0).read().decode("utf-8"))
            state = payload.get("state") or {}
            if (state.get("low_controller_ready") and
                    state.get("low_route_revision") ==
                    REQUIRED_LOW_ROUTE_REVISION):
                print(
                    "[route] 后台已自动启动并加载连续交接低位轨迹：%s" %
                    REQUIRED_LOW_ROUTE_REVISION,
                    flush=True)
                return process.pid
        except Exception:
            pass
        time.sleep(0.5)
    raise RuntimeError("后台控制服务启动超时；日志=" + FRONTEND_LOG)


def prepare_from_prone(client, timeout=35.0):
    """Normalize mode, then execute official recovery stand 111."""
    state = client.status()
    busy = (
        state.get("direction") or state.get("precision_action") or
        state.get("timed_action") or state.get("stance_action") or
        state.get("official_action") or state.get("replay_active"))
    if busy:
        raise RuntimeError("启动前已有动作正在执行，拒绝接管")
    if state.get("armed"):
        client.post("/api/disarm", {})
        state = client.status()
    if state.get("mode") == "low":
        print("[route] 正在退出残留低位模式", flush=True)
        client.post("/api/mode", {"mode": "normal"})
        deadline = time.monotonic() + 18.0
        while time.monotonic() < deadline:
            state = client.status()
            if (state.get("mode") == "normal" and
                    not state.get("low_active")):
                break
            time.sleep(0.10)
        else:
            raise RuntimeError("残留低位模式未能安全退出")
    print("[route] 从当前趴下/静止状态调用官方恢复站立 111", flush=True)
    client.post("/api/stance", {"target": "stand"})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.status()
        if not state.get("stance_action"):
            if state.get("locomotion_ready") and state.get("armed"):
                print("[route] 111 完成；运动已按官方站立流程自动解锁", flush=True)
                return wait_quiet_odom(client)
            if state.get("motion", {}).get("progress") == 100:
                raise RuntimeError("111 已结束但未建立可运动状态")
        time.sleep(0.10)
    raise RuntimeError("恢复站立 111 超时")


def finish_with_safe_lie(client, timeout=30.0):
    """Release low hold directly into official high-damping lie 101."""
    old_result = json.dumps(
        client.status().get("last_stance_result"), sort_keys=True)
    client.post("/api/finish-low-safe-lie", {})
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.status()
        if not state.get("stance_action"):
            result = state.get("last_stance_result")
            if json.dumps(result, sort_keys=True) == old_result:
                time.sleep(0.10)
                continue
            if (result and result.get("target") == "lie" and
                    result.get("motion_id") == 101 and
                    result.get("success") and
                    not state.get("armed") and
                    not state.get("locomotion_ready") and
                    not state.get("low_active")):
                print("[route] 官方安全趴下 101 已完成；运动保持锁定", flush=True)
                return state
            if result:
                raise RuntimeError(
                    "安全趴下101失败：%s" % result.get("detail", result))
        time.sleep(0.10)
    raise RuntimeError("官方安全趴下 101 超时")


def require_ready(state, expected_mode="normal"):
    if not state.get("locomotion_ready"):
        raise RuntimeError("请先在前端执行恢复站立 111")
    if not state.get("armed"):
        raise RuntimeError("请先在前端解锁运动控制")
    if state.get("mode") != expected_mode:
        raise RuntimeError(
            "前端姿态模式不正确：需要%s姿态" % (
                "低" if expected_mode == "low" else "正常"))
    if expected_mode == "low":
        if not state.get("low_controller_ready"):
            raise RuntimeError(
                "低姿态控制器未就绪：%s" %
                (state.get("low_controller_fault") or "正在初始化"))
    busy = (
        state.get("direction") or state.get("precision_action") or
        state.get("timed_action") or state.get("pose") or
        state.get("stance_action") or state.get("official_action") or
        state.get("replay_active"))
    if busy:
        raise RuntimeError("前端仍有动作执行中，请等待完全停止")
    odom = state.get("odometry")
    if not odom or odom.get("age", 99.0) > 0.30:
        raise RuntimeError("odom_out 不可用或数据不新鲜")


def ensure_low_controller_ready(client, timeout=8.0):
    """Clear a stale low-controller latch before any route motion begins."""
    state = client.status()
    if state.get("low_controller_ready"):
        return state
    fault = state.get("low_controller_fault")
    if fault:
        print(
            "[route] 检测到低姿态控制器遗留错误 %s；"
            "在路线开始前执行安全复位" % fault,
            flush=True)
        # /api/arm checks motion_status and BMS, then sends RESET to the
        # already-loaded low-profile daemon.  RESET itself sends no motion.
        client.post("/api/arm", {})
    else:
        print("[route] 等待低姿态控制器完成预载", flush=True)

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.status()
        if state.get("low_controller_ready"):
            print("[route] 低姿态控制器已就绪", flush=True)
            return state
        time.sleep(0.10)
    raise RuntimeError(
        "低姿态控制器复位/预载超时：%s" %
        (state.get("low_controller_fault") or "未就绪"))


def wait_quiet_odom(client, timeout=6.0):
    """Require position/yaw to remain nearly unchanged for 0.5 seconds."""
    deadline = time.monotonic() + timeout
    anchor = None
    quiet_since = None
    while time.monotonic() < deadline:
        state = client.status()
        odom = state.get("odometry")
        if not odom or odom.get("age", 99.0) > 0.30:
            anchor = None
            quiet_since = None
            time.sleep(0.10)
            continue
        if anchor is None:
            anchor = dict(odom)
            quiet_since = time.monotonic()
        else:
            displacement = math.hypot(
                odom["x"] - anchor["x"], odom["y"] - anchor["y"])
            yaw_change = abs(wrap_angle(math.radians(
                odom["yaw_deg"] - anchor["yaw_deg"])))
            if displacement > 0.025 or yaw_change > math.radians(1.5):
                anchor = dict(odom)
                quiet_since = time.monotonic()
            elif time.monotonic() - quiet_since >= 0.50:
                return state
        time.sleep(0.10)
    raise RuntimeError("动作结束后里程计未能稳定")


def run_segment(client, direction, value, label, timeout):
    before_state = wait_quiet_odom(client)
    segment_mode = before_state.get("mode")
    require_ready(before_state, segment_mode)
    low_mode = segment_mode == "low"
    before = dict(before_state["odometry"])
    old_result = json.dumps(
        before_state.get("last_precision_result"), sort_keys=True)
    unit = ("组合段" if direction == "route_finish" else
            "°" if direction in ("turn_left", "turn_right") else "m")
    print("[route] 开始%s %.3f%s；起点 x=%.3f y=%.3f yaw=%.2f°" % (
        label, value, unit, before["x"], before["y"], before["yaw_deg"]),
        flush=True)
    response = client.post("/api/precision", {
        "direction": direction, "value": float(value)})
    if not response.get("state", {}).get("precision_action"):
        raise RuntimeError("前端没有进入定量动作状态")

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.status()
        if not state.get("armed"):
            detail = state.get("low_controller_fault") if low_mode else ""
            raise RuntimeError(
                "动作过程中运动被锁定" + ("：" + detail if detail else ""))
        if not state.get("precision_action"):
            if low_mode:
                fault = state.get("low_controller_fault")
                if fault:
                    raise RuntimeError("%s失败：%s" % (label, fault))
                settled = wait_quiet_odom(client)
                after = dict(settled["odometry"])
                forward, left, yaw = local_delta(before, after)
                print(
                    "[route] %s完成：里程计实测局部 Δ前=%.3f m "
                    "Δ左=%.3f m Δyaw=%+.2f°" % (
                        label, forward, left, yaw),
                    flush=True)
                return after, None
            new_result = state.get("last_precision_result")
            if json.dumps(new_result, sort_keys=True) == old_result:
                time.sleep(0.10)
                continue
            if not new_result:
                raise RuntimeError("动作结束但没有闭环结果")
            if not new_result.get("completed"):
                raise RuntimeError(
                    "%s失败：%s" % (label, new_result.get("failure", "未知原因")))
            settled = wait_quiet_odom(client)
            after = dict(settled["odometry"])
            forward, left, yaw = local_delta(before, after)
            print(
                "[route] %s完成：局部 Δ前=%.3f m Δ左=%.3f m Δyaw=%+.2f°；"
                "控制器位置误差=%.3f m，方向误差=%+.2f°" % (
                    label, forward, left, yaw,
                    float(new_result.get("distance_error_m", 0.0)),
                    float(new_result.get("yaw_error_deg", 0.0))),
                flush=True)
            return after, new_result
        time.sleep(0.10)
    raise RuntimeError("%s超过脚本等待时限 %.1f 秒" % (label, timeout))


def run_low_route_finish(client, first_backward, left_turn,
                         final_backward, timeout):
    before_state = wait_quiet_odom(client)
    require_ready(before_state, "low")
    before = dict(before_state["odometry"])
    label = "低位后退%.3gm→左转%.3g°→后退%.3gm" % (
        first_backward, left_turn, final_backward)
    print("[route] 开始%s；起点 x=%.3f y=%.3f yaw=%.2f°" % (
        label, before["x"], before["y"], before["yaw_deg"]), flush=True)
    response = client.post("/api/low-route-finish", {
        "first_backward": float(first_backward),
        "left_turn": float(left_turn),
        "final_backward": float(final_backward),
    })
    if not response.get("state", {}).get("precision_action"):
        raise RuntimeError("后台没有进入参数化低位组合状态")
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        state = client.status()
        if not state.get("armed"):
            raise RuntimeError(
                "低位组合过程中运动被锁定：" +
                (state.get("low_controller_fault") or "未知原因"))
        if not state.get("precision_action"):
            fault = state.get("low_controller_fault")
            if fault:
                raise RuntimeError("低位组合失败：" + fault)
            # A successful motion-400 DONE is the authority for completing
            # this finite low-profile trajectory.  Do not put the final 101
            # safe-lie behind another odometry-stability gate: odom_out can
            # briefly go stale after the gait is already physically complete,
            # and failure here previously skipped the lie command entirely.
            # Use the latest odometry only for the non-safety route report.
            odom = state.get("odometry")
            if odom:
                after = dict(odom)
            else:
                after = dict(before)
                print(
                    "[route] 警告：低位组合已完成，但末端里程计不可用；"
                    "继续执行安全趴下，不阻断 101",
                    flush=True)
            forward, left, yaw = local_delta(before, after)
            print(
                "[route] 低位组合完成：里程计局部 Δ前=%.3f m "
                "Δ左=%.3f m Δyaw=%+.2f°；立即进入官方 101" %
                (forward, left, yaw),
                flush=True)
            return after
        time.sleep(0.10)
    raise RuntimeError("参数化低位组合超过脚本等待时限 %.1f 秒" % timeout)


def switch_to_low_mode(client):
    """Enter stationary motion-201 low pose and wait for odometry to settle."""
    state = wait_quiet_odom(client)
    require_ready(state, "normal")
    ensure_low_controller_ready(client)
    print("[route] 正常姿态路线完成；正在切换到 201 低位姿", flush=True)
    response = client.post("/api/mode", {"mode": "low"})
    if response.get("state", {}).get("mode") != "low":
        raise RuntimeError("前端没有进入低姿态模式")
    settled = wait_quiet_odom(client)
    require_ready(settled, "low")
    print("[route] 已进入低位姿并停稳", flush=True)
    return settled


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "one-command prone-to-stand parameterized route, followed by "
            "one seamless low-profile composite and official safe lie"))
    parser.add_argument("--base-url", default="http://127.0.0.1:8780")
    parser.add_argument("--right", type=float, default=1.40,
                        help="normal-pose right translation in metres")
    parser.add_argument("--forward", type=float, default=2.00,
                        help="normal-pose forward translation in metres")
    parser.add_argument("--right-turn", type=float, default=48.0,
                        help="normal-pose right turn in degrees")
    parser.add_argument("--low-backward", type=float, default=3.10,
                        help="first low-pose reverse distance in metres")
    parser.add_argument("--low-left-turn", type=float, default=48.0,
                        help="seamless low-pose left turn in degrees")
    parser.add_argument("--final-backward", type=float, default=0.95,
                        help="final low-pose reverse distance in metres")
    parser.add_argument("--segment-timeout", type=float, default=180.0)
    parser.add_argument("--confirm", action="store_true")
    parser.add_argument("--authorization", default="")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.segment_timeout < 10.0 or args.segment_timeout > 300.0:
        raise ValueError("--segment-timeout 必须在 10–300 秒")
    values = (
        args.right, args.forward, args.right_turn,
        args.low_backward, args.low_left_turn, args.final_backward)
    if not all(math.isfinite(value) and value > 0.0 for value in values):
        raise ValueError("六个路线距离/角度参数都必须是有限正数")
    print(
        "[route] 计划：趴下起始 → 官方111起身 → 右移 %.3f m → "
        "前进 %.3f m → 右转 %.3f° → 切换低位姿 → 后退 %.3f m → "
        "保持低位左转 %.3f° → 后退 %.3f m → 官方101安全趴下" % values)
    print(
        "[route] 无需打开网页；脚本自动启动/连接后台。正常姿态使用 "
        "odom_out 闭环；后三段是一次参数化 motion 400；结束不经112站起，"
        "直接进入101安全趴下")
    if not args.confirm:
        print("[route] VALIDATED：未提供 --confirm，没有发送运动")
        return 0
    if args.authorization != AUTHORIZATION:
        raise RuntimeError(
            "真机执行还需要 --authorization %s" % AUTHORIZATION)
    ensure_backend(args.base_url)
    client = FrontendClient(args.base_url, args.segment_timeout)
    state = client.connect()
    state = prepare_from_prone(client)
    state = ensure_low_controller_ready(client)
    route_start = dict(state["odometry"])
    try:
        normal_route = (
            ("right", args.right, "右移"),
            ("forward", args.forward, "前进"),
            ("turn_right", args.right_turn, "右转"),
        )
        for direction, value, label in normal_route:
            run_segment(
                client, direction, value, label, args.segment_timeout)
        switch_to_low_mode(client)
        route_end = run_low_route_finish(
            client, args.low_backward, args.low_left_turn,
            args.final_backward, args.segment_timeout)
        finish_with_safe_lie(client)
    except (KeyboardInterrupt, Exception):
        client.stop_and_lock()
        raise
    forward, left, yaw = local_delta(route_start, route_end)
    print(
        "[route] ROUTE_DONE：已安全趴下并锁定；运动段总计局部 "
        "Δ前=%.3f m Δ左=%.3f m Δyaw=%+.2f°" % (forward, left, yaw))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("[route] 已由操作员中断并请求停止", file=sys.stderr)
        raise SystemExit(130)
    except Exception as error:
        print("[route] FAILED：%s" % error, file=sys.stderr)
        raise SystemExit(1)
