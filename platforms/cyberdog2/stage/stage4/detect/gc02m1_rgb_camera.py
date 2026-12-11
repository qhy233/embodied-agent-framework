#!/usr/bin/env python3
"""第四关独立 GC02M1 相机后端，不启动左右鱼眼。"""

import time

class Gc02m1RgbPublisher(object):
    """确保独立桥接正在发布 GC02M1 的 image_rgb_direct。"""

    def __init__(self, node, namespace, width=640, height=480, fps=30,
                 sensor_id=1, service_timeout=8.0, stall_timeout=3.0):
        del width, height, fps, sensor_id, stall_timeout
        self.node = node
        self.namespace = namespace.rstrip("/")
        self.service_timeout = float(service_timeout)
        self.topic = self.namespace + "/image_rgb_direct"
        self.started = False

    def start(self):
        if self.started:
            return
        if not self._wait_for_direct_rgb():
            raise RuntimeError(
                "independent RGB is unavailable; run: "
                "sudo ~/codex_work/sensor_tools/camera/camera_mode.sh rgb")
        self.started = True
        print("[gc02m1] using independent GC02M1 topic %s" % self.topic,
              flush=True)

    def _wait_for_direct_rgb(self):
        deadline = time.monotonic() + self.service_timeout
        while time.monotonic() < deadline:
            if self.node.count_publishers(self.topic) > 0:
                return True
            time.sleep(0.2)
        return False

    def check(self):
        if self.started and self.node.count_publishers(self.topic) == 0:
            raise RuntimeError("independent GC02M1 publisher disappeared")

    def stop(self):
        # 相机由 systemd 守护，检测脚本退出时不关闭共享图像源。
        self.started = False
