
from __future__ import annotations
import time
import math
import cv2
import numpy as np

def send_hand(robot_station, joints, delay=1):
    robot_station.execute_action({
        "hand": {
            "position": {
                "left": joints.copy(), "right": [0, 1000, 149, 1000, 149, 1000]
            }
        }
    })
    time.sleep(delay)

def straighten_arrow(robot_station, repeat=2):
    pose = [0, 780, 49, 49, 49, 1000]
    send_hand(robot_station, pose, 1)

    for _ in range(repeat):

        # 捏住
        pose[0] = 1000
        pose[1] = 1000
        send_hand(robot_station, pose, 1)

        # 滑动
        pose[0] = 1000
        pose[1] = 500
        send_hand(robot_station, pose, 1)

        # 复位
        pose[0] = 300 #
        pose[1] = 1000 #
        send_hand(robot_station, pose, 1)

        # 小指捏紧
        pose[5] = 1000
        send_hand(robot_station, pose, 0.5)

        pose[5] = 980
        send_hand(robot_station, pose, 0.5)

        for _ in range(1):
            pose[2] = 1000
            send_hand(robot_station, pose, 1)
            pose[2] = 500
            send_hand(robot_station, pose, 1)

            pose[4] = 1000
            send_hand(robot_station, pose, 1)
            pose[4] = 500
            send_hand(robot_station, pose, 1)
            pose[5] = 1000
            send_hand(robot_station, pose, 0.5)
            pose[5] = 980
            send_hand(robot_station, pose, 0.5)

        pose[2] = 49
        pose[4] = 49
        send_hand(robot_station, pose, 1)

    # 8. 大拇指离开并复位
    pose[0] = 0
    pose[1] = 780
    pose[5] = 1000
    send_hand(robot_station, pose)