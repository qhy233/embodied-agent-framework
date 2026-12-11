"""左手箭羽抓取分步调试入口（天轶2Pro）。
沿用主流程 touhu_typro.py 的站点构建、姿态预设与确认门风格，把左手抓箭羽拆成
可单独确认的几步：
准备  使能双臂、张开左手、双臂到 ready 位
#1    按主流程姿态面向箭箱并下降机身
#2    头部相机识别箭羽并反投影到腰系，打印抓取点反算明细
#3    按 x、y、z 三轴依次对准、闭合左手并进入固定抬起位，每个动作单独确认
#4    右手张开、分两段靠拢到左手正下方接箭并闭合
"""
from datetime import datetime
from pathlib import Path
import time
import numpy as np
import settings
import tool_frame
from arm_motion import (
    current_left_tool,
    direct_act_joints,
    direct_act_tcp,
    moveit_joints,
)
from deproject import deproject_uvd
from feather_grasp import (
    describe_left_grasp_transform,
    grasp_and_lift_feather,
    plan_left_tool_steps,
)
from feather_vision import get_feather_uvd
from xrocs.core.config_loader import ConfigLoader
from xrocs.entity.station.TienYi2Pro.tienyi2_pro_ros2_station import TienYi2ProRos2Station
from xrocs.utils.path_manager import path_manager
from xrocs.tests.Touhu_tienyi2pro.xarm_body import publish_body_height_command
def mkdir_eai_run_dir() -> Path:
    """在 ~/eai 下按当前时间新建本次运行的识别图目录。"""
    run_dir = Path.home() / "eai" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"识别图保存目录：{run_dir}", flush=True)
    return run_dir
def warn_if_failed(succeeded: bool, step_desc: str) -> None:
    """动作未成功时打印警告，由操作员在下一次确认时决定是否继续。"""
    if not succeeded:
        input(f"警告：{step_desc}未成功完成，请检查机器人状态后按 Enter 继续：")
def confirm_action(description: str) -> None:
    """抓取序列内部每个动作前的人工确认。"""
    input(f"即将执行：{description}，确认安全后按 Enter 继续；Ctrl+C 终止：")
# 调试用：MoveIt 偶有立刻回报成功但手臂根本没动的情况，超过这个差值就当没到位
_JOINT_TOLERANCE_RAD = 0.05
def warn_if_joints_missed(robot, step_desc: str, *, left=None, right=None) -> None:
    """关节运动报成功后复查实测关节，逐关节打印指令与实测的差。"""
    time.sleep(0.5)
    for side, commanded, read_actual in (
        ("左臂", left, robot.state.get_left_arm_pos_list),
        ("右臂", right, robot.state.get_right_arm_pos_list),
    ):
        if commanded is None:
            continue
        actual = read_actual()
        if actual is None or len(actual) != len(commanded):
            input(f"警告：{step_desc}后无法读取{side}实测关节，按 Enter 继续：")
            continue
        errors = [abs(float(a) - float(c)) for a, c in zip(actual, commanded)]
        worst = max(errors)
        if worst <= _JOINT_TOLERANCE_RAD:
            continue
        print(
            f"警告：{step_desc}报告成功但{side}未到位，"
            f"最大差 {worst:.4f} rad（{np.degrees(worst):.1f} deg）",
            flush=True,
        )
        print(f"  指令={[round(float(value), 4) for value in commanded]}", flush=True)
        print(f"  实测={[round(float(value), 4) for value in actual]}", flush=True)
        print(f"  逐关节差={[round(value, 4) for value in errors]}", flush=True)
        input("请检查机器人状态后按 Enter 继续：")
if __name__ == "__main__":
    eai_run_dir = mkdir_eai_run_dir()
    # 初始化：站点与主流程一致，机械臂使能推迟到操作员确认之后
    config = ConfigLoader(path_manager.config_toml_path).get_config()
    robot_station = TienYi2ProRos2Station(
        robot_dict=config.get("robot", {}),
        camera_dict=config.get("camera", {}),
        hand_dict=config.get("hand", {}),
        force_sensor_dict=config.get("force_sensor", {}),
        control_rate_hz=config.get("basic", {}).get("control_rate_hz", 100),
    )
    time.sleep(1)
    robot = robot_station.get_robot_handle().get("robot")
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="redundant_degrees_weight", value=0.0, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="redundant_degrees_weight", value=0.0, timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_R_controller", parameter_name="acc_limits", value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    robot.mc.set_param(node_name="endpose_single_arm_qp_L_controller", parameter_name="acc_limits", value=[10.5, 10.5, 10.5, 10.5, 10.5, 10.5, 10.5], timeout_sec=3.0)
    grasp_config = settings.TASK["grasp"]
    feather_config = settings.TASK["left_feather_grasp"]
    ready = settings.PRESETS["ready"]
    try:
        """
        准备：使能双臂、张开左手、双臂到 ready 位
        """
        input("即将执行：使能双臂并张开左手，确认安全后按 Enter 继续；Ctrl+C 终止：")
        # 0.1、使能与左手预张开
        robot.mc.enable_all(via_http=True, timeout_sec=3.0)
        robot.mc.activate_controllers(["jointspace_body_controller"], via_http=True, timeout_sec=3.0)
        robot_station.execute_action(
            {"hand": {"position": {"left": settings.HANDS["left_feather_open"]}}}
        )
        time.sleep(0.5)
        input("即将执行：双臂进入主流程 ready 位，确认安全后按 Enter 继续；Ctrl+C 终止：")
        # 0.2、双臂回 ready 位，并复查是否真的到位
        succeeded = direct_act_joints(robot_station, "left", ready["left_arm"])
        succeeded = direct_act_joints(robot_station, "right", ready["right_arm"])
        warn_if_failed(succeeded, "双臂进入 ready 位")
        warn_if_joints_missed(
            robot, "双臂进入 ready 位", left=ready["left_arm"], right=ready["right_arm"]
        )
        """
        #1 按主流程姿态面向箭箱并下降机身
        """
        input("即将执行：腰部面向箭箱并下降机身，确认安全后按 Enter 继续；Ctrl+C 终止：")
        publish_body_height_command(robot_station, height=grasp_config["body_height_grasp"], yaw=settings.PRESETS["waist_face_box"][0], pitch=0.0)
        time.sleep(2)
        """
        #2 识别箭羽并反投影到腰系
        """
        input("即将执行：读取头部相机并计算箭羽空间坐标，确认画面中有箭羽后按 Enter 继续：")
        # 2.1、识别箭羽像素与深度，再反投影到 WAIST_YAW_LINK
        uvd = get_feather_uvd(robot_station, output_dir=eai_run_dir / "feather")
        feather_pose = deproject_uvd(robot_station, uvd)
        print(f"箭羽 UVD [px, px, m]：{[round(float(value), 6) for value in uvd]}", flush=True)
        print(
            "箭羽 WAIST_YAW_LINK [x,y,z,qx,qy,qz,qw]："
            f"{[round(float(value), 6) for value in feather_pose]}",
            flush=True,
        )
        # 2.2、打印工具系换算明细与分轴规划，供上机核对坐标
        current, steps = plan_left_tool_steps(robot_station, feather_pose[:3])
        print(f"当前左手工具位姿：{[round(float(value), 6) for value in current]}", flush=True)
        print("工具系换算明细（位置均为 WAIST_YAW_LINK 下的米）：", flush=True)
        for name, values in describe_left_grasp_transform(robot_station, feather_pose[:3]).items():
            print(f"  {name}: {[round(float(value), 6) for value in values]}", flush=True)
        for step in steps:
            print(
                f"  {step['name']}轴 delta={step['delta_m']:.6f} m "
                f"skip={str(step['skip']).lower()} "
                f"工具目标={[round(float(value), 6) for value in step['target']]}",
                flush=True,
            )
        """
        #3 分轴对准、闭合左手并进入固定抬起位，每个动作前人工确认
        """
        warn_if_failed(
            grasp_and_lift_feather(robot_station, feather_pose[:3], confirm=confirm_action),
            "左手箭羽抓取与抬起",
        )
        lift = settings.PRESETS["left_feather_lift"]
        warn_if_joints_missed(
            robot, "左臂固定抬起", left=lift["left_arm"], right=lift["right_arm"]
        )
        """
        #4 右手张开后分两段靠拢左手接箭：目标位姿保持为左手工具点，分两次改变右手末端参考 offset，最后闭合右手
        """
        # QP 控制器的两段末端参考偏移（米），不叠加到目标位置
        approach_offset_m = np.array([0.0, -0.15, -0.15])
        handover_offset_m = np.array([0.0, 0.0, -0.15])
        left_tool = current_left_tool(robot_station)
        # 工具 x 轴即箭杆方向：右手 x 对齐箭杆保证握在箭线上，绕 x 的滚转取最接近
        # 右手已验证抓箭姿态的那一个，箭正好竖直时即退化为该姿态本身
        arrow_axis = tool_frame.quat_to_matrix(left_tool[3:])[:, 0]
        reference_z = tool_frame.quat_to_matrix(grasp_config["tool_rotation_xyzw"])[:, 2]
        approach_axis = reference_z - float(np.dot(reference_z, arrow_axis)) * arrow_axis
        approach_axis /= np.linalg.norm(approach_axis)
        right_rotation = tool_frame.matrix_to_quat(
            np.column_stack([arrow_axis, np.cross(approach_axis, arrow_axis), approach_axis])
        )
        right_tool = tool_frame.load_tool("right")
        # 4.1、目标位置不加 offset；先算名义工具/TCP 目标，再把 offset 单独交给控制器
        target_tool_pose = np.concatenate([left_tool[:3], right_rotation])
        target_tcp_pose = tool_frame.tcp_from_tool(target_tool_pose, right_tool)
        states = (("侧下方", approach_offset_m), ("正下方", handover_offset_m))
        print(f"左手工具位姿：{[round(float(value), 6) for value in left_tool]}", flush=True)
        print(f"箭杆方向：{arrow_axis.round(6).tolist()}", flush=True)
        print(f"右手名义工具目标：{[round(float(v), 6) for v in target_tool_pose]}", flush=True)
        print(f"右手名义 TCP 目标：{[round(float(v), 6) for v in target_tcp_pose]}", flush=True)
        for name, offset_m in states:
            print(f"  {name}末端参考 offset={[round(float(v), 6) for v in offset_m]}", flush=True)
        # 4.2、右手先张开到引导手型，避免靠拢时撞到左手或箭
        robot_station.execute_action(
            {"hand": {"position": {"right": settings.HANDS["guide"]}}}
        )
        time.sleep(0.5)
        # 4.3、腰部抬起；腰腿在 waist_yaw_link 上游，不影响上面算好的目标
        input("即将执行：腰部抬起，确认安全后按 Enter 继续；Ctrl+C 终止：")
        publish_body_height_command(robot_station, height=grasp_config["body_height_extract"], yaw=settings.PRESETS["waist_face_box"][0], pitch=0.0)
        time.sleep(2)
        # 4.4、名义目标不变，依次切换末端参考 offset 完成两段移动
        for name, offset_m in states:
            confirm_action(f"右手使用{name}末端偏移移动到左手目标")
            warn_if_failed(
                direct_act_tcp(robot_station, "right", target_tcp_pose.tolist(), offset=offset_m.tolist()),
                f"右手到{name}",
            )
        # 4.5、闭合右手接住箭杆
        confirm_action("右手闭合接住箭杆")
        robot_station.execute_action(
            {"hand": {"position": {"right": settings.HANDS["grip"]}}}
        )
        time.sleep(0.5)
        print("左手箭羽抓取分步调试完成", flush=True)
    finally:
        robot_station.shutdown()