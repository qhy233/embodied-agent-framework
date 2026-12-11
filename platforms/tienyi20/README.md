# 天轶 2.0 Pro 连续服务实践

本目录收录学术年会期间使用的整机控制台及商超抓取模块。

- `console/server.py`、`static/`：控制页面和 HTTP 接口。
- `console/runtime.py`、`core.py`、`tcp_motion.py`：控制下发、TCP 运动与状态处理。
- `console/postures.py`、`posture_session.py`、`body_trajectory.py`：姿态和轨迹组织。
- `shop_grasp/geometry.py`、`camera_geometry.py`：坐标变换和抓取几何。
- `shop_grasp/motion.py`、`robot.py`、`vision.py`：任务阶段、设备适配与感知接口。

完整现场取货、饮水服务和环境整理 Agent 的部分代码仍在设备端，本发布不包含未归档模块。控制台的厂商 URDF、启动身份配置和设备驱动请在现场环境中提供。

旧配置中的网络地址与序列号已替换为占位值。`shop_grasp/tests/test_motion.py` 可在无硬件环境中验证动作几何和反馈处理，详见根目录运行说明。
