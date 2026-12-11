# 体系结构与阅读顺序

## 一、任务调度与设备控制分开

JAKA 核心的 `robot/app/startup.py` 负责系统装配，`command_dispatcher.py` 负责命令分发。`robot/` 是推荐入口，`voice/` 保留主要历史实现和兼容命名空间。

重点阅读：

1. `framework/jaka/main_hand.py`：交互和组件装配。
2. `framework/jaka/voice/agents/task_executive.py`、`task_plan/schema.py`、`plan_runner.py`：任务计划及阶段推进。
3. `framework/jaka/voice/agents/function_call/processor.py`：模型输出到工具调用的处理。
4. `framework/jaka/voice/control/action_registry.py`、`executor.py`、`skill_contracts.py`：技能登记、执行及约束。
5. `framework/jaka/voice/control/world_model.py`、`recovery_manager.py`：状态记录与恢复逻辑。

具体可用技能由代码注册表、模型配置和设备服务共同决定。技能契约中的前置条件是框架表达方式，部署时还要核对执行路径是否有相应检查。

## 二、场景流程与原子动作分开

商超 `shop_task_18.py` 以 `Step` 组合描述流程，`shop_runtime_18.py` 提供 OCR、导航、位姿、夹爪和抓取动作。它保留同一任务生命周期的 Station，避免每一步重新初始化机器人连接。

商品 ID、层高、左右手、抓取方向、夹爪闭合与 TCP 偏移集中在配置和策略选择中。酒店与商超的导航图、视觉定位和操作接口可以对照阅读。场景变化通过更换目标模型、点位及动作顺序处理。

## 三、设备适配保留硬件差异

xArm 6 把 `vision/`、`camera_calibration/`、`xarm_grasp/` 分开。识别、定位、接近和夹持的任务顺序可以复用，机械臂 SDK、标定和夹爪参数由平台目录维护。

天轶 2.0 的 `shop_grasp/geometry.py` 处理坐标变换和抓取几何，`motion.py` 组织阶段动作，`robot.py` 处理 SDK/ROS 接入。该划分便于单独测试几何与反馈判断。

## 四、前端参与调试和人工接管

两个天轶控制台分别面向对应设备版本，提供关节、底盘、相机及姿态操作。查看运行状态后再触发下一阶段，能帮助排查模块通信、坐标与控制权问题。不同控制台的机器人描述文件、设备驱动和现场启动参数由设备环境提供。

## 五、下一步统一什么

当前仓库保留各平台原有模块结构。研究重点是进一步统一技能的输入输出、坐标系、执行状态和失败原因，把赛事中已经验证的任务组织经验转化为可对照的接口规范。
