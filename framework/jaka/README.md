# JAKA 具身 Agent 核心

来源：[Embodied-LLM-Tools-2026/Zhipu_Pr_JAKA](https://github.com/Embodied-LLM-Tools-2026/Zhipu_Pr_JAKA)，原始来源：[haitaoshen66/Zhipu_Pr_JAKA](https://github.com/haitaoshen66/Zhipu_Pr_JAKA)。本次收录已获作者授权，采用根目录 MIT 许可。上游版本见 `../../provenance/upstreams.json`。

本目录保留核心系统源码。`robot/` 为推荐包入口，`voice/` 保留规划、工具调用、控制和感知的兼容实现。主程序为 `main_hand.py`。

建议从 `robot/app/startup.py`、`command_dispatcher.py` 阅读组件装配与命令分发，再看 `voice/agents/task_executive.py`、`plan_runner.py`、`function_call/processor.py` 和 `voice/control/executor.py`。

`skill_contracts.py` 描述技能的前置条件、执行约束和失败码，`world_model.py` 与恢复模块组织执行状态及后续处理。设备接口、感知模型与服务地址需要按现场环境配置。

环境密钥、日志、模型、相机配置、Orbbec SDK 子模块和二进制未转入本仓库。请按原作者及官方依赖文档准备运行环境，参见根目录 [运行说明](../../docs/RUNNING.md)。本目录不是硬件驱动的替代实现。
