# 来源、授权和外部依赖

本发布版本以团队原创的任务、适配、前端和测试代码为主。团队已确认原创部分可公开。项目负责人另已确认 JAKA 核心获作者授权，可按 MIT 许可公开。该授权不延伸到其依赖的第三方软件、模型、厂商资产及商标。

| 内容 | 来源 | 本仓库处理 |
| --- | --- | --- |
| JAKA 具身 Agent 核心 | [Embodied-LLM-Tools-2026/Zhipu_Pr_JAKA](https://github.com/Embodied-LLM-Tools-2026/Zhipu_Pr_JAKA)，原始来源 [haitaoshen66/Zhipu_Pr_JAKA](https://github.com/haitaoshen66/Zhipu_Pr_JAKA) | 经作者授权，保留核心源码并按 MIT 发布。排除环境文件、运行记录、SDK 子模块及模型 |
| 酒店迎宾任务 | [YizhuoPip/agent-zyz](https://github.com/YizhuoPip/agent-zyz) | 团队原创应用代码，经授权整理 |
| xArm 商超任务 | [Liking110626/xarm-shop-demo](https://github.com/Liking110626/xarm-shop-demo) | 团队原创应用代码，经授权整理 |
| 天轶商超、应急、投壶与控制台 | 团队赛事及后续项目归档 | 上层应用、公开接口调用、测试和示例配置 |
| 星尘投壶应用 | 团队黑客松与官方仿真接口实践 | 保留业务逻辑和控制适配。SDK、DevKit 通用骨架、官方场景及模型不打包 |
| CyberDog 2 赛段代码 | 团队小米杯归档 | 保留赛段编排和上层控制。生成的 LCM 消息代码、厂商运动控制实现及更新脚本不打包 |

## 需要另行安装或取得的依赖

- [xArm-Python-SDK](https://github.com/xArm-Developer/xArm-Python-SDK)：官方仓库标示 BSD-3-Clause。本仓库仅调用其接口，不附带 SDK。
- [Orbbec pyorbbecsdk](https://github.com/orbbec/pyorbbecsdk)：按官方版本的许可证与安装说明使用。未复制其源码、二进制或相机固件。
- [CyberDog ROS 2](https://github.com/MiRoboticsLab/cyberdog_ros2)：官方项目标示 Apache-2.0。CyberDog 2 设备实际使用的 LCM 消息与运动接口应与固件配套，仓库中的应用代码不能替代配套运行环境。
- 天轶/xROCS、JAKA 控制库、Astribot SDK/Link/DevKit、厂商 Robotiq ZMQ 驱动：通过设备方提供的合法渠道安装，遵循对应版本许可。未将未确认可再分发的 SDK、机器人 URDF、网格及平台通用骨架纳入本发布。
- YOLO、PaddleOCR、SAM、ZeroGrasp、语音模型等：按实际使用版本分别处理代码、权重和数据许可。模型权重不随仓库发布。

## 发布时所作处理

清除 `.env`、密钥、账户凭据、运行日志、个人资料、报销与申报材料。现场网络地址和设备序列号改为占位配置。原有动作、姿态和标定参数仅供理解实现，部署时按实际设备重新核对。

`provenance/files.json` 记录整理后源码的来源与校验值，`provenance/upstreams.json` 记录可获取的上游版本。原项目提交历史未整库转入，避免将历史配置或运行材料带入公开仓库。

根目录 MIT 许可适用于本仓库有权授权的内容。各依赖继续遵守原许可。本说明及仓库发布不授予任何厂商商标、模型数据集或设备资产的额外使用权。
