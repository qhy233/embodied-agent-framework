# 发布版验证记录

日期：2026-12-11。环境：Windows，Python 3.12。验证在整理后的发布目录执行。

| 检查 | 结果 |
| --- | --- |
| Python 源码语法、JSON 与主要入口 | 通过，具体文件数由 `python tools/check_release.py` 输出 |
| 天轶 2.0 抓取几何及运动反馈 | `test_motion.py` 共 28 项通过 |
| Astribot 末端约束及投掷状态机 | `test_cartesian_aim.py`、`test_throw.py` 共 55 项通过 |

以上离线测试验证参数约束、动作阶段和反馈处理，不连接设备。历史赛事与真机经历见项目说明，本次整理没有新增真机运行验证。

已检查发布目录中的环境文件、私钥格式、常见密钥格式、敏感配置字段、SDK 二进制和模型资产。文件校验见 `provenance/files.json`。GitHub Actions 对无硬件检查和上述离线测试提供持续检查。
