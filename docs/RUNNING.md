# 运行与验证

## 最小检查

Python 3.10 及以上：

```bash
python tools/check_release.py
```

只读检查发布文件与 Python 语法，不执行应用模块。测试环境、依赖和本次整理验证结果见 [VALIDATION.md](VALIDATION.md)。

## 按平台准备环境

各目录中的 `requirements.txt` 保留原项目依赖说明。部分文件反映赛事现场环境，没有统一锁定版本，建议按设备原运行环境安装并分别建立虚拟环境。

| 平台 | 实际入口 | 需要准备 |
| --- | --- | --- |
| JAKA | `framework/jaka/main_hand.py` | 模型 API、相机 SDK、ROS/控制库、夹爪、抓取服务及语音依赖 |
| 天轶 2.5 酒店 | `platforms/tienyi25/scenarios/hotel/state_machine/direct/hotel_task_3.py` | 对应 xROCS/ROS 环境、导航服务、相机与标定 |
| 天轶 2.5 商超 | `platforms/tienyi25/scenarios/shop/shop_task_18.py` | 同平台运行环境、地图、商品配置、检测权重及 OCR 服务 |
| 天轶 2.5 应急 | `platforms/tienyi25/scenarios/emergency/game_emergency.py` | 场景模型、姿态、地图与对应 SDK |
| 天轶 2.5 投壶 | `platforms/tienyi25/scenarios/throwing/touhu_typro.py` | 检测模型、标定、取箭与投掷参数 |
| xArm 6 | 在 `platforms/xarm6/shop` 下运行 `python -m xarm_grasp` | xArm SDK、Orbbec SDK、相机外参、商品模型与配置 |
| 天轶 2.0 | `platforms/tienyi20/console/server.py`，`shop_grasp/run.sh` | ROS 2、MoveIt、厂商机器人描述及驱动、模型服务 |
| CyberDog 2 | `platforms/cyberdog2/stage/run_all_stages.py` | 配套 LCM 消息/底盘服务、定位与相机运行环境 |
| Astribot | `platforms/astribot/throwing/src/desktop_main.py` | 官方 SDK/Link、DevKit App 骨架、UI 组件库与官方仿真环境 |

## 配置

公开版把设备网络地址设为 `127.0.0.1`，序列号和密钥使用占位值。部署前按实际设备修改配置，并将私有配置保存在忽略的 `*.local.json`、`*.local.yaml` 或环境文件中。

JAKA 可参照 `framework/jaka/.env.example` 设置模型密钥。SDK/驱动、检测权重、URDF 与官方场景须通过各自合法渠道取得。星尘目录保留业务源码，生成的 DevKit 通用文件需由匹配版本的官方开发工具生成；原应用测试中依赖这些文件的部分也需要完整平台环境。

姿态、坐标和运动参数来自特定设备及场地。连接真机前核对关节限位、坐标约定、夹爪方向、工作空间和停止机制，并从单模块调试开始。

## 离线测试

天轶 2.0 的几何与运动反馈测试只依赖 NumPy/SciPy，使用测试夹具记录动作下发，不连接设备：

```bash
python -m pip install numpy scipy
cd platforms/tienyi20
python -m unittest discover -s shop_grasp/tests -p test_motion.py
```

Astribot 纯状态机可单独测试：

```bash
python -m pip install pytest
cd platforms/astribot/throwing
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q tests/test_cartesian_aim.py tests/test_throw.py
```

完整目录中也保留部分硬件测试与历史版本测试，执行前阅读测试内容，选择与本机环境匹配的测试。不要直接对整个 `platforms/` 做无差别测试发现。
