# 天轶 2.5 Pro

`scenarios/hotel`、`shop`、`emergency`、`throwing` 分别保留酒店、商超、应急和投壶的上层应用。`console` 是整机调试前端。

建议以 `scenarios/shop/shop_task_18.py` 和 `shop_runtime_18.py` 为商超主线。前者描述任务顺序，后者衔接导航、OCR、位姿、夹爪与视觉抓取。V14 等早期文件供对照演进使用，各版本入口与运行层应成对阅读。

酒店与商超可对照其导航图、视觉定位、Station 与抓取管线。应急保留多个任务子流程和部分离线测试。投壶按感知、取箭、交接、瞄准和投掷划分模块。

控制台：`console/tienyi2_pro_web.py` 及 `tienyi2_pro_web_static/`。厂商 URDF、Robotiq ZMQ 驱动及 xROCS SDK 未附带，使用配套设备环境安装。姿态和标定数据属于特定现场配置，应按设备重新核对。
