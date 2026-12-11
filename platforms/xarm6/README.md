# xArm 6 商超抓取

来源：团队项目 [Liking110626/xarm-shop-demo](https://github.com/Liking110626/xarm-shop-demo)，经授权整理。

`shop/xarm_grasp` 负责机械臂控制、坐标处理和抓取流程，`shop/vision` 处理相机、目标检测与 OCR，`shop/camera_calibration` 负责相机标定。

该案例复用商超的目标确认、观察定位、抓取策略，完成单件商品抓取子任务。机械臂 SDK、相机外参、Robotiq 夹爪与运动参数由 xArm 平台适配。xArm SDK、Orbbec SDK、权重和现场密钥未打包。

截图中 UFACTORY Studio 属于厂商官方软件，其界面不作为团队原创前端成果。
