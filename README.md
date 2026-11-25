# ROS1 定时运动与 IMU 转向修正

本项目是独立的 ROS1 Noetic catkin 包。推荐车上目录为 `~/open_ring_ws/src/open_ring_car/`。运行时通过 `/cmd_vel` 控制厂家底盘，平移标定读取 `/odom`，转向标定和路线航向修正读取 `/imu0`，拍照时读取 `/camera/color/image_raw`。

## 首次部署

在 Mac 终端创建车上的专用工作空间，并上传整个包：

```bash
ssh mowen@10.142.5.151 'mkdir -p ~/open_ring_ws/src'
scp -r /Users/penry/Documents/open_ring_car mowen@10.142.5.151:open_ring_ws/src/
ssh mowen@10.142.5.151
```

登录小车后，以系统 Noetic 为基础编译。在新开的标定或路线终端中也要加载这个工作空间的 `devel/setup.bash`。

```bash
source /opt/ros/noetic/setup.bash
cd ~/open_ring_ws
catkin_make
source ~/open_ring_ws/devel/setup.bash
rospack find open_ring_car
```

最后一条应输出 `/home/mowen/open_ring_ws/src/open_ring_car`。速度、误差和路线配置均在此目录的 `config/` 下，修改 YAML 后下次启动即生效。

## 启动实车驱动

底盘和相机使用车上已有的厂家驱动。分别在两个小车终端执行对应命令，已运行的驱动可直接复用。

```bash
# 终端 1：底盘、里程计和 IMU
source ~/robot_ws/devel/setup.bash
roslaunch mobot_nav bringup_robot.launch

# 终端 2：路线需要拍照时启动相机
source ~/robot_ws/devel/setup.bash
roslaunch orbbec_camera dabai_dcw2.launch
```

运行时由一个程序独占底盘控制，先退出键盘控制与导航任务。配置为 `config/motion.yaml`，线速度单位 m/s，角速度单位 rad/s。方向均相对当前车身，左转为正。前后左右共用一个线速度，当前配置为 0.3 m/s。左右旋转共用 1.0 rad/s。

## 现场标定

每个方向单独运行一次。每次按回车，小车执行**一次真实动作**；先摆好车辆，为当次显示的时长留出空间。可在相邻试跑间将车放回起点。首次前进半米时用卷尺记录实际位移并与程序输出比较。若反馈和地面测量不符，先检查里程计。原地转向也可用地面角标核对。程序以停稳等待结束时的反馈为测量值，按实际制动时间调整 `settle_s`。

```bash
source ~/open_ring_ws/devel/setup.bash
rosrun open_ring_car calibrate_linear.py forward
rosrun open_ring_car calibrate_linear.py backward
rosrun open_ring_car calibrate_linear.py left
rosrun open_ring_car calibrate_linear.py right
rosrun open_ring_car calibrate_turn.py ccw
rosrun open_ring_car calibrate_turn.py cw
```

平移按 `linear_distances_m` 中的目标距离试跑并复测，每个方向生成一条距离与发令时长的曲线。转弯先跑 1、2、3、4、5 s。样本没有覆盖目标时提示补测，使用单调分段线性插值反查时长。直线各距离、转弯 90° 和 180° 分别独立复测，使用配置误差判定。平移误差包含横漂。每个方向通过后写入 `~/.ros/open_ring_car/calibration.yaml`，记录实测曲线、各目标时长与复测误差。反馈误差衡量标定重复性；地面绝对精度需独立尺量或量角验证。

左右转标定完成后，在车上运行 `rosrun open_ring_car calibrate_min_turn.py`。脚本每个方向提示一次，按回车后自动测完该方向的全部短转动作。测试范围、步长和允许误差在 `config/motion.yaml` 的 `min_turn` 中设置。两个方向均合格后，实测角度与对应时长写入同一份标定配置。详见[最小可转角测量](docs/标定步骤.md#4-测量最小可转角)。

## 跑路线

编辑 `config/route.yaml`。每段平移使用正距离和方向，每段转弯使用带符号的角度，拍照可选填 `name`。路线只接受本方向标定范围内的距离或角度。动作前检查整条路线所需的标定、速度、误差及时间上限；速度有变时重新标定该速度对应的方向。误差收紧至历史复测结果之外时亦需重新标定。

```bash
source ~/open_ring_ws/devel/setup.bash
roslaunch open_ring_car route.launch
# 自定义文件
roslaunch open_ring_car route.launch config:=/absolute/path/motion.yaml route:=/absolute/path/route.yaml
```

标定脚本可用 `_config:=/absolute/path/motion.yaml` 指定相同配置。含转弯的路线在起步前读取一次 IMU 航向。每次执行转弯，把指令角度加到上次的目标上，先按标定时长转动，再停车测量。误差严格大于修正方向的最小可转角时，用该角度对应的实测发令时长补转一次，停稳再测。偏差仍超限就重复此过程。默认每步最多补转 8 次，仍超限则停车并终止路线。照片写入车载电脑的 `/tmp/p/`。

## 视觉选路与红绿灯

包内 `models/jinzhi.pt`、`models/ryg.pt` 来自“社区识别”官方交通例程。路线节点直接读取 ROS 相机话题并在车上推理。视觉路线需要在运行该节点的 Python 3 环境中同时能导入 `rospy`、`cv_bridge` 和 `ultralytics`。复用车上已有的 YOLO/PyTorch 环境时，应保留与车载平台匹配的 PyTorch。官方例程列出的 Ultralytics 版本为 8.4.48。

启动底盘和相机、加载工作空间后，可先检查依赖，再选择视觉路线运行：

```bash
python3 -c 'import rospy, cv_bridge; from ultralytics import YOLO'
roslaunch open_ring_car route.launch route:="$(rospack find open_ring_car)/config/vision_route.yaml"
```

示例从停车线前起步。连续确认绿灯后前进 1 m，到分岔口停车识别禁行牌，转向后再前进 0.5 m。按赛场调整这两段距离和分支动作，完成相应方向的标定。首次联调可临时把移动和转弯步骤换成不同名称的 `photo` 步骤，核对选中的分支后再实车行驶。

- `wait_for_green` 使用 `ryg.pt`。正常收图时，检查区域内连续 `stable_frames` 帧（默认 3 帧）只有绿灯才放行。红灯、黄灯、灯色冲突或未检出都清零计数。用 `roi: [左, 上, 右, 下]` 指定本车道灯的观察区域，坐标为相对整幅图的 0 到 1，默认整幅图。场上有其他车道信号灯时，应先在停车位置确认这一区域。
- `decide` 使用 `jinzhi.pt` 的 `nogo` 类别。以未镜像、朝前的相机画面为准，框中心在左侧 40% 触发 `sign_left`，在右侧 40% 触发 `sign_right`。中央 20%、左右同时有牌或未检出均继续观察。默认连续确认 2 帧。两个分支都要配置，键名表示牌的位置，分支中的动作决定绕行方向。执行所选分支一次后继续后面的公共步骤。
- `decide.timeout_s` 是选路的总等待时间（默认 15 秒）。到期仍未确认牌位，包括相机断流时，执行一次默认动作，然后继续公共路线。可填 `default_angle_deg: -90` 右转 90°，正值左转，0 表示直接继续；也可用 `default_branch: sign_right` 执行对应分支的全部步骤。两个字段只能选一个，均省略时默认执行 `sign_left` 分支。默认转角也须通过标定预检。
- `wait_for_green.timeout_s` 是相机连续断流的时限（默认 60 秒）。停车后一直没有新帧，或距最后一张有效新帧达到该时限，小车就继续下一步。每张有效新帧都会重置断流计时，即使画面里是红灯、黄灯或没有灯。持续收到这类画面时，小车会一直等绿灯。
- 两个步骤均可设置 `confidence`（默认 0.4）。识别期间保持零速。只使用停车后时间戳递增且未过期的图像，过期阈值取 `motion.yaml` 的 `sensor_timeout_s`。拍照步骤等候新帧 3 秒后仍未收到，会记录并跳过该张照片。推理或底盘控制发生错误时仍会停车并报告错误。

## 裁判机上报与本地联调

包内自带**不依赖 ROS** 的上报客户端 `open_ring_car.referee`（只依赖 `requests`）、本地模拟裁判机和配置档切换脚本，没有真实裁判机也能把上报链路完整跑通。

```bash
# 一条命令：起模拟裁判机 → 自检 + 单图 + 多图上报 → 校验落盘 → 关进程
bash tools/test_referee_local.sh --with-negative
```

分终端手动跑：

```bash
# 终端 1：模拟裁判机，浏览器打开 http://127.0.0.1:18080/ 看收件箱
python3 tools/mock_judge.py --port 18080 --team 本地调试战队

# 终端 2：切到本地配置（写入 ~/.config/referee/config.json）
python3 tools/use_referee.py local
PYTHONPATH=src python3 -m open_ring_car.referee selftest
```

模拟机只依赖标准库，实现 `POST /api/hello`、`POST /api/report`（`multipart/form-data` 与 `urlencoded` 都接受）、收件箱页面 `/`、`/api/reports`、`/api/health` 和证据图 `/images/<file>`；队伍名不一致或裁判台锁定返回 403，未知 `task` 返回 400，与真实裁判机语义一致。`--fail-first N`、`--slow SEC`、`--lock`、`--team` 可注入失败，用来验证客户端重试、超时与拒绝处理。

比赛现场只换配置：

```bash
python3 tools/use_referee.py match      # config/referee.match.json
python3 tools/use_referee.py --show     # 查看当前生效配置
```

`config/referee.match.json` 需要改两处：`base_url` 改成现场裁判机地址，`team` 改成报名队伍名。也可用环境变量临时覆盖而不改文件：

```bash
REFEREE_URL=http://10.20.0.5:8080 REFEREE_TEAM=我们的队伍 \
  PYTHONPATH=src python3 -m open_ring_car.referee hello
```

命令行附带 `hello`、`report`、`selftest` 三个子命令，参数为 `--url`、`--team`、`--timeout`、`--retries`、`--config`、`--quiet`。单次最多 `max_images`（默认 4，裁判机上限 9）张证据图。模拟机数据默认落在 `~/.ros/open_ring_car/mock_judge/`（`reports.jsonl` + `images/`）。完整说明与排障表见 [裁判机本地联调](docs/裁判机本地联调.md)。

## 视觉识别与后方上报

识别不占用行车时间：路线里的 `capture` 步骤只负责**停车连拍几张照片就继续走**，
推理、多帧投票和上报由独立的 worker 进程在后台完成，两者只通过目录里的任务文件交换。

```yaml
- type: capture
  station: A街区
  task: crowd        # crowd / plate / sign
  shots: 6
  interval_s: 0.3
- {type: move, direction: forward, distance_m: 0.8}
- type: capture
  station: A街区
  task: crowd
  shots: 6
  final: true        # 同一站点两批照片合并投票后只上报一次
```

启动 worker（独立 Python 环境，需要 torch/ultralytics）：

```bash
rosrun open_ring_car vision_worker.py
# 或
python3 scripts/vision_worker.py --config "$(rospack find open_ring_car)/config/vision.yaml"
```

`capture` 不产生运动，因此**不需要方向标定**；`move`/`turn` 仍走原有标定曲线。
误差控制分四层：单帧质量门控（模糊/过曝/dHash 去重）、单次停车连拍、同一站点多批
照片合并投票、结论稳定度门槛。不稳定结论默认只留档不上报，可在
`config/vision.yaml` 的 `aggregate.report_low_confidence` 打开。

路线结束（`ROUTE_DONE`）后 worker 处理完队列再退出。每个站的投票过程写入
`~/.ros/open_ring_car/evidence/<run_id>/stations/<站点>__<任务>.json`，
上报账本在 `reports.jsonl`。

视觉代码用 `tools/sync_vision.py` 从 Ros2_Car 同步（默认不含权重）：

```bash
python3 tools/sync_vision.py --source ~/jupyter/ai_car/Ros2_Car/vision
AICAR_WEIGHTS_DIR=/已有权重目录 python3 scripts/vision_worker.py
```

完整字段表、阈值说明、排障见 [视觉流水线](docs/视觉流水线.md)；示例路线见
`config/report_route.example.yaml`。

验证：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -v        # 单测
PYTHON=~/miniconda3/envs/aicar/bin/python \
  bash tools/test_pipeline_local.sh                              # 端到端
```
