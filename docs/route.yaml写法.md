# route.yaml 路线编写指南

在 [config/route.yaml](../config/route.yaml) 的 `steps` 下按执行顺序写动作。每个以 `-` 开头的列表项是一步，`type` 决定这一步使用哪些字段。路线至少要有一步。用空格缩进，同一步的字段左对齐；距离、角度和秒数直接写数字，单位由字段名指定。

## 基础示例

这条路线让小车前进 1 m，原地左转 90°，沿**新的车头方向**前进 0.5 m，然后停车拍照。

```yaml
steps:
  - type: move
    direction: forward
    distance_m: 1.0
  - type: turn
    angle_deg: 90
  - type: move
    direction: forward
    distance_m: 0.5
  - type: photo
    name: checkpoint_1
```

| 动作 | 必填字段（除 `type` 外） | 写法 |
| --- | --- | --- |
| `move` 平移 | `direction`、`distance_m` | 方向相对于当前车身。前进用 `forward`，后退用 `backward`，左、右横移用 `left`、`right`。距离以米为单位，四个方向都写正数。 |
| `turn` 原地转向 | `angle_deg` | 从上往下看，正数向左转，负数向右转。例如 `90` 是左转 90°，`-90` 是右转 90°。角度必须非零。 |
| `photo` 停车拍照 | 无 | 可选 `name`，默认为 `photo`。名称可用 1–64 个字母、数字、下划线或连字符。照片写入小车的 `/tmp/p/`，文件名含运行编号、步骤序号和名称。停车后 3 s 内未收到新图像会跳过本次拍照。 |

同一步也可以写在一行，例如 `- {type: move, direction: backward, distance_m: 0.5}` 表示后退半米。速度、相机话题和停车等待时间统一在 [motion.yaml](../config/motion.yaml) 中设置。每个 `move` 使用同一配置线速度。发令时长按该方向的实测曲线插值，平移距离和转向角度都必须落在对应曲线的范围内。标定流程见[标定步骤](标定步骤.md)。

前进和后退会自动修正横漂，路线字段沿用上表。起步前先用三个静止 IMU 样本估计车身横轴的加速度偏置。扣除偏置后，绝对值小于等于 `min_strafe.accel_deadband_mps2` 的加速度按零处理，再按 IMU 时间戳积分得到横向速度和位移。按本车实测方向，IMU 的 Y 向积分位移为正时使用左移补偿（`linear.y > 0`），为负时使用右移补偿（`linear.y < 0`）。可参考平地静止时 Y 轴的波动调整死区。

左漂超过向右的最小横移距离时叠加向右速度，右漂时同理。每次修正持续该方向标定得到的实测时长，期间保持原前进或后退速度。剩余直行时间不足一次完整修正时，按原计划停车。每段直行都从零横向速度和零位移开始。含直行的视觉分支也会在路线启动时检查两侧最小横移记录。

含转弯的路线需要左右转标定和两个方向的最小转角。起步时记录 IMU 航向，每个实际执行的 `turn` 都将有符号的 `angle_deg` 加到路线目标上。例如起步航向 10°，连续左转 90° 后的目标依次为 100°、190°（等价于 −170°）。转弯停稳后，程序按所需修正方向的实测最小转角判断是否补转。视觉分支和超时默认转角也沿用同一个目标。

## 视觉示例：等绿灯，再按禁行牌位置选路

把等待或识别步骤放在相机能看清目标的位置。下面的例子从停车线前开始。程序完成所选分支后，会回到主列表，继续执行最后的拍照步骤。

```yaml
steps:
  - type: wait_for_green
    roi: [0, 0, 1, 1]
    stable_frames: 3
    timeout_s: 60
  - type: move
    direction: forward
    distance_m: 1.0
  - type: decide
    timeout_s: 15
    default_branch: sign_left
    branches:
      sign_left:   # 牌在画面左侧，这条路线选择右转
        - {type: turn, angle_deg: -90}
      sign_right:  # 牌在画面右侧，这条路线选择左转
        - {type: turn, angle_deg: 90}
  - type: photo
    name: after_junction
```

| 参数 | `wait_for_green` 等灯 | `decide` 选路 |
| --- | --- | --- |
| `stable_frames` | 默认 3。连续达到该帧数且每帧只识别到绿色这一种灯色才放行。 | 默认 2。连续达到该帧数且禁行牌位于同一侧才选定分支。 |
| `confidence` | 默认 0.4，检测置信度阈值。 | 同左。 |
| `timeout_s` | 默认 60 s，指**连续收不到新图像**的时长。超时会继续下一步；只要持续收到新图像且绿灯未确认，车辆就继续等待。 | 默认 15 s，指停车稳定后等待确认牌位的总时长。到时仍未确认，就执行配置的默认动作。 |

`stable_frames` 取正整数，`confidence` 大于 0 且不超过 1，`timeout_s` 取正数。单帧模型推理本身超过 `timeout_s` 会终止路线。

- **限定看灯区域。** `roi` 仅用于 `wait_for_green`，顺序为 `[左, 上, 右, 下]`。坐标从图像左上角起算，按宽、高归一化到 0–1。默认值 `[0, 0, 1, 1]` 表示整幅图像。例如，本车道的灯只出现在右上角时，可用 `[0.5, 0, 1, 0.5]`。
- **定义两个分支。** `decide.branches` 必须同时包含 `sign_left` 和 `sign_right`，每个分支至少写一步。键名表示牌在画面中的位置，车辆如何走由分支里的动作决定。牌中心落在画面宽度的 40%–60% 区间，或同一帧两侧都有牌时，该帧无法确认方向。
- **选择超时动作。** `decide` 可用 `default_branch` 指定超时后执行哪个分支，省略时默认执行 `sign_left`。也可把示例中的 `default_branch: sign_left` 替换为 `default_angle_deg: -90`，表示超时后只右转 90° 再继续主列表。写 `default_angle_deg: 0` 表示直接继续主列表。这两个字段只能选一个。

## 在小车上运行

先启动底盘。路线包含拍照、等灯或识别禁行牌时，还需启动相机并确认有图像。使用默认话题时，可执行 `rostopic hz /camera/color/image_raw` 查看帧率，按 Ctrl+C 结束查看。视觉步骤使用包内的模型，等灯用 `models/ryg.pt`，选路用 `models/jinzhi.pt`。

在小车终端加载工作空间后，**从下面两条启动命令中选一条**。启动会实际执行路线。

```bash
source ~/open_ring_ws/devel/setup.bash

# 执行默认的 config/route.yaml
roslaunch open_ring_car route.launch

# 或执行指定文件，此处使用项目自带的视觉路线
roslaunch open_ring_car route.launch route:="$(rospack find open_ring_car)/config/vision_route.yaml"
```

要运行自己另存的路线，把 `route:=` 后面的值换成该文件在小车上的绝对路径。程序会在首次运动前检查整条路线，包括两个分支和默认转角。若出现“第 N 步配置或标定无效”，按从 1 开始的序号找到该步；分支内的错误还会标出分支名和分支内序号。先核对字段和数值，再核对该方向的标定范围、速度和复测误差。
