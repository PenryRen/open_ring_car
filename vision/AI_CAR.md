# ai_car 视觉部署包（接入 `patrol_sim` 的四函数接口）

本目录里的 `aicar/`、`vendor/`、`models/`、`run.py` 来自 ai_car 的统一感知部署包，
整体拷入 `vision/` 后与 `patrol_vision` 并存。对外只暴露**一个算法文件**：

```
vision/ai_car_algorithm.py      <-- ROS 集成时 vision_algorithm 指向它
```

契约见 [`docs/vision_integration.md`](../docs/vision_integration.md)。本文件是视觉
成员按该指南 §6 提交的说明：依赖、权重、验证结果与已知边界。

> ⚠️ **不要移动 `ai_car_algorithm.py`**。`patrol_vision.algorithm` 只把算法文件
> **所在目录**插进 `sys.path`，而 `aicar/`、`vendor/`、`models/` 都是相对它定位的，
> 挪到子目录（如 `examples/`）会导致 `import aicar` 失败。

---

## 1. 目录与权重

```
vision/
├── ai_car_algorithm.py        四函数适配层（唯一对 ROS 暴露的接口）
├── patrol_vision/             官方视觉工具包（含 runner / 类型 / 输出）
├── aicar/                     统一感知库（person / traffic / vehicle 三个模块）
├── vendor/                    从 PaddleDetection 抽出的最小车辆车牌链路 + 中文字体
├── models/                    权重（约 225 MB，**不入 Git**，见 .gitignore）
│   ├── person/best.pt                        5.4 MB
│   ├── traffic/best.pt                       5.4 MB
│   └── ppvehicle/
│       ├── mot_ppyoloe_l_36e_ppvehicle/      200 MB   车辆检测
│       ├── ch_PP-OCRv3_det_infer/            3.9 MB   车牌检测
│       └── ch_PP-OCRv3_rec_infer/            12 MB    车牌字符识别
├── run.py                     本地可视化调试用的命令行（图片/视频/目录）
└── requirements-ai_car.txt    依赖清单 + 安装顺序说明（务必看注释）
```

| 模块 | 权重来源 | 指标 |
| --- | --- | --- |
| 人员检测 | 本项目 `ai_car/person` 自训（YOLO） | mAP50 **0.9875** / mAP50-95 0.8675 |
| 红绿灯检测 | 本项目 `ai_car/complex` 自训（YOLO，只取红黄绿三类） | mAP50 **0.9846** / mAP50-95 0.9496 |
| 车辆 + 车牌 | PaddleDetection 官方 PP-Vehicle + PP-OCRv3 | 上游官方模型 |

**权重获取方式**：三个权重目录整体拷自 ai_car 部署包，无需联网下载。
`models/` 因github大小限制只能从外部下载，下载后解压放在`models/`根目录即可，放别处时可设`AICAR_WEIGHTS_DIR` 指向权重根目录（其下应有 `person/`、`traffic/`、`ppvehicle/`）。

---

## 2. 依赖与环境

Python **3.10**。`requirements-ai_car.txt` 顶部的注释是唯一的权威安装说明 ——
**torch 与 paddle 必须分别走各自的源**，顺序错了 pip 直接 `ResolutionImpossible`：

```bash
conda create -n aicar python=3.10 -y && conda activate aicar

# ① torch 走 cu126 轮子（与 paddle 的 CUDA 12.6 对齐，否则 nvidia-* 一半 12.4 一半 12.6）
pip install torch==2.6.0+cu126 torchvision==0.21.0+cu126 \
            --index-url https://download.pytorch.org/whl/cu126
# ② paddle 必须 --no-deps（否则它会把 nvidia-nccl-cu12 升到 2.25.1，与 torch 的 2.21.5 冲突）
pip install paddlepaddle-gpu==3.3.1 --no-deps \
            -i https://www.paddlepaddle.org.cn/packages/stable/cu126/
# ③ 其余公共依赖
pip install -r requirements-ai_car.txt
# ④ 注册 conda 钩子，自动设 FLAGS_enable_pir_api=0（Paddle 3.x 加载旧格式模型的必需开关）
mkdir -p $CONDA_PREFIX/etc/conda/activate.d
echo 'export FLAGS_enable_pir_api=0' > $CONDA_PREFIX/etc/conda/activate.d/zz-aicar-pir.sh
```

`patrol_vision` 不需要安装，`PYTHONPATH` 指到 `vision/` 即可（或 `pip install -e vision`）。
`pyserial` 仅在配置了串口时才用，未配置时不会 import。

**`FLAGS_enable_pir_api=0` 只在 `import paddle` 之前设才有效**，本包有代码兜底
（`aicar/__init__.py` 与 `vendor/pipeline/plate_api.py` 开头各有一处 `setdefault`）。

CPU 也能跑（`AICAR_YOLO_DEVICE=cpu AICAR_PADDLE_DEVICE=cpu`），只是慢很多。

---

## 3. 用法一：四函数适配层（ROS 用）

```bash
ros2 launch patrol_sim mapping.launch.py vision:=true \
    vision_algorithm:="$PWD/vision/ai_car_algorithm.py"
```

单独本地验证四函数（不需要 ROS、不需要串口）：

```bash
# 逐帧结果写 JSONL；文件必须不存在
PYTHONPATH=vision python -m patrol_vision \
    --source front_camera.mp4 \
    --algorithm vision/ai_car_algorithm.py \
    --results /tmp/ai_car_results.jsonl

# 只跑其中一个函数
PYTHONPATH=vision python -m patrol_vision --source 街景.jpg \
    --algorithm vision/ai_car_algorithm.py --task people
```

### 语义映射

| 函数 | 返回 | 实现 |
| --- | --- | --- |
| `classify_scene` | `set` | 检出人员加 `person`；检出红/黄/绿灯加 `traffic_light`；有非空车牌读数加 `license_plate`；都没有返回 `set()` |
| `detect_traffic_light` | `'red'`/`'yellow'`/`'green'`/`None` | 红黄绿三类里取**置信度最高**的一个；一个都没有返回 `None`，不抛异常。灯位（north/south）与航点的关联由 ROS 适配层负责 |
| `detect_people` | `PeopleResult` | `community` = `person` 框数；`non_community` = `person_suspicious` 框数（已与队友确认按"非社区人员"处理）；`total` = 本帧人员框总数，因此恒满足 `total == community + non_community` |
| `recognize_plates` | `PlateResult` | **本帧车辆轨迹的投票结论**（不是本帧原始 OCR 输出），同帧内按车辆保留条目；读不到返回 `PlateResult(0, [])` |

### 实现要点

* **一帧只推理一次**。`Algorithm.run()` 对四个函数各传一份 `image.copy()`，同一帧会被
  调用**四次**。适配层按图像内容做 `blake2b` 指纹缓存，内容没变就复用上一帧的结果，
  否则三个模型会被跑四遍。缓存键只在成功推理后提交，失败帧重试不能读取上一帧结果。帧序号也只在内容变化时递增，画面静止不会白耗 OCR 调度预算。
* **车牌是跨帧有状态的**。复用部署包的车辆轨迹跟踪 + 多帧加权投票（整串投票 / 逐位投票 /
  按读取间隔切段）。跟踪器靠 `track_max_age`（默认 20 帧）淘汰陈旧轨迹；若在同一进程内
  重启仿真，应调用 `ai_car_algorithm.reset()`，否则上一轮的投票会串到新一轮。
* **模型在模块导入时加载一次**并预热，启动约 11 秒，之后逐帧复用。

### 环境变量（全部可选，均有默认值）

| 变量 | 默认 | 说明 |
| --- | --- | --- |
| `AICAR_WEIGHTS_DIR` | `vision/models` | 权重根目录（含 `person/`、`traffic/`、`ppvehicle/`） |
| `AICAR_YOLO_DEVICE` | `cuda:0` | ultralytics 设备，可 `cpu` |
| `AICAR_PADDLE_DEVICE` | `gpu` | Paddle Inference 设备，可 `cpu` |
| `AICAR_THREADS` | `2` | 帧内三模块并行线程数（实测 1.46x） |

`AICAR_WEIGHTS_DIR` 需在 `import aicar` 之前设置（与其他环境变量同理）。

---

## 4. 用法二：本地可视化调试（`run.py`）

四个算法函数**不返回图像**，所以想看带框的标注结果时用部署包自带的命令行：

```bash
cd vision
python run.py ../front_camera.mp4 -o /tmp/out.mp4 --json /tmp/out.json   # 默认两遍渲染（车牌最干净）
python run.py 街景.jpg -o /tmp/out.jpg                                   # 单张图
python run.py 图片目录 -o /tmp/out --recursive                           # 整个目录
python run.py 路口.mp4 --no-draw --json /tmp/out.json                    # 只要数据，快
```

完整选项见 `python run.py --help`。它和四函数适配层**共用同一个 `aicar` 包与同一套
默认参数**，只是额外做绘制与两遍渲染。

---

## 5. 本地验证结果

样本：`front_camera.mp4`（640×480、15 fps、**1931 帧**），单进程 P40，
`AICAR_THREADS=2`、`draw=False`（即 ROS 实际路径）。

### 处理耗时（每帧）

| 均值 | 中位 | p95 | 最大 | 吞吐 |
| --- | --- | --- | --- | --- |
| **69.6 ms** | 60.5 ms | 151.4 ms | 301.4 ms | ≈ 14.4 fps |

远优于 ROS 侧"连续 3 帧、每帧不超过 1 秒"的要求。峰值出现在需要跑车牌 OCR 的帧。
启动加载三个模型约 11 s。

### 各类识别结果

| 项目 | 结果 |
| --- | --- |
| 场景类别 | 空集 809 帧；`person+traffic_light` 475；`traffic_light` 262；`person` 184；含 `license_plate` 的共 201 帧 |
| 人员 | 逐帧框总数 = **1314 个 `person` + 188 个 `person_suspicious`**，与部署包逐框统计完全一致；单帧最多 6 人；`total == community + non_community` 在 1931 帧上**全部成立** |
| 红绿灯 | `None` 1154 帧；`red` 396；`green` 222；`yellow` 159（计数单位是**帧**，与部署包的"框数"不是同一口径） |
| 车牌 | 全片共出现 **9 种**文本；稳定收敛到 `苏AB8Q62`（110 帧，1355~1464）与 `冀D7B5Q2`（50 帧，1489~1566） |

### 与部署包的一致性

用部署包的**单遍在线模式**（`run.py --no-draw --no-finalize`，与四函数适配层同一条路径）
在同一视频上复跑后逐帧对比：

| 对比项 | 结果 |
| --- | --- |
| 逐帧车牌集合 | **1931 / 1931 帧完全一致（100.00%）** |
| 出现的车牌文本集合 | 两侧均为同样 9 种 |
| 逐帧人数 | **0 帧不一致** |

即适配层是部署包在线路径的等价封装，没有引入额外行为差异。

### 5.1 可选扩展任务：垃圾分类 / 仪表 / 火灾 / 单车倒伏

四函数不变；`analyze_garbage` / `read_gauge` / `detect_fire` / `detect_bike`
只在观察站点被显式选中时运行（`--task garbage|gauge|fire|bike`）。权重放在
`models/{garbage,fire,bike}/best.pt` 与 `models/ocr/general/`，OCR 为**进程内
通用 PP-OCRv3**（不依赖内网 8010 服务）。站点配置、参数与红绿灯权重更新说明见
[`docs/inspection_garbage_gauge.md`](../docs/inspection_garbage_gauge.md)。

---

## 6. 已知边界

1. **单遍在线显示会在轨迹早期闪几帧错车牌**。这是在线决策的固有代价：轨迹刚出现时
   证据不足。实测本视频会先后闪现 `沪AD6057`→`沪ADB057`→`苏AD8052`，第 1355 帧起
   才稳定成正确答案 `苏AB8Q62`；部署包文档记录的行为与此完全一致。
   这是**显示层**的问题，判断"画面里有哪些车牌"以及最终列表不受影响。
   需要一份干净的最终车牌列表时，用 `run.py` 的默认**两遍渲染**（离线可用，实时不可用）。
2. **红绿灯只给"当前画面里最可信的那个信号"**，不做 north/south 灯位关联 ——
   函数签名里拿不到 ROS 的 `target_signal`，灯位与航点的映射由 ROS 适配层负责。
   这也意味着**同一画面里出现多个灯时，只会返回其中一个**（取置信度最高）。
3. **`person_suspicious` 按约定视为"非社区人员"**，不是重训出来的二分类。若后续改用
   `complex` 权重训练出的 `community_person` / `non_community_person`，只需改
   `detect_people` 的标签映射。
4. **`--task` 单项模式不会省模型**：适配层在导入时就加载全部三个模块，只跑
   `--task people` 也一样会加载 Paddle 链路。想轻量地反复调单个模块，直接用
   `run.py --no-person --no-traffic` / `--no-vehicle`。
5. **车牌依赖"车牌都在车上"这一前提**，走的是"先找车、再在车框里找车牌"的链路
   （裁剪重定位会把车牌框从约 26 px 放大到约 43 px，OCR 成功率显著提升）。
   若比赛里出现脱离车身单独竖立的车牌牌面，这条链路会整体漏检。
