#!/usr/bin/env python3
"""视觉识别与裁判上报后台 worker 入口。

    # 跟随最新的运行目录（路线节点一启动就会创建）
    rosrun open_ring_car vision_worker.py

    # 指定某一次运行，离线回放
    python3 scripts/vision_worker.py --run ~/.ros/open_ring_car/evidence/<run_id> --once

    # 不加载模型，验证文件队列与上报链路
    python3 scripts/vision_worker.py --backend fake --once
"""

import sys
from pathlib import Path

try:
    from open_ring_car.perception.worker import main
except ImportError:  # 未 source devel/setup.bash 时用源码目录兜底
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
    from open_ring_car.perception.worker import main

if __name__ == '__main__':
    raise SystemExit(main())
