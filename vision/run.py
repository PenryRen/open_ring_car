#!/usr/bin/env python
"""ai_car 统一感知部署 —— 命令行入口。

一次推理同时输出三类结果：

* **人员**         ultralytics YOLO（ai_car/person 训练，mAP50 0.9875）
* **红绿灯**       ultralytics YOLO（ai_car/complex 训练，只取红黄绿三类，mAP50 0.9846）
* **车辆 + 车牌**  PaddleDetection PP-Vehicle + PP-OCRv3（含汉字车牌）

支持图片、图片目录、视频；可视化图片/视频可写盘，结构化结果可导出 JSON。

示例
----
    # 单张图
    python run.py 街景.jpg -o out/街景_标注.jpg --json out/街景.json

    # 整个目录
    python run.py person/images -o out/images

    # 视频，隔 2 帧抽、每 10 个已处理帧做一次车牌 OCR
    python run.py 路口.mp4 -o out/路口_标注.mp4 --stride 2 --ocr-interval 10

    # 只要数据不要图（不出视频，快很多）
    python run.py 路口.mp4 --no-draw --json out/路口.json

    # 只用车辆车牌模块（其余不加载，省显存也省时间）
    python run.py 车.jpg -o out.jpg --no-person --no-traffic
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 允许直接 `python run.py`（把本目录加到 sys.path，好 import aicar）
_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from aicar import (  # noqa: E402
    AICarPipeline,
    Config,
    __version__,
    is_video,
    summarize,
)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='run.py',
        description='ai_car 统一感知：人员 + 红绿灯 + 车辆车牌，一次推理全部输出',
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
        epilog='提示：--stride 是"隔几帧处理"，--ocr-interval 计的是"已处理帧数"，'
               '两者相乘才是源视频上的车牌更新间隔。',
    )
    p.add_argument('source', help='输入图片 / 视频 / 图片目录')
    p.add_argument('-o', '--out', default=None,
                   help='输出路径：图片给文件、视频给文件、目录给目录。省略则只出数据')

    g = p.add_argument_group('模块开关')
    g.add_argument('--no-person', action='store_true', help='不加载人员检测')
    g.add_argument('--no-traffic', action='store_true', help='不加载红绿灯检测')
    g.add_argument('--no-vehicle', action='store_true', help='不加载车辆/车牌检测')

    g = p.add_argument_group('阈值')
    g.add_argument('--person-conf', type=float, default=0.35)
    g.add_argument('--person-iou', type=float, default=0.50)
    g.add_argument('--traffic-conf', type=float, default=0.35)
    g.add_argument('--traffic-ensemble', action='store_true',
                   help='红绿灯同时跑新+旧权重交叉校验（默认只用新权重）')
    g.add_argument('--traffic-iou', type=float, default=0.50)
    g.add_argument('--vehicle-conf', type=float, default=0.50,
                   help='PP-Vehicle 车辆检测阈值')
    g.add_argument('--imgsz', type=int, default=640, help='YOLO 推理分辨率')

    g = p.add_argument_group('设备')
    g.add_argument('--device', default='cuda:0', help="YOLO 设备，如 cuda:0 / cpu")
    g.add_argument('--paddle-device', default='gpu', choices=('gpu', 'cpu'),
                   help='Paddle Inference 设备')

    g = p.add_argument_group('车牌 OCR 调度（按车辆轨迹）')
    g.add_argument('--ocr-interval', type=int, default=10,
                   help='同一条车辆轨迹每 N 个已处理帧做一次车牌 OCR（已稳定后）')
    g.add_argument('--plate-retry', type=int, default=3,
                   help='还没读稳的轨迹重试间隔（已处理帧）；越小采样越多')
    g.add_argument('--plate-max-attempts', type=int, default=40,
                   help='单条轨迹的 OCR 尝试次数上限')
    g.add_argument('--ocr-iou', type=float, default=0.40,
                   help='（已弃用，保留兼容）旧版车框 IoU 缓存阈值')
    g.add_argument('--ocr-ttl', type=int, default=30,
                   help='（已弃用，保留兼容）旧版车牌缓存有效期')
    g.add_argument('--no-chinese', action='store_true',
                   help='车牌只保留字母数字（注意：会关掉中国车牌格式校验）')

    g = p.add_argument_group('车牌质量门控 + 多帧投票')
    g.add_argument('--plate-min-width', type=float, default=24.0,
                   help='车牌框最小宽度(px)，低于此值的读数直接丢弃')
    g.add_argument('--plate-crop-pad', type=float, default=0.15,
                   help='裁剪重定位时车框向外扩的边距比例（0 即关掉裁剪重定位）')
    g.add_argument('--plate-min-score', type=float, default=0.75,
                   help='单次 OCR 置信度下限')
    g.add_argument('--no-plate-strict', action='store_true',
                   help='关闭中国车牌格式校验（省份汉字+字母+5/6 位，字母位不含 I/O）')
    g.add_argument('--plate-votes', type=int, default=2,
                   help='一条轨迹至少要几次有效读数才进入最终车牌列表')
    g.add_argument('--plate-consensus', type=float, default=0.50,
                   help='最终车牌的最低加权共识比')
    g.add_argument('--plate-steady-factor', type=int, default=3,
                   help='投票已稳定后 OCR 间隔放大倍数')
    g.add_argument('--plate-show-weak', action='store_true',
                   help='把票数/共识不足的单次读数也画到图上')
    g.add_argument('--no-plate-special-tail', action='store_true',
                   help='关闭尾位特殊汉字校正（挂/学/警…，需要通用 OCR 兜底）')
    g.add_argument('--no-finalize', action='store_true',
                   help='视频单遍渲染（快，但会看到几帧轨迹早期的错误车牌闪现）')

    g = p.add_argument_group('车辆跟踪')
    g.add_argument('--track-iou', type=float, default=0.30,
                   help='相邻帧车框视为同一辆车的 IoU 阈值')
    g.add_argument('--track-max-age', type=int, default=20,
                   help='轨迹连续多少帧匹配不上后丢弃')

    g = p.add_argument_group('并行')
    g.add_argument('--threads', type=int, default=1,
                   help='帧内三模块的并行线程数；1=串行（实泚 2 可加速约 1.45x）')

    g = p.add_argument_group('视频 / 批量')
    g.add_argument('--stride', type=int, default=1, help='视频抽帧步长')
    g.add_argument('--max-frames', type=int, default=None, help='最多处理多少帧')
    g.add_argument('--recursive', action='store_true', help='目录输入时递归子目录')

    g = p.add_argument_group('输出')
    g.add_argument('--json', default=None, help='结构化结果 JSON 落盘路径')
    g.add_argument('--no-draw', action='store_true',
                   help='只算数据不画图（不能配 -o 出视频，但快很多）')
    g.add_argument('--overlay-tol', type=int, default=8, help='图层合成容差，越大越宽松')
    g.add_argument('--vehicle-label', default='vehicle', help='车辆框上显示的类名')
    g.add_argument('--vehicle-color-index', type=int, default=5,
                   help='车辆框颜色索引；设 0 + --vehicle-label target 即还原上游外观')
    g.add_argument('--no-warmup', action='store_true', help='跳过启动预热')
    g.add_argument('-q', '--quiet', action='store_true', help='少打日志')
    p.add_argument('--version', action='version', version='ai_car deploy {}'.format(__version__))
    return p


def make_config(args) -> Config:
    return Config(
        person_conf=args.person_conf,
        person_iou=args.person_iou,
        traffic_conf=args.traffic_conf,
        traffic_iou=args.traffic_iou,
        traffic_ensemble=args.traffic_ensemble,
        vehicle_conf=args.vehicle_conf,
        imgsz=args.imgsz,
        enable_person=not args.no_person,
        enable_traffic=not args.no_traffic,
        enable_vehicle=not args.no_vehicle,
        yolo_device=args.device,
        paddle_device=args.paddle_device,
        ocr_interval=args.ocr_interval,
        plate_retry_interval=args.plate_retry,
        plate_max_attempts=args.plate_max_attempts,
        ocr_iou=args.ocr_iou,
        ocr_ttl=args.ocr_ttl,
        keep_chinese=not args.no_chinese,
        plate_min_width=args.plate_min_width,
        plate_crop_pad=args.plate_crop_pad,
        plate_min_score=args.plate_min_score,
        plate_strict=not args.no_plate_strict,
        plate_min_votes=args.plate_votes,
        plate_consensus=args.plate_consensus,
        plate_steady_factor=args.plate_steady_factor,
        plate_show_weak=args.plate_show_weak,
        plate_special_tail=not args.no_plate_special_tail,
        finalize_plates=not args.no_finalize,
        track_iou=args.track_iou,
        track_max_age=args.track_max_age,
        module_threads=args.threads,
        overlay_tol=args.overlay_tol,
        vehicle_label=args.vehicle_label,
        vehicle_color_index=args.vehicle_color_index,
        warmup=not args.no_warmup,
        verbose=not args.quiet,
    ).validate()


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    src = Path(args.source)
    if not src.exists():
        print('输入不存在：{}'.format(src), file=sys.stderr)
        return 2
    if args.no_draw and (args.out or src.is_dir()):
        print('--no-draw 不能与 -o 同用（也不支持目录输入，因为那样没有产出）',
              file=sys.stderr)
        return 2

    cfg = make_config(args)
    two_pass = (cfg.finalize_plates and cfg.enable_vehicle and args.out
                and not args.no_draw and is_video(src))
    if not args.quiet:
        print('ai_car deploy {} | 模块={} | YOLO设备={} | Paddle设备={}{}{}'.format(
            __version__,
            ','.join(n for n, on in (('person', cfg.enable_person),
                                     ('traffic', cfg.enable_traffic),
                                     ('vehicle', cfg.enable_vehicle)) if on),
            cfg.yolo_device, cfg.paddle_device,
            ' | 帧内并行={}'.format(cfg.module_threads) if cfg.module_threads > 1 else '',
            ' | 车牌两遍渲染' if two_pass else ''))

    with AICarPipeline(cfg) as pipe:
        results = pipe.process_any(
            src,
            args.out,
            stride=args.stride,
            max_frames=args.max_frames,
            recursive=args.recursive,
            json_path=args.json,
            finalize_plates=not args.no_finalize,
        )
        plate_summary = pipe.plate_summary

    if not isinstance(results, list):
        results = [results]

    stats = summarize(results)
    if not args.quiet:
        print('\n处理帧数：{}'.format(stats['frames']))
        for row in stats['boxes_by_label']:
            print('  {:<6} {:<12} {:>6} 框'.format(
                row['label'], '(' + row['label_cn'] + ')', row['boxes']))

        # 最终车牌：按车辆轨迹投票后每辆车只留一个结论
        if cfg.enable_vehicle:
            print('\n车牌汇总（车辆轨迹 {} 条，过门控 {} 条）：'.format(
                stats['vehicle_tracks'], len(plate_summary)))
            if not plate_summary:
                print('  （没有车牌达到票数/共识门槛，可调 --plate-votes/--plate-consensus '
                      '或 --plate-min-score 放宽）')
            for i, row in enumerate(plate_summary, 1):
                cands = '、'.join('{}x{}'.format(c['text'], c['votes'])
                                  for c in row['candidates'][:3] if c['text'] != row['plate'])
                print('  {}. {:<12} 票数 {:<3} 共识 {:.0%}  轨迹#{:<3} 帧 {}~{}  '
                      '最佳分 {:.2f}'.format(
                          i, row['plate'] or '(未识别)', row['votes'], row['share'],
                          row['track_id'], row['first_frame'], row['last_frame'],
                          row['best_score']), end='')
                print('  其它候选: {}'.format(cands) if cands else '')

        if args.out:
            print('\n输出：{}'.format(args.out))
        if args.json:
            print('JSON：{}'.format(args.json))
    else:
        stats['plate_summary'] = plate_summary
        print(json.dumps(stats, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
