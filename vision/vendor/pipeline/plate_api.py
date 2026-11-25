# Copyright (c) 2024 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
车牌识别的 Python API（不依赖命令行，适合 Jupyter / 脚本 / 服务）。

命令行等价物::

    python deploy/pipeline/pipeline.py \\
        --config deploy/pipeline/config/infer_cfg_ppvehicle.yml \\
        --image_file=test/car.jpg --device=gpu

改用 Python::

    import sys; sys.path.insert(0, 'deploy/pipeline')
    from plate_api import VehiclePlateRecognizer

    rec = VehiclePlateRecognizer()          # 默认 GPU；模型只加载一次
    for item in rec.predict('test/car.jpg'):
        print(item['plate'], item['bbox'])

    rec.save('test/car.jpg', 'out.jpg')     # 保存带标注的图

与命令行的差异：命令行在**视频**模式下会接入 MOT 跟踪 + 多帧投票，本模块的
``predict_video`` 是逐帧独立识别（无跟踪、无投票），车牌框不会带 track id。
需要跟踪/投票/违章检测等完整功能时仍请用命令行。
"""

import os
import sys

import contextlib

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 路径准备
# ---------------------------------------------------------------------------
# pipeline.py 依赖"脚本所在目录在 sys.path 上"（直接 python 执行脚本时 Python
# 会自动加，被 notebook / 其他脚本 import 时不会），所以要显式补上：
#   deploy/pipeline -> ppvehicle.*, cfg_utils, download
#   deploy          -> python.*
_HERE = os.path.dirname(os.path.abspath(__file__))
_DEPLOY = os.path.abspath(os.path.join(_HERE, '..'))
_REPO = os.path.abspath(os.path.join(_DEPLOY, '..'))
for _p in (_HERE, _DEPLOY, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from cfg_utils import argsparser, merge_cfg  # noqa: E402
from download import auto_download_model, is_url  # noqa: E402
from ppvehicle.vehicle_plate import PlateRecognizer  # noqa: E402
from ppvehicle.vehicle_plateutils import get_rotate_crop_image  # noqa: E402
from python.infer import Detector  # noqa: E402
from python.preprocess import decode_image  # noqa: E402
from python.visualize import (  # noqa: E402
    visualize_box_mask, visualize_vehicleplate)

DEFAULT_CONFIG = os.path.join(_HERE, 'config', 'infer_cfg_ppvehicle.yml')

# 权重根目录的环境变量名，与 aicar/config.py 的 WEIGHTS_DIR_ENV 保持一致：
# 配置里以 'models/' 开头的相对路径按这个目录解析（见 _resolve_repo_path）。
_WEIGHTS_DIR_ENV = 'AICAR_WEIGHTS_DIR'

# 关闭 PIR（Paddle 3.x 新 IR）。官方预测模型是旧格式（model.pdmodel），
# 不开这个开关会报 "Cannot open file .../model.json"。
# 命令行下由 conda 的 activate.d 脚本设置，import 场景下这里兜底。
os.environ.setdefault('FLAGS_enable_pir_api', '0')


@contextlib.contextmanager
def _suppress_stdout():
    """临时吞掉 Python 层的 print。

    只管 Python 层；C++ 的 printf 需要额外做 fd 重定向（见 _load_quietly）。
    两层都要，因为 Jupyter 里 ipykernel 会把 sys.stdout 换成自己的 OutStream，
    此时单纯 dup2(fd 1) 对 print() 完全无效。
    """
    with open(os.devnull, 'w') as devnull:
        with contextlib.redirect_stdout(devnull):
            yield


def _resolve_repo_path(value):
    """把配置里的相对路径按**仓库根**解析成绝对路径。

    配置中 model_dir / word_dict_path 等写的是相对仓库根的路径，命令行下靠
    cwd 恰好是仓库根才成立；作为库被 import 时 cwd 可能是任意目录，必须显式解析。

    另外支持 ``AICAR_WEIGHTS_DIR``：配置里以 ``models/`` 开头的路径属于**权重**，
    可用环境变量把它们指到别处（权重放大盘、代码留仓库）；其余路径
    （如 ``vendor/pipeline/ppvehicle/rec_word_dict.txt``）是随代码走的资源，
    始终跟着 ``_REPO``。规则与 ``aicar/config.py::_resolve_weight_path()`` 一致。
    """
    if not isinstance(value, str) or is_url(value):
        return value
    if os.path.isabs(value):
        return value
    override = os.environ.get(_WEIGHTS_DIR_ENV, '').strip()
    if override:
        base = os.path.expanduser(override)
        norm = value.replace('\\', '/').lstrip('./')
        if norm == 'models':
            return os.path.normpath(base)
        if norm.startswith('models/'):
            return os.path.normpath(os.path.join(base, norm[len('models/'):]))
    return os.path.normpath(os.path.join(_REPO, value))


def _to_rgb(image, assume_bgr=True):
    """统一把各种输入转成 RGB ndarray（检测模型要求 RGB）。

    支持：文件路径 / bytes / np.ndarray / PIL.Image。
    np.ndarray 默认按 **BGR** 解释（cv2.imread 的约定），传 RGB 时设
    ``assume_bgr=False``。灰度图会自动扩成 3 通道。
    """
    if isinstance(image, str):
        return decode_image(image, {})[0]  # 内部已是 RGB
    if isinstance(image, (bytes, bytearray)):
        arr = np.frombuffer(image, dtype='uint8')
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError('bytes 无法解码为图片')
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if image.__class__.__module__.startswith('PIL'):
        arr = np.array(image.convert('RGB'))
        return np.ascontiguousarray(arr)
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_BGRA2RGB if assume_bgr
                           else cv2.COLOR_RGBA2RGB)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        if assume_bgr:
            arr = cv2.cvtColor(arr, cv2.COLOR_BGR2RGB)
    else:
        raise ValueError('不支持的图像形状: %r' % (arr.shape, ))
    return np.ascontiguousarray(arr)


class VehiclePlateRecognizer(object):
    """车辆检测 + 车牌检测 + 车牌字符识别的封装。

    模型在 ``__init__`` 里一次性加载（GPU 上约 1~3 秒），请复用同一个实例，
    不要在循环里反复构造。

    Args:
        config (str): pipeline 配置文件路径，默认 ppvehicle 配置。
        device (str): 'gpu' 或 'cpu'。
        keep_chinese (bool|None): True 保留省份汉字（如 '苏AB8Q62'），False 转成
            拉丁缩写（如 'JS-AB8Q62'）。None 表示沿用配置文件里的设置。
        threshold (float|None): 车辆框置信度阈值，None 表示用配置的 crop_thresh。
        run_mode (str): 'paddle' / 'trt_fp32' / 'trt_fp16' / 'trt_int8'。
        quiet (bool): 是否压制底层加载日志。
    """

    def __init__(self,
                 config=DEFAULT_CONFIG,
                 device='gpu',
                 keep_chinese=None,
                 threshold=None,
                 run_mode='paddle',
                 quiet=True):
        config = os.path.abspath(config)
        if not os.path.isfile(config):
            raise FileNotFoundError('配置文件不存在: %s' % config)

        # 复用官方参数解析器，这样上游新增参数也不会漏掉
        parser = argsparser()
        self.args = parser.parse_args(
            ['--config', config, '--device', str(device)])
        self.args.device = self.args.device.upper()  # 底层按 'GPU'/'CPU' 比较

        self.cfg = merge_cfg(self.args)
        self.device = self.args.device
        self.run_mode = run_mode

        # 相对路径 -> 绝对路径（cwd 不一定是仓库根）
        self.cfg['DET']['model_dir'] = _resolve_repo_path(
            self.cfg['DET']['model_dir'])
        plate_cfg = self.cfg['VEHICLE_PLATE']
        for key in ('det_model_dir', 'rec_model_dir', 'word_dict_path'):
            plate_cfg[key] = _resolve_repo_path(plate_cfg[key])

        # 仍然是 URL 时自动下载（已本地化过就不会走到这里）
        for key in ('det_model_dir', 'rec_model_dir'):
            downloaded = auto_download_model(plate_cfg[key])
            if downloaded:
                plate_cfg[key] = downloaded
        downloaded = auto_download_model(self.cfg['DET']['model_dir'])
        if downloaded:
            self.cfg['DET']['model_dir'] = downloaded

        if keep_chinese is not None:
            plate_cfg['keep_chinese'] = bool(keep_chinese)
        self.keep_chinese = bool(plate_cfg.get('keep_chinese', False))
        self.quiet = bool(quiet)

        self.threshold = (float(threshold) if threshold is not None else
                          float(self.cfg.get('crop_thresh', 0.5)))

        # ---- 加载模型 ----
        if quiet:
            self._load_quietly()
        else:
            self._load_models()

    # -- 加载 ---------------------------------------------------------------
    def _load_models(self):
        det_cfg = self.cfg['DET']
        self.detector = Detector(
            det_cfg['model_dir'], self.args.device, self.run_mode,
            det_cfg.get('batch_size', 1), self.args.trt_min_shape,
            self.args.trt_max_shape, self.args.trt_opt_shape,
            self.args.trt_calib_mode, self.args.cpu_threads,
            self.args.enable_mkldnn)
        self.plate = PlateRecognizer(self.args, self.cfg['VEHICLE_PLATE'])

    def _load_quietly(self):
        """加载模型时底层会打不少日志（Python 的 print + C++ 的 printf），全部静音。

        只重定向 fd 是不够的：sys.stdout 在非 TTY 下是块缓冲，print() 只是写进
        缓冲区，真正的 write(1) 可能发生在 fd 恢复之后，于是日志“迟到泄漏”。
        所以在 dup2 前后都必须 flush。
        """
        # 两种手段都要，缺一不可：
        # - contextlib.redirect_stdout 管 Python 层。它替换的是 sys.stdout 对象，
        #   所以即使 ipykernel 已把 sys.stdout 换成自己的 OutStream 也照样有效；
        #   反之，只做 fd 重定向在 Jupyter 里对 print() 完全无效。
        # - dup2 重定向 fd 1/2 管 C++ 层的 printf。
        sys.stdout.flush()
        sys.stderr.flush()
        saved_out, saved_err = os.dup(1), os.dup(2)
        devnull_fd = os.open(os.devnull, os.O_WRONLY)
        try:
            os.dup2(devnull_fd, 1)
            os.dup2(devnull_fd, 2)
            with open(os.devnull, 'w') as devnull, \
                    contextlib.redirect_stdout(devnull), \
                    contextlib.redirect_stderr(devnull):
                self._load_models()
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(saved_out, 1)
            os.dup2(saved_err, 2)
            os.close(devnull_fd)
            os.close(saved_out)
            os.close(saved_err)

    # -- 推理 ---------------------------------------------------------------
    def _detect(self, rgb):
        """跑一次车辆检测并过滤，返回过滤后的 {'boxes','boxes_num'}。

        Detector.predict_image 每批都会 print('Test iter N')，在 notebook 里
        逐帧循环时很吵，所以统一在这里静音。
        """
        if self.quiet:
            with _suppress_stdout():
                det_res = self.detector.predict_image([rgb], visual=False)
        else:
            det_res = self.detector.predict_image([rgb], visual=False)
        return self.detector.filter_box(det_res, self.threshold)

    def detect_vehicles(self, image, assume_bgr=True):
        """只做车辆检测，返回 [{'bbox': [x1,y1,x2,y2], 'box': [x,y,w,h], 'score': s}]。"""
        rgb = _to_rgb(image, assume_bgr=assume_bgr)
        res = self._detect(rgb)
        out = []
        for box in res['boxes']:
            x1, y1, x2, y2 = [float(v) for v in box[2:6]]
            out.append({
                'bbox': [x1, y1, x2, y2],
                'box': [x1, y1, x2 - x1, y2 - y1],
                'score': float(box[1]),
            })
        return out

    def predict(self, image, assume_bgr=True, want_crop=True, boxes=None):
        """识别一张图，返回每个车辆一条记录。

        Args:
            image: 文件路径 / bytes / np.ndarray(BGR) / PIL.Image。
            assume_bgr (bool): ndarray 是否按 BGR 解释。
            want_crop (bool): 是否额外返回车牌小图（**BGR**，可直接 cv2.imwrite）。
            boxes (list|None): ``[[x1,y1,x2,y2], ...]``。给了就**跳过车辆检测**，
                只对这些框做车牌检测 + 字符识别。[ai_car 本地改动]
                用途：调用方已经跑过 :meth:`detect_vehicles` 时（比如为跟踪器
                每帧都要检测一次），再跑一遍检测就是纯浪费；而且按轨迹调度 OCR
                时往往只想对画面里的**部分**车辆做识别。

        Returns:
            list[dict]，每项字段：
                plate       str  车牌字符串，未识别出为 ''
                plate_score float 车牌识别置信度，未识别出为 0.0
                plate_bbox  list|None  车牌在整图中的外接矩形 [x1,y1,x2,y2]
                crop        ndarray|None 车牌小图（BGR），want_crop=False 时为 None
                bbox        list 车辆框 [x1,y1,x2,y2]
                box         list 车辆框 [x,y,w,h]
                score       float 车辆检测置信度
        """
        rgb = _to_rgb(image, assume_bgr=assume_bgr)
        return self._predict_rgb(rgb, want_crop=want_crop, boxes=boxes)

    def predict_batch(self, images, assume_bgr=True, want_crop=False):
        """批量识别多张图，返回 list[list[dict]]。"""
        return [
            self.predict(im, assume_bgr=assume_bgr, want_crop=want_crop)
            for im in images
        ]

    def _predict_rgb(self, rgb, want_crop=True, boxes=None):
        """核心流程：车辆检测 -> 按框裁车 -> 车牌检测 -> 字符识别。

        ``boxes`` 非空时跳过车辆检测，直接用它作为车辆框（[ai_car 本地改动]，
        见 :meth:`predict` 的说明）。
        """
        if boxes is None:
            det_res = self._detect(rgb)
            boxes = det_res['boxes']
        else:
            # [ai_car 本地改动] 调用方只给了 [x1,y1,x2,y2]，补成内部 det_res 的
            # [?, score, x1, y1, x2, y2] 布局（下游只读 box[2:6] 当坐标）。
            boxes = [[0.0, 1.0, float(b[0]), float(b[1]), float(b[2]), float(b[3])]
                     for b in boxes]
        if len(boxes) == 0:
            return []

        h_im, w_im = rgb.shape[:2]
        plates_all = []
        for box in boxes:
            x1, y1, x2, y2 = [int(v) for v in box[2:6]]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w_im, x2), min(h_im, y2)
            crop = rgb[y1:y2, x1:x2]
            rec = {
                'plate': '',
                'plate_score': 0.0,
                'plate_bbox': None,
                'crop': None,
                'bbox': [float(v) for v in box[2:6]],
                'box': [float(x1), float(y1), float(x2 - x1),
                        float(y2 - y1)],
                'score': float(box[1]),
            }
            if crop.size == 0:
                plates_all.append(rec)
                continue

            # 车牌检测（四点框）
            plate_boxes, _ = self.plate.platedetector.predict_image([crop])
            plate_boxes = plate_boxes[0] if len(plate_boxes) else np.zeros(
                (0, 4, 2))
            if len(plate_boxes) == 0:
                plates_all.append(rec)
                continue

            # 取第一个车牌框作为"主车牌"，同时保留原始四点框
            pts = np.asarray(plate_boxes[0]).reshape(-1, 2)
            px1, py1 = pts.min(axis=0)
            px2, py2 = pts.max(axis=0)
            rec['plate_bbox'] = [
                float(px1 + x1), float(py1 + y1), float(px2 + x1),
                float(py2 + y1)
            ]

            # 逐框识别。这里刻意保持上游 get_platelicense() 的**原始嵌套结构**：
            #   predict_text() 返回元组 (rec_res, dt)，而 check_plate() 用
            #   text_info[0][0][0] 取字符串 —— 这个 [0][0][0] 能取到完整车牌，
            #   正是靠元组多出来的那一层。若"顺手"把元组拆成 rec_res，
            #   索引会取到首字符（'苏'），随后 len(text) > 2 不成立、结果变空。
            plate_pcar_list = []
            best = ('', 0.0)
            best_crop = None
            for pbox in plate_boxes:
                plate_img = get_rotate_crop_image(crop, pbox)
                plate_texts = self.plate.textrecognizer.predict_text([plate_img])
                plate_pcar_list.append(plate_texts)
                rec_res, _dt = plate_texts
                if rec_res and rec_res[0][0]:
                    text, score = rec_res[0][0], float(rec_res[0][1])
                    if score >= best[1]:
                        best = (text, score)
                        best_crop = plate_img

            final = self.plate.check_plate([plate_pcar_list])['plate']
            rec['plate'] = final[0] if final else ''
            rec['plate_score'] = best[1]
            if want_crop and best_crop is not None:
                # 车牌小图来自 RGB 车辆图，转成 BGR 以符合 cv2 的惯用约定
                # （这样 cv2.imwrite 出来颜色才是对的）
                rec['crop'] = cv2.cvtColor(best_crop, cv2.COLOR_RGB2BGR)
            plates_all.append(rec)

        return plates_all

    # -- 可视化 -------------------------------------------------------------
    def visualize(self, image, results=None, assume_bgr=True):
        """在图上画出车辆框 + 车牌文字，返回 **BGR** ndarray（可直接 cv2.imwrite）。

        与命令行输出的画法一致：车辆框用 visualize_box_mask，车牌文字用
        visualize_vehicleplate（黄色、框内底部、自适应字号）。
        """
        rgb = _to_rgb(image, assume_bgr=assume_bgr)
        if results is None:
            results = self._predict_rgb(rgb, want_crop=False)

        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not results:
            return bgr

        boxes = np.array([[
            0, r['score'], r['bbox'][0], r['bbox'][1], r['bbox'][2],
            r['bbox'][3]
        ] for r in results],
                         dtype=np.float32)
        plates = [r['plate'] for r in results]

        # 车辆框：visualize_box_mask 需要 xyxy
        # （它内部的 draw_box 会 print class_id/confidence，一并静音）
        if self.quiet:
            with _suppress_stdout():
                vis = visualize_box_mask(
                    rgb, {'boxes': boxes}, labels=['target'],
                    threshold=self.threshold)
        else:
            vis = visualize_box_mask(
                rgb, {'boxes': boxes}, labels=['target'],
                threshold=self.threshold)
        vis = np.ascontiguousarray(np.copy(vis))
        bgr = cv2.cvtColor(vis, cv2.COLOR_RGB2BGR)
        # 车牌文字：visualize_vehicleplate 需要 [cls, score, x, y, w, h]
        draw_boxes = boxes.copy()
        draw_boxes[:, 4:6] = draw_boxes[:, 4:6] - draw_boxes[:, 2:4]
        return visualize_vehicleplate(bgr, plates, draw_boxes)

    def save(self, image, out_path, results=None, assume_bgr=True):
        """识别并保存带标注的图，返回 out_path。"""
        vis = self.visualize(image, results=results, assume_bgr=assume_bgr)
        out_dir = os.path.dirname(os.path.abspath(out_path))
        if out_dir and not os.path.isdir(out_dir):
            os.makedirs(out_dir)
        cv2.imwrite(out_path, vis)
        return out_path

    # -- 视频（逐帧，无跟踪）------------------------------------------------
    def predict_video(self,
                      video_path,
                      out_path=None,
                      stride=1,
                      max_frames=None,
                      show=False):
        """逐帧识别视频，可选写出带标注的视频。

        注意：**没有** MOT 跟踪与多帧投票（命令行视频模式有）。逐帧识别在单帧
        模糊时会抖动，适合演示或低要求场景。

        Args:
            video_path (str): 输入视频。
            out_path (str|None): 输出视频路径；None 表示不写文件。
            stride (int): 抽帧间隔，>1 可提速。
            max_frames (int|None): 最多处理多少帧（None 表示全部）。
            show (bool): 是否在本地窗口播放（Jupyter 里没用）。

        Returns:
            list[dict]，每帧一项：{'frame_id': int, 'results': [...]}。
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError('无法打开视频: %s' % video_path)

        writer = None
        if out_path:
            fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            out_dir = os.path.dirname(os.path.abspath(out_path))
            if out_dir and not os.path.isdir(out_dir):
                os.makedirs(out_dir)
            writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*'mp4v'),
                                     max(1.0, fps / stride), (w, h))

        frames = []
        frame_id = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                if frame_id % stride == 0:
                    res = self.predict(frame)  # cv2 读出来就是 BGR
                    frames.append({'frame_id': frame_id, 'results': res})
                    if writer is not None:
                        vis = self.visualize(frame, results=res)
                        writer.write(vis)
                    elif show:
                        cv2.imshow('plate', self.visualize(frame, results=res))
                        if cv2.waitKey(1) & 0xFF == ord('q'):
                            break
                    if max_frames and len(frames) >= max_frames:
                        break
                frame_id += 1
        finally:
            cap.release()
            if writer is not None:
                writer.release()
            if show:
                cv2.destroyAllWindows()
        return frames

    # -- 便捷输出 -----------------------------------------------------------
    @staticmethod
    def summarize(results):
        """把 predict() 的结果格式化成一张文本表（方便 Jupyter 里 print）。"""
        if not results:
            return '(未检测到车辆)'
        lines = ['%-14s %-8s %-24s %-8s' % ('车牌', '车牌置信度', '车辆框(x,y,w,h)',
                                             '车置信度')]
        lines.append('-' * 60)
        for r in results:
            lines.append('%-14s %-10.4f %-24s %-8.4f' % (
                r['plate'] or '(未识别)',
                r['plate_score'],
                '(%d, %d, %d, %d)' % tuple(int(v) for v in r['box']),
                r['score'],
            ))
        return '\n'.join(lines)


_default = None


def get_recognizer(**kwargs):
    """获取一个进程内共享的识别器（重复调用不会重复加载模型）。

    在 Jupyter 里推荐这样用，避免每个 cell 都重新加载模型::

        from plate_api import get_recognizer
        rec = get_recognizer()          # 第一次调用时加载
    """
    global _default
    if _default is None or kwargs:
        _default = VehiclePlateRecognizer(**kwargs)
    return _default
