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
通用文字识别（PP-OCRv3 det + rec）的 Python API，供内网 OCR 服务调用。

⚠️ 关键：不要用 ``output_inference/ch_PP-OCRv3_det_infer`` /
``ch_PP-OCRv3_rec_infer`` —— 那两个是**车牌专用**微调版（PP-Vehicle 流水线用的），
拿去识别普通文档会大面积漏检（实测同一张发票图：车牌版 0 个框，通用版 5 个框）。
本模块默认使用 ``output_inference/ppocr_v3_general/{det,rec}``（PaddleOCR 官方
PP-OCRv3 中文模型，共约 16MB）。

用法::

    import sys; sys.path.insert(0, 'deploy/pipeline')
    from ocr_api import GeneralOCR

    ocr = GeneralOCR()                      # 默认 GPU，模型只加载一次（可复用）
    r = ocr.recognize('test/xxx.jpg')
    print(r['text'])
    for line in r['lines']:
        print(line['text'], line['score'], line['box'])

    ocr.save_visualized('test/xxx.jpg', 'out.jpg')   # 画出框和文字
"""

import os
import sys
import math
import time
import contextlib
from types import SimpleNamespace

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# 路径准备（被 import 时 cwd 不一定是仓库根，必须显式补 sys.path）
# ---------------------------------------------------------------------------
_HERE = os.path.dirname(os.path.abspath(__file__))          # <pkg>/vendor/pipeline
_DEPLOY = os.path.abspath(os.path.join(_HERE, '..'))        # <pkg>/vendor
_REPO = os.path.abspath(os.path.join(_DEPLOY, '..'))        # <pkg>（vision/ 或 deploy/）
#: 权重根目录，与 aicar/config.py 的 AICAR_WEIGHTS_DIR 保持一致。
_WEIGHTS_DIR = os.environ.get('AICAR_WEIGHTS_DIR', '').strip() or \
    os.path.join(_REPO, 'models')
for _p in (_HERE, _DEPLOY, _REPO):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ppvehicle.vehicle_plate import TextRecognizer  # noqa: E402
from ppvehicle.vehicle_plateutils import (  # noqa: E402
    create_predictor, get_rotate_crop_image)
from ppvehicle.vehicleplate_postprocess import build_post_process  # noqa: E402
from python.preprocess import (  # noqa: E402
    preprocess, NormalizeImage, Permute, Resize_Mult32)

from PIL import ImageFont  # noqa: E402

# 官方 PP-OCRv3 预测模型是旧 IR 格式，Paddle 3.x 不关这个开关会报找不到 model.json
os.environ.setdefault('FLAGS_enable_pir_api', '0')

DEFAULT_MODEL_ROOT = os.path.join(_WEIGHTS_DIR, 'ocr', 'general')
DEFAULT_DET_DIR = os.path.join(DEFAULT_MODEL_ROOT, 'det')
DEFAULT_REC_DIR = os.path.join(DEFAULT_MODEL_ROOT, 'rec')
# 这个字典文件虽然叫 rec_word_dict，但内容就是 PaddleOCR 官方的 ppocr_keys_v1
# （6622 个汉字/符号 + 空格，共 6625 类），通用识别可直接复用。
DEFAULT_DICT = os.path.join(_HERE, 'ppvehicle', 'rec_word_dict.txt')
# 中文可视化字体（与车牌可视化共用仿宋）
_FONT_PATH = os.path.join(_DEPLOY, 'ppdet', 'utils', 'simfang.ttf')


def _make_args(device='gpu', run_mode='paddle', cpu_threads=10,
               enable_mkldnn=False):
    """造一个 create_predictor 需要的 args（避免依赖 argsparser 的 --config）。"""
    return SimpleNamespace(
        device=str(device).upper(),
        run_mode=run_mode,
        cpu_threads=cpu_threads,
        enable_mkldnn=enable_mkldnn,
        trt_min_shape=[1, 3, 64, 64],
        trt_max_shape=[1, 3, 960, 960],
        trt_opt_shape=[1, 3, 320, 320],
        trt_calib_mode=False)


@contextlib.contextmanager
def _mute():
    """同时压制 Python print 与 C++ printf（只做一样会漏日志，见 plate_api）。"""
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
            yield
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.dup2(saved_out, 1)
        os.dup2(saved_err, 2)
        os.close(devnull_fd)
        os.close(saved_out)
        os.close(saved_err)


def to_rgb(image, assume_bgr=True):
    """把 路径 / bytes / ndarray / PIL.Image 统一成 RGB uint8 ndarray。"""
    if isinstance(image, str):
        im = cv2.imread(image, cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError('读不到图片: %s' % image)
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if isinstance(image, (bytes, bytearray)):
        arr = np.frombuffer(bytes(image), dtype='uint8')
        im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if im is None:
            raise ValueError('bytes 不是合法图片')
        return cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    if image.__class__.__module__.startswith('PIL'):
        return np.ascontiguousarray(np.array(image.convert('RGB')))
    arr = np.asarray(image)
    if arr.ndim == 2:
        return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_GRAY2RGB))
    if arr.ndim == 3 and arr.shape[2] == 4:
        code = cv2.COLOR_BGRA2RGB if assume_bgr else cv2.COLOR_RGBA2RGB
        return np.ascontiguousarray(cv2.cvtColor(arr, code))
    if arr.ndim == 3 and arr.shape[2] == 3:
        if assume_bgr:
            return np.ascontiguousarray(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB))
        return np.ascontiguousarray(arr)
    raise ValueError('不支持的图像形状: %r' % (arr.shape, ))


class DBTextDetector(object):
    """PP-OCRv3 的 DB 文字检测器。

    与 ``ppvehicle.vehicle_plate.PlateDetector`` 的唯一区别是预处理/后处理参数：
    车牌版写死 ``limit_type='min', 736``（要把小车牌放大），通用 OCR 应用
    PaddleOCR 默认的 ``limit_type='max', 960``（只为大图缩边，不放大）。

    Args:
        limit_side_len: 长边超过该值才缩放；小于该值的图保持原样。
        limit_type: 'max'（PaddleOCR 默认，推荐）/ 'min'。
        box_thresh: 文本框置信度阈值。
        unclip_ratio: DB 的框扩张系数。
    """

    def __init__(self, args, model_dir=DEFAULT_DET_DIR, limit_side_len=960,
                 limit_type='max', thresh=0.3, box_thresh=0.6,
                 unclip_ratio=1.5, use_dilation=True):
        self.args = args
        self.limit_side_len = int(limit_side_len)
        self.limit_type = limit_type
        self.pre_process_list = {
            'Resize_Mult32': {
                'limit_side_len': int(limit_side_len),
                'limit_type': limit_type,
            },
            'NormalizeImage': {
                'mean': [0.485, 0.456, 0.406],
                'std': [0.229, 0.224, 0.225],
                'is_scale': True,
            },
            'Permute': {}
        }
        self.postprocess_op = build_post_process({
            'name': 'DBPostProcess',
            'thresh': thresh,
            'box_thresh': box_thresh,
            'max_candidates': 1000,
            'unclip_ratio': unclip_ratio,
            'use_dilation': use_dilation,
            'score_mode': 'fast',
        })
        cfg = {'det_model_dir': model_dir}
        self.predictor, self.input_tensor, self.output_tensors, _ = \
            create_predictor(args, cfg, 'det')

    def _preprocess(self, rgb):
        ops = [
            Resize_Mult32(**self.pre_process_list['Resize_Mult32']),
            NormalizeImage(**self.pre_process_list['NormalizeImage']),
            Permute(),
        ]
        im, im_info = preprocess(rgb, ops)
        return np.stack([im], axis=0), [im_info['im_shape'] /
                                        im_info['scale_factor']]

    def detect(self, rgb):
        """返回原图坐标系下的文本框 boxes[N,4,2] float32。"""
        img, shape_list = self._preprocess(rgb)
        self.input_tensor.copy_from_cpu(img)
        self.predictor.run()
        outputs = [t.copy_to_cpu() for t in self.output_tensors]
        res = self.postprocess_op({'maps': outputs[0]}, shape_list)[0]
        return _filter_boxes(res['points'], rgb.shape[:2])


class GeneralOCR(object):
    """PP-OCRv3 中英文通用识别（det + rec）。

    模型在 ``__init__`` 里一次性加载（GPU 约 2~4 秒），**请复用同一个实例**，
    不要每个请求都新建。实例本身不是线程安全的，多线程服务请加锁串行调用
    （``deploy/ocr_service/server.py`` 已用全局锁处理）。

    Args:
        device: 'gpu' / 'cpu'。
        det_model_dir / rec_model_dir / word_dict_path: 一般不用改。
        limit_side_len / limit_type: 检测阶段的长边限制（默认 960 / 'max'）。
        box_thresh: 文本框置信度阈值（调低→框更多、误检更多）。
        rec_batch_num: 识别批大小。
        quiet: 是否压制底层加载日志。
    """

    def __init__(self,
                 device='gpu',
                 det_model_dir=DEFAULT_DET_DIR,
                 rec_model_dir=DEFAULT_REC_DIR,
                 word_dict_path=DEFAULT_DICT,
                 limit_side_len=960,
                 limit_type='max',
                 box_thresh=0.6,
                 unclip_ratio=1.5,
                 rec_batch_num=6,
                 rec_image_shape=(3, 48, 320),
                 quiet=True,
                 warmup=True):
        for name, path in (('det_model_dir', det_model_dir),
                           ('rec_model_dir', rec_model_dir),
                           ('word_dict_path', word_dict_path)):
            if not os.path.exists(path):
                raise FileNotFoundError(
                    '%s 不存在: %s\n通用模型下载见 deploy/ocr_service/README.md'
                    % (name, path))

        self.device = str(device).upper()
        self.args = _make_args(self.device)
        self.det_model_dir = det_model_dir
        self.quiet = quiet
        # 注意：contextlib.contextmanager 生成的对象**只能用一次**，
        # 所以这里每次调用都新建，不能缓存成 self._ctx。
        with self._quiet_ctx():
            self.detector = DBTextDetector(
                self.args, det_model_dir, limit_side_len=limit_side_len,
                limit_type=limit_type, box_thresh=box_thresh,
                unclip_ratio=unclip_ratio)
            self.recognizer = TextRecognizer(self.args, {
                'rec_model_dir': rec_model_dir,
                'word_dict_path': word_dict_path,
                'rec_image_shape': list(rec_image_shape),
                'rec_batch_num': int(rec_batch_num),
            }, use_gpu=self.device == 'GPU')
        if warmup:
            self.recognize(np.full((64, 200, 3), 255, dtype=np.uint8))

    # -- 推理 ---------------------------------------------------------------
    def _quiet_ctx(self):
        return _mute() if self.quiet else contextlib.nullcontext()

    def detect(self, image, assume_bgr=True):
        rgb = to_rgb(image, assume_bgr=assume_bgr)
        with self._quiet_ctx():
            boxes = self.detector.detect(rgb)
        return [np.asarray(b, dtype='float32') for b in boxes]

    def recognize(self, image, assume_bgr=True, min_score=0.0,
                  merge_lines=True):
        """整图识别。

        Args:
            image: 路径 / bytes / ndarray / PIL.Image。
            assume_bgr: ndarray 是否按 BGR 解释（cv2.imread 的约定）。
            min_score: 丢弃识别置信度低于该值的行。
            merge_lines: 是否把同一行的多个框合成一行文本。

        Returns:
            dict::

                {
                  'success': True,
                  'image': {'width': w, 'height': h},
                  'lines': [{'text': str, 'score': float,
                             'box': [[x, y] * 4]}],       # 阅读顺序
                  'paragraphs': [str, ...],
                  'text': str,                                 # 全部行拼接
                  'elapsed_ms': {'det': .., 'rec': .., 'total': ..},
                }
        """
        rgb = to_rgb(image, assume_bgr=assume_bgr)
        h, w = rgb.shape[:2]

        t0 = time.time()
        with self._quiet_ctx():
            boxes = self.detector.detect(rgb)
        t_det = time.time() - t0

        items = []
        t1 = time.time()
        if len(boxes):
            crops = [get_rotate_crop_image(rgb, np.asarray(b, dtype='float32'))
                     for b in boxes]
            with self._quiet_ctx():
                rec_res, _ = self.recognizer.predict_text(crops)
            for box, (text, score) in zip(boxes, rec_res):
                text = _normalize_text(text)
                if not text or float(score) < float(min_score):
                    continue
                items.append({
                    'text': text,
                    'score': round(float(score), 4),
                    'box': [[int(round(x)), int(round(y))]
                            for x, y in np.asarray(box).reshape(4, 2)],
                })
        t_rec = time.time() - t1

        items.sort(key=_reading_order_key)
        lines = _merge_into_lines(items) if merge_lines else items
        paragraphs = _group_paragraphs(lines)
        return {
            'success': True,
            'image': {'width': int(w), 'height': int(h)},
            'lines': lines,
            'paragraphs': paragraphs,
            'text': '\n'.join(p for p in paragraphs),
            'elapsed_ms': {
                'det': round(t_det * 1000, 1),
                'rec': round(t_rec * 1000, 1),
                'total': round((time.time() - t0) * 1000, 1),
            },
        }

    def recognize_text(self, image, **kwargs):
        """只要纯文本，省得自己取 ['text']。"""
        return self.recognize(image, **kwargs)['text']

    # -- 可视化 -------------------------------------------------------------
    def draw(self, image, result=None, assume_bgr=True):
        """在图上画框 + 文字，返回 BGR ndarray（可直接 cv2.imwrite）。

        文字用 PIL + 仿宋渲染：cv2.putText 只支持 Hershey 字体，中文会变 ``?``。
        """
        from PIL import Image, ImageDraw

        rgb = to_rgb(image, assume_bgr=assume_bgr)
        if result is None:
            result = self.recognize(rgb, assume_bgr=False)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).copy()
        for ln in result['lines']:
            pts = np.array(ln['box'], dtype=np.int32).reshape(-1, 1, 2)
            cv2.polylines(bgr, [pts], True, (0, 200, 0), 2)

        pil = Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        drw = ImageDraw.Draw(pil)
        for ln in result['lines']:
            x0, y0, x1, y1 = _box_metrics(ln)
            size = max(12, int(min((y1 - y0) * 0.7, (x1 - x0) * 0.9, 40)))
            try:
                font = ImageFont.truetype(_FONT_PATH, size)
            except OSError:                      # 字体缺失时退化为默认字体
                font = ImageFont.load_default()
            tw = drw.textlength(ln['text'], font=font)
            ty = max(0, y0 - size - 3)
            tx = max(0, min(int(x0), max(0, pil.width - int(tw) - 1)))
            drw.rectangle([tx, ty, tx + tw + 4, ty + size + 4],
                          fill=(255, 255, 255))
            drw.text((tx + 2, ty + 1), ln['text'], font=font,
                     fill=(200, 0, 0))
        return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)

    def save_visualized(self, image, out_path, assume_bgr=True):
        vis = self.draw(image, assume_bgr=assume_bgr)
        cv2.imwrite(out_path, vis)
        return out_path


# ---------------------------------------------------------------------------
# 版面整理：阅读顺序 / 同行合并 / 段落切分
# ---------------------------------------------------------------------------
def _filter_boxes(points, image_shape):
    """裁到图内 + 丢掉过小的框（与原 PlateDetector.filter_tag_det_res 等价）。"""
    img_h, img_w = image_shape[0:2]
    out = []
    for box in points:
        box = np.asarray(box, dtype='float32').reshape(4, 2)
        s = box.sum(axis=1)
        diff = np.diff(box, axis=1).reshape(-1)
        rect = np.zeros((4, 2), dtype='float32')
        rect[0] = box[np.argmin(s)]
        rect[2] = box[np.argmax(s)]
        rect[1] = box[np.argmin(diff)]
        rect[3] = box[np.argmax(diff)]
        rect[:, 0] = np.clip(rect[:, 0], 0, img_w - 1)
        rect[:, 1] = np.clip(rect[:, 1], 0, img_h - 1)
        if (np.linalg.norm(rect[0] - rect[1]) <= 3
                or np.linalg.norm(rect[0] - rect[3]) <= 3):
            continue
        out.append(rect)
    return out


def _box_metrics(item):
    pts = np.array(item['box'], dtype='float32')
    return pts[:, 0].min(), pts[:, 1].min(), pts[:, 0].max(), pts[:, 1].max()


def _reading_order_key(item):
    x0, y0, x1, y1 = _box_metrics(item)
    return (y0 + (y1 - y0) / 2.0, x0)


def _is_cjk(ch):
    return '\u4e00' <= ch <= '\u9fff' or '\u3000' <= ch <= '\u303f'


def _normalize_text(text):
    """全角空格 / 制表符统一成半角，再收起连续空白。

    PP-OCR 经常把字间空隙输出成 U+3000（全角空格），原样返回会让下游的
    字符串匹配、JSON 比对莫名其妙地失败。
    """
    text = text.replace('\u3000', ' ').replace('\t', ' ')
    return ' '.join(text.split())


def _join_text(left, right):
    """中文之间不插空格，中英/英英之间插一个。"""
    if not left:
        return right
    if not right:
        return left
    if _is_cjk(left[-1]) and _is_cjk(right[0]):
        return left + right
    if left[-1] in ' \t' or right[0] in ' \t':
        return left + right
    return left + ' ' + right


def _merge_into_lines(items):
    """把同一水平行的多个框合成一行（多列版面常见）。"""
    if not items:
        return []
    items = sorted(items, key=_reading_order_key)
    groups = []
    for it in items:
        x0, y0, x1, y1 = _box_metrics(it)
        cy, hgt = (y0 + y1) / 2.0, y1 - y0
        placed = False
        for g in reversed(groups):  # 只在最近的行里找，避免跨段吸附
            gx0, gy0, gx1, gy1 = g['bbox']
            gcy, gh = (gy0 + gy1) / 2.0, gy1 - gy0
            ref_h = max(hgt, gh, 1.0)
            if abs(cy - gcy) <= 0.55 * ref_h:
                g['items'].append(it)
                g['bbox'] = (min(gx0, x0), min(gy0, y0),
                             max(gx1, x1), max(gy1, y1))
                placed = True
                break
            if gcy > cy + ref_h:  # 已经比当前行低太多，后面的更不可能匹配
                break
        if not placed:
            groups.append({'items': [it], 'bbox': (x0, y0, x1, y1)})

    lines = []
    for g in groups:
        parts = sorted(g['items'], key=lambda t: _box_metrics(t)[0])
        text = ''
        for p in parts:
            text = _join_text(text, p['text'])
        gx0, gy0, gx1, gy1 = g['bbox']
        lines.append({
            'text': text,
            'score': round(float(np.mean([p['score'] for p in parts])), 4),
            'box': [[int(round(gx0)), int(round(gy0))],
                    [int(round(gx1)), int(round(gy0))],
                    [int(round(gx1)), int(round(gy1))],
                    [int(round(gx0)), int(round(gy1))]],
        })
    lines.sort(key=lambda l: (l['box'][0][1], l['box'][0][0]))
    return lines


def _group_paragraphs(lines, gap_ratio=1.5):
    """按行间距切段落（间距 > 1.5 倍行高视为分段）。"""
    paras, cur, prev_bottom, prev_h = [], [], None, None
    for ln in lines:
        _, y0, _, y1 = _box_metrics(ln)
        hgt = y1 - y0
        new_para = (prev_bottom is None
                    or (y0 - prev_bottom) > gap_ratio * max(hgt, prev_h, 1.0))
        if new_para and cur:
            paras.append('\n'.join(cur))
            cur = []
        cur.append(ln['text'])
        prev_bottom, prev_h = y1, hgt
    if cur:
        paras.append('\n'.join(cur))
    return paras


def main():
    import argparse
    ap = argparse.ArgumentParser('通用 OCR 命令行')
    ap.add_argument('images', nargs='+')
    ap.add_argument('--device', default='gpu')
    ap.add_argument('--cpu-threads', default=10, type=int)
    ap.add_argument('--visualize', default='', help='保存可视化结果的目录')
    opt = ap.parse_args()
    ocr = GeneralOCR(device=opt.device)
    for f in opt.images:
        r = ocr.recognize(f)
        print('=' * 60)
        print(f, r['image'], r['elapsed_ms'])
        print(r['text'])
        if opt.visualize:
            os.makedirs(opt.visualize, exist_ok=True)
            out = os.path.join(opt.visualize, os.path.basename(f))
            ocr.save_visualized(f, out)
            print('vis ->', out)


if __name__ == '__main__':
    main()
