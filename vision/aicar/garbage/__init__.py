"""垃圾分类：四桶检测 + 开合判定 + 卡片文字 OCR + 分类是否正确。

只移植“四桶一排”这条主路径（`class` 工程实测最稳的一条）：
det3c 9 类检测 → 类别无关去重 → 假框过滤 → 整图统一开合判定 → 卡片 OCR。
单桶俯拍的 SVM 分支未移植（需要 14 MB 模型与 scikit-learn，比赛场景不需要）。

用法::

    from aicar.garbage import analyze_garbage
    result = analyze_garbage(bgr)          # 见 docs/inspection_garbage_gauge.md
"""

from .analyzer import analyze_garbage, CATS, CAT2ID  # noqa: F401

__all__ = ['analyze_garbage', 'CATS', 'CAT2ID']
