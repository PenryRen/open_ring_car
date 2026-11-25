"""仪表读数识别（圆形表盘 + 方形面板表 + 双针温湿度计湿度子盘）。

    from aicar.gauge import read_gauge
    result = read_gauge(bgr, unit='°C')      # 见 docs/inspection_garbage_gauge.md
"""

from .reader import read_gauge  # noqa: F401

__all__ = ['read_gauge']
