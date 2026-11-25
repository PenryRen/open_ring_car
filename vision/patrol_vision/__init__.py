"""Algorithm-facing API: ordinary Python, no ROS imports."""
from .types import SceneResult, PeopleResult, PlateResult, DetectionResult
from .output import VisionOutput, configure_output, printf, close_output

__all__ = ['SceneResult', 'PeopleResult', 'PlateResult', 'DetectionResult',
           'VisionOutput', 'configure_output', 'printf', 'close_output']
