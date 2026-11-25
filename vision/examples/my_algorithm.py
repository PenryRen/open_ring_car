"""Implement each function with your real model. No ROS required."""
from patrol_vision import PeopleResult, PlateResult

# Load shared models once here. Resolve weights relative to __file__.


def classify_scene(image):
    """Return a set containing traffic_light, person and/or license_plate."""
    raise NotImplementedError('classify_scene 尚未实现')


def detect_traffic_light(image):
    """Return red/yellow/green for the relevant signal, or None; no confidence."""
    raise NotImplementedError('detect_traffic_light 尚未实现')


def detect_people(image):
    """Return PeopleResult(total, community, non_community) for this frame."""
    raise NotImplementedError('detect_people 尚未实现')


def recognize_plates(image):
    """Return PlateResult(total, plate_numbers) for this frame."""
    raise NotImplementedError('recognize_plates 尚未实现')
