"""Plain Python vision results, independent of ROS."""
from dataclasses import asdict, dataclass
import json
import math

CATEGORIES = frozenset(('traffic_light', 'person', 'license_plate'))


def validate_light(state):
    if state is not None and state not in ('red', 'yellow', 'green'):
        raise ValueError('signal must be red, yellow, green or None')
    return state


def count(value):
    if type(value) is not int or value < 0:
        raise ValueError('counts must be nonnegative Python integers')


@dataclass(frozen=True)
class SceneResult:
    categories: set

    def __post_init__(self):
        if not isinstance(self.categories, (set, frozenset)) or not self.categories <= CATEGORIES:
            raise ValueError('categories must be a set of traffic_light, person, license_plate')
        object.__setattr__(self, 'categories', frozenset(self.categories))

    def to_dict(self):
        return {'categories': sorted(self.categories)}


@dataclass(frozen=True)
class PeopleResult:
    total: int
    community: int
    non_community: int

    def __post_init__(self):
        for value in (self.total, self.community, self.non_community):
            count(value)
        if self.total != self.community + self.non_community:
            raise ValueError('total must equal community + non_community')

    def to_dict(self):
        return asdict(self)


@dataclass(frozen=True)
class PlateResult:
    total: int
    plate_numbers: list

    def __post_init__(self):
        count(self.total)
        if not isinstance(self.plate_numbers, (list, tuple)) or self.total != len(self.plate_numbers):
            raise ValueError('total must equal the number of plate strings')
        if any(not isinstance(number, str) or not number.strip() for number in self.plate_numbers):
            raise ValueError('each plate number must be nonempty text')
        object.__setattr__(self, 'plate_numbers', tuple(self.plate_numbers))

    def to_dict(self):
        return {'total': self.total, 'plate_numbers': list(self.plate_numbers)}


@dataclass(frozen=True)
class TrafficLightResult:
    """ROS adapter wire message; algorithms return only a color or None."""
    signal_id: str
    state: str
    stamp: float

    def __post_init__(self):
        if self.signal_id not in ('north', 'south'):
            raise ValueError('signal_id must be north or south')
        if self.state not in ('red', 'yellow', 'green', 'unknown'):
            raise ValueError('invalid traffic state')
        if isinstance(self.stamp, bool) or not isinstance(self.stamp, (int, float)) or not math.isfinite(self.stamp) or self.stamp < 0:
            raise ValueError('stamp must be finite nonnegative simulation seconds')

    def to_json(self):
        return json.dumps(asdict(self), allow_nan=False)

    @classmethod
    def from_json(cls, payload):
        return cls(**json.loads(payload))


@dataclass(frozen=True)
class DetectionResult:
    """One external vision result; bbox is pixel (x_min,y_min,x_max,y_max)."""
    category: str        # person, license_plate, traffic_light
    label: str           # identity/class, recognized plate text, or signal state
    confidence: float
    bbox: tuple
    track_id: str = ''   # optional stable ID for the vision team's counting logic

    def __post_init__(self):
        if self.category not in ('person', 'license_plate', 'traffic_light'):
            raise ValueError('invalid detection category')
        if not isinstance(self.label, str) or not self.label:
            raise ValueError('label must be nonempty text')
        if not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1:
            raise ValueError('invalid confidence')
        if len(self.bbox) != 4 or not all(math.isfinite(v) and v >= 0 for v in self.bbox):
            raise ValueError('bbox must contain four finite nonnegative pixels')
        if self.bbox[2] <= self.bbox[0] or self.bbox[3] <= self.bbox[1]:
            raise ValueError('bbox must have positive width and height')

