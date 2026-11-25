import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from aicar.models import VehiclePlateDetector


class PlateCoordinateTests(unittest.TestCase):
    def detector(self, results):
        detector = VehiclePlateDetector.__new__(VehiclePlateDetector)
        detector.plate_crop_pad = .15
        detector._rec = SimpleNamespace(predict=Mock(side_effect=results))
        return detector

    def test_crop_coordinates_become_source_coordinates(self):
        record = dict(bbox=[10, 10, 100, 110], plate_bbox=[25, 65, 75, 85])
        detector = self.detector([[record]])
        result = detector._deep_predict(np.zeros((480, 640, 3), np.uint8), [200, 150, 300, 250])
        self.assertEqual(result['bbox'], [195, 145, 285, 245])
        self.assertEqual(result['plate_bbox'], [210, 200, 260, 220])
        self.assertEqual(record['plate_bbox'], [25, 65, 75, 85])

    def test_full_frame_fallback_is_not_translated(self):
        record = dict(bbox=[200, 150, 300, 250], plate_bbox=[225, 215, 275, 235])
        detector = self.detector([[], [record]])
        result = detector._deep_predict(np.zeros((480, 640, 3), np.uint8), record['bbox'])
        self.assertEqual(result, record)

    def test_multiple_cropped_vehicles_select_target_before_translation(self):
        records = [dict(bbox=[0, 0, 10, 10]), dict(bbox=[15, 15, 115, 115], plate_bbox=[40, 80, 90, 100])]
        detector = self.detector([records])
        result = detector._deep_predict(np.zeros((480, 640, 3), np.uint8), [200, 150, 300, 250])
        self.assertEqual(result['plate_bbox'], [225, 215, 275, 235])
