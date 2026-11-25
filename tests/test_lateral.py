import unittest

from open_ring_car.lateral import LateralDrift, lateral_settings, strafe_pulse


class StrafeCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.scan = lateral_settings({'max_action_s': 30})

    def test_odometry_roundoff_at_motion_floor(self):
        # Subtracting two odometry positions can put an exact 5 mm move just above the floor.
        distance = 0.025 - 0.020
        self.assertGreater(distance, self.scan['motion_floor_m'])
        self.assertIsNone(strafe_pulse(0.1, [distance] * 3, [0.101] * 3, self.scan))

    def test_inclusive_tolerance_and_paired_time(self):
        pulse = strafe_pulse(0.2, [0.020, 0.015, 0.017], [0.201, 0.209, 0.204], self.scan)
        self.assertEqual(pulse['distance_m'], 0.017)
        self.assertEqual(pulse['seconds'], 0.204)

    def test_deadband_preserves_signed_coasting_velocity(self):
        for sign in (1, -1):
            drift = LateralDrift(0, 0.05)
            drift.add(0.2, sign * 0.05)
            self.assertEqual(drift.distance, 0)
            drift.add(0.4, sign * 2.0)
            drift.add(0.6, 0)
            drift.add(0.8, sign * 0.01)
            self.assertAlmostEqual(drift.velocity, sign * 0.4)
            self.assertAlmostEqual(drift.distance, sign * 0.16)


if __name__ == '__main__':
    unittest.main()
