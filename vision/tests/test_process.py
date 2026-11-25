import io
import os
from pathlib import Path
import pty
import select
import sys
import tempfile
import time
import unittest
import venv
from unittest.mock import patch

import numpy as np
from patrol_vision.ipc import ProcessFailure, InferenceFailure, validate_result
from patrol_vision.output import VisionOutput
from patrol_vision.process import VisionProcess

SOURCE = '''from patrol_vision import PeopleResult, PlateResult, printf
import os, sys
assert not any(name in sys.modules for name in ('rclpy','sensor_msgs','std_msgs'))
assert 'PYTHONPATH' not in os.environ
assert 'VIRTUAL_ENV' not in os.environ
print('ordinary model log', flush=True)
printf('模型加载一次')
calls = 0
def classify_scene(image):
 global calls
 calls += 1
 assert image.shape == (17,23,3)
 assert tuple(image[0,0]) == (12,34,56)
 printf('帧%d，中文', calls)
 return {'person','license_plate','traffic_light'}
def detect_traffic_light(image): return 'green'
def detect_people(image): return PeopleResult(3,2,1)
def recognize_plates(image): return PlateResult(2,['苏A12345','鄂D67890'])
'''


class ProcessTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/'algorithm.py'
        self.path.write_text(SOURCE)
        self.image = np.full((17,23,3), (12,34,56), dtype=np.uint8)
        self.stream = io.StringIO()
        self.output = VisionOutput(stream=self.stream)
        self.processes = []

    def tearDown(self):
        for process in self.processes:
            process.close()
            self.assertIsNotNone(process.child.poll())
        self.output.close()
        self.temp.cleanup()

    def start(self, **kwargs):
        process = VisionProcess(self.path, output=self.output, **kwargs)
        self.processes.append(process)
        return process

    def test_pixels_results_output_and_single_load(self):
        with patch.dict(os.environ, {'PYTHONPATH':'/bad/ros','VIRTUAL_ENV':'/bad/env'}):
            process = self.start()
        for _ in range(2):
            result = process.run(self.image)
            self.assertEqual(result['plates']['plate_numbers'], ['苏A12345','鄂D67890'])
            self.assertEqual(result['people']['total'], 3)
        self.assertEqual(self.stream.getvalue().count('模型加载一次'), 1)
        self.assertIn('帧2，中文', self.stream.getvalue())
        process.close()
        process.close()

    def test_helper_thread_printf(self):
        self.path.write_text(SOURCE.replace("printf('帧%d，中文', calls)",
            "thread = __import__('threading').Thread(target=lambda: printf('线程输出'))\n thread.start(); thread.join()"))
        process = self.start(frame_timeout=2)
        process.run(self.image)
        self.assertIn('线程输出', self.stream.getvalue())

    def test_selected_task_does_not_call_other_functions(self):
        self.path.write_text(SOURCE.replace("return {'person','license_plate','traffic_light'}", "raise AssertionError('scene called')")
                             .replace('return PeopleResult(3,2,1)', "raise AssertionError('people called')")
                             .replace("return PlateResult(2,['苏A12345','鄂D67890'])", "raise AssertionError('plates called')"))
        process=self.start()
        result=process.run(self.image,tasks=['traffic_light'])
        self.assertEqual(result['traffic_light'],'green')
        self.assertEqual(result['scene']['categories'],['traffic_light'])
        self.assertEqual(result['people']['total'],0)

    def test_new_station_resets_votes_once_without_reloading_models(self):
        self.path.write_text(SOURCE+'''\nresets=0
def reset():
 global resets
 resets+=1
 printf('重置%d',resets)
''')
        process=self.start()
        process.run(self.image,tasks=['plates'],session='bay_1')
        process.run(self.image,tasks=['plates'],session='bay_1')
        process.run(self.image,tasks=['plates'],session='bay_2')
        self.assertEqual(self.stream.getvalue().count('重置'),2)
        self.assertEqual(self.stream.getvalue().count('模型加载一次'),1)

    def test_explicit_virtual_environment(self):
        root = Path(self.temp.name)/'venv'
        venv.EnvBuilder(with_pip=False, system_site_packages=True).create(root)
        site = next(root.glob('lib/python*/site-packages'))
        # Represents installing our pure package in the chosen environment without network/pip.
        (site/'patrol_test.pth').write_text(str(Path(__file__).resolve().parents[1]))
        process = self.start(python=str(root/'bin/python'))
        self.assertEqual(process.run(self.image)['traffic_light'], 'green')

    def test_missing_interpreter_and_package(self):
        with self.assertRaises(FileNotFoundError): self.start(python='/missing/python')
        root = Path(self.temp.name)/'empty'
        venv.EnvBuilder(with_pip=False).create(root)
        with self.assertRaises(ProcessFailure): self.start(python=str(root/'bin/python'), startup_timeout=5)

    def test_inference_error_does_not_reinitialize(self):
        self.path.write_text(SOURCE.replace("return 'green'", "raise ValueError('bad light')"))
        process = self.start()
        for _ in range(2):
            with self.assertRaisesRegex(InferenceFailure, 'bad light'): process.run(self.image)
        self.assertEqual(self.stream.getvalue().count('模型加载一次'), 1)

    def test_startup_and_frame_timeouts(self):
        self.path.write_text('import time; time.sleep(30)\n'+SOURCE)
        before = time.monotonic()
        with self.assertRaises(ProcessFailure): self.start(startup_timeout=.15)
        self.assertLess(time.monotonic()-before, 4)
        self.path.write_text(SOURCE.replace("return 'green'", '__import__("time").sleep(30)'))
        process = self.start(frame_timeout=.15)
        with self.assertRaises(ProcessFailure): process.run(self.image)
        self.assertIsNotNone(process.child.poll())

    def test_crash_and_broken_pipe(self):
        self.path.write_text(SOURCE.replace("return 'green'", 'os._exit(7)'))
        process = self.start()
        with self.assertRaises(ProcessFailure): process.run(self.image)
        process2 = self.start()
        process2.child.kill(); process2.child.wait()
        with self.assertRaises(ProcessFailure): process2.run(self.image)

    def test_protocol_version_and_invalid_results(self):
        with patch('patrol_vision.process.VERSION', 999):
            with self.assertRaisesRegex(ProcessFailure, 'version mismatch'): self.start()
        with self.assertRaises(ProcessFailure): validate_result({'traffic_light':'green'})
        process = self.start()
        original = process._receive
        def invalid(deadline):
            value = original(deadline)
            value['result']['people']['total'] = 99
            return value
        process._receive = invalid
        with self.assertRaises(ProcessFailure): process.run(self.image)

    def test_serial_unicode_and_failure_feedback(self):
        master, slave = pty.openpty()
        self.output.close()
        self.output = VisionOutput(port=os.ttyname(slave), stream=self.stream)
        try:
            process = self.start()
            process.run(self.image)
            os.set_blocking(master, False)
            expected = self.stream.getvalue().encode('utf-8')
            received = b''
            deadline = time.monotonic()+2
            while len(received) < len(expected):
                self.assertTrue(select.select([master], [], [], max(0, deadline-time.monotonic()))[0])
                received += os.read(master, 10000)
            self.assertEqual(received, expected)
            with patch.object(self.output.serial, 'write', side_effect=OSError('test disconnect')):
                with self.assertRaisesRegex(InferenceFailure, 'test disconnect'):
                    process.run(self.image)
        finally:
            self.output.close()
            os.close(master); os.close(slave)
