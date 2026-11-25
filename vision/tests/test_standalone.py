import contextlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from patrol_vision import SceneResult, PeopleResult, PlateResult
from patrol_vision.algorithm import Algorithm
from patrol_vision.runner import main

ALGORITHM = '''from patrol_vision import SceneResult, PeopleResult, PlateResult
calls = []
def classify_scene(image):
 calls.append('scene')
 image[:] = 255
 return set()
def detect_traffic_light(image):
 calls.append('light')
 assert image[0,0,0] == 0
 return 'green'
def detect_people(image):
 calls.append('people')
 return PeopleResult(3,2,1)
def recognize_plates(image):
 calls.append('plates')
 return PlateResult(2,['苏A·B8Q62','鄂D·7B5Q2'])
'''


class StandaloneTests(unittest.TestCase):
    def test_no_ros_imports(self):
        script = '''
import sys, tempfile
from pathlib import Path
class DenyRos:
 def find_spec(self,name,*args):
  if name.split('.')[0] in ('rclpy','sensor_msgs','std_msgs','cv_bridge'):
   raise AssertionError(name)
sys.meta_path.insert(0,DenyRos())
import numpy as np
from patrol_vision.algorithm import Algorithm
with tempfile.TemporaryDirectory() as d:
 p=Path(d)/'algorithm.py';p.write_text(%r)
 assert Algorithm(p).run(np.zeros((8,8,3),np.uint8))['people']['total']==3
''' % ALGORITHM
        subprocess.run([sys.executable, '-c', script], check=True, capture_output=True)

    def test_counts_and_categories(self):
        self.assertEqual(SceneResult({'person','traffic_light'}).to_dict()['categories'], ['person','traffic_light'])
        self.assertEqual(PeopleResult(0,0,0).total, 0)
        self.assertEqual(PlateResult(0,[]).to_dict()['plate_numbers'], [])
        for create in [lambda: SceneResult({'car'}), lambda: PeopleResult(2,2,1),
                       lambda: PeopleResult(True,1,0), lambda: PeopleResult(-1,0,-1),
                       lambda: PlateResult(2,['A']), lambda: PlateResult(1,[' '])]:
            with self.assertRaises(ValueError): create()

    def test_all_functions_run_independently(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'algorithm.py';p.write_text(ALGORITHM)
            algorithm=Algorithm(p)
            result=algorithm.run(np.zeros((8,8,3),np.uint8))
            self.assertEqual(algorithm.module.calls, ['scene','light','people','plates'])
            self.assertEqual(result['scene'], {'categories':[]})
            self.assertEqual(result['traffic_light'], 'green')
            self.assertNotIn('confidence', json.dumps(result))
            self.assertEqual(result['plates']['plate_numbers'][0], '苏A·B8Q62')
            with self.assertRaises(ValueError): algorithm.run(np.zeros((8,8),np.uint8))

    def test_partial_algorithm_and_unknown_light(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'algorithm.py';p.write_text('def detect_traffic_light(image): return None\n')
            self.assertEqual(Algorithm(p,'traffic_light').run(np.zeros((8,8,3),np.uint8)), {'traffic_light':None})
            with self.assertRaises(ValueError): Algorithm(p)
            p.write_text('def detect_traffic_light(image): return {"state":"green","confidence":0.9}\n')
            with self.assertRaises(ValueError): Algorithm(p,'traffic_light').run(np.zeros((8,8,3),np.uint8))

    def test_template_fails_explicitly(self):
        p=Path(__file__).resolve().parents[1]/'examples/my_algorithm.py'
        for task in ['scene','traffic_light','people','plates']:
            with self.assertRaisesRegex(NotImplementedError,'尚未实现'):
                Algorithm(p,task).run(np.zeros((8,8,3),np.uint8))

    def test_image_video_and_camera_use_same_algorithm(self):
        import cv2
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);p=root/'algorithm.py';p.write_text(ALGORITHM)
            image=np.zeros((48,64,3),np.uint8)
            cv2.imwrite(str(root/'frame.png'),image)
            writer=cv2.VideoWriter(str(root/'clip.avi'),cv2.VideoWriter_fourcc(*'MJPG'),10,(64,48))
            self.assertTrue(writer.isOpened())
            for _ in range(3): writer.write(image)
            writer.release()
            for source,expected in [('frame.png',1),('clip.avi',3)]:
                report=root/(source+'.jsonl')
                with contextlib.redirect_stdout(io.StringIO()):
                    main(['--source',str(root/source),'--algorithm',str(p),'--results',str(report)])
                data=[json.loads(line) for line in report.read_text().splitlines()]
                self.assertEqual(len(data),expected)
                self.assertEqual(data[0]['people']['total'],3)
            with patch('cv2.VideoCapture') as factory, contextlib.redirect_stdout(io.StringIO()):
                factory.return_value.isOpened.return_value=True
                factory.return_value.read.return_value=(True,image)
                main(['--source','camera:0','--algorithm',str(p),'--task','people','--max-frames','1'])
                factory.assert_called_once_with(0)
                factory.return_value.release.assert_called_once()


if __name__ == '__main__':
    unittest.main()
