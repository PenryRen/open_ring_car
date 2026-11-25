import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
from patrol_vision.algorithm import Algorithm
from patrol_vision.display import summary_text, annotate


class AdapterRegressionTests(unittest.TestCase):
    def build(self):
        class Config:
            def __init__(self, **kwargs): pass
            def validate(self): return self
        class Pipeline:
            def __init__(self,cfg):
                self.calls=0;self.fail=False
                self.result=types.SimpleNamespace(
                    persons=[types.SimpleNamespace(label='person',score=.9,bbox=[1,90,25,120])],
                    traffic_lights=[types.SimpleNamespace(label='traffic_green',score=.8,bbox=[30,90,50,120])],
                    vehicles=[types.SimpleNamespace(plate='苏A12345',plate_bbox=None,bbox=[60,90,100,120],score=.9,track_id=1)]*2)
            def process(self,*args,**kwargs):
                self.calls+=1
                if self.fail: raise RuntimeError('test failure')
                return self.result
            def reset(self): pass
        fake=types.ModuleType('aicar');fake.Config=Config;fake.AICarPipeline=Pipeline
        with patch.dict(sys.modules,{'aicar':fake}):
            return Algorithm(Path(__file__).resolve().parents[1]/'ai_car_algorithm.py')

    def test_failure_cannot_reuse_green_from_previous_frame(self):
        algorithm=self.build();image=np.zeros((140,160,3),np.uint8)
        algorithm.run(image)
        algorithm.module._PIPE.fail=True
        for _ in range(2):
            with self.assertRaises(RuntimeError): algorithm.run(image+1)

    def test_boxes_and_readable_counts_share_inference(self):
        algorithm=self.build();image=np.zeros((140,160,3),np.uint8)
        result=algorithm.run(image)
        self.assertEqual(result['plates']['total'],2)
        boxes=algorithm.detections(image)
        self.assertEqual(len(boxes),4)
        self.assertEqual(algorithm.module._PIPE.calls,1)
        self.assertIn('社区人员=1，非社区人员=0',summary_text(result))
        self.assertIn('车牌数量=2',summary_text(result))
        from patrol_vision.types import DetectionResult
        output=annotate(image,result,[DetectionResult(**b) for b in boxes])
        self.assertEqual(output.shape,image.shape)
        self.assertTrue(output.any())

    def test_display_clips_boxes_to_source_image(self):
        algorithm=self.build();image=np.zeros((140,160,3),np.uint8)
        algorithm.module._PIPE.result.persons[0].bbox=[-2,-4,170,150]
        algorithm.run(image)
        self.assertEqual(algorithm.detections(image)[0]['bbox'],(0.,0.,160.,140.))

    def test_annotation_has_no_summary_panel_and_labels_include_confidence(self):
        image=np.full((140,160,3),127,np.uint8)
        result={'people':{'total':0,'community':0,'non_community':0},'plates':{'total':0,'plate_numbers':[]},'traffic_light':None}
        np.testing.assert_array_equal(annotate(image,result,[]),image)
        from patrol_vision.types import DetectionResult
        from PIL import ImageDraw
        with patch.object(ImageDraw.ImageDraw,'text',autospec=True) as draw:
            annotate(image,result,[DetectionResult('traffic_light','红灯',.873,(20,60,60,100))])
        self.assertEqual(draw.call_args.args[2],'红灯 87.3%')

    def test_adjacent_person_labels_do_not_overlap(self):
        from patrol_vision.types import DetectionResult
        from PIL import ImageDraw
        image=np.zeros((480,640,3),np.uint8)
        boxes=[DetectionResult('person','社区人员',.887,(75,249,119,362)),
               DetectionResult('person','社区人员',.879,(142,245,166,323))]
        with patch.object(ImageDraw.ImageDraw,'text',autospec=True) as draw:
            annotate(image,{},boxes)
        first,second=[call.args[1] for call in draw.call_args_list]
        self.assertGreater(abs(first[1]-second[1]),19)
