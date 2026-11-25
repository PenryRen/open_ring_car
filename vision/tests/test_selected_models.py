import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from aicar.pipeline import AICarPipeline
from aicar.models import ModuleOutput


class SelectedModelTests(unittest.TestCase):
    def test_traffic_frame_never_calls_person_or_vehicle_models(self):
        pipeline=AICarPipeline.__new__(AICarPipeline)
        pipeline._pool=None
        pipeline.person=Mock()
        pipeline.vehicle=Mock()
        pipeline.traffic=Mock(return_value=ModuleOutput('traffic',dets=[],layer=None))
        result=pipeline.process(np.zeros((20,30,3),np.uint8),draw=False,modules=('traffic',))
        pipeline.person.assert_not_called()
        pipeline.vehicle.assert_not_called()
        pipeline.traffic.assert_called_once()
        self.assertEqual(result.persons,[])
        self.assertEqual(result.vehicles,[])

    def test_people_and_plate_frames_call_only_the_selected_model(self):
        for name in ('person','vehicle'):
            pipeline=AICarPipeline.__new__(AICarPipeline)
            pipeline._pool=None
            for model in ('person','traffic','vehicle'):
                setattr(pipeline,model,Mock(return_value=ModuleOutput(model,dets=[],layer=None)))
            pipeline.process(np.zeros((20,30,3),np.uint8),draw=False,modules=(name,))
            for model in ('person','traffic','vehicle'):
                if model==name: getattr(pipeline,model).assert_called_once()
                else: getattr(pipeline,model).assert_not_called()
