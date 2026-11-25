"""视觉流水线单元测试：路线 DSL、聚合投票、文件队列。

运行::

    PYTHONPATH=src python3 -m unittest discover -s tests -v
"""

import json
import tempfile
import unittest
from pathlib import Path

from open_ring_car.model import plan_capture, plan
from open_ring_car.perception.aggregate import (FrameObs, aggregate,
                                                normalize_plate,
                                                should_report)
from open_ring_car.perception.jobs import (JobWriter, claim_job, load_job,
                                           read_ledger, route_done, scan_queue)

AGGREGATE = {
    'people_consensus': 0.6,
    'people_total_spread': 1,
    'plate_min_votes': 2,
    'plate_consensus': 0.5,
    'plate_margin': 2.0,
    'sign_consensus': 0.6,
    'report_low_confidence': False,
}


def make_cfg(root, **overrides):
    cfg = {
        'evidence_dir': str(root),
        'min_valid_frames': 3,
        'quality': {'enabled': True},
        'aggregate': dict(AGGREGATE),
        'backend': 'fake',
        'report': {'max_images': 4},
    }
    cfg.update(overrides)
    return cfg


def job(station='A街区', task='crowd', final=False):
    return {'station': station, 'task': task, 'sub_id': station,
            'final': final, 'images': [], 'confidence': 0.4, 'roi': None}


class PlanCaptureTest(unittest.TestCase):
    def test_defaults(self):
        step = plan_capture({'type': 'capture', 'station': 'A街区'})
        self.assertEqual(step['task'], 'crowd')
        self.assertEqual(step['shots'], 5)
        self.assertAlmostEqual(step['interval_s'], 0.3)
        self.assertFalse(step['final'])
        self.assertAlmostEqual(step['timeout_s'], 5 * 0.3 + 5)

    def test_unknown_field_rejected(self):
        with self.assertRaises(ValueError):
            plan_capture({'type': 'capture', 'station': 'A', 'unknown': 1})

    def test_station_required(self):
        with self.assertRaises(ValueError):
            plan_capture({'type': 'capture'})

    def test_shots_range(self):
        for bad in (0, 13, '3', 2.0):
            with self.assertRaises(ValueError):
                plan_capture({'type': 'capture', 'station': 'A', 'shots': bad})

    def test_interval_range(self):
        with self.assertRaises(ValueError):
            plan_capture({'type': 'capture', 'station': 'A', 'interval_s': 2})

    def test_final_must_be_bool(self):
        with self.assertRaises(ValueError):
            plan_capture({'type': 'capture', 'station': 'A', 'final': 'yes'})

    def test_roi_only_for_sign(self):
        with self.assertRaises(ValueError):
            plan_capture({'type': 'capture', 'station': 'A', 'task': 'crowd',
                          'roi': [0, 0, 1, 1]})
        step = plan_capture({'type': 'capture', 'station': 'A', 'task': 'sign',
                             'roi': [0.1, 0.2, 0.9, 0.9]})
        self.assertEqual(step['roi'], [0.1, 0.2, 0.9, 0.9])

    def test_capture_does_not_need_calibration(self):
        cfg = {'max_action_s': 30}
        actions = plan([{'type': 'capture', 'station': 'A街区'}], cfg, {})
        self.assertEqual(actions[0][0], 'capture')


class AggregatePeopleTest(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg('/tmp/unused')

    def obs(self, values, scores=None):
        scores = scores or [0.9] * len(values)
        return [FrameObs(image='/tmp/%d.jpg' % index, score=score, people=value)
                for index, (value, score) in enumerate(zip(values, scores))]

    def test_unanimous(self):
        decision = aggregate('crowd', self.obs([(16, 14, 2)] * 5), job(), self.cfg)
        self.assertTrue(decision.ok)
        self.assertIn('16人', decision.text)
        self.assertIn('14', decision.text)

    def test_spread_one_is_stable(self):
        frames = self.obs([(16, 14, 2)] * 3 + [(15, 13, 2)] * 2)
        decision = aggregate('crowd', frames, job(), self.cfg)
        self.assertTrue(decision.ok)

    def test_too_few_frames(self):
        frames = self.obs([(16, 14, 2)] * 2)
        decision = aggregate('crowd', frames, job(), self.cfg)
        self.assertFalse(decision.ok)
        self.assertIn('有效帧不足', decision.extra)

    def test_conflict_not_reported(self):
        frames = self.obs([(16, 14, 2), (16, 14, 2), (9, 8, 1), (9, 8, 1)])
        decision = aggregate('crowd', frames, job(), self.cfg)
        self.assertFalse(decision.ok)
        self.assertFalse(should_report(decision, self.cfg))

    def test_evidence_sorted_by_score(self):
        frames = self.obs([(16, 14, 2)] * 3, scores=[0.1, 0.9, 0.5])
        decision = aggregate('crowd', frames, job(), self.cfg)
        self.assertEqual(decision.images[0], '/tmp/1.jpg')


class AggregatePlateTest(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg('/tmp/unused')

    def test_majority(self):
        frames = [FrameObs(image='/tmp/%d.jpg' % i, score=0.8,
                           plates=plates)
                  for i, plates in enumerate(
                      [('苏A12345',), ('苏A-12345',), ('苏A12345',),
                       ('苏A12345',), ()])]
        decision = aggregate('plate', frames, job(task='plate'), self.cfg)
        self.assertTrue(decision.ok)
        self.assertIn('苏A12345', decision.text)

    def test_single_vote_rejected(self):
        frames = [FrameObs(image='/tmp/%d.jpg' % i, score=0.8,
                           plates=plates)
                  for i, plates in enumerate(
                      [('苏A12345',), ('苏B99999',), ('苏C11111',)])]
        decision = aggregate('plate', frames, job(task='plate'), self.cfg)
        self.assertFalse(decision.ok)

    def test_duplicate_within_frame_counts_once(self):
        frames = [FrameObs(image='/tmp/1.jpg', score=0.8,
                           plates=('苏A12345', '苏A12345'))]
        self.assertEqual(normalize_plate('苏A 12345'), '苏A12345')
        decision = aggregate('plate', frames, job(task='plate'), self.cfg)
        self.assertFalse(decision.ok)


class AggregateSignTest(unittest.TestCase):
    def setUp(self):
        self.cfg = make_cfg('/tmp/unused')

    def test_consensus(self):
        frames = [FrameObs(image='/tmp/%d.jpg' % i, score=1.0, sign=label)
                  for i, label in enumerate(
                      ['sign_left', 'sign_left', 'sign_left', 'sign_right'])]
        decision = aggregate('sign', frames, job(task='sign'), self.cfg)
        self.assertTrue(decision.ok)
        self.assertIn('左侧', decision.text)

    def test_mixed_rejected(self):
        frames = [FrameObs(image='/tmp/%d.jpg' % i, score=1.0, sign=label)
                  for i, label in enumerate(
                      ['sign_left', 'sign_right', 'sign_right', 'sign_left'])]
        decision = aggregate('sign', frames, job(task='sign'), self.cfg)
        self.assertFalse(decision.ok)

    def test_low_confidence_switch(self):
        cfg = make_cfg('/tmp/unused')
        cfg['aggregate']['report_low_confidence'] = True
        frames = [FrameObs(image='/tmp/1.jpg', score=1.0, sign='sign_left')]
        decision = aggregate('sign', frames, job(task='sign'), cfg)
        self.assertFalse(decision.ok)
        self.assertTrue(should_report(decision, cfg))


class UnknownTaskTest(unittest.TestCase):
    def test_unsupported(self):
        cfg = make_cfg('/tmp/unused')
        decision = aggregate('fire', [FrameObs(image='/tmp/a.jpg')],
                             job(task='fire'), cfg)
        self.assertFalse(decision.ok)
        self.assertIn('不支持', decision.extra)


class JobQueueTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cfg = make_cfg(self.root)
        self.writer = JobWriter(self.cfg, 'runtest')

    def tearDown(self):
        self.tmp.cleanup()

    def test_commit_makes_job_visible(self):
        folder = self.writer.begin(1, {'station': 'A街区', 'task': 'crowd',
                                       'final': False, 'confidence': 0.4,
                                       'roi': None})
        self.assertTrue(folder.is_dir())
        self.assertEqual(scan_queue(self.writer.root), [])
        target = self.writer.commit(
            folder, 1,
            {'station': 'A街区', 'task': 'crowd', 'final': False,
             'confidence': 0.4, 'roi': None}, 3)
        self.assertTrue(target.is_dir())
        self.assertEqual(len(scan_queue(self.writer.root)), 1)

        payload = json.loads((target / 'job.json').read_text(encoding='utf-8'))
        self.assertEqual(payload['station'], 'A街区')
        self.assertEqual(payload['images'], ['01.jpg', '02.jpg', '03.jpg'])
        self.assertEqual(payload['sub_id'], 'A街区')

    def test_claim_is_exclusive(self):
        folder = self.writer.begin(1, {'station': 'B', 'task': 'crowd',
                                       'final': True, 'confidence': 0.4,
                                       'roi': None})
        target = self.writer.commit(
            folder, 1, {'station': 'B', 'task': 'crowd', 'final': True,
                        'confidence': 0.4, 'roi': None}, 1)
        claimed = claim_job(target, self.writer.work)
        self.assertIsNotNone(claimed)
        self.assertIsNone(claim_job(target, self.writer.work))
        self.assertEqual(load_job(claimed)['final'], True)

    def test_abort_leaves_nothing(self):
        folder = self.writer.begin(2, {'station': 'C', 'task': 'crowd',
                                       'final': False, 'confidence': 0.4,
                                       'roi': None})
        self.writer.abort(folder)
        self.assertEqual(scan_queue(self.writer.root), [])
        self.assertFalse(folder.exists())

    def test_finish_run_marks_done(self):
        self.assertFalse(route_done(self.writer.root))
        self.writer.finish_run('done')
        self.assertTrue(route_done(self.writer.root))

    def test_ledger_appends(self):
        from open_ring_car.perception.jobs import append_ledger

        append_ledger(self.writer.root, {'station': 'A', 'task': 'crowd',
                                         'ok': True})
        rows = read_ledger(self.writer.root)
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]['ok'])


if __name__ == '__main__':
    unittest.main()
