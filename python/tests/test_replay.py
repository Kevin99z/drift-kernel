import json
from pathlib import Path
import tempfile
import unittest

from drift_kernel.config import synthetic_config
from drift_kernel.course import Course
from drift_kernel.replay import save_replay


class ReplayScaleTests(unittest.TestCase):
    def test_replay_records_actual_vehicle_and_course_metres(self):
        config=synthetic_config();course=Course.canal_rectangle()
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'replay.html'
            save_replay(path,course,[],{'driver':'test'},collider=config['collider'])
            data=json.loads(path.with_suffix('.json').read_text())
            self.assertEqual(data['vehicle'],{'width':1.6,'length':2.4,'units':'metres'})
            self.assertEqual(data['course']['road_width'],36.)
            self.assertEqual(data['outer'],course.outer.tolist())
            self.assertIn('Full map',path.read_text())
            self.assertIn('Follow',path.read_text())

    def test_invalid_dimensions_fail_before_writing_a_replay(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'replay.html'
            for size in ([0,1,2],[1,1,float('nan')],[1,1],[True,1,2]):
                with self.assertRaises(ValueError):save_replay(path,Course.canal_rectangle(),[],{},collider={'size':size})
                self.assertFalse(path.exists())

    def test_rendering_a_recorded_legacy_course_preserves_its_geometry(self):
        from drift_kernel.replay import render_replay
        config=synthetic_config();legacy=Course.canal_rectangle(width=20.)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'replay.html'
            save_replay(path,legacy,[],{'driver':'legacy'},collider=config['collider'])
            original=json.loads(path.with_suffix('.json').read_text())
            # Actual pre-calibration files have neither of these metadata fields.
            original.pop('vehicle');original.pop('course')
            with self.assertRaises(ValueError):render_replay(path,original)
            render_replay(path,original,collider=config['collider'],road_width=20.)
            updated=json.loads(path.with_suffix('.json').read_text())
            self.assertEqual(updated['course']['road_width'],20.)
            self.assertEqual({k:v for k,v in updated.items() if k in original},original)
            self.assertNotIn('vehicle',original)
