import unittest
from drift_kernel.curriculum import Curriculum

class CurriculumTests(unittest.TestCase):
    def test_requires_enough_recent_successes_and_ignores_old_stage_episodes(self):
        c = Curriculum(window=5, threshold=.8)
        for _ in range(4):
            self.assertIsNone(c.record('straight', True))
        self.assertEqual(c.record('straight', False), 'corner')
        self.assertIsNone(c.record('straight', True))
        self.assertEqual(c.stage, 'corner')
        for _ in range(4):
            self.assertIsNone(c.record('corner', True))
        self.assertEqual(c.record('corner', True), 'right_angle')
        for _ in range(4):
            self.assertIsNone(c.record('right_angle', True))
        self.assertEqual(c.record('right_angle', True), 'full')
        for _ in range(10):
            self.assertIsNone(c.record('full', True))

    def test_failures_prevent_advancement(self):
        c = Curriculum(window=4, threshold=.75)
        for _ in range(8):
            c.record('straight', False)
        self.assertEqual(c.stage, 'straight')

if __name__ == '__main__':
    unittest.main()

class CurriculumResumeTests(unittest.TestCase):
    def test_resuming_restores_the_promotion_window_and_history(self):
        c = Curriculum(window=5, threshold=.8)
        for _ in range(4):
            c.record('straight', True)
        restored = Curriculum.from_dict(c.to_dict())
        self.assertEqual(c.record('straight', True), 'corner')
        self.assertEqual(restored.record('straight', True), 'corner')
        self.assertEqual(c.to_dict(), restored.to_dict())
