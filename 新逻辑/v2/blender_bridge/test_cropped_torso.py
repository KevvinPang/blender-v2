"""Run with NumPy to check camera roll and actor yaw for cropped torsos."""
import unittest

import numpy as np
from actor_observations import calibrate_cropped_roll


class CroppedTorsoOrientation(unittest.TestCase):
    def setUp(self):
        self.frames = np.arange(25)
        n = len(self.frames)
        self.relative = np.tile(np.eye(4), (n, 1, 1))
        self.uv = np.full((n, 70, 2), .5)
        self.uv[:, [7, 8, 9, 10, 41, 62], 1] = 2.
        self.uv[:, 6, 0] = -.05
        self.joints = np.zeros((n, 52, 3))
        self.observed = np.zeros((n, 70, 3))

    def solve(self, bias=0.):
        # The actor really turns over the shot, and the camera also pans.
        for i, heading in enumerate(np.linspace(-.20, .25, len(self.frames))):
            a = heading + bias
            self.joints[i, 16] = [np.cos(a), 0, np.sin(a)]
            c, s = np.cos(i/100), np.sin(i/100)
            camera = np.array([[c,0,s], [0,1,0], [-s,0,c]])
            self.relative[i, :3, :3] = camera
            self.observed[i, 5] = camera.T @ [np.cos(heading), 0, np.sin(heading)]
        return calibrate_cropped_roll(np.eye(3), self.joints, self.observed, self.uv,
                                      self.relative, [1,1], self.frames)

    def test_only_stable_depth_bias_drives_body_heading(self):
        roll, report = self.solve(np.radians(14))
        np.testing.assert_allclose(roll, np.eye(3))
        self.assertAlmostEqual(report['body_yaw_adjustment_deg'], 12.5)
        self.assertAlmostEqual(self.solve()[1]['body_yaw_adjustment_deg'], 0.)

    def test_complete_body_or_missing_shoulders_retains_original_fit(self):
        self.uv[:] = .5
        self.assertEqual(self.solve(.25)[1]['body_yaw_adjustment_deg'], 0.)
        self.uv[:] = 2.
        self.assertEqual(self.solve(.25)[1]['body_yaw_adjustment_deg'], 0.)


if __name__ == '__main__':
    unittest.main()
