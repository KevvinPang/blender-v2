import unittest

import numpy as np

from torso_angles import consensus_yaw, observations, orientation_delta


class TorsoAnglesTest(unittest.TestCase):
    def setUp(self):
        self.ids = np.arange(0, 120, 3)
        self.raw = np.broadcast_to([8., 28.], (120, 2)).copy()
        self.visible = np.ones(len(self.ids))

    def shoulders(self, roll, yaw, pair=(.75, .25)):
        size = np.array([720, 1280])
        pixels = np.tile([[pair[0] * size[0], 600.], [pair[1] * size[0], 600.]], (len(self.ids), 1, 1))
        pixels[:, 0, 1] -= (pixels[:, 0, 0] - pixels[:, 1, 0]) * np.tan(np.radians(roll))
        world = np.zeros((len(self.ids), 2, 3))
        world[:, 0, 0] = 1.
        world[:, 0, 2] = np.tan(np.radians(yaw))
        return observations(pixels, world, size, self.visible)

    def test_matched_and_disputed_turn(self):
        matched = self.shoulders(8., 28.)
        other = self.shoulders(8., 56.)
        for pose in (matched, other):
            np.testing.assert_allclose(orientation_delta(self.ids, self.raw, matched, pose, 30), 0., atol=1e-8)
            np.testing.assert_allclose(consensus_yaw(self.ids, self.raw[:, 1], matched, pose, self.visible, 30), 0.)

    def test_partial_crop_needs_independent_yaw_confirmation(self):
        sam, pose = self.shoulders(0., 18., (.8, -.08)), self.shoulders(0., 20.)
        delta = orientation_delta(self.ids, self.raw, sam, pose, 30)
        self.assertLess(delta[60, 0], -2.)
        np.testing.assert_equal(delta[:, 1], 0.)
        yaw = consensus_yaw(self.ids, self.raw[:, 1], sam, pose, self.visible, 30)
        self.assertAlmostEqual(yaw[60], -7.)
        np.testing.assert_equal(consensus_yaw(self.ids, self.raw[:, 1], sam, pose, self.visible * 0, 30), 0.)

    def test_reversed_missing_or_isolated_shoulders(self):
        sam = self.shoulders(2., 14.)
        for pose in (self.shoulders(2., 14., (.25, .75)), self.shoulders(np.nan, np.nan)):
            np.testing.assert_equal(orientation_delta(self.ids, self.raw, sam, pose, 30), 0.)
            np.testing.assert_equal(consensus_yaw(self.ids, self.raw[:, 1], sam, pose, self.visible, 30), 0.)
        few = (self.ids == 60).astype(float)
        np.testing.assert_equal(consensus_yaw(self.ids, self.raw[:, 1], sam, sam, few, 30), 0.)


if __name__ == '__main__':
    unittest.main()
