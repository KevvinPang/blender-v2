"""Run with the capture Python (NumPy and SciPy)."""

import unittest

import numpy as np
from body_hand_targets import map_hand
from relative_hand_fit import expanded_segments, preserve_arm_depth, torso_depth_reference


class BodyRelativeTargets(unittest.TestCase):
    def test_arm_fit_preserves_supported_front_and_back_gestures(self):
        for sign in (-1, 1):
            chain = np.array([[0., 0., 1.], [.10, 0., 1.], [.15, .18, 1.+sign*.07],
                              [.14, .08, 1.+sign*.22]])
            segments = np.diff(chain, axis=0)
            turns = np.tile(np.eye(3), (4, 1, 1))
            turns[1:3] = np.diag([1., -1., -1.])
            def pose(rotations):
                return chain[0] + np.cumsum(np.einsum('kij,kj->ki', rotations[:3], segments), axis=0)
            fitted = pose(turns)
            original = turns.copy()
            # A conflicting source must not pick a different depth branch.
            preserve_arm_depth(chain, turns, fitted)
            np.testing.assert_array_equal(turns, original)
            preserve_arm_depth(chain, turns, chain[1:])
            restored = pose(turns)
            self.assertGreater(sign * (restored[-1, 2] - restored[0, 2]), .04)
            np.testing.assert_allclose(restored[-1, :2] / restored[-1, 2],
                                       fitted[-1, :2] / fitted[-1, 2], atol=1e-8)
            np.testing.assert_allclose(np.linalg.norm(np.diff(restored, axis=0), axis=1),
                                       np.linalg.norm(segments[1:], axis=1))
            np.testing.assert_array_equal(turns[[0, 3]], original[[0, 3]])
            unchanged = np.tile(np.eye(3), (4, 1, 1))
            preserve_arm_depth(chain, unchanged, chain[1:])
            np.testing.assert_array_equal(unchanged, np.tile(np.eye(3), (4, 1, 1)))

    def test_depth_guard_requires_overlapping_visible_palm_and_front_depth(self):
        body = np.tile([[450, 320], [250, 320], [415, 600], [285, 600]], (7, 1, 1))
        rig = np.tile([[0.1, 0, 1], [-0.1, 0, 1], [0, .25, 1], [0, .25, 1]], (7, 1, 1))
        pixels = np.tile([350., 410.], (7, 21, 1))
        points = np.tile([0., .1, .89], (7, 21, 1))
        pixels[1, :, 1] = 250  # Raised hand
        pixels[2, :, 0] = 520  # Hand beside the body
        pixels[3, [0, 5, 9]] = np.nan
        points[4, :, 2] = 1.08  # Upstream hand already on the far side
        rig[5, 0, 2] = 1.3  # Shoulders nearly along the viewing direction
        body[6, 2:] = body[6, :2]  # Degenerate torso anchors
        depth = torso_depth_reference(pixels, [720, 1280], body, rig, points)
        self.assertAlmostEqual(depth[0], 1)
        self.assertTrue(np.isnan(depth[1:]).all())

    def test_whole_body_similarity_without_face(self):
        # Move the palm from the chest, across the hips and down to the ankles.
        n = 25
        body = np.tile(
            [
                [430, 320],
                [240, 320],
                [400, 580],
                [265, 580],
                [420, 820],
                [240, 800],
                [430, 1100],
                [230, 1150],
            ],
            (n, 1, 1),
        )
        hand = np.zeros((n, 21, 2))
        hand[:, :, 0] = np.linspace(200, 480, n)[:, None] + np.arange(21)
        hand[:, :, 1] = np.linspace(300, 1110, n)[:, None] - np.arange(21)
        face = np.full((n, 478, 2), np.nan)
        rig_face = np.full((n, 4, 2), np.nan)
        for mirror in (1, -1):
            # A reflected source/rig pair exercises the other side's landmark geometry.
            source = body.copy()
            points = hand.copy()
            if mirror == -1:
                source[:, :, 0] = 720 - source[:, :, 0]
                points[:, :, 0] = 720 - points[:, :, 0]
            expected = points * 1.12 + [24, -85]
            target, valid = map_hand(
                points,
                face,
                rig_face,
                np.zeros(n, bool),
                source,
                source * 1.12 + [24, -85],
                [720, 1280],
                1.0,
            )
            self.assertTrue(valid.all())
            np.testing.assert_allclose(target, expected, atol=1e-8)

    def test_missing_anchors(self):
        points = np.zeros((4, 21, 2))
        values = lambda n: np.full((4, n, 2), np.nan)
        _, valid = map_hand(
            points,
            values(478),
            values(4),
            np.zeros(4, bool),
            values(8),
            values(8),
            [720, 1280],
            1.0,
        )
        self.assertFalse(valid.any())

    def test_head_contact_uses_face_frame(self):
        n = 12
        raw = np.tile(np.arange(42, dtype=float).reshape(1, 21, 2), (n, 1, 1))
        raw[:, :, 0] += 300
        raw[:, :, 1] += 280
        face = np.zeros((n, 478, 2))
        face[:, 468] = [300, 300]
        face[:, 473] = [340, 300]
        face[:, 13] = [319, 350]
        face[:, 14] = [321, 350]
        rig_face = np.tile(
            np.array([[380, 350], [428, 350], [404, 390], [404, 410]], dtype=float),
            (n, 1, 1),
        )
        source_body = np.tile(
            np.array(
                [
                    [360, 500], [280, 500], [350, 700], [290, 700],
                    [365, 900], [275, 900], [370, 1100], [270, 1100],
                ],
                dtype=float,
            ),
            (n, 1, 1),
        )
        rig_body = source_body * 1.05 + [20, -15]
        target, valid = map_hand(
            raw, face, rig_face, np.ones(n, bool), source_body, rig_body,
            [720, 1280], 1.0,
        )
        expected = np.array([404, 350]) + (raw - [320, 300]) * 1.2
        self.assertTrue(valid.all())
        np.testing.assert_allclose(target, expected, atol=1e-8)

    def test_body_mapping_stays_continuous_through_torso(self):
        n = 501
        body = np.tile(
            np.array(
                [
                    [430, 300], [290, 300], [410, 520], [310, 520],
                    [420, 790], [300, 790], [430, 1080], [290, 1080],
                ],
                dtype=float,
            ),
            (n, 1, 1),
        )
        rig_body = body.copy()
        rig_body[:, :2, 1] += 45
        rig_body[:, 2:4, 1] += 100
        rig_body[:, 4:6, 1] += 70
        hand = np.zeros((n, 21, 2))
        hand[:, :, 0] = 340 + np.arange(21)[None, :] * 0.5
        hand[:, :, 1] = np.arange(290, 791)[:, None]
        face = np.full((n, 478, 2), np.nan)
        rig_face = np.full((n, 4, 2), np.nan)
        target, valid = map_hand(
            hand, face, rig_face, np.zeros(n, bool), body, rig_body,
            [720, 1280], 1.0,
        )
        self.assertTrue(valid.all())
        palm = target[:, [0, 5, 9, 13, 17]].mean(1)
        per_frame = np.linalg.norm(np.diff(palm, axis=0), axis=1)
        self.assertLess(float(np.max(per_frame)), 3.0)


class SmoothSupportRanges(unittest.TestCase):
    def test_expansion_bridges_short_gaps_without_merging_distant_gestures(self):
        qualified = np.zeros(100, bool)
        qualified[20:30] = True
        qualified[38:48] = True
        qualified[80:90] = True
        ranges = expanded_segments(qualified, padding=8, minimum_length=4)
        np.testing.assert_array_equal(ranges, [[12, 56], [72, 98]])

    def test_short_transient_is_ignored(self):
        qualified = np.zeros(30, bool)
        qualified[10:12] = True
        ranges = expanded_segments(qualified, padding=5, minimum_length=4)
        self.assertEqual(ranges.shape, (0, 2))


if __name__ == "__main__":
    unittest.main()
