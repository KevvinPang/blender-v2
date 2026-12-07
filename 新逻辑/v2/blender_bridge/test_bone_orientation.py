"""Run with Blender's --background --python-exit-code 1 --python."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from calibrated_bridge import check_bone_orientations


class BoneOrientationTest(unittest.TestCase):
    def test_scale_drift_and_real_rotation(self):
        scales = np.diag([.99999966, .99999120, .99998252])
        a = np.radians(.249)
        rotation = np.array([[np.cos(a), -np.sin(a), 0],
                             [np.sin(a), np.cos(a), 0], [0, 0, 1]])
        self.assertAlmostEqual(check_bone_orientations([rotation], [rotation @ scales], ['finger'], 1030), 0.)
        self.assertAlmostEqual(check_bone_orientations([np.eye(3)], [rotation @ scales], ['finger'], 1030), .249)
        with self.assertRaisesRegex(RuntimeError, 'frame 1030, bone finger'):
            check_bone_orientations([rotation, np.eye(3)], [rotation, rotation @ rotation @ scales],
                                    ['wrist', 'finger'], 1030)

    def test_invalid_bases_fail(self):
        for basis in [np.diag([-1, 1, 1]), np.diag([0, 1, 1]), np.full((3, 3), np.nan)]:
            with self.subTest(basis=basis), self.assertRaisesRegex(ValueError, 'frame 2, bone hand'):
                check_bone_orientations([basis], [np.eye(3)], ['hand'], 2)


if __name__ == '__main__':
    result = unittest.main(argv=[__file__], exit=False).result
    if not result.wasSuccessful():
        raise RuntimeError('Bone orientation regression test failed')
