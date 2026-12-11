"""Unit test cases for inertia tensor transformations."""

import unittest
import numpy as np

import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from raven.inertial import map_inertia_tensor


class TestMapInertiaTensor(unittest.TestCase):
    """Tests transformations of I."""


    def test_rotation(self):
        """Should be able to rotate I via some attitude quaternion."""

        moi = np.array([[13 / 12, 0., 0.],[0., 5 / 6, 0.],[0., 0., 5 / 12]])
        rot = map_inertia_tensor(moi=moi,
                                 m=1.0,
                                 com=np.zeros(3),
                                 origin=np.zeros(3),
                                 q=np.array([0.707106781186547524, 0., 0.707106781186547524, 0.]))

        expected = np.array([[5 / 12, 0., 0.],[0., 5 / 6, 0.],[0., 0., 13 / 12]])
        np.testing.assert_allclose(rot, expected, atol=1e-12)


    def test_translation(self):
        """Should correctly translate reference away from then back to centroid."""

        moi = np.array([[13 / 12, 0., 0.],[0., 5 / 6, 0.],[0., 0., 5 / 12]])
        shifted = map_inertia_tensor(moi=moi,
                                     m=1.0,
                                     com=np.zeros(3),
                                     origin=np.array([1.,1.,1.]),
                                     q=np.array([1., 0., 0., 0.]))

        expected = np.array([[37 / 12, -1., -1.],[-1., 17 / 6, -1.],[-1., -1., 29 / 12]])
        np.testing.assert_allclose(shifted, expected, atol=1e-12)

        shifted = map_inertia_tensor(moi=shifted,
                                     m=1.0,
                                     com=np.zeros(3),
                                     origin=np.zeros(3),
                                     q=np.array([1., 0., 0., 0.]),
                                     ref=np.array([1., 1., 1.]))

        expected = np.array([[13 / 12, 0., 0.],[0., 5 / 6, 0.],[0., 0., 5 / 12]])
        np.testing.assert_allclose(shifted, expected, atol=1e-12)


    def test_combined(self):
        """Rotate about centroid, then translate ref to [0,0,0]"""

        moi = np.array([[13 / 12, 0., 0.],[0., 5 / 6, 0.],[0., 0., 5 / 12]])
        out = map_inertia_tensor(moi=moi,
                                 m=1.0,
                                 com=np.zeros(3),
                                 origin=np.array([1., 1., 1.]),
                                 q=np.array([0.707106781186547524, 0., 0.707106781186547524, 0.]))

        expected = np.array([[29 / 12, -1., -1.],[-1., 17 / 6, -1.],[-1., -1., 37 / 12]])
        np.testing.assert_allclose(out, expected, atol=1e-12)


    def test_local(self):
        """If translation set local, applies after rotation in frame rotated by q."""

        moi = np.array([[13 / 12, 0., 0.],[0., 5 / 6, 0.],[0., 0., 5 / 12]])
        out = map_inertia_tensor(moi=moi,
                                 m=1.0,
                                 com=np.zeros(3),
                                 origin=np.array([1., 0., 0.]),
                                 q=np.array([0.707106781186547524, 0., 0.707106781186547524, 0.]),
                                 local_origins=True)

        expected = np.array([[17 / 12, 0., 0.], [0., 11 / 6, 0.], [0., 0., 13 / 12]])
        np.testing.assert_allclose(out, expected, atol=1e-12)


if __name__ == '__main__':
    unittest.main()
