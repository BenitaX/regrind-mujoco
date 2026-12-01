"""Geometry checks: python -m unittest discover -s scripts/capture -v."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace as NS
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location('capture', Path(__file__).parents[1] / 'extract_rosbag_hand.py')
capture = importlib.util.module_from_spec(spec)
spec.loader.exec_module(capture)


def calibration(width=5, height=5):
    return NS(width=width, height=height, k=[100., 0, 2, 0, 100., 2, 0, 0, 1],
              d=[0.]*5, distortion_model='plumb_bob', binning_x=0, binning_y=0,
              roi=NS(width=0, height=0))


class GeometryTests(unittest.TestCase):
    def test_identity_registration(self):
        depth = np.full((5, 5), 0.5)
        actual = capture.register_depth(depth, calibration(), calibration(), np.eye(4))
        np.testing.assert_allclose(actual, depth)

    def test_translation_and_occlusion_zbuffer(self):
        # +1 cm shifts a point at 0.5m two pixels right with fx=100.
        depth = np.zeros((5, 5))
        depth[2, 2] = .5
        transform = np.eye(4)
        transform[0, 3] = .01
        actual = capture.register_depth(depth, calibration(), calibration(), transform)
        self.assertEqual(actual[2, 4], .5)
        self.assertTrue(np.isnan(actual[2, 2]))
        # Two source pixels project to one target pixel; keep the near surface.
        source = calibration()
        source.k[0] = 1000.
        depth[2, 3] = 1.
        actual = capture.register_depth(depth, source, calibration(), np.eye(4))
        self.assertEqual(actual[2, 2], .5)

    def test_lifting_and_missing_depth(self):
        depth = np.full((5, 5), .5)
        pixels = np.full((21, 2), [2., 2.])
        pixels[1] = [4., 2.]
        pixels[2] = [-1., 2.]
        depth[0, 0] = 0
        pixels[3] = [0., 0.]
        points, valid = capture.lift_pixels(pixels, depth, calibration(), radius=0)
        np.testing.assert_allclose(points[0], [0, 0, .5])
        np.testing.assert_allclose(points[1], [.01, 0, .5])
        self.assertFalse(valid[2])
        self.assertFalse(valid[3])
        self.assertTrue(np.isnan(points[2:4]).all())

    def test_image_padding_and_big_endian(self):
        data = np.array([[100, 200, 999], [300, 400, 999]], dtype='>u2')
        msg = NS(height=2, width=2, encoding='16UC1', step=6, data=data.tobytes(), is_bigendian=True)
        np.testing.assert_array_equal(capture.image_array(msg), [[100, 200], [300, 400]])
        msg.encoding = 'mono16'
        np.testing.assert_array_equal(capture.image_array(msg), [[100, 200], [300, 400]])

    def test_matching_and_landmark_mapping(self):
        matches = list(capture.nearest_frames(iter([(10, 'a'), (20, 'b'), (30, 'c')]), iter([(9, 'x'), (22, 'y')])))
        self.assertEqual([m[2][0] for m in matches], [9, 22, 22])
        self.assertEqual(sorted(capture.MP_TO_MANO), list(range(21)))
        self.assertEqual(capture.MP_TO_MANO[13:17], [1, 2, 3, 4])
        self.assertEqual(capture.MP_TO_MANO[17:21], [8, 12, 16, 20])

    def test_tf_direction(self):
        q = NS(x=0., y=0., z=0., w=1.)
        tf = NS(header=NS(frame_id='depth'), child_frame_id='color',
                transform=NS(rotation=q, translation=NS(x=-.01, y=0., z=0.)))
        reader = NS(connections=[NS(topic='/tf_static')],
                    messages=lambda connections: [(NS(msgtype='tf'), 0, b'')],
                    deserialize=lambda raw, kind: NS(transforms=[tf]))
        matrix = capture.static_transform(reader, 'depth', 'color')
        np.testing.assert_allclose(matrix[:3, 3], [.01, 0, 0])


if __name__ == '__main__':
    unittest.main()
