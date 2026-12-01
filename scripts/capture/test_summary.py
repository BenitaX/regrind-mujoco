"""Checks for quality reports with missing landmarks and spurious depth jumps."""
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from summarize_hand_capture import runs, summarize


class SummaryTests(unittest.TestCase):
    def test_missing_runs_and_background_jump(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'capture.npz'
            points = np.full((4, 21, 3), .25)
            points[1:3, 8] = np.nan
            points[2, 17, 2] = .75
            pixels = np.zeros((4, 21, 2))
            np.savez(path, time_s=np.arange(4)/30, mediapipe_pixels=pixels,
                     hand_points_camera=points, valid_depth=np.isfinite(points).all(axis=2),
                     depth_color_delta_s=np.full(4, .006))
            report = summarize(path)
            json.dumps(report, allow_nan=False)
            self.assertEqual(report['hand_detection_percent'], 100.)
            self.assertEqual(report['frames_with_all_depth_percent'], 50.)
            self.assertEqual(report['per_landmark'][8]['longest_missing_frames'], 2)
            self.assertEqual(report['landmark_steps_above_threshold'], 2)
            self.assertEqual(report['largest_steps_to_review'][0]['distance_cm'], 50.)

    def test_all_missing_single_frame(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'missing.npz'
            np.savez(path, time_s=[0.], mediapipe_pixels=np.full((1, 21, 2), np.nan),
                     hand_points_camera=np.full((1, 21, 3), np.nan),
                     valid_depth=np.zeros((1, 21), bool), depth_color_delta_s=[np.nan])
            report = summarize(path)
            json.dumps(report, allow_nan=False)
            self.assertEqual(report['hand_detection_percent'], 0.)
            self.assertIsNone(report['longest_complete_run'])
            self.assertIsNone(report['median_sync_difference_ms'])
            self.assertEqual(runs([True, False, True, True]), [(0, 1), (2, 4)])
