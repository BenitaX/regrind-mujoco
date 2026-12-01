"""Preparation/export checks; run in REGRIND environment with scipy and h5py."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import h5py
import numpy as np

from prepare_demo import clean_hand, fill_pen, fill_short_gaps, main, palm_orientation, validate_transform


class PreparationTests(unittest.TestCase):
    def test_gaps_require_both_endpoints_and_small_motion(self):
        times = np.arange(7)*.03
        values = np.zeros((7,3))
        values[[0,2,3,6]] = np.nan
        filled, mask = fill_short_gaps(times, values, .12, .04)
        self.assertEqual(np.flatnonzero(mask).tolist(), [2,3])
        self.assertTrue(np.isnan(filled[0]).all())
        self.assertTrue(np.isnan(filled[-1]).all())
        values[4] = [1,0,0]
        _, mask = fill_short_gaps(times, values, .12, .04)
        self.assertFalse(mask.any())

    def test_reject_background_without_inventing_missing_hand(self):
        points = np.full((6,21,3), .25)
        points[2,8,2] = .75
        points[4:] = np.nan
        clean, rejected, filled = clean_hand(points, np.isfinite(points).all(axis=2), np.arange(6)/30)
        self.assertTrue(rejected[2,8])
        self.assertTrue(filled[2,8])
        np.testing.assert_allclose(clean[2,8], [.25,.25,.25])
        self.assertTrue(np.isnan(clean[4:]).all())

    def test_pen_orientation_limit_and_quaternion_sign(self):
        times = np.arange(3)/30
        pos = np.zeros((3,3))
        quat = np.array([[1.,0,0,0], [np.nan]*4, [-1.,0,0,0]])
        _, output, filled = fill_pen(times,pos,quat,np.array([True,False,True]))
        self.assertTrue(filled[1])
        self.assertAlmostEqual(abs(output[1,0]),1.)
        quat[2] = [0,1,0,0]
        _, output, filled = fill_pen(times,pos,quat,np.array([True,False,True]))
        self.assertFalse(filled[1])
        self.assertTrue(np.isnan(output[1]).all())

    def test_degenerate_palm_and_nonrigid_transform(self):
        self.assertTrue(np.isnan(palm_orientation(np.zeros((2,21,3)))).all())
        bad = np.eye(4); bad[0,0] = 2
        with self.assertRaises(ValueError): validate_transform(bad)
        bad = np.eye(4); bad[0,0] = -1
        with self.assertRaises(ValueError): validate_transform(bad)

    def run_export(self, directory, missing=False):
        directory = Path(directory)
        times = np.arange(91)/30
        points = np.zeros((91,21,3)); points[:,:,2] = .3
        points[:,5,:2] = [-.03,-.06]
        points[:,9,:2] = [0,-.08]
        points[:,17,:2] = [.03,-.06]
        metadata = {'source':'example.db3','frame_id':'Color','arguments':{'hand':'right'}}
        hand = directory/'hand.npz'; pen = directory/'pen.npz'
        stamps = np.arange(91,dtype=np.int64)*33333333
        np.savez(hand,time_s=times,timestamp_ns=stamps,hand_points_camera=points,
                 valid_depth=np.ones((91,21),bool),metadata_json=json.dumps(metadata))
        valid = np.ones(91,bool)
        if missing: valid[20:71] = False
        np.savez(pen,timestamp_ns=stamps,obj_pos=np.tile([0,0,.3],(91,1)),
                 obj_quat=np.tile([1,0,0,0],(91,1)),valid=valid,coplanar=np.zeros(91,bool),
                 metadata_json=json.dumps(metadata))
        prefix = directory/'candidate'
        args = ['prepare_demo',str(hand),str(pen),'--out-prefix',str(prefix)]
        with patch.object(sys,'argv',args): main()
        return prefix

    def test_uniform_hdf5_schema_and_distinct_quaternion_orders(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = self.run_export(directory)
            with h5py.File(str(prefix)+'_demo.h5') as demo:
                self.assertEqual(demo['mano_joint_coords'].shape,(91,21,3))
                np.testing.assert_allclose(np.diff(demo['time_s']),1/30)
                np.testing.assert_allclose(demo['obj_quat'][0],[1,0,0,0])
                self.assertEqual(demo.attrs['wrist_quaternion_order'],'xyzw')
                self.assertEqual(demo.attrs['object_quaternion_order'],'wxyz')
                self.assertFalse(demo.attrs['world_frame_calibrated'])
                self.assertTrue(np.isfinite(demo['wrist_quat'][:]).all())

    def test_long_missing_interval_prevents_export(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = self.run_export(directory,missing=True)
            self.assertFalse(Path(str(prefix)+'_demo.h5').exists())
            report = json.loads(Path(str(prefix)+'_quality.json').read_text())
            self.assertFalse(report['hdf5_exported'])


if __name__ == '__main__':
    unittest.main()
