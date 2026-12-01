"""Prepare an audited hand+pen candidate; export only sufficiently complete runs.

Run in the REGRIND environment (numpy, scipy, h5py). Raw captures are unchanged.
The inferred palm orientation is a wrist proxy, not calibrated MANO root pose.
"""
import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from summarize_hand_capture import runs

MP_TO_MANO = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3, 4, 8, 12, 16, 20]


def fill_short_gaps(times, values, max_gap_s, max_displacement_m):
    """Fill bounded gaps only; do not extrapolate or bridge large motion."""
    result = np.asarray(values, dtype=float).copy()
    valid = np.isfinite(result).all(axis=1)
    filled = np.zeros(len(times), dtype=bool)
    for start, end in runs(~valid):
        if start == 0 or end == len(times):
            continue
        duration = times[end]-times[start-1]
        if duration > max_gap_s or np.linalg.norm(result[end]-result[start-1]) > max_displacement_m:
            continue
        alpha = ((times[start:end]-times[start-1])/duration)[:, None]
        result[start:end] = (1-alpha)*result[start-1]+alpha*result[end]
        filled[start:end] = True
    return result, filled


def clean_hand(points, valid, times, depth_band_m=.1, max_gap_s=.2, max_bridge_m=.04):
    result = np.asarray(points, dtype=float).copy()
    accepted = valid & np.isfinite(points).all(axis=2)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', RuntimeWarning)
        center_z = np.nanmedian(np.where(accepted, points[:, :, 2], np.nan), axis=1)
    background = accepted & (np.abs(points[:, :, 2]-center_z[:, None]) > depth_band_m)
    accepted &= ~background
    result[~accepted] = np.nan
    filled = np.zeros(accepted.shape, dtype=bool)
    for joint in range(21):
        result[:, joint], filled[:, joint] = fill_short_gaps(times, result[:, joint], max_gap_s, max_bridge_m)
    return result, background, filled


def fill_pen(times, positions, quats_wxyz, valid, max_gap_s=.2, max_bridge_m=.04, max_angle_deg=45.):
    pos, quat = np.asarray(positions, dtype=float).copy(), np.asarray(quats_wxyz, dtype=float).copy()
    accepted = valid & np.isfinite(pos).all(axis=1) & np.isfinite(quat).all(axis=1)
    pos[~accepted], quat[~accepted] = np.nan, np.nan
    filled = np.zeros(len(times), dtype=bool)
    for start, end in runs(~accepted):
        if start == 0 or end == len(times) or times[end]-times[start-1] > max_gap_s:
            continue
        if np.linalg.norm(pos[end]-pos[start-1]) > max_bridge_m:
            continue
        endpoints = Rotation.from_quat(quat[[start-1, end]][:, [1, 2, 3, 0]])
        if np.degrees((endpoints[0].inv()*endpoints[1]).magnitude()) > max_angle_deg:
            continue
        alpha = ((times[start:end]-times[start-1])/(times[end]-times[start-1]))[:, None]
        pos[start:end] = (1-alpha)*pos[start-1]+alpha*pos[end]
        interpolated = Slerp(times[[start-1, end]], endpoints)(times[start:end]).as_quat()
        quat[start:end] = interpolated[:, [3, 0, 1, 2]]
        filled[start:end] = True
    return pos, quat, filled


def palm_orientation(points):
    """Right palm proxy: x little->index base; y wrist->middle; z=x cross y.

    Output xyzw, as expected by REGRIND's custom demo wrist loader.
    """
    quats = np.full((len(points), 4), np.nan)
    for i, hand in enumerate(points):
        anchors = hand[[0, 5, 9, 17]]
        if not np.isfinite(anchors).all():
            continue
        x = hand[5]-hand[17]
        y = hand[9]-hand[0]
        if np.linalg.norm(x) < .005:
            continue
        x /= np.linalg.norm(x)
        y -= x*np.dot(x, y)
        if np.linalg.norm(y) < .005:
            continue
        y /= np.linalg.norm(y)
        quats[i] = Rotation.from_matrix(np.column_stack((x, y, np.cross(x, y)))).as_quat()
    return quats


def validate_transform(matrix):
    matrix = np.asarray(matrix, dtype=float)
    if (matrix.shape != (4, 4) or not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0, 0, 0, 1])
            or not np.allclose(matrix[:3, :3].T@matrix[:3, :3], np.eye(3), atol=1e-6)
            or not np.isclose(np.linalg.det(matrix[:3, :3]), 1., atol=1e-6)):
        raise ValueError('World transform must be a finite rigid 4x4 matrix')
    return matrix


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hand', type=Path)
    parser.add_argument('pen', type=Path)
    parser.add_argument('--out-prefix', type=Path, required=True)
    parser.add_argument('--max-gap-s', type=float, default=.2, help='Maximum time between measured gap endpoints')
    parser.add_argument('--max-bridge-m', type=float, default=.04)
    parser.add_argument('--hand-depth-band-m', type=float, default=.1, help='Reject points farther in depth from the per-frame hand median')
    parser.add_argument('--min-demo-s', type=float, default=2., help='Minimum continuous complete run for candidate HDF5 export')
    parser.add_argument('--start-s', type=float, default=0.)
    parser.add_argument('--end-s', type=float, default=float('inf'))
    parser.add_argument('--world-from-camera', type=Path, help='JSON 4x4 rigid matrix; absent means keep optical camera coordinates')
    args = parser.parse_args()
    for value in (args.max_gap_s, args.max_bridge_m, args.hand_depth_band_m, args.min_demo_s):
        if not np.isfinite(value) or value <= 0:
            parser.error('Gap, displacement, depth-band and minimum-duration settings must be finite and positive')
    if not np.isfinite(args.start_s) or args.start_s < 0 or args.end_s <= args.start_s or np.isnan(args.end_s):
        parser.error('Invalid start/end times')
    prepared_path = Path(str(args.out_prefix)+'_prepared.npz')
    report_path = Path(str(args.out_prefix)+'_quality.json')
    demo_path = Path(str(args.out_prefix)+'_demo.h5')
    if any(p.exists() for p in (prepared_path, report_path, demo_path)):
        parser.error('An output already exists; choose another prefix')
    with np.load(args.hand, allow_pickle=False) as hand, np.load(args.pen, allow_pickle=False) as pen:
        hmeta = json.loads(hand['metadata_json'].item())
        pmeta = json.loads(pen['metadata_json'].item())
        if not np.array_equal(hand['timestamp_ns'], pen['timestamp_ns']):
            raise ValueError('Hand and pen timestamps do not match exactly')
        if hmeta['source'] != pmeta['source'] or hmeta['frame_id'] != pmeta['frame_id']:
            raise ValueError('Hand and pen use different recordings or camera frames')
        if hmeta['arguments']['hand'] != 'right':
            raise ValueError('Palm proxy currently supports right-hand captures only')
        times = hand['time_s'].copy()
        if len(times) < 2 or not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
            raise ValueError('At least two strictly increasing finite timestamps are required')
        raw_hand = hand['hand_points_camera'].copy()
        cleaned, rejected, hand_filled = clean_hand(raw_hand, hand['valid_depth'], times,
            args.hand_depth_band_m, args.max_gap_s, args.max_bridge_m)
        pos, quat, pen_filled = fill_pen(times, pen['obj_pos'], pen['obj_quat'], pen['valid'],
            args.max_gap_s, args.max_bridge_m)
        original_pen_valid = pen['valid'].copy()
        coplanar = pen['coplanar'].copy()
    transform = validate_transform(json.loads(args.world_from_camera.read_text())) if args.world_from_camera else np.eye(4)
    cleaned = cleaned@transform[:3, :3].T+transform[:3, 3]
    pos = pos@transform[:3, :3].T+transform[:3, 3]
    finite_quat = np.isfinite(quat).all(axis=1)
    quat[finite_quat] = (Rotation.from_matrix(transform[:3, :3])*Rotation.from_quat(quat[finite_quat][:, [1, 2, 3, 0]])).as_quat()[:, [3, 0, 1, 2]] if finite_quat.any() else quat[finite_quat]
    wrist_quat = palm_orientation(cleaned)
    valid = np.isfinite(cleaned).all(axis=(1, 2)) & np.isfinite(pos).all(axis=1) & np.isfinite(quat).all(axis=1) & np.isfinite(wrist_quat).all(axis=1)
    selected = (times >= args.start_s) & (times <= args.end_s)
    valid &= selected
    # Even finite observations separated by a sensor pause are not continuous.
    intervals = []
    for start, end in runs(valid):
        breaks = np.flatnonzero(np.diff(times[start:end]) > args.max_gap_s)+start+1
        limits = [start, *breaks.tolist(), end]
        intervals.extend(zip(limits[:-1], limits[1:]))
    intervals = sorted(intervals, key=lambda p: times[p[1]-1]-times[p[0]], reverse=True)
    report = {'hand_source': str(args.hand.resolve()), 'pen_source': str(args.pen.resolve()),
              'frames': len(times), 'rejected_hand_background_samples': int(rejected.sum()),
              'interpolated_hand_samples': int(hand_filled.sum()), 'interpolated_pen_frames': int(pen_filled.sum()),
              'complete_frames_in_selection': int(valid.sum()),
              'settings': {k: str(v) if isinstance(v, Path) else (None if isinstance(v,float) and not np.isfinite(v) else v) for k, v in vars(args).items()},
              'coordinate_frame': 'user-provided world frame' if args.world_from_camera else hmeta['frame_id'],
              'world_from_camera': transform.tolist(),
              'wrist_orientation': 'uncalibrated palm proxy (xyzw), not fitted MANO orientation',
              'warning': 'Candidate only. Surface-depth landmarks and interpolated values require 3D review. Fixed wrist, table frame, object geometry and robot mapping remain to be validated.',
              'candidate_intervals': [{'start_frame': int(a), 'end_frame_inclusive': int(b-1),
                                      'start_s': float(times[a]), 'end_s': float(times[b-1]),
                                      'duration_s': float(times[b-1]-times[a])} for a,b in intervals[:20]]}
    args.out_prefix.parent.mkdir(parents=True, exist_ok=True)
    with prepared_path.open('xb') as file:
        np.savez_compressed(file, time_s=times, hand_points=cleaned, obj_pos=pos, obj_quat=quat,
                            wrist_quat=wrist_quat, valid=valid, hand_rejected=rejected,
                            hand_interpolated=hand_filled, pen_interpolated=pen_filled,
                            original_pen_valid=original_pen_valid, pen_coplanar=coplanar,
                            metadata_json=json.dumps(report, allow_nan=False))
    report['hdf5_exported'] = False
    if intervals and times[intervals[0][1]-1]-times[intervals[0][0]] >= args.min_demo_s:
        import h5py
        start, end = intervals[0]
        ts = times[start:end]
        grid = ts[0]+np.arange(int(np.floor((ts[-1]-ts[0])*30))+1)/30
        def interpolate(array):
            flat = array[start:end].reshape(end-start, -1)
            return np.column_stack([np.interp(grid, ts, flat[:, i]) for i in range(flat.shape[1])]).reshape((len(grid),)+array.shape[1:])
        joints = interpolate(cleaned)[:, MP_TO_MANO]
        object_quat = Slerp(ts, Rotation.from_quat(quat[start:end][:, [1,2,3,0]]))(grid).as_quat()[:, [3,0,1,2]]
        wrist = Slerp(ts, Rotation.from_quat(wrist_quat[start:end]))(grid).as_quat()
        with h5py.File(demo_path, 'x') as file:
            for key, value in {'mano_joint_coords': joints, 'obj_pos': interpolate(pos), 'obj_quat': object_quat,
                               'wrist_pos': joints[:,0], 'wrist_quat': wrist, 'time_s': grid-grid[0]}.items():
                file.create_dataset(key, data=value)
            file.attrs['fps'] = 30.
            file.attrs['status'] = 'candidate_requires_visual_review'
            file.attrs['wrist_quaternion_order'] = 'xyzw'
            file.attrs['object_quaternion_order'] = 'wxyz'
            file.attrs['world_frame_calibrated'] = args.world_from_camera is not None
            file.attrs['wrist_orientation_calibrated'] = False
            file.attrs['provenance_json'] = json.dumps(report, allow_nan=False)
        report['hdf5_exported'], report['hdf5_path'] = True, str(demo_path)
    with report_path.open('x') as file:
        json.dump(report, file, indent=2, allow_nan=False)
    print(f'Saved {prepared_path} and {report_path}')
    print(f'Complete selected frames after limited gap filling: {valid.sum()}/{selected.sum()}')
    print(f'Longest candidate: {report["candidate_intervals"][:1]}')
    print(f'Exported candidate HDF5: {report.get("hdf5_path", "none: no sufficiently long complete interval")}')


if __name__ == '__main__':
    main()
