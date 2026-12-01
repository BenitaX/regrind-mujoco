"""Report missing depth and suspicious 3D motion without changing capture data.

python scripts/capture/summarize_hand_capture.py data/capture/hand_full.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np


NAMES = ['wrist', 'thumb base', 'thumb joint 1', 'thumb joint 2', 'thumb tip',
         'index base', 'index joint 1', 'index joint 2', 'index tip',
         'middle base', 'middle joint 1', 'middle joint 2', 'middle tip',
         'ring base', 'ring joint 1', 'ring joint 2', 'ring tip',
         'little base', 'little joint 1', 'little joint 2', 'little tip']


def runs(mask):
    """Return half-open intervals of True samples."""
    edges = np.diff(np.r_[False, mask, False].astype(int))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def summarize(path, jump_cm=5.0):
    with np.load(path, allow_pickle=False) as data:
        times = data['time_s']
        pixels = data['mediapipe_pixels']
        points = data['hand_points_camera']
        valid = data['valid_depth'].astype(bool) & np.isfinite(points).all(axis=2)
        deltas = data['depth_color_delta_s']
    if not len(times):
        raise ValueError('Capture is empty')
    detected = np.isfinite(pixels).all(axis=(1, 2))
    intervals = runs(valid.all(axis=1))
    longest = max(intervals, key=lambda p: p[1]-p[0]) if intervals else None
    per_landmark = []
    for i, name in enumerate(NAMES):
        gaps = runs(~valid[:, i])
        gap = max((b-a for a, b in gaps), default=0)
        per_landmark.append({'name': name, 'valid_percent': round(float(valid[:, i].mean()*100), 2),
                             'longest_missing_frames': int(gap)})
    step_cm = np.linalg.norm(np.diff(points, axis=0), axis=2)*100
    step_valid = valid[1:] & valid[:-1]
    jumps = np.argwhere(step_valid & (step_cm > jump_cm))
    jumps = sorted(jumps, key=lambda p: step_cm[tuple(p)], reverse=True)
    worst_jumps = [{'frame': int(frame+1), 'time_s': float(times[frame+1]),
                    'landmark': NAMES[int(joint)], 'distance_cm': round(float(step_cm[frame, joint]), 2)}
                   for frame, joint in jumps[:10]]
    finite_deltas = np.abs(deltas[np.isfinite(deltas)])*1000
    return {'frames': len(times), 'duration_s': float(times[-1]-times[0]),
            'hand_detection_percent': float(detected.mean()*100),
            'landmarks_with_depth_percent': float(valid.mean()*100),
            'frames_with_all_depth_percent': float(valid.all(axis=1).mean()*100),
            'median_frame_interval_ms': float(np.median(np.diff(times))*1000) if len(times)>1 else None,
            'longest_complete_run': None if longest is None else {
                'start_frame': int(longest[0]), 'end_frame_inclusive': int(longest[1]-1),
                'frames': int(longest[1]-longest[0]),
                'start_s': float(times[longest[0]]), 'end_s': float(times[longest[1]-1])},
            'median_sync_difference_ms': float(np.median(finite_deltas)) if finite_deltas.size else None,
            'jump_review_threshold_cm': jump_cm, 'landmark_steps_above_threshold': len(jumps),
            'largest_steps_to_review': worst_jumps, 'per_landmark': per_landmark,
            'note': 'Depth availability is not accuracy. Large steps are review candidates, not proof of tracking failure. No data were filled or removed.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('--output', type=Path, help='Optionally save a JSON report (refuses overwrite)')
    parser.add_argument('--jump-cm', type=float, default=5., help='Review threshold, not an automatic rejection rule')
    args = parser.parse_args()
    if not np.isfinite(args.jump_cm) or args.jump_cm <= 0:
        parser.error('--jump-cm must be positive and finite')
    report = summarize(args.capture, args.jump_cm)
    content = json.dumps(report, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open('x') as file:
            file.write(content+'\n')
    print(f"Frames: {report['frames']}; duration: {report['duration_s']:.2f} seconds")
    print(f"Hand detected: {report['hand_detection_percent']:.1f}% of frames")
    print(f"Individual landmarks with depth: {report['landmarks_with_depth_percent']:.1f}%")
    print(f"Frames with depth at all 21 landmarks: {report['frames_with_all_depth_percent']:.1f}%")
    print(f"Longest fully observed interval: {report['longest_complete_run']}")
    print('Landmarks with the least depth coverage:')
    for row in sorted(report['per_landmark'], key=lambda r: r['valid_percent'])[:5]:
        print(f"  {row['name']}: {row['valid_percent']:.1f}%; longest gap {row['longest_missing_frames']} frames")
    print(f"Landmark steps larger than {args.jump_cm:g} cm between adjacent frames: {report['landmark_steps_above_threshold']}")
    for row in report['largest_steps_to_review'][:5]:
        print(f"  Frame {row['frame']} ({row['time_s']:.3f}s), {row['landmark']}: {row['distance_cm']:.1f} cm")
    print(report['note'])


if __name__ == '__main__':
    main()
