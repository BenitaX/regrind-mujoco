"""Extract Wuji printed-pen poses from the exact RGB frames used for hand capture.

Uses Wuji's original custom dictionary and marker geometry, not standard ArUco
IDs. Run in regrind-capture. No physical hardware connection is opened.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from extract_rosbag_hand import SqliteBag, image_array, stamped_messages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hand_capture', type=Path)
    parser.add_argument('--wuji-deploy', type=Path, default=Path(__file__).resolve().parents[3] / 'wuji-mjlab/deploy/pen_spin')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--overlay-dir', type=Path)
    parser.add_argument('--max-frames', type=int, default=0)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output exists; choose a new filename')
    if args.max_frames < 0:
        parser.error('--max-frames must be nonnegative')
    sys.path.insert(0, str(args.wuji_deploy.resolve()))
    from lib.pen_pose import PenPoseEstimator, PenTagLayout

    with np.load(args.hand_capture, allow_pickle=False) as hand:
        stamps = hand['timestamp_ns'].copy()
        metadata = json.loads(hand['metadata_json'].item())
    layout_path = args.wuji_deploy / 'config/pen_tags.json'
    layout = PenTagLayout(str(layout_path))
    k = np.array(metadata['camera_matrix']).reshape(3, 3)
    distortion = np.array(metadata['distortion'])
    estimator = PenPoseEstimator(k, distortion, layout=layout)
    wanted = {int(stamp): i for i, stamp in enumerate(stamps)}
    if len(wanted) != len(stamps):
        raise ValueError('Duplicate hand timestamps')
    positions = np.full((len(stamps), 3), np.nan)
    quats = np.full((len(stamps), 4), np.nan)
    errors = np.full(len(stamps), np.nan)
    counts = np.zeros(len(stamps), dtype=int)
    ids = np.zeros((len(stamps), len(layout)), dtype=bool)
    planar = np.zeros(len(stamps), dtype=bool)
    ambiguous = np.zeros(len(stamps), dtype=bool)
    seen = np.zeros(len(stamps), dtype=bool)
    reasons = np.full(len(stamps), 'frame not processed', dtype='<U128')
    processed = 0
    with SqliteBag(Path(metadata['source'])) as reader:
        for stamp, message in stamped_messages(reader, metadata['arguments']['color']):
            if stamp not in wanted:
                continue
            i = wanted[stamp]
            image = image_array(message)
            if message.encoding == 'rgb8':
                image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
            elif message.encoding == 'rgba8':
                image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGR)
            elif message.encoding == 'bgra8':
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
            elif message.encoding != 'bgr8':
                raise ValueError('Expected color image')
            pose = estimator.estimate(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
            seen[i] = True
            if pose is not None:
                positions[i], quats[i] = pose.pos, pose.quat
                errors[i], counts[i] = pose.reproj_px, pose.num_tags
                planar[i], ambiguous[i] = pose.coplanar, pose.ambiguous
                ids[i, list(pose.tag_ids)] = True
                reasons[i] = 'ambiguous planar pose' if pose.ambiguous else ''
                if args.overlay_dir and i % 30 == 0:
                    corners = np.concatenate([layout.corners[tag] for tag in pose.tag_ids])
                    projected = cv2.projectPoints(corners, pose.rvec, pose.tvec, k, distortion)[0].reshape(-1, 4, 2)
                    for quad in projected:
                        cv2.polylines(image, [np.rint(quad).astype(np.int32)], True, (0, 255, 0), 2)
                    axis = np.array([[0, 0, -layout.total_length/2], [0, 0, layout.total_length/2]], dtype=float)
                    ends = cv2.projectPoints(axis, pose.rvec, pose.tvec, k, distortion)[0].reshape(-1, 2)
                    if np.isfinite(ends).all():
                        cv2.line(image, tuple(np.rint(ends[0]).astype(int)), tuple(np.rint(ends[1]).astype(int)), (0, 255, 255), 2)
            else:
                reasons[i] = estimator.last_rejection or 'no accepted pose'
            if args.overlay_dir and i % 30 == 0:
                args.overlay_dir.mkdir(parents=True, exist_ok=True)
                cv2.putText(image, f'frame {i}: {counts[i]} tags; {reasons[i]}', (15, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 255), 2)
                cv2.imwrite(str(args.overlay_dir / f'{i:06d}.jpg'), image)
            processed += 1
            if processed % 100 == 0:
                print(f'Processed {processed} RGB frames', flush=True)
            if args.max_frames and processed >= args.max_frames:
                break
    valid = np.isfinite(positions).all(axis=1) & np.isfinite(quats).all(axis=1) & ~ambiguous
    # Align quaternion signs for ease of inspection; missing frames remain missing.
    previous = None
    for i in np.flatnonzero(np.isfinite(quats).all(axis=1)):
        if previous is not None and np.dot(quats[i], previous) < 0:
            quats[i] *= -1
        previous = quats[i]
    out_metadata = {'source': metadata['source'], 'frame_id': metadata['frame_id'],
                    'hand_capture': str(args.hand_capture.resolve()), 'units': 'meters',
                    'quaternion_order': 'wxyz', 'pen_axis': '+Z toward A_top',
                    'layout': str(layout_path.resolve()), 'layout_sha256': hashlib.sha256(layout_path.read_bytes()).hexdigest(),
                    'total_length_m': layout.total_length, 'estimator': 'Wuji PenPoseEstimator',
                    'note': 'Coplanar fits flagged; ambiguous fits are invalid. Raw fits retained; no gap filling.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as file:
        np.savez_compressed(file, timestamp_ns=stamps, obj_pos=positions, obj_quat=quats,
                            valid=valid, processed=seen, reprojection_error_px=errors,
                            num_tags=counts, tag_mask=ids, coplanar=planar, ambiguous=ambiguous,
                            rejection_reason=reasons, metadata_json=json.dumps(out_metadata))
    print(f'Saved {args.output}: accepted {valid.sum()}/{seen.sum()} processed frames '
          f'({valid.sum()/max(1, seen.sum()):.1%}); {ambiguous.sum()} ambiguous fits. '
          f'Output remains aligned to all {len(stamps)} hand timestamps.')


if __name__ == '__main__':
    main()
