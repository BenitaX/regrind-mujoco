"""Offline MediaPipe + registered RGB-D hand capture from a ROS 2 sqlite bag.

Use --inspect without third-party dependencies. See capture/README.md for setup.
The output is a diagnostic capture, NOT a complete REGRIND demonstration.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

# Destination MANO order used by REGRIND's wujihand_constants.py.
# wrist, index, middle, little, ring, thumb, then the five fingertips.
MP_TO_MANO = [0, 5, 6, 7, 9, 10, 11, 17, 18, 19, 13, 14, 15, 1, 2, 3, 4, 8, 12, 16, 20]


class SqliteBag:
    """Read standalone RealSense/ROS2 db3 files; no metadata.yaml required.

    Deserialize with installed ROS 2, or the standalone rosbags package.
    Each instance owns its cursor/connection, allowing independent streams.
    """
    def __init__(self, path):
        self.path = path

    def __enter__(self):
        self.db = sqlite3.connect(f'{self.path.resolve().as_uri()}?mode=ro', uri=True)
        self.connections = [SimpleNamespace(id=i, topic=n, msgtype=t) for i, n, t in
                            self.db.execute('SELECT id,name,type FROM topics')]
        try:
            from rclpy.serialization import deserialize_message
            from rosidl_runtime_py.utilities import get_message
            self.deserialize = lambda raw, kind: deserialize_message(raw, get_message(kind))
        except ImportError:
            from rosbags.typesys import Stores, get_typestore
            store = get_typestore(Stores.ROS2_HUMBLE)
            self.deserialize = lambda raw, kind: store.deserialize_cdr(raw, kind)
        return self

    def messages(self, connections):
        by_id = {c.id: c for c in connections}
        if not by_id:
            return
        placeholders = ','.join('?' for _ in by_id)
        # Sort small row identifiers, not gigabytes of image BLOBs.
        query = f'SELECT id,topic_id,timestamp FROM messages WHERE topic_id IN ({placeholders}) ORDER BY timestamp,id'
        for message_id, topic_id, stamp in self.db.execute(query, tuple(by_id)):
            raw = self.db.execute('SELECT data FROM messages WHERE id=?', (message_id,)).fetchone()[0]
            yield by_id[topic_id], stamp, raw

    def __exit__(self, *args):
        self.db.close()


def static_transform(reader, source, target):
    """Resolve target<-source from recorded TF static transforms."""
    import numpy as np
    edges = {}
    for c, _, raw in reader.messages([c for c in reader.connections if c.topic == '/tf_static']):
        for tf in reader.deserialize(raw, c.msgtype).transforms:
            q = tf.transform.rotation
            x, y, z, w = np.array([q.x, q.y, q.z, q.w]) / np.linalg.norm([q.x, q.y, q.z, q.w])
            matrix = np.eye(4)
            matrix[:3, :3] = [[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
                              [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
                              [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]]
            t = tf.transform.translation
            matrix[:3, 3] = [t.x, t.y, t.z]
            key = (tf.child_frame_id, tf.header.frame_id)
            if key in edges and not np.allclose(edges[key], matrix, atol=1e-8):
                raise ValueError('Static camera transform changes in recording')
            edges[key] = matrix
            edges[key[::-1]] = np.linalg.inv(matrix)
    queue, visited = [(source, np.eye(4))], set()
    while queue:
        frame, transform = queue.pop(0)
        if frame == target:
            return transform
        if frame in visited:
            continue
        visited.add(frame)
        for (a, b), matrix in edges.items():
            if a == frame and b not in visited:
                queue.append((b, matrix @ transform))
    raise ValueError(f'No static TF path from {source} to {target}')


def register_depth(depth, depth_info, color_info, color_from_depth):
    """Project depth into the RGB grid with nearest-surface z buffering.

    No hole filling: thin fingers/boundaries can remain invalid. Currently
    supports the zero-distortion calibration in RealSense Viewer recordings.
    """
    import numpy as np
    if np.any(np.asarray(depth_info.d) != 0) or np.any(np.asarray(color_info.d) != 0):
        raise ValueError('Unaligned depth registration currently requires zero distortion coefficients')
    for info in (depth_info, color_info):
        if info.binning_x > 1 or info.binning_y > 1 or info.roi.width or info.roi.height:
            raise ValueError('ROI/binning calibration is unsupported')
        if info.k[0] <= 0 or info.k[4] <= 0:
            raise ValueError('Uncalibrated camera')
    y, x = np.nonzero(np.isfinite(depth) & (depth > 0))
    z = depth[y, x]
    k = np.asarray(depth_info.k).reshape(3, 3)
    xyz = np.column_stack(((x-k[0, 2])*z/k[0, 0], (y-k[1, 2])*z/k[1, 1], z))
    xyz = xyz @ color_from_depth[:3, :3].T + color_from_depth[:3, 3]
    xyz = xyz[xyz[:, 2] > 0]
    k = np.asarray(color_info.k).reshape(3, 3)
    uv = np.rint((xyz[:, :2]/xyz[:, 2:]) * [k[0, 0], k[1, 1]] + [k[0, 2], k[1, 2]]).astype(int)
    keep = (uv[:, 0] >= 0) & (uv[:, 0] < color_info.width) & (uv[:, 1] >= 0) & (uv[:, 1] < color_info.height)
    uv, xyz = uv[keep], xyz[keep]
    registered = np.full(color_info.width*color_info.height, np.inf)
    np.minimum.at(registered, uv[:, 1]*color_info.width+uv[:, 0], xyz[:, 2])
    registered[~np.isfinite(registered)] = np.nan
    return registered.reshape(color_info.height, color_info.width)


def inspect_bag(path):
    files = sorted(path.glob('*.db3')) if path.is_dir() else [path]
    if not files:
        raise ValueError('No .db3 files found')
    for file in files:
        print(file)
        with sqlite3.connect(f'{file.resolve().as_uri()}?mode=ro', uri=True) as db:
            for topic, kind, count in db.execute(
                'SELECT topics.name, topics.type, COUNT(messages.id) FROM topics '
                'LEFT JOIN messages ON messages.topic_id=topics.id GROUP BY topics.id'
            ):
                print(f'  {count:8d}  {kind:35s}  {topic}')


def image_array(msg):
    """Decode raw sensor_msgs/Image, respecting row padding and byte order."""
    import numpy as np
    formats = {'rgb8': ('u1', 3), 'bgr8': ('u1', 3), 'rgba8': ('u1', 4),
               'bgra8': ('u1', 4), 'mono16': ('u2', 1), '16UC1': ('u2', 1), '32FC1': ('f4', 1)}
    if msg.encoding not in formats:
        raise ValueError(f'Unsupported raw image encoding: {msg.encoding}')
    dtype, channels = formats[msg.encoding]
    dtype = np.dtype(dtype).newbyteorder('>' if msg.is_bigendian else '<')
    shape = (msg.height, msg.width, channels) if channels > 1 else (msg.height, msg.width)
    strides = (msg.step, dtype.itemsize * channels, dtype.itemsize) if channels > 1 else (msg.step, dtype.itemsize)
    return np.ndarray(shape, dtype=dtype, buffer=bytes(msg.data), strides=strides).copy()


def lift_pixels(pixels, depth, camera_info, radius=1, min_depth=0.1, max_depth=3.0):
    """Back-project registered depth at image landmarks, without filling holes."""
    import cv2
    import numpy as np
    if camera_info.distortion_model not in ('plumb_bob', 'rational_polynomial', 'equidistant'):
        raise ValueError(f'Unsupported distortion model: {camera_info.distortion_model}')
    k = np.asarray(camera_info.k, dtype=float).reshape(3, 3)
    if k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError('CameraInfo is uncalibrated')
    d = np.asarray(camera_info.d, dtype=float)
    points = np.full((21, 3), np.nan)
    valid = np.zeros(21, dtype=bool)
    for i, (u, v) in enumerate(pixels):
        if not np.isfinite([u, v]).all() or not (0 <= u < depth.shape[1] and 0 <= v < depth.shape[0]):
            continue
        x, y = int(round(u)), int(round(v))
        x, y = min(x, depth.shape[1] - 1), min(y, depth.shape[0] - 1)
        patch = depth[max(0, y-radius):y+radius+1, max(0, x-radius):x+radius+1]
        samples = patch[np.isfinite(patch) & (patch >= min_depth) & (patch <= max_depth)]
        if not samples.size:
            continue
        uv = np.array([[[u, v]]], dtype=float)
        if not d.size or np.all(d == 0):
            ray = np.array([(u-k[0, 2])/k[0, 0], (v-k[1, 2])/k[1, 1]])
        elif camera_info.distortion_model == 'equidistant':
            ray = cv2.fisheye.undistortPoints(uv, k, d).reshape(2)
        else:
            ray = cv2.undistortPoints(uv, k, d).reshape(2)
        z = float(np.median(samples))
        points[i] = [ray[0]*z, ray[1]*z, z]
        valid[i] = True
    return points, valid


def stamped_messages(reader, topic):
    connections = [c for c in reader.connections if c.topic == topic]
    if not connections or any(c.msgtype != 'sensor_msgs/msg/Image' for c in connections):
        raise ValueError(f'{topic}: expected a raw sensor_msgs/msg/Image topic')
    previous = -1
    for connection, _, raw in reader.messages(connections=connections):
        msg = reader.deserialize(raw, connection.msgtype)
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        if stamp <= previous:
            raise ValueError(f'{topic}: non-increasing header timestamps; trim/reorder recording first')
        previous = stamp
        yield stamp, msg


def nearest_frames(colors, depths):
    """Match by sensor header time using two independent streaming readers."""
    previous = None
    upcoming = next(depths, None)
    for stamp, color in colors:
        while upcoming is not None and upcoming[0] < stamp:
            previous, upcoming = upcoming, next(depths, None)
        options = [x for x in (previous, upcoming) if x is not None]
        match = min(options, key=lambda x: abs(x[0]-stamp)) if options else None
        yield stamp, color, match


def extract(args):
    import cv2
    import mediapipe as mp
    import numpy as np
    path = args.bag
    if path.is_dir():
        files = list(path.glob('*.db3'))
        if len(files) != 1:
            raise ValueError('Select one .db3 recording explicitly; multiple files may be independent sessions')
        path = files[0]
    if args.output.exists():
        raise ValueError(f'Refusing to overwrite {args.output}')
    options = mp.tasks.vision.HandLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(args.model)),
        running_mode=mp.tasks.vision.RunningMode.VIDEO,
        num_hands=2,
    )
    records = []
    with ExitStack() as stack:
        calibration_reader = stack.enter_context(SqliteBag(path))
        connections = [c for c in calibration_reader.connections if c.topic == args.camera_info]
        if not connections:
            raise ValueError(f'CameraInfo topic not found: {args.camera_info}')
        infos = []
        for c, _, raw in calibration_reader.messages(connections=connections):
            infos.append(calibration_reader.deserialize(raw, c.msgtype))
        if not infos:
            raise ValueError('No CameraInfo messages')
        info = infos[0]
        for other in infos[1:]:
            if (other.width != info.width or other.height != info.height
                    or other.header.frame_id != info.header.frame_id
                    or other.distortion_model != info.distortion_model
                    or not np.array_equal(other.k, info.k) or not np.array_equal(other.d, info.d)):
                raise ValueError('Calibration changes during recording; process constant-calibration segments')
        if info.binning_x > 1 or info.binning_y > 1 or info.roi.width or info.roi.height:
            raise ValueError('Binned/ROI CameraInfo is unsupported; use full-frame calibration')
        depth_info = None
        if args.depth_camera_info:
            cs = [c for c in calibration_reader.connections if c.topic == args.depth_camera_info]
            for c, _, raw in calibration_reader.messages(cs):
                candidate = calibration_reader.deserialize(raw, c.msgtype)
                if depth_info is not None and (candidate.width != depth_info.width or candidate.height != depth_info.height
                        or candidate.header.frame_id != depth_info.header.frame_id
                        or not np.array_equal(candidate.k, depth_info.k) or not np.array_equal(candidate.d, depth_info.d)):
                    raise ValueError('Depth calibration changes during recording')
                depth_info = candidate
            if depth_info is None:
                raise ValueError('No depth CameraInfo found')
        transform = None if depth_info is None else static_transform(calibration_reader, depth_info.header.frame_id, info.header.frame_id)
        color_reader = stack.enter_context(SqliteBag(path))
        depth_reader = stack.enter_context(SqliteBag(path))
        detector = stack.enter_context(mp.tasks.vision.HandLandmarker.create_from_options(options))
        pairs = nearest_frames(stamped_messages(color_reader, args.color), stamped_messages(depth_reader, args.depth))
        first_stamp, last_ms = None, -1
        for stamp, color_msg, match in pairs:
            if first_stamp is None:
                first_stamp = stamp
            milliseconds = (stamp-first_stamp) // 1_000_000
            if milliseconds <= last_ms:
                raise ValueError('Color timestamps collapse to the same MediaPipe millisecond')
            last_ms = milliseconds
            color = image_array(color_msg)
            conversions = {'bgr8': cv2.COLOR_BGR2RGB, 'rgba8': cv2.COLOR_RGBA2RGB, 'bgra8': cv2.COLOR_BGRA2RGB}
            if color_msg.encoding in conversions:
                color = cv2.cvtColor(color, conversions[color_msg.encoding])
            elif color_msg.encoding != 'rgb8':
                raise ValueError('Color topic must use RGB/BGR encoding')
            if (color_msg.width != info.width or color_msg.height != info.height
                    or color_msg.header.frame_id != info.header.frame_id):
                raise ValueError('Color dimensions/frame do not match CameraInfo')
            pixels = np.full((21, 2), np.nan)
            points = np.full((21, 3), np.nan)
            valid = np.zeros(21, dtype=bool)
            score = 0.0
            result = detector.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,
                                                       data=np.ascontiguousarray(color)), int(milliseconds))
            candidates = [(i, h[0].score) for i, h in enumerate(result.handedness)
                          if h[0].category_name.lower() == args.hand]
            if candidates:
                i, score = max(candidates, key=lambda x: x[1])
                pixels = np.array([[p.x*info.width, p.y*info.height] for p in result.hand_landmarks[i]])
            delta = float('nan') if match is None else (match[0]-stamp)/1e9
            if match is not None and abs(delta) <= args.max_sync_ms/1000:
                depth_msg = match[1]
                depth = image_array(depth_msg).astype(float)
                if depth_msg.encoding in ('16UC1', 'mono16'):
                    depth *= args.depth_scale
                elif depth_msg.encoding != '32FC1':
                    raise ValueError('Depth encoding must be 16UC1, mono16 or 32FC1')
                if depth_info is not None:
                    if (depth_msg.header.frame_id != depth_info.header.frame_id
                            or depth_msg.width != depth_info.width or depth_msg.height != depth_info.height):
                        raise ValueError('Depth image does not match depth calibration')
                    depth = register_depth(depth, depth_info, info, transform)
                elif (depth_msg.header.frame_id != color_msg.header.frame_id
                        or depth_msg.width != color_msg.width or depth_msg.height != color_msg.height):
                    raise ValueError('Depth is unaligned: provide --depth-camera-info to register using recorded static TF')
                points, valid = lift_pixels(pixels, depth, info, args.depth_radius,
                                            args.min_depth, args.max_depth)
            if args.overlay_dir and len(records) % 30 == 0:
                args.overlay_dir.mkdir(parents=True, exist_ok=True)
                overlay = cv2.cvtColor(color, cv2.COLOR_RGB2BGR)
                for (u, v), ok in zip(pixels, valid):
                    if np.isfinite([u, v]).all():
                        cv2.circle(overlay, (int(u), int(v)), 3, (0, 255, 0) if ok else (0, 0, 255), -1)
                cv2.imwrite(str(args.overlay_dir / f'{len(records):06d}.jpg'), overlay)
            records.append((stamp, pixels, points, valid, score, delta))
            if len(records) % 100 == 0:
                print(f'Processed {len(records)} color frames', flush=True)
            if args.max_frames and len(records) >= args.max_frames:
                break
    if not records:
        raise ValueError('No color frames found')
    stamps, pixels, points, valid, scores, deltas = map(np.asarray, zip(*records))
    metadata = {'source': str(path.resolve()), 'frame_id': info.header.frame_id,
                'units': 'meters', 'axes': 'x right, y down, z forward (ROS optical)',
                'method': 'MediaPipe 2D + registered depth surface samples; not MANO fitting',
                'mano_order_from_mediapipe': MP_TO_MANO,
                'camera_matrix': np.asarray(info.k).tolist(), 'distortion': np.asarray(info.d).tolist(),
                'distortion_model': info.distortion_model, 'arguments': {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as output:
        np.savez_compressed(output, timestamp_ns=stamps, time_s=(stamps-stamps[0])/1e9,
                            mediapipe_pixels=pixels, hand_points_camera=points,
                            mano_joint_coords=points[:, MP_TO_MANO],
                            valid_depth=valid, mano_valid_depth=valid[:, MP_TO_MANO],
                            handedness_score=scores, depth_color_delta_s=deltas,
                            metadata_json=json.dumps(metadata))
    print(f'Saved {args.output}: {len(stamps)} frames; '
          f'{np.mean(valid.all(axis=1)):.1%} have depth at all 21 landmarks. '
          'Inspect quality before retargeting; object poses and calibrated wrist orientation are still required.')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('bag', type=Path, help='ROS 2 bag directory, or a .db3 inside it')
    p.add_argument('--inspect', action='store_true', help='List topics using only Python sqlite3')
    p.add_argument('--color', help='Raw RGB Image topic')
    p.add_argument('--depth', help='Depth Image topic already registered to color')
    p.add_argument('--camera-info', help='Color CameraInfo topic matching the image grid')
    p.add_argument('--depth-camera-info', help='Raw depth CameraInfo; enables registration using /tf_static')
    p.add_argument('--model', type=Path, help='MediaPipe hand_landmarker.task model')
    p.add_argument('--output', type=Path)
    p.add_argument('--overlay-dir', type=Path, help='Save landmark overlays every 30 color frames')
    p.add_argument('--hand', choices=['left', 'right'], default='right', help='Unmirrored subject hand')
    p.add_argument('--max-sync-ms', type=float, default=20.0)
    p.add_argument('--depth-scale', type=float, default=0.001, help='Meters per 16UC1 unit; verify camera configuration')
    p.add_argument('--depth-radius', type=int, default=1, help='Median patch radius in pixels; 0 samples one pixel')
    p.add_argument('--min-depth', type=float, default=0.1)
    p.add_argument('--max-depth', type=float, default=3.0)
    p.add_argument('--max-frames', type=int, default=0, help='0 processes the whole bag')
    args = p.parse_args()
    if not args.bag.exists():
        p.error(f'Recording not found: {args.bag}')
    if args.inspect:
        inspect_bag(args.bag)
        return
    for name in ('color', 'depth', 'camera_info', 'model', 'output'):
        if getattr(args, name) is None:
            p.error(f'--{name.replace("_", "-")} is required for extraction')
    if not args.model.is_file():
        p.error('Model file does not exist')
    if (args.max_sync_ms <= 0 or args.depth_scale <= 0 or args.depth_radius < 0
            or args.max_frames < 0 or not 0 < args.min_depth < args.max_depth):
        p.error('Invalid synchronization/depth/frame limits')
    extract(args)


if __name__ == '__main__':
    main()
