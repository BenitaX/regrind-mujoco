"""Render raw versus prepared hand+pen motion as an offline 3D review video.

Run in regrind-capture (matplotlib, OpenCV, numpy). No model inference or GPU.
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BONES = [(0, b) for b in (1, 5, 9, 13, 17)] + [(b+i, b+i+1) for b in (1, 5, 9, 13, 17) for i in range(3)]


def pen_ends(pos, quat, length):
    if not np.isfinite(pos).all() or not np.isfinite(quat).all() or np.linalg.norm(quat) == 0:
        return np.full((2, 3), np.nan)
    w, x, y, z = quat / np.linalg.norm(quat)
    axis = np.array([2*(x*z+w*y), 2*(y*z-w*x), 1-2*(x*x+y*y)])
    return np.array([pos-axis*length/2, pos+axis*length/2])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('hand', type=Path)
    parser.add_argument('pen', type=Path)
    parser.add_argument('prepared', type=Path)
    parser.add_argument('--output', type=Path, required=True, help='.mp4 path; existing files are refused')
    parser.add_argument('--start-s', type=float, default=0.)
    parser.add_argument('--end-s', type=float, default=float('inf'))
    parser.add_argument('--stride', type=int, default=3)
    args = parser.parse_args()
    if args.output.suffix.lower() != '.mp4' or args.output.exists() or args.output.with_suffix('.png').exists():
        parser.error('Choose a new .mp4 output path (and unused matching .png path)')
    if args.stride < 1:
        parser.error('--stride must be positive')
    with np.load(args.hand, allow_pickle=False) as hand, np.load(args.pen, allow_pickle=False) as pen, np.load(args.prepared, allow_pickle=False) as prepared:
        times = hand['time_s'].copy()
        if not np.array_equal(hand['timestamp_ns'], pen['timestamp_ns']) or not np.array_equal(times, prepared['time_s']):
            raise ValueError('Capture timestamps differ')
        raw = hand['hand_points_camera'].copy()
        raw_pos, raw_quat = pen['obj_pos'].copy(), pen['obj_quat'].copy()
        raw_pen_valid = pen['valid'].copy()
        clean = prepared['hand_points'].copy()
        pos, quat = prepared['obj_pos'].copy(), prepared['obj_quat'].copy()
        hand_filled, pen_filled = prepared['hand_interpolated'].copy(), prepared['pen_interpolated'].copy()
        valid = prepared['valid'].copy()
        metadata = json.loads(prepared['metadata_json'].item())
        pen_meta = json.loads(pen['metadata_json'].item())
    transform = np.array(metadata['world_from_camera'])
    raw = raw@transform[:3, :3].T+transform[:3, 3]
    raw_ends = np.array([pen_ends(p, q, pen_meta['total_length_m']) for p,q in zip(raw_pos,raw_quat)])
    raw_ends = raw_ends@transform[:3, :3].T+transform[:3, 3]
    raw_ends[~raw_pen_valid] = np.nan
    ends = np.array([pen_ends(p,q,pen_meta['total_length_m']) for p,q in zip(pos,quat)])
    selected = np.flatnonzero((times >= args.start_s) & (times <= args.end_s))
    if len(selected) < 2:
        raise ValueError('Select at least two frames')
    indices = selected[::args.stride]
    cloud = clean[selected].reshape(-1, 3)
    cloud = cloud[np.isfinite(cloud).all(axis=1)]
    if not len(cloud):
        raise ValueError('No finite cleaned hand points in selected interval')
    # Equal, fixed axes for both panels; outliers may leave the viewing volume.
    low, high = np.percentile(cloud, [2, 98], axis=0)
    center = (low+high)/2
    half = max(float(np.max(high-low))/2+.06, .16)
    fig = plt.figure(figsize=(12, 6), dpi=100)
    axes = [fig.add_subplot(121, projection='3d'), fig.add_subplot(122, projection='3d')]
    title = fig.suptitle('')
    artists = []
    for ax, label in zip(axes, ['Raw depth samples', 'Prepared candidate (orange = gap fill)']):
        ax.set_title(label, fontsize=10)
        ax.set_xlim(center[0]-half, center[0]+half)
        ax.set_ylim(center[1]+half, center[1]-half)
        ax.set_zlim(center[2]-half, center[2]+half)
        ax.set_xlabel('X (m)'); ax.set_ylabel('Y (m, down)'); ax.set_zlabel('Z (m, depth)')
        ax.set_box_aspect((1,1,1)); ax.view_init(elev=22, azim=-70)
        bones = [ax.plot([], [], [], color='gray', linewidth=1)[0] for _ in BONES]
        measured = ax.plot([], [], [], 'o', color='teal', markersize=3)[0]
        filled = ax.plot([], [], [], 'o', color='darkorange', markersize=4)[0]
        pen_line = ax.plot([], [], [], color='royalblue', linewidth=3)[0]
        artists.append((bones, measured, filled, pen_line))
    fig.text(.5, .02, 'Review only: visible-surface points; wrist frame uncalibrated. Missing bones are not drawn. Outliers may be outside fixed axes.', ha='center', fontsize=8)
    fig.tight_layout(rect=(0,.04,1,.94))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fps = 1/(np.median(np.diff(times[selected]))*args.stride)
    writer = cv2.VideoWriter(str(args.output), cv2.VideoWriter_fourcc(*'mp4v'), float(fps), (1200,600))
    if not writer.isOpened():
        raise RuntimeError('OpenCV could not create the MP4 writer')
    def set_line(line, points):
        line.set_data_3d(points[:,0], points[:,1], points[:,2])
    try:
        for number, i in enumerate(indices):
            title.set_text(f'Frame {i}, {times[i]:.2f}s — complete prepared frame: {bool(valid[i])}')
            for panel, hand_points, pen_points in [(0, raw[i], raw_ends[i]), (1, clean[i], ends[i])]:
                bones, measured, filled, pen_line = artists[panel]
                for line, (a,b) in zip(bones, BONES):
                    pair = hand_points[[a,b]]
                    set_line(line, pair if np.isfinite(pair).all() else np.empty((0,3)))
                finite = np.isfinite(hand_points).all(axis=1)
                estimated = hand_filled[i] if panel else np.zeros(21,bool)
                set_line(measured, hand_points[finite & ~estimated])
                set_line(filled, hand_points[finite & estimated])
                set_line(pen_line, pen_points)
                pen_line.set_color('darkorange' if panel and pen_filled[i] else 'royalblue')
            fig.canvas.draw()
            image = np.asarray(fig.canvas.buffer_rgba())[:,:,:3]
            writer.write(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
            if number == len(indices)//2:
                fig.savefig(args.output.with_suffix('.png'))
    finally:
        writer.release()
        plt.close(fig)
    print(f'Saved {args.output} ({len(indices)} frames), plus midpoint PNG. Timing uses the median frame interval.')


if __name__ == '__main__':
    main()
