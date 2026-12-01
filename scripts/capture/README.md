# RealSense recording to REGRIND hand capture

`../extract_rosbag_hand.py` reads standalone ROS 2 sqlite `.db3` recordings,
including RealSense Viewer recordings without `metadata.yaml`. It runs
MediaPipe's **Hand Landmarker Tasks API** offline on CPU. Cloning the MediaPipe
repository is unnecessary.

## Setup

Use a separate Conda environment to avoid changing your existing REGRIND
training environment. Run the following from `regrind-mujoco/`:

```bash
conda create -n regrind-capture python=3.11 pip -y
conda activate regrind-capture
python -m pip install numpy opencv-python mediapipe rosbags PyYAML matplotlib
```

Activate `regrind-capture` whenever processing recordings. To return to training,
run `conda activate <your-regrind-env-name>`, replacing the placeholder with your
existing environment's name. Installing packages in `regrind-capture` does not
change that environment; no nested venv is needed.

Download the official Hand Landmarker task model:

```bash
mkdir -p models/capture
curl -L --fail -o models/capture/hand_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task
```

The bag reader can alternatively use an installed ROS 2 Python environment
(`rclpy`, `rosidl_runtime_py`, sensor and TF messages) instead of `rosbags`.

## Inspect first

From `regrind-mujoco/`:

```bash
python scripts/extract_rosbag_hand.py ../videos/20261110_104431.db3 --inspect
```

Inspection uses only Python's standard library. Do not process files while
they are still being copied. Select individual recordings; the files in
`videos/` are not necessarily segments of a single recording.

The inspected `20261110_104431.db3` contains 934 color images (1280x720),
933 depth images (848x480), per-stream CameraInfo and static transforms.
`20261110_101740.db3` contains compressed infrared only, so it cannot supply
the RGB-D processing path below.

## Extract hand observations

```bash
python scripts/extract_rosbag_hand.py ../videos/20261110_104431.db3 \
  --color /device_0/sensor_1/Color_0/image/data \
  --depth /device_0/sensor_0/Depth_0/image/data \
  --camera-info /device_0/sensor_1/Color_0/image/camera_info \
  --depth-camera-info /device_0/sensor_0/Depth_0/image/camera_info \
  --model models/capture/hand_landmarker.task \
  --hand right --max-frames 120 \
  --output data/capture/hand_test.npz \
  --overlay-dir data/capture/hand_test_overlays
```

Remove `--max-frames 120` for the entire recording and choose a new output file.
Existing NPZ files are never overwritten. Use the subject's anatomical hand on
the unmirrored recording. Verify handedness visually. The default maximum
color/depth timestamp difference is 20 ms; inspect the saved deltas before
loosening it. `16UC1`/`mono16` depth uses 0.001 meters/unit by default, matching the
Depth_Units value inspected in this recording; `32FC1` uses meters.

Reading and registration were exercised on five real frame pairs from this
recording (5.5–6.6 ms timestamp differences). MediaPipe inference still needs
to be run with the package and model installed. Color is `rgb8`; depth is
`mono16`.

## Check quality before retargeting

After extraction, print a plain-language summary and optionally save its numbers:

```bash
python scripts/capture/summarize_hand_capture.py data/capture/hand_full.npz \
  --output data/capture/hand_full_quality.json
```

The report distinguishes hand detection from available depth at individual
landmarks. A low percentage of frames with **all** landmarks does not mean the
hand was absent: a single missing fingertip makes that frame incomplete. It
also lists the weakest landmarks, their longest missing runs, and large 3D
steps between neighboring frames. The default 5 cm step threshold is a cue for
manual inspection, not a physical success criterion or automatic filter.

Check the saved overlay images alongside these numbers. A green dot means a
distance was available, not that the correct hand surface was measured. A
landmark jumping from the hand onto the background can still be green. Do not
fill long gaps or smooth large jumps without reviewing their cause.

For the full recording, rerun the extraction command above without
`--max-frames 120`, using `--output data/capture/hand_full.npz` and
`--overlay-dir data/capture/hand_full_overlays`. Keep the short test for comparison.

Raw depth is back-projected using depth calibration, transformed through the
recorded static TF into the color optical frame, and projected into the RGB
grid with a nearest-surface z buffer. Currently this registration supports
zero distortion coefficients, as found in the inspected recording. For
already registered depth, omit `--depth-camera-info`; image grids and frame
IDs must then match. Missing calibration/transforms fail explicitly.

## Output and limitations

NPZ arrays (load with `np.load(..., allow_pickle=False)`):

- `timestamp_ns`, `time_s`: original color header time and relative seconds.
- `mediapipe_pixels`: `(T,21,2)` RGB pixel landmarks in MediaPipe order.
- `hand_points_camera`: `(T,21,3)` metric depth samples in MediaPipe order.
- `mano_joint_coords`: same points reordered to REGRIND's MANO landmark order.
- `valid_depth`, `mano_valid_depth`: per-landmark validity in each order.
- `handedness_score`: classification score, **not per-keypoint confidence**.
- `depth_color_delta_s`: matched depth time minus color time, even if rejected.
- `metadata_json`: source, camera calibration, units, axes, mapping, arguments.

The camera optical axes are x right, y down, z forward. Missing hands, invalid
depth and out-of-sync pairs retain NaNs and false validity flags. No temporal
interpolation or smoothing is performed. Green overlay points have valid depth;
red ones have no accepted depth.

These are **surface-depth landmark estimates**, not fitted MANO joint centers.
A model may predict an occluded landmark on the pen or background. Nearby
depth is sampled with a small median patch; it can cross a finger boundary.
Registration can leave holes when depth is lower resolution than RGB. Inspect
overlays, depth validity, bone lengths and 3D hand-object alignment before use.

This output is intentionally **not yet a retarget-ready demonstration**.
REGRIND's custom loader additionally requires `wrist_pos`, `wrist_quat`,
`obj_pos`, `obj_quat` (and object articulation where applicable). Wrist
orientation must be calibrated to the retargeter's hand-root convention, not
silently filled with an identity quaternion. The current custom loader reads
wrist quaternions as xyzw, while object quaternions are consumed as wxyz.

Integration requirements (the scripts below implement capture and candidate
preparation; wrist/world calibration and pen retargeting support remain):

1. Recover the tagged object's pose using the actual tag dictionary, physical
   marker dimensions and tag-to-object transforms. Wuji's custom pen patterns
   are not interchangeable with standard ArUco dictionaries.
2. Put object poses and hand landmarks in the same metric frame and timestamps.
   Camera coordinates may need a rigid transform into the task's table/world
   frame; transform **both** trajectories together.
3. Inspect and select a valid continuous interval, estimate/calibrate wrist
   orientation, and resample onto a uniform grid. The existing retarget launcher
   assumes 30 Hz input and interpolates by four; arbitrary sensor timing cannot
   simply be relabeled as 30 Hz.
4. Export the full HDF5 schema and add a custom demo path to the retargeter.
   Pen geometry/task support is still an additional integration step.

## Extract the printed pen trajectory

In `regrind-capture`, reuse Wuji's custom dictionary and measured tag layout:

```bash
python scripts/capture/extract_pen.py data/capture/hand_full.npz \
  --output data/capture/pen_full.npz --overlay-dir data/capture/pen_full_overlays
```

The script finds the original recording using the hand capture's metadata and
uses the exact same RGB timestamps and calibration. The default Wuji deployment
directory is `../wuji-mjlab/deploy/pen_spin`; override `--wuji-deploy` if needed.
The physical pen must match the original 250 mm print and tag layout, as
confirmed for these recordings. Its origin is the shaft midpoint and its shaft
axis is +Z. The eventual simulated pen must use a matching body frame.

The output includes position, orientation (wxyz), contributing tag IDs, fit
error, coplanarity, ambiguity and rejection reasons. Missing or ambiguous fits
are invalid. The inherited maximum corner-fit error is 4 pixels; thresholds
have not been relaxed. Inspect the projected tag outlines and yellow shaft
line in the saved images. An accepted fit is not a guarantee of pose accuracy.

## Prepare and preview a candidate

Switch to your existing REGRIND environment (NumPy, SciPy and h5py):

```bash
conda activate <your-regrind-env-name>
python scripts/capture/prepare_demo.py data/capture/hand_full.npz \
  data/capture/pen_full.npz --out-prefix data/capture/first_candidate
```

Raw data are unchanged. The script rejects points more than 10 cm in depth
from the frame's median hand depth, targeting the observed background samples.
This is a heuristic, not an anatomical or contact guarantee. Internal gaps can
be filled only when measured endpoints are at most 0.2 seconds apart and move
at most 4 cm. Pen gaps also require an orientation difference under 45 degrees.
No leading/trailing gaps are filled, long gaps remain missing, and no temporal
smoothing is applied. Masks identify every rejected or interpolated sample.

`_prepared.npz` contains the cleaned candidate and audit masks. `_quality.json`
lists complete intervals. The longest interval is exported to a uniform 30 Hz
`_demo.h5` only if at least 2 seconds long. That minimum is a configurable
project checkpoint, not an algorithm requirement. A complete interval is not
necessarily a complete manipulation skill. No disconnected intervals are joined.

The derived wrist orientation is an **uncalibrated right-palm proxy**, not a
fitted MANO root pose. HDF5 attributes label this explicitly, together with
xyzw wrist and wxyz object quaternion orders. `--world-from-camera matrix.json`
can apply a rigid 4x4 transform to both trajectories; otherwise they remain in
the optical camera frame, which is not aligned to the simulated table.
`--start-s`/`--end-s` select a window relative to the first color frame.

Return to `regrind-capture` to make a 3D review video:

```bash
conda activate regrind-capture
python scripts/capture/preview_demo.py data/capture/hand_full.npz \
  data/capture/pen_full.npz data/capture/first_candidate_prepared.npz \
  --start-s 13.5 --end-s 16.5 --output data/capture/first_candidate_review.mp4
```

The left panel shows raw depth samples and accepted pen fits; the right panel
shows prepared data. Orange means an estimated gap fill, not a measurement.
Missing bones are omitted. Both panels have the same fixed axes; distant
outliers can be outside the viewing volume. A midpoint PNG is also saved.
This is a 3D data plot, not a robot simulation or a validation of contacts.
Outputs refuse overwrite; choose a new prefix/filename to rerun.

### Current results

| Recording suffix | Accepted pen frames | Longest complete prepared hand+pen interval |
| --- | --- | --- |
| `104431` | 199 / 934 (21.3%) | 0.83 s |
| `104555` | 106 / 1451 (7.3%) | 0.33 s |
| `104805` | 138 / 751 (18.4%) | 0.37 s |

Percentages include all frames, including empty footage. Prepared NPZs and
quality reports exist for all three recordings. None meets the 2-second export
threshold, so no real-demo HDF5 was generated. The first recording's longest
candidate is 14.41–15.24 seconds. Sparse pen fits and unreliable hand depth are
the immediate limitations. Validate wrist-root alignment, table/world frame,
fixed-wrist feasibility and robot geometry before retargeting. The launcher
still needs a custom demo-path and pen configuration; these scripts do not add
a trained pen task to REGRIND automatically.

References: [MediaPipe Tasks](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker/python),
[RealSense ROS](https://github.com/realsenseai/realsense-ros),
[Rosbags](https://ternaris.gitlab.io/rosbags/).
