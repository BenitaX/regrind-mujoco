# Learning Dexterous Manipulation from Human Demonstrations

**Status: capture and trajectory preparation prototype; robot retargeting and policy training are future work.**

## Research idea

Can natural human demonstrations reduce the effort needed to teach a dexterous
robot a new manipulation skill, compared with collecting robot-specific
teleoperation data or manually designing motions?

This project explores that question through pen manipulation. The proposed
pipeline combines RGB-D capture of human hand–object motion, interaction-aware
retargeting, reinforcement learning, and visual object feedback:

```text
Human demonstration recorded with an Intel RealSense camera
    → synchronized 3D hand landmarks and tagged-pen poses
    → validated demonstration trajectory
    → REGRIND retargeting to the robot hand
    → reference-tracking reinforcement learning
    → hardware execution with measured object feedback
```

The integration builds on [REGRIND](https://www.yunhaifeng.com/REGRIND/) and
[Wuji-MJLab](https://github.com/wuji-technology/wuji-mjlab). The current work
focuses on demonstration processing; it does not claim a new retargeting
algorithm or demonstrated improvements in robot performance.

## Questions to investigate

- **Collection effort:** How much equipment, recording, cleanup, and manual
  tuning is required to obtain a useful demonstration?
- **Capture tolerance:** Which hand/object tracking errors prevent successful
  retargeting and downstream policy learning?
- **Learning efficiency:** Do interaction-preserving references improve task
  success or reduce training cost under a controlled comparison?
- **Transferability:** How much of the pipeline can be reused for a new motion
  or object?

## Completed so far

- Recorded and processed three human pen-manipulation demonstrations.
- Implemented offline ROS 2 `.db3` reading, depth-to-color registration, and
  MediaPipe hand landmark extraction with metric depth estimates.
- Integrated Wuji's custom printed-tag detector to estimate pen position and
  orientation at the same timestamps as the hand observations.
- Added capture-quality reports, background-depth rejection, limited gap
  filling, and audit masks that distinguish measurements from estimates.
- Implemented candidate export to REGRIND's demonstration format, including
  landmark ordering, quaternion conventions, and uniform time sampling.
- Generated a raw-versus-prepared 3D review video and added 14 automated checks
  covering geometry, quality reporting, preparation, and synthetic export.

See the [capture guide](scripts/capture/README.md) for setup, commands, results,
and links to the implementation.

## Current findings and limitations

Image overlays can look reasonable while reconstructed points incorrectly
sample background depth. Pen detection is also intermittent. With the current
checks and limited interpolation, the longest complete hand–pen interval is
approximately **0.83 seconds**. None of the recordings meets the prototype's
configurable two-second export threshold, so no real demonstration HDF5 has
been exported.

The wrist orientation is currently a palm-based approximation. World/table
alignment, robot-hand mapping, and pen task configuration still require
validation. Robot execution, learning efficiency, and generalization have not
yet been evaluated.

## Next steps

1. Diagnose missed pen tags and incorrect hand-depth samples; improve capture
   or re-record if needed.
2. Select a continuous demonstration containing the intended manipulation and
   validate hand–pen alignment against the original footage and 3D preview.
3. Establish wrist and world-frame conventions, export the demonstration, and
   adapt REGRIND's retargeter to the pen and target robot hand.
4. Inspect robot reference feasibility, then train a tracking policy using
   Wuji's pen environment as the initial integration route.
5. Evaluate in simulation and on hardware. Compare hand-only and
   interaction-aware retargeting from the same demonstration, holding the
   downstream training setup fixed.

Planned measurements include task success, pen position/direction error,
training steps and wall-clock cost, and human preparation time. Further trials
would test sensitivity to capture errors and changes in initial grasp or object
properties.
