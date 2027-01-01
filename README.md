# Monocular ArUco Pose Estimation: Accuracy and Reliability

An experimental computer vision system for estimating metric distance and 6-DoF pose from a single camera and a known-size fiducial. It evaluates when a simple image-width estimate fails, whether camera calibration improves depth accuracy, and when a planar pose estimate should be treated as uncertain.

**Python · OpenCV · NumPy · camera calibration · projective geometry · experimental evaluation**

## Results at a glance

| Evaluation | Width-based depth MAE | Approximate-intrinsics PnP | Calibrated PnP |
|---|---:|---:|---:|
| Synthetic — 3,630 trials | 58.92 cm | 2.21 cm | **1.10 cm** |
| Physical — 27 placements, 1,350 frames | 24.41 cm | 1.80 cm | **1.34 cm** |

In the physical experiment, calibrated PnP reduced mean absolute depth error by **94.5% relative to the width baseline**. Calibration also reduced average error relative to approximate-intrinsics PnP by 0.46 cm (1.80 to 1.34 cm), but performed better in only 17 of 27 placements. The mean between-placement standard deviation of calibrated depth was 1.49 cm; this small experiment does not establish the size of the calibration gain precisely. The reference distances and angles were measured manually, so these are results on this setup, not a metrology-grade accuracy specification.

![Synthetic benchmark: depth MAE on a logarithmic scale and rotation MAE](results/synthetic_summary/synthetic_pose_accuracy.png)

![Physical benchmark: depth errors across nominal viewing angles and overall](results/physical_summary/physical_depth_accuracy.png)

At a nominal 100 cm and 60° inclination, the width estimate averaged 200.45 cm while calibrated PnP averaged 98.10 cm. Rotation is a separate challenge: physical inclination MAE was 2.66° for calibrated PnP versus 2.41° for approximate-intrinsics PnP. Calibration improved depth in this experiment, **not every pose metric**.

## How it works

1. Detect the four ordered corners of ArUco ID 0 (DICT_4X4_50).
2. Compute the width baseline, using undistorted corners and the frontal approximation $Z=f_xL/w$.
3. Solve for marker-to-camera rotation and translation with IPPE_SQUARE, using known 3D marker corners, calibrated intrinsics and distortion.
4. Transform back from a numerically stable solver coordinate frame, reject invalid/behind-camera poses and rank valid candidates by RMS reprojection error. Fall back to iterative PnP if no valid IPPE pose is returned.
5. Flag orientation ambiguity when the two best candidates have a reprojection-error gap below 1 pixel and differ in rotation by at least 10°. A lone candidate is marked unverified.

The same pose-estimation function is used for the live demo, synthetic benchmark and physical benchmark. Camera-axis depth is $t_z$, not Euclidean camera-to-marker range. The reported physical inclination is an unsigned angle between the marker normal and optical axis, not a full 3D rotation error.

<img src="assets/live_pose_demo.webp" alt="Live ArUco detection with projected coordinate axes, width-based and PnP depth estimates, inclination, orientation status and reprojection error" width="460">

*Live calibrated pose estimation demonstration (displayed estimates, not an independently referenced benchmark measurement).*

## Experimental design

### Camera calibration

25 checkerboard views vary depth, image position and angle. The chosen calibration fits 20 views and uses five development-validation views. The board has 9 × 6 internal corners and a measured 22 mm square spacing. The printed ArUco marker has a measured black-square side of 91.9 mm; camera resolution is 1920 × 1080.

| Calibration run | Fit RMS (px) | Development-validation RMS (px) |
|---|---:|---:|
| Original 22 mm, classical corners | 0.824 | 1.463 |
| Replaced tilted views, classical corners | **0.685** | **0.550** |

The second dataset replaced poorly controlled tilt captures; two validation images also changed, so this comparison is not a controlled same-image test. The selected calibration and coverage plot are saved with the results.

### Synthetic benchmark

Five depths (0.30–1.50 m), six yaw angles (0–75°) and five corner-noise levels (0–3 px). There are 30 exact projections and 3,600 noisy projections using seed 42. Each estimator receives identical image corners. Ground-truth translation and rotation are known; the projection model uses the selected calibrated intrinsics.

Width-based MAE increases from 1.43 cm at 0° to 223.37 cm at 75°, while calibrated PnP stays between 0.98 and 1.33 cm across the tested yaw angles. Mean rotation error is 6.82° overall.

**Debugging finding:** the original direct IPPE implementation produced a mean rotation error of 137.74° even on its 29 valid noiseless cases. The equivalent coordinate-frame transformation and fallback recovered all 30 exact poses to numerical precision. The original and revised results remain in the repository.

### Physical benchmark

A fixed webcam observes the printed marker at nominal depths of 30, 50 and 100 cm, with nominal inclinations of 0°, 30° and 60°. Each of the nine conditions has three independent repositionings and 50 recording frames per placement. Estimates are withheld during capture to reduce adjustment toward the predicted answer.

All 1,350 attempted frames yielded a marker detection and calibrated pose in these conditions. Frames are correlated within each placement; 27 placements, not 1,350 independent setups, provide the physical evidence.

![Orientation ambiguity flag frequency and inclination error](results/physical_summary/physical_ambiguity.png)

The ambiguity heuristic flagged 231 physical frames and all 53 frames with inclination error greater than 10°. Those 53 frames came from only two placements: 50 from trial 21 and three from trial 3. In noisy simulation, the same heuristic caught 370 of 534 large full-rotation errors (above 10°), or 69.3%; simulated full-rotation error and physical inclination error are different metrics. Unflagged physical frames had mean inclination error 1.61°, versus 7.72° on flagged frames. This is selective reporting, not correction of the ambiguous pose; the heuristic was developed using simulation and needs broader validation.

For detailed protocols, numerical results, the solver investigation and limitations, see [Experimental notes](docs/EXPERIMENTS.md).

## Run locally

From the repository root, in a Python environment with webcam access:

```bash
python -m pip install -r requirements.txt
python -m pytest -q
```

**Live demo with the experimental camera and marker**

```bash
python detect_marker.py
```

Press Q or Escape to exit. The preview reports width-based depth, calibrated PnP translation, inclination, reprojection error and ambiguity status. Axes are drawn only for poses not flagged by the heuristic.

**For a different camera or print:** use your own calibration and measure the black-square width. Matching resolution alone does not establish that the supplied camera matrix is valid for a different camera.

```bash
python generate_marker.py
python capture_calibration.py
python calibrate_camera.py data/calibration/YOUR_SESSION --square-width-mm 22
python detect_marker.py --calibration runs/calibration/YOUR_SESSION/classic/camera_calibration.npz --marker-size-cm 9.19
```

Print the marker with a clean white margin. The [checkerboard PDF](assets/checkerboard_9x6_24mm.pdf) has nominal 24 mm squares: measure the actual print across five squares and divide by five, then supply that measured value instead of 22 mm if different. Use a rigid flat backing. Hold each requested view steady until automatic capture; no keyboard interaction is necessary between images. Keep the same camera resolution and optical settings after calibration.

**Replay the saved experiment without a webcam**

```bash
python evaluate_synthetic.py
python analyse_synthetic.py runs/synthetic/pose_benchmark.csv
python analyse_physical.py results/physical/*/physical_benchmark.csv
```

These commands write new outputs under `runs/` without changing the recorded data. For fresh physical measurements, use `python evaluate_physical.py` and follow [the protocol](docs/EXPERIMENTS.md#physical-setup). The approximate-intrinsics comparison is specific to the original camera; substitute a meaningful approximate model for any new setup before interpreting that comparison.

## Repository layout

| Path | Purpose |
|---|---|
| `pose_estimation.py` | Shared robust pose solver and geometry helpers |
| `detect_marker.py` | Live calibrated visualization |
| `capture_calibration.py`, `calibrate_camera.py` | Guided capture and calibration |
| `evaluate_*.py`, `analyse_*.py` | Reproducible benchmarks and summaries |
| `tests/` | Regression tests for known pose, geometric failure, fallback and ambiguity |
| `results/` | Recorded calibrations, coverage plots, benchmark CSVs and summaries |
| `legacy/` | Earlier implementations preserved for the experimental audit trail |

## Scope and limitations

- The results cover one webcam, one marker and controlled static indoor conditions. The physical references are manually measured; no independent full 6-DoF ground truth or deployment-grade validation is claimed.
- Synthetic tests isolate corner localization noise, not lighting, blur, occlusion, detector misses or actual lens/model mismatch.
- Near-frontal planar orientation is difficult to disambiguate. The flag is heuristic, not a calibrated probability or guarantee of correctness.
- All recorded marker corners have whole-pixel coordinates; subpixel corner refinement was disabled. A front-facing marker at 1 m spans approximately 99 pixels, so a one-pixel change in apparent width corresponds to roughly 1 cm of depth in the width-based model. PnP sensitivity depends on pose and corner geometry; subpixel refinement and a repeat of the physical benchmark are useful follow-up work.
- Raw checkerboard photographs are not distributed; archived calibration parameters and corner-coverage maps support replay of the benchmark, not independent recalibration from the original photos.
- Further work: rigid angle fixtures, independently measured full pose, held-out camera setups, motion/lighting/occlusion stress tests and timestamped end-to-end latency.

