# Monocular ArUco Pose Estimation: Accuracy and Reliability

An experimental computer vision system for estimating metric distance and 6-DoF pose from a single camera and a known-size fiducial. It evaluates when a simple image-width estimate fails, whether camera calibration improves depth accuracy, and when a planar pose estimate should be treated as uncertain.

**Python · OpenCV · NumPy · camera calibration · projective geometry · experimental evaluation**

## Results at a glance

| Evaluation | Width-based depth MAE | Approximate-intrinsics PnP | Calibrated PnP |
|---|---:|---:|---:|
| Synthetic — 3,630 trials (91.9 mm simulated marker) | 58.92 cm | 2.21 cm | **1.10 cm** |
| Physical — 27 placements, 1,350 frames (94 mm reanalysis) | 25.94 cm | **1.32 cm** | 1.45 cm |

In the reanalysed physical experiment, calibrated PnP reduced mean absolute depth error by **94.4% relative to the width baseline**. The marker was originally assumed to be 91.9 mm wide; remeasurement gave 94 mm. Metric estimates were scaled by 94/91.9 using the original observations and unchanged reference distances. Approximate-intrinsics PnP then had slightly lower average error (1.32 vs 1.45 cm), and calibrated PnP performed better in 10 of 27 placements. The original analysis favoured calibrated PnP (1.34 vs 1.80 cm), showing that the comparative result is sensitive to the marker measurement. The corrected mean between-placement standard deviation of calibrated depth was 1.53 cm. The main finding is the benefit of pose geometry over apparent width; these measurements do not establish a consistent advantage of calibration in this setup. The references were measured manually, so these are not metrology-grade accuracy specifications.

![Synthetic benchmark: depth MAE on a logarithmic scale and rotation MAE](results/synthetic_summary/synthetic_pose_accuracy.png)

![Physical benchmark: depth errors across nominal viewing angles and overall](results/physical_summary_94mm/physical_depth_accuracy.png)

At a nominal 100 cm and 60° inclination, the corrected width estimate averaged 205.04 cm while calibrated PnP averaged 100.34 cm. Physical inclination MAE was unchanged by the scale correction: 2.66° for calibrated PnP versus 2.41° for approximate-intrinsics PnP.

## How it works

1. Detect the four ordered corners of ArUco ID 0 (DICT_4X4_50).
2. Compute the width baseline, using undistorted corners and the frontal approximation $Z=f_xL/w$.
3. Solve for marker-to-camera rotation and translation with IPPE_SQUARE, using known 3D marker corners, calibrated intrinsics and distortion.
4. Transform back from a numerically stable solver coordinate frame, reject invalid/behind-camera poses and rank valid candidates by RMS reprojection error. Fall back to iterative PnP if no valid IPPE pose is returned.
5. Flag orientation ambiguity when the two best candidates have a reprojection-error gap below 1 pixel and differ in rotation by at least 10°. A lone candidate is marked unverified.

The same pose-estimation function is used for the live demo, synthetic benchmark and physical benchmark. Camera-axis depth is $t_z$, not Euclidean camera-to-marker range. The reported physical inclination is an unsigned angle between the marker normal and optical axis, not a full 3D rotation error.

<img src="assets/live_pose_demo.webp" alt="Live ArUco detection with projected coordinate axes, width-based and PnP depth estimates, inclination, orientation status and reprojection error" width="460">

*Live calibrated pose estimation demonstration, recorded before the marker-size correction (displayed estimates, not an independently referenced benchmark measurement).*

## Experimental design

### Camera calibration

25 checkerboard views vary depth, image position and angle. The chosen calibration fits 20 views and uses five development-validation views. The board has 9 × 6 internal corners. The original calibration used 22 mm square spacing; remeasurement gave 22.5 mm (overall checkerboard 22.6 × 15.8 cm). Uniform scaling of planar object points changes the calibration translations, not the pixel-domain intrinsics or distortion in the ideal model. The stored calibration remains the original fit; no recalibration is claimed. Camera resolution is 1920 × 1080.

| Calibration run | Fit RMS (px) | Development-validation RMS (px) |
|---|---:|---:|
| Original 22 mm, classical corners | 0.824 | 1.463 |
| Replaced tilted views, classical corners | **0.685** | **0.550** |

The second dataset replaced poorly controlled tilt captures; two validation images also changed, so this comparison is not a controlled same-image test. The selected calibration and coverage plot are saved with the results.

### Synthetic benchmark

Five depths (0.30–1.50 m), six yaw angles (0–75°) and five corner-noise levels (0–3 px). The simulated marker side is fixed at 91.9 mm for historical reproducibility. There are 30 exact projections and 3,600 noisy projections using seed 42. Each estimator receives identical image corners. Ground-truth translation and rotation are known; the projection model uses the selected calibrated intrinsics.

Width-based MAE increases from 1.43 cm at 0° to 223.37 cm at 75°, while calibrated PnP stays between 0.98 and 1.33 cm across the tested yaw angles. Mean rotation error is 6.82° overall.

**Debugging finding:** the original direct IPPE implementation produced a mean rotation error of 137.74° even on its 29 valid noiseless cases. The equivalent coordinate-frame transformation and fallback recovered all 30 exact poses to numerical precision. The original and revised results remain in the repository.

### Physical benchmark

A fixed webcam observes the printed marker at nominal depths of 30, 50 and 100 cm, with nominal inclinations of 0°, 30° and 60°. Each of the nine conditions has three independent repositionings and 50 recording frames per placement. Estimates are withheld during capture to reduce adjustment toward the predicted answer.

The 94 mm physical analysis is a post-hoc metric rescaling of the 91.9 mm recordings, not a new capture. The nominal reference depths were measured with the same metal tape used for remeasurement and are unchanged. The [original summary](results/physical_summary/summary.json) and [corrected summary](results/physical_summary_94mm/summary.json) are both preserved. All 1,350 attempted frames yielded a marker detection and calibrated pose in these conditions. Frames are correlated within each placement; 27 placements, not 1,350 independent setups, provide the physical evidence.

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
python calibrate_camera.py data/calibration/YOUR_SESSION --square-width-mm 22.5
python detect_marker.py --calibration runs/calibration/YOUR_SESSION/classic/camera_calibration.npz --marker-size-cm 9.4
```

Print the marker with a clean white margin. The [checkerboard PDF](assets/checkerboard_9x6_24mm.pdf) has nominal 24 mm squares: measure the actual print across five squares and divide by five, then supply that measured value instead of 22.5 mm if different. Use a rigid flat backing. Hold each requested view steady until automatic capture; no keyboard interaction is necessary between images. Keep the same camera resolution and optical settings after calibration.

**Replay the saved experiment without a webcam**

```bash
python evaluate_synthetic.py
python analyse_synthetic.py runs/synthetic/pose_benchmark.csv
python analyse_physical.py results/physical/*/physical_benchmark.csv --recorded-marker-size-cm 9.19 --corrected-marker-size-cm 9.4
```

These commands write new outputs under `runs/` without changing the recorded data. Omit the two marker-size flags to replay the original 91.9 mm physical analysis, or when analysing fresh measurements already recorded with the correct size. For fresh physical measurements, use `python evaluate_physical.py` and follow [the protocol](docs/EXPERIMENTS.md#physical-setup). The approximate-intrinsics comparison is specific to the original camera; substitute a meaningful approximate model for any new setup before interpreting that comparison.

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
- All recorded marker corners have whole-pixel coordinates; subpixel corner refinement was disabled. A front-facing marker at 1 m spans approximately 102 pixels, so a one-pixel change in apparent width corresponds to roughly 1 cm of depth in the width-based model. PnP sensitivity depends on pose and corner geometry; subpixel refinement and a repeat of the physical benchmark are useful follow-up work.
- Raw checkerboard photographs are not distributed; archived calibration parameters and corner-coverage maps support replay of the benchmark, not independent recalibration from the original photos.
- Further work: rigid angle fixtures, independently measured full pose, held-out camera setups, motion/lighting/occlusion stress tests and timestamped end-to-end latency.

