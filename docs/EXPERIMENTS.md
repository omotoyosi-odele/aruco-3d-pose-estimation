# Experimental notes

## Calibration investigation

The original camera model assumed focal lengths of 1058.27 px, principal point (960, 540) and zero lens distortion. A full checkerboard calibration estimates focal lengths, principal point and five distortion coefficients. The selected model has approximately fx=1081.05, fy=1080.98, cx=969.14, cy=527.27; the full-precision values are in the NPZ file.

| Run | Fit views | Validation views | Fit RMS (px) | Validation RMS (px) |
|---|---:|---:|---:|---:|
| Original measured overall rectangle (22.30 × 22.14 mm spacing) | 20 | 5 | 0.8358 | 1.4516 |
| SB corner detector, original rectangle | 19 | 4 | 0.8525 | 0.6956 |
| Experiment A: original photographs, 22 mm square spacing | 20 | 5 | 0.8242 | 1.4633 |
| Experiment B: replaced 11 tilted views, 22 mm spacing | 20 | 5 | 0.6849 | 0.5501 |

The SB detector missed images 001 and 023. Image 023 had the largest classical validation error (~2.96 px), so the smaller SB validation RMS cannot be interpreted as an apples-to-apples improvement. Experiment B followed a recapture with the paper held flatter; the exact sequence of tilt poses was uncertain. The 20th combined image (~2.20 px fit error) was retained. Validation IDs 004, 008, 013, 017 and 023 served as a development set; 017 and 023 were replaced in Experiment B. They are not an untouched test set. On the three unchanged validation views, RMS decreased from approximately 0.626 to 0.593 px.

![Selected calibration corner coverage](../results/calibration_22mm/combined_20261231/coverage.png)

Blue dots denote calibration-fit corners; green dots represent validation corners. Coverage across position, distance and angle is important for separating intrinsic and distortion parameters. Reprojection RMS measures image-plane consistency, not direct physical depth accuracy.

## Synthetic protocol and solver investigation

- Depths: 0.30, 0.50, 0.75, 1.00, 1.50 m.
- Yaw: 0°, 15°, 30°, 45°, 60°, 75°; centered marker, no positional offsets.
- Gaussian independent corner perturbations: standard deviation 0, 0.5, 1, 2, 3 pixels per coordinate.
- One exact projection and 30 trials at each nonzero noise level per depth-angle pair: 5 × 6 × (1 + 4 × 30) = 3,630 trials.
- All methods use the same projected corners. The width baseline undistorts using calibrated parameters; approximate PnP assumes ideal pinhole intrinsics. Calibrated PnP uses the same camera model that generated the observations. This deliberately isolates projection geometry and noise under a matched model, not calibration generalization.

For rotation error, use the geodesic angle of the relative rotation matrix (trace formula, clipped to [-1,1]); for depth error use the absolute error in optical-axis z. Translation error is the norm of the 3D translation difference.

| Yaw | Width depth MAE (cm) | Calibrated PnP depth MAE (cm) | Calibrated rotation MAE (°) |
|---:|---:|---:|---:|
| 0 | 1.43 | 1.33 | 10.66 |
| 15 | 3.23 | 0.98 | 7.65 |
| 30 | 12.27 | 1.08 | 6.76 |
| 45 | 33.07 | 1.13 | 4.69 |
| 60 | 80.17 | 1.05 | 5.30 |
| 75 | 223.37 | 1.06 | 5.89 |

### Why a frame change was needed

The marker axes use x right, y up, and z normal to the marker. Camera axes use x right, y down and z forward. The synthetic frontal rotation is diag(1, −1, −1); multiplying by the tested yaw rotation yields rotations with angle π. The initial direct IPPE implementation in the original OpenCV 5.0.0 environment returned incorrect solutions even for exact projections, consistent with a numerical issue around π rotations.

The revised solver uses a proper 180° rotation F = diag(1, −1, −1) of the marker frame. Because the square is symmetric, its coordinates remain the same set but corner correspondence changes from [0,1,2,3] to [3,2,1,0]. Solve with this ordering and restore the original rotation as R = R_solver F. Translation is unchanged. Compute reprojection RMS with the solver-frame correspondences, reject nonfinite and negative-depth candidates, and select the lowest reprojection error without using ground truth. When IPPE has no valid candidate, retry using iterative PnP. The frame change does not remove geometric ambiguity.

| Archived implementation | Exact poses returned (of 30) | Mean rotation error on returned exact poses |
|---|---:|---:|
| Original direct IPPE | 29 | 137.74° |
| Stabilized frame | 29 | approximately 0° |
| Stabilized frame + iterative fallback | 30 | approximately 0° |

The final recorded run's maximum exact rotation error was 1.21e-6 degrees and maximum translation error 1.49e-7 cm. These are numerical regression checks under exact model assumptions, not real-world accuracy. The original CSV contains all 3,630 attempted trials including the failed pose. The final historical single-candidate exact case was at 0.30 m / 45°; later OpenCV versions can return a second candidate there.

### Planar ambiguity

For noisy simulation, the alternate candidate had lower ground-truth rotation error on 325 of 3,600 trials. An oracle choosing the best rotation against known truth has MAE 3.75° over all trials, versus 6.82° for deployed selection. The oracle is only a diagnostic: truth is unavailable in the live system.

The heuristic flags two competing candidates if their reprojection gap is below 1 px and angular separation is at least 10°. On the noisy simulation it flagged 859/3,600 frames and 370/534 rotation errors above 10°; unflagged rotation MAE was 3.65°. Thresholds were assessed on the same simulation used to develop them and should not be interpreted as an independently tuned confidence model.

## Physical setup

Equipment: fixed camera, printed ID 0 marker, ruler or tape measure and a [printed angle guide](../assets/yaw_angle_guide.pdf). Measured marker black-square side: 9.19 cm. The experiment used a static indoor setup and nominal manually measured references.

1. Keep the camera fixed and use the same 1920×1080 resolution and optical configuration as calibration.
2. Attach the marker to a flat rigid backing. Mark the center of the black square. Use the center as the yaw pivot.
3. Measure nominal depth (30, 50, 100 cm) along the camera's viewing direction to the marker center. Keep the marker centered and upright. Set yaw relative to the front-facing position using the angle guide (0, 30, 60 degrees).
4. At each depth-angle combination remove and reposition the marker for each of the three placements. Press Space to arm a 12-second countdown, move into position, and hold still while the script records 50 attempted frames. Estimates are not shown during recording. Q quits; use the printed trial number to resume. If a trial was partially recorded, do not include both its partial and replacement records in analysis.
5. Do not vary lighting or occlusion deliberately in this baseline protocol; those are separate future experiments. Nominal angle is treated as inclination, but unintended pitch/roll and center offsets may influence observed errors.
6. For a fresh session, run:

```bash
python evaluate_physical.py --calibration YOUR_CALIBRATION.npz --marker-size-cm 9.19
python analyse_physical.py runs/physical/*/physical_benchmark.csv
```

Use only one complete trial's records per trial number. The analyzer checks all 27 placements and exactly 50 attempted frames per placement. The measurement logger records camera and detection failures rather than silently dropping them. Error means use valid estimates only; counts report coverage separately. The two recorded historical sessions together form the complete benchmark, with trial 1 in the first and trials 2–27 in the second.

### Physical result details

| Method | Depth MAE (cm) | Mean signed depth error (cm) | Inclination MAE (°) |
|---|---:|---:|---:|
| Width | 24.413 | +23.826 | — |
| Approximate PnP | 1.797 | −1.397 | 2.407 |
| Calibrated PnP | 1.339 | −0.156 | 2.659 |

The mean sample standard deviation of depth within a placement was 0.076 cm, versus 1.494 cm across the three placement means in each condition. These measure repeatability, not absolute accuracy; some successive frames have identical detected corners. The corresponding inclination values were 0.674° and 1.262°.

Of 1,350 valid frames, 231 were flagged ambiguous, all at nominal 0°; 53 of them exceeded 10° inclination error, and 178 did not. No unflagged frame exceeded 10° in this small test. This result is encouraging but does not establish a universal detection rate.

Median recorded detection time was 7.17 ms and calibrated pose-solver time 0.056 ms. Their sum per frame had a median of 7.23 ms and a 95th percentile of 9.20 ms. This excludes camera acquisition, display, approximate solver, CSV writes and other overhead; it is not an end-to-end real-time guarantee.

## Reproducibility and scope

The archived CSVs and NPZs are the original evidence. The synthetic replay uses seed 42 and the original sampling order. Physical analysis reuses the original CSVs, including corner observations. The original calibration images are intentionally excluded, since they contain private surroundings; the original calibration cannot be independently recomputed from this archive alone.

Regenerate new summaries under runs/ to avoid overwriting recorded artifacts. The archived legacy scripts have historical paths and constants and are retained for traceability, not recommended as current entry points. The final implementation was checked using an exact-pose regression grid and targeted candidate/fallback/ambiguity tests. A numerical replay on a newer OpenCV build reproduces the published depth and rotation means to displayed precision; candidate counts and candidate-specific diagnostic values can differ between versions.

The physical test covers a manually controlled setup, not automotive operating conditions. Road perception would require a much wider validation matrix, precisely referenced poses, varied cameras, illumination, blur, occlusion, motion, and independent held-out evaluation.

### Consolidation verification

The original observations were recorded using OpenCV 5.0.0. The consolidated repository passed 35 automated tests using Python 3.12.16, OpenCV 5.1.0, NumPy 2.3.5 and pytest 9.2.0. All 3,630 synthetic trials reran; all reported depth and rotation means matched the recorded figures to displayed precision. One candidate count changed, as did its candidate-specific diagnostics. The physical analysis reproduced the recorded summary exactly; no physical captures were rerun during consolidation. The original result files were checked byte-for-byte against the supplied snapshot. The webcam display, fresh calibration capture and new physical recording require local hardware verification.
