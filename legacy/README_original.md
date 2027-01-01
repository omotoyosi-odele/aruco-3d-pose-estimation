# Real-Time ArUco Distance and 3D Pose Estimation

An independent computer vision experiment exploring monocular robot perception with a webcam and a known-size fiducial marker. The application compares a pinhole-model depth estimate with a Perspective-n-Point (PnP) pose estimate and visualizes both in real time.

## Methodology

1. Generate a 600 × 600 pixel ArUco marker (ID 0, DICT_4X4_50).
2. Capture webcam frames, detect markers and extract their corner coordinates.
3. Estimate depth from the apparent top-edge width using `Z = fW / w`, where `f` is focal length in pixels, `W` is physical marker width and `w` is apparent width in pixels.
4. Estimate rotation and translation using the four known 3D marker corners and OpenCV's `SOLVEPNP_IPPE_SQUARE` solver.
5. Convert the rotation vector to a rotation matrix using Rodrigues' formula, calculate marker-plane inclination relative to the optical axis, and overlay 3D axes and live measurements.

## Experimental configuration

| Parameter | Value |
|---|---|
| Physical marker width | 6.35 cm |
| Approximate focal length | 1058.27 px |
| Assumed image resolution | 1920 × 1080 |
| Assumed principal point | (960, 540) px |
| Lens distortion | Assumed zero |

The focal length was estimated experimentally using a known marker width and distance. These intrinsics are specific to the initial webcam setup, not a full camera calibration.

## Run locally

```bash
python -m pip install -r requirements.txt
python generate_marker.py
python detect_marker.py
```

Print the generated `marker_0.png` with a white margin and a measured black-square width of 6.35 cm. Allow webcam access. Press `q` to exit the live window. Verify the reported camera resolution and adjust the intrinsic matrix and focal length for your own camera before interpreting measurements.

The display shows apparent marker width, width-based depth in centimetres, PnP translation (X, Y, Z) in metres, marker inclination in degrees and projected coordinate axes. Pose is calculated for the first detected marker only.

## Limitations and next steps

- The width-based estimate assumes a near-front-facing marker; rotation can cause foreshortening and bias.
- PnP accounts for marker orientation but depends on accurate intrinsics and corner detection. Z is optical-axis depth, not Euclidean range.
- The current implementation assumes zero lens distortion and a fixed principal point.
- Full checkerboard calibration, reprojection-error analysis, and systematic comparisons against measured distances and angles are planned. No formal accuracy benchmark is claimed yet.

## Project status

Working experimental prototype under development. Built with Python, OpenCV and NumPy.
