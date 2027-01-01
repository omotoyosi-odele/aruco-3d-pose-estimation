import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

CHECKERBOARD = (9, 6)

# Actual measured checkerboard dimensions
SQUARE_WIDTH_M = 0.0225
SQUARE_HEIGHT_M = 0.0225

# Reserve diverse views for validation
VALIDATION_IDS = {4, 8, 13, 17, 23}

parser = argparse.ArgumentParser()
parser.add_argument("image_dir", type=Path)
parser.add_argument("--square-width-mm", type=float, default=22.5)
parser.add_argument("--square-height-mm", type=float, default=None)
parser.add_argument("--detector", choices=["classic", "sb"], default="classic")
parser.add_argument("--output", type=Path)
args = parser.parse_args()
SQUARE_WIDTH_M = args.square_width_mm / 1000
SQUARE_HEIGHT_M = (args.square_height_mm if args.square_height_mm is not None
                   else args.square_width_mm) / 1000
if min(SQUARE_WIDTH_M, SQUARE_HEIGHT_M) <= 0:
    parser.error("Square dimensions must be positive")

# Generate known 3D coordinates of checkerboard corners
object_points = np.zeros((54, 3), dtype=np.float32)

object_points[:, :2] = (
    np.mgrid[0:9, 0:6].T.reshape(-1, 2)
)

object_points[:, 0] *= SQUARE_WIDTH_M
object_points[:, 1] *= SQUARE_HEIGHT_M

train_views = []
val_views = []
image_size = None

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)

# Detect and refine corners in every saved image
for path in sorted(args.image_dir.glob("image_*.png")):

    image = cv2.imread(str(path))

    if image is None:
        print(f"Could not read: {path.name}")
        continue

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    size = gray.shape[::-1]

    if image_size is None:
        image_size = size
    elif size != image_size:
        raise ValueError("Images have inconsistent resolutions")

    if args.detector == "sb":
        found, corners = cv2.findChessboardCornersSB(gray, CHECKERBOARD)
    else:
        found, corners = cv2.findChessboardCorners(gray, CHECKERBOARD)

    if not found:
        print(f"Detection failed: {path.name}")
        continue

    if args.detector == "classic":
        corners = cv2.cornerSubPix(
            gray, corners, (11, 11), (-1, -1), criteria
        )

    image_id = int(path.stem.split("_")[-1])

    if image_id in VALIDATION_IDS:
        val_views.append((path.name, corners))
    else:
        train_views.append((path.name, corners))

print(f"Calibration views: {len(train_views)}")
print(f"Validation views: {len(val_views)}")
print(f"Image resolution: {image_size}")

if len(train_views) < 15 or len(val_views) < 3:
    raise RuntimeError("Insufficient usable calibration views")

# Estimate camera intrinsics and distortion
rms, camera_matrix, dist_coeffs, rvecs, tvecs = (
    cv2.calibrateCamera(
        [object_points.copy() for _ in train_views],
        [corners for _, corners in train_views],
        image_size,
        None,
        None
    )
)

print("\nCamera matrix:")
print(camera_matrix)

print("\nDistortion coefficients:")
print(dist_coeffs.flatten())

print(f"\nCalibration RMS error: {rms:.4f} pixels")


def reprojection_error(corners, rvec, tvec):
    projected, _ = cv2.projectPoints(
        object_points,
        rvec,
        tvec,
        camera_matrix,
        dist_coeffs
    )

    residuals = (
        corners.reshape(-1, 2)
        - projected.reshape(-1, 2)
    )

    return np.sqrt(
        np.mean(np.sum(residuals ** 2, axis=1))
    )


error_rows = []
print("\nCalibration per-image errors:")

for (name, corners), rvec, tvec in zip(
    train_views, rvecs, tvecs
):
    error = reprojection_error(corners, rvec, tvec)
    error_rows.append((name, "fit", error))
    print(f"{name}: {error:.4f} px")


# Evaluate held-out checkerboard images
print("\nValidation per-image errors:")

validation_errors = []

for name, corners in val_views:

    success, rvec, tvec = cv2.solvePnP(
        object_points,
        corners,
        camera_matrix,
        dist_coeffs
    )

    if success:
        error = reprojection_error(corners, rvec, tvec)
        validation_errors.append(error)
        error_rows.append((name, "validation", error))
        print(f"{name}: {error:.4f} px")

    else:
        print(f"{name}: pose estimation failed")

if not validation_errors:
    raise RuntimeError("No valid validation poses")

validation_rms = np.sqrt(
    np.mean(np.square(validation_errors))
)

print(f"\nValidation RMS: {validation_rms:.4f} px")

# Save calibration parameters
output_dir = args.output or (Path("runs/calibration") / args.image_dir.name / args.detector)
output_dir.mkdir(parents=True, exist_ok=True)

np.savez(
    output_dir / "camera_calibration.npz",
    camera_matrix=camera_matrix,
    dist_coeffs=dist_coeffs,
    image_size=image_size,
    calibration_rms=rms,
    validation_rms=validation_rms,
    square_width_m=SQUARE_WIDTH_M, square_height_m=SQUARE_HEIGHT_M,
    detector=args.detector, fit_views=len(train_views), validation_views=len(validation_errors)
)

# Visualize checkerboard corner coverage
width, height = image_size

coverage = np.full((height, width, 3), 255, dtype=np.uint8)

for _, corners in train_views:
    for corner in corners.reshape(-1, 2):
        cv2.circle(
            coverage,
            tuple(np.round(corner).astype(int)),
            4, (200, 90, 40), -1
        )

for _, corners in val_views:
    for corner in corners.reshape(-1, 2):
        cv2.circle(
            coverage,
            tuple(np.round(corner).astype(int)),
            4, (40, 140, 40), -1
        )

cv2.imwrite(str(output_dir / "coverage.png"), coverage)

print(f"\nResults saved to: {output_dir}")
with (output_dir / "per_image_errors.csv").open("w", newline="") as f:
    writer = csv.writer(f)
    writer.writerow(["image", "split", "rms_px"])
    writer.writerows(error_rows)
