import csv
from pathlib import Path

import cv2
import numpy as np

MARKER_SIZE = 0.0919

DEPTHS = [0.3, 0.5, 0.75, 1.0, 1.5]
ANGLES = [0, 15, 30, 45, 60, 75]
NOISE_LEVELS = [0, 0.5, 1, 2, 3]

rng = np.random.default_rng(42)

with np.load(
    "results/calibration_22mm/combined_20261231/camera_calibration.npz"
) as calibration:
    K = calibration["camera_matrix"]
    D = calibration["dist_coeffs"]

# Original approximate camera model
K_approx = np.array([
    [1058.27, 0, 960],
    [0, 1058.27, 540],
    [0, 0, 1]
], dtype=np.float64)

D_approx = np.zeros((5, 1))

half = MARKER_SIZE / 2

object_points = np.array([
    [-half, half, 0],
    [half, half, 0],
    [half, -half, 0],
    [-half, -half, 0]
], dtype=np.float64)


def rotation_error(R1, R2):
    relative = R1 @ R2.T
    cosine = (np.trace(relative) - 1) / 2

    return np.degrees(
        np.arccos(np.clip(cosine, -1, 1))
    )


def estimate_candidates(points, K, D):

    # Equivalent marker coordinate convention
    FRAME_FLIP = np.diag([1.0, -1.0, -1.0])

    # Reorder image correspondences for the new frame
    solver_points = np.ascontiguousarray(
        points.reshape(4, 2)[[3, 2, 1, 0]]
    )

    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            object_points,
            solver_points,
            K,
            D,
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )
    except cv2.error:
        return []

    candidates = []

    for rvec, tvec in zip(rvecs, tvecs):

        if not (
            np.isfinite(rvec).all()
            and np.isfinite(tvec).all()
        ):
            continue

        R_solver, _ = cv2.Rodrigues(rvec)

        # Convert back to the original marker frame
        R = R_solver @ FRAME_FLIP

        camera_points = (
            R @ object_points.T + tvec.reshape(3, 1)
        )

        if np.any(camera_points[2] <= 0):
            continue

        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, K, D
        )

        residuals = (
            solver_points - projected.reshape(-1, 2)
        )

        error = np.sqrt(
            np.mean(np.sum(residuals ** 2, axis=1))
        )

        candidates.append({
            "R": R,
            "t": tvec.flatten(),
            "reprojection_error": error
        })

    return sorted(
        candidates,
        key=lambda p: p["reprojection_error"]
    )


results = []

for depth in DEPTHS:
    for angle in ANGLES:

        # Front-facing marker in OpenCV camera coordinates
        R_front = np.diag([1.0, -1.0, -1.0])

        theta = np.radians(angle)

        R_yaw = np.array([
            [np.cos(theta), 0, np.sin(theta)],
            [0, 1, 0],
            [-np.sin(theta), 0, np.cos(theta)]
        ])

        R_true = R_yaw @ R_front
        rvec_true, _ = cv2.Rodrigues(R_true)

        tvec_true = np.array([
            [0.0], [0.0], [depth]
        ])

        projected, _ = cv2.projectPoints(
            object_points,
            rvec_true,
            tvec_true,
            K,
            D
        )

        for noise in NOISE_LEVELS:

            trials = 1 if noise == 0 else 30

            for trial in range(trials):

                points = projected + rng.normal(
                    0, noise, projected.shape
                )

                # Width-based depth baseline
                undistorted = cv2.undistortPoints(
                    points, K, D, P=K
                ).reshape(-1, 2)

                width_px = np.linalg.norm(
                    undistorted[1] - undistorted[0]
                )

                width_depth = (
                    K[0, 0] * MARKER_SIZE / width_px
                )

                approximate = estimate_candidates(
                    points, K_approx, D_approx
                )

                calibrated = estimate_candidates(
                    points, K, D
                )

                row = {
                    "depth_m": depth,
                    "yaw_deg": angle,
                    "noise_px": noise,
                    "trial": trial,
                    "width_error_cm": abs(
                        width_depth - depth
                    ) * 100,
                    "approx_depth_error_cm": np.nan,
                    "approx_rotation_error_deg": np.nan,
                    "pnp_depth_error_cm": np.nan,
                    "pnp_rotation_error_deg": np.nan,
                    "pnp_translation_error_cm": np.nan,
                    "candidate_count": len(calibrated),
                    "reprojection_gap_px": np.nan,
                    "candidate_separation_deg": np.nan,
                    "oracle_rotation_error_deg": np.nan
                }

                if approximate:
                    best = approximate[0]

                    row["approx_depth_error_cm"] = (
                        abs(best["t"][2] - depth) * 100
                    )

                    row["approx_rotation_error_deg"] = (
                        rotation_error(best["R"], R_true)
                    )

                if calibrated:
                    best = calibrated[0]

                    row["pnp_depth_error_cm"] = (
                        abs(best["t"][2] - depth) * 100
                    )

                    row["pnp_translation_error_cm"] = (
                        np.linalg.norm(
                            best["t"] - tvec_true.flatten()
                        ) * 100
                    )

                    row["pnp_rotation_error_deg"] = (
                        rotation_error(best["R"], R_true)
                    )

                    row["oracle_rotation_error_deg"] = min(
                        rotation_error(c["R"], R_true)
                        for c in calibrated
                    )

                    if len(calibrated) > 1:
                        second = calibrated[1]

                        row["reprojection_gap_px"] = (
                            second["reprojection_error"]
                            - best["reprojection_error"]
                        )

                        row["candidate_separation_deg"] = (
                            rotation_error(
                                best["R"], second["R"]
                            )
                        )

                results.append(row)


output_dir = Path("results/synthetic")
output_dir.mkdir(parents=True, exist_ok=True)

output_path = output_dir / "pose_benchmark_stable.csv"

with output_path.open("w", newline="") as file:
    writer = csv.DictWriter(
        file, fieldnames=results[0].keys()
    )
    writer.writeheader()
    writer.writerows(results)

print(f"Total trials: {len(results)}")
print(f"Results saved to: {output_path}")

print("\nResults by viewing angle:")

for angle in ANGLES:
    subset = [
        r for r in results if r["yaw_deg"] == angle
    ]

    print(
        f"Yaw {angle:2d}° | "
        f"Width MAE: "
        f"{np.nanmean([r['width_error_cm'] for r in subset]):.2f} cm | "
        f"PnP MAE: "
        f"{np.nanmean([r['pnp_depth_error_cm'] for r in subset]):.2f} cm | "
        f"Rotation MAE: "
        f"{np.nanmean([r['pnp_rotation_error_deg'] for r in subset]):.2f}°"
    )