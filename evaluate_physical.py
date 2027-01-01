"""Guided physical ArUco benchmark. Run from the project root.

The nominal references are measured by the operator, not inferred from PnP.
All attempted recording frames are logged, including camera and detection failures.
"""
import argparse
import csv
from datetime import datetime
import itertools
import json
from pathlib import Path
from time import perf_counter, monotonic

import cv2
import numpy as np

from pose_estimation import (
    MARKER_SIZE_M as DEFAULT_MARKER_SIZE_M,
    estimate_pose_candidates,
    orientation_status,
    rotation_distance_degrees,
)

CALIBRATION = Path(
    "results/calibration_22mm/combined_20261231/camera_calibration.npz"
)
MARKER_ID = 0
MARKER_SIZE_M = DEFAULT_MARKER_SIZE_M
FRAMES_PER_TRIAL = 50
TRIALS = list(itertools.product((30, 50, 100), (0, 30, 60), (1, 2, 3)))
K_APPROX = np.array(
    [[1058.27, 0, 960], [0, 1058.27, 540], [0, 0, 1]],
    dtype=np.float64,
)
D_APPROX = np.zeros((5, 1), dtype=np.float64)
H = MARKER_SIZE_M / 2
OBJECT_POINTS = np.array(
    [[-H, H, 0], [H, H, 0], [H, -H, 0], [-H, -H, 0]],
    dtype=np.float64,
)
FIELDS = [
    "session", "trial", "reference_depth_cm", "reference_inclination_deg",
    "repeat", "frame", "elapsed_s", "camera_ok", "marker_detected", "marker_size_cm",
    "corners_json", "width_depth_cm", "approx_depth_cm",
    "approx_inclination_deg", "pnp_x_cm", "pnp_y_cm", "pnp_depth_cm",
    "pnp_inclination_deg", "pnp_method", "candidate_count",
    "reprojection_error_px", "reprojection_gap_px",
    "candidate_separation_deg", "orientation_status",
    "detection_ms", "calibrated_solver_ms",
]


def inclination(R):
    """Unsigned marker-plane inclination from the optical axis."""
    return float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0, 1))))


def measure_frame(frame, K, D, detector):
    """Estimate all methods on exactly the same detected corners."""
    start = perf_counter()
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    corners, ids, _ = detector.detectMarkers(gray)
    result = {
        "marker_detected": 0,
        "orientation_status": "NO_MARKER",
        "detection_ms": 1000 * (perf_counter() - start),
    }
    if ids is None:
        return result

    matches = np.flatnonzero(ids.reshape(-1) == MARKER_ID)
    if matches.size == 0:
        return result

    points = np.asarray(corners[int(matches[0])], dtype=np.float64).reshape(4, 2)
    result["marker_detected"] = 1
    result["corners_json"] = json.dumps(points.tolist())

    # Use the same calibrated, undistorted width baseline as the synthetic test.
    undistorted = cv2.undistortPoints(points, K, D, P=K).reshape(-1, 2)
    apparent_width = np.linalg.norm(undistorted[1] - undistorted[0])
    if apparent_width > 1e-9:
        result["width_depth_cm"] = float(K[0, 0] * MARKER_SIZE_M / apparent_width * 100)

    approximate = estimate_pose_candidates(points, K_APPROX, D_APPROX, OBJECT_POINTS)
    if approximate:
        result["approx_depth_cm"] = float(approximate[0]["t"][2] * 100)
        result["approx_inclination_deg"] = inclination(approximate[0]["R"])

    start = perf_counter()
    calibrated = estimate_pose_candidates(points, K, D, OBJECT_POINTS)
    result["calibrated_solver_ms"] = 1000 * (perf_counter() - start)
    result["candidate_count"] = len(calibrated)
    result["orientation_status"] = orientation_status(calibrated)
    if calibrated:
        best = calibrated[0]
        xyz = best["t"] * 100
        result.update(
            pnp_x_cm=float(xyz[0]),
            pnp_y_cm=float(xyz[1]),
            pnp_depth_cm=float(xyz[2]),
            pnp_inclination_deg=inclination(best["R"]),
            pnp_method=best["method"],
            reprojection_error_px=float(best["reprojection_error"]),
        )
        if len(calibrated) >= 2:
            other = calibrated[1]
            result["reprojection_gap_px"] = float(
                other["reprojection_error"] - best["reprojection_error"]
            )
            result["candidate_separation_deg"] = float(
                rotation_distance_degrees(best["R"], other["R"])
            )
    return result


def show(frame, title, lines, color):
    """Only instructions, not numerical pose estimates, are shown."""
    preview = frame.copy()
    width = preview.shape[1]
    cv2.rectangle(preview, (0, 0), (width, 145), (0, 0, 0), -1)
    for index, line in enumerate(lines):
        cv2.putText(
            preview, line, (15, 32 + 35 * index),
            cv2.FONT_HERSHEY_SIMPLEX, 0.82,
            color if index == 2 else (255, 255, 255), 2,
        )
    # Smaller display window; estimation still uses full-resolution frames.
    if width > 1100:
        preview = cv2.resize(
            preview, (1100, int(preview.shape[0] * 1100 / width))
        )
    cv2.imshow(title, preview)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-trial", type=int, default=1,
                        help="First trial, 1-27. Start a NEW CSV session.")
    parser.add_argument("--end-trial", type=int, default=27,
                        help="Last trial, inclusive.")
    parser.add_argument("--countdown", type=float, default=12.0,
                        help="Seconds between pressing Space and recording.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--calibration", type=Path, default=CALIBRATION)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/physical"))
    parser.add_argument("--marker-size-cm", type=float, default=DEFAULT_MARKER_SIZE_M * 100)
    args = parser.parse_args()
    if not np.isfinite(args.marker_size_cm) or args.marker_size_cm <= 0:
        parser.error("Marker side must be positive and finite")
    global MARKER_SIZE_M, OBJECT_POINTS
    MARKER_SIZE_M = args.marker_size_cm / 100
    from pose_estimation import marker_object_points
    OBJECT_POINTS = marker_object_points(MARKER_SIZE_M)
    if not 1 <= args.start_trial <= args.end_trial <= len(TRIALS):
        parser.error("Trial numbers must be between 1 and 27 in ascending order")
    if args.countdown < 1:
        parser.error("Countdown must be at least one second")

    with np.load(args.calibration) as config:
        K = config["camera_matrix"]
        D = config["dist_coeffs"]
        expected = tuple(int(v) for v in config["image_size"])
    dic = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    detector = cv2.aruco.ArucoDetector(dic, cv2.aruco.DetectorParameters())
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open webcam")

    session = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out = args.output_dir / session / "physical_benchmark.csv"
    out.parent.mkdir(parents=True, exist_ok=False)
    print(f"Output: {out}", flush=True)
    title = "ArUco physical benchmark"
    trial_number = args.start_trial
    completed = 0
    last_frame = np.zeros((expected[1], expected[0], 3), dtype=np.uint8)

    try:
        with out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            f.flush()

            while trial_number <= args.end_trial:
                depth, yaw, repeat = TRIALS[trial_number - 1]
                label = f"Trial {trial_number}/{len(TRIALS)} | {depth} cm | {yaw} deg | Placement {repeat}/3"
                print(label, flush=True)
                armed_at = None
                recording_at = None
                frame_count = 0

                while frame_count < FRAMES_PER_TRIAL:
                    ok, frame = cap.read()
                    now = monotonic()
                    if ok:
                        actual = (frame.shape[1], frame.shape[0])
                        if actual != expected:
                            raise RuntimeError(
                                f"Expected resolution {expected}, received {actual}"
                            )
                        last_frame = frame

                    if armed_at is None:
                        status = "Press SPACE to arm countdown"
                        color = (0, 255, 255)

                    elif now - armed_at < args.countdown:
                        status = f"Position marker: {args.countdown - (now - armed_at):.1f}s"
                        color = (0, 255, 255)

                    else:
                        if recording_at is None:
                            recording_at = now
                        frame_count += 1
                        row = {
                            "session": session, "trial": trial_number,
                            "reference_depth_cm": depth,
                            "reference_inclination_deg": yaw,
                            "marker_size_cm": args.marker_size_cm,
                            "repeat": repeat, "frame": frame_count,
                            "elapsed_s": round(now - recording_at, 6),
                            "camera_ok": int(ok),
                            "marker_detected": 0,
                            "orientation_status": "FRAME_ERROR",
                        }
                        if ok:
                            row.update(measure_frame(frame, K, D, detector))
                        writer.writerow(row)
                        f.flush()
                        status = f"RECORDING {frame_count}/{FRAMES_PER_TRIAL} - hold still"
                        color = (0, 255, 0)

                    show(last_frame, title, [
                        label,
                        "Centre over measured pivot; board upright",
                        status,
                        "Q: quit | SPACE: arm/restart countdown before recording",
                    ], color)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        print(f"Stopped on trial {trial_number}.", flush=True)
                        print(f"Resume from trial {trial_number} in a new session.", flush=True)
                        return
                    if key == ord(" ") and recording_at is None:
                        armed_at = monotonic()

                completed += 1
                print(f"Completed trial {trial_number}: {frame_count} attempted frames", flush=True)
                trial_number += 1

        print(f"Completed {completed} trial(s).", flush=True)
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print(f"Saved to {out}", flush=True)


if __name__ == "__main__":
    main()
