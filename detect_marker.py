"""Live calibrated ArUco pose demo with ambiguity-aware orientation."""
import argparse

import cv2
import numpy as np

from pose_estimation import (
    DEFAULT_CALIBRATION, MARKER_SIZE_M, estimate_pose_candidates,
    inclination_degrees, load_calibration, marker_object_points,
    orientation_status, width_depth_m,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", default=DEFAULT_CALIBRATION)
    parser.add_argument("--marker-size-cm", type=float, default=MARKER_SIZE_M * 100)
    parser.add_argument("--camera", type=int, default=0)
    args = parser.parse_args()
    K, D, expected = load_calibration(args.calibration)
    size = args.marker_size_cm / 100
    object_points = marker_object_points(size)
    detector = cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
        cv2.aruco.DetectorParameters(),
    )
    cap = cv2.VideoCapture(args.camera)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open camera")
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Could not read camera frame")
            h, w = frame.shape[:2]
            if (w, h) != expected:
                raise RuntimeError(f"Calibration expects {expected}, camera returned {(w,h)}")
            corners, ids, _ = detector.detectMarkers(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
            lines = ["Show marker ID 0 | Q or Esc to quit"]
            color = (255, 255, 255)
            if ids is not None:
                cv2.aruco.drawDetectedMarkers(frame, corners, ids)
                matches = np.flatnonzero(ids.ravel() == 0)
                if matches.size:
                    pts = np.asarray(corners[matches[0]], dtype=np.float64).reshape(4, 2)
                    candidates = estimate_pose_candidates(pts, K, D, object_points)
                    status = orientation_status(candidates)
                    baseline = width_depth_m(pts, K, D, size)
                    lines = [f"Width depth: {baseline*100:.1f} cm", f"Orientation: {status}"]
                    if candidates:
                        best = candidates[0]
                        x, y, z = best["t"] * 100
                        lines.insert(0, f"PnP x/y/z: {x:.1f} / {y:.1f} / {z:.1f} cm")
                        lines.append(f"Inclination (estimate): {inclination_degrees(best['R']):.1f} deg")
                        lines.append(f"Corner RMS: {best['reprojection_error']:.2f} px | {best['method']}")
                        if status == "NOT_FLAGGED":
                            rvec, _ = cv2.Rodrigues(best["R"])
                            cv2.drawFrameAxes(frame, K, D, rvec, best["t"].reshape(3, 1), size / 2)
                            color = (90, 240, 90)
                        else:
                            color = (0, 190, 255)
            cv2.rectangle(frame, (0, 0), (w, 12 + 33*len(lines)), (0, 0, 0), -1)
            for i, line in enumerate(lines):
                cv2.putText(frame, line, (12, 29 + 33*i), cv2.FONT_HERSHEY_SIMPLEX,
                            .8, color, 2, cv2.LINE_AA)
            if w > 1200:
                frame = cv2.resize(frame, (1200, round(h*1200/w)))
            cv2.imshow("ArUco calibrated pose", frame)
            if cv2.waitKey(1) & 0xff in (ord("q"), 27):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
