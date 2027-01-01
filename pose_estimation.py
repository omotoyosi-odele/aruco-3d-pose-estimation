import cv2
import numpy as np


def estimate_pose_candidates(points, K, D, object_points):
    """Return positive-depth solutions ranked by RMS corner reprojection error.

    Reorder detector corners and solve in a flipped marker frame, then restore
    the original marker-to-camera rotation. This avoids a numerical failure
    observed near pi rotations in the original OpenCV IPPE implementation.
    """

    FRAME_FLIP = np.diag([1.0, -1.0, -1.0])

    solver_points = np.ascontiguousarray(
        points.reshape(4, 2)[[3, 2, 1, 0]],
        dtype=np.float64
    )

    candidates = []

    def add_candidate(rvec, tvec, method):

        if not (
            np.isfinite(rvec).all()
            and np.isfinite(tvec).all()
        ):
            return

        R_solver, _ = cv2.Rodrigues(rvec)
        R = R_solver @ FRAME_FLIP

        camera_points = (
            R @ object_points.T + tvec.reshape(3, 1)
        )

        if np.any(camera_points[2] <= 0):
            return

        projected, _ = cv2.projectPoints(
            object_points, rvec, tvec, K, D
        )

        residuals = (
            solver_points - projected.reshape(-1, 2)
        )

        error = np.sqrt(
            np.mean(np.sum(residuals ** 2, axis=1))
        )

        if not np.isfinite(error):
            return

        candidates.append({
            "R": R,
            "t": tvec.flatten(),
            "reprojection_error": error,
            "method": method
        })

    try:
        _, rvecs, tvecs, _ = cv2.solvePnPGeneric(
            object_points,
            solver_points,
            K,
            D,
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )

        for rvec, tvec in zip(rvecs, tvecs):
            add_candidate(rvec, tvec, "IPPE")

    except cv2.error:
        pass

    # Fallback when IPPE produces no valid candidate
    if not candidates:

        try:
            success, rvec, tvec = cv2.solvePnP(
                object_points,
                solver_points,
                K,
                D,
                flags=cv2.SOLVEPNP_ITERATIVE
            )

            if success:
                add_candidate(rvec, tvec, "ITERATIVE")

        except cv2.error:
            pass

    return sorted(
        candidates,
        key=lambda p: p["reprojection_error"]
    )


def rotation_distance_degrees(R1, R2):

    relative = R1 @ R2.T

    return np.degrees(
        np.arccos(
            np.clip((np.trace(relative) - 1) / 2, -1, 1)
        )
    )


def orientation_status(candidates):

    if not candidates:
        return "NO_POSE"

    if len(candidates) < 2:
        return "UNVERIFIED"

    best, second = candidates[:2]

    gap = (
        second["reprojection_error"]
        - best["reprojection_error"]
    )

    separation = rotation_distance_degrees(
        best["R"], second["R"]
    )

    if gap < 1.0 and separation >= 10.0:
        return "AMBIGUOUS"

    return "NOT_FLAGGED"

DEFAULT_CALIBRATION = "results/calibration_22mm/combined_20261231/camera_calibration.npz"
MARKER_SIZE_M = 0.094  # remeasured physical black-square side on 2027-01-01


def marker_object_points(size_m):
    """IPPE square order: top-left, top-right, bottom-right, bottom-left in marker axes."""
    if not np.isfinite(size_m) or size_m <= 0:
        raise ValueError("Marker side must be positive and finite")
    h = size_m / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]],
                    dtype=np.float64)


def load_calibration(path):
    with np.load(path) as data:
        K, D = data["camera_matrix"], data["dist_coeffs"]
        image_size = tuple(int(v) for v in data["image_size"])
    if K.shape != (3, 3) or not np.isfinite(K).all() or not np.isfinite(D).all():
        raise ValueError("Invalid calibration intrinsics")
    if K[0, 0] <= 0 or K[1, 1] <= 0 or len(image_size) != 2 or min(image_size) <= 0:
        raise ValueError("Invalid calibration dimensions")
    return K, D, image_size


def width_depth_m(points, K, D, size_m):
    """Frontal pinhole approximation using the undistorted top edge."""
    pixels = cv2.undistortPoints(
        np.asarray(points, dtype=np.float64).reshape(4, 2), K, D, P=K
    ).reshape(-1, 2)
    width = np.linalg.norm(pixels[1] - pixels[0])
    return float(K[0, 0] * size_m / width) if width > 1e-9 else float("nan")


def inclination_degrees(R):
    """Unsigned angle between marker normal and camera optical axis."""
    return float(np.degrees(np.arccos(np.clip(abs(R[2, 2]), 0, 1))))
