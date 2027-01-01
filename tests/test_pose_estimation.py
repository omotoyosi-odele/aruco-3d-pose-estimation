import cv2
import numpy as np
import pytest

from pose_estimation import (
    DEFAULT_CALIBRATION, MARKER_SIZE_M, estimate_pose_candidates, load_calibration,
    marker_object_points, orientation_status, rotation_distance_degrees,
    width_depth_m, inclination_degrees,
)

K, D, RESOLUTION = load_calibration(DEFAULT_CALIBRATION)
OBJECT_POINTS = marker_object_points(MARKER_SIZE_M)


def scene(depth, yaw):
    theta = np.deg2rad(yaw)
    rotation = np.array([[np.cos(theta), 0, np.sin(theta)],
                         [0, 1, 0], [-np.sin(theta), 0, np.cos(theta)]])
    R = rotation @ np.diag([1., -1., -1.])
    t = np.array([0., 0., depth])
    rvec, _ = cv2.Rodrigues(R)
    points, _ = cv2.projectPoints(OBJECT_POINTS, rvec, t, K, D)
    return points, R, t


@pytest.mark.parametrize("depth", [.3, .5, .75, 1., 1.5])
@pytest.mark.parametrize("yaw", [0, 15, 30, 45, 60, 75])
def test_exact_pose_across_depth_and_yaw(depth, yaw):
    points, R, t = scene(depth, yaw)
    estimates = estimate_pose_candidates(points, K, D, OBJECT_POINTS)
    assert estimates
    best = estimates[0]
    assert np.linalg.norm(best["t"] - t) < 1e-5
    assert rotation_distance_degrees(best["R"], R) < 1e-3
    assert best["reprojection_error"] < 1e-4
    assert np.all((best["R"] @ OBJECT_POINTS.T + best["t"][:,None])[2] > 0)


def test_width_baseline_fails_under_foreshortening():
    points, _, _ = scene(.5, 0)
    assert width_depth_m(points, K, D, MARKER_SIZE_M) == pytest.approx(.5, abs=1e-5)
    points, _, _ = scene(.5, 60)
    assert width_depth_m(points, K, D, MARKER_SIZE_M) > .9


def test_fallback_when_ippe_yields_no_candidate(monkeypatch):
    points, R, t = scene(.5, 30)
    monkeypatch.setattr(cv2, "solvePnPGeneric", lambda *a, **k: (0, (), (), None))
    estimates = estimate_pose_candidates(points, K, D, OBJECT_POINTS)
    assert len(estimates) == 1
    assert estimates[0]["method"] == "ITERATIVE"
    assert np.linalg.norm(estimates[0]["t"] - t) < 1e-5
    assert rotation_distance_degrees(estimates[0]["R"], R) < 1e-3
    assert orientation_status(estimates) == "UNVERIFIED"


def test_nonfinite_and_behind_camera_candidates_rejected(monkeypatch):
    points, _, _ = scene(.5, 30)
    rvecs = [np.full((3, 1), np.nan), np.zeros((3, 1))]
    tvecs = [np.ones((3, 1)), np.array([[0.], [0.], [-1.]])]
    monkeypatch.setattr(cv2, "solvePnPGeneric", lambda *a, **k: (2, rvecs, tvecs, None))
    monkeypatch.setattr(cv2, "solvePnP", lambda *a, **k: (False, None, None))
    assert estimate_pose_candidates(points, K, D, OBJECT_POINTS) == []
    assert orientation_status([]) == "NO_POSE"


def test_orientation_heuristic():
    a = {"R": np.eye(3), "reprojection_error": .2}
    R, _ = cv2.Rodrigues(np.array([0., 0., np.deg2rad(20)]))
    b = {"R": R, "reprojection_error": .5}
    assert orientation_status([a, b]) == "AMBIGUOUS"
    assert orientation_status([a, {**b, "reprojection_error": 1.3}]) == "NOT_FLAGGED"
    assert orientation_status([a, {**b, "R": np.eye(3)}]) == "NOT_FLAGGED"
    assert orientation_status([a]) == "UNVERIFIED"


def test_geometry_and_calibration():
    assert RESOLUTION == (1920, 1080)
    assert np.linalg.norm(OBJECT_POINTS[1] - OBJECT_POINTS[0]) == pytest.approx(.0919)
    assert inclination_degrees(scene(.5, 45)[1]) == pytest.approx(45)
    with pytest.raises(ValueError):
        marker_object_points(0)
