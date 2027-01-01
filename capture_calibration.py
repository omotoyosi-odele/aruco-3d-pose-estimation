import argparse
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime
from time import monotonic

CHECKERBOARD = (9, 6)
STABLE_SECONDS = 2.0
STABILITY_THRESHOLD = 0.004
DIVERSITY_THRESHOLD = 0.015

# Guide the user through the calibration sequence
capture_guide = [
    # Distance variation
    "Centre - very close",
    "Centre - close",
    "Centre - medium distance",
    "Centre - farther",
    "Centre - farthest",

    # Image position variation
    "Upper left",
    "Upper centre",
    "Upper right",
    "Middle left",
    "Middle right",
    "Lower left",
    "Lower centre",
    "Lower right",

    # Angle variation
    "Left edge closer - mild tilt",
    "Left edge closer - stronger tilt",
    "Right edge closer - mild tilt",
    "Right edge closer - stronger tilt",
    "Top edge closer - mild tilt",
    "Top edge closer - stronger tilt",
    "Bottom edge closer - mild tilt",
    "Bottom edge closer - stronger tilt",

    # Combined variation
    "Upper left - sideways tilt",
    "Lower right - upward tilt",
    "Centre close - clockwise rotation",
    "Centre far - anticlockwise and tilt",
]

parser = argparse.ArgumentParser(description="Automatically capture stable, diverse checkerboard views")
parser.add_argument("--camera", type=int, default=0)
parser.add_argument("--tilts", action="store_true", help="Capture only the 11 tilt views (numbered 001-011)")
args = parser.parse_args()
if args.tilts:
    capture_guide = [capture_guide[i - 1] for i in [14,15,16,17,18,19,20,21,22,23,25]]
TARGET_IMAGES = len(capture_guide)

session = datetime.now().strftime("%Y%m%d_%H%M%S")
output_dir = Path("data/calibration") / session
output_dir.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(args.camera)

if not cap.isOpened():
    raise RuntimeError("Could not access webcam")

saved_views = []
stable_since = None
anchor_corners = None
image_size = None

criteria = (
    cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
    30,
    0.001
)


def corner_distance(a, b):
    """RMS distance between corresponding image corners."""

    direct = np.sqrt(
        np.mean(np.sum((a - b) ** 2, axis=1))
    )

    # Account for reversed checkerboard corner ordering
    reversed_order = np.sqrt(
        np.mean(np.sum((a - b[::-1]) ** 2, axis=1))
    )

    return min(direct, reversed_order)


try:
    while len(saved_views) < TARGET_IMAGES:

        success, frame = cap.read()

        if not success:
            break

        height, width = frame.shape[:2]

        if image_size is None:
            image_size = (width, height)
            print(f"Camera resolution: {width} x {height}")

        elif image_size != (width, height):
            raise RuntimeError("Camera resolution changed")

        diagonal = np.hypot(width, height)

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        found, corners = cv2.findChessboardCorners(
            gray,
            CHECKERBOARD,
            cv2.CALIB_CB_ADAPTIVE_THRESH
            | cv2.CALIB_CB_NORMALIZE_IMAGE
            | cv2.CALIB_CB_FAST_CHECK
        )

        display = frame.copy()
        status = "Checkerboard not detected"
        color = (0, 0, 255)
        captured = False

        if found:
            corners = cv2.cornerSubPix(
                gray,
                corners,
                (11, 11),
                (-1, -1),
                criteria
            )

            cv2.drawChessboardCorners(
                display, CHECKERBOARD, corners, found
            )

            points = corners.reshape(-1, 2)

            # Reject views too similar to previous captures
            is_different = all(
                corner_distance(points, previous) / diagonal
                > DIVERSITY_THRESHOLD
                for previous in saved_views
            )

            if not is_different:
                status = "Change position or angle"
                color = (0, 165, 255)
                stable_since = None
                anchor_corners = None

            else:
                now = monotonic()

                # Restart countdown when the board moves
                if (
                    anchor_corners is None
                    or corner_distance(
                        points, anchor_corners
                    ) / diagonal > STABILITY_THRESHOLD
                ):
                    anchor_corners = points.copy()
                    stable_since = now

                elapsed = now - stable_since
                remaining = max(0, STABLE_SECONDS - elapsed)

                status = f"Hold steady: {remaining:.1f}s"
                color = (0, 255, 255)

                if elapsed >= STABLE_SECONDS:
                    number = len(saved_views) + 1
                    path = output_dir / f"image_{number:03d}.png"

                    # Save original image without overlays
                    if cv2.imwrite(str(path), frame):
                        saved_views.append(points.copy())
                        captured = True

                        print(
                            f"Captured {number}/{TARGET_IMAGES}: "
                            f"{capture_guide[number - 1]}"
                        )

                        status = "CAPTURED!"
                        color = (0, 255, 0)

                    else:
                        raise RuntimeError(f"Could not save {path}")

                    stable_since = None
                    anchor_corners = None

        else:
            stable_since = None
            anchor_corners = None

        count = len(saved_views)

        instruction = (
            capture_guide[count]
            if count < TARGET_IMAGES
            else "Calibration capture complete"
        )

        # Display progress and instructions
        cv2.rectangle(
            display, (0, 0), (width, 105), (0, 0, 0), -1
        )

        cv2.putText(
            display, f"Captured: {count}/{TARGET_IMAGES}",
            (15, 25), cv2.FONT_HERSHEY_SIMPLEX,
            0.6, (255, 255, 255), 2
        )

        cv2.putText(
            display, instruction,
            (15, 55), cv2.FONT_HERSHEY_SIMPLEX,
            0.55, (255, 255, 255), 1
        )

        cv2.putText(
            display, status,
            (15, 90), cv2.FONT_HERSHEY_SIMPLEX,
            0.65, color, 2
        )

        cv2.imshow("Automatic Calibration Capture", display)

        key = cv2.waitKey(1000 if captured else 1) & 0xFF

        if key == ord("q"):
            break

finally:
    cap.release()
    cv2.destroyAllWindows()

print(f"\nCaptured {len(saved_views)} images")
print(f"Saved to: {output_dir}")