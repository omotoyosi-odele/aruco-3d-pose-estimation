import cv2
import numpy as np

# Load experimentally calibrated camera parameters
with np.load(
    "results/calibration_22mm/combined_20261231/camera_calibration.npz"
) as calibration:
    camera_matrix = calibration["camera_matrix"]
    dist_coeffs = calibration["dist_coeffs"]
    calibrated_size = tuple(calibration["image_size"])

# Physical marker dimensions
MARKER_WIDTH = 9.19  # centimetres
MARKER_SIZE_M = MARKER_WIDTH / 100

# Horizontal focal length for width-based depth estimation
FOCAL_LENGTH = float(camera_matrix[0, 0])

# Define the marker's four corners in 3D space
half_size = MARKER_SIZE_M / 2

object_points = np.array([
    [-half_size,  half_size, 0],  # Top-left
    [ half_size,  half_size, 0],  # Top-right
    [ half_size, -half_size, 0],  # Bottom-right
    [-half_size, -half_size, 0]   # Bottom-left
], dtype=np.float32)

# Set up ArUco detection
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

parameters = cv2.aruco.DetectorParameters()

detector = cv2.aruco.ArucoDetector(
    dictionary, parameters
)

# Open webcam
cap = cv2.VideoCapture(0)

# Read the webcam's frame dimensions
frame_width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
frame_height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

print(f"Camera resolution: {frame_width:.0f} x {frame_height:.0f}")

if not cap.isOpened():
    raise RuntimeError("Could not access webcam")

while True:
    success, frame = cap.read()

    if not success:
        print("Failed to capture frame")
        break

    # Verify that the frame matches the calibrated resolution
    current_size = (frame.shape[1], frame.shape[0])

    if current_size != calibrated_size:
        cap.release()
        cv2.destroyAllWindows()

        raise RuntimeError(
            f"Expected resolution {calibrated_size}, "
            f"but received {current_size}"
        )
    
    # Convert image to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Detect ArUco markers
    corners, ids, rejected = detector.detectMarkers(gray)

    # Draw markers if detected
    # if ids is not None:
    #     cv2.aruco.drawDetectedMarkers(frame, corners, ids)
    #     print("Corners:", corners)
    
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(frame, corners, ids)

        # Get the four corners of the first detected marker
        marker_corners = corners[0][0]

        # Extract top-left and top-right coordinates
        top_left = marker_corners[0]
        top_right = marker_corners[1]

        # Calculate the top edge length in pixels
        width_pixels = np.linalg.norm(top_right - top_left)

        # Estimate distance using the pinhole camera model
        distance_cm = (
            FOCAL_LENGTH * MARKER_WIDTH
        ) / width_pixels

        # Display estimated distance on video
        cv2.putText(
            frame,
            f"Distance: {distance_cm:.1f} cm",
            (20, 80),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Display the calculated width on the camera feed
        cv2.putText(
            frame,
            f"Width: {width_pixels:.1f} px",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.8,
            (0, 255, 0),
            2
        )

        # Estimate the marker's 3D pose
        success_pnp, rvec, tvec = cv2.solvePnP(
            object_points,
            marker_corners,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_IPPE_SQUARE
        )

        if success_pnp:
            # Translation components in metres
            x, y, z = tvec.flatten()

            # Convert rotation vector to rotation matrix
            rotation_matrix, _ = cv2.Rodrigues(rvec)

            # Get the marker's surface normal in camera coordinates
            normal = rotation_matrix[:, 2]

            # Calculate inclination relative to the camera's optical axis
            cos_theta = np.clip(abs(normal[2]), 0.0, 1.0)
            tilt_degrees = np.degrees(np.arccos(cos_theta))

            # Display marker tilt
            cv2.putText(
                frame,
                f"Tilt: {tilt_degrees:.1f} degrees",
                (20, 160),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Display estimated 3D coordinates
            cv2.putText(
                frame,
                f"X: {x:.3f}  Y: {y:.3f}  Z: {z:.3f} m",
                (20, 120),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2
            )

            # Draw the marker's 3D coordinate axes
            cv2.drawFrameAxes(
                frame,
                camera_matrix,
                dist_coeffs,
                rvec,
                tvec,
                MARKER_SIZE_M / 2
            )

    # Display video
    cv2.imshow("Robot Perception", frame)

    # Press Q to exit
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# Clean up
cap.release()
cv2.destroyAllWindows()
