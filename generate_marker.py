import cv2

# Select a dictionary of predefined markers
dictionary = cv2.aruco.getPredefinedDictionary(
    cv2.aruco.DICT_4X4_50
)

# Generate marker ID 0, measuring 600 × 600 pixels
marker = cv2.aruco.generateImageMarker(
    dictionary, 0, 600
)

# Save the marker as a PNG image
cv2.imwrite("marker_0.png", marker)

print("Marker generated successfully!")
