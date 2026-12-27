
import cv2

image = cv2.imread(
    "dataset/reference_test/displaced_test.jpg"
)

# Original IC center detected by YOLO
original_center = (360, 106)

# Displaced IC center detected by YOLO
new_center = (399, 132)

# Draw original position
cv2.circle(
    image, original_center, 7,
    (255, 0, 0), -1
)

# Draw new position
cv2.circle(
    image, new_center, 7,
    (0, 0, 255), -1
)

# Draw movement arrow
cv2.arrowedLine(
    image,
    original_center,
    new_center,
    (0, 255, 255),
    3,
    tipLength=0.2
)

# Add result text
cv2.putText(
    image,
    "IC DISPLACED",
    (230, 35),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.7,
    (0, 0, 255),
    2
)

cv2.putText(
    image,
    "Movement: 47.04 pixels",
    (180, 460),
    cv2.FONT_HERSHEY_SIMPLEX,
    0.55,
    (0, 0, 255),
    2
)

cv2.imwrite(
    "dataset/reference_test/displacement_result.jpg",
    image
)

print("Displacement visualization saved!")
