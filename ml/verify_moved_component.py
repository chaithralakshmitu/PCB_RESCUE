
import cv2
from ultralytics import YOLO
import numpy as np

model = YOLO("models/detection/pcb_rescue_best.pt")

reference = cv2.imread(
    "dataset/reference_test/reference.jpg"
)

displaced = cv2.imread(
    "dataset/reference_test/displaced_test.jpg"
)

ref_result = model(reference, conf=0.25)[0]
test_result = model(displaced, conf=0.25)[0]

# Known original and new component positions
original = (323, 77)
new = (363, 102)

# Approximate center of selected component
ref_center = (
    original[0] + 73 / 2,
    original[1] + 61 / 2
)

test_center = (
    new[0] + 73 / 2,
    new[1] + 61 / 2
)


def check_nearby(result, center, title):
    print("\n", title)

    found = False

    for box in result.boxes:
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        cx = (x1 + x2) / 2
        cy = (y1 + y2) / 2

        distance = np.hypot(
            cx - center[0],
            cy - center[1]
        )

        if distance < 45:
            class_id = int(box.cls[0])
            confidence = float(box.conf[0])

            print(
                "Class:", model.names[class_id],
                "| Confidence:", round(confidence, 2),
                "| Center:", (round(cx, 1), round(cy, 1)),
                "| Distance:", round(distance, 2)
            )

            found = True

    if not found:
        print("No nearby component detected.")


check_nearby(
    ref_result,
    ref_center,
    "REFERENCE COMPONENT"
)

check_nearby(
    test_result,
    test_center,
    "DISPLACED COMPONENT"
)

print("\nKnown synthetic movement: 40 right, 25 down")
print("Expected total displacement: 47.17 pixels")
