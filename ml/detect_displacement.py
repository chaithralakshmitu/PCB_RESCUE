
import cv2
import numpy as np
from ultralytics import YOLO

model = YOLO("models/detection/pcb_rescue_best.pt")

reference = cv2.imread("dataset/reference_test/reference.jpg")
test = cv2.imread("dataset/reference_test/aligned.jpg")

ref_results = model(reference, conf=0.25)
test_results = model(test, conf=0.25)


def get_components(results):
    components = []

    for box in results[0].boxes:
        class_id = int(box.cls[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()

        components.append({
            "class": model.names[class_id],
            "x": (x1 + x2) / 2,
            "y": (y1 + y2) / 2
        })

    return components


ref_components = get_components(ref_results)
test_components = get_components(test_results)

used = set()
max_distance = 20

print("\nREFERENCE:", len(ref_components))
print("TEST:", len(test_components))

# Create all possible same-class matches
pairs = []

for i, ref in enumerate(ref_components):
    for j, test_comp in enumerate(test_components):

        if ref["class"] == test_comp["class"]:

            distance = np.hypot(
                ref["x"] - test_comp["x"],
                ref["y"] - test_comp["y"]
            )

            pairs.append((distance, i, j))

# Try shortest matches first
pairs.sort()

matched_ref = set()
matched_test = set()

for distance, i, j in pairs:

    if i in matched_ref or j in matched_test:
        continue

    if distance <= max_distance:

        matched_ref.add(i)
        matched_test.add(j)

        name = ref_components[i]["class"]

        print(
            f"{name}: {distance:.2f} pixels - MATCHED"
        )

# Report unmatched components
print("\nUNMATCHED REFERENCE COMPONENTS")

for i, component in enumerate(ref_components):
    if i not in matched_ref:
        print(component["class"])

print("\nUNMATCHED TEST COMPONENTS")

for j, component in enumerate(test_components):
    if j not in matched_test:
        print(component["class"])

print("\nImproved matching completed!")
