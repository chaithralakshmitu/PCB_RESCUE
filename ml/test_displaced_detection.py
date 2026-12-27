
import cv2
from ultralytics import YOLO

# Load trained model
model = YOLO("models/detection/pcb_rescue_best.pt")

# Load reference and displaced images
reference = cv2.imread(
    "dataset/reference_test/reference.jpg"
)

test = cv2.imread(
    "dataset/reference_test/displaced_test.jpg"
)

# Detect components
ref_results = model(reference, conf=0.25)
test_results = model(test, conf=0.25)

# Save detection visualizations
ref_results[0].save(
    "dataset/reference_test/reference_detected.jpg"
)

test_results[0].save(
    "dataset/reference_test/displaced_detected.jpg"
)

print("Reference detections:", len(ref_results[0].boxes))
print("Displaced test detections:", len(test_results[0].boxes))

print("\nDetection images saved successfully!")
