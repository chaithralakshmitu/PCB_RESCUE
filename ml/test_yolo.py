from ultralytics import YOLO
from pathlib import Path

# Load our trained model
model = YOLO(
    "runs/detect/runs/detect/pcb_rescue_test/weights/best.pt"
)

# Test images folder
source = "dataset/processed/pcb_detection/test/images"

# Run predictions
results = model.predict(
    source=source,
    conf=0.25,
    save=True,
    show=False
)

print("\nPCB COMPONENT DETECTION RESULTS")

for result in results:
    print("\nImage:", Path(result.path).name)

    for box in result.boxes:
        class_id = int(box.cls[0])
        confidence = float(box.conf[0])
        class_name = model.names[class_id]

        print(
            f"{class_name} - Confidence: {confidence:.2f}"
        )

print("\nPrediction completed!")