from ultralytics import YOLO

model = YOLO("yolov8n.pt")

model.train(
    data="dataset/pcb_detection.yaml",
    epochs=30,
    imgsz=416,
    batch=4,
    device="cpu",
    workers=0,
    patience=8,
    project="runs/improved",
    name="pcb_rescue_30epochs"
)

print("Improved training completed!")