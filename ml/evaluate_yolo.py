from ultralytics import YOLO

model = YOLO(
    "runs/detect/runs/detect/pcb_rescue_test/weights/best.pt"
)

metrics = model.val(
    data="dataset/pcb_detection.yaml",
    split="test",
    imgsz=416,
    batch=4,
    device="cpu"
)

print("\nFINAL TEST RESULTS")
print("mAP50:", metrics.box.map50)
print("mAP50-95:", metrics.box.map)
print("Precision:", metrics.box.mp)
print("Recall:", metrics.box.mr)