
import cv2
import torch
import numpy as np
from ultralytics import YOLO
from sklearn.neighbors import kneighbors_graph

# Load trained YOLO model
model = YOLO("models/detection/pcb_rescue_best.pt")

# Load PCB reference image
image = cv2.imread(
    "dataset/reference_test/reference.jpg"
)

if image is None:
    raise FileNotFoundError("PCB reference image not found!")

# Detect components
results = model(image, conf=0.25)[0]

nodes = []

for box in results.boxes:

    class_id = int(box.cls[0])
    confidence = float(box.conf[0])

    x1, y1, x2, y2 = box.xyxy[0].tolist()

    center_x = (x1 + x2) / 2
    center_y = (y1 + y2) / 2

    width = x2 - x1
    height = y2 - y1

    nodes.append([
        class_id,
        center_x / image.shape[1],
        center_y / image.shape[0],
        width / image.shape[1],
        height / image.shape[0],
        confidence
    ])

# Convert nodes into NumPy array
nodes = np.array(nodes, dtype=np.float32)

if len(nodes) < 2:
    raise ValueError("At least two components are required!")

# Connect nearby components
positions = nodes[:, 1:3]

adjacency = kneighbors_graph(
    positions,
    n_neighbors=min(4, len(nodes) - 1),
    mode="connectivity",
    include_self=False
)

# Convert graph into PyTorch tensors
x = torch.tensor(nodes, dtype=torch.float32)

edge_index = torch.tensor(
    np.array(adjacency.nonzero()),
    dtype=torch.long
)

# Display graph information
print("\nGRAPH CREATED SUCCESSFULLY")

print("Number of nodes:", x.shape[0])
print("Number of edges:", edge_index.shape[1])
print("Features per node:", x.shape[1])

print("\nNode feature format:")
print("[class, center_x, center_y, width, height, confidence]")

print("\nFirst five nodes:")
print(x[:5])

print("\nFirst ten edges:")
print(edge_index[:, :10])

# Save graph
torch.save(
    {
        "x": x,
        "edge_index": edge_index
    },
    "dataset/reference_test/component_graph.pt"
)

print("\nGraph saved successfully!")
