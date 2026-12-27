
import torch

# Load the original graph
graph = torch.load(
    "dataset/reference_test/component_graph.pt",
    map_location="cpu",
    weights_only=True
)

# Load a synthetic test sample
data = torch.load(
    "dataset/reference_test/gnn_training_data.pt",
    map_location="cpu",
    weights_only=True
)

sample = data[0]

observed = sample["x"][:, 1:3]
expected = sample["y"]

# Calculate actual synthetic displacement
error = torch.norm(
    observed - expected,
    dim=1
)

# Identify components with significant displacement
threshold = 0.03

for i in range(len(observed)):

    if error[i] > threshold:
        status = "POTENTIALLY DISPLACED"
    else:
        status = "NORMAL"

    print(
        f"Component {i+1}: "
        f"Observed={observed[i].numpy()}, "
        f"Expected={expected[i].numpy()}, "
        f"Error={error[i].item():.4f}, "
        f"Status={status}"
    )
