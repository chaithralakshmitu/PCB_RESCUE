
import torch
import numpy as np

# Load the existing component graph
graph = torch.load(
    "dataset/reference_test/component_graph.pt",
    map_location="cpu",
    weights_only=True
)

x = graph["x"].numpy()
edge_index = graph["edge_index"]

# Original component positions are our target positions
original_positions = x[:, 1:3].copy()

# Create synthetic training samples
training_data = []

for i in range(200):
    observed = x.copy()

    # Select some components to shift
    number_to_shift = np.random.randint(1, 6)
    selected = np.random.choice(
        len(observed),
        number_to_shift,
        replace=False
    )

    # Randomly shift selected components
    for node in selected:
        shift_x = np.random.uniform(-0.12, 0.12)
        shift_y = np.random.uniform(-0.12, 0.12)

        observed[node, 1] = np.clip(
            observed[node, 1] + shift_x, 0, 1
        )
        observed[node, 2] = np.clip(
            observed[node, 2] + shift_y, 0, 1
        )

    training_data.append({
        "x": torch.tensor(observed, dtype=torch.float32),
        "y": torch.tensor(original_positions, dtype=torch.float32),
        "edge_index": edge_index
    })

# Save the training dataset
torch.save(
    training_data,
    "dataset/reference_test/gnn_training_data.pt"
)

print("GNN training dataset created successfully!")
print("Number of training samples:", len(training_data))
print("Nodes per sample:", len(x))
print("Target positions:", original_positions.shape)
