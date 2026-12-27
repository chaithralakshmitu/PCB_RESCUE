
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

torch.manual_seed(100)
np.random.seed(100)


class PCBGraphNetwork(nn.Module):

    def __init__(self):
        super().__init__()
        self.layer1 = nn.Linear(13, 64)
        self.layer2 = nn.Linear(128, 64)
        self.output = nn.Linear(64, 2)

    def forward(self, x, edge_index):

        h = F.relu(self.layer1(x))

        source = edge_index[0]
        target = edge_index[1]

        messages = torch.zeros_like(h)
        messages.index_add_(0, target, h[source])

        degree = torch.zeros(h.size(0), 1)
        degree.index_add_(
            0, target, torch.ones(target.size(0), 1)
        )

        messages = messages / degree.clamp(min=1)

        h = torch.cat([h, messages], dim=1)
        h = F.relu(self.layer2(h))

        return torch.sigmoid(self.output(h))


def prepare_features(x):

    class_features = F.one_hot(
        x[:, 0].long(), num_classes=8
    ).float()

    return torch.cat(
        [class_features, x[:, 1:]], dim=1
    )


# Load original graph
graph = torch.load(
    "dataset/reference_test/component_graph.pt",
    map_location="cpu",
    weights_only=True
)

original = graph["x"].clone()
edge_index = graph["edge_index"]

# Load trained GNN
model = PCBGraphNetwork()

model.load_state_dict(
    torch.load(
        "models/gnn/pcb_gnn_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

before_errors = []
after_errors = []
shifted_before = []
shifted_after = []
unchanged_after = []

# Generate 100 fresh test samples
for _ in range(100):

    observed = original.clone()

    selected = np.random.choice(
        len(observed),
        np.random.randint(1, 6),
        replace=False
    )

    for node in selected:

        dx = np.random.uniform(-0.12, 0.12)
        dy = np.random.uniform(-0.12, 0.12)

        observed[node, 1] = torch.clamp(
            observed[node, 1] + dx, 0, 1
        )

        observed[node, 2] = torch.clamp(
            observed[node, 2] + dy, 0, 1
        )

    # Predict corrected positions
    features = prepare_features(observed)

    with torch.no_grad():
        predictions = model(features, edge_index)

    target = original[:, 1:3]

    # Calculate errors
    before = torch.norm(
        observed[:, 1:3] - target, dim=1
    )

    after = torch.norm(
        predictions - target, dim=1
    )

    shifted_mask = torch.zeros(
        len(observed), dtype=torch.bool
    )
    shifted_mask[selected] = True

    before_errors.extend(before.tolist())
    after_errors.extend(after.tolist())

    shifted_before.extend(
        before[shifted_mask].tolist()
    )

    shifted_after.extend(
        after[shifted_mask].tolist()
    )

    unchanged_after.extend(
        after[~shifted_mask].tolist()
    )


print("\nGNN Independent Synthetic Evaluation")
print("------------------------------------")

print(
    "Overall error before GNN:",
    np.mean(before_errors)
)

print(
    "Overall error after GNN:",
    np.mean(after_errors)
)

print(
    "\nShifted component error before GNN:",
    np.mean(shifted_before)
)

print(
    "Shifted component error after GNN:",
    np.mean(shifted_after)
)

print(
    "\nUnchanged component error after GNN:",
    np.mean(unchanged_after)
)
