
import torch
import torch.nn as nn
import torch.nn.functional as F

# GNN model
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


# Load trained model
model = PCBGraphNetwork()

model.load_state_dict(
    torch.load(
        "models/gnn/pcb_gnn_model.pth",
        map_location="cpu",
        weights_only=True
    )
)

model.eval()

# Load synthetic test sample
data = torch.load(
    "dataset/reference_test/gnn_training_data.pt",
    map_location="cpu",
    weights_only=True
)

sample = data[0]

x = prepare_features(sample["x"])
target = sample["y"]
edge_index = sample["edge_index"]

# Predict positions
with torch.no_grad():
    predictions = model(x, edge_index)

# Calculate position error
errors = torch.sqrt(
    torch.sum((predictions - target) ** 2, dim=1)
)

print("GNN Testing Results")
print("-------------------")
print("Number of components:", len(target))
print("Mean position error:", errors.mean().item())
print("Maximum position error:", errors.max().item())

print("\nFirst five component positions:")
for i in range(5):
    print(
        f"Component {i+1}: "
        f"Predicted={predictions[i].numpy()}, "
        f"Expected={target[i].numpy()}, "
        f"Error={errors[i].item():.5f}"
    )
