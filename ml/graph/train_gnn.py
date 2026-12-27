
import torch
import torch.nn as nn
import torch.nn.functional as F
import random

# Make results reproducible
torch.manual_seed(42)
random.seed(42)

# Load training dataset
data = torch.load(
    "dataset/reference_test/gnn_training_data.pt",
    map_location="cpu",
    weights_only=True
)

# Convert class IDs into one-hot features
def prepare_features(x):
    class_features = F.one_hot(
        x[:, 0].long(),
        num_classes=8
    ).float()

    other_features = x[:, 1:]

    return torch.cat(
        [class_features, other_features],
        dim=1
    )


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

        degree = torch.zeros(
            h.size(0), 1
        )

        degree.index_add_(
            0,
            target,
            torch.ones(target.size(0), 1)
        )

        messages = messages / degree.clamp(min=1)

        combined = torch.cat(
            [h, messages],
            dim=1
        )

        h = F.relu(self.layer2(combined))

        return torch.sigmoid(self.output(h))


# Shuffle and split samples
random.shuffle(data)

split = int(0.8 * len(data))

train_data = data[:split]
val_data = data[split:]

# Create model and optimizer
model = PCBGraphNetwork()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001
)

criterion = nn.MSELoss()

# Training
epochs = 100

for epoch in range(epochs):

    model.train()
    total_loss = 0

    for sample in train_data:

        x = prepare_features(sample["x"])
        y = sample["y"]
        edge_index = sample["edge_index"]

        optimizer.zero_grad()

        predictions = model(x, edge_index)

        loss = criterion(predictions, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    # Validation
    model.eval()
    val_loss = 0

    with torch.no_grad():

        for sample in val_data:

            x = prepare_features(sample["x"])
            y = sample["y"]

            predictions = model(
                x,
                sample["edge_index"]
            )

            val_loss += criterion(
                predictions, y
            ).item()

    train_loss = total_loss / len(train_data)
    val_loss = val_loss / len(val_data)

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}/{epochs} "
            f"- Train Loss: {train_loss:.6f} "
            f"- Validation Loss: {val_loss:.6f}"
        )

# Save trained model
torch.save(
    model.state_dict(),
    "models/gnn/pcb_gnn_model.pth"
)

print("\nGNN training completed!")
print("Model saved at models/gnn/pcb_gnn_model.pth")
