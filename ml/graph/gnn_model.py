
import torch
import torch.nn as nn
import torch.nn.functional as F


class PCBGraphNetwork(nn.Module):

    def __init__(self, input_features=6, hidden_features=64):
        super().__init__()

        # First layer
        self.layer1 = nn.Linear(
            input_features, hidden_features
        )

        # Second layer
        self.layer2 = nn.Linear(
            hidden_features * 2, hidden_features
        )

        # Predict component position
        self.output = nn.Linear(
            hidden_features, 2
        )

    def forward(self, x, edge_index):

        # Initial node representation
        h = F.relu(self.layer1(x))

        # Aggregate neighbouring node features
        source = edge_index[0]
        target = edge_index[1]

        messages = torch.zeros_like(h)

        messages.index_add_(
            0, target, h[source]
        )

        degree = torch.zeros(
            h.size(0), 1,
            device=h.device
        )

        degree.index_add_(
            0,
            target,
            torch.ones(
                target.size(0), 1,
                device=h.device
            )
        )

        messages = messages / degree.clamp(min=1)

        # Combine own features and neighbour information
        combined = torch.cat(
            [h, messages], dim=1
        )

        h = F.relu(self.layer2(combined))

        # Predict normalized X and Y coordinates
        positions = torch.sigmoid(
            self.output(h)
        )

        return positions


# Test model using our saved graph
if __name__ == "__main__":

    graph = torch.load(
        "dataset/reference_test/component_graph.pt",
        map_location="cpu",
        weights_only=True
    )

    x = graph["x"]
    edge_index = graph["edge_index"]

    model = PCBGraphNetwork()

    predictions = model(x, edge_index)

    print("GNN model created successfully!")
    print("Number of nodes:", x.shape[0])
    print("Predicted position shape:", predictions.shape)

    print("\nFirst five predicted positions:")
    print(predictions[:5])
