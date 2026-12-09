import torch
from torch import nn


def activation_layer(name):
    name = name.lower()
    if name == "relu":
        return nn.ReLU()
    if name == "swish":
        return nn.SiLU()
    if name == "tanh":
        return nn.Tanh()
    raise ValueError(f"Unsupported activation: {name}")


class SmallMLP(nn.Module):
    """WDBC MLP: 30 -> 32 -> 16 -> 2 logits.

    Both hidden layers use the model-specific activation. The final hidden
    activation is exposed as the object view; output weights define class view.
    """
    def __init__(self, input_dim=30, hidden_dims=(32, 16), n_classes=2, activation="relu"):
        super().__init__()
        h1, h2 = hidden_dims
        self.hidden1 = nn.Linear(input_dim, h1)
        self.hidden2 = nn.Linear(h1, h2)
        self.activation1 = activation_layer(activation)
        self.activation2 = activation_layer(activation)
        self.output = nn.Linear(h2, n_classes)
        self.activation_name = activation

    def forward(self, x, return_object_view=False):
        x = self.activation1(self.hidden1(x))
        object_view = self.activation2(self.hidden2(x))
        logits = self.output(object_view)
        if return_object_view:
            return logits, object_view
        return logits


def make_model(activation, input_dim=30, hidden_dims=(32, 16), n_classes=2):
    return SmallMLP(input_dim, hidden_dims, n_classes, activation)
