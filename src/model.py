import torch
from torch import nn

class NeuralNetwork(nn.Module):
    """
    A simple feedforward neural network for MNIST digit classification.
    Input: Flattened 28x28 image (784 features)
    Hidden Layer: 128 units with ReLU activation
    Output Layer: 10 units (raw logit scores for digits 0-9)
    """
    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.network = nn.Sequential(
            nn.Linear(28 * 28, 128),
            nn.ReLU(),
            nn.Linear(128, 10)
        )

    def forward(self, x):
        x = self.flatten(x)
        return self.network(x)
