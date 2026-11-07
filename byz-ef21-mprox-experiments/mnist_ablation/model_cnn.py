"""Original MNIST CNN architecture, isolated from the old framework.

The CNN class body follows model/cnn.py from the existing experiment. Raw
28x28 MNIST images are resized to 32x32 before reaching this model. The
factory selects one input channel, as in train_cnn_component_ablation.py.
No model is constructed or executed by importing this file.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class CNN(nn.Module):
    """Two convolution/pooling blocks, then a 2048 -> 128 -> 10 head."""

    def __init__(self, in_channels=3, num_classes=10, model_path=None):
        super(CNN, self).__init__()
        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv1 = nn.Conv2d(in_channels=in_channels, out_channels=16,
                               kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32,
                               kernel_size=3, padding=1)
        self.fc1 = nn.Linear(32 * 8 * 8, 128)
        self.fc2 = nn.Linear(128, num_classes)
        if model_path:
            self.load_state_dict(torch.load(model_path))
            print('load pretrain model: {}'.format(model_path), flush=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.maxpool(out)
        out = self.conv2(out)
        out = self.relu(out)
        out = self.maxpool(out)
        out = out.view(out.size(0), -1)
        out = self.fc1(out)
        out = self.relu(out)
        out = self.fc2(out)
        return out


def cnn(num_classes=10):
    """Construct the original 268,362-parameter one-channel MNIST CNN."""
    return CNN(in_channels=1, num_classes=num_classes, model_path=None)
