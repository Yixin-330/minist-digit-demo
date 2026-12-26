"""Two classic CNN families, adapted to 28x28 grayscale MNIST."""
import torch
from torch import nn


class LeNet5(nn.Module):
    # LeNet-5 topology; modern ReLU and max pooling replace tanh/RBF units.
    def __init__(self, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 6, 5, padding=2), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(6, 16, 5), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(16*5*5, 120), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(120, 84), nn.ReLU(), nn.Linear(84, 10))

    def forward(self, x):
        return self.net(x)


class VGG11MNIST(nn.Module):
    # VGG-11's 8 conv + 3 linear layers; reduced width and 3 pools for 28px.
    def __init__(self, dropout=0.3, width=16):
        super().__init__()
        layers, channels = [], 1
        for v in [width, 'M', width*2, 'M', width*4, width*4, 'M', width*8, width*8, width*8, width*8]:
            if v == 'M':
                layers.append(nn.MaxPool2d(2))
            else:
                layers += [nn.Conv2d(channels, v, 3, padding=1),
                           nn.BatchNorm2d(v), nn.ReLU()]
                channels = v
        self.features = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1))
        self.classifier = nn.Sequential(nn.Flatten(), nn.Linear(width*8, 128), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(128, 64), nn.ReLU(),
            nn.Dropout(dropout), nn.Linear(64, 10))

    def forward(self, x):
        return self.classifier(self.features(x))


def build(name, dropout=0.0):
    return {'lenet': LeNet5, 'vgg11': VGG11MNIST}[name](dropout)
