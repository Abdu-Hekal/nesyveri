import torch
import torch.nn as nn

class SimpleEventCNNnoSoftmax(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, (3, 3))
        self.conv2 = nn.Conv2d(8, 16, (3, 3))
        self.conv3 = nn.Conv2d(16, 32, (3, 3))
        self.relu = nn.ReLU()
        self.avg_pool = nn.AvgPool2d(2, 2)
        self.flatten = nn.Flatten(start_dim=1)
        self.dense = nn.Linear(in_features=32, out_features=num_classes)

    def forward(self, input_image):
        x = self.avg_pool(self.relu(self.conv1(input_image)))
        x = self.avg_pool(self.relu(self.conv2(x)))
        x = self.avg_pool(self.relu(self.conv3(x)))

        x = self.flatten(x)
        x = self.dense(x)

        return x


class Normalize(nn.Module):
    def __init__(self, mean, std):
        super().__init__()
        mean = torch.tensor(mean).view(1, -1, 1, 1)
        std = torch.tensor(std).view(1, -1, 1, 1)
        self.register_buffer("mean", mean)
        self.register_buffer("std", std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std


class NormalizedSimpleEventCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.norm = Normalize(mean=(0.1307,), std=(0.3081,))
        self.base = SimpleEventCNNnoSoftmax(num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(self.norm(x))