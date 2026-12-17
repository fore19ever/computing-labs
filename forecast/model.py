import torch
from torch import nn


class FlowGRU(nn.Module):
    def __init__(self):
        super().__init__()
        self.spatial = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1), nn.BatchNorm2d(8), nn.ReLU(),
            nn.Flatten(), nn.Linear(8 * 16 * 8, 128), nn.ReLU()
        )
        self.temporal = nn.GRU(128, 64, batch_first=True)
        self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(64, 4 * 2 * 16 * 8))

    def forward(self, x):
        batch, steps = x.shape[:2]
        frames = self.spatial(x.flatten(0, 1))
        _, hidden = self.temporal(frames.reshape(batch, steps, -1))
        hourly = self.head(hidden[-1]).reshape(batch, 4, 2, 16, 8)
        return torch.cumsum(hourly, dim=1)[:, [0, 1, 3]]
