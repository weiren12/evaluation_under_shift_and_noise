import torch
import torch.nn.functional as F
from torch import nn


# TICNN 
class TICNN(nn.Module):
    def __init__(self, num_classes, default_lr=0.001):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 64, 8
        self.conv1d_1 = KernelDropoutConv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=3, stride=1, padding='same')
        self.bn2 = nn.BatchNorm1d(32)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding='same')
        self.bn3 = nn.BatchNorm1d(64)
        self.conv1d_4 = nn.Conv1d(64, 64, kernel_size=3, stride=1, padding='same')
        self.bn4 = nn.BatchNorm1d(64)
        self.conv1d_5 = nn.Conv1d(64, 64, kernel_size=3, stride=1, padding='same')
        self.bn5 = nn.BatchNorm1d(64)
        self.conv1d_6 = nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=0)
        self.bn6 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(64, 100)
        self.bnf = nn.BatchNorm1d(100)
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x = self.pool(F.relu(self.bn2(self.conv1d_2(x))))
        x = self.pool(F.relu(self.bn3(self.conv1d_3(x))))
        x = self.pool(F.relu(self.bn4(self.conv1d_4(x))))
        x = self.pool(F.relu(self.bn5(self.conv1d_5(x))))
        x = self.pool(F.relu(self.bn6(self.conv1d_6(x))))
        x = self.gap(x).squeeze(-1)
        x = self.fc2(F.relu(self.bnf(self.fc1(x))))
        return x


class KernelDropoutConv1d(nn.Conv1d):
    def __init__(self, *args, p_range=(0.1, 0.9), clean_every=5, **kwargs):
        super().__init__(*args, **kwargs)
        self.p_range = p_range
        self.clean_every = clean_every
        self.n_batch = 0

    def forward(self, x):
        if not self.training:
            return super().forward(x)
        self.n_batch += 1
        if self.n_batch % self.clean_every == 0:
            return super().forward(x)
        p = torch.empty(1).uniform_(*self.p_range).item()
        mask = torch.bernoulli(torch.full_like(self.weight, p))
        return self._conv_forward(x, self.weight * mask / p, self.bias)