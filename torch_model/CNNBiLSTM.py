import torch
import torch.nn.functional as F
from torch import nn


# CNN-BiLSTM
class CNNBiLSTM(nn.Module):
    def __init__(self, num_classes, default_lr=5e-4):
        super().__init__()
        self.lr = default_lr

        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=3, stride=1, padding=1)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=3, stride=1, padding=1)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1)
        self.conv1d_4 = nn.Conv1d(64, 128, kernel_size=3, stride=1, padding=1)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.bilstm = nn.LSTM(
            128, 128, num_layers=1, batch_first=True, bidirectional=True
        )
        self.fc1 = nn.Linear(256, 512)
        self.fc2 = nn.Linear(512, num_classes)

    def forward(self, x):
        # Head 1
        x = self.pool(F.relu(self.conv1d_1(x)))
        x = self.pool(F.relu(self.conv1d_2(x)))
        x = self.pool(F.relu(self.conv1d_3(x)))
        x = self.pool(F.relu(self.conv1d_4(x)))
        x = x.transpose(1, 2).contiguous()
        _, (h_n, _) = self.bilstm(x)
        x = torch.cat([h_n[-2], h_n[-1]], dim=1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x
