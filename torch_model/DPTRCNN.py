import torch
import torch.nn.functional as F
from torch import nn


# DPTRCNN 
class DPTRCNN(nn.Module):
    def __init__(self, num_classes, default_lr=5e-3):
        super().__init__()
        self.lr = default_lr
        self.tfrb1a = TfRb1D(1, 16, conv_kernel=16, res_kernel=4)
        self.tfrb1b = TfRb1D(16, 32, conv_kernel=4, res_kernel=2)
        self.tfrb2a = TfRb1D(1, 16, conv_kernel=64, res_kernel=3)
        self.tfrb2b = TfRb1D(16, 32, conv_kernel=8, res_kernel=8)
        self.tfrb2c = TfRb1D(32, 64, conv_kernel=2, res_kernel=2)
        self.fc1 = nn.Linear(32 + 64, 64)
        self.fc2 = nn.Linear(64, num_classes)

    def forward(self, x):  
        x1 = self.tfrb1b(self.tfrb1a(x)).mean(dim=-1)  
        x2 = self.tfrb2c(self.tfrb2b(self.tfrb2a(x))).mean(dim=-1)
        x = torch.cat((x1, x2), dim=1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)
        return x

class ChannelLayerNorm(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):  # x: (B, C, T)
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class TfRb1D(nn.Module):
    def __init__(self, in_channels, out_channels, conv_kernel, res_kernel, stride=2):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size=conv_kernel, stride=stride,padding=(conv_kernel - stride) // 2)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.norm = ChannelLayerNorm(out_channels)
        self.res_conv1 = nn.Conv1d(out_channels, out_channels, kernel_size=res_kernel, padding="same")
        self.res_bn1 = nn.BatchNorm1d(out_channels)
        self.res_conv2 = nn.Conv1d(out_channels, out_channels, kernel_size=res_kernel, padding="same")
        self.res_bn2 = nn.BatchNorm1d(out_channels)

    def forward(self, x):
        x = self.pool(F.relu(self.conv(x)))
        lx = self.norm(x)
        fx = self.res_bn2(self.res_conv2(F.relu(self.res_bn1(self.res_conv1(lx)))))
        return F.relu(fx + lx) + lx

