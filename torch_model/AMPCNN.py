import torch
import torch.nn.functional as F
from torch import nn


## AMPCNN
# Attention: standard scaled dot-product cross-attention between the two channels
# The original paper use the Euclidean match score
class AMPCNN(nn.Module):
    def __init__(self, num_classes, default_lr=1e-4):
        super().__init__()
        self.lr = default_lr
        # Head Part 1
        self.conv1d_11 = nn.Conv1d(1, 16, kernel_size=128, stride=8, padding=60)
        self.bn11 = nn.BatchNorm1d(16)
        self.dense11 = nn.Linear(16, 16)
        self.conv1d_12 = nn.Conv1d(32, 32, kernel_size=3, stride=1, padding=1)
        self.bn12 = nn.BatchNorm1d(32)
        self.conv1d_13 = nn.Conv1d(32, 64, kernel_size=3, stride=1, padding=1)
        self.bn13 = nn.BatchNorm1d(64)
        self.conv1d_14 = nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=1)
        self.bn14 = nn.BatchNorm1d(64)
        self.conv1d_15 = nn.Conv1d(64, 64, kernel_size=3, stride=1, padding=0)
        self.bn15 = nn.BatchNorm1d(64)

        # Head Part 2
        self.conv1d_21 = nn.Conv1d(1, 16, kernel_size=12, stride=4, padding=4)
        self.bn21 = nn.BatchNorm1d(16)
        self.dense21 = nn.Linear(16, 16)
        self.conv1d_22 = nn.Conv1d(32, 32, kernel_size=6, stride=4, padding=1)
        self.bn22 = nn.BatchNorm1d(32)
        self.conv1d_23 = nn.Conv1d(32, 64, kernel_size=3, stride=2, padding=1)
        self.bn23 = nn.BatchNorm1d(64)
        self.tranconv2d_21 = nn.ConvTranspose2d(64, 64, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), output_padding=(1, 0))
        self.bn24 = nn.BatchNorm2d(64)
        self.tranconv2d_22 = nn.ConvTranspose2d(64, 32, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), output_padding=(1, 0))
        self.bn25 = nn.BatchNorm2d(32)
        self.tranconv2d_23 = nn.ConvTranspose2d(32, 16, kernel_size=(3, 1), stride=(2, 1), padding=(1, 0), output_padding=(1, 0))
        self.bn26 = nn.BatchNorm2d(16)

        # Concat
        self.pool = nn.AvgPool1d(2, padding=0, stride=2)
        self.pool2d = nn.AvgPool2d(2, stride=2)  
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(176, 100)
        self.fc2 = nn.Linear(100, num_classes)

    def forward(self, x):
        # Head 1 & 2
        x1 = self.pool(F.relu(self.bn11(self.conv1d_11(x))))
        x2 = self.pool(F.relu(self.bn21(self.conv1d_21(x))))
        x1a = x1.transpose(1, 2).contiguous()
        x2a = x2.transpose(1, 2).contiguous()
        am11 = F.scaled_dot_product_attention(x1a, x2a, x2a)
        am21 = F.scaled_dot_product_attention(x2a, x1a, x1a)
        x1a = F.relu(self.dense11(am11)).transpose(1, 2).contiguous()
        x2a = F.relu(self.dense21(am21)).transpose(1, 2).contiguous()
        x1 = torch.cat((x1, x1a), dim=1)
        x2 = torch.cat((x2, x2a), dim=1)
        # Head 1
        x1 = self.pool(F.relu(self.bn12(self.conv1d_12(x1))))
        x1 = self.pool(F.relu(self.bn13(self.conv1d_13(x1))))
        xmp15 = self.pool(F.relu(self.bn14(self.conv1d_14(x1))))
        xmp16 = self.pool(F.relu(self.bn15(self.conv1d_15(xmp15))))
        gap11 = self.gap(xmp15)
        gap12 = self.gap(xmp16)

        # Head 2
        x2 = self.pool(F.relu(self.bn22(self.conv1d_22(x2))))
        x2 = F.relu(self.bn23(self.conv1d_23(x2)))
        x2 = x2.unsqueeze(2)  
        xmp23 = self.pool2d(F.relu(self.bn24(self.tranconv2d_21(x2))))  
        xmp24 = self.pool2d(F.relu(self.bn25(self.tranconv2d_22(xmp23))))  
        xtc23 = F.relu(self.bn26(self.tranconv2d_23(xmp24)))  

        gap21 = xtc23.mean(dim=(2, 3), keepdim=True).squeeze(-1)  
        gap22 = xmp24.mean(dim=(2, 3), keepdim=True).squeeze(-1)

        # Concat
        x = torch.cat((gap11, gap12, gap21, gap22), dim=1)
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = self.fc2(x)

        return x