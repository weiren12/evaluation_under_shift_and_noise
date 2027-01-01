import torch
import torch.nn.functional as F
from torch import nn

from torch_model.BuildingBlocks import (
    LayerNorm1DCF,
    MidpointConvNeXtBlock1D,
    MidpointResBlock1D,
    SinusoidalPE,
)


# Original Model
class Mp512Net(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, act="relu")
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):                                      
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))      
        x1 = self.mpres1(x)                                    
        x2 = self.mpres2(x)
        x3 = self.mpres3(x)
        x = torch.cat([x1, x2, x3], dim=2)                     
        x = self.gap(x).squeeze(-1)                            
        x = self.fc(x)
        return x


## CNN-based model variants 
# Convolution Block Attention Module (CBAM)
class MP512CBAMNet(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, attn="cbam", act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, attn="cbam", act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, attn="cbam", act="relu")
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.mpres1(x)
        x2 = self.mpres2(x)
        x3 = self.mpres3(x)
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# Efficient Channel Attention (ECA)
class MP512ECANet(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, attn="eca", act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, attn="eca", act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, attn="eca", act="relu")
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.mpres1(x)
        x2 = self.mpres2(x)
        x3 = self.mpres3(x)
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# Squeeze-and-Excitation (SE)
class MP512SENet(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, attn="se", act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, attn="se", act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, attn="se", act="relu")
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.mpres1(x)
        x2 = self.mpres2(x)
        x3 = self.mpres3(x)
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# Shrinkage Block
class MP512ShrinkageNet(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3, shrink_reduction=4):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, attn="shrink", shrink_reduction=shrink_reduction, act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, attn="shrink", shrink_reduction=shrink_reduction, act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, attn="shrink", shrink_reduction=shrink_reduction, act="relu")
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.mpres1(x)
        x2 = self.mpres2(x)
        x3 = self.mpres3(x)
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x


# ConvNeXt Structure
class MP512ConvNeXt(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpcnx1 = MidpointConvNeXtBlock1D(16, 16, kernel_size=9)
        self.mpcnx2 = MidpointConvNeXtBlock1D(16, 16, kernel_size=6)
        self.mpcnx3 = MidpointConvNeXtBlock1D(16, 16, kernel_size=3)
        self.norm = LayerNorm1DCF(16)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def forward(self, x):                                      
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))      
        x1 = self.mpcnx1(x)                                    
        x2 = self.mpcnx2(x)
        x3 = self.mpcnx3(x)
        x = torch.cat([x1, x2, x3], dim=2)                     
        x = self.gap(self.norm(x)).squeeze(-1)                 
        x = self.fc(x)
        return x


## RNN-based variants
# LSTM
class MP512LSTM(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, act="relu")
        self.lstm = nn.LSTM(16, 16, num_layers=1, batch_first=True, bidirectional=False)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def head(self, x):                                         
        out, _ = self.lstm(x.transpose(2, 1).contiguous())
        return out.transpose(2, 1).contiguous()

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.head(self.mpres1(x))
        x2 = self.head(self.mpres2(x))
        x3 = self.head(self.mpres3(x))
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# BiLSTM
class MP512BiLSTM(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, act="relu")
        self.lstm = nn.LSTM(16, 8, num_layers=1, batch_first=True, bidirectional=True)   # 2 x 8 = 16 out
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def head(self, x):
        out, _ = self.lstm(x.transpose(2, 1).contiguous())
        return out.transpose(2, 1).contiguous()

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.head(self.mpres1(x))
        x2 = self.head(self.mpres2(x))
        x3 = self.head(self.mpres3(x))
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# GRU
class MP512GRU(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, act="relu")
        self.gru = nn.GRU(16, 16, num_layers=1, batch_first=True, bidirectional=False)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def head(self, x):
        out, _ = self.gru(x.transpose(2, 1).contiguous())
        return out.transpose(2, 1).contiguous()

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.head(self.mpres1(x))
        x2 = self.head(self.mpres2(x))
        x3 = self.head(self.mpres3(x))
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# BiGRU
class MP512BiGRU(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, act="relu")
        self.gru = nn.GRU(16, 8, num_layers=1, batch_first=True, bidirectional=True)     
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def head(self, x):
        out, _ = self.gru(x.transpose(2, 1).contiguous())
        return out.transpose(2, 1).contiguous()

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.head(self.mpres1(x))
        x2 = self.head(self.mpres2(x))
        x3 = self.head(self.mpres3(x))
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

## Transformer-based variants
# Transformer
class MP512Transformer(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, act="relu")
        self.pos_enc = SinusoidalPE(d_model=16)
        self.trans = nn.TransformerEncoderLayer(d_model=16, nhead=4, dim_feedforward=32, dropout=0.1, batch_first=True)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def head(self, x):                                         
        x = x.transpose(2, 1).contiguous()                     
        x = self.trans(self.pos_enc(x))                        
        return x.transpose(2, 1).contiguous()                  

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.head(self.mpres1(x))
        x2 = self.head(self.mpres2(x))
        x3 = self.head(self.mpres3(x))
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x


# Self-Attention (SA)
class MP512SA(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, act="relu")
        self.pos_enc = SinusoidalPE(d_model=16)
        self.sa = nn.MultiheadAttention(embed_dim=16, num_heads=1, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(16)
        self.attn_map = None                                   
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def head(self, x):
        x = self.pos_enc(x.transpose(2, 1).contiguous())      
        sa_out, attn = self.sa(x, x, x, need_weights=True)    
        self.attn_map.append(attn.detach())
        x = self.norm(x + sa_out)                              
        return x.transpose(2, 1).contiguous()

    def forward(self, x):
        self.attn_map = []
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.head(self.mpres1(x))
        x2 = self.head(self.mpres2(x))
        x3 = self.head(self.mpres3(x))
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# Multihead attention (MHA)
class MP512MHA(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 512, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.mpres1 = MidpointResBlock1D(16, 16, kernel_size=9, act="relu")
        self.mpres2 = MidpointResBlock1D(16, 16, kernel_size=6, act="relu")
        self.mpres3 = MidpointResBlock1D(16, 16, kernel_size=3, act="relu")
        self.pos_enc = SinusoidalPE(d_model=16)
        self.sa = nn.MultiheadAttention(embed_dim=16, num_heads=4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(16)
        self.attn_map = None                                  
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(16, num_classes)

    def head(self, x):
        x = self.pos_enc(x.transpose(2, 1).contiguous())
        sa_out, attn = self.sa(x, x, x, need_weights=True)     
        self.attn_map.append(attn.detach())
        x = self.norm(x + sa_out)
        return x.transpose(2, 1).contiguous()

    def forward(self, x):
        self.attn_map = []
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x1 = self.head(self.mpres1(x))
        x2 = self.head(self.mpres2(x))
        x3 = self.head(self.mpres3(x))
        x = torch.cat([x1, x2, x3], dim=2)
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x


## Model List
Mp512Family = {
    "Mp512Net": Mp512Net,
    "MP512CBAMNet": MP512CBAMNet,
    "MP512ECANet": MP512ECANet,
    "MP512SENet": MP512SENet,
    "MP512ShrinkageNet": MP512ShrinkageNet,
    "MP512ConvNeXt": MP512ConvNeXt,
    "MP512LSTM": MP512LSTM,
    "MP512BiLSTM": MP512BiLSTM,
    "MP512GRU": MP512GRU,
    "MP512BiGRU": MP512BiGRU,
    "MP512Transformer": MP512Transformer,
    "MP512SA": MP512SA,
    "MP512MHA": MP512MHA,
}


def get_model(name, num_classes, **kwargs):
    if name not in Mp512Family:
        raise ValueError(f"Unknown model '{name}'. Available: {list(Mp512Family)}")
    return Mp512Family[name](num_classes=num_classes, **kwargs)