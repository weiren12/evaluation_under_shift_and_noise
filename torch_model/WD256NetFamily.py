import torch.nn.functional as F
from torch import nn

from torch_model.BuildingBlocks import (
    ConvBlock1Dv1,
    ConvNeXtBlock,
    LayerNorm1DCF,
    SinusoidalPE,
)


# Original Model
class WD256Net(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=6, stride=1, padding='same')
        self.bn2 = nn.BatchNorm1d(32)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=6, stride=1, padding='same')
        self.bn3 = nn.BatchNorm1d(64)
        self.conv1d_4 = nn.Conv1d(64, 64, kernel_size=6, stride=1, padding='same')
        self.bn4 = nn.BatchNorm1d(64)
        self.conv1d_5 = nn.Conv1d(64, 64, kernel_size=6, stride=1, padding=0)
        self.bn5 = nn.BatchNorm1d(64)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):                                      
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))      
        x = self.pool(F.relu(self.bn2(self.conv1d_2(x))))      
        x = self.pool(F.relu(self.bn3(self.conv1d_3(x))))      
        x = self.pool(F.relu(self.bn4(self.conv1d_4(x))))      
        x = self.pool(F.relu(self.bn5(self.conv1d_5(x))))      
        x = self.gap(x).squeeze(-1)                            
        x = self.fc(x)
        return x

## CNN-based model variants
# Convolution Block Attention Module (CBAM)
class WD256CBAMNet(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = ConvBlock1Dv1(16, 32, kernel_size=6, strides=1, attn="cbam")
        self.conv1d_3 = ConvBlock1Dv1(32, 64, kernel_size=6, strides=1, attn="cbam")
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):                                      
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))      
        x = self.pool(self.conv1d_2(x))                         
        x = self.pool(self.conv1d_3(x))                                                 
        x = self.gap(x).squeeze(-1)                            
        x = self.fc(x)
        return x

# Efficient Channel Attention (ECA)
class WD256ECANet(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = ConvBlock1Dv1(16, 32, kernel_size=6, strides=1, attn="eca")
        self.conv1d_3 = ConvBlock1Dv1(32, 64, kernel_size=6, strides=1, attn="eca")
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x = self.pool(self.conv1d_2(x))
        x = self.pool(self.conv1d_3(x))
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# Squeeze-and-Excitation (SE)
class WD256SENet(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = ConvBlock1Dv1(16, 32, kernel_size=6, strides=1, attn="se")
        self.conv1d_3 = ConvBlock1Dv1(32, 64, kernel_size=6, strides=1, attn="se")
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x = self.pool(self.conv1d_2(x))
        x = self.pool(self.conv1d_3(x))
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# Shrinkage Block
class WD256ShrinkageNet(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3,shrink_reduction=4):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = ConvBlock1Dv1(16, 32, kernel_size=6, strides=1, attn="shrink", shrink_reduction=shrink_reduction)
        self.conv1d_3 = ConvBlock1Dv1(32, 64, kernel_size=6, strides=1, attn="shrink", shrink_reduction=shrink_reduction)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):                                      
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))      
        x = self.pool(self.conv1d_2(x))                         
        x = self.pool(self.conv1d_3(x))                        
        x = self.gap(x).squeeze(-1)                           
        x = self.fc(x)
        return x

# ConvNext Structure
class WD256ConvNeXt(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3, kernel_size=6):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=(k1 - s1) // 2)
        self.bn1 = nn.BatchNorm1d(16)
        self.pool = nn.MaxPool1d(2, stride=2)

        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=1)   
        self.convnext2 = ConvNeXtBlock(32, kernel_size=kernel_size)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=1)   
        self.convnext3 = ConvNeXtBlock(64, kernel_size=kernel_size)
        self.norm = LayerNorm1DCF(64)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)


    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))   
        x = self.pool(self.convnext2(self.conv1d_2(x)))            
        x = self.pool(self.convnext3(self.conv1d_3(x)))            
        x = self.gap(self.norm(x)).squeeze(-1)
        return self.fc(x)

## RNN-based variants
# LSTM
class WD256LSTM(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=6, stride=1, padding='same')
        self.bn2 = nn.BatchNorm1d(32)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=6, stride=1, padding='same')
        self.bn3 = nn.BatchNorm1d(64)
        self.conv1d_4 = nn.Conv1d(64, 64, kernel_size=6, stride=1, padding='same')
        self.bn4 = nn.BatchNorm1d(64)
        self.lstm = nn.LSTM(64, 64, num_layers=1, batch_first=True, bidirectional=False)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):                                      
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))      
        x = self.pool(F.relu(self.bn2(self.conv1d_2(x))))      
        x = self.pool(F.relu(self.bn3(self.conv1d_3(x))))      
        x = self.pool(F.relu(self.bn4(self.conv1d_4(x))))   
        x = x.transpose(2, 1).contiguous()  
        outLSTM, _ = self.lstm(x)
        x = outLSTM.transpose(2, 1).contiguous()
        x = self.gap(x).squeeze(-1)                            
        x = self.fc(x)
        return x

# BiLSTM
class WD256BiLSTM(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=6, stride=1, padding='same')
        self.bn2 = nn.BatchNorm1d(32)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=6, stride=1, padding='same')
        self.bn3 = nn.BatchNorm1d(64)
        self.conv1d_4 = nn.Conv1d(64, 64, kernel_size=6, stride=1, padding='same')
        self.bn4 = nn.BatchNorm1d(64)
        self.lstm = nn.LSTM(64, 32, num_layers=1, batch_first=True, bidirectional=True)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):                                      
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))      
        x = self.pool(F.relu(self.bn2(self.conv1d_2(x))))      
        x = self.pool(F.relu(self.bn3(self.conv1d_3(x))))      
        x = self.pool(F.relu(self.bn4(self.conv1d_4(x))))   
        x = x.transpose(2, 1).contiguous()  
        outLSTM, _ = self.lstm(x)
        x = outLSTM.transpose(2, 1).contiguous()
        x = self.gap(x).squeeze(-1)                            
        x = self.fc(x)
        return x

# GRU
class WD256GRU(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=6, stride=1, padding="same")
        self.bn2 = nn.BatchNorm1d(32)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=6, stride=1, padding="same")
        self.bn3 = nn.BatchNorm1d(64)
        self.conv1d_4 = nn.Conv1d(64, 64, kernel_size=6, stride=1, padding="same")
        self.bn4 = nn.BatchNorm1d(64)
        self.gru = nn.GRU(64, 64, num_layers=1, batch_first=True, bidirectional=False)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x = self.pool(F.relu(self.bn2(self.conv1d_2(x))))
        x = self.pool(F.relu(self.bn3(self.conv1d_3(x))))
        x = self.pool(F.relu(self.bn4(self.conv1d_4(x))))
        x = x.transpose(2, 1).contiguous()
        outGRU, _ = self.gru(x)
        x = outGRU.transpose(2, 1).contiguous()
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

# BiGRU
class WD256BiGRU(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=6, stride=1, padding="same")
        self.bn2 = nn.BatchNorm1d(32)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=6, stride=1, padding="same")
        self.bn3 = nn.BatchNorm1d(64)
        self.conv1d_4 = nn.Conv1d(64, 64, kernel_size=6, stride=1, padding="same")
        self.bn4 = nn.BatchNorm1d(64)
        self.gru = nn.GRU(64, 32, num_layers=1, batch_first=True, bidirectional=True)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x = self.pool(F.relu(self.bn2(self.conv1d_2(x))))
        x = self.pool(F.relu(self.bn3(self.conv1d_3(x))))
        x = self.pool(F.relu(self.bn4(self.conv1d_4(x))))
        x = x.transpose(2, 1).contiguous()
        outGRU, _ = self.gru(x)
        x = outGRU.transpose(2, 1).contiguous()
        x = self.gap(x).squeeze(-1)
        x = self.fc(x)
        return x

## Transformer-based variants
# Transformer
class WD256Transformer(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=6, stride=1, padding='same')
        self.bn2 = nn.BatchNorm1d(32)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=6, stride=1, padding='same')
        self.bn3 = nn.BatchNorm1d(64)
        self.conv1d_4 = nn.Conv1d(64, 64, kernel_size=6, stride=1, padding='same')
        self.bn4 = nn.BatchNorm1d(64)
        self.pos_enc = SinusoidalPE(d_model=64) 
        self.trans = nn.TransformerEncoderLayer(d_model=64, nhead=4, dim_feedforward=128,dropout=0.1, batch_first=True)
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):                                      
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))      
        x = self.pool(F.relu(self.bn2(self.conv1d_2(x))))      
        x = self.pool(F.relu(self.bn3(self.conv1d_3(x))))      
        x = self.pool(F.relu(self.bn4(self.conv1d_4(x))))      
        x = x.transpose(2, 1).contiguous()                     
        x = self.pos_enc(x)                                    
        x = self.trans(x)                                      
        x = x.transpose(2, 1).contiguous()                     
        x = self.gap(x).squeeze(-1)                           
        x = self.fc(x)
        return x

# Self-Attention (SA)
class WD256SA(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=6, stride=1, padding='same')
        self.bn2 = nn.BatchNorm1d(32)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=6, stride=1, padding='same')
        self.bn3 = nn.BatchNorm1d(64)
        self.conv1d_4 = nn.Conv1d(64, 64, kernel_size=6, stride=1, padding='same')
        self.bn4 = nn.BatchNorm1d(64)
        self.pos_enc = SinusoidalPE(d_model=64)
        self.sa = nn.MultiheadAttention(embed_dim=64, num_heads=1, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.attn_map = None                                    
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):                                        
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))        
        x = self.pool(F.relu(self.bn2(self.conv1d_2(x))))       
        x = self.pool(F.relu(self.bn3(self.conv1d_3(x))))        
        x = self.pool(F.relu(self.bn4(self.conv1d_4(x))))        
        x = x.transpose(2, 1).contiguous()                       
        x = self.pos_enc(x)
        sa_out, attn = self.sa(x, x, x, need_weights=True)       
        self.attn_map = attn.detach()
        x = self.norm(x + sa_out)                                
        x = x.transpose(2, 1).contiguous()                       
        x = self.gap(x).squeeze(-1)                              
        x = self.fc(x)
        return x

# Multihead attention (MHA)
class WD256MHA(nn.Module):
    def __init__(self, num_classes, default_lr=1e-3):
        super().__init__()
        self.lr = default_lr
        k1, s1 = 256, 16
        pad = (k1 - s1) // 2
        self.conv1d_1 = nn.Conv1d(1, 16, kernel_size=k1, stride=s1, padding=pad)
        self.bn1 = nn.BatchNorm1d(16)
        self.conv1d_2 = nn.Conv1d(16, 32, kernel_size=6, stride=1, padding='same')
        self.bn2 = nn.BatchNorm1d(32)
        self.conv1d_3 = nn.Conv1d(32, 64, kernel_size=6, stride=1, padding='same')
        self.bn3 = nn.BatchNorm1d(64)
        self.conv1d_4 = nn.Conv1d(64, 64, kernel_size=6, stride=1, padding='same')
        self.bn4 = nn.BatchNorm1d(64)
        self.pos_enc = SinusoidalPE(d_model=64) 
        self.sa = nn.MultiheadAttention(embed_dim=64, num_heads=4, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(64)
        self.attn_map = None                                    
        self.pool = nn.MaxPool1d(2, stride=2)
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(64, num_classes)

    def forward(self, x):                                        
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))       
        x = self.pool(F.relu(self.bn2(self.conv1d_2(x))))        
        x = self.pool(F.relu(self.bn3(self.conv1d_3(x))))        
        x = self.pool(F.relu(self.bn4(self.conv1d_4(x))))        
        x = x.transpose(2, 1).contiguous()                       
        x = self.pos_enc(x)
        sa_out, attn = self.sa(x, x, x, need_weights=True)       
        self.attn_map = attn.detach()
        x = self.norm(x + sa_out)                                
        x = x.transpose(2, 1).contiguous()                       
        x = self.gap(x).squeeze(-1)                              
        x = self.fc(x)
        return x


## Model List
WD256Family = {
    "WD256Net": WD256Net,
    "WD256CBAMNet": WD256CBAMNet,
    "WD256ECANet": WD256ECANet,
    "WD256SENet": WD256SENet,
    "WD256ShrinkageNet": WD256ShrinkageNet,
    "WD256ConvNeXt": WD256ConvNeXt,
    "WD256LSTM": WD256LSTM,
    "WD256BiLSTM": WD256BiLSTM,
    "WD256GRU": WD256GRU,
    "WD256BiGRU": WD256BiGRU,
    "WD256Transformer": WD256Transformer,
    "WD256SA": WD256SA,
    "WD256MHA": WD256MHA,
}

def get_model(name, num_classes, **kwargs):
    if name not in WD256Family:
        raise ValueError(f"Unknown model '{name}'. Available: {list(WD256Family)}")
    return WD256Family[name](num_classes=num_classes, **kwargs)