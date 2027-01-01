import math

import torch
import torch.nn.functional as F
from timm.layers import DropPath
from torch import nn


def make_attn(attn, channels, shrink_reduction=4):
    if attn == "cbam":
        return CBAMBlock1D(channels, ratio=4, kernel_size=7)
    if attn == "se":
        return SEBlock1D(channels, reduction_ratio=4)
    if attn == "eca":
        return ECABlock1D(channels)
    if attn == "shrink":
        return ShrinkageBlock1D(channels, reduction=shrink_reduction)
    return nn.Identity()


class SameConv1d(nn.Conv1d):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1, bias=False):
        super().__init__(in_channels, out_channels, kernel_size, stride=stride, padding=0, bias=bias)
        self.pad = ((kernel_size - 1) // 2, kernel_size // 2)

    def forward(self, x):
        return super().forward(F.pad(x, self.pad))


class ConvBlock1Dv1(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, planes: int, kernel_size=3, strides=1, attn=None, shrink_reduction=4):
        super().__init__()
        out_channels = planes * self.expansion
        pad1 = "same" if strides == 1 else kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, planes, kernel_size, padding=pad1, stride=strides, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size, padding="same", stride=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.attn = make_attn(attn, out_channels, shrink_reduction)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.attn(x) 
        return F.relu(x)

class ResBlock1Dv1(nn.Module):
    expansion = 1
    preact = False 

    def __init__(self, in_channels: int, planes: int, kernel_size=3, strides=1,attn=None, shrink_reduction=4):
        super().__init__()
        out_channels = planes * self.expansion
        self.conv1 = SameConv1d(in_channels, planes, kernel_size, stride=strides)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = SameConv1d(planes, planes, kernel_size, stride=1)
        self.bn2 = nn.BatchNorm1d(planes)
        self.attn = make_attn(attn, out_channels, shrink_reduction)
        self.downsample = None
        if strides != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=strides, bias=False),
                nn.BatchNorm1d(out_channels))

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.attn(x)                                       
        return F.relu(x + identity)


class MidpointResBlock1D(nn.Module):
    expansion = 1
    def __init__(self, in_channels: int, planes: int, kernel_size=3,
                 attn=None, attn_mid=False, shrink_reduction=4, act="elu"):
        super().__init__()
        out_channels = planes * self.expansion
        self.act = F.elu if act == "elu" else F.relu
        self.conv1 = nn.Conv1d(in_channels, planes, kernel_size, padding="same", bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = nn.Conv1d(planes, planes, kernel_size, padding="same", bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv3 = nn.Conv1d(planes, planes, kernel_size, padding="same", bias=False)
        self.bn3 = nn.BatchNorm1d(planes)
        self.conv4 = nn.Conv1d(planes, planes, kernel_size, padding="same", bias=False)
        self.bn4 = nn.BatchNorm1d(planes)
        self.attn_m = make_attn(attn, out_channels, shrink_reduction) if attn_mid else nn.Identity()
        self.attn = make_attn(attn, out_channels, shrink_reduction)
        self.downsample = None
        if in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm1d(out_channels))

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        x = self.act(self.bn1(self.conv1(x)))
        x = self.act(self.bn2(self.conv2(x)))
        x = self.attn_m(x)                                     # Version B only (Identity in A)
        mid = x + identity                                     # N_mid = F1(N_in) + N_in
        out = self.act(self.bn3(self.conv3(0.5 * mid)))
        out = self.act(self.bn4(self.conv4(out)))
        out = self.attn(out)                                   # both versions
        return out + identity                                  # N_out = F2(0.5·N_mid) + N_in

class ResBlock1Dv2(nn.Module):
    expansion = 1
    preact = True

    def __init__(self, in_channels: int, planes: int, kernel_size=3, strides=1):
        super().__init__()
        out_channels = planes * self.expansion

        self.bn1 = nn.BatchNorm1d(in_channels)
        self.conv1 = SameConv1d(in_channels, planes, kernel_size, stride=strides)
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv2 = SameConv1d(planes, out_channels, kernel_size, stride=1)
        self.downsample = None
        if strides != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=out_channels,
                    kernel_size=1,
                    stride=strides,
                    bias=False,
                ),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        out = F.relu(self.bn1(x))
        # FIX: the identity path carries the raw x (He et al. 2016, "Identity Mappings").
        # Only the projection shortcut uses the pre-activated input.
        identity = self.downsample(out) if self.downsample is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + identity


class BottleNeck1Dv1(nn.Module):
    expansion = 4
    preact = False

    def __init__(self, in_channels: int, planes: int, kernel_size=3, strides = 1, stride_on="conv1"):
        super().__init__()
        assert stride_on in ("conv1", "conv2"), "stride_on must be 'conv1' or 'conv2'"
        out_channels = planes * self.expansion
        s1 = strides if stride_on == "conv1" else 1
        s2 = strides if stride_on == "conv2" else 1

        self.conv1 = nn.Conv1d(in_channels,planes,kernel_size=1,stride=s1,bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = SameConv1d(planes, planes, kernel_size, stride=s2)  
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv3 = nn.Conv1d(planes,out_channels,kernel_size=1,stride=1,bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels)
        self.downsample = None 
        if strides != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels,out_channels,kernel_size=1, stride=strides,bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward (self,x):
        identity = self.downsample(x) if self.downsample is not None else x
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = F.relu(x + identity)
        return x

class BottleNeck1Dv2(nn.Module):
    expansion = 4
    preact = True  

    def __init__(self, in_channels: int, planes: int, kernel_size=3, strides=1, stride_on="conv1"):
        super().__init__()
        assert stride_on in ("conv1", "conv2"), "stride_on must be 'conv1' or 'conv2'"
        out_channels = planes * self.expansion
        s1 = strides if stride_on == "conv1" else 1
        s2 = strides if stride_on == "conv2" else 1
        self.bn1 = nn.BatchNorm1d(in_channels)  # FIX: bn1 acts on the block input (in_channels, not planes)
        self.conv1 = nn.Conv1d(in_channels,planes,kernel_size=1,stride=s1,bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv2 = SameConv1d(planes, planes, kernel_size, stride=s2)  # FIX: even kernels
        self.bn3 = nn.BatchNorm1d(planes)
        self.conv3 = nn.Conv1d(planes,out_channels,kernel_size=1,bias=False)
        self.downsample = None  # FIX: attribute was missing when no projection is needed
        if strides != 1 or in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels,out_channels,kernel_size=1, stride=strides,bias=False)


    def forward (self,x):
        out = F.relu(self.bn1(x))
        # FIX: raw x on the identity path; pre-activated input only for the projection
        identity = self.downsample(out) if self.downsample is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out = self.conv3(F.relu(self.bn3(out)))
        return out + identity

# -------------------- MobileNet --------------------#
def make_divisible(value, divisor=8, min_value=None, round_down_protect=True):
    if min_value is None:
        min_value = divisor

    new_value = max(min_value, int(value + divisor / 2) // divisor * divisor)
    if round_down_protect and new_value < 0.9 * value:
        new_value += divisor

    return new_value

class UniversalInvertedBottleNeck1D(nn.Module):
    def __init__(
        self,
        in_channels,
        out_channels,
        expand_ratio,
        start_dw_kernel_size,
        middle_dw_kernel_size,
        stride,
        middle_dw_downsample: bool = True,
        use_layer_scale=False,
        layer_scale_init_value=1e-5,
    ):
        super().__init__()

        self.start_dw_kernel_size = start_dw_kernel_size
        self.middle_dw_kernel_size = middle_dw_kernel_size
        middle_dw_downsample = middle_dw_downsample and bool(middle_dw_kernel_size)
        assert stride == 1 or start_dw_kernel_size or middle_dw_kernel_size, \
            "stride > 1 needs a start or a middle depthwise conv"

        if start_dw_kernel_size:
            self.start_dw_conv = nn.Conv1d(
                in_channels,
                in_channels,
                start_dw_kernel_size,
                stride if not middle_dw_downsample else 1,
                (start_dw_kernel_size - 1) // 2,
                groups=in_channels,
                bias=False,
            )
            self.start_dw_norm = nn.BatchNorm1d(in_channels)

        expand_channels = make_divisible(in_channels * expand_ratio, 8)
        self.expand_conv = nn.Conv1d(in_channels, expand_channels, 1, 1, bias=False)
        self.expand_norm = nn.BatchNorm1d(expand_channels)
        self.expand_act = nn.ReLU(inplace=True)

        if middle_dw_kernel_size:
            self.middle_dw_conv = nn.Conv1d(
                expand_channels,
                expand_channels,
                middle_dw_kernel_size,
                stride if middle_dw_downsample else 1,
                (middle_dw_kernel_size - 1) // 2,
                groups=expand_channels,
                bias=False,
            )
            self.middle_dw_norm = nn.BatchNorm1d(expand_channels)
            self.middle_dw_act = nn.ReLU(inplace=True)

        self.proj_conv = nn.Conv1d(expand_channels, out_channels, 1, 1, bias=False)
        self.proj_norm = nn.BatchNorm1d(out_channels)

        if use_layer_scale:
            self.gamma = nn.Parameter(
                layer_scale_init_value * torch.ones(out_channels), requires_grad=True
            )

        self.use_layer_scale = use_layer_scale
        self.identity = stride == 1 and in_channels == out_channels

    def forward(self, x):
        shortcut = x

        if self.start_dw_kernel_size:
            x = self.start_dw_norm(self.start_dw_conv(x))

        x = self.expand_act(self.expand_norm(self.expand_conv(x)))

        if self.middle_dw_kernel_size:
            x = self.middle_dw_act(self.middle_dw_norm(self.middle_dw_conv(x)))

        x = self.proj_norm(self.proj_conv(x))

        if self.use_layer_scale:
            x = self.gamma.view(1, -1, 1) * x

        return x + shortcut if self.identity else x


class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-6, kernel_size=7):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding="same", groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)  
        self.pwconv1 = nn.Linear(dim, 4 * dim)  
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x):
        input = x                      
        x = self.dwconv(x)             
        x = x.permute(0, 2, 1)         
        x = self.norm(x)               
        x = self.pwconv1(x)            
        x = self.act(x)
        x = self.pwconv2(x)            
        if self.gamma is not None:
            x = self.gamma * x
        x = x.permute(0, 2, 1)         
        x = input + self.drop_path(x)
        return x


class LayerNorm1DCF(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(dim, eps=eps)

    def forward(self, x):                                      
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


class ConvNeXtBranch1D(nn.Module):

    def __init__(self, dim, kernel_size=7, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding="same", groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (
            nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)
            if layer_scale_init_value > 0
            else None
        )

    def forward(self, x):              # (N, C, L)
        x = self.dwconv(x)
        x = x.permute(0, 2, 1)         # (N, L, C)
        x = self.pwconv2(self.act(self.pwconv1(self.norm(x))))
        if self.gamma is not None:
            x = self.gamma * x
        return x.permute(0, 2, 1)      # (N, C, L)


class MidpointConvNeXtBlock1D(nn.Module):
    def __init__(self, in_channels: int, planes: int, kernel_size=7, layer_scale_init_value=1e-6):
        super().__init__()
        self.downsample = None
        if in_channels != planes:      # projection shortcut when channels change (as in MpRB)
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, planes, kernel_size=1, bias=False),
                nn.BatchNorm1d(planes))
        self.f1 = nn.Sequential(
            ConvNeXtBranch1D(planes, kernel_size, layer_scale_init_value=0),        # unit1 (no gamma)
            ConvNeXtBranch1D(planes, kernel_size, layer_scale_init_value))          # unit2
        self.f2 = nn.Sequential(
            ConvNeXtBranch1D(planes, kernel_size, layer_scale_init_value=0),        # unit3 (no gamma)
            ConvNeXtBranch1D(planes, kernel_size, layer_scale_init_value))          # unit4

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        mid = self.f1(identity) + identity                     # N_mid = F1(N_in) + N_in
        return self.f2(0.5 * mid) + identity                   # N_out = F2(0.5·N_mid) + N_in



######################################### Attention Mechanism ###################################################

class SinusoidalPE(nn.Module):

    def __init__(self, d_model=64, max_len=4096):  
        super().__init__()
        pos = torch.arange(max_len).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(1, max_len, d_model)
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x):  # x: (B, T, d)
        return x + self.pe[:, : x.size(1)]

# ------------------------------CNN-based Attention------------------------------#
### CBAMBlock1D Attention Module
## Channel Attention
class ChannelAttention(nn.Module):
    def __init__(self, in_planes, ratio=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.max_pool = nn.AdaptiveMaxPool1d(1)

        self.conv1d1 = nn.Conv1d(in_planes, max(in_planes // ratio, 1), 1, bias=False)
        self.conv1d2 = nn.Conv1d(max(in_planes // ratio, 1), in_planes, 1, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = self.conv1d2(F.relu(self.conv1d1(self.avg_pool(x))))
        max_out = self.conv1d2(F.relu(self.conv1d1(self.max_pool(x))))
        out = avg_out + max_out
        return self.sigmoid(out)


## Spatial Attention
class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        assert kernel_size in (3, 7), "kernel size must be 3 or 7"
        padding = 3 if kernel_size == 7 else 1

        self.conv1d = nn.Conv1d(2, 1, kernel_size, padding=padding, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg_out = torch.mean(x, dim=1, keepdim=True)
        max_out, _ = torch.max(x, dim=1, keepdim=True)
        x = torch.cat([avg_out, max_out], dim=1)
        x = self.conv1d(x)
        return self.sigmoid(x)


## CBAMBlock1D Block
class CBAMBlock1D(nn.Module):
    def __init__(self, in_planes, ratio=16, kernel_size=7):
        super().__init__()
        self.channel_atten = ChannelAttention(in_planes, ratio)
        self.spatial_atten = SpatialAttention(kernel_size)

    def forward(self, x):
        x = x * self.channel_atten(x)
        x = x * self.spatial_atten(x)
        return x


class SEBlock1D(nn.Module):
    def __init__(self, channel, reduction_ratio=16):
        super().__init__()
        hidden = max(1, channel // reduction_ratio)
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excite = nn.Sequential(
            nn.Linear(channel, hidden, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channel, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):  
        y = self.squeeze(x).flatten(1)  
        y = self.excite(y).unsqueeze(-1)  
        return x * y


class ECABlock1D(nn.Module):
    def __init__(self, channel: int, gamma=2, b=1):
        super().__init__()
        self.channels = channel
        self.gamma = gamma
        self.b = b
        self.kernel_size = self.adaptive_kernel_size()
        self.conv1d = nn.Conv1d(
            1,
            1,
            kernel_size=self.kernel_size,
            padding=(self.kernel_size - 1) // 2,
            bias=False,
        )
        self.sigmoid = nn.Sigmoid()

    def adaptive_kernel_size(self):
        k = int(abs((math.log2(self.channels) + self.b) / (self.gamma)))

        self.kernel_size = k if k % 2 == 1 else k + 1
        return self.kernel_size

    def forward(self, x):
        y = torch.mean(x, dim=2, keepdim=True).transpose(-1, -2)  
        y = self.conv1d(y)
        y = self.sigmoid(y).transpose(-1, -2)
        return x * y

class ShrinkageBlock1D(nn.Module):
    def __init__(self, channels, reduction=4):                 
        super().__init__()
        hidden = channels // reduction
        self.fc1 = nn.Linear(channels, hidden)
        self.bn = nn.BatchNorm1d(hidden)
        self.fc2 = nn.Linear(hidden, channels)

    def forward(self, x):                                      
        abs_mean = x.abs().mean(dim=-1)                        
        alpha = torch.sigmoid(self.fc2(F.relu(self.bn(self.fc1(abs_mean)))))   
        tau = (alpha * abs_mean).unsqueeze(-1)                 
        return torch.sign(x) * F.relu(x.abs() - tau)           

# ----------------ResBlock + CNN-based Attention----------------#
class ResBlock1Dv1CAtt(nn.Module):
    expansion = 1
    preact = False

    def make_attention(self, channels):
        raise NotImplementedError


    def __init__(self, in_channels: int, planes: int, kernel_size=3, strides=1):
        super().__init__()
        out_channels = planes * self.expansion

        self.conv1 = SameConv1d(in_channels, planes, kernel_size, stride=strides)
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = SameConv1d(planes, planes, kernel_size, stride=1)
        self.bn2 = nn.BatchNorm1d(planes)
        self.attn = self.make_attention(out_channels)
        self.downsample = None
        if strides != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels=in_channels,out_channels=out_channels,kernel_size=1,stride=strides,bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        x = self.attn(x)
        x = F.relu(x + identity)
        return x


class ResBlock1Dv2CAtt(nn.Module):
    expansion = 1
    preact = True

    def make_attention(self, channels):
        raise NotImplementedError

    def __init__(self, in_channels: int, planes: int, kernel_size=3, strides=1):
        super().__init__()
        out_channels = planes * self.expansion

        self.bn1 = nn.BatchNorm1d(in_channels)
        self.conv1 = SameConv1d(in_channels, planes, kernel_size, stride=strides)
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv2 = SameConv1d(planes, out_channels, kernel_size, stride=1)
        self.attn = self.make_attention(out_channels)
        self.downsample = None
        if strides != 1 or in_channels != out_channels:
            self.downsample = nn.Conv1d(in_channels=in_channels,out_channels=out_channels,kernel_size=1,stride=strides,bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        identity = self.downsample(out) if self.downsample is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out = self.attn(out)
        return out + identity


class BottleNeck1Dv1CAtt(nn.Module):
    expansion = 4
    preact = False

    def make_attention(self, channels):
        raise NotImplementedError

    def __init__(
        self, in_channels: int, planes: int, kernel_size=3, strides=1, stride_on="conv1"
    ):
        super().__init__()
        assert stride_on in ("conv1", "conv2"), "stride_on must be 'conv1' or 'conv2'"
        out_channels = planes * self.expansion
        s1 = strides if stride_on == "conv1" else 1
        s2 = strides if stride_on == "conv2" else 1

        self.conv1 = nn.Conv1d(
            in_channels, planes, kernel_size=1, stride=s1, bias=False
        )
        self.bn1 = nn.BatchNorm1d(planes)
        self.conv2 = SameConv1d(planes, planes, kernel_size, stride=s2)  
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv3 = nn.Conv1d(
            planes, out_channels, kernel_size=1, stride=1, bias=False
        )
        self.bn3 = nn.BatchNorm1d(out_channels)
        self.attn = self.make_attention(out_channels)
        self.downsample = None
        if strides != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=strides, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.bn3(self.conv3(x))
        x = self.attn(x)
        x = F.relu(x + identity)

        return x


class BottleNeck1Dv2CAtt(nn.Module):
    expansion = 4
    preact = True

    def make_attention(self, channels):
        raise NotImplementedError

    def __init__(
        self, in_channels: int, planes: int, kernel_size=3, strides=1, stride_on="conv1"
    ):
        super().__init__()
        assert stride_on in ("conv1", "conv2"), "stride_on must be 'conv1' or 'conv2'"
        out_channels = planes * self.expansion
        s1 = strides if stride_on == "conv1" else 1
        s2 = strides if stride_on == "conv2" else 1
        self.bn1 = nn.BatchNorm1d(in_channels)
        self.conv1 = nn.Conv1d(
            in_channels, planes, kernel_size=1, stride=s1, bias=False
        )
        self.bn2 = nn.BatchNorm1d(planes)
        self.conv2 = SameConv1d(planes, planes, kernel_size, stride=s2)  
        self.bn3 = nn.BatchNorm1d(planes)
        self.conv3 = nn.Conv1d(planes, out_channels, kernel_size=1, bias=False)
        self.attn = self.make_attention(out_channels)
        self.downsample = None
        if strides != 1 or in_channels != out_channels:
            self.downsample = nn.Conv1d(
                in_channels, out_channels, kernel_size=1, stride=strides, bias=False
            )

    def forward(self, x):
        out = F.relu(self.bn1(x))
        identity = self.downsample(out) if self.downsample is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        out = self.conv3(F.relu(self.bn3(out)))
        out = self.attn(out)
        return out + identity

class ResBlock1Dv1CBAM(ResBlock1Dv1CAtt):
    def make_attention(self, channels):
        return CBAMBlock1D(in_planes=channels)

class BottleNeck1Dv1CBAM(BottleNeck1Dv1CAtt):
    def make_attention(self, channels):
        return CBAMBlock1D(in_planes=channels)

class ResBlock1Dv2CBAM(ResBlock1Dv2CAtt):
    def make_attention(self, channels):
        return CBAMBlock1D(in_planes=channels)


class BottleNeck1Dv2CBAM(BottleNeck1Dv2CAtt):
    def make_attention(self, channels):
        return CBAMBlock1D(in_planes=channels)

class ResBlock1Dv1ECA(ResBlock1Dv1CAtt):
    def make_attention(self, channels):
        return ECABlock1D(channel=channels)


class BottleNeck1Dv1ECA(BottleNeck1Dv1CAtt):
    def make_attention(self, channels):
        return ECABlock1D(channel=channels)


class ResBlock1Dv2ECA(ResBlock1Dv2CAtt):
    def make_attention(self, channels):
        return ECABlock1D(channel=channels)


class BottleNeck1Dv2ECA(BottleNeck1Dv2CAtt):
    def make_attention(self, channels):
        return ECABlock1D(channel=channels)


class ResBlock1Dv1SE(ResBlock1Dv1CAtt):
    def make_attention(self, channels):
        return SEBlock1D(channel=channels)


class BottleNeck1Dv1SE(BottleNeck1Dv1CAtt):
    def make_attention(self, channels):
        return SEBlock1D(channel=channels)


class ResBlock1Dv2SE(ResBlock1Dv2CAtt):
    def make_attention(self, channels):
        return SEBlock1D(channel=channels)


class BottleNeck1Dv2SE(BottleNeck1Dv2CAtt):
    def make_attention(self, channels):
        return SEBlock1D(channel=channels)