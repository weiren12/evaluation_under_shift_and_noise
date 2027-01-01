import torch
import torch.nn.functional as F
from timm.layers import DropPath, trunc_normal_
from torch import nn


## ConvNeXt Block
class ConvNeXtBlock(nn.Module):
    def __init__(self, dim, drop_path=0.0, layer_scale_init_value=1e-6):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim) 
        self.norm = LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, 4 * dim)  
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(4 * dim, dim)
        self.gamma = (nn.Parameter(layer_scale_init_value * torch.ones(dim), requires_grad=True)if layer_scale_init_value > 0 else None)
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

class ConvNeXt1DModel(nn.Module):
    def __init__(self,in_chans=1,
        num_classes=3,
        depths=None,
        dims=None,
        drop_path_rate=0.0,
        layer_scale_init_value=1e-6,
        head_init_scale=1.0,
        default_lr=5e-3,
    ):
        if depths is None:
            depths = [3, 3, 9, 3]
        if dims is None:
            dims = [96, 192, 384, 768]
        super().__init__()
        self.lr = default_lr

        self.downsample_layers = (nn.ModuleList()) 
        stem = nn.Sequential(
            nn.Conv1d(in_chans, dims[0], kernel_size=4, stride=4),
            LayerNorm(dims[0], eps=1e-6, data_format="channels_first"),
        )
        self.downsample_layers.append(stem)
        for i in range(3):
            downsample_layer = nn.Sequential(
                LayerNorm(dims[i], eps=1e-6, data_format="channels_first"),
                nn.Conv1d(dims[i], dims[i + 1], kernel_size=2, stride=2),
            )
            self.downsample_layers.append(downsample_layer)

        self.stages = (nn.ModuleList())  
        dp_rates = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths))]
        cur = 0
        for i in range(4):
            stage = nn.Sequential(
                *[
                    ConvNeXtBlock(
                        dim=dims[i],
                        drop_path=dp_rates[cur + j],
                        layer_scale_init_value=layer_scale_init_value,
                    )
                    for j in range(depths[i])
                ]
            )
            self.stages.append(stage)
            cur += depths[i]

        self.norm = nn.LayerNorm(dims[-1], eps=1e-6)  
        self.head = nn.Linear(dims[-1], num_classes)

        self.apply(self._init_weights)
        self.head.weight.data.mul_(head_init_scale)
        self.head.bias.data.mul_(head_init_scale)

    def _init_weights(self, m):
        if isinstance(m, (nn.Conv1d, nn.Linear)):
            trunc_normal_(m.weight, std=0.02)
            nn.init.constant_(m.bias, 0)

    def forward_features(self, x):
        for i in range(4):
            x = self.downsample_layers[i](x)
            x = self.stages[i](x)
        return self.norm(x.mean(-1))  

    def forward(self, x):
        x = self.forward_features(x)
        x = self.head(x)
        return x


class LayerNorm(nn.Module):

    def __init__(self, normalized_shape, eps=1e-6, data_format="channels_last"):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.eps = eps
        self.data_format = data_format
        if self.data_format not in ["channels_last", "channels_first"]:
            raise NotImplementedError
        self.normalized_shape = (normalized_shape,)

    def forward(self, x):
        if self.data_format == "channels_last":
            return F.layer_norm(
                x, self.normalized_shape, self.weight, self.bias, self.eps
            )
        elif self.data_format == "channels_first":
            u = x.mean(1, keepdim=True)
            s = (x - u).pow(2).mean(1, keepdim=True)
            x = (x - u) / torch.sqrt(s + self.eps)
            x = self.weight[:, None] * x + self.bias[:, None]
            return x


def ConvNeXt1D(version="tiny", **kwargs):
    layersDepth = {
        "atto": [2, 2, 6, 2],   
        "femto": [2, 2, 6, 2],  
        "pico": [2, 2, 6, 2],   
        "tiny": [3, 3, 9, 3],
        "small": [3, 3, 27, 3],
        "base": [3, 3, 27, 3],
        "large": [3, 3, 27, 3],
        "xlarge": [3, 3, 27, 3],
    }
    dims = {
        "atto": [40, 80, 160, 320],
        "femto": [48, 96, 192, 384],
        "pico": [64, 128, 256, 512],
        "nano": [48, 96, 144, 192],
        "micro": [64, 128, 256, 512],
        "tiny": [96, 192, 384, 768],
        "small": [96, 192, 384, 768],
        "base": [128, 256, 512, 1024],
        "large": [192, 384, 768, 1536],
        "xlarge": [256, 512, 1024, 2048],
    }
    return ConvNeXt1DModel(depths=layersDepth[version], dims=dims[version], **kwargs)


def ConvNeXt1Datto(**kwargs):
    return ConvNeXt1D("atto", **kwargs)


def ConvNeXt1Dfemto(**kwargs):
    return ConvNeXt1D("femto", **kwargs)


def ConvNeXt1Dpico(**kwargs):
    return ConvNeXt1D("pico", **kwargs)


def ConvNeXt1Dnano(**kwargs):
    return ConvNeXt1D("nano", **kwargs)


def ConvNeXt1Dmicro(**kwargs):
    return ConvNeXt1D("micro", **kwargs)


def ConvNeXt1Dtiny(**kwargs):
    return ConvNeXt1D("tiny", **kwargs)


def ConvNeXt1Dsmall(**kwargs):
    return ConvNeXt1D("small", **kwargs)


def ConvNeXt1Dbase(**kwargs):
    return ConvNeXt1D("base", **kwargs)


def ConvNeXt1Dlarge(**kwargs):
    return ConvNeXt1D("large", **kwargs)


def ConvNeXt1Dxlarge(**kwargs):
    return ConvNeXt1D("xlarge", **kwargs)
