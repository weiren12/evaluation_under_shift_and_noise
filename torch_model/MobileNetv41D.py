from torch import nn

from torch_model.BuildingBlocks import UniversalInvertedBottleNeck1D, make_divisible


## MobileNetv4
class ConvBN(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels,out_channels,kernel_size,stride,(kernel_size - 1) // 2,bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class FusedIB1D(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, expand_ratio):
        super().__init__()
        mid_channels = make_divisible(in_channels * expand_ratio, 8)
        self.expand = ConvBN(in_channels, mid_channels, kernel_size, stride)
        self.proj = nn.Sequential(
            nn.Conv1d(mid_channels, out_channels, 1, bias=False),
            nn.BatchNorm1d(out_channels),
        )
        self.identity = stride == 1 and in_channels == out_channels

    def forward(self, x):
        out = self.proj(self.expand(x))
        return out + x if self.identity else out


class MobileNetv41DModel(nn.Module):
    def __init__(self, block_specs, in_channels=1, num_classes=3, default_lr=53-3):
        super().__init__()

        self.lr = default_lr

        c = in_channels
        layers = []
        for block_type, *block_cfg in block_specs:
            if block_type == "conv_bn":
                block = ConvBN
                k, s, f = block_cfg
                layers.append(block(c, f, k, s))
            elif block_type == "fused_ib":
                k, s, f, e = block_cfg
                layers.append(FusedIB1D(c, f, k, s, e))
            elif block_type == "uib":
                block = UniversalInvertedBottleNeck1D
                start_k, middle_k, s, f, e = block_cfg
                layers.append(block(c, f, e, start_k, middle_k, s))
            else:
                raise NotImplementedError
            c = f
        self.features = nn.Sequential(*layers)
        self.avgpool = nn.AdaptiveAvgPool1d(1)
        hidden_channels = 1280
        self.conv = ConvBN(c, hidden_channels, 1)
        self.classifier = nn.Linear(hidden_channels, num_classes)
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm1d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()
            elif isinstance(m, nn.Linear):
                m.weight.data.normal_(0, 0.01)
                nn.init.zeros_(m.bias)


def MobileNetv41D(version="small", in_channels=1, **kwargs):  # FIX: in_channels was fixed to 1 (TypeError)
    blockSpecs = {
        "small": [
            ("conv_bn", 3, 2, 32),
            ("conv_bn", 3, 2, 32),
            ("conv_bn", 1, 1, 32),
            ("conv_bn", 3, 2, 96),
            ("conv_bn", 1, 1, 64),
            ("uib", 5, 5, 2, 96, 3.0),
            ("uib", 0, 3, 1, 96, 2.0),
            ("uib", 0, 3, 1, 96, 2.0),
            ("uib", 0, 3, 1, 96, 2.0),
            ("uib", 0, 3, 1, 96, 2.0),
            ("uib", 3, 0, 1, 96, 4.0),
            ("uib", 3, 3, 2, 128, 6.0),
            ("uib", 5, 5, 1, 128, 4.0),
            ("uib", 0, 5, 1, 128, 4.0),
            ("uib", 0, 5, 1, 128, 3.0),
            ("uib", 0, 3, 1, 128, 4.0),
            ("uib", 0, 3, 1, 128, 4.0),
            ("conv_bn", 1, 1, 960),
        ],
        "medium": [
            ("conv_bn", 3, 2, 32),
            ("fused_ib", 3, 2, 48, 4.0),  # FIX: was conv_bn 3/2 128 + conv_bn 1/1 48 (extra ReLU)
            ("uib", 3, 5, 2, 80, 4.0),
            ("uib", 3, 3, 1, 80, 2.0),
            ("uib", 3, 5, 2, 160, 6.0),
            ("uib", 3, 3, 1, 160, 4.0),
            ("uib", 3, 3, 1, 160, 4.0),
            ("uib", 3, 5, 1, 160, 4.0),
            ("uib", 3, 3, 1, 160, 4.0),
            ("uib", 3, 0, 1, 160, 4.0),
            ("uib", 0, 0, 1, 160, 2.0),
            ("uib", 3, 0, 1, 160, 4.0),
            ("uib", 5, 5, 2, 256, 6.0),
            ("uib", 5, 5, 1, 256, 4.0),
            ("uib", 3, 5, 1, 256, 4.0),
            ("uib", 3, 5, 1, 256, 4.0),
            ("uib", 0, 0, 1, 256, 4.0),
            ("uib", 3, 0, 1, 256, 4.0),
            ("uib", 3, 5, 1, 256, 2.0),
            ("uib", 5, 5, 1, 256, 4.0),
            ("uib", 0, 0, 1, 256, 4.0),
            ("uib", 0, 0, 1, 256, 4.0),
            ("uib", 5, 0, 1, 256, 2.0),
            ("conv_bn", 1, 1, 960),
        ],
        "large": [
            ("conv_bn", 3, 2, 24),
            ("fused_ib", 3, 2, 48, 4.0),  # FIX: was conv_bn 3/2 96 + conv_bn 1/1 48 (extra ReLU)
            ("uib", 3, 5, 2, 96, 4.0),
            ("uib", 3, 3, 1, 96, 4.0),
            ("uib", 3, 5, 2, 192, 4.0),
            ("uib", 3, 3, 1, 192, 4.0),
            ("uib", 3, 3, 1, 192, 4.0),
            ("uib", 3, 3, 1, 192, 4.0),
            ("uib", 3, 5, 1, 192, 4.0),
            ("uib", 5, 3, 1, 192, 4.0),
            ("uib", 5, 3, 1, 192, 4.0),
            ("uib", 5, 3, 1, 192, 4.0),
            ("uib", 5, 3, 1, 192, 4.0),
            ("uib", 5, 3, 1, 192, 4.0),
            ("uib", 3, 0, 1, 192, 4.0),
            ("uib", 5, 5, 2, 512, 4.0),
            ("uib", 5, 5, 1, 512, 4.0),
            ("uib", 5, 5, 1, 512, 4.0),
            ("uib", 5, 5, 1, 512, 4.0),
            ("uib", 5, 0, 1, 512, 4.0),
            ("uib", 5, 3, 1, 512, 4.0),
            ("uib", 5, 0, 1, 512, 4.0),
            ("uib", 5, 0, 1, 512, 4.0),
            ("uib", 5, 3, 1, 512, 4.0),
            ("uib", 5, 5, 1, 512, 4.0),
            ("uib", 5, 0, 1, 512, 4.0),
            ("uib", 5, 0, 1, 512, 4.0),
            ("uib", 5, 0, 1, 512, 4.0),
            ("conv_bn", 1, 1, 960),
        ],
    }
    return MobileNetv41DModel(block_specs=blockSpecs[version], in_channels=in_channels, **kwargs)

def MobileNetv41Dsmall(**kwargs):
    return MobileNetv41D(version="small", **kwargs)


def MobileNetv41Dmedium(**kwargs):
    return MobileNetv41D(version="medium", **kwargs)


def MobileNetv41Dlarge(**kwargs):
    return MobileNetv41D(version="large", **kwargs)