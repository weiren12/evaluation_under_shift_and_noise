import torch
import torch.nn.functional as F
from torch import nn

from torch_model.BuildingBlocks import (
    BottleNeck1Dv1CBAM,
    BottleNeck1Dv2CBAM,
    ResBlock1Dv1CBAM,
    ResBlock1Dv2CBAM,
)


class CBAMNet1DModel(nn.Module):
    def __init__(
        self,
        block,
        layers,
        num_classes,
        in_channels=1,
        stem_kernel=7,
        block_kernel=3,
        zero_init_residual=False,
        stride_on="conv1",
        default_lr=1e-3,
        widths=(64, 128, 256, 512),
    ):
        super().__init__()
        self.lr = default_lr
        self.block = block
        self.in_planes = widths[0]

        self.block_kwargs = {"stride_on": stride_on} if block.expansion == 4 else {}

        self.conv1d_1 = nn.Conv1d(
            in_channels,
            widths[0],
            kernel_size=stem_kernel,
            stride=2,
            padding=stem_kernel // 2,
            bias=False,
        )
        self.bn1 = nn.BatchNorm1d(widths[0])
        self.pool = nn.MaxPool1d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(widths[0], layers[0], stride=1, kernel_size=block_kernel)
        self.layer2 = self._make_layer(widths[1], layers[1], stride=2, kernel_size=block_kernel)
        self.layer3 = self._make_layer(widths[2], layers[2], stride=2, kernel_size=block_kernel)
        self.layer4 = self._make_layer(widths[3], layers[3], stride=2, kernel_size=block_kernel)

        feat_dim = widths[-1] * block.expansion
        self.bn = nn.BatchNorm1d(feat_dim) if block.preact else None
        self.gap = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(feat_dim, num_classes)
        self._init_weights(zero_init_residual)

    def _init_weights(self, zero_init_residual):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        if zero_init_residual and not self.block.preact:
            for m in self.modules():
                if isinstance(m, ResBlock1Dv1CBAM):
                    nn.init.zeros_(m.bn2.weight)
                elif isinstance(m, BottleNeck1Dv1CBAM):
                    nn.init.zeros_(m.bn3.weight)

    def _make_layer(self, planes, num_blocks, stride, kernel_size):
        block, kw = self.block, self.block_kwargs
        layers = [block(self.in_planes, planes, kernel_size, stride, **kw)]
        self.in_planes = planes * block.expansion
        layers += [
            block(self.in_planes, planes, kernel_size, 1, **kw)
            for _ in range(num_blocks - 1)
        ]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.pool(F.relu(self.bn1(self.conv1d_1(x))))
        x = self.layer4(self.layer3(self.layer2(self.layer1(x))))
        if self.bn is not None:
            x = F.relu(self.bn(x))
        x = self.fc(torch.flatten(self.gap(x), 1))
        return x


def CBAMNet1D(depth=18, version=1, **kwargs):
    layersDepth = {
        18: [2, 2, 2, 2],
        34: [3, 4, 6, 3],
        50: [3, 4, 6, 3],
        101: [3, 4, 23, 3],
        152: [3, 8, 36, 3],
    }
    blockVersion = {
        # (uses_bottleneck, version): block class
        (False, 1): ResBlock1Dv1CBAM,  # post-activation
        (True, 1): BottleNeck1Dv1CBAM,
        (False, 2): ResBlock1Dv2CBAM,  # pre-activation
        (True, 2): BottleNeck1Dv2CBAM,
    }
    block = blockVersion[(depth >= 50, version)]
    return CBAMNet1DModel(block, layersDepth[depth], **kwargs)


def CBAMNet1D18(**kwargs):
    return CBAMNet1D(depth=18, **kwargs)


def CBAMNet1D34(**kwargs):
    return CBAMNet1D(depth=34, **kwargs)


def CBAMNet1D50(**kwargs):
    return CBAMNet1D(depth=50, **kwargs)