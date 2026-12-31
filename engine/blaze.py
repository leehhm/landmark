"""128 px BlazeFace29 detector. Only box and score heads are used downstream."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SameConv(nn.Conv2d):

    def forward(self, x):
        h, w = x.shape[-2:]
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph = max((math.ceil(h / sh) - 1) * sh + kh - h, 0)
        pw = max((math.ceil(w / sw) - 1) * sw + kw - w, 0)
        return F.conv2d(F.pad(x, (pw // 2, pw - pw // 2, ph // 2, ph - ph // 2)),
                        self.weight,
                        self.bias,
                        self.stride,
                        groups=self.groups)


class BlazeBlock(nn.Module):

    def __init__(self, cin, cout, stride):
        super().__init__()
        self.dw = SameConv(cin, cin, 3, stride=stride, groups=cin)
        self.pw = nn.Conv2d(cin, cout, 1)
        self.stride = stride
        self.extra_channels = cout - cin

    def forward(self, x):
        shortcut = F.max_pool2d(x, 2, 2) if self.stride == 2 else x
        shortcut = F.pad(shortcut, (0, 0, 0, 0, 0, self.extra_channels))
        return F.relu(self.pw(self.dw(x)) + shortcut)


class BlazeFace(nn.Module):

    def __init__(self, num_points=6):
        super().__init__()
        self.num_points = num_points
        self.stem = SameConv(3, 24, 5, stride=2)
        channels = [24, 24, 28, 32, 36, 42, 48, 56, 64, 72, 80, 88, 96, 96, 96, 96, 96]
        self.blocks = nn.ModuleList(
            [BlazeBlock(channels[i], channels[i + 1], 2 if i in (2, 5, 11) else 1) for i in range(16)])
        self.heads = nn.ModuleDict()
        for level, cin, anchors in [("fine", 88, 2), ("coarse", 96, 6)]:
            self.heads[level + "_box"] = nn.Conv2d(cin, anchors * 4, 1)
            self.heads[level + "_points"] = nn.Conv2d(cin, anchors * num_points * 2, 1)
            self.heads[level + "_score"] = nn.Conv2d(cin, anchors, 1)

    def forward(self, x):
        if x.ndim != 4 or x.shape[1:] != (3, 128, 128):
            raise ValueError("Expected B x 3 x 128 x 128 RGB in [-1, 1]")
        x = F.relu(self.stem(x))
        for block in self.blocks[:11]:
            x = block(x)
        fine = x
        for block in self.blocks[11:]:
            x = block(x)
        regressions, scores = [], []
        for level, feature in [("fine", fine), ("coarse", x)]:

            def flat(suffix, values):
                return self.heads[level + suffix](feature).permute(0, 2, 3,
                                                                   1).reshape(feature.shape[0], -1, values)

            regressions.append(torch.cat((flat("_box", 4), flat("_points", self.num_points * 2)), dim=-1))
            scores.append(flat("_score", 1))
        return torch.cat(regressions, dim=1), torch.cat(scores, dim=1)


def load_model(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = BlazeFace(checkpoint["num_points"])
    model.load_state_dict(checkpoint["model"])
    return model.to(device), checkpoint
