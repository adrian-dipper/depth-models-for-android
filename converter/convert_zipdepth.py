"""ZipDepth for the graphics chips of phones.

Usage: convert_zipdepth.py <source folder> <photo> <output file>

A phone's graphics chip knows fewer operations than PyTorch and calculates with 16 bits. So some parts of the network
are written in another way here. Every one of them gives the same numbers as the original; the script checks that, and
that the finished file still does.
"""
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

import litert_file

WIDTH, HEIGHT = 512, 896

# How far the finished file may be from the original network, as a share of the range from the nearest to the farthest.
LARGEST_DIFFERENCE = 0.01

SOURCE, PHOTO, OUTPUT = sys.argv[1:]
sys.path.insert(0, SOURCE)
from zipdepth.model import architecture as A  # noqa: E402


def load():
    net = A.create_model("base", upsample_unfold=True)
    weights = torch.load(os.path.join(SOURCE, "checkpoints/zipdepth_base.pth"), map_location="cpu", weights_only=True)
    for key in ("model", "state_dict", "model_state_dict"):
        if isinstance(weights, dict) and key in weights:
            weights = weights[key]
    weights = {k.removeprefix("module.").removeprefix("_orig_mod."): v for k, v in weights.items()}
    missing, extra = net.load_state_dict(weights, strict=False)
    missing = [m for m in missing if m not in ("mean", "std")]
    if missing or extra:
        sys.exit(f"The weights do not fit the network. Missing: {missing[:5]}, not known: {extra[:5]}")
    return net.fuse_for_inference()


def factor(size):
    """The smallest step by which a side can be shortened evenly."""
    return next((f for f in (2, 3, 5, 7) if size % f == 0), size)


def average(x):
    """Over the whole picture, in small steps. Adding everything up at once is too coarse in 16 bits."""
    while x.shape[2] > 1 or x.shape[3] > 1:
        step = [factor(n) if n > 1 else 1 for n in x.shape[2:]]
        x = F.avg_pool2d(x, step, step)
    return x


def channel_attention(self, x):
    return x * self.fc(average(x))


def strip_pooling(self, x):
    height, width = x.shape[2:]
    rows, columns = x, x
    while rows.shape[3] > 1:
        step = (1, factor(rows.shape[3]))
        rows = F.avg_pool2d(rows, step, step)
    while columns.shape[2] > 1:
        step = (factor(columns.shape[2]), 1)
        columns = F.avg_pool2d(columns, step, step)

    # Graphics chips cannot stretch both sides within one addition, so it happens before.
    def grow(t):
        return F.interpolate(t, size=(height, width), mode="nearest")

    return x * self.gate_conv(grow(rows) + grow(columns))


def global_context(self, x):
    height, width = x.shape[2:]
    share = F.softmax(self.context_weight(x).reshape(1, 1, 1, height * width), dim=-1) * (height * width)
    return x + self.transform(average(x * share.reshape(1, 1, height, width)))


def cross_scale(self, high, low):
    up = F.interpolate(self.low_to_high(low), size=high.shape[2:], mode="nearest")
    down = F.avg_pool2d(self.high_to_low(high), 2, 2)
    return high + up * 0.3, low + down * 0.3


class Upsample(nn.Module):
    """The learned enlargement to twice the size. Gives four pictures of half the size; the app interleaves them."""

    def __init__(self, old):
        super().__init__()
        last = old.mask_pred[3]
        self.body = old.mask_pred[:3]
        self.parts = nn.ModuleList()
        for part in range(4):
            pick = [n * 4 + part for n in range(9)]
            conv = nn.Conv2d(last.in_channels, 9, 1)
            conv.weight.data = last.weight.data[pick] / old.temperature
            conv.bias.data = last.bias.data[pick] / old.temperature
            self.parts.append(conv)
        # The nine neighbours of each point, each as a channel of its own.
        self.near = nn.Conv2d(1, 9, 3, bias=False)
        self.near.weight.data = torch.eye(9).reshape(9, 1, 3, 3)

    def forward(self, features, depth):
        d = torch.cat((depth[:, :, :1], depth, depth[:, :, -1:]), 2)
        d = self.near(torch.cat((d[:, :, :, :1], d, d[:, :, :, -1:]), 3))
        f = self.body(features)
        return F.relu(torch.cat([(F.softmax(p(f), dim=1) * d).sum(1, keepdim=True) for p in self.parts], 1))


def make_dense(net):
    """1 x 1 convolutions in groups become ordinary ones with zeros in between."""
    for m in net.modules():
        if isinstance(m, nn.Conv2d) and m.groups > 1 and m.kernel_size == (1, 1) and m.groups != m.in_channels:
            groups, weight = m.groups, m.weight.data
            outputs, inputs = weight.shape[0] // groups, weight.shape[1]
            full = torch.zeros(weight.shape[0], inputs * groups, 1, 1)
            for g in range(groups):
                rows = slice(g * outputs, (g + 1) * outputs)
                full[rows, g * inputs:(g + 1) * inputs] = weight[rows]
            m.weight.data, m.groups = full, 1


def rewrite(net):
    A.ChannelAttention.forward = channel_attention
    A.StripPoolingAttention.forward = strip_pooling
    A.GlobalContextBlock.forward = global_context
    A.MinimalCrossScale.forward = cross_scale
    net.decoder.convex_up = Upsample(net.decoder.convex_up)
    for m in net.modules():
        if isinstance(m, A.ConvBN):
            m.conv, m.bn = torch.nn.utils.fusion.fuse_conv_bn_eval(m.conv, m.bn), nn.Identity()
    make_dense(net)
    return net.eval()


def interleave(quarters):
    """What the app does with the four pictures."""
    parts = quarters.transpose(1, 2, 0).reshape(HEIGHT // 2, WIDTH // 2, 2, 2)
    return parts.transpose(0, 2, 1, 3).reshape(HEIGHT, WIDTH)


torch.manual_seed(0)
photo = Image.open(PHOTO).convert("RGB").resize((WIDTH, HEIGHT), Image.LANCZOS)
picture = torch.from_numpy(np.asarray(photo, np.float32) / 255).permute(2, 0, 1)[None]
with torch.no_grad():
    original = load()(picture)[0, 0].numpy()
    network = rewrite(load())
    rewritten = interleave(network(picture)[0].numpy())


def difference(result):
    return np.abs(result - original).max() / (original.max() - original.min())


print(f"Rewritten network: differs from the original by at most {difference(rewritten):.2e} of the range")
if not difference(rewritten) <= 1e-4:
    sys.exit("The rewritten network does not give the same numbers as the original")

import litert_torch  # noqa: E402

large, small = OUTPUT + ".32bit", OUTPUT + ".unchecked"
litert_torch.convert(network, (picture,)).export(large)
litert_file.halve(large, small)
os.remove(large)
result, problem = litert_file.run(small, picture.numpy())
found = difference(interleave(result[0]))
print(f"Finished file: {os.path.getsize(small) / 1e6:.1f} MB, differs by at most {found:.2e} of the range")
if not problem and not found <= LARGEST_DIFFERENCE:
    problem = f"The finished file differs too much from the original: {found:.2%}, allowed are {LARGEST_DIFFERENCE:.2%}"
litert_file.accept(small, OUTPUT, problem)
