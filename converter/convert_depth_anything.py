"""Depth Anything 3 Small and Base for the graphics chips of phones. Only the distance picture, for one photo at a time.

Usage: convert_depth_anything.py <model> <source folder> <weights folder> <photo> <output file>

Based on convert_da3.py from litert-community/Depth-Anything-3-Small on Hugging Face, which does this for Small. Two
things are different: enlarging keeps the corners aligned, and the head keeps its pattern for the position. Leaving
them out, as that script does, costs accuracy, with Base visibly so.

A phone's graphics chip knows fewer operations than PyTorch. So some parts of the network are written in another way
here. The script checks at the end that the finished file still sees the same depth as the original network.

Contains changed parts of Depth Anything 3, Copyright (c) 2025 ByteDance Ltd. and/or its affiliates, and of DINOv2,
Copyright (c) Meta Platforms, Inc. and affiliates. These, convert_da3.py and this file are under the Apache License 2.0.
"""
import json
import os
import sys
import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file

import litert_file
from models import MODELS, scaled_nearness

PATCH = 14

# How well the finished file has to agree with the original network: correlation of the nearness, 1 is perfect.
SMALLEST_CORRELATION = 0.9999

MODEL, SOURCE, WEIGHTS, PHOTO, OUTPUT = sys.argv[1:]
WIDTH, HEIGHT = MODELS[MODEL].width, MODELS[MODEL].height  # both have to be multiples of PATCH
sys.path.insert(0, os.path.join(SOURCE, "src"))
from depth_anything_3.cfg import create_object  # noqa: E402
from depth_anything_3.model import dualdpt  # noqa: E402
from depth_anything_3.model.dinov2 import vision_transformer  # noqa: E402
from depth_anything_3.model.dinov2.layers.attention import Attention  # noqa: E402
from depth_anything_3.model.dinov2.layers.rope import RotaryPositionEmbedding2D  # noqa: E402
from depth_anything_3.model.utils import head_utils  # noqa: E402


class Distance(nn.Module):
    """The part of the network that is needed: a photo in, distances out."""

    def __init__(self, net):
        super().__init__()
        self.backbone, self.head = net.backbone, net.head

    def forward(self, x):
        height, width = x.shape[-2:]
        features, _ = self.backbone(x.unsqueeze(1), cam_token=None)
        return self.head(features, height, width, patch_start_idx=0)["depth"]


# The number of rows in the table of angles depends on the data in the original, which cannot be converted. 128 are more
# than any picture of this size needs, and rows that are not needed change nothing.
def rotary_forward(self, tokens, positions):
    cos, sin = self._compute_frequency_components(tokens.size(-1) // 2, 128, tokens.device, tokens.dtype)
    vertical, horizontal = tokens.chunk(2, dim=-1)
    vertical = self._apply_1d_rope(vertical, positions[..., 0], cos, sin)
    horizontal = self._apply_1d_rope(horizontal, positions[..., 1], cos, sin)
    return torch.cat((vertical, horizontal), dim=-1)


# Attention with tables of at most four dimensions. The original makes three things in one step, which needs five.
def attention_forward(self, x, pos=None, attn_mask=None):
    batch, count, channels = x.shape
    heads = self.num_heads

    def split(t):
        return t.reshape(batch, count, heads, channels // heads).permute(0, 2, 1, 3)

    q, k, v = self.q_norm(split(self.q_lin(x))), self.k_norm(split(self.k_lin(x))), split(self.v_lin(x))
    if self.rope is not None and pos is not None:
        q, k = self.rope(q, pos), self.rope(k, pos)
    share = ((q * self.scale) @ k.transpose(-2, -1)).softmax(-1)
    return self.proj_drop(self.proj((share @ v).transpose(1, 2).reshape(batch, count, channels)))


def split_attention(net):
    for m in net.modules():
        if isinstance(m, Attention):
            size, weight, bias = m.qkv.in_features, m.qkv.weight, m.qkv.bias
            for number, name in enumerate(("q_lin", "k_lin", "v_lin")):
                part = slice(number * size, (number + 1) * size)
                linear = nn.Linear(size, size, bias=bias is not None)
                with torch.no_grad():
                    linear.weight.copy_(weight[part])
                    if bias is not None:
                        linear.bias.copy_(bias[part])
                setattr(m, name, linear)


# After each layer the original multiplies with a fixed factor per channel. Graphics chips get the shape of that wrong.
# Multiplied into the layer before it, the factor is gone and the result is the same.
def fold_layer_scale(net):
    def fold(linear, factor):
        with torch.no_grad():
            linear.weight.data.mul_(factor.unsqueeze(1))
            if linear.bias is not None:
                linear.bias.data.mul_(factor)

    for block in net.modules():
        if hasattr(block, "attn") and hasattr(getattr(block, "ls1", None), "gamma"):
            fold(block.attn.proj, block.ls1.gamma.data.squeeze())
            block.ls1 = nn.Identity()
        if hasattr(block, "mlp") and hasattr(getattr(block, "ls2", None), "gamma"):
            fold([m for m in block.mlp.children() if isinstance(m, nn.Linear)][-1], block.ls2.gamma.data.squeeze())
            block.ls2 = nn.Identity()


# The pattern that tells the network where each piece of the photo is. The original stretches it to the size of the
# photo. That is always the same one here, so its result can be stored. It has to be the original's own: stretching it
# in about the same way changes the depth by up to 6 % of the range.
def store_positions(net):
    count = 1 + (HEIGHT // PATCH) * (WIDTH // PATCH)
    for m in net.modules():
        if hasattr(m, "interpolate_pos_encoding") and hasattr(m, "pos_embed"):
            with torch.no_grad():
                stored = m.interpolate_pos_encoding(torch.zeros(1, count, m.pos_embed.shape[-1]), HEIGHT, WIDTH)
            m.register_buffer("_stored_positions", stored.clone())
            m.interpolate_pos_encoding = types.MethodType(lambda self, x, w, h: self._stored_positions, m)


# As in the original, except for one line: it writes the camera's token into a table, which becomes an operation that
# graphics chips refuse. Here the table is put together anew instead. All that only concerns several photos is left out.
def layers_forward(self, x, n=1, export_feat_layers=(), **kwargs):
    batch, photos, _, height, width = x.shape
    x = self.prepare_tokens_with_masks(x)
    wanted = range(len(self.blocks) - n, len(self.blocks)) if isinstance(n, int) else n
    pos, pos_nodiff = self._prepare_rope(batch, photos, height, width, x.device)
    output, local = [], x
    for i, block in enumerate(self.blocks):
        rotary = i >= self.rope_start and self.rope is not None
        if self.alt_start != -1 and i == self.alt_start:
            token = self.camera_token[:, :1].expand(batch, -1, -1)
            x = torch.cat([token.unsqueeze(2), x[:, :, 1:]], dim=2)
        if self.alt_start != -1 and i >= self.alt_start and i % 2 == 1:
            x = self.process_attention(x, block, "global", pos=pos_nodiff if rotary else None, attn_mask=None)
        else:
            x = self.process_attention(x, block, "local", pos=pos if rotary else None)
            local = x
        if i in wanted:
            result = torch.cat([local, x], dim=-1) if self.cat_token else x
            output.append((result[:, :, 0], result))
    return output, []


class Enlarge(nn.Module):
    """The same numbers as a transposed convolution, which graphics chips refuse: enlarge, blank all but one point of
    each group, and convolve with the mirrored weights."""

    def __init__(self, old, height, width):
        super().__init__()
        self.step, self.kernel = old.stride[0], old.kernel_size[0]
        self.register_buffer("weight", old.weight.flip(2, 3).transpose(0, 1).contiguous())
        bias = old.bias.detach().clone() if old.bias is not None else torch.zeros(old.out_channels)
        self.register_buffer("bias", bias)
        mask = torch.zeros(1, 1, height * self.step, width * self.step)
        mask[:, :, ::self.step, ::self.step] = 1
        self.register_buffer("mask", mask)

    def forward(self, x):
        size = x.shape[-2] * self.step, x.shape[-1] * self.step
        x = F.interpolate(x, size=size, mode="nearest") * self.mask
        return F.conv2d(x, self.weight, bias=self.bias, padding=self.kernel - 1)[:, :, :size[0], :size[1]]


def replace_enlargements(net, run_once):
    sizes, hooks = {}, []
    for name, m in net.named_modules():
        if isinstance(m, nn.ConvTranspose2d):
            hooks.append(m.register_forward_hook(
                lambda m, inputs, result, name=name: sizes.update({name: inputs[0].shape[-2:]})))
    run_once()
    for hook in hooks:
        hook.remove()
    for name, (height, width) in sizes.items():
        parent, _, child = name.rpartition(".")
        setattr(net.get_submodule(parent), child, Enlarge(net.get_submodule(name), height, width))


# The head adds a fixed pattern for the position. The first half of the channels depends only on x, the second only on
# y. So one line of each is enough, stretched over the picture: the same numbers without large tables in the file.
_lines = {}


def add_positions(self, x, W, H, ratio=0.1):
    width, height, channels = x.shape[-1], x.shape[-2], x.shape[1]
    if (width, height, channels) not in _lines:
        # Filled by the first run in plain PyTorch, so that only the finished numbers end up in the file.
        grid = head_utils.create_uv_grid(width, height, aspect_ratio=W / H, dtype=x.dtype)
        table = (head_utils.position_grid_to_embed(grid, channels) * ratio).permute(2, 0, 1)[None]
        half = channels // 2
        _lines[width, height, channels] = table[:, :half, :1, :].clone(), table[:, half:, :, :1].clone()
    across, down = _lines[width, height, channels]
    # "* 1e-12 + line": graphics chips refuse to stretch something that does not depend on the photo. With "* 0" the
    # converter notices that it does not, and stores the stretched tables after all: 130 MB more.
    half = channels // 2
    a = F.interpolate(x[:, :half, :1, :] * 1e-12 + across, size=(height, width), mode="nearest")
    b = F.interpolate(x[:, half:, :, :1] * 1e-12 + down, size=(height, width), mode="nearest")
    return x + torch.cat((a, b), 1)


with open(os.path.join(WEIGHTS, "config.json")) as file:
    net = create_object(json.load(file)["config"]).eval()
weights = load_file(os.path.join(WEIGHTS, "model.safetensors"))
missing, _ = net.load_state_dict({k.removeprefix("model."): v for k, v in weights.items()}, strict=False)
# The authors' weights lack some parts with "_aux" in the name. Those make the head's second picture, not the depth.
missing = [name for name in missing if name.startswith(("backbone.", "head.")) and "_aux" not in name]
if missing:
    sys.exit(f"The weights do not fit the network. Missing: {missing[:5]}")
network = Distance(net).eval()

photo = Image.open(PHOTO).convert("RGB").resize((WIDTH, HEIGHT), Image.BILINEAR)
values = (np.asarray(photo, np.float32) / 255 - MODELS[MODEL].mean) / MODELS[MODEL].std
picture = torch.from_numpy(values.transpose(2, 0, 1)[None].astype(np.float32))


def distances():
    with torch.no_grad():
        return network(picture)[0, 0].numpy()


original = scaled_nearness(distances())


def correlation(distance):
    return np.corrcoef(original.ravel(), scaled_nearness(distance).ravel())[0, 1]


RotaryPositionEmbedding2D.forward = rotary_forward
Attention.forward = attention_forward
split_attention(net)
fold_layer_scale(net)
store_positions(net)
vision_transformer.DinoVisionTransformer._get_intermediate_layers_not_chunked = layers_forward
replace_enlargements(net, distances)
dualdpt.DualDPT._add_pos_embed = add_positions
rewritten = correlation(distances())
print(f"Rewritten network: correlation with the original {rewritten:.7f}")
if not rewritten >= 0.999999:
    sys.exit("The rewritten network does not see the same depth as the original")

import litert_torch  # noqa: E402

large, small = OUTPUT + ".32bit", OUTPUT + ".unchecked"
litert_torch.convert(network, (torch.rand(1, 3, HEIGHT, WIDTH),)).export(large)
litert_file.halve(large, small)
os.remove(large)
result, problem = litert_file.run(small, picture.numpy())
found = correlation(result[0, 0])
print(f"Finished file: {os.path.getsize(small) / 1e6:.1f} MB, correlation with the original {found:.7f}")
if not problem and not found >= SMALLEST_CORRELATION:
    problem = f"The finished file agrees too little with the original: {found:.7f}, needed is {SMALLEST_CORRELATION}"
litert_file.accept(small, OUTPUT, problem)
