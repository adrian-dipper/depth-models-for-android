"""What the three models are, and how their numbers are to be read. Every other script asks here."""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Model:
    id: str
    name: str
    width: int
    height: int
    # The colours from 0 to 1 become (colour - mean) / std before they go in.
    mean: tuple[float, float, float]
    std: tuple[float, float, float]
    # "nearness": large values are near. "distance": small ones are.
    output: str
    # Gives four pictures of half the size, whose points have to be interleaved.
    quarters: bool
    authors: str
    licence: str
    # Where the licence text is in the authors' source code.
    licence_file: str


# What image models usually want: the average and the spread of the colours of very many photos.
USUAL = {"mean": (0.485, 0.456, 0.406), "std": (0.229, 0.224, 0.225)}
# ZipDepth does that itself.
UNCHANGED = {"mean": (0.0, 0.0, 0.0), "std": (1.0, 1.0, 1.0)}


def _depth_anything(size):
    return Model(
        id=f"depth-anything-3-{size.lower()}", name=f"Depth Anything 3 {size}", width=504, height=896, **USUAL,
        output="distance", quarters=False, authors="ByteDance Seed", licence="Apache-2.0", licence_file="LICENSE",
    )


MODELS = {model.id: model for model in (
    Model(
        id="zipdepth", name="ZipDepth", width=512, height=896, **UNCHANGED,
        output="nearness", quarters=True, authors="Fabio Tosi and others", licence="MIT", licence_file="LICENSE",
    ),
    _depth_anything("Small"),
    _depth_anything("Base"),
)}


def interleave(quarters):
    """Four pictures of half the size become one: quarter q holds the points with y % 2 == q // 2 and x % 2 == q % 2."""
    _, height, width = quarters.shape
    whole = np.empty((height * 2, width * 2), quarters.dtype)
    for q in range(4):
        whole[q // 2::2, q % 2::2] = quarters[q]
    return whole


def scaled_nearness(distance):
    """Distances as nearness from 0 (far) to 1 (near)."""
    return _scale(1 / np.maximum(distance, 1e-4))


def nearness(model, raw):
    """The model's output, without the first dimension, as a picture from 0 (far) to 1 (near)."""
    if model.quarters:
        raw = interleave(raw)
    elif raw.ndim == 3:
        raw = raw[0]
    return scaled_nearness(raw) if model.output == "distance" else _scale(raw)


def _scale(near):
    # The 2 % at both ends do not count: single points would otherwise decide about the whole picture.
    low, high = np.percentile(near, [2, 98])
    if not high > low:
        return np.zeros_like(near)
    return ((near - low) / (high - low)).clip(0, 1)
