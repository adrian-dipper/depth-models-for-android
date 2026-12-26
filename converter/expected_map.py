"""Makes the map that the app's tests expect for a photo. Shares no code with the app on purpose.

Usage: expected_map.py <zipdepth|depth-anything-base> <model file> <photo> <output png>

With the Python from setup.sh, in the project's folder:
    build/depth-models/env/bin/python tools/depth-models/expected_map.py zipdepth zipdepth.tflite \
        tools/depth-models/raccoon.png app/src/androidTest/assets/raccoon-zipdepth.png
"""
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import maximum_filter, uniform_filter

import litert_file

name, model, photo, output = sys.argv[1:]
zipdepth = name == "zipdepth"
width, height = (512, 896) if zipdepth else (504, 896)

picture = np.asarray(Image.open(photo).convert("RGB").resize((width, height), Image.BILINEAR), np.float32) / 255
if not zipdepth:
    picture = (picture - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225]
result, problem = litert_file.run(model, picture.transpose(2, 0, 1)[None].astype(np.float32))
if problem:
    sys.exit(problem)

if zipdepth:
    near = np.empty((height, width), np.float32)
    for part in range(4):
        near[part // 2::2, part % 2::2] = result[0, part]
else:
    near = 1 / np.maximum(result[0, 0], 1e-4)
low, high = np.percentile(near, [2, 98])
near = ((near - low) / (high - low)).clip(0, 1)
near = uniform_filter(maximum_filter(near, size=7, mode="nearest"), size=3, mode="nearest")
Image.fromarray((near * 255).round().astype(np.uint8)).save(output, optimize=True)
