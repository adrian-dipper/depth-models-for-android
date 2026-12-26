"""Puts everything together that an app needs to use the models.

Usage: make_dist.py <work folder> <folder with the converted files> <version> <output folder> <model> ...

The output folder must not exist yet. The expected maps are made here on the PC, from the finished files.
"""
import hashlib
import json
import os
import shutil
import sys

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image

import litert_file
from models import MODELS, nearness

HERE = os.path.dirname(os.path.abspath(__file__))
PHOTO = "raccoon.png"
REPOSITORY = "https://github.com/adrian-dipper/depth-models-for-android"


def picture(model, photo):
    """The photo as the model wants it: all red values, then all green ones, then all blue ones."""
    small = Image.open(photo).convert("RGB").resize((model.width, model.height), Image.BILINEAR)
    values = (np.asarray(small, np.float32) / 255 - model.mean) / model.std
    return values.transpose(2, 0, 1)[None].astype(np.float32)


def sha256(path):
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def tensor(details):
    return {"shape": [int(n) for n in details["shape"]], "type": np.dtype(details["dtype"]).name}


def describe(model, path, origin, licence, expected):
    runner = Interpreter(model_path=path)
    (given,), (result,) = runner.get_input_details(), runner.get_output_details()
    return {
        "id": model.id,
        "name": model.name,
        "file": os.path.basename(path),
        "bytes": os.path.getsize(path),
        "sha256": sha256(path),
        "input": {
            **tensor(given),
            "order": "batch, colour, row, column",
            "colours": "red, green, blue from 0 to 1, then (colour - mean) / std",
            "mean": model.mean,
            "std": model.std,
        },
        "output": {**tensor(result), "meaning": model.output, "quarters": model.quarters},
        "expectedMap": expected,
        "authors": model.authors,
        "licence": model.licence,
        "licenceFile": licence,
        "madeFrom": origin,
    }


def notice(models):
    lines = [
        "# Whose work this is",
        "",
        "The models were made by others. They were changed here: parts that a phone's graphics chip cannot calculate were "
        "written in another way, only the depth of a single photo was kept, the weights are stored with 16 bits, and the "
        "files were converted to LiteRT.",
        "",
        "| File | Model | Authors | Licence |",
        "|---|---|---|---|",
    ]
    lines += [f"| `{m['file']}` | {m['name']} | {m['authors']} | {m['licence']}, `{m['licenceFile']}` |" for m in models]
    if any(m["id"].startswith("depth-anything") for m in models):
        lines += ["", "The conversion of Depth Anything 3 is based on `convert_da3.py` from "
                  "https://huggingface.co/litert-community/Depth-Anything-3-Small, Apache-2.0."]
    lines += ["", f"The scripts that made these files are in {REPOSITORY}, Copyright 2026 Adrian Dipper, Apache-2.0."]
    lines += ["", f"`{PHOTO}` is `face` from SciPy, cut to 576 × 768. Its source, "
              "https://pixnio.com/fauna-animals/raccoons/raccoon-procyon-lotor, says public domain (CC0)."]
    return "\n".join(lines) + "\n"


def write(path, text):
    with open(path, "w", encoding="utf-8", newline="\n") as file:
        file.write(text)


def main(work, converted, version, output, ids):
    os.makedirs(output)
    photo = os.path.join(output, PHOTO)
    shutil.copyfile(os.path.join(HERE, PHOTO), photo)
    described = []
    for model in (MODELS[name] for name in ids):
        path = os.path.join(output, f"{model.id}-{version}.tflite")
        shutil.copyfile(os.path.join(converted, f"{model.id}.tflite"), path)
        result, problem = litert_file.run(path, picture(model, photo))
        if problem:
            sys.exit(f"{model.id}: {problem}")
        expected = f"{model.id}-expected.png"
        near = Image.fromarray((nearness(model, result[0]) * 255).round().astype(np.uint8))
        near.save(os.path.join(output, expected), optimize=True)
        sources = os.path.join(work, "sources", model.id)
        licence = f"LICENSE-{model.name.replace(' ', '-').removesuffix('-Small').removesuffix('-Base')}.txt"
        shutil.copyfile(os.path.join(sources, "code", model.licence_file), os.path.join(output, licence))
        with open(os.path.join(sources, "origin.txt"), encoding="utf-8") as file:
            origin = file.read().splitlines()
        described.append(describe(model, path, origin, licence, expected))
    about = {"version": version, "photo": PHOTO, "models": described}
    write(os.path.join(output, "models.json"), json.dumps(about, indent=2, ensure_ascii=False) + "\n")
    write(os.path.join(output, "NOTICE.md"), notice(described))
    files = sorted(os.listdir(output))
    write(os.path.join(output, "SHA256SUMS"), "".join(f"{sha256(os.path.join(output, f))}  {f}\n" for f in files))


if __name__ == "__main__":
    main(*sys.argv[1:5], sys.argv[5:])
