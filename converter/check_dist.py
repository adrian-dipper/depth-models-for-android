"""Checks the very files that a release is about to publish, not the build that made them.

Usage: check_dist.py <folder> <version>

Lists every problem instead of stopping at the first one. Needs nothing but Python 3.8 or newer.
"""
import hashlib
import json
import os
import sys

MODELS = ("zipdepth", "depth-anything-3-small", "depth-anything-3-base")


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        while block := file.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def problems(folder, version):
    def path(name):
        return os.path.join(folder, name)

    if not os.path.isfile(path("models.json")):
        return ["models.json is missing"]
    with open(path("models.json"), encoding="utf-8") as file:
        about = json.load(file)

    found = []
    if about["version"] != version:
        found.append(f"The version is {about['version']}, not {version}")
    described = {model["id"]: model for model in about["models"]}
    found += [f"The model {model} is missing" for model in MODELS if model not in described]

    wanted = {"models.json", "NOTICE.md", "SHA256SUMS", about["photo"]}
    for name, model in described.items():
        wanted |= {model["file"], model["expectedMap"], model["licenceFile"]}
        if model["file"] != f"{name}-{version}.tflite":
            found.append(f"{model['file']} should be named {name}-{version}.tflite")
    there = set(os.listdir(folder))
    found += [f"{name} is missing" for name in sorted(wanted - there)]
    found += [f"{name} does not belong there" for name in sorted(there - wanted)]

    sums = {name: sha256(path(name)) for name in there & wanted if name != "SHA256SUMS"}
    for model in described.values():
        if model["file"] in sums and sums[model["file"]] != model["sha256"]:
            found.append(f"{model['file']} does not have the checksum in models.json")
    if "SHA256SUMS" in there:
        with open(path("SHA256SUMS"), encoding="utf-8") as file:
            listed = {name: checksum for checksum, name in (line.rstrip("\n").split("  ", 1) for line in file)}
        found += [f"{name} does not have the checksum in SHA256SUMS"
                  for name in sorted(sums) if listed.get(name) != sums[name]]
    return found


if __name__ == "__main__":
    result = problems(*sys.argv[1:])
    for problem in result:
        print(f"::error::{problem}")
    if result:
        sys.exit(1)
    print(f"All files of version {sys.argv[2]} are there and undamaged")
