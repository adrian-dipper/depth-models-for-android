# Depth models for Android: design

Approved on 2026-12-26.

## Why

Parallax Live and Pseudo-3D Gallery both calculate depth from photos on the phone. One uses a ready-made file from someone else, the other converts its models itself. This repository becomes the one place that makes the models for both. First it has to work locally. Later it becomes public, and its releases are what the apps download.

## What it makes

| Model | Original | Size of the picture |
|---|---|---|
| ZipDepth | `fabiotosi92/ZipDepth`, MIT | 512 × 896 |
| Depth Anything 3 Small | `depth-anything/DA3-SMALL`, Apache 2.0 | 504 × 896 |
| Depth Anything 3 Base | `depth-anything/DA3-BASE`, Apache 2.0 | 504 × 896 |

One command, run in Linux or WSL, builds one model or all of them into `dist/`: the `.tflite` files with a version in their names, their checksums, a description of inputs and outputs that a program can read, a test photo with the expected map for each model, and the licences.

## How

- The scripts of Pseudo-3D Gallery (`tools/depth-models` at commit `1573c3d`) are **copied**. Both apps stay as they are and switch over when they are ready.
- Small is built from the original with Base's method: corners stay aligned when enlarging, and the head keeps its pattern for the position. The ready-made Small file leaves both out.
- **On the PC** each finished file is compared with its original network. The build stops if it differs by more than 1 % of the range anywhere (ZipDepth), if the correlation of the nearness is below 0.9999 (Small, Base), or if it contains something that a phone's graphics chip refuses. Two things that the copied check does not notice are added: averages over very many points at once, and enlarging with aligned corners and half pixels together.
- **On Android** a small test project runs all three on the graphics chip and compares them with the PC's maps, using only what the description in `dist/` says.
- The test runs on an emulator that already exists and that no other session uses. A snapshot is taken directly after the start and restored at the end.

## Approaches

1. **Copy the gallery's scripts and extend them (chosen).** They work and are checked.
2. Improve the ready-made Small file. It has already lost its accuracy.
3. A finished Android library with models and code. More than what is needed.

## Not part of this

Changing the apps. Testing on a phone, which is not possible for a while. Publishing.

An emulator on this PC uses OpenGL, a phone usually OpenCL. A pass in the emulator therefore does not prove that a phone takes the files.

## Before publishing

- Decided on 2026-12-26: ZipDepth is published under the MIT licence of its repository. It learned from maps made by Depth Anything V2 Large, whose weights are for non-commercial use only; the README says so.
- Decided on 2026-12-26: this repository is under the Apache License 2.0, because `convert_depth_anything.py` is based on an Apache 2.0 script. The models keep their authors' licences.
- A release starts as a draft made by GitHub. It is published by hand, after its files are known to be the ones that ran on Android.
- Times measured on a phone are not published, also not in the git history.
- Pseudo-3D Gallery's rules forbid ready-made model files. They have to change before it can use a release.
