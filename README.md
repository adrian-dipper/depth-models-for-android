# Depth models for Android

Three networks that see depth in an ordinary photo, made ready for the graphics chips of Android phones. Each is a [LiteRT](https://github.com/google-ai-edge/LiteRT) file (`.tflite`) that runs completely on the graphics chip.

| Model | Photo goes in as | File | Agreement with the original |
|---|---|---|---|
| [ZipDepth](https://github.com/fabiotosi92/ZipDepth) | 512 × 896 | 13 MB | differs by at most 0.3 % of the range from near to far |
| [Depth Anything 3 Small](https://huggingface.co/depth-anything/DA3-SMALL) | 504 × 896 | 55 MB | correlation of the nearness 0.9999999 |
| [Depth Anything 3 Base](https://huggingface.co/depth-anything/DA3-BASE) | 504 × 896 | 205 MB | correlation of the nearness 0.9999995 |

ZipDepth is the fastest of the three, Depth Anything 3 Base the slowest.

The agreement was measured on a PC, with the test photo `raccoon.png`. On Android, the three files were tested in an emulator, not yet on a phone: they run completely on the graphics chip and their maps have a correlation of at least 0.9996 with the PC's.

Finished files are under [Releases](https://github.com/adrian-dipper/depth-models-for-android/releases). An app should check the checksum after downloading one.

## Building them

It runs on Linux. On Windows it needs WSL with Ubuntu (`wsl --install -d Ubuntu`). From this folder:

```powershell
wsl -d Ubuntu -- bash build.sh
```

`bash build.sh zipdepth` builds only that one; the other names are `depth-anything-3-small` and `depth-anything-3-base`. Afterwards `dist/` holds exactly the models that were named. A build that fails leaves the previous `dist/` as it was.

The first time takes several minutes and downloads about 680 MB of original files and 2 GB of tools. Everything stays in `build/`, nothing is installed into the system. Later builds take about two minutes. All three at once need about 7 GB of memory; with less, they are converted one after another.

What happens:

1. `converter/setup.sh` puts Python and Google's converter into `build/`, each package in exactly one version.
2. `converter/sources.sh` fetches the authors' original files and refuses anything but the expected content.
3. `converter/convert_….py` builds the original network, rewrites what a phone cannot calculate, converts it, stores the weights with 16 bits, and compares the finished file with the original. It stops if they differ too much, or if the file contains something that a graphics chip refuses or calculates wrongly.
4. `converter/make_dist.py` puts `dist/` together.

On the same computer the result is the same file every time. Another processor may round a little differently.

## Using them

| In `dist/` and in every release | What it is |
|---|---|
| `<model>-<version>.tflite` | The models. The version is in the name so that nothing saved on a phone mixes two of them up |
| `models.json` | Everything below, for programs, and which originals were used |
| `SHA256SUMS` | Checksums of all files |
| `raccoon.png`, `<model>-expected.png` | A test photo, and what each model should see in it. White is near |
| `NOTICE.md`, `LICENSE-….txt` | Whose work this is, and the licences. They have to go along with the models |

**In:** the photo, shrunk to the model's size, as decimal numbers: all red values row by row, then all green ones, then all blue ones. ZipDepth takes them from 0 to 1. Depth Anything wants `(colour - mean) / std`, with the numbers in `models.json`.

**Out:**

- **Depth Anything** gives one number for each point, its distance. Small is near. `1 / distance` is the nearness.
- **ZipDepth** gives the nearness, large is near, as four pictures of half the size. Their points have to be interleaved: picture `q` holds the points in the rows with `y % 2 == q / 2` and the columns with `x % 2 == q % 2`.

The numbers have no unit. To get a picture, scale them so that the nearest and the farthest 2 % are cut off.

The dependencies are `com.google.ai.edge.litert:litert` and `com.google.ai.edge.litert:litert-gpu`, tested with 2.5.0. Without the second one the models silently run on the processor. [`DepthModelsTest.kt`](android-test/src/androidTest/kotlin/depthmodels/DepthModelsTest.kt) shows all of it in about 100 lines.

## Testing

```powershell
wsl -d Ubuntu -- bash converter/tests/run.sh
```

checks the scripts, in less than a minute, after the first build. The models themselves are tested on Android, with an emulator or a phone connected:

```powershell
cd android-test; .\gradlew connectedAndroidTest
```

It runs each model on the graphics chip and compares its map with the one from the PC. An emulator usually calculates through OpenGL and a phone through OpenCL, so a pass in the emulator does not prove that every phone takes the files.

## What had to be rewritten

The scripts explain each point where it happens.

**ZipDepth:** averages over the whole picture are taken in small steps, because one big sum is too coarse with 16 bits. 1 × 1 convolutions in groups are written as ordinary ones. The last enlargement gives four pictures of half the size.

**Depth Anything 3:** only the distance picture for one photo is kept, everything for several photos and cameras is gone. Attention works with tables of four dimensions instead of five. Fixed factors are multiplied into the layer before them. The pattern for the position is stored for this one size. Enlarging by a transposed convolution is written as enlarging and convolving. The script is based on [the one from litert-community](https://huggingface.co/litert-community/Depth-Anything-3-Small), but keeps two things that it leaves out: corners stay aligned when enlarging, and the head keeps its pattern for the position. On the test photo, the nearness from the ready-made Small file there has a correlation of 0.998 with the original and is up to 63 % of the range off in single places. The one from here is off by at most 0.1 %.

## Making a release

1. Raise `VERSION` and add a section to `CHANGELOG.md`. `bash scripts/check-changelog.sh x.y.z` shows the text of the release.
2. Merge it into `main`. The workflow *Release* builds the models, checks the files and puts them into a **draft** of a release. Nobody else sees the draft.
3. Compare the draft's `SHA256SUMS` with your own `dist/`. If the models are the same, what was tested on Android is what will be released. If GitHub's computer rounded differently, download the draft into `dist/` and run the Android test with it:

   ```powershell
   gh release download vx.y.z --dir dist --clobber
   ```

4. Publish the draft on GitHub. A published version is never changed again, because apps rely on its checksums.

## Changing the converter's versions

`converter/requirements.in` names what is needed, `requirements.txt` the exact version and content of every package. After a change of the first one, make the second one again:

```bash
cd converter && ../build/bin/uv pip compile requirements.in --generate-hashes --python-version 3.12 --python-platform x86_64-manylinux_2_35 --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match -o requirements.txt
```

## Licences

The scripts and the Android test are under the [Apache License 2.0](LICENSE), Copyright 2026 Adrian Dipper. The models belong to their authors and keep their licences:

| Model | Licence |
|---|---|
| ZipDepth | [MIT](https://github.com/fabiotosi92/ZipDepth/blob/main/LICENSE), Copyright (c) 2026 Fabio Tosi |
| Depth Anything 3 Small and Base | [Apache License 2.0](https://github.com/ByteDance-Seed/depth-anything-3/blob/main/LICENSE), Copyright 2025 The Depth Anything 3 Team |

ZipDepth's authors trained it with depth maps made by Depth Anything V2 Large, whose own weights are under CC BY-NC 4.0. Those weights are not part of ZipDepth or of this repository.
