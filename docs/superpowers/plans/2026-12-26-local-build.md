# Local Build Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** One command builds ZipDepth, Depth Anything 3 Small and Base for Android into `dist/`, checked on the PC and in an emulator.

**Architecture:** `build.sh` sets up Google's converter, fetches the originals, converts each model and puts `dist/` together. `converter/models.py` is the only place that describes the models. `android-test/` reads that description from `dist/models.json` and knows nothing else about them.

**Tech Stack:** Bash, Python 3.12, litert-torch 0.12.0, torch 2.13.0; Android: AGP 9.3.0, Gradle 9.5.1, LiteRT 2.5.0.

**Spec:** `docs/superpowers/specs/2026-12-26-depth-models-design.md`

## Global Constraints

- The two apps' folders are only read, never changed.
- Everything that is downloaded or built stays in `build/` and `dist/`, which git ignores.
- Originals are fixed by commit or SHA-256 and refused if they differ.
- No times measured on a phone anywhere.
- Commits use the GitHub no-reply address.

## Review Focus

- An unknown model name: one sentence, exit code 1, `dist/` untouched (Task 3).
- A conversion that fails or is interrupted: the previous `dist/` stays complete, no half file has a final name (Task 3).
- Weights that do not fit the network: stop instead of converting random numbers (Task 1).
- A folder with a space in its path (Task 3).
- A checkout on Windows with `core.autocrlf=true`: the scripts still run in WSL (Task 5).

### Task 1: One converter for three models

**Files:** Create `converter/models.py`, `converter/tests/test_models.py`. Modify `converter/{convert.sh,sources.sh,convert_zipdepth.py,convert_depth_anything.py}`.

**Interfaces:** Produces `models.MODELS: dict[str, Model]` with the ids `zipdepth`, `depth-anything-3-small`, `depth-anything-3-base`; `models.nearness(model, raw) -> ndarray[height, width]` from 0 to 1; `<work>/sources/<id>/origin.txt` with one line per original (`code <address> <commit>` or `file <address> <sha256>`).

- [ ] Tests: ids and sizes; `nearness` puts ZipDepth's four quarters in order; distances become nearness; one colour gives zeros and not NaN.
- [ ] Small: `DA3-SMALL` at `e08cab65ca0ec38e7826075418411ab90cab4da3`, `config.json` `a486e29e82b7ab4a7d4cefc1ea4526cfe2ae438a572c8ca98917cfbcde7447d2`, `model.safetensors` `364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf`.
- [ ] `convert_depth_anything.py` stops if weights for the backbone or the head are missing; smallest correlation 0.9999.
- [ ] Convert all three. Expected: exit code 0; ZipDepth and Base as accurate as in the gallery.

### Task 2: Notice what a phone calculates wrongly

**Files:** Modify `converter/litert_file.py`. Create `converter/tests/test_litert_file.py`.

**Interfaces:** Produces `litert_file.problems(path) -> list[str]`, used by `run`.

- [ ] Tests with tiny converted networks: an average over 64 × 64 points at once is reported, the same in steps of 2 is not; enlarging with aligned corners is not reported; both flags set in the file are.
- [ ] Implement by reading the file's own tables. Limit: 100 points for one average or sum.

### Task 3: `build.sh` and `dist/`

**Files:** Create `build.sh`, `VERSION` (`0.1.0`), `converter/make_dist.py`, `converter/tests/{test_make_dist.py,test_build.sh}`. Remove `converter/expected_map.py`, whose work `make_dist.py` does.

**Interfaces:** `bash build.sh [id ...]`, all models without a name. Produces `dist/{<id>-<version>.tflite, <id>-expected.png, raccoon.png, models.json, SHA256SUMS, LICENSE-*.txt, NOTICE.md}`. `dist/` holds exactly the models that were named, and is replaced only when everything is finished.

- [ ] Tests: unknown name; path with a space; checksums and shapes in `models.json` agree with the files; a failure leaves the old `dist/`.
- [ ] Setup and downloads run at the same time, and so do the conversions (about 7 GB of memory together). Each has its log in `build/logs/`.

### Task 4: Android test

**Files:** Create `android-test/` (Gradle wrapper and versions as in the apps, one library module without code of its own) with `src/androidTest/kotlin/.../DepthModelsTest.kt`. Its assets are `dist/`.

- [ ] For each model in `models.json`: all of it runs on the graphics chip, every number is finite, correlation with the expected map above 0.99.
- [ ] Run on `Pixel_8_Pro` in `H:\avd`, only if it is not running. Start it, save a snapshot, test, load the snapshot, delete it, stop the emulator without saving.
- [ ] See the test fail once with a wrong expected map.

### Task 5: README and final check

- [ ] README in plain words: what, how to build, how to use the files, what was rewritten, measured agreement.
- [ ] Fresh clone with `core.autocrlf=true` builds ZipDepth and gives the same checksum.
- [ ] Merge into `development` with `--no-ff`.
