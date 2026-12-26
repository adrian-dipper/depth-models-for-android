# Changelog

Each release has a section `## [x.y.z] - YYYY-MM-DD`. Its text becomes the text of the GitHub release.

## [0.1.0] - 2026-12-26

Three networks that see depth in an ordinary photo, ready for the graphics chips of Android phones:

- **ZipDepth**, 13 MB, for photos of 512 × 896 points
- **Depth Anything 3 Small**, 55 MB, for 504 × 896 points
- **Depth Anything 3 Base**, 205 MB, for 504 × 896 points

They are LiteRT files and run completely on the graphics chip. `models.json` describes what goes in and what comes out,
`SHA256SUMS` has the checksums, and the raccoon with its three maps shows what each model should see.

So far they were tested on a PC and in an Android emulator, not on a phone.

ZipDepth is under the MIT licence, Depth Anything 3 Small and Base are under the Apache License 2.0. `NOTICE.md` and the
licence texts have to go along with the models.
