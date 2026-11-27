# BRRI rice source screening

The [Rifat et al. archive](https://doi.org/10.17632/vwv3nry3wr.1) declares
CC BY 4.0. The [associated paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC12398871/)
describes expert annotations and collection at two BRRI field sites.
Check whether the archived photographs reproduce the natural scenes where
LeafCheck misses healthy rice. The existing app has exact healthy and
multiple blast outputs. Leaf scald is outside its 177 labels.

The ZIP directory contains 2,753 cataloged files in seven original image
categories, a separate generic Rice folder with 16 files, and two augmented
parts. A deterministic filename-hash sample selected 24 healthy, 12 scald,
and 12 blast entries from the publisher's original folders. Verified each
HTTP byte range and each ZIP member CRC before computing a local SHA-256.
Only the directory and selected original ranges were retrieved. The
publisher's whole-archive SHA-256 is listed for full-download reproduction.

Every sampled image shows an isolated leaf against a plain background.
Forty-one had a majority of near-white perimeter pixels after resizing.
Visual review of the other seven showed plain gray, black or pale-blue
backgrounds. Six files have machine-readable dates, all October 31, 2024
with the same Redmi camera. No sample has a verified specimen identifier.

The raw and decoded-pixel screen found no exact matches. The perceptual
screen flagged nine possible overlaps against the master. Reviewed eight
train or validation pairs. The isolated leaf shape and simple backgrounds
make these weak duplicate candidates. The test-path flag remained an
integrity record. Neither that file nor any held-out predictions were used
in this study. No new files entered training, validation or confirmation.
The main reason is the background mismatch with natural uploads.

[Sample identities and screening](brri_rice_preflight.json) ·
[Perimeter measurements](brri_rice_background.json).

```sh
.venv/bin/python scripts/inspect_brri_rice_source.py --output data/raw/leafcheck_field_v14/rice/brri-rifat-preflight
```
