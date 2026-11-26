# Wheat source intake

Wheat was a common wrong-crop output for the rice photos. The deployed
model predicted wheat on 23 of the first 60 photos and 65 of 257 photos
from the later two-source validation. Screen clearly labeled wheat before
using it as a separate external reference. [Rice comparison](rice_field_study_result.json).

## Original Holeta wheat archive

The [publisher archive](https://doi.org/10.17632/wgd66f8n6h.1) declares
CC BY 4.0 and holds 407 JPEGs across healthy, stripe rust and Septoria.
The downloaded archive matches the publisher's SHA-256. All camera headers
record March 31, 2021, and Canon EOS Rebel T6i. The publication lists a
different camera. These headers describe one observed camera day, with no
verified leaf, plot or specimen identifiers.

Every file has an exact raw-byte match in the original master, including
one repeated archive image. Of the 406 distinct byte hashes, the frozen
release contains 291 in training, 73 in validation and 41 in test. One
other hash was excluded before the release freeze. The matched master
rows use `wheat__healthy`, `wheat__septoria` and `wheat__yellow_rust`.
These row counts describe dataset membership only. The archive is already
represented in the existing model's training and evaluation records, so
it remains excluded from new training or confirmation roles. No model
inference ran on this archive.

[Source pin](../../data/manifests/leafcheck_holeta_wheat_source_v1.json) ·
[Exact-overlap summary](holeta_wheat_overlap.json).

After restoring and verifying the publisher archive, extract it to a new
local directory. From the repository root run the source audit with the
exact directory containing the extracted archive paths.

```sh
.venv/bin/python scripts/inspect_holeta_wheat.py --extracted data/raw/leafcheck_field_v14/wheat/extracted --output runs/field_v14/wheat-source/reproduction.json
```
