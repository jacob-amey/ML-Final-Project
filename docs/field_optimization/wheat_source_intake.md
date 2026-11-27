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

## Native camera uploads

The [NUST archive](https://doi.org/10.5281/zenodo.21672928) supplied a real
7,181,269-byte Nikon JPEG measuring 6,016 × 4,000. The previous package
rejected the original at 24,000,000 pixels. The updated app accepts up to
25,000,000 pixels and still enforces its 10 MiB limit. Twenty-seven of the
90 publisher training JPEGs are in the newly accepted pixel range. The
size check used one publisher training photo. The fixture has a positive
stripe-rust mask and was used for software verification only.

Lossless upload staging at PNG compression level 1 preserved every RGB
pixel in the controlled encode checks. Its camera temporary file grew from
25.6 MB to 42.3 MB. On this Mac, median complete upload and comparison time
fell from 3.260 s to 2.243 s across three warm requests per version. The
small demonstration fixture changed from 51.9 ms to 50.3 ms. Predictions and
scores matched exactly across all four models in the two timed versions.
The final standalone comparison also matched all 177 scores exactly.

The exact packaged app loaded all four models and ran the camera image from
the browser file picker through prediction. The deployed CNN ranked wheat
bacterial leaf streak first and yellow rust second, showing a condition
ranking error against the publisher's positive stripe-rust annotation.
Over-limit and malformed files remained clearly rejected. The extracted
package passed all 20 website tests. The test of one camera JPEG does not
estimate disease accuracy on the collection.

[Packaged verification and timings](camera_ready_verification.json) ·
[Archive identity](camera_ready_archive.json).

## Registered NUST wheat diagnostic

A positive stripe-rust mask supports a presence check for the fixed
`wheat__yellow_rust` output. The field scenes can show several leaves and
conditions. This diagnostic tracks rank, crop and suggestion behavior. It
cannot estimate performance on healthy plants or generalize beyond this
source. The crop-supplied replay is offline and keeps all inherited wheat
conditions. The endpoint continues to use automatic crop classification.

Use the publisher's 90 training image and mask pairs for intake only.
Require a positive binary mask with matching dimensions, exact source bytes,
known date, and the app's file and pixel limits. Screen raw bytes, corrected
frame-zero pixels and near repeats against protected sources and within the
candidate set. Use at most 12 originals per recorded day, ranked by image
hash. Preserve the 10 publisher test images outside the study. Exclude the
camera fixture already replayed in the upload investigation. Exclude one
mismatched mask. The JPEG-only intake excluded MPO camera photos. The final
intake restores these files using the same frame-zero policy as the app.
The corrected 25-photo membership spans three days and is pinned before any
cohort predictions. [Registered membership](../../data/manifests/leafcheck_nwrd_wheat_diagnostic_v1.json).

```sh
.venv/bin/python scripts/prepare_nwrd_wheat_diagnostic.py --output data/processed/leafcheck_nwrd_wheat_diagnostic_v1
.venv/bin/python -m leafcheck.nwrd_wheat_diagnostic --output runs/field_v14/nwrd-wheat-diagnostic
```

The frozen model ranked stripe rust first on 8/25 scenes and in the top
three on 15/25. It predicted wheat on 13/25. Restricting the ranking to
wheat in an offline replay recovered five additional stripe-rust ranks.
The current score cutoff returned eight suggestions, including six that
matched the mask annotation and two that named the wrong crop. For example,
`train/images/139.jpg` was labeled cucumber bacterial wilt at 81.4%, with
the annotated wheat class in fourth place. The three recorded dates have
only 12, 12 and 1 scenes. These are descriptive checks on one photo source.
The extracted app reproduced the cucumber error and the correct stripe-rust
suggestion on `train/images/5.jpg`. The API matched every ordered score
from standalone inference on both original images.

Both example scenes show overlapping leaves and several small annotated
regions. The stripe-rust mask covers less than one percent of the original
image in 21 of 25 scenes. The CNN ranked the annotation first on seven of
those 21 and on one of the four larger-mask scenes. Mask area alone had
little descriptive value in this limited collection.

In the original master split, the same model ranked wheat yellow rust first
on 261/289 validation photos and predicted wheat on 284/289. There are
1,011 wheat yellow-rust training files. The large difference between the
two collections supports investigating acquisition and framing. Other
explanations include incomplete symptom visibility, several conditions on
one plant and missing specimen metadata. The counts do not isolate a cause.

[Source diagnostic result](nwrd_wheat_diagnostic_result.json) ·
[Photo-level evidence](nwrd_wheat_diagnostic_predictions.csv) ·
[Packaged upload replay](nwrd_wheat_packaged_upload.json) ·
[Original validation counts](master_wheat_validation_context.json).

## Long wheat field collection

The [John Innes Centre release](https://doi.org/10.5281/zenodo.7307816)
contains 999 PNGs under CC BY 4.0. The [associated study](https://pmc.ncbi.nlm.nih.gov/articles/PMC10953319/)
describes wheat photographed in field and glasshouse growing conditions.
An output-blind preview selected 12 files each from yellow rust, brown
rust and healthy. All 36 matched publisher checksums and cleared the
initial overlap screen. They include both close views and wider scenes
with leaves, heads and natural backgrounds. None has a recorded camera
date in its PNG metadata. Specimen independence remains unknown.

Register the three corresponding inherited labels. Keep the entire
collection in the training role and leave the NUST diagnostic separate.
The full intake verifies publisher bytes and any preview SHA-256 values,
then screens against registered data and NUST. Repeat views and label
conflicts remain excluded with a source pointer. Septoria and powdery
mildew are outside this targeted experiment. No model scores from the Long
photos were inspected during intake.

[Publisher file registry](../../data/manifests/leafcheck_long_wheat_training_v1_source.json) ·
[36-photo preview audit](long_wheat_preflight.json).

```sh
.venv/bin/python scripts/prepare_long_wheat_training.py fetch
.venv/bin/python scripts/prepare_long_wheat_training.py build
```
