# Matched wheat field training study

The deployed model found stripe rust in 8 of 25 source-held wheat scenes
and named a different crop on 12. Its original validation set contains
289 yellow-rust photos, and the corresponding training class has 1,011
files. Test whether a different source of photographs helps beyond giving
the same labels more weight during training. [Wheat intake and baseline](wheat_source_intake.md).

## Registered design

Download the three task-compatible classes from the Long release. All 489
files passed the content, label and overlap screen. The source contributes
239 yellow-rust, 128 brown-rust and 122 healthy images. Raw SHA-256, decoded
hashes and the existing Hamming-distance-4 overlap screen found no matches
in the protected data or between the admitted candidates. These methods
can miss repeat views. The release lacks reliable specimen and capture
groups, so the source stays entirely in the experimental training split.
The published metadata and chosen labels remain traceable. [Release seal](long_wheat_release.json).

Each 160-pixel scratch arm uses all 59,008 master training photos and 489
additional exposures. The control draws photos of the same labels from
master training. The intervention substitutes the screened Long photos.
The suffix label order, original image pixels, seed 434, 12-epoch budget,
class weights and master-train normalization match. Both models use the
same custom residual CNN and all 177 outputs. A mixed-batch smoke check
verified that the original pixels and all target IDs match, with different
pixels in the added slots. Epoch selection uses master validation macro F1.
The selected epochs are then compared with eight-view probability averaging.

Score the 25 NUST positive-mask development scenes with all 177 labels
eligible, keeping source and capture-date distinctions. The screen requires
at least four additional stripe-rust top ranks over the matched control
and three over the deployed model. The number of wrong crops may not rise
against the control. Neither of the two dates with at least ten examples
may lose more than one stripe-rust hit. The master macro-F1 and accuracy
may each decline by at most 0.005, and master wheat macro-F1 by at most 0.010.
The earlier two-source rice development check allows a decline of at most
0.025 in mean source macro-F1 as a check on cross-crop regressions.

Passing every guard earns replication under a second matched seed. The
diagnostic has positive stripe-rust masks only, with no field-specific check
of brown-rust precision or healthy-wheat reliability. It supports a decision
about another experiment. A model proposed for deployment would need fresh
independent evidence. The frozen CSC-427 result and the publisher test
photos stay outside this development comparison.

[Protocol and gates](../../configs/leafcheck_wheat_field_study_v1.json) ·
[Training membership](../../data/manifests/leafcheck_wheat_field_training_v1.json).

```sh
.venv/bin/python scripts/prepare_long_wheat_training.py fetch
.venv/bin/python scripts/prepare_long_wheat_training.py build
.venv/bin/python scripts/prepare_wheat_field_study.py
.venv/bin/python scripts/run_wheat_field_study.py --run runs/field_v14/wheat-study
```

The setup command generates the pinned configuration and training archive.
Use it once in a new reproduction checkout. If registered configuration
files are already present, the builder can verify them when restoring the
training archive. The run command uses one writer, reloads completed work,
and resumes incomplete training from the saved optimizer and random states.
