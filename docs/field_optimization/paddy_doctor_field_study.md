# Paddy Doctor field training study

The model missed all 88 healthy and 52 brown-spot photos in the two-source
rice development check, even when given the true crop. The prior addition
of 375 photos covered three conditions and lost transfer performance. This
follow-up concentrates on two exact labels using a different collection
with a wider range of field framing. Each learning comparison controls
how often those two labels appear. [Earlier rice comparison](rice_field_training_study.md).

## Source and membership

[Paddy Doctor](https://paddydoc.github.io/dataset/) was collected in a
village near Tirunelveli, India, and annotated with an agricultural officer.
The [IEEE dataset DOI](https://doi.org/10.21227/hz4v-af08) declares CC BY 4.0
through [its DataCite record](https://api.datacite.org/dois/10.21227/hz4v-af08).
Use the pinned [Source mirror on Hugging Face](https://huggingface.co/datasets/Project-AgML/paddy_disease_classification).
Its RGB subset contains images resized by the publisher. The public mirror
has 1,764 normal and 965 brown-spot rows. Match these to the inherited
`rice__healthy` and `rice__brown_spot` classes.

The 48-row preview uses three photos from each of eight ordinal intervals,
per label. It shows naturally lit close leaves and wider field scenes.
The preview did not expose plant or session IDs. Pin both source files by
publisher SHA-256. Screen all 2,729 eligible rows against the master and
the prior rice training and development sources. Keep source filenames,
row indices, file hashes and overlap exclusions. Match the online preview
to the pinned bytes by row and label, then exact pixels or same-size views
with mean RGB error at most 2 intensity levels and perceptual distance at
most four bits. Save the measured preview-to-source difference. Training
uses the original bytes from the pinned Parquet files.

Select up to 400 photos per label using twenty ordinal bins and a cap of
20 per bin, sorted by SHA-256. Proceed with at least 320 screened photos
for each label. Bins spread the samples across the archive order. Physical
specimen identity remains unknown. The Paddy Doctor collection stays in
the training role, and all evaluation uses separate sources.

[Source pin and counts](../../data/manifests/leafcheck_paddy_doctor_source_v1.json).

## Verified release

The full screen retained 400 photos per target label. It flagged 442
same-label repeated views within the archive and left 1,487 eligible files
outside the training quota. No external overlap or label-conflict flag
met the registered screening distance. The two Parquet files match their
published SHA-256. All 48 preview views show the same scene as the pinned
images at their recorded row and label. Their JPEG encodings differ by up
to 1.149 in mean RGB intensity on the 0–255 scale.

[Preview records](paddy_doctor_preflight.json) ·
[Audit receipt](paddy_doctor_release.json) ·
[Training membership](../../data/manifests/leafcheck_paddy_doctor_training_v1.json).

## Framing measurements

A validation-only appearance audit found a measurable framing difference
for both target conditions. It summarizes the fraction of perimeter
pixels within 12 intensity levels of the median color of each RGB channel.
Samples near each group median show isolated leaves on muted backgrounds
in master validation and leaves among foliage in the separate collections.

| Source and label | Images | Median perimeter fraction | Correct frozen predictions | Wrong crop |
| --- | ---: | ---: | ---: | ---: |
| Master validation, brown spot | 131 | 0.487 | 92 | 0 |
| Master validation, healthy | 298 | 0.625 | 266 | 0 |
| Hasan, brown spot | 52 | 0.094 | 0 | 36 |
| Hasan, healthy | 34 | 0.079 | 0 | 26 |
| BanglaRiceLeaf, healthy | 54 | 0.103 | 0 | 18 |
| Paddy Doctor preview, brown spot | 24 | 0.040 | — | — |
| Paddy Doctor preview, healthy | 24 | 0.034 | — | — |

The image border provides a reproducible framing proxy. Disease severity,
capture distance, label definitions and group composition can differ
alongside it. The audit supports the rationale for adding real field
scenes. The primary effect estimate comes from the matched training run.

[Measurement record](rice_framing_audit.json).

The [Indian Rice Disease Dataset](https://doi.org/10.21227/4rmf-gd63)
is a separate brown-spot and healthy collection, annotated by domain
experts. Its public catalog declares CC BY 4.0 and lists a 24.02 MB
sample archive and an annotation CSV. The publisher requires a login to
retrieve the files. It remains a candidate for a separate confirmation
source, with image overlap and available capture groups still to verify.

## Registered learning comparison

Use the same 160-pixel custom residual CNN, random seed 434 and twelve
epochs for both arms, with the frozen 177-class master split and train-only
normalization. The control draws from master training for each added label.
The treatment uses the newly screened image at the same position. Both
have the same label order, class weights, augmentation and step budget.
Select checkpoints by full master validation macro-F1. Use the existing
loss and epoch tie breaks. Re-score the selected checkpoints with eight
orientation views.

Use the unchanged Hasan and BanglaRiceLeaf development cohorts. The
candidate may lose at most 0.005 master macro-F1 or accuracy against the
control. It must gain at least 0.05 mean source field macro-F1 against
both the control and deployed model, with no individual loss above 0.015
against the control. Require at least three additional correct predictions
for each of healthy and brown spot against the control. This requirement
keeps both target conditions in the advancement decision.

Passing the guards earns a matched repeat seed. Any deployment candidate
also needs a longer training comparison with the incumbent and fresh
field evidence. The master test, reported PlantDoc supplement and prior
reserved photographs stay sealed.

[Exact registered plan](../../configs/leafcheck_paddy_field_study_v1.json).

```sh
.venv/bin/python scripts/inspect_paddy_doctor_source.py --output data/raw/leafcheck_field_v14/rice/paddy-doctor-preflight
.venv/bin/python -m venv runs/field_v14/rice-source/arrow-env
runs/field_v14/rice-source/arrow-env/bin/python -m pip install --only-binary=:all: pyarrow==26.0.1 numpy==2.5.5 Pillow==13.0.0
runs/field_v14/rice-source/arrow-env/bin/python scripts/prepare_paddy_doctor_training.py --fetch
.venv/bin/python scripts/run_paddy_field_study.py --run runs/field_v14/paddy-study
```

Restore the earlier rice study images and manifests before overlap screening.
Use the same run command for recovery when the existing trainer has stopped.

After the automatic comparison, replay the same 257 files with rice
supplied offline. Contrast the gain in crop recognition with residual
condition errors across all seven inherited rice labels. The replay also
checks that CPU automatic labels agree with the saved comparison. This
descriptive diagnostic has no role in the advancement rule.

```sh
.venv/bin/python -m leafcheck.evaluate_paddy_field_study --run runs/field_v14/paddy-study --output runs/field_v14/paddy-study/known-crop --given-rice
.venv/bin/python scripts/verify_rice_field_comparison.py --run runs/field_v14/paddy-study --plan configs/leafcheck_paddy_field_study_v1.json
```

## Completed comparison

Both arms completed 12 epochs and 5,616 updates. Each selected epoch 12
by master validation macro-F1 and reloaded successfully. The repeat arm
took 13.82 minutes and the Paddy Doctor arm 13.72 minutes on Apple MPS.
The master values in the table use eight orientation views, as do the
field scores. Field macro-F1 is the equally weighted mean of the two
sources. Each source averages its represented labels.

| Model | Master validation macro-F1 / accuracy | BanglaRiceLeaf correct | Hasan correct | Mean field macro-F1 | Wrong crop out of 257 |
| --- | --- | ---: | ---: | ---: | ---: |
| Deployed 224-pixel CNN | 0.649221 / 89.75% | 33/119 | 3/138 | 0.185911 | 153 |
| Matched 160-pixel repeats | 0.472899 / 79.73% | 26/119 | 4/138 | 0.166667 | 215 |
| Matched 160-pixel Paddy Doctor | 0.487904 / 81.47% | 58/119 | 14/138 | 0.400210 | 152 |

The matched gain was 0.015005 master macro-F1 and 0.233543 mean field
macro-F1. Healthy rose from zero to 25 correct of 88, and sheath blight
from 30 to 47 of 117. Brown spot stayed at zero of 52. The candidate met
the aggregate guards and missed the required three additional correct
brown-spot predictions. It did not earn a repeat or deployment.

| Model | Correct with rice supplied | Healthy out of 88 | Brown spot out of 52 | Sheath blight out of 117 | Wrong-crop cases recovered |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deployed | 86/257 | 0 | 0 | 86 | 50 |
| Matched repeats | 96/257 | 0 | 0 | 96 | 66 |
| Paddy Doctor | 141/257 | 38 | 3 | 100 | 69 |

Supplying the true crop exposes both failure modes. The treatment still
missed 49 of 52 brown-spot photos within the seven rice labels, predicting
blast for 27 and sheath blight for 22. The 52 come from Hasan alone and
38 were captured on one recorded day. The three recovered photos span
two days. This establishes a source-specific limitation.
The app continues to use the frozen course checkpoint. These two field
cohorts have guided development and require separate confirmation before
field gains can support a deployment decision.

[Automatic result and verification](paddy_field_study_result.json) ·
[Supplied-crop result and verification](paddy_field_given_rice.json) ·
[Follow-up study](rice_field_source_mix.md)
