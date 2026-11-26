# Source-separated rice field training study

The frozen model chose the wrong crop on only 15 of 968 master rice validation rows and 57 of 60 RiceLeafDiseaseBD field photos. Restricting the latter to rice produced fifteen correct labels, including zero healthy cases. These findings motivated a comparison of new field photographs and repeat draws at matched label exposure.

## Candidate sources and intake decision

- Training additions use [Munna RiceLeafDiseaseBD v3](https://data.mendeley.com/datasets/86s4jzj2m4/3), CC BY 4.0. The 420-candidate expansion retrieves only unmarked originals, excludes the 60 previous diagnostic file locators and restricts intake to healthy, brown spot and sheath blight. The filename-day cap is 22 per condition. After screening and the size cap, 125 photos per condition remain across 8 brown-spot and 10 healthy and sheath-blight filename-day groups. The source's blast naming has no role in this trial.
- [Hasan's field collection](https://data.mendeley.com/datasets/hx6f852hw4/1), CC BY 4.0, contributes 138 screened photos across the three exact labels. Its publisher test folder serves only as an external development source for this study. The healthy views span two observed days and both disease conditions span four days. All three conditions appear on October 6, 2023. Some observations share camera timestamps. Hash screening retained one view per matching same-label group and excluded label conflicts. The intended role here is held by the entire source.
- [BanglaRiceLeaf v2.1](https://doi.org/10.7910/DVN/XAOBYW) provides 54 healthy and 65 sheath-blight photos after screening and sample selection. Its dataset record declares CC0, and the [paper](https://doi.org/10.1016/j.dib.2026.113050) describes repeated views in BRRI fields. All 918 original archive entries for these two conditions lack EXIF dates. To limit sequence concentration, the intake uses at most one retained view per five adjacent archive numbers and per condition. These bins are proxies for file order, with no documented specimen identity. The source contains neither a scored brown-spot label nor a role in training.
- The [Rimi collection](https://data.mendeley.com/datasets/kx9rx8p2mz/1) was downloaded and checked against its published archive hash. All 252 healthy files had the same date and a Realme C21 camera tag. Every brown-spot filename matched a web-style pattern and lacked capture date and camera fields. The release archive included no CSV and had five more bacterial-leaf-blight image entries than the catalog. The naming pattern alone does not establish provenance. These findings leave class and acquisition conditions confounded. The Rimi archive remains outside the experiment.
- The dated healthy images in the Monirampur collection remain unscored and unassigned. They all come from one known day, which is separate from the brown-spot days.

The release screened 1,488 candidate photos against the frozen master, PlantDoc and previously registered field sources using raw bytes, decoded-pixel D4 identity and a visual hash radius of four bits. It also checked across the three new study sources and grouped likely repeated views within sources. The screen found 4 cross-label candidates in Hasan and 289 other repeated views across the collected sources. These hashes miss some transformations. Contact sheets show field framing and green foliage in both validation sources, with source-specific framing and some likely repeat views. Treat exact file counts and source-group claims separately from independent specimens.

## Controlled training and reproducibility

Both 160-pixel residual CNNs start with randomly initialized weights and train for twelve epochs on all 59,008 master training images plus 375 aligned additions. The control repeats seeded original images with replacement, matched label by label and slot by slot to the actual added field photos. The two arms share the optimizer, schedule, class weights, train-only normalization and batch order. Full-label master validation macro-F1 selects each arm's checkpoint. Ties retain the existing training rule. Compare eight-view predictions using all 177 outputs. In each source, average field F1 over its represented reference labels and count wrong-crop errors separately. The preregistered advancement rule considers both source cohorts, with master validation guards.

- Restore and verify the archive downloads against the [2023 source pins](../../data/manifests/leafcheck_rice_2023_sources.json), [BanglaRice pins](../../data/manifests/leafcheck_banglarice_v2_1_sources.json) and [Munna pins](../../data/manifests/leafcheck_rice_sources_v1.json).
- Place the two pinned BanglaRice RAR files under `data/raw/leafcheck_field_v13/rice/`, then extract each to a fresh folder named for its archive stem. Restore the pinned Munna workbook and perform the original acquisition or use its manifest, then run its expanded acquisition. The assigned source selection never touches test predictions.
- Run the following commands from the repository root. Choose fresh run directories when repeating a completed study. For an interrupted arm use the same `--run` directory with `--resume`, after confirming the earlier writer has stopped.

```sh
.venv/bin/python scripts/inspect_rice_field_sources.py --expanded
.venv/bin/python scripts/acquire_hasan_rice.py
.venv/bin/python scripts/prepare_rice_field_study.py --output data/processed/leafcheck_rice_field_study_v1
.venv/bin/python -m leafcheck.train --config configs/leafcheck_rice_field_matched_repeat_seed434.json --run runs/field_v13/reproduction/matched_repeat
.venv/bin/python -m leafcheck.train --config configs/leafcheck_rice_field_new_field_seed434.json --run runs/field_v13/reproduction/new_field
.venv/bin/python -m leafcheck.evaluate_rice_field_study --run runs/field_v13/reproduction --output runs/field_v13/reproduction/comparison
```

The rebuilt training and validation manifests must match the digests in the [registered plan](../../configs/leafcheck_rice_field_study_v1.json). The file-level source and inspection details are recorded in the [release audit](rice_field_release_audit.json).

To recover the registered run in place, use the sequential runner after the older launcher has stopped:

```sh
caffeinate -i .venv/bin/python scripts/run_rice_field_study.py --run runs/field_v13/rice-study
```

The runner refuses a second writer, checks the saved arm configuration, resumes incomplete arms and skips completed arms with reload evidence. It executes the registered validation comparison after both checkpoints finish. A live-writer check was exercised against the original sequence. Logs and checkpoints remain in the existing study directory.

## Deployed reference on the registered cohorts

The promoted 224-pixel model was replayed on CPU before either study arm was compared. The original 177 outputs were eligible. The reference scored 33/119 on BanglaRiceLeaf, with represented-label macro-F1 0.336735 and 48 wrong-crop predictions. It scored 3/138 on Hasan, with represented-label macro-F1 0.035088 and 105 wrong-crop predictions. All 36 correct results were sheath blight. The reference classified zero of 88 healthy and zero of 52 brown-spot photos correctly. Equal-day accuracy within Hasan was 0.01553. The source differences support tracking both crop and condition failures and keeping the two cohorts distinct.

[Reference metrics and hashes](rice_field_deployed_reference.json) · [Image-level replay](rice_field_deployed_reference.csv).

## Upload replay of the deployed reference

A fresh extraction of the existing condition-coverage demo loaded its four
models. The packaged upload endpoint accepted five original development
photos from the two source cohorts. All 177 scores agreed exactly with
standalone inference on each image. Results included two correct sheath-blight
predictions, healthy rice predicted as rice blast at 98.7%, brown spot
predicted as banana bunchy top at 99.5%, and healthy rice predicted as healthy
sugarcane at 92.9%. All five received suggestions under the deployed rule.
Malformed JPEG bytes returned HTTP 400. These selected examples demonstrate
where the model fails; the full cohort is needed to estimate error rates.

[Packaged upload trace](rice_field_packaged_upload.json).

## Completed matched comparison

Each arm completed twelve epochs and 5,568 optimizer updates. The comparison
verified the registered membership, checkpoint identity and reload behavior.
An independent pass reconciled all 257 unique prediction IDs for each
checkpoint and recomputed precision, recall, F1 and crop errors from the saved
predictions. The field columns use the same originals for every checkpoint.
Master validation numbers for the two pilots use D4 probability averaging.

| Model | Master validation macro-F1 | Master validation correct | BanglaRiceLeaf correct / wrong crop | Hasan correct / wrong crop | Mean field macro-F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Frozen deployment, 224 px | 0.649221 | 15,111/16,836 | 33/119 · 48 | 3/138 · 105 | 0.185911 |
| Same-label repeat control, 160 px | 0.479923 | 13,489/16,836 | 39/119 · 51 | 8/138 · 95 | 0.224537 |
| New original field photos, 160 px | 0.485668 | 13,634/16,836 | 7/119 · 104 | 1/138 · 121 | 0.054784 |

The addition improved master validation macro-F1 by 0.005745 and accuracy
by 0.8612 percentage points. Field macro-F1 fell by 0.277778 on BanglaRiceLeaf
and 0.061728 on Hasan, so all three field guards failed. Correct predictions
fell from 47 to 8 of 257 and wrong crops rose from 146 to 225. All correct
field predictions in either pilot were sheath blight. Both scored zero of 88
healthy and zero of 52 brown-spot images. Master and field results support
different judgments of the candidate. This study tests one source addition at
one training budget and seed. The frozen 224-pixel checkpoint also has a
different training budget, so the two short pilots do not isolate a training
data effect against it. Retain deployment and skip the duplicate seed.

[Verified comparison and checkpoint hashes](rice_field_study_result.json).
The corresponding prediction files are in `runs/field_v13/rice-study/comparison/`.

## Registered follow-up on condition ranking

The candidate added 79 wrong-crop errors across the two development cohorts.
Test how much of that can be recovered by supplying the true crop offline.
Keep all seven rice conditions eligible. Use the same checkpoints, 257 photos
and D4 scoring. Reconcile the automatic labels against the saved comparison,
then report source macro-F1, per-class correct counts and the fraction of wrong
crops recovered. A mean F1 increase of at least 0.05 will indicate that crop
routing explains part of the lost accuracy. The remaining condition errors
will govern whether crop context could be enough for another study. This
uses true reference crops and cannot promote an application policy. Keep the
course test set and field holdouts outside the analysis.

```sh
.venv/bin/python -m leafcheck.evaluate_rice_field_study --run runs/field_v13/rice-study --output runs/field_v13/rice-study/given-rice --given-rice
```

The supplied-crop replay reproduced every saved automatic label on CPU.
For the deployed model it recovered 50 of 153 wrong crops, taking exact
predictions from 36 to 86 of 257. The repeat control recovered 59 of 146
and rose from 47 to 106. The field-trained model recovered 57 of 225 and
rose from 8 to 65. For that model, mean source macro-F1 increased from
0.054784 to 0.278354 and remained below the conditional control at 0.351553.
All three still scored zero of 88 healthy and zero of 52 brown-spot photos.
This supports a distinct condition-ranking problem within rice. Report
these as offline measurements with the reference crop supplied.

[Supplied-crop metrics and prediction hashes](rice_field_given_crop.json).

## Additional source screening

The [Zenodo paddy collection](https://doi.org/10.5281/zenodo.15465369) lists
228 healthy and 203 sheath-blight archive entries. A fixed 24-photo sample
used the same camera date and a pale mesh backdrop throughout. All 12
sampled sheath-blight photos used an iPhone 11, while the healthy sample
used two different camera models. The 12 healthy files decode as MPO and
did not enter the JPEG/PNG intake hash screen. The 12 sheath photos cleared
the protected index at the recorded threshold. Neither sample establishes
independence by specimen. Keep the source unassigned because the observed
capture setup does not support field validation and the camera and label
are confounded in the sample. [Archive checks](rice_zenodo_archive_preflight.json).

## Frozen feature-center diagnostic

The supplied-crop results suggest the remaining bottleneck includes the
condition ranking. Test whether the frozen 224-pixel CNN already encodes
condition information that a distance-based ranking can use. Both arms
fit one cosine class center per rice label. Each uses the exact 375-slot
same-label supplement design and all eligible master rice training images.
The master-only mean centers pooled eight-view features before L2
normalization. Validation uses the same two source cohorts and the master
rice validation rows. This measures generalization of the feature ranking
when the crop is known. The separate automatic replay only uses the new
condition ranking on photos the deployed CNN already calls rice.

The [registered protocol](../../configs/leafcheck_rice_feature_centers_v1.json)
sets field, healthy and brown-spot recall, and master validation guards.
A candidate must clear all of them before considering additional independent
confirmation. Source confirmation, a full regression evaluation and real
upload verification would precede a deployment decision. The test probes
class averages in a fixed representation, inspired by the distance-based
classification in [Snell et al.](https://proceedings.neurips.cc/paper/2017/hash/cb8da6767461f2812ae4290eac7cbc42-Abstract.html).
The LeafCheck model was trained from random initialization and the feature
extractor stays frozen throughout the probe.

```sh
.venv/bin/python -m leafcheck.rice_feature_centers --output runs/field_v13/rice-centers
```

The deployed condition ranking scored 0.327449 mean field macro-F1 at the
supplied crop. The repeat and new-field centers scored 0.259731 and 0.259309.
Their master rice conditional macro-F1 was 0.614526 and 0.637207 versus
0.789377 for deployment. The field centers again scored zero for healthy
and brown spot. All advancement checks failed. Independent reconciliation
matched all 257 field prediction IDs and the class F1 from the CSV. This
specific class-average method missed the deployment benchmark. It leaves
open whether different features or cleaner supervision would help.
[Matched feature-center result](rice_feature_centers_result.json).

## Acquisition metadata and an overlapping archive

The master contains 1,041 healthy, 457 brown-spot and 46 sheath-blight rice
training files. None of these classes has a documented leaf ID. Filename
dates in the healthy and brown-spot rows span the same four days in training
and validation. Train files tagged within 30 seconds of a validation file
exist for 277 of 286 dated healthy and 82 of 90 dated brown-spot validation
rows. These filenames are imperfect capture proxies. An exact timestamp
review across all train and validation classes found six candidate rice
pairs. Two showed matching image geometry and four remain visually similar
with unconfirmed identity. The full 177-label validation result is 0.649221
macro-F1. Excluding the two geometry-supported repeats yields 0.649201.
The frozen split remains the course record. The validation sensitivity and
candidate IDs are saved separately. [Capture audit](master_rice_capture_audit.json).

The CC BY 4.0 [IoT-RiceMobileNet archive](https://doi.org/10.5281/zenodo.21140529)
reproduces the paper's 773 published image count. Its 110 healthy and 190
brown-spot exports match the requested labels. Every entry in both folders
is 480 × 640 without a recorded capture date. The byte, decoded-pixel and
visual check flagged 25 brown-spot files against the earlier rice study,
13 against its Munna training images and 12 against Hasan development.
Contact sheets for eight of each group show matching leaf and background
details, including visually rotated copies. The remaining flagged candidates
stay excluded without an individual identity claim. The within-source
screen removed another 13 brown-spot and 10 healthy repeat candidates.
The archive stays wholly unassigned because the observed overlap and missing
capture metadata prevent a defensible independent role. These observations
describe the files and do not establish how they entered the archive.

[Source pin](../../data/manifests/leafcheck_iot_rice_source_v1.json) ·
[File-level screened membership](iot_rice_source_screen.json).
Restore the pinned archive to its registered path and run the following
command to reconstruct the file audit without model inference.

```sh
.venv/bin/python scripts/inspect_iot_rice.py --output runs/field_v13/rice-sources/iot-rice-source-screen.json
```

The [ICAR rice and maize source](https://aikosh.indiaai.gov.in/home/datasets/details/crop_disease_and_insect_pest_image_dataset_for_rice_and_maize.html)
lists Indian field images and an ICAR Data Use License. Its download
redirects to an account login. The exact reuse terms and archive bytes
have not been verified. No images entered the study from that source.

## Annotated region framing diagnostic

The field comparison left open whether small visible symptoms survive
whole-image resizing. Restore the registered Munna annotation for each of
45 diseased examples from the earlier 60-photo diagnostic. Healthy photos
have no symptom boxes and remain outside this localized comparison.
Use the archive's verified per-folder numeric IDs. The separate publisher
README describes different IDs. Match by class folder and image basename.
Screen the overlay and original over eight orientations before transferring
box coordinates. Inspection of all nine condition-orientation combinations
confirmed the geometry on representative overlays. Every image cleared the
fixed alignment thresholds. No predictions informed the alignment review.

The [registered plan](../../configs/leafcheck_rice_annotated_region_v1.json)
compares original D4 scores, an equal blend with a center crop, and an equal
blend with a crop around the largest annotated region. Both crops have the
same dimensions for each photo. Each prediction can choose any of 177
labels. Map the two leaf-blast labels to the field diagnostic family after
ranking. A successful result still requires a user-framing study on a new
source. It cannot directly become an automatic upload policy.

The original view and annotated-region blend each scored 2/45 (macro-F1
0.080882). The center-crop blend scored 3/45 (0.115741). Supplying rice
offline yielded 15, 17 and 17 correct respectively. The targeted crop
improved conditional brown-spot count from 1/15 to 3/15, with zero automatic
brown-spot predictions correct under every policy. The 45-image automatic
result missed the registered +0.08 F1 requirement. Leave framing and the
crop picker as deployed. The small single-source, disease-only comparison
cannot establish whether other framing or a separate photo would help.

There were 22 rotated publisher overlays. The alignment receipt records
matching transforms for all 45 images. All original predictions replayed
before scoring any crop. [Verified result](rice_region_result.json) ·
[Source alignment](rice_region_alignment.json).

```sh
.venv/bin/python scripts/acquire_rice_region_labels.py --output runs/field_v13/rice-regions/labels-grounded
.venv/bin/python -m leafcheck.rice_region_study review --annotations runs/field_v13/rice-regions/labels-grounded --output runs/field_v13/rice-regions/alignment-grounded.jpg
.venv/bin/python -m leafcheck.rice_region_study evaluate --annotations runs/field_v13/rice-regions/labels-grounded --alignment docs/field_optimization/rice_region_alignment.json --output runs/field_v13/rice-regions/reproduction
```
