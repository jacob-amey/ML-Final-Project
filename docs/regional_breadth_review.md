# LeafCheck Regional CNN review across all 125 labels

## What the current evidence supports

The running artifact is `capture_quality`. Its checkpoint SHA-256 is `63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c`. The artifact uses 224-pixel inputs and eight-view averaging. Rejoining its saved scores to regional v2 validation reproduced 14,290/15,497 correct, 92.2114% accuracy and 0.745298 macro F1. The labeled condition was among the top three for 15,117/15,497 photos (97.55%). This is grouped development validation. The exposed historical field and test results are separate.

| Crop | Errors / validation photos | Wrong crop | Right crop, wrong condition | Mean of its label F1 scores |
|---|---:|---:|---:|---:|
| Rice | 179 / 968 | 9 | 170 | 0.7470 |
| Wheat | 146 / 988 | 52 | 94 | 0.7240 |
| Soybean | 144 / 2,515 | 60 | 84 | 0.8038 |
| Tomato | 127 / 3,375 | 50 | 77 | 0.9480 |
| Bell pepper | 90 / 561 | 89 | 1 | 0.6730 |
| Cucumber | 49 / 224 | 40 | 9 | 0.6700 |
| Zucchini | 43 / 84 | 41 | 2 | 0.5404 |

The top five crops account for 686/1,207 errors. Across all crops, 632 errors name the wrong crop and 575 name the correct crop and wrong condition. Twenty-one labels score below 0.50 F1, 17 have fewer than 20 recorded training groups, and 39 have fewer than 20 validation photos. Recorded groups range from related views to whole publisher pools. The 125-row `class_action_queue.csv` and 25-row `crop_error_budget.csv` give the denominators, per-class performance, major confusions, and change across earlier experiments. The preceding smaller photo addition raised class F1 on 27 labels and lowered it on 68. Repeat-view loss reweighting raised 27 and lowered 66. These are paired descriptive changes on the same validation set. They favor checking progress by crop, error type and class support throughout the next study.

## Work to prioritize

1. **Expand data for both high-volume and low-support errors.** Rank supported labels by total mistakes, recall with group support, and contribution to wrong-crop or confidently wrong guesses. Seek field photos for rice, wheat and soybean condition pairs, then crop-lookalike combinations such as squash, zucchini and cucumber alongside pepper and tomato. In parallel seek confirmed new specimens for the low-F1 labels. Include healthy and closely related conditions from the same capture settings. Use a versioned source manifest and class/source exposure caps so new healthy photos cannot dominate the comparison.
2. **Audit labels with publisher notes and visible evidence.** Resolve exact host, organ and condition names. Preserve `rice__blast`, `rice__leaf_blast` and `rice__neck_blast` in the fixed class map. Quarantine generic diagnoses, images with simultaneous conditions, conflicts between notes and a structured label, and ambiguous images. A photo can support symptom presence without supporting a causal diagnosis. Reuse the audit and review data by capture group.
3. **Compare controlled full-data recipes.** Match exposures by class and number when testing added field originals. A far better result on the easiest classes can hide regressions elsewhere. Assess source-separated field development, paired differences in clean accuracy and macro F1, and predeclared guardrails for high-support crops and low-support slices. With sufficient data, test distinct mechanisms such as an acquisition-group-aware sampler, a crop auxiliary loss for wrong-crop errors, or a fine-detail training recipe with a matched resize control. The 256-pixel check on a 224-trained CNN answers an inference-only question. Try 256 training only with evidence of visible detail loss and a practical speed target.
4. **Improve the upload flow independently.** The paired benchmark showed that batched views accelerate inference and barely change scores, while latency of the complete multi-model upload stayed flat. Profile upload decode, temp image encoding, per-model scoring, and result rendering separately on both phone JPEGs and small files. Test a dedicated regional-only path while preserving the comparison flow. Return a crop-and-condition guess with up to three options, explain uncertainty, and facilitate a clearer retake. Assess crop hints with correct, wrong and missing hints while keeping automatic scores as the primary measure. Test calibration disagreement, unsupported images and coverage independently of recognition.

## New local training data

Digital Green's photo release was pinned to revision `2b18be861bddeb525c83cf2d7e07eb7f649dfed9`. It provides farmer-submitted photos with expert annotations. The intake downloaded 149 photos with potentially compatible single labels and joined repeated reviews by original file. One near-repeat was excluded at the automatic screen. The visual and notes screen admitted 62 photos across 12 labels and seven crops. It held back the other 86 for annotation conflicts, simultaneous stress, inadequate visible tissue, unclear original provenance, or organ mismatch. Examples include a healthy label with a documented nutrient deficiency and an early-blight label whose notes describe another condition. The 62 photos are a single training-only publisher group. Photos from this source have no public specimen IDs. In this overlay 33/62 examples are wheat healthy or potato healthy, so it only partly addresses the class and source gaps. [Digital Green dataset and license](https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images)

The sealed `overlay.json` and `overlay.zip` leave the base regional v2 split unchanged. A controlled smoke check loaded all 62 new training rows and the same 62 class-matched base control rows through the existing overlay loader. Both trained one update in separately initialized copies of the project checkpoint on MPS, produced 125 outputs, changed weights and reloaded. This verified data incorporation and model compatibility. A full-data performance comparison is pending.

A pre-fit replay of the frozen incumbent on the already admitted training-only overlay gave 4/62 top-1 matches, 11/62 top-three matches and 48 wrong-crop guesses. This is descriptive evidence from one publisher. The photo distances, backgrounds and capture conditions differ from the typical regional validation image. The source mix and the remaining label uncertainty prevent attributing the change to any one cause. Keep the intake separate from field confirmation, even for the original checkpoint.

The Sultana cucumber archive contains separate original and augmented packages. I downloaded 16 directly from the original archive, eight each from `Fresh Leaf` and `Bacterial Wilt`. All 16 passed the initial byte, decoded-pixel and perceptual match screen against the checked inventory. The sampled original files provide no capture dates or specimen IDs. Several similar framing sequences and disease-specific framing make this a narrow, single-publisher source. The wilt photos show tissue damage, with diagnosis inherited from the publisher. Keep the sample outside fitting and release evaluation while deciding whether to register an expanded publisher-level development diagnostic. The catalog had 1,289 non-directory files versus the publisher's 1,280 original-image count, so longer intake should reconcile members and confirm membership by image hash. [Cucumber original dataset and license](https://data.mendeley.com/datasets/y6d3z6f8z9/1)

The soybean publisher describes healthy plants, bacterial blight and rust that could fill a gap in crops with many errors. Its top-level Mendeley file API returned no entries. Map and overlap-check retrievable originals using the documented acquisition files and retain broad grouping until dates or plants are verified. Tea, sorghum, healthy soybean, and crops where the current support is already strong can act as regression checks. PlantVillage derivatives and enhanced versions of a known source add capture styles with no additional independent field observations. [Soybean publisher](https://data.mendeley.com/datasets/6fhphxg297/1) · [Enhanced source study](https://www.nature.com/articles/s41597-026-08834-4)

## Where the evidence lives

The local study directory is `/Users/jacobamey/Desktop/Regional CNN/model-breadth-audit-v2`. It contains the all-class and crop tables, the overlay archive and hashes, reviewed membership, acquisition metadata, image-level overlap checks, and the training-path receipt. [Earlier model comparisons and rollback](regional_field_improvement.md)

```sh
cd "/Users/jacobamey/Desktop/Brockport_Class/ML-Final-Project"
regional="/Users/jacobamey/Desktop/Regional CNN"
study="$regional/model-breadth-audit-v2"
.venv/bin/python -m scripts.prepare_digigreen_regional acquire "$study" "$regional"
.venv/bin/python -m scripts.prepare_digigreen_regional screen "$study" "$regional"
```

The `freeze` subcommand expects an explicit `intake/digigreen/visual_review.csv` decision for each eligible original. Its output archive and manifest go in a fresh study folder. Existing release weights, class order and split membership remain the deployment anchor.
