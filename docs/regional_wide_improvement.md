# LeafCheck Regional CNN development across all 125 labels

The verified application reference is the custom PyTorch `capture_quality` checkpoint. It has 714,677 parameters, takes 224 × 224 RGB inputs, and averages eight fixed orientation views. Its SHA-256 is `63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c`. Training-only normalization, class order, input preprocessing, and released dataset fingerprint `ec982b7cd5b299e0ce4b636119cdffd66dfdddbc1eba35fd92552ccffa92b7ae` are pinned. Development uses 60,513 base training photos and the same 15,497 validation photos for every model. Historical test and previously scored maize and vineyard cohort bytes remain available for overlap screening. Their scores are outside development.

The [125-label action queue and crop audit](regional_breadth_review.md) anchor acquisition priorities. The five crops contributing the most validation errors are rice, wheat, soybean, tomato, and bell pepper. The incumbent made 632 wrong-crop predictions and 575 wrong-condition predictions within the correct crop. The gap between these counts motivated testing a crop-level auxiliary term while retaining the same 125 ordered outputs. Repeated regressions after continuation motivated a separate run preserving BatchNorm running means and variances while learning affine weights and keeping dropout active. The [earlier data and weighting study](regional_field_improvement.md) records the reference and prior failed treatments.

## Data, review, and roles

| Collection | Admitted | Role | Limitation |
|---|---:|---|---|
| [Digital Green](https://huggingface.co/datasets/DigiGreen/Crop_Disease_Images) | 62 | Training overlay | One publisher group, with most rows in healthy potato and wheat |
| [Bhosale and Ugale](https://data.mendeley.com/datasets/bsr2vzhrzr/2) | 22 of 132 sampled | Training overlay | One publisher group, visually repeated leaves and no verified specimen IDs |
| [University of Makeni](https://zenodo.org/records/17175416) | 8 of 32 sampled | Training overlay | One publisher group, controlled rice photos, original MPO frame zero |
| [Dhan-Shomadhan](https://data.mendeley.com/datasets/znsxdctwtt/1) | 86 | Field development | Brown spot and sheath blight, one publisher group across five recorded capture days |
| [Sultana cucumber originals](https://data.mendeley.com/datasets/y6d3z6f8z9/1) | 12 | Field development | Healthy and bacterial wilt, one publisher group, unknown specimen IDs |

Public sources admitted here use CC BY 4.0. The versioned manifests store the source and original label, mapped label, content hashes, capture evidence, group and disposition. The new training overlay contains 92 photos across 17 labels and nine crops, including 30 newly admitted originals. The crop counts are potato 23, wheat 17, rice 13, soybean 12, grape 10, pumpkin 8, corn 4, tomato 3, and onion 2. The full 125-label training split remains intact. The 92 photos provide a bounded intervention, with three publisher groups and small per-class additions. The matched control repeats 92 base photos in precisely the same class slots and schedule.

Bhosale and Ugale's README describes expert labels. The image review kept representative grape black rot, healthy grape, soybean frogeye leaf spot and healthy soybean views. It held back repeated leaves, ambiguous disease appearances and feeding damage without sufficient visible evidence for the assigned insect. Makeni's brown-spot and healthy photos tended to use different backgrounds. The overlay keeps the small subset with comparable light backgrounds and grouping remains publisher-level. Both public training sources were checked against protected memberships and retained field-development photos using file bytes, orientation-invariant decoded pixels and perceptual hashes. The overlay builder also checks overlap between admitted publishers. Captures can still share collection conditions and the visual review does not independently confirm pathology.

New collections found additional limitations. The Long wheat archive already has a project training manifest. The ETH Zürich wheat series is CC BY 4.0 with traceable leaves and plots, but every leaf has artificial alignment marks and the measurements came from one site. It is better suited for a separately scoped detail study. The Omarov cucumber collection's affected labels are visible color and damage, with no pathogen diagnoses. I downloaded and verified 15 visually healthy originals from the public catalog. After a fresh overlap and visual review, seven are eligible for a future training-only overlay as a single publisher group. The three-epoch protocol was already sealed, and these seven are outside both current arms. The peach PDID paper describes the desired anthracnose photos without an attached raw archive. The separate peach-rust study makes the data available by request. Neither collection entered this study. [Long et al. wheat data](https://zenodo.org/records/7573133) · [ETH dataset](https://doi.org/10.3929/ethz-b-000739194) · [Omarov et al. data and methods](https://doi.org/10.3389/fpls.2026.1962647) · [PDID availability](https://pmc.ncbi.nlm.nih.gov/articles/PMC9174939/#sec15) · [Peach rust availability](https://www.mdpi.com/2077-0472/14/6/797)

The 98-photo diagnostic membership was hashed before scoring. All 125 outputs were eligible. The incumbent predicted 13/98 correctly with 0.245535 macro F1 across the four represented labels. It scored 11/86 on Dhan-Shomadhan and 2/12 on Sultana. It chose the wrong crop 36 times and the right crop with the wrong condition 49 times. On this sample, cucumber healthy was 0/8 and rice sheath blight was 7/53. These are source-specific results on inherited annotations, with 98 photos and two publisher groups. The study has zero eligible independent calibration groups and zero independent confirmation groups. Under 25% paired disagreement, the proposed 5-point accuracy improvement would need roughly 380 independent one-outcome units for the expected lower 95% bound to clear zero, or roughly 777 for 80% power under a normal approximation. A collection with clustered photos needs its own design and power estimate.

The live app reproduced a correctly labeled rice brown-spot photo, a rice sheath-blight photo guessed as rice brown spot at 99.8%, and a healthy cucumber photo guessed as soybean downy mildew at 78.6%. These original bytes were uploaded through the browser. The backend and standalone inference agreed on the top label, class order and all 125 scores, with zero maximum score difference on the three replays. The study stores `browser_field_replay.json` and the publisher IDs. The agreement places these errors in model behavior on these diagnostic photos. Their diagnoses remain inherited source evidence.

## Registered experiments and gates

The first study uses the exact five-epoch matched continuation reference. Two new runs alter one factor each at the same seed, learning rate, resolution, augmentation, batch size and class exposures. The learning rate starts at 0.00004, and the crop auxiliary coefficient is 0.12. Each run uses 60,778 training exposures per epoch. The second study registers a three-epoch screen using seed 441, 60,605 exposures per epoch, and two matched arms. A useful signal must earn a five-epoch matched experiment and a second seed.

The exact clean gate requires 31 additional correct predictions and at least +0.003 macro F1 across all 125 labels. For crops with at least 150 validation images, the preregistered loss cap is two accuracy percentage points. Across labels with fewer than 20 validation images, the floor is no more than 0.01 mean F1 loss. Paired development intervals resample recorded groups. The independent release gates require +5 accuracy percentage points, +0.02 represented-label macro F1, and a positive lower 95% group-resampled accuracy bound on the new confirmation cohort. Failure gates require at most 568 wrong-crop and 144 wrong high-score validation predictions relative to the incumbent, as well as lower Brier score and no worse log loss or error at matched coverage. Independent confirmation and calibration require separate new cohorts before any model promotion.

The artifact and manifests live below `/Users/jacobamey/Desktop/Regional CNN`. The `model-wide-improvement-v3` directory contains the protocol, adjudicated intake, paired results, full-class and source tables, and application checks. The `model-wide-data-v3` directory holds the sealed multisource overlay and matched data-screen protocol. The base release and preserved model bundles are unchanged. Binary artifacts and downloaded originals stay in local storage.

## Reproduce or resume

Run from the project root after verifying that the existing trainer has exited. Each study holds an exclusive lock within its own directory. Use one accelerator trainer across studies. The runner restores the optimizer, scheduler and random state from a compatible `last.pt`. It can pause safely on low battery and wait for a recharge.

```sh
cd "/Users/jacobamey/Desktop/Brockport_Class/ML-Final-Project"
regional="$HOME/Desktop/Regional CNN"
study="$regional/model-wide-improvement-v3"
data_study="$regional/model-wide-data-v3"

caffeinate -i .venv/bin/python -m leafcheck.regional_field_improvement "$study" "$regional/model-refinement-v1"
.venv/bin/python -m leafcheck.regional_field_summary "$study" "$regional/model-refinement-v1"

caffeinate -i .venv/bin/python -m leafcheck.regional_field_improvement "$data_study" "$regional/model-refinement-v1"
.venv/bin/python -m leafcheck.regional_field_summary "$data_study" "$regional/model-refinement-v1"

LEAFCHECK_REGIONAL_ARTIFACT="$regional/model-refinement-v1/final" \
  .venv/bin/python leafcheck-demo/backend/server.py --port 8765
```

Open [LeafCheck](http://127.0.0.1:8765). Choose **Run Regional CNN only** for a quicker guess and alternatives, or **Run comparison** for all five models. The earlier comparison path is still available and uses the same Regional model. An explicit `LEAFCHECK_REGIONAL_ARTIFACT` path restores the incumbent after an experimental override. A top model score describes the ranking across supported classes. The application shows the best guess even when it suggests a retake.
