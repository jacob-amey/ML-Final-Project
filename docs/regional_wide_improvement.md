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

Restricting clean validation to the same four reference labels and leaving all 125 predictions eligible, the incumbent achieved 169/232 correct and 0.789551 macro F1 across the represented labels. The two-label clean rice slice was 95/144 and the two-label clean cucumber slice was 74/88. The corresponding field rows were 11/86 and 2/12. The gap persists with reference label scope held constant. Background, framing, source annotation and class proportions still differ. See `matched_label_domain_gap.json`.

The live app reproduced a correctly labeled rice brown-spot photo, a rice sheath-blight photo guessed as rice brown spot at 99.8%, and a healthy cucumber photo guessed as soybean downy mildew at 78.6%. These original bytes were uploaded through the browser. The backend and standalone inference agreed on the top label, class order and all 125 scores, with zero maximum score difference on the three replays. The study stores `browser_field_replay.json` and the publisher IDs. The agreement places these errors in model behavior on these diagnostic photos. Their diagnoses remain inherited source evidence. A separate synthetic non-plant PNG received wheat brown rust at 82.4%. This is a supported-file behavior check outside the 125-class task.

## Registered experiments and gates

The first study uses the exact five-epoch matched continuation reference. Two new runs alter one factor each at the same seed, learning rate, resolution, augmentation, batch size and class exposures. The learning rate starts at 0.00004, and the crop auxiliary coefficient is 0.12. Each run uses 60,778 training exposures per epoch. The second study registers a three-epoch screen using seed 441, 60,605 exposures per epoch, and two matched arms. A useful signal must earn a five-epoch matched experiment and a second seed.

The exact clean gate requires 31 additional correct predictions and at least +0.003 macro F1 across all 125 labels. For crops with at least 150 validation images, the preregistered loss cap is two accuracy percentage points. Across labels with fewer than 20 validation images, the floor is no more than 0.01 mean F1 loss. Paired development intervals resample recorded groups. The independent release gates require +5 accuracy percentage points, +0.02 represented-label macro F1, and a positive lower 95% group-resampled accuracy bound on the new confirmation cohort. Failure gates require at most 568 wrong-crop and 144 wrong high-score validation predictions relative to the incumbent, as well as lower Brier score and no worse log loss or error at matched coverage. Independent confirmation and calibration require separate new cohorts before any model promotion.

The artifact and manifests live below `/Users/jacobamey/Desktop/Regional CNN`. The `model-wide-improvement-v3` directory contains the protocol, adjudicated intake, paired results, full-class and source tables, and application checks. The `model-wide-data-v3` directory holds the sealed multisource overlay and matched data-screen protocol. The base release and preserved model bundles are unchanged. Binary artifacts and downloaded originals stay in local storage.

## Five-epoch paired comparisons

All rows below use the same 15,497 validation photos and all 125 labels. The completed training runs saved five epochs and 2,375 optimizer updates each. Their selected checkpoints reloaded, and the scores below use the same eight-view inference policy.

| Model | Correct | Accuracy | Macro F1 | Wrong crop | Right crop, wrong condition | Wrong at score ≥0.90 |
|---|---:|---:|---:|---:|---:|---:|
| Deployed `capture_quality` | 14,290 | 92.2114% | 0.745298 | 632 | 575 | 161 |
| Matched continuation control | 14,196 | 91.6048% | 0.737592 | 668 | 633 | 171 |
| Frozen BatchNorm statistics | 14,234 | 91.8500% | 0.738161 | 656 | 607 | 177 |
| Crop auxiliary loss | 14,196 | 91.6048% | 0.736728 | 666 | 635 | 173 |

The selected BatchNorm checkpoint kept all 36 running buffers identical to the parent and changed all 12 normalization scale tensors. It recovered 38 clean predictions from continuation control and increased macro F1 by 0.000569. Its group-paired 90% interval versus control was [−0.006424, +0.009034]. Versus the incumbent it lost 56 correct guesses. The 95% group-paired accuracy interval was [−0.644, −0.131] percentage points. Clean class F1 improved on 32 labels and declined on 64. The three models still missed the same five zero-recall labels, with supports from two to nine.

The crop-loss arm recovered two wrong-crop errors from the matched control while adding two wrong-condition errors. It did worse than the incumbent on both error types. Crop-loss scored 16/98 on the field diagnostic, compared with 13/98 for the incumbent and 12/98 for frozen BatchNorm. Most of that gain came from more rice brown-spot matches. It made 20 high-score mistakes on those photos, compared with 12 for the incumbent. Both new arms missed the clean and reliability gates. The paired records include 6,446 clean validation groups and provide all per-class results and source-level accuracy, represented-label F1 and error counts.

A historical grouped calibration fit selected temperature 1.07. On 10,406 photos from disjoint recorded groups, Brier changed from 0.109862 to 0.109716, log loss from 0.286160 to 0.281712, and incorrect ≥0.90 guesses from 104 to 90. Coverage-matched errors were equal or lower. This diagnostic supports testing calibration on new field groups. The deployed temperature remains 1.0.

## Three-epoch matched data screen

Both arms completed 1,422 optimizer updates. The data arm incorporated all 92 eligible additions per epoch. Both selected epoch two, reloaded it successfully, and were rescored under the same eight-view policy. These rows use the same 15,497 clean validation images and all 125 outputs as the preceding table.

| Model | Correct | Accuracy | Clean macro F1 | Wrong crop | Right crop, wrong condition | Wrong at score ≥0.90 | Field diagnostic |
|---|---:|---:|---:|---:|---:|---:|---:|
| Deployed `capture_quality` | 14,290 | 92.2114% | 0.745298 | 632 | 575 | 161 | 13/98 |
| Class-matched base repeats | 14,277 | 92.1275% | 0.741233 | 631 | 589 | 166 | 14/98 |
| Reviewed multisource overlay | 14,278 | 92.1340% | 0.741445 | 630 | 589 | 167 | 14/98 |

The added data yielded one additional correct clean prediction and +0.000212 macro F1 relative to its own control. The paired 90% group interval for that F1 change was [−0.002324, +0.001316]. Both matched arms got the same numbers correct from each diagnostic publisher, with 12/86 on rice and 2/12 on cucumber. The overlay arm had 18 incorrect scores ≥0.90 on those same photos against 17 for its matched control and 12 for the incumbent. The overlay missed the registered screen threshold. Its clean Brier score was 0.113760 against the incumbent's 0.113325, and its log loss was 0.291094 against 0.290616. It preserved the crop and low-support guardrails while missing the absolute accuracy, macro F1 and confidence gates.

Three intervention hypotheses completed under this study. The paired results give no material gain for continuing these same recipes. The remaining data limit is a broader set of verified capture groups for both fitting and independent field confirmation. Those roles require separate membership and coverage beyond healthy-only additions. The release decision retains the original checkpoint with all 125 labels. The stopping decision reflects the available field data and measured trials.

## Application performance and release

The **Run Regional CNN only** button sends the original bytes to the frozen model runtime. It returns the best crop and condition, its raw score, alternatives and retake guidance. The five-model comparison remains available. An independently timed adjustment uses uncompressed temporary PNGs in the comparison route. These PNGs retain lossless oriented RGB pixels. The trade-off is larger temporary files. For the 12-megapixel timing fixtures, they occupied about 36 MB and were removed at the end of each comparison.

| Paired check | Reference p95 | Candidate p95 | Decision |
|---|---:|---:|---|
| Full five-model upload, legacy app versus optimized staging | 1,050.17 ms | 835.71 ms | 20.4% faster. Kept the new staging. |
| Current five-model upload versus opt-in Regional-only upload | 839.57 ms | 77.79 ms | Both modes verified. Each processes the scope shown in the app. |
| Standalone CPU inference, sequential versus batched eight-view scoring | 52.49 ms | 31.79 ms | 39.4% faster in the standalone experiment. Live bundle keeps its original scoring runtime. |

The paired HTTP benchmarks each made 76 timed requests per mode over 19 fixtures on the same Mac after warmup, with training idle. The set includes four 12-megapixel derivatives of registered development originals for timing. Legacy and optimized comparison returned identical Regional scores and matching top labels and class order for every model. Both optimized upload modes returned the same 125 ordered Regional scores as standalone inference with zero observed maximum difference. The standalone batch experiment used four CPU threads and 60 calls per policy. Its maximum score difference was 4.47 × 10⁻⁷, inside the 10⁻⁵ tolerance.

The browser checked real field file selection and result display, comparison and Regional-only views, EXIF JPEG, grayscale and transparent PNG, repeated uploads, and rejection of a corrupt JPEG. A separate API replay verified MPO frame zero with zero score difference in both modes. The pipeline suite passed 11 tests, the live existing model/API suite passed 11 tests and the browser-state unit suite passed seven tests. The live suite emitted Core ML pipe cleanup warnings in its intentional missing-model check. The final app revision was `c189ce4cacb7575e` with five models ready and the original Regional checkpoint verified.

The release decisions are recorded in `model-wide-improvement-v3/release_decision.json`. Clean accuracy and macro F1 did not reach the improvement gate. Wrong-crop and high-score failure reductions and score reliability missed their goals. Independent confirmation is pending eligible disjoint field groups. The software speed and parity checks passed. The Regional checkpoint, class mapping, temperature and preprocessing used by the live app match the existing release.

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

To reproduce the diagnostic and check both live upload routes, leave the server running and use the matching originals and model package. The upload verification includes four phone-size timing fixtures derived from development originals.

```sh
.venv/bin/python -m scripts.score_regional_field_development \
  "$study/intake/field_development" "$regional/model-refinement-v1/final" incumbent "$study/field_scores"

.venv/bin/python -m leafcheck.inference --artifact "$regional/model-refinement-v1/final" \
  "$study/field_upload_fixtures/rice-brown-spot-correct.jpg"

.venv/bin/python -m scripts.verify_regional_upload_modes \
  --url http://127.0.0.1:8765 --artifact "$regional/model-refinement-v1/final" \
  --fixtures "$regional/model-field-improvement-v1/demo_manifest.json" --output "$study"

.venv/bin/python -m unittest tests.test_regional_optimization tests.test_regional_pipeline
LEAFCHECK_TEST_URL=http://127.0.0.1:8765 .venv/bin/python leafcheck-demo/tests/test_final_model.py
node --test leafcheck-demo/tests/test_upload_state.mjs
```
