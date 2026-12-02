# Regional CNN field improvement study

The project keeps the 125 inherited crop-and-condition labels from regional release v2. The LeafCheck app uses one top guess and shows the other leading labels. The frozen `capture_quality` checkpoint uses 224-pixel inputs, a custom PyTorch CNN with 714,677 parameters, and the mean of eight orientation scores. Its SHA-256 is `63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c`.

## Data and evaluation boundaries

The starting release fingerprint is `ec982b7cd5b299e0ce4b636119cdffd66dfdddbc1eba35fd92552ccffa92b7ae`. The base training and grouped validation splits contain 60,513 and 15,497 images. Model development opens those two splits. Historical test membership and the previously evaluated maize and vineyard cohort bytes are used for duplicate screening. Their predictions and scores are outside development in this study.

The training overlay draws published originals from the raw CCMT folders. After byte, orientation-invariant decoded-pixel, and perceptual screening, it contains 101 healthy tomato, 110 tomato Septoria, and 54 healthy corn images. The sampled corn images show field backgrounds. Several sampled tomato images show close-up leaves on a plain background. Capture metadata cannot establish plant or site independence, so the whole publisher is training-only. The source labels are inherited. [CCMT paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10285554/) · [Data and license](https://data.mendeley.com/datasets/bwh3zbpkpv/1)

The local intake records the sampled and excluded photos, source URLs, reuse terms, and hashes in `overlay_audit.csv` and `intake/source_decisions.json`. The released base was kept intact. The Figshare bell pepper archive had 747 exact byte matches among the two targeted folders. The Tanzanian collection yielded a healthy-only sample from two date prefixes, with plant and site identity unresolved. The public peach archive lacks the requested rust and anthracnose labels. No new independent pepper-and-tomato field cohort was established from those sources. [Figshare source](https://figshare.com/articles/dataset/Pepper_Leaf_DataSet/29298239) · [Tanzanian source](https://zenodo.org/records/7729285) · [Peach source](https://data.mendeley.com/datasets/3pmj85snvw/1)

## Registered comparisons

The matched continuation control repeats 265 base training draws with the same class counts and the same suffix order as the training overlay. The data challenger substitutes the 265 screened photos. A third arm keeps the control’s images and replaces equal within-class loss weights with narrowly bounded weights for large, traceable `retained88` clusters. Broad publisher pools receive no group-size penalty. Each arm starts from the same incumbent weights, seed 439, AdamW recipe, 224-pixel preprocessing, batch size 128 and a five-epoch budget. Training and validation preprocessing continue to use the base training statistics. The registered selection use is eight-view scores on the exact validation members. Training logs also report single-view epoch metrics for checkpoint selection.

The release rule requires at least 31 additional correct predictions on the 15,497 clean validation photos, with macro F1 at least as high across all 125 labels. Field release requires at least five percentage points more correct and +0.02 macro F1 on the represented labels, with all 125 outputs available and a positive lower bound from a paired 95% interval resampling independent groups. The failure targets are at least 10% fewer wrong-crop and incorrect ≥0.90 guesses. Lower Brier score, no worse negative log likelihood and matching-coverage errors, at least 15% lower warm CPU p95, upload reliability and score parity are also required. The study records development diagnostics separately from independent evidence.

## Development results

All three 5-epoch jobs completed with 2,375 updates each on Apple M2 Max with MPS and PyTorch 2.15.0. Combined training time was 39.5 minutes, excluding the final eight-view checks. Every selected checkpoint reloaded. The rows below share the same 15,497 validation images, all 125 outputs, and eight orientation views.

| Model | Correct | Accuracy | Macro F1 | Wrong crop | Wrong at score ≥0.90 |
|---|---:|---:|---:|---:|---:|
| Deployed `capture_quality` | 14,290 | 92.2114% | 0.745298 | 632 | 161 |
| Matched continuation control | 14,196 | 91.6048% | 0.737592 | 668 | 171 |
| CCMT additions | 14,183 | 91.5209% | 0.735313 | 673 | 179 |
| Bounded repeat-view weighting | 14,191 | 91.5726% | 0.736122 | 672 | 173 |

Relative to the matched control, the CCMT arm changed macro F1 by −0.002279, with a 90% group-paired development interval of [−0.004408, +0.000574]. Weighting changed it by −0.001470, with an interval of [−0.002788, −0.000302]. The CCMT arm increased pepper bacterial spot → tomato Septoria from 65/224 to 70/224. All continuation arms reduced rice leaf blast → healthy from 35/196 to 30/196 and increased soybean beetle damage → caterpillar from 45/441 to 61/441. The sampled rice and soybean photos had limited visible evidence for the assigned conditions. Their source labels remain in the dataset. The counts and capture group supports are recorded in `focus_confusions.csv`.

The temperature screen fitted 1.07 on 5,091 historical development photos. On 10,406 photos from separate recorded groups, Brier score changed from 0.109862 to 0.109716, negative log likelihood from 0.286160 to 0.281712, and incorrect scores ≥0.90 from 104 to 90. Coverage-matched errors at 70%, 80%, 90% and 100% were equal or lower. Top labels and wrong-crop counts are invariant under this temperature. New field groups are needed to validate calibration in the upload domain. The deployed temperature is 1.0. An offline hard crop filter scored 95.28% with the true crop and 0% with a deliberately wrong crop. Automatic classification remains the app default.

Independent field confirmation remains blocked on eligible matched field groups. The public intake supplied no new groups suitable for the required development, calibration and confirmation roles. The group-count planning sheet reports approximate needs under several assumptions. At 25% paired disagreement, a 5-point gain needs about 380 independent one-outcome units to place its expected lower 95% bound above zero, or about 777 for 80% power under the normal approximation. Multiple views of a plant require cluster-aware planning and complete session or site grouping. The exposed historical test and field cohorts remain outside this study. This is an evidence limit for release and for further field-driven experiments.

## Inference and release decision

The existing 224-pixel checkpoint scored 12,935/15,497 (83.4678%) with 0.697362 macro F1 when scored directly at 256 pixels. This inference-only result describes the original checkpoint under an input change. A model trained at 256 pixels would be a separate intervention. Reducing the inference policy from eight views to four lowered accuracy to 92.0630% and macro F1 to 0.740259. The one- and two-view policies also lost accuracy and macro F1.

Batching all eight views at 224 pixels reduced standalone warm CPU p95 from 57.70 to 33.86 ms (41.3%) over 60 measurements per policy with training idle. Full comparison upload p95 was 239.67 ms for the original runtime and 240.69 ms for the staged batch runtime over 51 calls per policy. All regional labels and score order matched and the largest absolute score delta was 0.000000447. The sampled full-upload timings did not establish the required absence of a regression. The batched code is available as a development option and the app continues to load the frozen sequential artifact.

The study retained `capture_quality`. Each trained challenger missed the clean and failure gates, so none qualified to enter new confirmation. No independent field metric was measured. The study stopped after completing the registered comparisons and the follow-up resolution and runtime checks. The remaining limit is field evidence for the conditions that motivated the study. A stronger result on new crops or sources has not been established.

The incumbent upload verification recorded all 125 ordered scores on 16 requests, with zero maximum API-to-standalone score difference. Six concurrent replays agreed. The browser showed a rice leaf blast prediction, its alternatives and the uncalibrated score explanation, and handled valid JPEG and PNG cases and a corrupt JPEG. API fixtures include EXIF orientation, grayscale and a PNG with fully transparent pixels. A synthetic gradient received a tomato late blight top score of 0.955, demonstrating a supported-input limitation. See `demo_browser_verification.json`, `demo_preflight_api_verification.json`, `app_policy_latency.json` and `release_decision.json` in the study folder. Ten Python and six JavaScript checks passed.

## Reproduce locally

```sh
cd "/Users/jacobamey/Desktop/Brockport_Class/ML-Final-Project"
regional="$HOME/Desktop/Regional CNN"
study="$regional/model-field-improvement-v1"
.venv/bin/python -m leafcheck.regional_field_improvement "$study" "$regional/model-refinement-v1"
.venv/bin/python -m leafcheck.regional_field_summary "$study" "$regional/model-refinement-v1"
.venv/bin/python -m leafcheck.regional_resolution_screen "$study" "$regional/model-refinement-v1/final"
.venv/bin/python -m leafcheck.regional_view_screen --study "$study" --artifact "$regional/model-refinement-v1/final" --batch-latency
.venv/bin/python -m leafcheck.regional_view_screen --study "$study" --artifact "$regional/model-refinement-v1/final" --upload-latency
```

The first command reuses completed procedures and resumes a compatible `last.pt` with its optimizer, scheduler, and random state. It locks the study to a single training coordinator. Run it only after the previous owner exits. `configs`, `experiments`, `logs`, `scores`, and `state.json` store the recipe, model updates, and paired predictions. The source commit excludes checkpoint and image binaries. The 12 timing and demo images are registered development fixtures.

Launch the verified incumbent or restore it after a later app change with its explicit artifact path.

```sh
LEAFCHECK_REGIONAL_ARTIFACT="$regional/model-refinement-v1/final" \
  .venv/bin/python leafcheck-demo/backend/server.py --port 8765
```

Open [LeafCheck](http://127.0.0.1:8765), upload a JPEG or PNG, and choose **Run comparison**. `/api/status` reports the checkpoint hash and ordered class list. Timing fixtures use alternate owned servers and leave the incumbent bundle untouched. The local browser and API receipts distinguish functional replay from independent evaluation.
