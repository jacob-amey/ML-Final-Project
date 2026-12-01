# Regional CNN optimization and local demo

The study starts from the saved 125-label `capture_quality` checkpoint. Its original residual CNN was trained from random initialization. The regional release has 60,513 training, 15,497 validation, and 7,972 historical test images. Release fingerprint `ec982b7cd5b299e0ce4b636119cdffd66dfdddbc1eba35fd92552ccffa92b7ae` identifies the grouped membership and class order. The existing training cache supplies 224-pixel images and training-only normalization. Development opens the training and validation splits. The historical test and the previously evaluated maize field cohort are outside this study.

The course build guide’s data, model, and evaluation sections call for a reproducible split, an implemented CNN, and a locked comparison. This study uses the existing project layers and project-trained starting weights. No external model weights enter the experiment.

## Start or resume

Use the project Python environment. The regional files live alongside the earlier study on the Desktop.

```sh
project="$HOME/Desktop/Brockport_Class/ML-Final-Project"
regional="$HOME/Desktop/Regional CNN"
study="$regional/model-optimization-v1"
previous="$regional/model-refinement-v1"
cd "$project"
caffeinate -is .venv/bin/python -m leafcheck.regional_optimize \
  --root "$study" --previous "$previous" --hours 8 --max-trials 6
```

`--hours` and `--max-trials` limit one session. The coordinator takes an exclusive lock and treats a saved in-progress run as resumable. A later session resumes using the same command and skips completed trials. Use `--wait-for-owner` only when deliberately scheduling a follow-up behind an existing owner. The scheduler reserves time for verification, pauses at a saved update if the battery falls below 18 percent, and can resume after it recharges to 30 percent on AC power. It also checks free disk space. A direct termination signal to the coordinator stops its owned trainer at a checkpoint boundary. Avoid starting a second trainer manually in the same study.

`protocol.json` binds the incumbent, inference policy, promotion thresholds, and release. `configs/` records the exact training recipes. An individual interrupted trainer can resume with `.venv/bin/python -m leafcheck.train --run "$study/experiments/<trial>" --resume` after stopping the coordinator. To review progress, open `state.json`, `experiments.csv`, `OPTIMIZATION_REPORT.md`, `weaknesses.json`, and `logs/coordinator.log` in the study folder. Each completed candidate has raw scores, per-class summaries, source support, confusion pairs, and timing evidence. The best and last checkpoints serve different roles.

## Selection and confirmation

The first pair tests 0.015 label smoothing against the same weighted cross-entropy continuation without smoothing. The parent, data, seed, augmentation, optimizer, and epoch budget match. This targets the incumbent’s high-score errors. Next, the scheduler ranks a capture-degradation change and reduced class weighting from the validation weaknesses. Capture stress results come from the same deterministic validation photos under dimming, detail loss, and framing changes. The promotion rule requires a material gain, bounded trade-offs, a positive group-paired interval, and a matched repeat with a different training seed before changing the incumbent. Score calibration is assessed on a distinct set of validation groups. [Label smoothing paper](https://proceedings.neurips.cc/paper_files/paper/2019/file/f1748d6b0fd9d439f71450117eba2725-Paper.pdf)

The Portuguese vineyard cohort was registered without inspecting predictions. Its download, label mapping, overlap screening, and capture-date proxies are in `field/`. Three compatible grape labels have 24 photos each. Powdery mildew and erineum mite provide 24 additional unsupported-condition probes. All 125 outputs stay eligible. Agronomic ground truth comes from the publisher’s visual labels. One region and incomplete specimen IDs limit generalization. Run the following once development selection closes to freeze the chosen identity, score the new holdout, and replay the upload suite. The command reuses the matching saved field receipt on subsequent verification. [Dataset record](https://zenodo.org/records/17343474)

```sh
.venv/bin/python -m leafcheck.regional_release_check \
  --root "$study" --previous "$previous" --port 8776
```

`--app-only` checks the existing champion without opening field photos or freezing selection. It writes `DEMO_PREFLIGHT.md` and `demo_preflight_api_verification.json`. Match any browser receipt with the applicable API receipt by checkpoint and app revision. The registered validation demo fixtures exercise normal uploads, format conversions, and visible failure cases. The HTTP suite also checks parallel uploads, invalid file handling, and probability parity. Supported and unsupported field results belong to `field_results.json` after the final freeze.

## Launch a verified version

The last verified pre-study version remains available in `model-refinement-v1/final`. Once `delivery_freeze.json` exists and the new app receipt identifies its artifact, use that verified artifact directory in the environment variable below.

```sh
LEAFCHECK_REGIONAL_ARTIFACT="$previous/final" \
  .venv/bin/python leafcheck-demo/backend/server.py --port 8777
```

Open [LeafCheck](http://127.0.0.1:8777). The Regional Custom CNN card displays the recipe and the checkpoint prefix in Model Details. Its guesses cover 125 inherited labels. The model can give high scores to unsupported inputs, including unknown conditions on familiar crops. For single-image inference use `.venv/bin/python -m leafcheck.inference --artifact "$previous/final" /absolute/path/to/photo.jpg`.

## Completed regional optimization round

Four five-epoch continuations finished in 51.6 measured training minutes. The declared validation rule retained `capture_quality`, checkpoint `63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c`. The selection was frozen before the new vineyard confirmation opened.

| Recipe | Clean validation macro F1 | Simulated-capture macro F1 |
|---|---:|---:|
| Retained capture-quality checkpoint | 0.745298 | 0.471050 |
| Matched continuation control | 0.737954 | 0.475637 |
| Label smoothing | 0.737073 | 0.463381 |
| Wider capture degradation | 0.732678 | 0.472265 |
| Milder class weighting | 0.734928 | 0.472918 |

The retained model correctly classified 3 of 72 supported vineyard photos, with macro F1 0.060606 over the three represented labels. The original regional checkpoint scored 7 of 72 and macro F1 0.119658. The retained model named the wrong crop in 56 of 72 photos. Two of the 24 unsupported-condition photos received scores at or above 0.90. This one-region result documents an important generalization limit. The local demo matched every standalone score across 21 upload cases, including five independently chosen vineyard photos. A vineyard Esca photo was visibly misclassified as bean rust in the browser, in agreement with the standalone and HTTP outputs. The finished study folder contains the freeze, the raw predictions, and the browser and application receipts.
