# LeafCheck Regional local demo

This 125-label custom PyTorch CNN is a Regional extension of Jacob Amey and
Demetre’s SUNY Brockport project, *Plant Health Classification and an
Interactive Application*. The current handoff is locally verifiable. CSC-427
submission scope, official rubric, teammate sign-off, and recipient access
still require confirmation. The available requirements document names
CSC 434. The team decks name CSC-427. See the repository’s
`docs/scope_reconciliation.md` for the original proposals and commitments.

## Start the extracted demo

On the tested Apple Silicon Mac, use Python 3.14.7 with the bundled dependency
lock. In the extracted **LeafCheck Regional** directory, run:

```sh
python3.14 -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements-lock.txt
./Launch\ LeafCheck.command --regional-only --port 0
```

If your extraction tool removes the executable bit, run
`chmod +x "Launch LeafCheck.command"` first. The launcher prints the browser
address. Keep the terminal open, choose a JPEG or PNG of one leaf, then click
**Run Regional CNN only**. Press Control-C in the launcher when finished.
Once dependencies are in place, photos and predictions stay on the Mac.
The app needs the packaged runtime and weights. It does not need the training
dataset, notebooks, a GPU, or any other model weights.

**Known crop for Regional CNN** defaults to **Automatic**. Selecting a crop
limits the Regional guess and alternatives to conditions for that crop. The
displayed scores keep the original full-model scale. Select **Automatic**
again when the crop is unknown. A healthy result is displayed as **Healthy**,
while the full crop-specific label remains in the exported prediction.
The app flags a weak match if every condition for the selected crop scores
below the display precision of 0.05%. It still shows the highest-ranked guess.
A separate note appears if the top automatic guess belongs to another crop.

The manifest and `models/regional_model.json` identify this delivery’s
source, checkpoint, release and inference policy. The app rejects an invalid
or mismatched weights bundle. The default port of zero in the command asks
macOS for an available port. The Regional-only mode starts one model.

## Rehearse a success and a mistake

- **Rice brown spot.** Upload `demo-fixtures/rice-brown-spot-correct.jpg`.
  Regional predicts rice brown spot with a model score of about 44%.
  Hossain et al., *Dhan-Shomadhan*, member `bsf_11.jpg`. [Original data,
  CC BY 4.0](https://data.mendeley.com/datasets/znsxdctwtt/1).
- **Healthy cucumber.** Upload `demo-fixtures/cucumber-healthy-wrong-crop.jpg`.
  Regional predicts soybean downy mildew with a model score of about 79%.
  Sultana et al., *Cucumber Disease Recognition Dataset*, member
  `Original Image/Fresh Leaf/Fresh Leaf (105).jpg`. [Original data,
  CC BY 4.0](https://data.mendeley.com/datasets/y6d3z6f8z9/1).

The filenames describe the recorded functional replays. Both original files
are unchanged and come from field development. Publisher labels supply the
reference conditions. A model score ranks supported labels. High scores can
accompany an incorrect guess or a photo outside the supported task.

## Regional methods and measured results

The retained `capture_quality` artifact uses the project’s randomly
initialized residual CNN lineage with a later project-trained continuation.
It uses 224-pixel inputs, four residual stages and 714,677 parameters.
Preprocessing uses EXIF orientation, RGB, aspect-preserving padding and
training-only channel statistics. Inference averages eight orientations,
with temperature 1.0 and 125 ordered crop–condition labels.

| Measurement | Result | Scope |
| --- | --- | --- |
| Clean validation | 14,290/15,497, 92.2114%, 0.745298 macro F1 | All 125 labels, Regional v2 |
| Wrong crop / correct crop, wrong condition | 632 / 575 errors | Same clean validation |
| Field diagnostic | 13/98, 0.245535 represented-label macro F1 | Four labels, two publishers, all 125 outputs eligible |
| Correct-crop diagnostic | 28/98 correct | Same field files, crop supplied from the reference label |
| Historical reserved test | 7,291/7,972, 0.709652 macro F1 | Original randomly initialized ancestor, separate checkpoint |

The team’s original held-out macro F1 target was 0.85. The historical
Regional ancestor fell below it. The refined weights have no new independent,
full-label test result. A two-publisher diagnostic cannot establish
Western New York field accuracy.

The batched runtime comparison kept all weights and the eight-view scoring
rule fixed. In a 19-fixture comparison with four Torch CPU threads and 95
measurements per arm, warm standalone p95 fell from 95.11 to 72.23 ms.
Regional-only HTTP p95 fell from 89.53 to 74.99 ms. All top labels matched
and the maximum ordered score difference was 4.47e-7. These measurements
describe local inference speed.

For a defense, explain why grouped splits keep known related views together,
why macro F1 highlights rare classes, and what the field diagnostic does
and does not establish. Assigned roles cover modeling and backend for Jacob
and frontend for Demetre. Verify actual individual contributions before
representing them to the course. Codex assisted with implementation,
Regional verification, performance profiling and the intake audit.

## Reproduce results and training

A demo replay uses only the extracted bundle. Recompute the saved clean
metrics using the frozen membership, class map and score arrays identified in
the research repository’s `docs/regional_wide_improvement.md`.
Those records and the research environment are separate from the runnable
demo. The earlier test is historical and is outside model development.

Exact retraining requires access to the Regional v2 image bytes or intact
local release plus their reuse terms, the frozen membership and cache,
the original run config and environment receipt, and the research
dependencies. The local deployment checkpoint is
`63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c`.
The data fingerprint is
`ec982b7cd5b299e0ce4b636119cdffd66dfdddbc1eba35fd92552ccffa92b7ae`.
Recipient access to the research data is unverified.

The original sequential runtime remains at
`~/Desktop/Regional CNN/model-refinement-v1/final` on the project Mac.
To run it with the new Regional-only source, enter the project root and run:

```sh
LEAFCHECK_REGIONAL_ARTIFACT="$HOME/Desktop/Regional CNN/model-refinement-v1/final" \
  .venv/bin/python leafcheck-demo/backend/server.py --regional-only \
  --regional-checkpoint-sha256 63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c \
  --port 0
```

Follow the Regional study protocol for any future training. The current
data preflight does not qualify a new model. Keep the exposed historical
cohorts outside fitting, selection, calibration and fresh confirmation.
