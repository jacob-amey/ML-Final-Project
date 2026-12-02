# Regional CNN field improvement study

The project keeps the 125 inherited crop-and-condition labels from regional release v2. The LeafCheck app uses one top guess and shows the other leading labels. The frozen `capture_quality` checkpoint uses 224-pixel inputs, a custom PyTorch CNN with 714,677 parameters, and the mean of eight orientation scores. Its SHA-256 is `63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c`.

## Data and evaluation boundaries

The starting release fingerprint is `ec982b7cd5b299e0ce4b636119cdffd66dfdddbc1eba35fd92552ccffa92b7ae`. The base training and grouped validation splits contain 60,513 and 15,497 images. Model development opens those two splits. Historical test membership and the previously evaluated maize and vineyard cohort bytes are used for duplicate screening. Their predictions and scores are outside development in this study.

The training overlay draws published originals from the raw CCMT folders. After byte, orientation-invariant decoded-pixel, and perceptual screening, it contains 101 healthy tomato, 110 tomato Septoria, and 54 healthy corn images. The sampled corn images show field backgrounds. Several sampled tomato images show close-up leaves on a plain background. Capture metadata cannot establish plant or site independence, so the whole publisher is training-only. The source labels are inherited. [CCMT paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC10285554/) · [Data and license](https://data.mendeley.com/datasets/bwh3zbpkpv/1)

The local intake records the sampled and excluded photos, source URLs, reuse terms, and hashes in `overlay_audit.csv` and `intake/source_decisions.json`. The released base was kept intact. The Figshare bell pepper archive had 747 exact byte matches among the two targeted folders. The Tanzanian collection yielded a healthy-only sample from two date prefixes, with plant and site identity unresolved. The public peach archive lacks the requested rust and anthracnose labels. No new independent pepper-and-tomato field cohort was established from those sources. [Figshare source](https://figshare.com/articles/dataset/Pepper_Leaf_DataSet/29298239) · [Tanzanian source](https://zenodo.org/records/7729285) · [Peach source](https://data.mendeley.com/datasets/3pmj85snvw/1)

## Registered comparisons

The matched continuation control repeats 265 base training draws with the same class counts and the same suffix order as the training overlay. The data challenger substitutes the 265 screened photos. A third arm keeps the control’s images and replaces equal within-class loss weights with narrowly bounded weights for large, traceable `retained88` clusters. Broad publisher pools receive no group-size penalty. Each arm starts from the same incumbent weights, seed 439, AdamW recipe, 224-pixel preprocessing, batch size 128 and a five-epoch budget. Training and validation preprocessing continue to use the base training statistics. The registered selection use is eight-view scores on the exact validation members. Training logs also report single-view epoch metrics for checkpoint selection.

The release rule requires at least 31 additional correct predictions on the 15,497 clean validation photos, with macro F1 at least as high across all 125 labels. Field release requires at least five percentage points more correct and +0.02 macro F1 on the represented labels, with all 125 outputs available and a positive lower bound from a paired 95% interval resampling independent groups. The failure targets are at least 10% fewer wrong-crop and incorrect ≥0.90 guesses. Lower Brier score, no worse negative log likelihood and matching-coverage errors, at least 15% lower warm CPU p95, upload reliability and score parity are also required. The study records development diagnostics separately from independent evidence.

## Reproduce locally

```sh
cd "/Users/jacobamey/Desktop/Brockport_Class/ML-Final-Project"
regional="$HOME/Desktop/Regional CNN"
study="$regional/model-field-improvement-v1"
.venv/bin/python -m leafcheck.regional_field_improvement "$study" "$regional/model-refinement-v1"
.venv/bin/python -m leafcheck.regional_field_summary "$study" "$regional/model-refinement-v1"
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
