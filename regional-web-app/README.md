# LeafCheck Regional

A standalone, local web app for LeafCheck’s 125-label Regional CNN. The Finder folder includes the complete HTML, CSS, JavaScript, Python server, inference code, and verified model weights.

## Run on this Mac

1. Open **Regional CNN → Regional Web App** on your Desktop.
2. Double-click **Launch Regional Web App.command**. The launcher reuses your existing LeafCheck Python environment when available.
3. Leave the Terminal window open. The app opens in your browser. If no tab opens, copy the local address printed in Terminal.
4. To stop it, press **Control-C** in the Terminal window.

You can also start it in Terminal.

```sh
cd "$HOME/Desktop/Regional CNN/Regional Web App"
./Launch\ Regional\ Web\ App.command
```

The launcher chooses a free local port. You can specify one with `--port 8765`. The server binds to `127.0.0.1`, and the page and inference run locally. Photos are kept in memory for prediction. The app works offline once Python dependencies are available.

## One-time setup on another Mac

Copy this entire folder, including `models/`. In Terminal, change into the copied folder and run these commands with a compatible Python. I verified the launcher and app on this Mac with Python 3.14.7, PyTorch 2.15.0, and Pillow 13.0.0.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
./Launch\ Regional\ Web\ App.command
```

The dependency install needs internet access. The fresh installation commands use the project’s pinned runtime versions. This folder’s checks reused the existing environment. If you already have compatible dependencies in a different environment, run `LEAFCHECK_PYTHON=/path/to/python ./Launch\ Regional\ Web\ App.command`.

## Use the page

1. Choose or drop a JPEG or PNG, up to 10 MB and 25 megapixels.
2. If you know the plant, select it from **Plant**. For example, selecting Apple limits the results to apple conditions. **Automatic** ranks all 125 labels.
3. Select **Check photo**. **Results** shows up to three guesses on the original score scale. A healthy result reads **Healthy**.

Open **More options** to filter the plant menu by crop group or compare a known condition with the current results. Changing the known condition updates the comparison immediately. Select **Check photo** again after changing the photo or plant.

**Crop guide** has three views. The supported-plant view reads the active checkpoint’s class catalog. Search by crop or condition, then choose **Use plant** to return to the photo form. The acreage and garden views show agricultural context and mark model coverage. **Model and evaluation** shows saved clean validation properties for the loaded artifact. See [regional research](review/regional-agriculture.md) and the [verification report](review/frontend-verification.md).

## Rehearse the presentation

- **Successful upload.** Choose `demo-fixtures/rice-brown-spot-correct.jpg`. In Automatic mode the model’s first guess is **Brown spot · Rice**, about **43.9% model score**. Hossain et al., *Dhan-Shomadhan*, original file `bsf_11.jpg`. [Original data, CC BY 4.0](https://data.mendeley.com/datasets/znsxdctwtt/1)
- **Known example of a miss.** Choose `demo-fixtures/cucumber-healthy-wrong-crop.jpg`. The source label is healthy cucumber. Automatic gives **Downy mildew · Soybean**. Select **Cucumber** under **Plant** and check the photo again. In **More options**, choose **Healthy** under **Known condition** to see where it ranks. The model still puts angular leaf spot first. Sultana et al., *Cucumber Disease Recognition Dataset*, original file `Original Image/Fresh Leaf/Fresh Leaf (105).jpg`. [Original data, CC BY 4.0](https://data.mendeley.com/datasets/y6d3z6f8z9/1)

The demonstration uses the retained `capture_quality` checkpoint and the batched eight-view, 224-pixel inference policy. The saved clean validation result was 14,290/15,497 correct (92.21%, macro F1 0.7453). Web photos in a separate diagnostic performed substantially worse. A model score ranks guesses among supported labels.

## Source and verification

| Path | Contents |
|---|---|
| `web/index.html` | Leaf photo form and results layout |
| `web/styles.css` | Responsive styling |
| `web/app.js` | Upload preview, selectors, request state and ranked results |
| `web/guide.js` and `web/crop-guide.json` | Searchable crop guide and its sourced regional records |
| `server.py` | Local file server, model integrity checks and prediction endpoint |
| `models/regional/` | Checkpoint, ordered labels, preprocessing, freeze record and complete PyTorch inference runtime |
| `tests/test_app.py` | Live local HTTP and standalone parity tests |

The server verifies the bundled inference files using the pinned Regional release manifest before loading weights with PyTorch’s weights-only loader. The bundled checkpoint SHA-256 is `63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c`.

The launcher prints the app URL. Append `/api/status` to see the exact checkpoint, ordered class catalog and recorded validation metrics. To run the automated checks from this folder, use the same Python as your launcher.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
```

On the original Mac you can replace `.venv/bin/python` with `"$HOME/Desktop/Brockport_Class/ML-Final-Project/.venv/bin/python"` to use the existing project environment.

## Integrate a future Regional release

Use a new copy of the app to test the qualified artifact. Copy together its selected `model.pt`, `artifact.json`, `freeze.json`, class map, config, preprocessing and matching `runtime/leafcheck/` files. Use the trained artifact’s manifest as the source of file hashes. Review the artifact provenance and update the two expected SHA-256 pins in `server.py`. Keep the previous release copy for rollback.

The browser rebuilds its searchable labels from the ordered `classes` in `/api/status`. Existing crop group categories are presentation aids. New plants appear in Automatic’s catalog and the supported-plant guide, and can be categorized in `web/app.js` if useful. The current display contract uses `plant__condition` labels. A future runtime must provide that contract and the documented score/ranking response. Regional crop reference mappings, exact-label Cornell links and release-specific tests should be reviewed against new class keys.

Verify the new checkpoint hash, all raw scores against the matching standalone runtime, healthy display, known-crop ranking and the two demo replays. Keep field-accuracy and calibration claims tied to separately measured results.
