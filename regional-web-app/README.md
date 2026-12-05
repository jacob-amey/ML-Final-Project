# LeafCheck Regional

LeafCheck is a local plant-health classifier built for a SUNY Brockport machine learning project. This standalone app bundles the frozen Western New York regional checkpoint, a Python server, and a browser interface. The model ranks 125 crop–condition labels across 25 crops.

## Start the app

From this folder, use Python 3.14 and install the pinned runtime dependencies. The available development environment used Python 3.14.7, PyTorch 2.15.0, and Pillow 13.0.0.

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements-lock.txt
.venv/bin/python -B server.py
```

Open the loopback URL printed by the server. The default is `http://127.0.0.1:8765`. On macOS, you can also double-click **Launch Regional Web App.command** after installing the dependencies. Use Control-C in the launcher terminal to stop the app. Installation requires access to the pinned Python packages. Inference and the built-in reference pages work offline after setup.

Use the same browser profile, host, and port to keep access to your scan history. If port 8765 is occupied, start with `--port 8766` and keep using that port. `--port 0` selects a temporary port for testing. Browser storage can be cleared in **History**. The app sends uploaded image bytes to its own loopback server. The server handles images in memory, and History stores filenames, selections, and ranked results in the browser. Downloading a JSON export explicitly saves those records to a file.

## Check a leaf

1. Choose or drop one JPEG or PNG up to 10 MB and 25 megapixels.
2. Leave the crop on **Automatic** to rank all supported labels. Select a crop to show only that crop's conditions with their original scores.
3. Use **More options** to narrow the crop picker or compare a known condition. The condition is a comparison and does not change the model scores.
4. Select **Check photo**. The first result and its confidence appear together in the results panel. A confidence score can be high for an unfamiliar photo. Use **Diagnostics** to compare symptoms and find Extension resources.
5. Successful scans appear in **History**, including the selections used at submission time. **Crop Guide** includes the model's supported crops, USDA acreage for the app's 14-county region, and separate examples for gardens and farm markets.

### Demonstration fixtures

- Use `demo-fixtures/rice-brown-spot-correct.jpg` in Automatic mode. Expect **Brown spot · Rice**, about **43.9% model confidence**. Image from Hossain et al., *Dhan-Shomadhan*, original file `bsf_11.jpg`, licensed CC BY 4.0. [Original dataset](https://data.mendeley.com/datasets/znsxdctwtt/1)
- Use `demo-fixtures/cucumber-healthy-wrong-crop.jpg` to show a model limitation. The source label is healthy cucumber. Automatic ranks **Downy mildew · Soybean** first. Guiding it to Cucumber ranks **Angular leaf spot** first. Select **Healthy** under More options to see where it ranks. Image from Sultana et al., *Cucumber Disease Recognition Dataset*, original file `Original Image/Fresh Leaf/Fresh Leaf (105).jpg`, licensed CC BY 4.0. [Original dataset](https://data.mendeley.com/datasets/y6d3z6f8z9/1)

## Model and verification

| File or folder | Contents |
|---|---|
| `web/index.html`, `web/styles.css` | Five views, shared navigation, and responsive styles |
| `web/app.js`, `web/history.js` | Scan workflow, mode feedback, live status, and browser history |
| `web/guide.js`, `web/crop-guide.json`, `web/field-notes.json` | Local crop records, condition references, and extension sources |
| `web/info.js` | Verified model specifications and validation results |
| `server.py` | Loopback HTTP server, input checks, regional inference, and verified checkpoint download |
| `models/regional/` | Weights, class map, preprocessing, freeze record, and runtime |
| `tests/` | HTTP handler, inference, and JavaScript history checks |

Run the checks from this folder. The Python suite uses the real checkpoint and binds an ephemeral loopback port. Where TCP loopback is unavailable, the second Python command exercises the same request handler using buffered HTTP requests.

```sh
.venv/bin/python -B -m unittest discover -s tests -v
LEAFCHECK_TEST_TRANSPORT=memory .venv/bin/python -B -m unittest discover -s tests -v
node --test tests/test_history.mjs
```

Use **Info** to download the existing verified checkpoint. To integrate a later regional model, test it in a separate app copy. Keep together the checkpoint, matching runtime, ordered class map, configuration, preprocessing, and freeze files. Update the two SHA-256 pins in `server.py` from the verified artifact after reviewing its provenance. Review the reference data against the new class map. Supply matching development-validation evidence or remove the old optional summary, then rerun the test suite and replay both demo fixtures.

[Frontend enhancement report](FRONTEND_ENHANCEMENT_REPORT.md)
