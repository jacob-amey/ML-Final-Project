# LeafCheck model integration contract

The browser sends photos to the local Python server, which runs the final
CNN on CPU and returns JSON. The model, its class mapping and image
preparation are bundled with the app. Apple Create ML uses the Mac toolchain.

## Artifact and loading

The selected release in `artifacts/leafcheck177-v1/` uses the 224-pixel residual
CNN from seed 434, checkpoint epoch 53. The app's installer validates the files
and creates `leafcheck-demo/models/final_model.json`. That explicit reference
identifies a checkpoint-hash-named directory; final-model loading never chooses
the newest run automatically. Final evaluation files accompany the exact weights.

The bundle contains weights, architecture/runtime code, model configuration,
class mapping, preprocessing, prediction policy, package versions, dataset fingerprints,
saved evaluation and example images. Training notebooks and the full dataset
are not needed for the packaged application. Large binaries remain outside Git.

## Input

The Python interface accepts a local image path. The current website accepts
JPEG, JPEG-compatible MPO and PNG content, with limits of 10 MiB
(10,485,760 bytes) and 25,000,000 pixels. MPO containers use frame zero.
One image produces one label from the inherited crop and condition list.

Image preparation must match the bundle's `preprocessing.json` exactly:

1. Select frame zero and correct EXIF orientation.
2. Convert to three RGB channels.
3. Preserve aspect ratio with Pillow bilinear resizing and center gray padding
   `(128,128,128)` to the saved square resolution.
4. Represent pixels as float32 NCHW, divide by 255 once, then subtract the saved
   RGB mean and divide by saved RGB standard deviation. Statistics use training
   images only.

Use the runtime's `Predictor` for the shared resizing, scaling and standardization.
The upload handler first converts the source to an orientation-corrected RGB
PNG. Its lossless compression level preserves all pixels. The file chooser
disables comparison and export while opening a replacement photo.

The frozen scoring policy applies the CNN to eight orientations of the
prepared tensor, covering four right-angle rotations and their reflections.
It averages the 177 softmax scores across views and chooses the class with the
largest mean score. The transformations are deterministic and the same in the
held-out evaluator, standalone predictor and website.

## Output

The independent Python `Predictor.predict(path)` interface returns:

| Field | Meaning |
| --- | --- |
| `label` | Top class name from the saved 177-entry mapping |
| `score` | That class's score after the frozen prediction policy, from 0 to 1 |
| `class_scores` | All 177 class names and scores, in saved class order; scores sum to one |
| `elapsed_ms` | This adapter's image preparation, network and output time |
| `model_version` | `leafcheck177-v1`; identify the exact weights with the artifact SHA-256 |
| `score_interpretation` | Explicit statement that scores are uncalibrated model outputs |

`GET /api/status` returns the app revision, model readiness and exact
checkpoint hash. `POST /api/predict` accepts the image bytes as its request
body, with `Content-Type: image/jpeg` or `image/png`. Results are grouped
under `models.final177`, `models.cnn`, `models.starter300` and
`models.createml`. Individual model errors appear on the corresponding
card. Upload validation returns HTTP 400 for unreadable files, 413 for an
oversized upload and 415 for an unsupported format.

Automatic mode uses all 177 labels. The explicit `?crop=potato` setting
uses three inherited potato conditions when the user knows the crop.
The website's `decision` field controls whether it displays a suggestion
or an uncertain result. The underlying scores are still uncalibrated.

Use the predictor's returned class order and scores directly. Display the
uncalibrated scores as relative rankings over all supported classes. An
unfamiliar disease, non-plant input or photo of multiple plants can still get
a high score on a supported label.

## Shared responsibilities and agreement points

The model/data role supplies the artifact, mapping, preprocessing contract,
supported-label list, version, evidence, limitations and integration samples.
The application role handles selection/upload, request lifecycle and display.
Both should agree on supported file types, limits, raw label names versus display
names, uncertainty text, model-version display and the response/error schema.
Actual assisted work is recorded separately in `docs/contributions.md`.

The app displays saved final-model, Compact177 full-data reference and rule
scores for their shared 177-class test set, and separately labels the supplementary three-class PlantDoc check.
Earlier pilots have different label spaces and splits. Create ML's old training
and validation images overlap the new test, so its score is not a fair held-out
comparison on that set.

## Verification and performance

Use `artifacts/LeafCheck-camera-ready-demo-v2.zip` for the latest local
demonstration. Extract `LeafCheck/`, follow the packaged Python and Swift
setup, and run `./Launch\ LeafCheck.command --port 0`. Open the local URL
printed by the launcher. The original combined submission contains its
own earlier standalone archive.

Integration checks compare all 177 API scores with standalone inference within
1e-5 absolute tolerance, verify saved example outputs, and cover RGB JPEG, EXIF,
grayscale/RGBA PNG, real MPO, invalid uploads and missing models. A fresh process
must start from packaged source and models without training files. A browser
rehearsal must upload a real image, display predictions and demonstrate a mistake.

Model size, loading time and warm batch-one CPU latency are measured separately
from training throughput. Full-request timing includes the other models and
upload handling and must not be presented as this CNN's forward-only speed.
See the finished artifact's `latency.json` and final verification evidence.
Compression/quantization are future options only if a measured bottleneck
justifies them and exported predictions/evaluation are checked again.

[Latest archive identity](field_optimization/upload_selection_archive.json) ·
[Upload and app-only verification](field_optimization/upload_selection_verification.json) ·
[Native tomato upload replay](field_optimization/tomato_native_upload_replay.json).
