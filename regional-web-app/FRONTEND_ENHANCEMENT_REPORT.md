# LeafCheck Regional frontend enhancement report

## Compact layout revision

The Home page returns to the original two-column scanner and results layout. The plant selector stays visible and crop group and condition filters are in More options. The Crop & Disease Guide remains one page, now with a clearly labeled Crop Guide section and a separate Disease Guide section. A shared plant selection keeps condition choices in sync. Acreage and garden crop lists are available in a collapsed browse section.

All 17 live Python tests and seven JavaScript tests passed. Safari passed 24 checks, including the compact scanner on desktop and at 390 pixels, independent guide sections, the disease dropdown, existing diagnostics links, live scoped inference, and persistent history. This revision changes frontend files and documentation only.

## Follow-up interface revision

The current release combines the two reference views in a single Crop & Disease Guide. Choose a plant to see its growing notes, then choose a supported condition for the matching profile. The original diagnostics deep links still open the selected plant and condition. The regional acreage and garden views are available from the Browse control.

The scanner now lets crop group, plant, and disease narrow the ranking together. This applies to both fresh and cached predictions. The model and its raw scores are the same. History preserves the selected scope for new scans and still reads existing records.

The Home welcome and side panels focus on local growers, photo quality, and crop lookup. Contact links are on About. The footer uses plain status text. Route headings keep accessible focus without a visible outline, and interactive controls retain their focus indicators.

Crop data is fetched only on the guide page, with acreage and garden data fetched only from those views. Routine status polls use the brief endpoint and pause while the page is hidden. The scan result links directly to the matching reference rather than loading the disease notes on Home.

The follow-up passed 17 Python tests using the live HTTP server, seven JavaScript unit tests, and 22 Safari checks. The Safari checks used the real server to scan the rice fixture with all three filters, confirmed the unfiltered ranking, checked the combined guide and old diagnostics links, measured Home and guide at a 390-pixel viewport, and reloaded the history view to confirm the records survived. The Desktop handoff keeps the same loopback origin for existing scan history.

The sections below record the prior release and its original handoff.

## Outcome

The standalone LeafCheck app now has Home, History, Crop Guide, Diagnostics, and Info views that share its original typography, green palette, and two-column scan layout. The existing regional checkpoint serves all predictions. Its ranking, preprocessing, and raw confidence scores were verified against the shipped inference runtime. The app is usable from the standalone folder in this checkout.

The screenshot-matching Desktop copy was the source for the frontend baseline. It lives at `~/Desktop/Regional CNN/Regional Web App` and has no Git metadata. The course repository’s local `regional` branch had existing uncommitted work. The implementation uses a separate local clone of that branch with the standalone app at `regional-web-app/`. The Desktop copy and original checkout retain their existing contents. No remote publication or merge was performed.

## Requirements and verification

**Verified** covers code, a completed runtime check, or both, depending on the evidence listed. **Partial** identifies verification or educational coverage still pending. **Conditional** covers optional items for which the implementation choice is documented.

| Request | Implementation and evidence | Status |
|---|---|---|
| Verify repository, branch, working tree, and correct app copy | The branch started at `4768a25`. The Desktop app matched the supplied guide screenshot, the annotated reference text, and the running original Safari page. The baseline was imported as `af2d099`. | Verified for checkout and baseline. The annotated image was readable as extracted text. Direct image transfer failed. |
| Preserve the regional model and existing app architecture | The review compared every bundled inference file with the baseline. Both use the same checkpoint, ordered class map, preprocessing, and frozen eight-view inference policy. Tests reproduce the rice and cucumber rankings and compare the score arrays with the standalone predictor. | Verified |
| Preserve visual identity and overall simplicity | The app keeps plain HTML, CSS, JavaScript, system fonts, the original color variables, and Home’s input/results division. UI changes use the original forms and dividers. | Desktop Safari inspection completed on the verification preview. Mobile browser widths remain unverified. |
| Navigation, active pages, direct links, and shared branding | `web/index.html` and `web/navigation.js` implement the five requested routes, with Crop Guide next to History, a clickable original leaf SVG, active link state, page titles, keyboard focus, and retained scan DOM. Safari confirmed the five links, active Home, and deep links to crop and condition. | Partially verified. The wordmark and focus handling were reviewed in code. A full keyboard and browser-back audit remains open. |
| Compact upload and clear upload states | Home displays a compact drop zone, supported-file guidance, a preview and filename, replacement, removal, progress, and error states. Safari exercised drag-and-drop, preview, removal, replacement, an invalid file and the loading state. The Python suite validates decoding and upload limits. | Verified through the rendered fixture and handler tests |
| Automatic and crop-guided behavior | The text above Check photo identifies active scope and how the optional condition is used. An incompatible comparison remains in the selection and prompts a switch to Automatic. A result that disagrees with the unrestricted crop names it and offers an explicit switch. Safari confirmed the conflict state and real guided result on the cucumber fixture. | Verified through the rendered fixture and handler tests |
| Results and confidence | The first match has a dedicated confidence row. Alternatives retain their original percentages and healthy predictions read Healthy. The rice preview rendered 43.9%. Validation metrics live on Info. | Verified through the rendered fixture and handler tests |
| Record successful scans with named fields and raw scores | `web/history.js` stores the filename, timestamp, mode, selected crop and condition, top three predicted labels and raw scores, unrestricted first result, and model version. It stores metadata only. Safari exercised successful saves and invalid-upload exclusion. Node checks verify the record schema, scores, and overlapping storage operations. | Verified for record contents and save logic |
| History search, filters, ordering, details, deletion, clear, and export | History has text search, crop, condition and mode filters, newest-first sorting, record details, record deletion, a clear confirmation dialog, and JSON export. Node checks cover search, persistence writes, deletion, and clearing. The fixed default loopback address keeps the browser storage origin stable between launcher runs. | Partially verified. The rendered test stopped before the reload, clear dialog, and export assertions. |
| Dedicated searchable Crop Guide | The guide contains all 25 supported crops with scientific names, relevant growing or regional notes, sourced links, and supported condition links. The 25 previously curated USDA acreage categories and garden records remain available in separate views. The guide searches symptoms and names and can apply a crop to the Home form. Safari exercised scientific name, symptom search, and a direct crop link. | Verified for data coverage and search. The Use crop action was checked in source. |
| Dedicated diagnostics, similar diseases, and healthy labels | `web/field-notes.json` has 64 exact crop–condition profiles and a shared Healthy reference covering 18 labels. The remaining 43 labels have crop-level sources and clinic referral. Crop and symptom filters use the active class map. Safari rendered a deep-linked early blight profile and verified its visual distinction. | Functionality verified in part. Individual profiles remain absent for 43 labels, including ambiguous training labels. |
| Cornell integration and local privacy | The app uses bundled notes and user-initiated extension links, including Cornell clinic and sample guidance. Upload and status requests use the same loopback origin. Stored history remains in the current browser profile. The server suppresses referrers for the app, and model download resolves only the single designated, SHA-256-verified checkpoint. | Verified in handler tests and source review. Some external sources were identifiable through the search index, but the web fetch service could not directly reopen every link. |
| Informational and technical content | Info documents the workflow, crop/condition scope, model type, architecture, weights, parameters, image prep, inference policy, repeated training, validation, and limits. It gives setup, troubleshooting, and compatible model update steps. The status API returns verified metadata. The Info route and model statistics rendered in Safari. | Verified for metadata and browser rendering. An internet-dependent clean package installation remains unverified. |
| Replace the footer status and handle recovery | The footer identifies local processing and browser history. Status distinguishes initialization, healthy backend, processing, limited inference, and failed connectivity. Tests cover initialization, missing model download, model runtime errors, and recovery. Safari exercised the Processing state. | Handler states and recovery verified. Actual loss and reconnection of the upgraded browser/backend pair remain unverified. |
| Commit milestones and final reconciliation | The app, model metadata, UI, history hardening, source profiles, and handoff documentation were committed on the isolated `regional` branch. The handoff bundle, if included with this report, requires the original starting commit and can be verified locally. | Verified in Git |

## Page-by-page changes

- **Home.** The upload area is smaller and retains its drag-and-drop behavior. Scope feedback describes which model scores will be displayed before submission. A mismatch callout identifies the automatic top crop and lets the user switch modes. The result can open the matching Crop Guide or Diagnostics view.
- **History.** Successful scans are stored per browser profile and loopback origin with the original scores. Records can be filtered, expanded, deleted, and exported. Clearing history requires confirmation. The UI reports storage failures without invalidating a successful classification.
- **Crop Guide.** The home-page disclosure moved to its own route. Crop details cover the model’s 25 crops, and educational views preserve the separate 14-county USDA comparison and garden examples. Scientific names and recorded symptoms are searchable. The crop guide marks which agricultural categories have a corresponding model label.
- **Diagnostics.** The local lookup is indexed by the model’s exact crop–condition label to prevent using information for a different host with the same disease name. Individual records include symptoms, context, prevention, and next steps where supported by their sources. Cornell resources can be opened explicitly from the page.
- **Info.** The technical reference and instructions are separate from the scan workflow. Verified clean validation is identified as development validation. The fixed download endpoint serves the bundle’s exact weights when the model is available.
- **Shared navigation and footer.** The brand links Home, the active route has a text-anchored visual marker, and each view has an accessible heading. The footer uses live status and a small description disclosure.

## Model evidence

| Item | Bundled regional release |
|---|---|
| Identification | `leafcheck125-regional-v1`, `capture_quality` |
| SHA-256 | `63ebd4ede4cfbff1aefe7a3a30c8ac1dd8f0d86e6a1d73b1d56feb4ac7acce6c` |
| Runtime | Custom residual CNN, 714,677 parameters, 2,938,565 bytes, PyTorch CPU inference |
| Labels | 25 crops and 125 crop–condition labels from the ordered `class_to_idx.json` |
| Input | 224 × 224 pixels with EXIF correction, RGB conversion, bilinear letterboxing, and training-split normalization |
| Scoring | Eight rotated/reflected views averaged on the probability scale, with temperature 1.0 |
| Training data and refinement | `leafcheck_upstate_master_v2`, 60,513 training images. The run continued project-trained regional weights using rotations, reflections, color augmentation, and simulated detail loss. The archive records about 15.3 minutes over six epochs and the saved checkpoint came from epoch 2. |
| Clean development validation | 14,290 of 15,497 photos correct, 92.21% accuracy, 0.7453 macro F1, 0.9202 weighted F1, 0.7712 macro precision, and 0.7403 macro recall |
| Field evidence | The refinement excluded the previously exposed historical test split. Independently labeled Western New York field accuracy remains unverified for this release. |

The runtime, class map, training config, preprocessing specification, and freeze record are in `models/regional/`. `evaluation-clean.json` contains the archived clean development summary and its membership and score digests. Its checkpoint and dataset fingerprint, validation size, validation accuracy, F1, and inference policy are checked against the active release before the extra metrics appear. The training duration comes from the matching regional refinement report. The two archived sources were `~/Desktop/LeafCheck Regional - Final Project/Evidence/Presentation model/Validation/summary.json` and `~/Desktop/Regional CNN/model-refinement-v1/REFINEMENT_REPORT.md`.

## Additional refinements

| Change | Benefit and tradeoff |
|---|---|
| Stable default loopback port | History is available after restarting the service at the same origin. Choosing a different host or port opens a separate browser storage bucket. |
| Web Locks for history changes | Supported browsers serialize writes across tabs. An individual-tab storage fallback remains available. |
| Model-independent reference catalog at startup | The verified class map is readable while the model initializes. The upload controls wait for model readiness. |
| Invalid archive and stale cache handling | Optional evaluation evidence can be omitted. Static files revalidate on reload so new frontend files arrive together. |
| Explicit source attribution and narrow download | Condition details identify their sources. The download handler only returns the pinned checkpoint after verifying its bytes. |

## Test and review record

- **Before changes.** The original bundled CNN loaded directly and reproduced Rice · Brown spot with a 43.88% score. The screenshot-matching browser baseline showed the original Home, Crop Guide disclosure, footer, and crop disagreement message.
- **Python regression suite.** Fourteen tests passed using the buffered request transport with Python 3.14.7, PyTorch 2.15.0, and Pillow 13.0.0. The suite uses the real HTTP request parser, handler, and bundled model. It checks model parity, file formats and limits, malformed inputs, raw-score preservation, cache reuse, catalog consistency, model availability, failure recovery, and checkpoint bytes.
- **JavaScript checks.** Six Node tests cover local history fields, concurrent operations, malformed and unusable saved records, tolerance of search word order, and percent formatting. JavaScript syntax checks, HTML ID and local target checks, and Git whitespace checks passed.
- **Safari desktop checks.** The rendered verification fixture used live outputs from the real Python handler with fixture transport. Safari confirmed the five navigation views, active Home, invalid-file exclusion, drag-and-drop and preview, Processing status, automatic classification and history save, photo replacement, guided disagreement, crop guide search, and deep-linked Diagnostics. The Info page rendered the verified metadata. The Safari window became unavailable before the remaining assertions and screenshot capture. The in-app browser refused the local file URL. A mobile viewport, browser download, history reload after final hardening, and live upgrade over a TCP connection still need end-to-end verification.
- **Environment limits.** This session rejected TCP binding, so the standard live suite and a direct browser run against the upgraded app were unavailable. Package installation and public link verification rely on external services. Some valid indexed Cornell, Penn State, and USDA resource pages could not be reopened by the retrieval tool.
- **Checkout replay.** The standalone folder was cloned to a fresh location for the final checks. The check imported the same installed Python environment and exercised the cloned checkpoint and source paths. Installation on a second machine remains unverified.

Cornell diagnosis, the upstate growing calendar, and the USDA New York county data are the primary references for regional guidance. The per-condition notes link to Cornell and other agricultural extension sources. [Cornell Plant Disease Diagnostic Clinic](https://plantclinic.cornell.edu/) · [Cornell upstate planting dates](https://www.vegetables.cornell.edu/crops/vegetable-planting-dates-for-upstate-new-york/) · [USDA county tables](https://www.nass.usda.gov/Publications/AgCensus/2022/Full_Report/Volume_1%2C_Chapter_2_County_Level/New_York/)

## Git handoff

| Revision | Purpose |
|---|---|
| `4768a25` | Starting tip of the original local `regional` branch |
| `af2d099` | Import the standalone Desktop app as the baseline |
| `4780899` | Add model status, checkpoint download, reference data, and handler tests |
| `c43d1d6` | Add the five views, scan behavior improvements, and navigation |
| `e30fd96` | Harden browser history, add Node tests, and expand diagnostic profiles |
| Handoff documentation and final test-runner adjustment | Record the setup and independent audit. Use `git log -1 --oneline -- regional-web-app/FRONTEND_ENHANCEMENT_REPORT.md` to identify it. |

The working tree of the isolated checkout was clean at final verification. The original branch’s modified demo files, documentation, Python scripts, and untracked data were preserved. There was no remote push.

## Readiness

The enhanced checkout has the source, small verified regional weights, dependencies list, demo images with credits, and test commands needed for a teammate to start a local evaluation. The real-model regression results and verified Info metrics support a classroom demonstration. Desktop Safari verified the main workflow using real model responses. A fresh dependency install, live TCP browser replay, the mobile layout, and additional disease profiles remain open for broader release confidence.
