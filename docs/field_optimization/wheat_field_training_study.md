# Matched wheat field training study

The deployed model found stripe rust in 8 of 25 source-held wheat scenes
and named a different crop on 12. Its original validation set contains
289 yellow-rust photos, and the corresponding training class has 1,011
files. Test whether a different source of photographs helps beyond giving
the same labels more weight during training. [Wheat intake and baseline](wheat_source_intake.md).

## Registered design

Download the three task-compatible classes from the Long release. All 489
files passed the content, label and overlap screen. The source contributes
239 yellow-rust, 128 brown-rust and 122 healthy images. Raw SHA-256, decoded
hashes and the existing Hamming-distance-4 overlap screen found no matches
in the protected data or between the admitted candidates. These methods
can miss repeat views. The release lacks reliable specimen and capture
groups, so the source stays entirely in the experimental training split.
The published metadata and chosen labels remain traceable. [Release seal](long_wheat_release.json).

Each 160-pixel scratch arm uses all 59,008 master training photos and 489
additional exposures. The control draws photos of the same labels from
master training. The intervention substitutes the screened Long photos.
The suffix label order, original image pixels, seed 434, 12-epoch budget,
class weights and master-train normalization match. Both models use the
same custom residual CNN and all 177 outputs. A mixed-batch smoke check
verified that the original pixels and all target IDs match, with different
pixels in the added slots. Epoch selection uses master validation macro F1.
The selected epochs are then compared with eight-view probability averaging.

Score the 25 NUST positive-mask development scenes with all 177 labels
eligible, keeping source and capture-date distinctions. The screen requires
at least four additional stripe-rust top ranks over the matched control
and three over the deployed model. The number of wrong crops may not rise
against the control. Neither of the two dates with at least ten examples
may lose more than one stripe-rust hit. The master macro-F1 and accuracy
may each decline by at most 0.005, and master wheat macro-F1 by at most 0.010.
The earlier two-source rice development check allows a decline of at most
0.025 in mean source macro-F1 as a check on cross-crop regressions.

Passing every guard earns replication under a second matched seed. The
diagnostic has positive stripe-rust masks only, with no field-specific check
of brown-rust precision or healthy-wheat reliability. It supports a decision
about another experiment. A model proposed for deployment would need fresh
independent evidence. The frozen CSC-427 result and the publisher test
photos stay outside this development comparison.

[Protocol and gates](../../configs/leafcheck_wheat_field_study_v1.json) ·
[Training membership](../../data/manifests/leafcheck_wheat_field_training_v1.json).

```sh
.venv/bin/python scripts/prepare_long_wheat_training.py fetch
.venv/bin/python scripts/prepare_long_wheat_training.py build
.venv/bin/python scripts/prepare_wheat_field_study.py
.venv/bin/python scripts/run_wheat_field_study.py --run runs/field_v14/wheat-study
```

The setup command generates the pinned configuration and training archive.
Use it once in a new reproduction checkout. If registered configuration
files are already present, the builder can verify them when restoring the
training archive. The run command uses one writer, reloads completed work,
and resumes incomplete training from the saved optimizer and random states.

## Verified result and decision

Both arms completed 12 epochs and 5,580 optimizer updates on the Mac's MPS
device. The control took 19.99 minutes and the Long addition took 19.62
minutes. Both retained epoch 12 and passed checkpoint reload. The table uses
the same eight-view scoring policy in all rows. The deployed reference had
the longer course training schedule and 224-pixel inputs.

| Model | Master validation macro-F1 | Master correct / 16,836 | Master wheat macro-F1 | NUST stripe rust first / 25 | NUST wrong crop / 25 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Deployed course reference | 0.649221 | 15,111 | — | 8 | 12 |
| Same-label repeat control | 0.481938 | 13,688 | 0.529131 | 6 | 16 |
| Long field addition | 0.499599 | 13,839 | 0.511300 | 8 | 13 |

Master accuracy gained 0.90 percentage points and cross-entropy fell from
0.67129 to 0.62999 with the new photos. The wheat mean fell by 0.01783.
Healthy wheat F1 changed from 0.9064 to 0.8786 and brown rust from 0.8000 to
0.7830. The smallest-support wheat labels contributed some of the largest
changes. Bacterial leaf streak fell from 0.0909 to zero on 21 validation
images. Head scab gained 0.0652 on 56 images and stem rust gained 0.0643 on
28 images. Per-class outcomes remain noisy for rare labels.

The aggregate gain came from the 167 labels outside wheat, whose mean F1
rose by 0.01979. Across all classes, the 71 with fewer than 20 validation
images rose by 0.02605 on average. The 106 labels with greater support
rose by 0.01204. A single seed gives limited evidence about how much of
this difference will replicate.

Three stripe-rust scenes changed from incorrect to correct and one changed
from correct to incorrect relative to the matched control. The two net
gains came from one capture day. Relative to the deployed model, four scenes
became correct and four became incorrect. Top-three stripe-rust retrieval
was 8/25 for the control, 12/25 for the candidate and 15/25 for deployment.
The rice guard improved by 0.02741 mean source macro-F1 against the control.
This result describes one small positive-mask wheat collection.

The candidate missed three preregistered guards. Its stripe-rust count
gained two over the required four and tied the deployed reference against
a required three additional hits. The wheat validation decline exceeded the
0.010 limit. The full-data deployed reference remains in the app. Research
continues with the separate [Paddy Doctor comparison](paddy_doctor_field_study.md).

The [result receipt](wheat_field_study_result.json) contains both checkpoint
hashes, training status, every guard, the paired changes and prediction
hashes. Recompute the counts and macro-F1 from `comparison/` in the run
folder. Use the 16,836 master validation IDs, 25 registered NUST images and
257 registered rice images. The course and publisher test sets stay sealed
from this experiment.
