# Matched rice brown-spot source mixture

The Paddy Doctor intervention improved healthy and sheath-blight recognition
on two field development collections while leaving brown spot at 0/52
automatically and 3/52 with the correct crop supplied. The earlier Munna
intervention used a smaller addition spread across three conditions and
performed poorly overall. This trial tests the effect of using Munna
brown-spot photos alongside the Paddy Doctor photos that supplied the
stronger reference.

## Controlled change

Replace 125 of 400 Paddy Doctor brown-spot photos with 125 already screened
Munna originals. Retain all 400 healthy and 275 Paddy Doctor brown-spot
photos. Remove six or seven of the lowest-hash originals from each of the
20 ordinal brown-spot groups. Use seven removals in every fourth group,
starting with the first. Put sorted Munna hashes in the vacated positions.
Keep the suffix label sequence, train-only normalization, weighted loss,
seed 434, 160-pixel scratch architecture and 5,616 updates fixed.

The exact completed Paddy Doctor treatment is the matched reference. The
course checkpoint remains the deployment reference. The master test
membership stays sealed. Two pinned training archives were verified before
packing. All 800 selected source files matched their hashes, and the
combined set had zero exact-pixel or perceptual flags at the prior radius
of four bits. Both parent releases were previously screened against the
master and the two field development cohorts. The combined release has zero
raw overlap with the field cohorts. These screens provide limited evidence
about independent plants. Paddy Doctor bins and the earlier Munna filename
groups are proxies. See the parent protocols for licensing and capture
limits. [Paddy Doctor protocol](paddy_doctor_field_study.md) ·
[Munna protocol](rice_field_training_study.md) ·
[Combined release verification](rice_source_mix_release.json).

## Advancement and stopping

Require a gain of at least three automatic brown-spot predictions on
Hasan. Permit at most three lost healthy and three lost sheath-blight
predictions across the field cohorts. Require at least 0.015 higher mean
field macro-F1 than Paddy Doctor alone and at least 0.05 over the deployed
reference, with no source decline over 0.015 and no master validation
macro-F1 or accuracy decline over 0.005 versus Paddy Doctor alone. A pass
earns a matched repeat. Any deployment decision requires longer training
against the existing reference and separately collected field evidence.
A missed guard ends this source-mixture recipe. The true-crop replay
remains diagnostic. [Registered plan](../../configs/leafcheck_rice_source_mix_v1.json).

```sh
.venv/bin/python scripts/prepare_rice_source_mix.py
.venv/bin/python scripts/run_rice_field_study.py --plan configs/leafcheck_rice_source_mix_v1.json --run runs/field_v14/rice-source-mix
```

Restore the pinned parent training releases before building the mixture.
Its deterministic manifest and archive must match the registered hashes.
The same second command resumes the candidate after its owner stops. It
reads the completed Paddy Doctor run at the registered path. To reproduce
both arms from scratch, follow the parent study protocol and record the
new run identities separately. Replaying this exact comparison requires
the originally saved Paddy Doctor checkpoint.
