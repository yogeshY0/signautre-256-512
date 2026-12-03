# Kaggle: reference-2 multi-seed Stage 3 run (256x512)

Use the notebook at
[`training/signature-verification-3-dataset.ipynb`](../training/signature-verification-3-dataset.ipynb)
for the seed-42 baseline, controlled spatial-pyramid and separate-loss experiments,
dataset gates, repeated reference evaluation, and artifact packaging. No training was run
as part of this repository change.

## Dataset upload

Attach the cleaned dataset as a private Kaggle dataset. You can upload the extracted
dataset root containing `manifest_clean.csv` and the `BHSig260/`, `CEDAR/`, and
`SigResize/` image folders, or upload `training_clean_256x512.zip`. The notebook searches
under `/kaggle/input` for the manifest and, if only the archive is present, safely extracts
it under `/kaggle/working`. The manifest paths are relative to the dataset root.

The notebook checks row counts, dataset counts per split, file resolution, signer-disjoint
splits, and reference availability. It then runs both `training.verify_data` and
`verification.validate_dataset`. The latter checks every row for a readable 256x512
uint8 grayscale PNG and writes `/kaggle/working/validate_report.json`. Do not train if
either gate fails.

## Run settings

* Use a Kaggle T4 GPU with Internet enabled for pretrained ConvNeXt weights.
* Every run explicitly passes `--no-augment`; augmentation is opt-in in the training CLI.
  Original dataset files remain read-only.
* Input dimensions are explicitly set to `--image_height 256 --image_width 512`.
* Training uses 5 warmup epochs and up to 40 fine-tuning epochs. `PATIENCE = 8` can stop
  fine-tuning early while retaining the best validation checkpoint; set it to `0` to
  disable early stopping.
* The trainer reports the configured maximum float32 input batch shape and its tensor
  memory estimate. This excludes model activations, gradients, and optimizer state.
* Each checkpoint is selected by validation skilled-forgery EER using 2 medoid-selected
  references. Evaluation reports both 2- and 3-reference results for each seed.

## Evaluation and interpretation

The evaluation threshold is selected on validation signers and applied unchanged to test.
Review skilled-forgery results by dataset, especially SigResize, as well as random
impostor results, signer-level confidence intervals, worst signers, and the 10% validation
FRR operating point.

The reported operating point is diagnostic, not a production FAR requirement. Define a
target FAR from the product threat model and validate it on a sufficiently large,
untouched signer-disjoint holdout before making production claims. The current validation
and test results are development evidence, not a guarantee of production performance.

Fusion is deliberately excluded from this run: the prior validation gain was small and
was not confirmed on test. The standalone fusion scripts remain limited to their validated
192x384 input size and reject other sizes.

## Controlled pooling and negative-loss experiments

The notebook's comparison matrix keeps one control and changes only the architecture or
loss definition:

| Run | Pooling | Negative loss | Weighting |
|---|---|---|---|
| baseline | global | baseline | combined pool |
| spatial | spatial-pyramid | baseline | combined pool |
| separate | global | separate | skilled 1.0 / random 1.0 |
| spatial-separate | spatial-pyramid | separate | skilled 1.0 / random 1.0 |

All four runs use the same manifest, seed, 256x512 preprocessing, P/K/F sampling,
augmentation setting, epoch budget, reference count, and reference-selection protocol.
Compare validation only before selecting one configuration. Evaluate the untouched test
split once after selection.

## Fixed-FAR training experiment

The trainer also supports separate skilled-forgery and other-writer losses. Before using
it for SigResize, resolve the forgery-to-target identity convention: the local audit
confirms that manifest IDs match source folder IDs, but cannot independently confirm that
`Forgery/<id>` means "forgery imitating signer `<id>`." Do not treat that structural
agreement as proof of the training labels.

Once labels are confirmed, compare the combined-loss baseline with separate-loss runs
using skilled weights `0.5`, `1.0`, and `2.0`. Keep the manifest, augmentation, sampler,
reference count, epoch budget, and each seed identical across runs. For example:

```bash
python -m training.train_siamese \
  --manifest training_clean/manifest_sigresize_split_v4.csv \
  --image-root training_clean \
  --already-preprocessed \
  --image_height 256 --image_width 512 \
  --negative-loss-mode separate \
  --skilled-loss-weight 1.0 --random-loss-weight 1.0 \
  --select-by frr-at-far --selection-target-far 0.03 \
  --references 2 --reference-selection medoid \
  --augment --phase1-epochs 5 --phase2-epochs 40 --patience 8 \
  --seed 42 --output-dir checkpoints/separate_lambda1_seed42
```

Repeat with the other skilled weights and seeds, changing only the output directory and
seed. Include a `--negative-loss-mode baseline` run with the same augmentation/settings
for a controlled baseline. `frr-at-far` selects checkpoints using validation-only skilled
scores at the configured FAR budget (3% by default in this example); it does not ensure a
10–15% FRR. After choosing a configuration using validation results, evaluate it once on
the untouched test split with `training.evaluate --target-far 0.03`. Report both achieved
FAR and FRR; if FRR is outside 10–15%, the operating requirements are not met. Test
results are for final assessment only and must not be used to adjust the loss or threshold.

## Spatial-pyramid embedding experiment

The optional `--pooling-mode spatial-pyramid` model keeps the global ConvNeXt
average-pooled feature and concatenates a 2x2 adaptive-average-pooled feature grid
before projecting to a normalized 512-D embedding. This preserves coarse stroke
layout while retaining the existing global representation. Old checkpoints without
pooling metadata continue to load as `global`; new checkpoints record their pooling mode.

To compare this variant against the current Model 2, initialize its ConvNeXt backbone
from Model 2 while learning a new projection head. The command below also focuses the
loss on verified skilled forgeries using train-only hard-negative mining:

```bash
python -m training.train_siamese \
  --manifest training_clean/manifest_sigresize_split_v4.csv \
  --image-root training_clean \
  --already-preprocessed \
  --image_height 256 --image_width 512 \
  --pooling-mode spatial-pyramid \
  --init-backbone-checkpoint best_model2.pt \
  --negative-loss-mode separate \
  --skilled-loss-weight 2.0 --random-loss-weight 1.0 \
  --hard-negative-mining --hard-mining-top-k 5 \
  --select-by frr-at-far --selection-target-far 0.03 \
  --references 2 --reference-selection medoid \
  --phase1-epochs 5 --phase2-epochs 40 --patience 8 \
  --no-augment --seed 42 \
  --output-dir checkpoints/spatial_pyramid_seed42
```

This is a hypothesis to test, not a guaranteed improvement. Compare its validation
FRR at the fixed FAR target and its skilled-forgery score distributions against Model 2;
then evaluate the selected checkpoint once on the untouched test split. Do not select
the architecture by looking at test results.

## Artifacts

The notebook writes three checkpoints, training logs, the dataset validation report,
evaluation JSON, and per-seed audit histograms under `/kaggle/working`. Its final cell
packages these as `/kaggle/working/artifacts_ref2_seeds.tar.gz`. Download that archive
before the Kaggle session ends.
