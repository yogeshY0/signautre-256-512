# Kaggle: reference-2 multi-seed Stage 3 run (256x512)

Use [`notebook8d4ff242d2.ipynb`](../notebook8d4ff242d2.ipynb) for one controlled
seed-42 run. It trains a spatial-pyramid ConvNeXt-Tiny model with separate skilled-forgery
and random-impostor losses, then evaluates N=1/2/3 random reference counts.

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

Fusion is excluded from this run. The standalone fusion scripts are separate experiments
and are not needed to reproduce the core benchmark.

## Controlled single run

The current Kaggle notebook uses:

```bash
python -m training.train_siamese \
  --manifest <manifest> \
  --image-root <preprocessed-image-root> \
  --already-preprocessed \
  --image_height 256 --image_width 512 \
  --pooling-mode spatial-pyramid \
  --negative-loss-mode separate \
  --skilled-loss-weight 1.0 --random-loss-weight 1.0 \
  --signers-per-batch 12 --genuine-per-signer 4 --forgeries-per-signer 2 \
  --references 3 --reference-selection random --reference-repeats 20 \
  --select-by eer --no-augment --seed 42 \
  --phase1-epochs 5 --phase2-epochs 40 --patience 0
```

Hard-negative mining and augmentation are deliberately off in this run. Add them only
as later, separately controlled experiments.

## Artifacts

The notebook writes one selected checkpoint, its training log, and the repeated
multi-reference evaluation JSON under `/kaggle/working`. Download
`artifacts_sigresize_spatial_separate_seed42.tar.gz` before the Kaggle session ends.
