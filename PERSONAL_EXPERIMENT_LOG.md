



### Built the preprocessing pipeline

I implemented an image-preprocessing path that converts an arbitrary signature crop
into a fixed grayscale canvas.

The documented canvas used in recent experiments is 256 pixels high and 512 pixels
wide. The preprocessing steps are:

1. Convert the image to grayscale.
2. Estimate and flatten uneven illumination.
3. Preserve dark-ink-on-light-background polarity.
4. Find the ink bounding box.
5. Add a small margin.
6. Resize without changing the signature aspect ratio.
7. Center it on a 512 by 256 white canvas.
8. Repeat the grayscale channel for ConvNeXt RGB input.
9. Apply ImageNet normalization.

The main implementation is
[signature_preprocessing.py](preprocessing/signature_preprocessing.py).

I also considered a production-v2 preprocessing pipeline and binary preprocessing.
Binary preprocessing was not selected as a normal experiment because the trained
model was developed for grayscale inputs.

### 2. Audited and corrected the dataset protocol

The original data required substantial work because:

- Genuine and forgery identities were represented inconsistently.
- Different datasets used different signer conventions.
- Some forgery folders did not clearly prove which writer was being imitated.
- Duplicate rows and invalid image paths had to be detected.
- Training, validation, and test had to remain writer-disjoint.

I created corrected manifests with explicit fields:

```text
signer_id
target_signer_id
target_mapping_status
```

For forgery rows, `signer_id` was left blank and `target_signer_id` identified the
writer being imitated. A forgery was eligible only when:

- `target_mapping_status` was `verified`
- `target_signer_id` was present
- The target writer had genuine images in the same split

The manifest loader is in
[stage3_metric_learning.py](training/stage3_metric_learning.py).



### . Implemented repeated reference enrollment

I evaluated the model using 1, 2, or 3 genuine reference signatures.

For each claimed writer:

1. Randomly select genuine references.
2. Remove the selected images from genuine query selection.
3. Score the remaining genuine samples.
4. Score mapped forgery samples.
5. Score genuine signatures from other writers.
6. Average cosine similarity across the selected references.

The result was reported for 20 seeded reference draws.

This made enrollment variability visible rather than relying on one hand-picked
reference set.



### 6. Updated the Kaggle workflow

The Kaggle workflow now uses the writer-disjoint SigResize v4 manifest and performs:

- Dataset and signer-split integrity checks
- 256 by 512 grayscale validation
- ConvNeXt training
- Repeated multi-reference evaluation
- Validation-only threshold calibration
- Unchanged-threshold test reporting
- Checkpoint and report packaging

The current notebook is
[signature-verification-3-dataset.ipynb](training/signature-verification-3-dataset.ipynb).

## Earlier personal experiments

Before the final SigResize v4 protocol, I ran several experiments with a different
dataset composition and several model/training variations. These experiments are
recorded because they influenced the later design decisions, but their individual
protocols were not always as controlled as the final v4 experiment.

### CEDAR, BHSig260, and GPDS experiment

I also trained a model using CEDAR, BHSig260, and GPDS. GPDS was a synthetic-signature
dataset and was not as close to the genuine offline public-dataset distributions as
the other sources.

The overall GPDS-inclusive run performed worse than the cleaner public-dataset
experiments.

At threshold `0.8198`, the reported results were:

| Metric | Result |
|---|---:|
| Validation skilled EER | 17.73% |
| Test skilled EER | 20.07% |
| Skilled FAR | 25.22% |
| FRR | 14.10% |

Per-dataset test observations were:

| Dataset | Skilled EER | Skilled FAR | Signers |
|---|---:|---:|---:|
| BHSig260-Bengali | 15.35% | 15.11% | 15 |
| BHSig260-Hindi | 18.48% | 20.56% | 24 |
| CEDAR | 15.04% | 11.98% | 9 |
| GPDS | 22.73% | 41.06% | 22 |

The GPDS slice was clearly the weakest. It had the highest skilled EER and the highest
skilled FAR, and also the highest sample size among the weak slices in this report.
The run therefore demonstrated that a synthetic GPDS population should not be assumed
to improve a real-signature verification model.

This result should not be treated as a strict apples-to-apples comparison with the
later SigResize v4 checkpoint. It used a different corpus, threshold, and experimental
protocol.

### P/K/F batch-composition experiments

I tested P/K/F batch compositions to determine whether different numbers of writers,
genuine samples, and forgery negatives improved training:

| Experiment | P writers | K genuine | F forged |
|---|---:|---:|---:|
| Larger writer batch | 12 | 4 | 4 |
| Smaller writer batch | 8 | 4 | 4 |

These runs were different from the final P=12, K=4, F=2 baseline.

The exact validation/test EER and FAR values from these batch experiments were not
available for the final report. The conclusion was qualitative: batch composition
affected training behavior, but neither configuration was established as a
replacement for P/K/F=12/4/2 without repeated controlled measurements.

For later comparisons, a fair batch-composition experiment should keep:

- The same manifest and image preprocessing
- The same seed
- The same epoch budget
- The same loss
- The same reference-count and threshold protocol
- The same validation and test split

Only P, K, or F should change in one run.

### Raw-dataset versus preprocessed-dataset experiment

I also trained a model using the raw dataset instead of the fixed preprocessed
signature inputs.

The reported result was approximately:

| Metric | Result |
|---|---:|
| Skilled EER | about 10% |
| Skilled FAR | about 13% |
| FRR | about 3% |

This result was better at the reported operating summary than the GPDS-inclusive
run, but it was not complete enough to reproduce a strict preprocessing comparison.
The exact checkpoint, threshold calibration, test population, preprocessing state,
and protocol used for that run should be attached to this document before it is
published as a formal benchmark.

The important observation was that image normalization and fixed-size preprocessing
could not be assumed to improve a model without an experiment.

### Contrastive-loss experiment

I replaced triplet loss with supervised contrastive loss.

The contrastive-loss experiment produced approximately:

| Metric | Result |
|---|---:|
| EER | about 18% |

It did not outperform the triplet-loss baseline in the reported run. The exact
positive/negative construction and test protocol should be added later to separate
a weak loss implementation from the effect of the loss itself.

The practical conclusion was that triplet loss remained the more reliable starting
point for this project.

### Multi-seed experiments

I trained the model with seeds 42, 43, and 44.

Seed 42 produced the lower EER among the compared runs. Exact EER values for seeds
43 and 44 were not supplied, so they should not be described as equal or compared
by a made-up numerical margin.

The qualitative observation was:

```text
seed 42 < seed 43 and 44 in EER
```

Seed 42 became the control seed for later SigResize and Kaggle experiments.

### Augmentation comparison

I compared training with augmentation against training without augmentation.

The reported augmentation run gave a better result than the no-augmentation run.
Exact before/after EER, FAR, and FRR values were not supplied, so this document
records the result qualitatively rather than inventing a percentage improvement.

Augmentation remained useful as a candidate improvement because it simulated
variation in the training signature images while the validation and test images
could still be kept unchanged.

## Historical corrected-v2 result

### Protocol

The historical corrected-v2 experiment used:

- 20,548 rows
- 421 writers
- Two medoid-selected genuine references
- Validation-EER checkpoint selection
- A signer-disjoint test split
- SigResize genuine samples, but excluded the then-unverified SigResize forgery targets

This result was from a model trained before the SigResize v4 split and must not be
compared as though it used exactly the same training or test population.

### Primary two-reference result

| Metric | Result |
|---|---:|
| Validation skilled EER | 6.69% |
| Validation skilled AUC | 97.97% |
| Test skilled EER | 5.90% |
| Test skilled AUC | 98.48% |
| Test random-impostor EER | 2.01% |
| Test random-impostor AUC | 99.78% |
| Test skilled FAR at validation-EER threshold | 5.32% |
| Test random FAR at validation-EER threshold | 0.78% |
| Test FRR at validation-EER threshold | 6.32% |

This was an encouraging result, but it did not establish a 3% FAR operating point.

The test skilled-EER 95% signer-bootstrap interval was approximately 3.17% to
8.32%.

### Three-reference result

The same checkpoint was also tested with three references:

| Metric | Result |
|---|---:|
| Validation skilled EER | 7.70% |
| Test skilled EER | 5.33% |
| Test skilled AUC | 98.55% |
| Test skilled FAR | 4.74% |
| Test random FAR | 0.90% |
| Test FRR | 5.96% |

The confidence intervals substantially overlapped with the two-reference result,
so I did not claim that three references were decisively better.

### Limitations of this result

- It used medoid reference selection.
- Medoid selection in the repository could consider all genuine embeddings from a
  writer, including embeddings later used as genuine queries.
- It was not a strict controlled ablation.
- SigResize forgery targets were excluded under the mapping policy used at that time.
- The result was one seed and one public-dataset protocol.

It could not establish banking-grade or production readiness.

## SigResize v4 preparation

I created a new writer-disjoint SigResize split.

### Split details

| Dataset | Train | Validation | Test |
|---|---:|---:|---:|
| BHSig260 | 181 writers | 38 writers | 38 writers |
| CEDAR | 34 writers | 8 writers | 7 writers |
| SigResize | 81 writers | 17 writers | 17 writers |
| Total | 296 writers | 63 writers | 62 writers |

The combined manifest had:

- 21,115 rows
- 421 writers
- 14,809 train rows
- 3,215 validation rows
- 3,091 test rows

The audit recorded:

- Zero writer overlap across splits
- Zero forgery-target split mismatches
- 27 genuine, 36 simple-forgery, and 6 skilled-forgery images per SigResize writer

The v4 split also admitted target-mapped SigResize simple and skilled rows according
to their folder-class-to-genuine-writer convention. This mapping was preserved as
manifest evidence, but it was not described as independent per-image physical
provenance.

## V4 baseline training result

### Training configuration

The seed-42 v4 baseline used:

| Setting | Value |
|---|---:|
| Input | 256 by 512 already-preprocessed grayscale |
| Seed | 42 |
| P / K / F | 12 / 4 / 2 |
| Warm-up epochs | 5 |
| Fine-tuning epochs | up to 40 |
| Loss | baseline combined pool |
| Hard-negative mining | disabled |
| Augmentation | disabled |
| Pooling | global average pooling |
| Reference count for checkpoint selection | 3 random genuine references |
| Selection repeats | 20 |
| Early stopping | disabled |

### Training observations

The selected checkpoint was the global epoch-35 checkpoint:

- Fine-tune epoch 30
- Validation loss: 0.5351
- Mean validation skilled EER: 10.45%

At fine-tune epoch 40:

- Training loss: 0.02127
- Validation loss: 0.55020
- Validation skilled EER: 12.30%
- No zero-loss batches
- No zero-gradient updates
- 25 effective optimizer updates
- Hard-negative bank use: zero

The gap between training and validation loss indicated possible overfitting or a
harder validation distribution, but the log alone did not prove which factor
dominated.

The epoch-40 result being worse than epoch-35 was an important reason for saving
the best validation checkpoint instead of always keeping the final epoch.

## V4 repeated-reference test result

For N=1, N=2, and N=3 references, 20 seeded enrollment draws were evaluated.
The threshold for each N was calibrated on validation only to meet 1% skilled FAR
and 1% random FAR, then applied unchanged to test.

### Pooled results

| N | Validation threshold | Validation skilled/random FAR | Validation FRR | Test skilled EER | Test random EER | Test skilled/random FAR | Test FRR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.930856 | 1.00% / 0.07% | 55.68% | 11.06 ± 0.94% | 3.14 ± 0.37% | 1.31% / 0.02% | 55.47% |
| 2 | 0.915478 | 1.00% / 0.08% | 49.78% | 9.71 ± 0.56% | 2.63 ± 0.42% | 1.49% / 0.02% | 49.13% |
| 3 | 0.909887 | 1.00% / 0.07% | 48.65% | 9.31 ± 0.46% | 2.40 ± 0.35% | 1.49% / 0.02% | 47.40% |

For N=3, concatenated test-draw scores produced:

- Skilled/mapped-forgery EER: 9.31%
- Random-impostor EER: 2.45%
- Skilled/mapped-forgery FAR: 1.493%
- Random-impostor FAR: 0.020%
- FRR: 47.403%

The random-impostor FAR target passed. The skilled-FAR and FRR targets did not.

### Test result by dataset for N=3

| Dataset | Skilled/mapped-forgery EER | Random EER | Skilled/mapped-forgery FAR | Random FAR | FRR |
|---|---:|---:|---:|---:|---:|
| BHSig260 | 4.32 ± 0.49% | 1.58 ± 0.16% | 0.72% | 0.02% | 41.76% |
| CEDAR | 11.17 ± 3.36% | 3.23 ± 1.28% | 1.67% | 0.00% | 28.63% |
| SigResize | 15.77 ± 0.86% | 3.19 ± 0.47% | 2.46% | 0.02% | 61.04% |

These results showed SigResize as the weakest source in this run.

In the v4 protocol, “skilled” queries include target-mapped SigResize simple and
skilled categories because the evaluator does not separate them.

## Comparison of the v4 and historical results

The 5.90% historical test skilled EER and the 9.31% v4 N=3 test result are not
direct like-for-like comparisons.

The protocols differed in:

- Enrollment count and selection policy
- Forgery eligibility and target mapping
- SigResize participation in validation and test
- Training manifest contents
- Checkpoint-selection metric and epoch policy
- The definition of the skilled-forgery score bucket

I did not attribute the difference to a single cause.

## Spatial-pyramid and separate-loss plan

The Kaggle notebook has been simplified to one first experiment: spatial-pyramid pooling with
separate skilled-forgery and random-impostor losses at 1:1 weighting. It does not run
baseline, spatial-pyramid, or hard-negative-mining comparisons in the same job.

The code now supports controlled experiments for two changes:

### Spatial-pyramid pooling

This keeps the existing global representation and adds a 2 by 2 coarse feature grid
before projection.

Hypothesis:

- Coarse stroke position and layout may improve discrimination.
- It may help signatures that share similar overall shape but differ spatially.

Risk:

- It may increase overfitting.
- It may add model complexity without a measurable validation benefit.

### Separate skilled/random loss

This computes one loss for:

- Skilled forgeries targeting the genuine writer
- Genuine signatures belonging to other writers

The initial planned weighting is:

```text
skilled-loss weight = 1.0
random-loss weight = 1.0
```

Hypothesis:

- It may create separate decision boundaries for different negative types.
- Skilled forgeries can receive their own optimization pressure.

### Controlled experiment matrix

| Experiment | Pooling | Loss |
|---|---|---|
| Baseline | global | combined baseline |
| Spatial | spatial-pyramid | combined baseline |
| Separate | global | separate 1:1 |
| Spatial + separate | spatial-pyramid | separate 1:1 |

All experiments are to use:

- The same manifest
- Seed 42
- 256 by 512 preprocessed inputs
- P/K/F = 12/4/2
- The same epoch budget
- The same augmentation setting
- The same reference protocol

No result can be recorded for these experiments until the Kaggle checkpoints and
reports exist.

## Kaggle data readiness

The v4 manifest is ready in
[manifest_sigresize_split_v4.csv](training_clean/manifest_sigresize_split_v4.csv).
It contains 21,115 rows and the required train/validation/test split.

The local 256 x 512 preprocessed image folders were removed during cleanup. Before
Kaggle training, attach either:

- the extracted folder containing `manifest_sigresize_split_v4.csv` and the
  `BHSig260`, `CEDAR`, and `SigResize` preprocessed folders; or
- `training_clean_sigresize_split_v4.zip`, containing the same layout.

Do not start this notebook with raw images using `--already-preprocessed`. The notebook
expects fixed-height/fixed-width grayscale images matching its 256 x 512 contract.

## Verification of the codebase

The repository verification status at the end of the local work was:

- 304 unit tests passing after cleanup
- Python sources compiling successfully
- Kaggle notebook JSON valid
- Training and evaluation code supporting spatial-pyramid pooling
- Repeated-evaluator support for spatial-pyramid checkpoints
- Fusion-fitter defaults corrected to 256 by 512

These checks verify software behavior, not signature-recognition quality.

## Conclusions so far

### What worked

- Seed 42 was selected as the primary control seed after the 42/43/44 seed comparison.
- Augmentation improved the compared training result and became a candidate for later
  training.
- GPDS showed the downside of synthetic signatures and helped identify the need to
  validate each corpus separately.
- The data split and target-mapping contracts became explicit and auditable.
- Writer-disjoint train, validation, and test splits were enforced.
- The v4 training run completed and saved a meaningful best-validation checkpoint.
- Repeated enrollment made reference-count variability measurable.
- The random-impostor operating FAR remained very low in the v4 run.
- The project now has reproducible evaluation and report structures.
- Triplet loss remained a more reliable starting point than the recorded
  supervised-contrastive-loss experiment.
