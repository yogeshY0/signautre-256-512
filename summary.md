# Seed-42 Signature Verification: What Changed and What the Results Mean

## Executive summary

The current best checkpoint is the seed-42 ConvNeXt-Tiny baseline, selected at
fine-tune epoch 12 (global epoch 17) using validation skilled-forgery EER with two
medoid references. Its primary two-reference test result is a 5.90% skilled EER and
0.9848 skilled AUC. At the threshold selected on validation for EER, test skilled
FAR is 5.32%, test FRR is 6.32%, and random-impostor FAR is 0.78%.

These are encouraging benchmark results, but they do **not** show that the system
meets a 3% FAR requirement. The run reports a separate 10%-validation-FRR operating
point, not a threshold calibrated to a 3% FAR budget.

No single step can be credited with causing the score change: the current run was
not a controlled ablation of the data audit, loader, sampler, and model components.
Also, the earlier and current test protocols differ in which forgery labels are
eligible, so their numbers are not a strict apples-to-apples comparison.

## What was there before

An earlier recorded seed-42 checkpoint used the legacy `manifest_clean.csv` and was
selected at epoch 30. Its historical report recorded validation skilled EER of
9.00%, test skilled EER of 9.21%, test skilled FAR of 4.75%, test FRR of 17.21%,
and skilled AUC of 0.9685.

That old test report counted 1,706 skilled-forgery queries. The corrected evaluation
counts 1,034: 672 SigResize test forgeries are now excluded because their target
signers are unverified. Therefore, the lower current EER and FRR are promising, but
they cannot be attributed solely to model improvement or compared as if the test
examples and labels were unchanged. The old and current test FARs also differ: 4.75%
historically versus 5.32% now at the current validation-EER threshold.

Before the current run, the project needed a reliable data contract as well as a
training result: the datasets had different source conventions, the preprocessing
paths did not all use the same dimensions, and SigResize forgery-to-target semantics
were not supported by independent evidence. A raw folder name or filename match
alone was not enough to validate those targets.

## What was done to reach the current result

### 1. Audited the dataset and kept uncertain labels out of skilled-forgery scoring

- The corrected manifest contains 20,548 rows from 421 writers, split by writer:
  14,401 train, 3,114 validation, and 3,033 test.
- Image validation reported zero missing or invalid images; all inputs passed the
  256-by-512 height-by-width contract.
- Protocol evidence supports 7,202 forgery-target mappings across BHSig260 and
  CEDAR. The 4,437 SigResize forgery targets remain unverified.
- The loader uses verified skilled forgeries for metric learning and evaluation.
  It excludes the 672 unverified SigResize test forgeries, while retaining genuine
  SigResize signatures. Thus, the pooled evaluation includes SigResize genuine
  queries but does not measure SigResize skilled-forgery detection.
- The corrected loader supports separate target-signer and mapping-status fields
  instead of treating a forgery's source folder identity as its target signer.
  Train, validation, and test writers remain isolated.

Eligible examples after mapping filters:

| Split | Genuine | Verified skilled forgeries | Total |
|---|---:|---:|---:|
| Train | 6,213 | 5,063 | 11,276 |
| Validation | 1,369 | 1,105 | 2,474 |
| Test | 1,327 | 1,034 | 2,361 |

### 2. Fixed the input and run protocol

- The Kaggle baseline used already-preprocessed grayscale images at 256-by-512
  height-by-width, matching the validated production-v2 input contract.
- The run used seed 42, no augmentation, and the baseline triplet-loss mode.
- Training batches used P/K/F = 12/4/2. There were 296 writers eligible for four
  genuine samples; 215 had skilled-forgery candidates and 81 had none. Validation
  was a deterministic pass over 2,474 eligible records.
- Five warm-up epochs were followed by fine-tuning. Fine-tuning stopped after eight
  epochs without a better validation EER. The best checkpoint was fine-tune epoch 12
  (global epoch 17), with validation EER 6.69%.
- Checkpoint selection used validation EER at two medoid-selected references, not
  the test set. The test set was used for final reporting.

### 3. Kept the model architecture simple and measured its actual operating behavior

The model is a shared ConvNeXt-Tiny encoder with global average pooling, a projection
head, and a 512-dimensional L2-normalized embedding. This run did not add
multi-spatial pooling, handcrafted feature fusion, hard-negative-bank mining, or
augmentation. The results are therefore from the controlled deep-only baseline,
not from those proposed extensions.

The evaluation reports both skilled and random impostors, uses a validation-derived
threshold for test FAR/FRR, provides a reference-count sweep, and includes
1,000-resample signer-level confidence intervals. The test EER is a separate
summary computed from test scores; it is not the deployed FAR or FRR at the
validation threshold.

## Current results

### Primary protocol: two references

The validation-EER threshold is **0.84194**. Test rates below are measured at this
same threshold.

| Metric | Result |
|---|---:|
| Validation skilled EER | 6.69% |
| Validation skilled AUC | 0.9797 |
| Test skilled EER | 5.90% |
| Test skilled FAR at validation threshold | 5.32% |
| Test FRR at validation threshold | 6.32% |
| Test random-impostor FAR at validation threshold | 0.78% |
| Test random-impostor EER | 2.01% |
| Test skilled AUC | 0.9848 |
| Test random-impostor AUC | 0.9978 |

The two-reference test has 1,203 genuine queries, 1,034 skilled forgeries, and
73,383 random pairs. The 95% signer-bootstrap interval for skilled EER is
3.17%-8.32%; for skilled AUC it is 0.9704-0.9952.

At the separate operating point calibrated to 10% validation FRR, the test FRR is
8.15%, skilled FAR is 4.16%, and random FAR is 0.61%. This is **not** the result at
a 3% FAR-calibrated threshold.

### Dataset-level view at two references

Per-dataset EER/AUC are useful comparisons. FAR/FRR below use the shared global
validation-EER threshold.

| Dataset | Validation skilled EER / AUC | Test skilled EER / AUC | Test skilled FAR | Test FRR | Test random FAR |
|---|---:|---:|---:|---:|---:|
| BHSig260 | 7.33% / 0.9802 | 5.87% / 0.9842 | 4.49% | 7.59% | 0.53% |
| CEDAR | 11.50% / 0.9577 | 10.05% / 0.9670 | 11.67% | 9.17% | 0.53% |
| SigResize | Not reported | Not reported | Not reported | Not reported | Not reported |

CEDAR is a weaker and less certain slice: it has only 109 genuine and 120 skilled
test queries at two references, and its skilled-EER confidence interval is wide
(2.49%-15.13%). SigResize's missing skilled metrics are intentional, not zero.

### Three-reference sweep

The same checkpoint was also evaluated with three references. Test skilled EER was
5.33%, test skilled AUC 0.9855, skilled FAR 4.74%, FRR 5.96%, and random FAR 0.90%
at that reference count's validation-EER threshold. Validation EER was 7.70%,
compared with 6.69% at two references. The 95% confidence intervals overlap
substantially, so this is not decisive evidence that three references are better.
Two references remain the primary result because that was the predefined
checkpoint-selection protocol.

At the separate 10%-validation-FRR point, the three-reference test result is 9.20%
FRR and 3.09% skilled FAR. The threshold was selected for validation FRR, **not**
for a 3% FAR budget; the test FAR being near 3% does not make it a 3%-FAR
calibration result.

## What can and cannot be concluded

- The model separates genuine signatures from the evaluated, verified skilled
  forgeries well on this signer-disjoint test split; skilled AUC is 0.9848 and
  skilled EER is 5.90% at the primary two-reference protocol.
- Skilled forgeries remain harder than random impostors. At the primary threshold,
  test skilled FAR is 5.32% while random FAR is 0.78%.
- CEDAR's higher test skilled EER/FAR indicates a source-level weakness worth
  investigating, but its smaller sample gives substantial uncertainty.
- The report does not establish a 3% FAR operating point. To assess that requirement,
  calibrate a threshold on validation at `target_far=0.03`, then apply it unchanged
  to test and report test FRR and both skilled and random FAR.
- The result is one seed on public datasets, not evidence of production readiness
  for banking or other high-assurance use. Company-domain data, operational
  thresholds, and external validation are still required.
- Because there was no ablation, do not claim that any one change independently
  caused the observed EER/FAR/FRR. The result reflects the combined audited data
  protocol, corrected loader, training setup, selected checkpoint, and evaluation
  procedure.
