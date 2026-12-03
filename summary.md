# Signature Verification: Results History and SigResize v4 Training Status

> **Current handoff (2026-12-03):** The corrected-v2 seed-42 results later in this
> document are historical results from the earlier 20,548-row manifest. The v4
> Kaggle training and multi-reference evaluation completed. The selected v4
> checkpoint is the global epoch-35 checkpoint (fine-tune epoch 30), selected at
> mean validation skilled EER 10.45%. On the held-out v4 test, the best pooled
> skilled EER among N=1/2/3 is 9.31% at N=3, but the validation-calibrated 1% FAR
> threshold yields 1.49% skilled FAR and 47.40% FRR. The stated FAR/FRR targets
> are therefore not met.

## Executive summary

The previously recorded best checkpoint is the seed-42 ConvNeXt-Tiny baseline,
selected at fine-tune epoch 12 (global epoch 17) using validation skilled-forgery EER
with two medoid references. On its corrected-v2 test protocol it scored 5.90% skilled
EER and 0.9848 skilled AUC. This checkpoint was not trained on the v4 split.

These are encouraging benchmark results, but they do **not** show that the system
meets a 3% FAR requirement. The run reports a separate 10%-validation-FRR operating
point, not a threshold calibrated to a 3% FAR budget.

The supplied Kaggle log records the selected v4 checkpoint's **validation selection
EER of 10.45%**, averaged over 20 random N=3 enrollment draws. Its full evaluation
JSON is also embedded in the log. This is not a like-for-like comparison with the
historical 5.90%: that older number was a **test** EER at N=2 with medoid selection,
while 10.45% is a **validation** checkpoint-selection metric at N=3 with random
selection. V4's final test results are summarized below.

No single step can be credited with causing the historical score change: that run
was not a controlled ablation of the data audit, loader, sampler, and model
components. The old and corrected-v2 test protocols differ in which forgery labels
are eligible, so their numbers are not a strict apples-to-apples comparison. The v4
run is a separate experiment with an expanded manifest and different evaluation
protocol.

## Updates after the corrected-v2 results: SigResize v4 preparation

### Git and run status

The v4 baseline preparation is on branch `sign_verification_99`:

- `ff1e168b4` — added the SigResize writer split, v4 manifest/audit, repeated
  validation-reference selection, multi-reference evaluator, tests, and first Kaggle
  baseline notebook update.
- `c63aec59f` — updated the notebook the user identified, set the requested Kaggle
  input path in both notebooks, and pinned repository checkout to this branch.

The Kaggle notebook clones the training/evaluation source from GitHub; it does not
copy model code into the dataset. The dataset ZIP is a separate upload and is not
committed to Git because it contains the processed signature images. The Kaggle v4
training and multi-reference evaluation have completed. The checkpoint and report
paths are recorded in the supplied log; the evaluation JSON is embedded in the
attached log rather than present as a separate local file.

### How the v4 manifest was made

The source was
[manifest_train_with_sigresize_v3.csv](training_clean/manifest_train_with_sigresize_v3.csv).
The new output is
[manifest_sigresize_split_v4.csv](training_clean/manifest_sigresize_split_v4.csv);
the source manifest was not overwritten. The split code is
[split_sigresize.py](training/split_sigresize.py).

1. **Keep the established BHSig260 and CEDAR split labels unchanged.** Only SigResize
   was reassigned because it had previously been train-only.
2. **Assign SigResize by writer, not image.** The 115 unique writer IDs are sorted,
   shuffled with seed 42, then allocated in 70/15/15 proportions. Integer quotas use
   the largest-remainder method (ties follow train, val, test order), resulting in
   81 train writers, 17 validation writers, and 17 test writers.
3. **Keep each forgery with its target writer.** For genuine rows, the split key is
   `signer_id`; for forgery rows it is `target_signer_id`. Thus all of a target
   writer's genuine and imitating forgery samples receive the same split.
4. **Preserve provenance and enforce the mapping contract.** Forgery rows have an
   empty `signer_id`, a populated `target_signer_id`, and
   `target_mapping_status=verified`. `label_source`, `mapping_evidence`, and
   `forgery_category` remain in the manifest for traceability. The generator rejects
   unexpected per-writer categories, unverified mappings, missing target writers,
   split overlap, or a target without a genuine sample in the same split.
5. **Write a new audit rather than relying on visual inspection.** The result is
   [manifest_sigresize_split_v4_audit.json](training_clean/manifest_sigresize_split_v4_audit.json).
   It records seed, ratios, row/writer totals by dataset and split, zero writer
   overlap, and zero forgery-target split mismatches.

Each SigResize writer has 27 genuine, 36 simple-forgery, and 6 skilled-forgery
images. Both simple and skilled rows have `is_forgery=true` and a mapped target;
their category remains distinct in `forgery_category`. The training and evaluation
interfaces consume the forgery boolean and target, so **both categories are treated
as target-associated forgery negatives**. The multi-reference evaluator does not
stratify queries by `forgery_category`: its `skilled` score bucket contains every
accepted target-mapped forgery, including SigResize simple forgeries. Therefore, for
v4, read that metric as *mapped-forgery EER under this dataset's labeling protocol*,
not as a simple-forgery-excluded, skilled-only SigResize EER.

For the SigResize source rows, the recorded rule is based on the provided original
UTSig-style hierarchy: a forgery located under `Forgery/Simple/<class>/` or
`Forgery/Skilled/<class>/` maps to the genuine writer class with the same class ID
under `Genuine/<class>/`. For example, the manifest records
`SigResize_v3/Forgery/Simple/1/11.png` as targeting `SigResize-1`; its evidence
field records the original `Forgery/Simple/1/11.tif` path and the matching
`Genuine/1` class. The category (`simple` or `skilled`) is retained separately.
The manifest's `verified` status is the recorded target-mapping decision required by
the loader and split audit. It does not by itself prove physical authorship or
independent per-image provenance. Keep this distinction when interpreting test
outcomes or making claims about forgery class.

| Dataset | Train rows / writers | Validation rows / writers | Test rows / writers |
|---|---:|---:|---:|
| BHSig260 | 8,058 / 181 | 1,739 / 38 | 1,675 / 38 |
| CEDAR | 1,162 / 34 | 303 / 8 | 243 / 7 |
| SigResize | 5,589 / 81 | 1,173 / 17 | 1,173 / 17 |
| **Total** | **14,809 / 296** | **3,215 / 63** | **3,091 / 62** |

SigResize category counts in the new split:

| Split | Genuine | Simple forgery | Skilled forgery | Total |
|---|---:|---:|---:|---:|
| Train | 2,187 | 2,916 | 486 | 5,589 |
| Validation | 459 | 612 | 102 | 1,173 |
| Test | 459 | 612 | 102 | 1,173 |

The combined dataset has 21,115 rows and 421 writers. The audit reports
`writer_split_overlap=false` and `forgery_target_split_mismatches=0`.

### Manifest verification and image ZIP

[verify_data.py](training/verify_data.py) now supports both legacy signer labels
and corrected target mappings. For corrected manifests it allows an empty forgery
`signer_id` only when the target mapping columns are present and verified, requires
the target to have a genuine row in that split, checks writer-disjoint splits,
duplicate image paths, and the expected v4 row/writer totals. It also reports
per-dataset/per-split counts. This makes the empty `signer_id` on a forgery
intentional: the imitated identity is in `target_signer_id`.

The upload archive is
[training_clean_sigresize_split_v4.zip](training_clean/training_clean_sigresize_split_v4.zip)
(about 228 MiB). It contains the root-level v4 manifest and all 21,115 manifest image
paths, including the 7,935 SigResize images; the archive's embedded manifest matches
the standalone CSV byte-for-byte. The package check found zero missing image paths.
The ZIP is not part of either Git commit; upload it as a Kaggle input dataset.

To reproduce the manifest generation from the checked-in source, use new output
paths because the generator intentionally refuses to overwrite the checked-in v4
manifest and audit:

```bash
python -m training.split_sigresize \
  --manifest training_clean/manifest_train_with_sigresize_v3.csv \
  --output /tmp/manifest_sigresize_split_v4.csv \
  --audit /tmp/manifest_sigresize_split_v4_audit.json \
  --seed 42 --train-ratio 0.70 --val-ratio 0.15 --test-ratio 0.15
```

Run the full manifest/image verifier against the committed v4 files and the
`training_clean` image root (if the images are available locally):

```bash
python -m training.verify_data \
  --manifest training_clean/manifest_sigresize_split_v4.csv \
  --image-root training_clean \
  --skip-augment
```

The split command deliberately refuses to overwrite an existing manifest or audit.
The verifier's `--skip-augment` skips its optional augmentation smoke test only; it
does not skip manifest checks or image checks. The Kaggle notebook separately checks
manifest columns, row totals, image paths, and 256x512 image shape before training.

### How PK sampling uses the manifest

The sampler is `PKBatchSampler` in
[stage3_metric_learning.py](training/stage3_metric_learning.py). For the selected
baseline, `P=12`, `K=4`, and `F=2`:

- **Writer eligibility:** a writer can be selected only if it has at least four
  genuine train images. The v4 train split has 296 writers, all 296 eligible; the
  fewest genuine images for any train writer is five.
- **P (writers):** each batch samples 12 distinct eligible writers without replacement
  inside that batch. The sampler reports actual P and reduces it only if fewer than
  12 eligible writers exist; it requires at least two eligible writers.
- **K (genuine):** for each selected writer it samples four genuine images without
  replacement. These give same-writer positive pairs and genuine anchors.
- **F (forgeries):** it samples up to two verified forgeries whose target is that
  writer. The v4 train split has at least two mapped forgery rows for every eligible
  writer, so all 296 writers can fill F=2 in this dataset. In general, a writer with
  one forgery contributes one; a writer with none contributes zero and the batch is
  smaller. The sampler records full/partial/no-forgery participation.
- **Batch shape:** with this v4 data, each selected writer contributes four genuine
  plus two forgery images, so a full batch has 72 images. There are 25 sampler
  batches per epoch (`ceil(296/12)`). Each batch is independently sampled, so a
  writer may appear in multiple batches in an epoch and the sampler does not promise
  that every writer appears exactly once per epoch.
- **Train-only guard:** the sampler rejects test records and mixed splits. Validation
  and test are not PK-sampled for training.
- **Dataset balance:** equal per-dataset sampling is optional and disabled by default;
  batches sample writers uniformly from the eligible pool, not equal image counts
  from each corpus.

Forgery rows are never anchors or positives. The triplet objective uses genuine
anchors, other genuine samples of the same writer as positives, and different-writer
genuine samples and same-target forgeries as negatives. `F=2` means in-batch target
forgeries are available; it does not enable the separate hard-negative mining bank.
That bank is off for the baseline. The built-in in-batch mining phases remain:
semi-hard during warm-up and batch-hard during fine-tuning.

### v4 Kaggle training configuration

The prepared notebooks are
[notebook8d4ff242d2.ipynb](notebook8d4ff242d2.ipynb) and
[signature-verification-3-dataset.ipynb](training/signature-verification-3-dataset.ipynb).
Both pin the source checkout to `sign_verification_99` and prefer the user-provided
input path:
`/kaggle/input/datasets/yogeshbaral/datasetafterincludingsigresize`.
They search under `/kaggle/input` for either the v4 manifest or the v4 ZIP, safely
extract the ZIP if needed, and stop if the manifest or expected data cannot be found.

The notebook command is configured for one run with:

| Setting | Value |
|---|---|
| Seed | 42 |
| Input | Already-preprocessed grayscale, 256 x 512 (H x W) |
| P / K / F | 12 / 4 / 2 |
| Epochs | 5 warm-up + 40 fine-tuning; patience 0 (no early stop) |
| Checkpoint selection | Lowest validation skilled EER |
| Enrollment used for selection | 3 random genuine references, 20 seeded draws averaged |
| Augmentation | Disabled (`--no-augment`) |
| Loss mode | Baseline default; no separate-loss override |
| Hard-negative mining | Off; no `--hard-negative-mining` argument |
| Pooling/model | Existing ConvNeXt-Tiny with default global average pooling |

The runtime command is assembled from those settings and adds `--seed 42`,
`--no-augment`, and the checkpoint output directory. In particular it does not
provide `--negative-loss-mode separate` or `--hard-negative-mining`; those remain
the trainer's baseline / disabled defaults. The notebook starts with a source
freshness check and a GPU check, then locates the v4 manifest or archive, validates
the data, prints the assembled training command, runs training while streaming a
log, checks that a checkpoint was written, evaluates it, and packages reports and
the checkpoint for download. Training begins only when the user runs the notebook
training cell; merely attaching the dataset does not start it.

This keeps the requested model architecture, preprocessing, and baseline loss intact.
No reference-count sweep retrains the model; the 20 selection repeats are different
deterministic enrollment draws over the validation embeddings at each checkpoint.
Each checkpoint stores the parsed/resolved arguments and process command in
`run_metadata`, plus seed, P/K/F, reference count/mode/repeats, and the seed policy
in `training_config`. This is intended to make a Kaggle run auditable and
reproducible.

### What the supplied v4 training log establishes

The user supplied the end of the Kaggle training output:

- At fine-tune epoch 40, training loss was `0.02127` and validation loss was
  `0.55020`. The epoch-40 mean skilled EER used for selection was `0.12298`
  (12.30%).
- The selected checkpoint was
  `/kaggle/working/ckpt_sigresize_baseline_seed42/best_model.pt`, from fine-tune
  **global epoch 35** (fine-tune phase epoch 30), with mean validation skilled EER
  `0.1045` (10.45%) and validation loss `0.5351`. The selected EER is the mean over
  the configured 20 random N=3 validation draws.
- At epoch 40, `zero_loss_batches=0`, `zero_effective_loss_batches=0`,
  `batches_without_useful_gradient=0`, and `effective_updates=25`. This indicates
  the shown final epoch performed its 25 optimizer updates; the run did not merely
  emit empty-batch logs. `hard_negative_bank_used=0` is expected because the
  optional hard-negative bank was disabled.
- `train.records_seen=1800` across 25 batches corresponds to 72 records per batch
  for P/K/F=12/4/2. Validation saw all 3,215 manifest rows in 51 batches.

The training loss is much lower than validation loss, and the final-epoch training
positive/negative distances (`0.432` / `0.868`) are more separated than validation's
(`0.730` / `0.481`). This is a substantial train-validation generalization gap and
is consistent with overfitting or a harder/different validation distribution; by
itself it does not prove which cause dominates. The epoch-40 EER being worse than
the selected global-epoch-35 EER shows why best-validation checkpoint selection
matters.

This log establishes a **completed training run and a checkpoint selected by the
configured validation metric**. It does not establish that the model meets the
requested test targets (`FAR < 1%`, `FRR < 10%`), nor does a 10.45% validation EER
alone determine the test EER or FAR/FRR at the final threshold. The pasted log
includes the post-training multi-reference evaluation JSON; its results are below.
Treat the checkpoint as a research baseline, not as approved/production-ready.

### Checkpoint selection and multi-reference evaluation

During training, the validation embedding pass is deterministic: the model is in
evaluation mode, loading is not shuffled, and validation has no augmentation. For
each epoch, the trainer computes validation skilled EER 20 times using three
randomly selected genuine references per writer, then averages those EER values for
checkpoint selection. It does not average 20 independently trained models. The
selection seed is
`base_seed + references*100000 + repeat`; for this run the base seed is 42 and
`references=3`. Random-impostor pairs are not used to select the checkpoint.

#### Why this run uses random references, not medoid

This is a protocol choice, not a claim that medoid is always wrong. The requested
evaluation was to repeat random reference draws and report their mean and spread.
Uniform random enrollment directly answers: *how much does verification change
when a claimed writer's available genuine references differ?* It exposes enrollment
variability instead of returning the score for one specially selected set.

Medoid selection answers a different question: it chooses signatures judged central
to a writer's available genuine examples, based on their embeddings. It can be a
valid deployment policy if the real system will deliberately curate representative
references, but it does not measure the variation from arbitrary reference draws.
The v4 notebook therefore uses random references both when selecting a checkpoint
and in the final evaluation, so those two stages assess the same enrollment policy.
The historical corrected-v2 run used medoid references and its results must not be
combined with, or described as, v4 random-enrollment results.

There is an additional evaluation caveat in the repository's medoid implementation:
`enroll_and_build_queries` supplies all genuine embeddings for a writer to
`medoid_order`, then removes the selected references from the genuine query list.
Consequently, embeddings of signatures later scored as genuine queries helped
determine which references were selected. This is query-informed (transductive)
reference selection and can make medoid EER optimistic compared with enrollment
chosen without access to queries. It is not model-training leakage or use of
forgery labels, but it means the historical 5.90% should not be treated as a clean
like-for-like baseline against random enrollment. A leakage-controlled medoid
comparison would need a fixed enrollment pool defined independently of the query
pool, with medoid selection restricted to that pool.

#### What is deterministic, and what is random

“Random draw” here means the reference images are selected by seeded pseudorandom
sampling without replacement; it does not mean an uncontrolled or different draw on
every rerun. The evaluator fixes the model in `eval()` mode, disables augmentation,
uses non-shuffled data loading, and computes embeddings once per validation/test
split. For a fixed checkpoint, manifest order, device/runtime, and seed, those
embeddings and reference draws are intended to be repeatable. Randomness in this
evaluation protocol is the enrollment selection; the seed does not select different
models or resample the dataset rows. This describes deterministic protocol choices;
it is not a promise of bit-for-bit identical floating-point results across different
GPU models, software stacks, or numerical kernels.

The common draw seed is `42 + N*100000 + repeat`, with repeat numbered 0 through
19. The evaluation adds an offset of `1,000,000,000` for test, separating its
enrollment draws from validation. The exact draw-seed ranges are:

| References N | Validation seeds | Test seeds |
|---:|---:|---:|
| 1 | 100042–100061 | 1000100042–1000100061 |
| 2 | 200042–200061 | 1000200042–1000200061 |
| 3 | 300042–300061 | 1000300042–1000300061 |

Checkpoint selection uses the same N=3 validation seeds (300042–300061) at every
epoch. Reusing the same seeded enrollment draws across candidate checkpoints makes
their validation EERs more comparable: the enrollment sample changes between
repeats, but not between epochs for the same repeat. Within each draw, the evaluator
derives a seeded selection for each writer in sorted writer order and samples that
writer's genuine record indices without replacement. Thus the same run inputs
reproduce the same reference assignments; changing the manifest rows/order or the
seed changes those assignments.

After the best checkpoint is selected, `training.evaluate_multiref` embeds the
validation and test records with `model.eval()` and deterministic, non-shuffled
loading. For each of N=1, 2, and 3 references it repeats random enrollment 20 times:

1. Choose N genuine samples of each claimed writer uniformly without replacement.
2. Exclude those reference images from that writer's genuine query set. Every other
   genuine of that writer is a genuine query; each mapped target forgery is a
   skilled query.
3. Build random-impostor queries from genuine samples of other writers, excluding
   all writers' enrolled references. The query is scored against the claimed
   writer's reference set.
4. Compute the mean cosine similarity between a query embedding and its N reference
   embeddings. The script does not use a query as one of its own references.
5. Report skilled-forgery and random-impostor EER separately, per dataset and pooled.
   Each metric includes mean and standard deviation across the 20 draws; the report
   also includes metrics over concatenated draw scores.

The seed policy is shared by checkpoint selection and evaluation. Validation uses
`base_seed + N*100000 + repeat`; test uses the same formula plus `1,000,000,000`
so test draws are deterministic but distinct from validation draws.

For each N, threshold calibration uses **validation only**. The evaluator finds a
threshold that meets the requested 1% FAR separately for skilled and random scores,
then uses the more conservative (maximum) threshold so both validation FARs are at
or below the target. That threshold is applied unchanged to test. The report gives
test skilled FAR, random FAR, and FRR at that fixed threshold and flags whether the
1% FAR / 10% FRR goals were met. `target_frr=0.10` is a reported goal, not the
threshold-selection rule. Test EER is descriptive and is not used to pick the
checkpoint or calibrate the threshold. Calibration is pooled across datasets for
each N; the resulting single threshold is also used for every per-dataset test
report, rather than choosing an easier threshold separately for each corpus. The
full evaluation JSON is embedded in the supplied training log. The tables below
separate the per-draw mean/spread from operating rates at each N's validation-only
threshold.

#### Pooled results for each reference count

EER columns show the **mean ± standard deviation over 20 enrollment draws**.
FAR/FRR columns are the mean per-draw rates at the threshold calibrated on
validation for that same N. All values are percentages.

| N | Validation threshold | Validation skilled/random FAR | Validation FRR | Test skilled EER | Test random EER | Test skilled/random FAR | Test FRR |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.930856 | 1.00% / 0.07% | 55.68% | 11.06 ± 0.94% | 3.14 ± 0.37% | 1.31% / 0.02% | 55.47% |
| 2 | 0.915478 | 1.00% / 0.08% | 49.78% | 9.71 ± 0.56% | 2.63 ± 0.42% | 1.49% / 0.02% | 49.13% |
| 3 | 0.909887 | 1.00% / 0.07% | 48.65% | 9.31 ± 0.46% | 2.40 ± 0.35% | 1.49% / 0.02% | 47.40% |

For N=3, the metrics over concatenated draw scores are pooled test skilled EER
9.31%, random EER 2.45%, skilled FAR 1.493%, random FAR 0.020%, and FRR 47.403%.
The report's target flags are the same for N=1, 2, and 3: **test skilled FAR
target failed, random FAR target passed, and FRR target failed**. A lower EER with
more references is an improvement in the score-distribution summary, but it does
not make the chosen 1%-FAR operating point meet the FRR target.

These are two different operating-point views: the FAR/FRR table uses a threshold
chosen on validation to target 1% FAR, while each EER is calculated at its own
closest-FAR/FRR-balance threshold. At that EER point, FAR and FRR are approximately
the reported EER (exact rates can differ slightly because scores are discrete).
The evaluator's JSON keeps the EER values but does not save the EER thresholds or
the exact FAR/FRR pair at those thresholds. Thus the EERs here are descriptive
test-set measurements, not validation-calibrated deployment thresholds.

#### Test results by dataset at N=3

These are per-draw mean EERs (± standard deviation), plus per-draw mean FAR/FRR at
the single pooled validation-calibrated N=3 threshold (`0.909887`). Values are
percentages.

| Test dataset | Skilled EER | Random EER | Skilled FAR | Random FAR | FRR |
|---|---:|---:|---:|---:|---:|
| BHSig260 | 4.32 ± 0.49% | 1.58 ± 0.16% | 0.72% | 0.02% | 41.76% |
| CEDAR | 11.17 ± 3.36% | 3.23 ± 1.28% | 1.67% | 0.00% | 28.63% |
| SigResize | 15.77 ± 0.86% | 3.19 ± 0.47% | 2.46% | 0.02% | 61.04% |

SigResize is the weakest test source for skilled/mapped-forgery EER at N=3, and
its FAR/FRR at the shared threshold is also poor. BHSig260 is substantially
stronger. Therefore SigResize contributes to the pooled difficulty, but this
single run does not prove that it alone caused the difference from the historical
5.90%. CEDAR also has weaker skilled EER than BHSig260 and has a small test cohort.

The test N=3 aggregate contains 23,140 genuine queries, 34,960 mapped-forgery
queries, and 1,411,540 random-impostor pairs **across the 20 repeated draws**;
repeated-draw rows are not independent new signers or independent test sets.

#### Result against the stated operating targets

The selected checkpoint is **not ready to be claimed as meeting the requested
operating targets**. Validation calibration achieves about 1% skilled FAR, but the
associated validation FRR is 48.65% at N=3. Applied unchanged, test N=3 has 1.49%
skilled FAR and 47.40% FRR. Both test values miss the requested `<1% FAR` and
`<10% FRR` limits. Random-forgery FAR is very low, but skilled/mapped-forgery
verification and genuine acceptance remain the limiting behavior.

#### Why a v4 EER near 10% could differ from the historical 5.90%

The change cannot be assigned to a single cause from the headline EER. The compared
numbers use different protocols and, likely, different evaluation populations:

1. **Enrollment policy and count changed.** The historical 5.90% was at N=2 with
   medoid references. V4 checkpoint selection uses the mean of 20 random N=3
   validation draws; final evaluation reports random N=1, 2, and 3. Random draws
   can include atypical examples that a central medoid selection avoids. Increasing
   N does not guarantee a lower EER because reference sets, aggregation, and score
   distributions differ.
2. **The old medoid evaluation can be optimistic.** The medoid code chooses from all
   genuine samples in the evaluated split, including samples later used as genuine
   queries. This query-informed selection is one reason the old medoid result may
   look better than random enrollment. It has not been measured how many EER points
   this contributes.
3. **The evaluation population changed.** Historically SigResize was train-only;
   validation/test contained BHSig260 and CEDAR. V4 places 17 SigResize writers in
   each of validation and test, and their source image style and score distribution
   now contribute to the pooled metric. Inspect per-dataset metrics to determine
   whether SigResize is the weak slice; the pooled EER alone cannot answer that.
4. **The training data changed too.** The earlier corrected-v2 loader excluded
   SigResize forgeries whose targets were then marked unverified, while retaining
   SigResize genuine training examples. V4's manifest maps SigResize simple and
   skilled categories to target writers and the loader admits those forgeries as
   training negatives. This changes the training examples and relies on the
   folder-class-to-genuine-writer mapping convention described above.
5. **Checkpoint-selection protocols differ.** The old run used two medoid references
   and stopped after stale validation epochs; the v4 notebook uses three random
   references, 20 validation draws, and `patience=0` (no early stopping), allowing
   all configured epochs while saving the best validation-EER checkpoint. Selecting
   among more epochs can also increase adaptation to validation, though it does not
   by itself prove why test EER changed.

The validation-only target-FAR threshold does **not** cause EER to change: EER is
computed from the score distributions, not from the selected operating threshold.
The threshold affects FAR and FRR at that operating point.

For diagnosis, first read the v4 evaluation JSON and identify which number is near
10%: validation or test, N=1/2/3, and per-draw mean or concatenated-draw aggregate.
Then inspect the same N's per-dataset rows, especially SigResize, and compare the
draw standard deviation. To isolate reference-selection effects, evaluate one fixed
checkpoint, split, and writer population at the same N with both random and medoid
selection; for a fair medoid comparison, choose medoids only from an enrollment pool
that is disjoint from all query samples. To isolate SigResize's contribution to the
pooled metric, compare pooled and BHSig260/CEDAR-only scores for the same checkpoint
and exact test queries. Do not infer either cause from the pooled 10% alone.

The principal evaluation command constructed by the notebook is equivalent to:

```bash
python -m training.evaluate_multiref \
  --checkpoint /kaggle/working/ckpt_sigresize_baseline_seed42/best_model.pt \
  --manifest /kaggle/input/datasets/yogeshbaral/datasetafterincludingsigresize/manifest_sigresize_split_v4.csv \
  --image-root /kaggle/input/datasets/yogeshbaral/datasetafterincludingsigresize \
  --already-preprocessed --image-height 256 --image-width 512 \
  --reference-counts 1,2,3 --repeats 20 --seed 42 \
  --target-far 0.01 --target-frr 0.10 --device cuda --batch-size 32 --workers 2
```

The actual manifest/checkpoint paths are resolved by notebook cells and may differ
if Kaggle attaches the archive rather than an extracted tree; the evaluator receives
those resolved paths. Its JSON report is written under
`/kaggle/working/reports/eval_seed42_multiref.json`. For each reference count the
report distinguishes (a) the mean and standard deviation of per-draw metrics and
(b) metrics computed over scores concatenated across draws. These answer different
questions: the former shows enrollment-draw variability, while the latter is a
pooled summary over repeated scores. Random impostor pairs are numerous, and their
query dataset is assigned by the claimed/target writer for source-level breakdown.

### Verification completed before Kaggle

- The v4 split audit reports zero writer overlaps and zero target-split mismatches.
- The ZIP has the same v4 manifest as the standalone CSV and includes every
  referenced image path.
- The full test suite passed: 295 tests against the committed v4 tree.
- Both Kaggle notebooks parsed as valid notebook JSON; Python syntax was checked in
  all 13 code cells after excluding IPython shell/magic lines.
- The linked notebook was checked to use the exact Kaggle input path, the pushed
  source branch, `training.train_siamese`, and `training.evaluate_multiref`, with no
  old corrected-v2 manifest reference.

### Files changed for the v4 preparation

The two commits changed these project files:

- Data protocol: [split_sigresize.py](training/split_sigresize.py),
  [verify_data.py](training/verify_data.py), the
  [v4 manifest](training_clean/manifest_sigresize_split_v4.csv), and its
  [audit](training_clean/manifest_sigresize_split_v4_audit.json).
- Sampling/training: [train_siamese.py](training/train_siamese.py),
  [protocol.py](training/protocol.py), [fusion.py](scoring/fusion.py), and
  [reference_selection.py](scoring/reference_selection.py).
- Evaluation: [evaluate_multiref.py](training/evaluate_multiref.py).
- Tests: [test_split_sigresize.py](tests/test_split_sigresize.py),
  [test_verify_data.py](tests/test_verify_data.py),
  [test_train_siamese.py](tests/test_train_siamese.py),
  [test_reference_selection.py](tests/test_reference_selection.py), and
  [test_evaluate_multiref.py](tests/test_evaluate_multiref.py).
- User-facing files: [README.md](README.md),
  [notebook8d4ff242d2.ipynb](notebook8d4ff242d2.ipynb), and
  [signature-verification-3-dataset.ipynb](training/signature-verification-3-dataset.ipynb).
- The image ZIP is deliberately not tracked; it is a separate Kaggle upload.

## What was there before

An earlier recorded seed-42 checkpoint used the legacy `manifest_clean.csv` and was
selected at epoch 30. Its historical report recorded validation skilled EER of
9.00%, test skilled EER of 9.21%, test skilled FAR of 4.75%, test FRR of 17.21%,
and skilled AUC of 0.9685.

That old test report counted 1,706 skilled-forgery queries. The corrected evaluation
counts 1,034: 672 SigResize test forgeries were excluded from that historical
corrected-v2 evaluation because their target signers were then unverified. Therefore,
the lower corrected-v2 EER and FRR are promising, but they cannot be attributed
solely to model improvement or compared as if the test examples and labels were
unchanged. The old and corrected-v2 test FARs also differ: 4.75% historically versus
5.32% at the corrected-v2 validation-EER threshold.

Before the corrected-v2 run, the project needed a reliable data contract as well as a
training result: the datasets had different source conventions, the preprocessing
paths did not all use the same dimensions, and SigResize forgery-to-target semantics
were not supported by independent evidence. A raw folder name or filename match
alone was not enough to validate those targets.

## What was done to reach the historical corrected-v2 result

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

## Historical corrected-v2 results (not v4)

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

## What can and cannot be concluded from the historical corrected-v2 run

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
- These values describe the historical corrected-v2 run only. The v4 manifest now
  includes target-mapped SigResize forgeries and has a different split; evaluate that
  run independently and do not compare it as though its examples or label policy
  were identical.
