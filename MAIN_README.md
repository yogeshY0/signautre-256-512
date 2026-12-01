# Offline Signature Verification

This guide describes the project pipeline and the Stage 3 implementation added
for deep metric learning. The project is intended to compare cheque signatures
using learned image embeddings; it is not, by itself, a production fraud
decision system.

## Pipeline status

| Stage | Responsibility | Status |
| --- | --- | --- |
| 1. Signature extraction | Detect and crop signatures from cheque images, currently upstream (for example, YOLO). | Upstream |
| 2.1 Artifact cleaning | Remove stamps, lines, and noise from the crop. | Upstream |
| 2.2 Image preprocessing | Preserve grayscale stroke intensity, normalize to dark ink on white, crop around ink, resize without stretching, and normalize for the model. | Implemented in [`preprocessing/signature_preprocessing.py`](./preprocessing/signature_preprocessing.py) |
| 3. Deep metric learning | Train a ConvNeXt-Tiny encoder to map signatures into an embedding space. | Implemented in [`training/stage3_metric_learning.py`](./training/stage3_metric_learning.py) and [`training/train_siamese.py`](./training/train_siamese.py) |
| 4. Scoring and verification | Compare embeddings with cosine similarity and evaluate a policy on representative data. | Similarity helper implemented; thresholds and deployment evaluation require project data |

The Stage 2 output expected by Stage 3 is a 384 px wide, 192 px high grayscale
image (`H x W = 192 x 384`, `target_size = (width, height) = (384, 192)`) with
dark ink on a white background. Grayscale intensity is retained to represent
stroke pressure and ink flow. The preprocessing module converts this to an
ImageNet-normalized PyTorch tensor in `C x H x W` order: 3 channels, 192 high,
384 wide. Keep the same preprocessing options for training and inference.

## Environment setup

The development environment was created with Python 3.11 in the repository's
`.venv`:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

In VS Code, select `.venv/bin/python` as the workspace interpreter. The
dependencies are listed in [`requirements.txt`](./requirements.txt): PyTorch,
torchvision, timm, OpenCV, scikit-learn, and Albumentations.

Use `--device auto` to select CUDA when available and CPU otherwise. An MPS
device can be selected explicitly with `--device mps` on Apple Silicon, but the
installed PyTorch build crashed during an MPS ConvNeXt forward-pass check.
Use CPU unless MPS is confirmed to work on the local macOS/PyTorch combination.
The first pretrained run may download ConvNeXt weights.

## Stage 3 implementation

### Model and embeddings

- Backbone: `convnext_tiny` from timm, initialized with ImageNet weights by
  default.
- Projection head: `Linear → LayerNorm → ReLU → Dropout → Linear`.
  LayerNorm is used because signer-structured PK batches make batch statistics
  less reliable; it behaves identically in training and inference.
- Embedding: 512 dimensions, L2-normalized.
- `SiameseSignatureModel.compare(reference, query)` returns pairwise cosine
  similarities. Similarity is not a calibrated probability.

### Sampling and loss

Training batches are signer-balanced: sample `P` signers, `K` genuine samples
per signer, and up to `F` skilled forgeries that imitate each signer. Genuine
signatures are anchors and positives. Genuine signatures from other signers
and skilled forgeries of the same signer are negatives; forgeries are never
anchors or positives.

The loss computes pairwise Euclidean distances over normalized embeddings.
Warm-up uses semi-hard negative mining; fine-tuning uses batch-hard mining.
The training output reports loss, mean selected positive and negative
distances, and the fraction of active triplets.

The default `--negative-loss-mode baseline` preserves the original triplet loss,
where skilled and random negatives share one pool. The opt-in `separate` mode
mines skilled-forgery negatives (same target signer) and random-impostor
negatives (genuine samples from other signers) independently, then combines
their losses using `--skilled-loss-weight` and `--random-loss-weight`. If a
batch has no examples for one category, that category is omitted for that
batch and its available-anchor diagnostic is zero; it is not substituted with
the other category.

Hard-negative mining is an additional opt-in for `separate` mode. It periodically
embeds only records explicitly marked `train`, then caches the closest same-target
forgeries and closest different-signer genuine signatures for each signer. These
cached candidates are compared against current genuine batch anchors; validation
and test images are never used to build or refresh the bank. The training log
reports available and mined anchor counts by category, and checkpoints record the
mining settings and the bank refresh epoch/candidate counts.

### Two training phases

Defaults follow the architecture plan:

1. Warm-up: freeze ConvNeXt, train the projection head for 5 epochs with
   semi-hard mining and learning rate `1e-3`.
2. Fine-tune: unfreeze the last two ConvNeXt stages for 40 epochs with
   batch-hard mining and learning rate `1e-4`.

The default batch uses 12 signers, 4 genuine signatures per signer, and up to
2 skilled forgeries per signer. Adjust epochs, batch composition, and device
for the dataset and available hardware. The best checkpoint is selected by
signer-disjoint validation skilled-forgery EER by default; `--select-by loss`
selects by batch-hard validation loss instead.

## Dataset manifest

The repository does not include signature images. Stage 3 uses the corrected
manifest schema:

| Column | Meaning |
| --- | --- |
| `image_path` | Path to an image; absolute or relative to `--image-root` (or the manifest directory when no root is provided). |
| `dataset` | Dataset identifier, such as `CEDAR`, `BHSig260`, or `SigResize`. |
| `split` | `train`, `val` (or `validation`), or `test`. |
| `is_forgery` | `true`/`false` or `1`/`0`. |
| `signer_id` | Globally unique writer ID for a genuine sample; blank for a forgery. |
| `target_signer_id` | Writer being imitated, populated only when the mapping is supported. |
| `target_mapping_status` | `verified`, `unverified`, or `unknown` for forgery rows. |
| `label_source` | Source of the genuine/forgery label. |
| `mapping_evidence` | Evidence supporting the forgery target mapping. |

Genuine rows require a nonempty `signer_id`. A forgery is assigned to a target
writer only when `target_mapping_status` is `verified`, `target_signer_id` is
nonempty, and that writer has genuine samples in the same split. In this
manifest, `verified` means supported by the published dataset protocol; it does
not claim original per-image provenance verification. Unverified, unknown, and
malformed forgery mappings are excluded from this training pipeline rather than
being guessed or treated as random negatives. Writer IDs must be globally unique
across datasets, and writer identities must remain disjoint across splits.

Keep signers disjoint across train, validation, and test. Test rows are not
used to train or validate; they are checked for signer overlap. The loader
requires at least one train row and one validation row. Training needs enough
signers with the requested number of genuine images per batch. Validation
requires at least two distinct signers with two genuine images each.

By default, the manifest points to upstream Stage 2.1 output images, and the
dataset applies the project's Stage 2.2 preprocessing path. The path preserves
grayscale intensity rather than reducing pixels to two levels and whitens the
estimated paper background to 255. It assumes dark signatures on a white or
whitish background; the legacy `--ink` option remains accepted for compatibility
but is ignored. If files are already preprocessed grayscale images at the requested
dimensions, pass `--already-preprocessed`. The training CLI defaults to 256 x 512 (H x W); set
`--image_height` and `--image_width` explicitly when using a different supported size.

### Public-dataset preprocessing (black and white)

Public datasets are prepared once with `python -m preprocessing.build_manifests`
(per-dataset signer splits in `data/manifests/`, merged into `data/manifest.csv`) and
`python -m preprocessing.preprocess_dataset` (writes `data/processed/`). This step
writes pure black-and-white (0/255) 192 x 384 PNGs by default, because BHSig260 is
already binary; pass `--grayscale` to keep grayscale strokes. Training and inference
must use matching preprocessing.

## Train

From the activated environment:

```bash
python -m training.train_siamese \
  --manifest data/manifest.csv \
  --output-dir checkpoints/stage3
```

The script saves the best checkpoint to
`checkpoints/stage3/best_model.pt`. The checkpoint contains model weights,
embedding dimension, validation loss, epoch and phase, seed, and preprocessing
settings, plus the loss mode and weights, margin, batch composition, and mining
settings.

Useful options:

```text
--image-root PATH                 Base directory for relative image paths
--device auto|cpu|cuda|mps        Compute device (auto: CUDA, otherwise CPU)
--ink auto|light|dark             Legacy compatibility option; ignored
--already-preprocessed            Use fixed-size grayscale inputs (default HxW 256x512)
--no-pretrained                   Initialize ConvNeXt without pretrained weights
--phase1-epochs N                 Warm-up epochs (default 5)
--phase2-epochs N                 Fine-tuning epochs (default 40)
--signers-per-batch N             P (default 12)
--genuine-per-signer N            K (default 4)
--forgeries-per-signer N          F (default 2)
--margin FLOAT                    Triplet margin (default 0.3)
--negative-loss-mode MODE         baseline (default) or separate
--skilled-loss-weight FLOAT       Skilled loss weight (default 1.0)
--random-loss-weight FLOAT        Random loss weight (default 1.0)
--hard-negative-mining            Enable train-only mining (requires separate mode)
--hard-mining-top-k N             Cached candidates per signer/category (default 5)
--hard-mining-refresh-epochs N    Refresh interval (default 5)
--hard-mining-start-epoch N       First refresh after this global epoch (default 1)
--workers N                       DataLoader workers (default 0)
--seed N                          Random seed (default 42)
```

For repeatable training, keep the seed, manifest, preprocessing flags, device, and
software versions unchanged. CPU and supported CUDA runs enable deterministic Torch
algorithms; MPS does not guarantee bit-for-bit reproducibility, so use `--device cpu`
when exact reruns are required. Evaluation itself is deterministic for a fixed
checkpoint and matching preprocessing options.

For example, to run a quick CPU trial without downloading ImageNet weights:

```bash
python -m training.train_siamese \
  --manifest data/manifest.csv \
  --output-dir checkpoints/stage3-smoke \
  --device cpu \
  --no-pretrained \
  --phase1-epochs 1 \
  --phase2-epochs 0
```

The trial still requires a valid manifest and enough samples for the selected
batch sizes.

## Tests and checks

Run the focused unit tests:

```bash
python -m unittest discover -s tests -t .
```

The tests cover manifest signer-split validation, P-K batch composition,
skilled-forgery negatives, semi-hard loss, and invalid triplet batches. During
implementation, all five tests passed, the training CLI started, and a
synthetic dataset completed a one-epoch warm-up and a one-epoch fine-tuning
run, saving a checkpoint. A separate CPU forward-pass check produced a
unit-normalized 512-dimensional embedding.

These are implementation checks only. Synthetic data does not establish
signature-recognition quality, select operating thresholds, or replace a
signer-disjoint evaluation on representative real signatures.

## Before using real data or deployment

1. Prepare and review genuine and, where available, skilled-forgery labels.
   Verify that forgery `signer_id` values identify the imitated signer.
2. Split by signer (and by acquisition session/scanner where feasible) before
   training. Never tune on the test set.
3. Check upstream signature crops for clipped strokes and choose the correct
   ink polarity.
4. Train on real data, inspect validation loss and embedding diagnostics, and
   compare performance separately for genuine, random-forgery, and
   skilled-forgery queries.
5. Select thresholds on validation data. Report FAR/FRR and signer-level
   uncertainty on an untouched test set before considering any operating
   policy.
6. Treat cosine similarity as a score, not a probability or proof of
   authenticity. Use human review and institution-approved decision policies.

For the full pipeline design, evaluation protocol, and scoring-policy
discussion, see [`offline_signature_verification_architecture.md`](./docs/offline_signature_verification_architecture.md).
