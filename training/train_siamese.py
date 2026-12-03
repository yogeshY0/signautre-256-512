"""Train the Stage 3 ConvNeXt-Tiny signature embedding model."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shlex
import sys
import time
import warnings
from pathlib import Path
from typing import Literal, Sequence

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from training.augment import SignatureAugment
from scoring.reference_selection import MODES
from training.protocol import reference_draw_seed, skilled_eer, skilled_frr_at_far
from training.stage3_metric_learning import (
    HardNegativeBank,
    PKBatchSampler,
    SignatureDataset,
    SignatureRecord,
    SiameseSignatureModel,
    build_hard_negative_bank,
    embed_records,
    load_manifest,
    separate_negative_triplet_loss,
    triplet_loss,
)


def _device_from_argument(value: str) -> torch.device:
    if value != "auto":
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    *,
    mining: Literal["semi-hard", "batch-hard"],
    margin: float,
    negative_loss_mode: Literal["baseline", "separate"] = "baseline",
    skilled_loss_weight: float = 1.0,
    random_loss_weight: float = 1.0,
    hard_negative_bank: HardNegativeBank | None = None,
    optimizer: torch.optim.Optimizer | None = None,
) -> dict[str, float]:
    training = optimizer is not None
    if negative_loss_mode == "baseline" and hard_negative_bank is not None:
        raise ValueError("hard-negative mining requires separate negative-loss mode")
    if not training and hard_negative_bank is not None:
        raise ValueError("validation loss cannot use a training hard-negative bank")
    model.train(training)
    totals: dict[str, float] = {}
    category_totals: dict[str, float] = {}
    category_anchor_totals: dict[str, float] = {}
    observed_category_metrics: set[str] = set()
    count_metrics = {
        "anchors_with_skilled",
        "anchors_with_random",
        "active_skilled_triplets",
        "active_random_triplets",
        "anchors_with_mined_skilled",
        "anchors_with_mined_random",
    }
    category_metrics = {
        "loss_skilled": "anchors_with_skilled",
        "mean_negative_skilled": "anchors_with_skilled",
        "active_fraction_skilled": "anchors_with_skilled",
        "loss_random": "anchors_with_random",
        "mean_negative_random": "anchors_with_random",
        "active_fraction_random": "anchors_with_random",
    }
    batch_count = 0
    records_seen = 0
    zero_loss_batches = 0
    zero_effective_loss_batches = 0
    batches_without_useful_gradient = 0
    effective_updates = 0
    validation_embeddings: list[torch.Tensor] = []
    validation_signer_ids: list[torch.Tensor] = []
    validation_is_forgery: list[torch.Tensor] = []
    trainable_parameters = (
        [parameter for parameter in model.parameters() if parameter.requires_grad]
        if training
        else []
    )
    if training and not trainable_parameters:
        raise ValueError("training requires at least one trainable model parameter")

    def calculate_loss(
        embeddings: torch.Tensor,
        signer_ids: torch.Tensor,
        is_forgery: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        if negative_loss_mode == "baseline":
            return triplet_loss(
                embeddings,
                signer_ids,
                is_forgery,
                margin=margin,
                mining=mining,
            )
        if negative_loss_mode == "separate":
            return separate_negative_triplet_loss(
                embeddings,
                signer_ids,
                is_forgery,
                margin=margin,
                mining=mining,
                skilled_weight=skilled_loss_weight,
                random_weight=random_loss_weight,
                hard_negative_bank=hard_negative_bank,
            )
        raise ValueError(f"unsupported negative loss mode: {negative_loss_mode}")

    for images, signer_ids, is_forgery in loader:
        images = images.to(device)
        signer_ids = signer_ids.to(device)
        is_forgery = is_forgery.to(device=device, dtype=torch.bool)
        if training:
            optimizer.zero_grad(set_to_none=True)

        with torch.set_grad_enabled(training):
            embeddings = model(images)
        if not torch.isfinite(embeddings).all():
            raise FloatingPointError("model produced non-finite embeddings")
        batch_count += 1
        records_seen += int(images.shape[0])

        if not training:
            validation_embeddings.append(embeddings.detach())
            validation_signer_ids.append(signer_ids.detach())
            validation_is_forgery.append(is_forgery.detach())
            continue

        loss, metrics = calculate_loss(embeddings, signer_ids, is_forgery)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("training produced a non-finite loss")
        if not loss.requires_grad:
            raise RuntimeError("training loss is disconnected from the model graph")

        if loss.detach().item() == 0.0:
            zero_loss_batches += 1
        loss.backward()
        if not any(parameter.grad is not None for parameter in trainable_parameters):
            raise RuntimeError("training loss produced no gradients for trainable parameters")
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            trainable_parameters,
            max_norm=5.0,
        )
        if not torch.isfinite(gradient_norm).item():
            raise FloatingPointError("training produced non-finite gradients")
        if gradient_norm.item() > 0.0:
            optimizer.step()
            effective_updates += 1
        else:
            zero_effective_loss_batches += 1
            batches_without_useful_gradient += 1

        totals["loss"] = totals.get("loss", 0.0) + loss.detach().item()
        for name, value in metrics.items():
            metric_value = value.item()
            if name in category_metrics:
                observed_category_metrics.add(name)
                count_name = category_metrics[name]
                count = metrics[count_name].item()
                if count:
                    category_totals[name] = (
                        category_totals.get(name, 0.0) + metric_value * count
                    )
                    category_anchor_totals[name] = (
                        category_anchor_totals.get(name, 0.0) + count
                    )
            else:
                totals[name] = totals.get(name, 0.0) + metric_value

    if batch_count == 0:
        raise RuntimeError("data loader produced no batches")
    if not training:
        embeddings = torch.cat(validation_embeddings)
        signer_ids = torch.cat(validation_signer_ids)
        is_forgery = torch.cat(validation_is_forgery)
        loss, metrics = calculate_loss(embeddings, signer_ids, is_forgery)
        if not torch.isfinite(loss).item():
            raise FloatingPointError("validation produced a non-finite loss")
        return {
            "loss": float(loss.item()),
            "records_seen": float(records_seen),
            "batches": float(batch_count),
            **{name: float(value.item()) for name, value in metrics.items()},
        }

    if effective_updates == 0:
        raise RuntimeError(
            "training epoch had no effective updates: "
            f"{batch_count} batches, {zero_effective_loss_batches} zero-effective-loss "
            f"batches, {batches_without_useful_gradient} without useful gradients"
        )

    result = {
        name: value if name in count_metrics else value / batch_count
        for name, value in totals.items()
    }
    result.update({
        name: category_totals.get(name, 0.0) / category_anchor_totals.get(name, 1.0)
        for name in observed_category_metrics
    })
    result["batches"] = float(batch_count)
    result["records_seen"] = float(records_seen)
    result["zero_loss_batches"] = float(zero_loss_batches)
    result["zero_effective_loss_batches"] = float(zero_effective_loss_batches)
    result["batches_without_useful_gradient"] = float(
        batches_without_useful_gradient
    )
    result["effective_updates"] = float(effective_updates)
    result["hard_negative_bank_used"] = float(
        totals.get("anchors_with_mined_skilled", 0.0)
        + totals.get("anchors_with_mined_random", 0.0)
        > 0
    )
    return result


def _set_seed(seed: int, device: torch.device) -> None:
    # This must be set before CUDA work starts. It makes cuBLAS reductions
    # deterministic on supported CUDA versions.
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.use_deterministic_algorithms(True)
    elif device.type == "mps":
        warnings.warn(
            "MPS does not guarantee deterministic training; use --device cpu "
            "or a deterministic CUDA setup for repeatable results.",
            RuntimeWarning,
            stacklevel=2,
        )
    else:
        torch.use_deterministic_algorithms(True)


def _improves(candidate: float, best: float) -> bool:
    """Return True when ``candidate`` beats ``best``.

    Both supported selection metrics are error rates, so lower is better. A tie keeps the
    earlier checkpoint, which is the one with fewer epochs behind it, and NaN never wins,
    so a degenerate metric cannot silently replace the best model.
    """
    return candidate < best


def _should_stop_early(stale_epochs: int, patience: int, phase_name: str) -> bool:
    """Return True when the fine-tune phase should end early.

    ``patience == 0`` disables early stopping. Only the fine-tune phase can stop: the
    warmup is short and its metric is noisy while the backbone is still frozen.
    """
    return patience > 0 and phase_name == "fine_tune" and stale_epochs >= patience


def _validation_skilled_eer(
    model: SiameseSignatureModel,
    records: Sequence[SignatureRecord],
    references: int,
    device: torch.device,
    *,
    already_preprocessed: bool,
    image_height: int,
    image_width: int,
    batch_size: int,
    workers: int = 0,
    reference_selection: str = "first",
    reference_repeats: int = 1,
    seed: int = 0,
    ink: str = "auto",
) -> float:
    """Return the skilled-forgery EER on the validation signers.

    Delegates the enrollment and scoring to :func:`training.protocol.skilled_eer`, which
    ``training.evaluate`` is tested against, so checkpoint selection cannot drift from
    the reported metric. Random pairs play no part in the choice, which keeps the
    per-epoch cost to the genuine and skilled queries.

    The call leaves the model in eval mode; ``_run_epoch`` restores train mode on the
    next training epoch.
    """
    embeddings = embed_records(
        model,
        records,
        already_preprocessed=already_preprocessed,
        device=device,
        batch_size=batch_size,
        workers=workers,
        image_height=image_height,
        image_width=image_width,
    )
    if reference_repeats < 1:
        raise ValueError("reference_repeats must be at least 1")
    values = [
        skilled_eer(
            records,
            embeddings,
            references,
            reference_selection=reference_selection,
            seed=reference_draw_seed(seed, references, repeat),
            already_preprocessed=already_preprocessed,
            ink=ink,
            image_height=image_height,
            image_width=image_width,
        )
        for repeat in range(reference_repeats)
    ]
    return float(np.mean(values))


def _validation_frr_at_far(
    model: SiameseSignatureModel,
    records: Sequence[SignatureRecord],
    references: int,
    target_far: float,
    device: torch.device,
    *,
    already_preprocessed: bool,
    image_height: int,
    image_width: int,
    batch_size: int,
    workers: int = 0,
    reference_selection: str = "first",
    ink: str = "auto",
) -> tuple[float, float, float]:
    """Return validation ``(FRR, threshold, achieved FAR)`` at a fixed FAR budget."""
    embeddings = embed_records(
        model,
        records,
        already_preprocessed=already_preprocessed,
        device=device,
        batch_size=batch_size,
        workers=workers,
        image_height=image_height,
        image_width=image_width,
    )
    return skilled_frr_at_far(
        records,
        embeddings,
        references,
        target_far,
        reference_selection=reference_selection,
        already_preprocessed=already_preprocessed,
        ink=ink,
        image_height=image_height,
        image_width=image_width,
    )


def _refresh_hard_negative_bank(
    model: SiameseSignatureModel,
    train_records: Sequence[SignatureRecord],
    signer_to_index: dict[str, int],
    device: torch.device,
    *,
    already_preprocessed: bool,
    image_height: int,
    image_width: int,
    batch_size: int,
    workers: int,
    top_k: int,
) -> HardNegativeBank:
    """Refresh mined candidates from training records only."""
    if any(record.split.lower() != "train" for record in train_records):
        raise ValueError("hard-negative mining input must contain training records only")
    embeddings = embed_records(
        model,
        train_records,
        already_preprocessed=already_preprocessed,
        device=device,
        batch_size=batch_size,
        workers=workers,
        image_height=image_height,
        image_width=image_width,
    )
    return build_hard_negative_bank(
        train_records,
        embeddings,
        signer_to_index,
        top_k=top_k,
    ).to(device)


def _require_existing_images(*groups: Sequence[SignatureRecord]) -> None:
    """Fail at startup with the offending paths instead of mid-epoch inside a worker.

    ``load_manifest`` resolves relative paths from ``--image-root`` or the manifest's
    own folder, so a wrong root shows up here as a list of resolved paths to compare.
    """
    missing = [
        record.image_path
        for group in groups
        for record in group
        if not record.image_path.is_file()
    ]
    if missing:
        preview = "\n".join(f"  {path}" for path in missing[:5])
        raise FileNotFoundError(
            f"{len(missing)} manifest image(s) do not exist, e.g.:\n{preview}\n"
            "Relative paths are resolved from --image-root, or from the manifest's "
            "folder when --image-root is omitted."
        )


def _filter_train_datasets(
    records: Sequence[SignatureRecord], requested: Sequence[str] | None
) -> list[SignatureRecord]:
    """Keep only training rows from the requested source corpora.

    Used for the source-corpus ablation: ``--train-datasets BHSig260,CEDAR`` trains without
    SigResize. Validation and test are never passed through here, because an ablation that
    also changed the evaluation set would not be comparable to the baseline run.

    Filtering is whole-signer: each signer belongs to exactly one corpus, so a signer's
    images are never split across the filtered and unfiltered sets. A signer spanning two
    corpora would break that assumption, so it is reported rather than silently kept.

    Args:
        records: Training rows only.
        requested: Corpus names to keep, or ``None``/empty for "keep everything".

    Raises:
        ValueError: An unknown corpus name or a signer spanning two corpora. An empty
            ``records`` list also fails, because no corpus name can be available then.
    """
    wanted = [name.strip() for name in (requested or []) if name.strip()]
    if not wanted:
        return list(records)

    available = sorted({record.dataset for record in records if record.dataset})
    unknown = [name for name in wanted if name not in available]
    if unknown:
        raise ValueError(
            f"--train-datasets: unknown dataset(s) {unknown}; available: {available}"
        )

    keep = set(wanted)
    kept = [record for record in records if record.dataset in keep]

    signer_datasets: dict[str, set[str]] = {}
    for record in kept:
        signer_datasets.setdefault(record.signer_id, set()).add(record.dataset)
    mixed = {signer: sorted(names) for signer, names in signer_datasets.items() if len(names) > 1}
    if mixed:
        raise ValueError(f"--train-datasets: signers span multiple datasets: {mixed}")
    return kept


def _validation_loss_records(
    records: Sequence[SignatureRecord],
) -> list[SignatureRecord]:
    """Keep all validation rows whose writer can form genuine positive pairs."""
    if not records:
        raise ValueError("validation loss requires validation records")
    invalid_splits = {
        record.split.lower()
        for record in records
        if record.split.lower() not in {"val", "validation"}
    }
    if invalid_splits:
        raise ValueError(
            "validation loss accepts validation records only; "
            f"found splits {sorted(invalid_splits)}"
        )

    genuine_counts: dict[str, int] = {}
    for record in records:
        if not record.is_forgery:
            if not record.signer_id:
                raise ValueError("validation genuine records require signer_id")
            genuine_counts[record.signer_id] = (
                genuine_counts.get(record.signer_id, 0) + 1
            )
        elif (
            record.target_mapping_status.strip().lower() != "verified"
            or not record.target_signer_id.strip()
            or record.signer_id != record.target_signer_id.strip()
        ):
            raise ValueError(
                "validation forgeries require a verified mapping and matching target ID"
            )

    eligible_writers = {
        signer_id for signer_id, count in genuine_counts.items() if count >= 2
    }
    if len(eligible_writers) < 2:
        raise ValueError(
            "validation triplet loss requires two writers with at least two genuine records"
        )
    return [record for record in records if record.signer_id in eligible_writers]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument(
        "--train-datasets",
        default=None,
        help=(
            "Comma-separated source corpora to train on, e.g. BHSig260,CEDAR. "
            "Filters TRAIN rows only; validation and test always keep every corpus."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints/stage3"))
    parser.add_argument("--device", default="auto", help="auto, cpu, mps, or cuda")
    parser.add_argument("--ink", choices=("auto", "light", "dark"), default="auto")
    parser.add_argument(
        "--already-preprocessed",
        action="store_true",
        help="Input files are already fixed-size Stage 2 grayscale images",
    )
    parser.add_argument("--image_height", type=int, default=256)
    parser.add_argument("--image_width", type=int, default=512)
    parser.add_argument(
        "--pooling-mode",
        choices=("global", "spatial-pyramid"),
        default="global",
        help="Embedding pooling; spatial-pyramid adds coarse 2x2 feature layout",
    )
    parser.add_argument(
        "--init-backbone-checkpoint",
        type=Path,
        help="Initialize ConvNeXt backbone weights from a Stage 3 checkpoint",
    )
    parser.add_argument("--no-pretrained", action="store_true")
    parser.add_argument("--phase1-epochs", type=int, default=5)
    parser.add_argument("--phase2-epochs", type=int, default=40)
    parser.add_argument("--signers-per-batch", type=int, default=12)
    parser.add_argument("--genuine-per-signer", type=int, default=4)
    parser.add_argument("--forgeries-per-signer", type=int, default=2)
    parser.add_argument(
        "--negative-loss-mode",
        choices=("baseline", "separate"),
        default="baseline",
        help="Keep the combined baseline loss or separate skilled and random negatives",
    )
    parser.add_argument("--skilled-loss-weight", type=float, default=1.0)
    parser.add_argument("--random-loss-weight", type=float, default=1.0)
    parser.add_argument(
        "--hard-negative-mining",
        action="store_true",
        help="Mine separate skilled/random candidates from train rows only",
    )
    parser.add_argument("--hard-mining-top-k", type=int, default=5)
    parser.add_argument("--hard-mining-refresh-epochs", type=int, default=5)
    parser.add_argument(
        "--hard-mining-start-epoch",
        type=int,
        default=1,
        help="First refresh is after this global epoch; the bank is used next epoch",
    )
    parser.add_argument(
        "--balance-datasets",
        action="store_true",
        help=(
            "Give every source corpus an equal share of signers in each batch. "
            "Off by default; only enable it if the ablation shows it helps."
        ),
    )
    parser.add_argument("--margin", type=float, default=0.3)
    parser.add_argument(
        "--augment",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Group-1 augmentation on the train split only (val/test are never augmented)",
    )
    parser.add_argument(
        "--augment-group2",
        action="store_true",
        help="Also enable the group-2 transforms (junk, brightness/contrast)",
    )
    parser.add_argument(
        "--select-by",
        choices=("eer", "frr-at-far", "loss"),
        default="eer",
        help=(
            "Validation metric that picks the best checkpoint: skilled EER, loss, "
            "or FRR at --selection-target-far"
        ),
    )
    parser.add_argument(
        "--selection-target-far",
        type=float,
        default=0.03,
        help="Skilled FAR budget used when --select-by frr-at-far (default: 0.03)",
    )
    parser.add_argument(
        "--references",
        type=int,
        default=3,
        help="Genuine references per signer used by the validation EER",
    )
    parser.add_argument(
        "--reference-repeats",
        type=int,
        default=1,
        help="Seeded enrollment draws averaged for validation EER checkpoint selection",
    )
    parser.add_argument(
        "--reference-selection",
        choices=MODES,
        default="medoid",
        help="How the genuine references are chosen (default: medoid).",
    )
    parser.add_argument(
        "--eval-batch-size",
        type=int,
        default=64,
        help="Batch size for the per-epoch validation embedding pass",
    )
    parser.add_argument(
        "--cosine",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cosine LR decay across the fine-tune phase (warmup stays flat)",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=0,
        help=(
            "Early stopping: end the fine-tune phase after this many epochs without a "
            "better selection metric. 0 disables it (default). Warmup is never stopped."
        ),
    )
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.train_datasets = (
        [name.strip() for name in args.train_datasets.split(",") if name.strip()]
        if args.train_datasets
        else None
    )
    return args


def _training_config(args: argparse.Namespace) -> dict[str, object]:
    """Return training settings persisted with each selected checkpoint."""
    return {
        "negative_loss_mode": args.negative_loss_mode,
        "pooling_mode": args.pooling_mode,
        "init_backbone_checkpoint": (
            str(args.init_backbone_checkpoint)
            if args.init_backbone_checkpoint is not None
            else None
        ),
        "skilled_loss_weight": args.skilled_loss_weight,
        "random_loss_weight": args.random_loss_weight,
        "select_by": args.select_by,
        "selection_target_far": args.selection_target_far,
        "margin": args.margin,
        "signers_per_batch": args.signers_per_batch,
        "genuine_per_signer": args.genuine_per_signer,
        "forgeries_per_signer": args.forgeries_per_signer,
        "references": args.references,
        "reference_selection": args.reference_selection,
        "reference_repeats": args.reference_repeats,
        "reference_draw_seed_policy": (
            "base_seed + references*100000 + repeat (validation split)"
        ),
        "seed": args.seed,
        "warmup_mining": "semi-hard",
        "fine_tune_mining": "batch-hard",
        "hard_negative_mining": args.hard_negative_mining,
        "hard_mining_top_k": args.hard_mining_top_k,
        "hard_mining_refresh_epochs": args.hard_mining_refresh_epochs,
        "hard_mining_start_epoch": args.hard_mining_start_epoch,
    }


def _run_metadata(args: argparse.Namespace) -> dict[str, object]:
    """Capture the exact process invocation and every parsed setting."""
    resolved_args = {
        name: str(value) if isinstance(value, Path) else value
        for name, value in vars(args).items()
    }
    return {
        "command": shlex.join([sys.executable, *sys.argv]),
        "python_executable": sys.executable,
        "argv": list(sys.argv),
        "resolved_args": resolved_args,
    }


def _initialize_backbone(
    model: SiameseSignatureModel,
    checkpoint_path: Path,
) -> None:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"backbone checkpoint not found: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"invalid checkpoint format: {checkpoint_path}")
    state = checkpoint.get("model_state_dict")
    if not isinstance(state, dict):
        raise ValueError(f"checkpoint has no model_state_dict: {checkpoint_path}")
    backbone_state = {
        key.removeprefix("backbone."): value
        for key, value in state.items()
        if isinstance(key, str) and key.startswith("backbone.")
    }
    if not backbone_state:
        raise ValueError(f"checkpoint has no ConvNeXt backbone weights: {checkpoint_path}")
    model.backbone.load_state_dict(backbone_state, strict=True)


def main() -> None:
    args = _parse_args()
    if args.phase1_epochs < 0 or args.phase2_epochs < 0:
        raise ValueError("epoch counts cannot be negative")
    if args.phase1_epochs + args.phase2_epochs == 0:
        raise ValueError("at least one training phase must have a positive epoch count")
    if args.workers < 0:
        raise ValueError("workers cannot be negative")
    if args.margin <= 0:
        raise ValueError("margin must be positive")
    if args.skilled_loss_weight < 0 or args.random_loss_weight < 0:
        raise ValueError("negative-loss weights cannot be negative")
    if (
        args.negative_loss_mode == "separate"
        and args.skilled_loss_weight == 0
        and args.random_loss_weight == 0
    ):
        raise ValueError(
            "at least one of --skilled-loss-weight or --random-loss-weight must be positive"
        )
    if args.hard_negative_mining and args.negative_loss_mode != "separate":
        raise ValueError("--hard-negative-mining requires --negative-loss-mode separate")
    if args.hard_mining_top_k < 1:
        raise ValueError("--hard-mining-top-k must be positive")
    if args.hard_mining_refresh_epochs < 1:
        raise ValueError("--hard-mining-refresh-epochs must be positive")
    if args.hard_mining_start_epoch < 1:
        raise ValueError("--hard-mining-start-epoch must be at least 1")
    total_epochs = args.phase1_epochs + args.phase2_epochs
    if args.hard_negative_mining and args.hard_mining_start_epoch >= total_epochs:
        raise ValueError(
            "--hard-mining-start-epoch must be less than total training epochs "
            "so the refreshed bank can be used"
        )
    if args.references < 1:
        raise ValueError("references must be at least 1")
    if args.reference_repeats < 1:
        raise ValueError("--reference-repeats must be at least 1")
    if not 0.0 < args.selection_target_far < 1.0:
        raise ValueError("--selection-target-far must be strictly between 0 and 1")
    if args.eval_batch_size < 1:
        raise ValueError("eval-batch-size must be positive")
    if args.patience < 0:
        raise ValueError("patience cannot be negative")

    device = _device_from_argument(args.device)
    _set_seed(args.seed, device)
    train_records, validation_records = load_manifest(args.manifest, args.image_root)
    # Validation stays untouched: the ablation changes what the model trains on, never
    # what it is measured on.
    train_records = _filter_train_datasets(train_records, args.train_datasets)
    _require_existing_images(train_records, validation_records)
    if args.train_datasets:
        print(
            f"train datasets: {sorted(set(args.train_datasets))} -> "
            f"{len(train_records):,} train rows, "
            f"{len({record.signer_id for record in train_records})} signers "
            f"(validation unchanged: {len(validation_records):,} rows)"
        )
    validation_loss_records = _validation_loss_records(validation_records)
    if len(validation_loss_records) != len(validation_records):
        print(
            "validation loss excludes "
            f"{len(validation_records) - len(validation_loss_records)} row(s) whose writer "
            "has fewer than two genuine validation samples; FRR/EER selection still "
            "uses every validation record"
        )
    all_signers = sorted(
        {record.signer_id for record in train_records + validation_records}
    )
    signer_to_index = {signer: index for index, signer in enumerate(all_signers)}

    # The augmenter goes to the train dataset only. Validation images are the real
    # pixels, otherwise the validation EER would be measured on distorted signatures.
    train_augment = (
        SignatureAugment(group2=args.augment_group2, seed=args.seed)
        if args.augment
        else None
    )
    train_dataset = SignatureDataset(
        train_records,
        signer_to_index,
        already_preprocessed=args.already_preprocessed,
        ink=args.ink,
        image_height=args.image_height,
        image_width=args.image_width,
        augment=train_augment,
    )
    validation_dataset = SignatureDataset(
        validation_loss_records,
        signer_to_index,
        already_preprocessed=args.already_preprocessed,
        ink=args.ink,
        image_height=args.image_height,
        image_width=args.image_width,
        augment=None,
    )

    train_sampler = PKBatchSampler(
        train_records,
        signers_per_batch=args.signers_per_batch,
        genuine_per_signer=args.genuine_per_signer,
        forgeries_per_signer=args.forgeries_per_signer,
        balance_datasets=args.balance_datasets,
        seed=args.seed,
        expected_split="train",
    )
    train_sampling = train_sampler.eligibility_summary
    print(
        "train PK sampler: "
        f"requested P={train_sampling['requested_P']}, actual P={train_sampling['actual_P']}, "
        f"K={train_sampling['K']}, F={train_sampling['F']}; "
        f"{train_sampling['actual_P']} writers participate per batch from a pool of "
        f"{train_sampling['eligible_writers']} K-eligible writers "
        f"({train_sampling['insufficient_genuine_writers']} excluded for insufficient K); "
        f"eligible writers with full/partial/no F candidates="
        f"{train_sampling['writers_with_full_F']}/"
        f"{train_sampling['writers_with_partial_F']}/"
        f"{train_sampling['writers_with_no_skilled_candidates']}"
    )
    if train_sampler.excluded_forgery_counts:
        print(
            "train PK sampler excluded forged records: "
            f"{dict(sorted(train_sampler.excluded_forgery_counts.items()))}"
        )
    max_batch_images = train_sampler.signers_per_batch * (
        args.genuine_per_signer + args.forgeries_per_signer
    )
    image_batch_mib = (
        max_batch_images
        * 3
        * args.image_height
        * args.image_width
        * np.dtype(np.float32).itemsize
        / (1024**2)
    )
    print(
        f"configured maximum input batch: "
        f"({max_batch_images}, 3, {args.image_height}, {args.image_width}) float32; "
        f"image tensor estimate {image_batch_mib:.1f} MiB "
        "(excludes model activations, gradients, and optimizer state)"
    )
    print(
        "validation loss: deterministic sequential pass over "
        f"{len(validation_loss_records):,} eligible records from "
        f"{len({record.signer_id for record in validation_loss_records if not record.is_forgery})} "
        "writers; metric selection uses all validation records"
    )

    # persistent_workers stays off so every epoch re-forks the workers and picks up the
    # epoch passed to the dataset; with it on, a worker would keep its first epoch.
    train_loader = DataLoader(
        train_dataset,
        batch_sampler=train_sampler,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=False,
    )

    print(f"Using device: {device}")
    model = SiameseSignatureModel(
        pretrained=(
            not args.no_pretrained and args.init_backbone_checkpoint is None
        ),
        pooling_mode=args.pooling_mode,
    )
    if args.init_backbone_checkpoint is not None:
        _initialize_backbone(model, args.init_backbone_checkpoint)
    model = model.to(device)
    hard_negative_bank: HardNegativeBank | None = None
    last_hard_mining_epoch: int | None = None
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = args.output_dir / "best_model.pt"
    best_selection = math.inf
    best_validation_loss = math.inf
    best_validation_eer: float | None = None
    best_validation_frr_at_target_far: float | None = None

    phases: list[tuple[str, int, float, Literal["semi-hard", "batch-hard"]]] = [
        ("warmup", args.phase1_epochs, 1e-3, "semi-hard"),
        ("fine_tune", args.phase2_epochs, 1e-4, "batch-hard"),
    ]
    global_epoch = 0
    run_start = time.perf_counter()
    for phase_name, epoch_count, learning_rate, mining in phases:
        if epoch_count == 0:
            continue
        stale_epochs = 0
        if phase_name == "warmup":
            model.freeze_backbone()
        else:
            model.unfreeze_last_stages(count=2)

        optimizer = torch.optim.AdamW(
            (parameter for parameter in model.parameters() if parameter.requires_grad),
            lr=learning_rate,
            weight_decay=1e-4,
        )
        # Cosine decay on the fine-tune phase only; the warmup keeps a flat LR because
        # the backbone is frozen and the projection head is still far from converged.
        scheduler = (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epoch_count, eta_min=1e-6
            )
            if phase_name == "fine_tune" and args.cosine
            else None
        )
        for phase_epoch in range(epoch_count):
            epoch_start = time.perf_counter()
            train_sampler.set_epoch(global_epoch)
            train_dataset.set_epoch(global_epoch)
            train_metrics = _run_epoch(
                model,
                train_loader,
                device,
                mining=mining,
                margin=args.margin,
                negative_loss_mode=args.negative_loss_mode,
                skilled_loss_weight=args.skilled_loss_weight,
                random_loss_weight=args.random_loss_weight,
                hard_negative_bank=hard_negative_bank,
                optimizer=optimizer,
            )
            # Validate with batch-hard in every phase: semi-hard and batch-hard
            # losses are not comparable, which would skew best-checkpoint selection.
            validation_metrics = _run_epoch(
                model,
                validation_loader,
                device,
                mining="batch-hard",
                margin=args.margin,
                negative_loss_mode=args.negative_loss_mode,
                skilled_loss_weight=args.skilled_loss_weight,
                random_loss_weight=args.random_loss_weight,
            )
            # Skilled-forgery EER is the metric that matters, so it can pick the
            # checkpoint instead of the triplet loss, whose scale also changes between
            # the semi-hard and batch-hard phases.
            validation_eer: float | None = None
            selection_value = validation_metrics["loss"]
            validation_operating_point: dict[str, float] | None = None
            if args.select_by == "eer":
                validation_eer = _validation_skilled_eer(
                    model,
                    validation_records,
                    args.references,
                    device,
                    already_preprocessed=args.already_preprocessed,
                    image_height=args.image_height,
                    image_width=args.image_width,
                    batch_size=args.eval_batch_size,
                    workers=args.workers,
                    reference_selection=args.reference_selection,
                    reference_repeats=args.reference_repeats,
                    seed=args.seed,
                    ink=args.ink,
                )
                selection_value = validation_eer
            elif args.select_by == "frr-at-far":
                validation_frr, validation_threshold, validation_far = (
                    _validation_frr_at_far(
                        model,
                        validation_records,
                        args.references,
                        args.selection_target_far,
                        device,
                        already_preprocessed=args.already_preprocessed,
                        image_height=args.image_height,
                        image_width=args.image_width,
                        batch_size=args.eval_batch_size,
                        workers=args.workers,
                        reference_selection=args.reference_selection,
                        ink=args.ink,
                    )
                )
                validation_operating_point = {
                    "frr": validation_frr,
                    "threshold": validation_threshold,
                    "far": validation_far,
                }
                selection_value = validation_frr

            epoch_seconds = time.perf_counter() - epoch_start
            elapsed_seconds = time.perf_counter() - run_start
            global_epoch += 1
            print(
                json.dumps(
                    {
                        "phase": phase_name,
                        "epoch": phase_epoch + 1,
                        "lr": optimizer.param_groups[0]["lr"],
                        "epoch_seconds": round(epoch_seconds, 1),
                        "elapsed_seconds": round(elapsed_seconds, 1),
                        "train": train_metrics,
                        "validation": validation_metrics,
                        "validation_eer_skilled": validation_eer,
                        "validation_operating_point_at_target_far": validation_operating_point,
                        "selected_by": args.select_by,
                        "selection_value": selection_value,
                    }
                )
            )

            # Lower is better for both metrics, so one comparison covers either choice.
            if _improves(selection_value, best_selection):
                best_selection = selection_value
                best_validation_loss = validation_metrics["loss"]
                best_validation_eer = validation_eer
                best_validation_frr_at_target_far = (
                    validation_operating_point["frr"]
                    if validation_operating_point is not None
                    else None
                )
                torch.save(
                    {
                        "model_state_dict": model.state_dict(),
                        "embedding_dim": model.embedding_dim,
                        "pooling_mode": model.pooling_mode,
                        "selection_metric": args.select_by,
                        "selection_value": best_selection,
                        "best_validation_loss": best_validation_loss,
                        "best_validation_eer_skilled": best_validation_eer,
                        "best_validation_frr_at_target_far": (
                            best_validation_frr_at_target_far
                        ),
                        "selection_target_far": args.selection_target_far,
                        "validation_threshold_at_target_far": (
                            validation_operating_point["threshold"]
                            if validation_operating_point is not None
                            else None
                        ),
                        "validation_far_at_target_far": (
                            validation_operating_point["far"]
                            if validation_operating_point is not None
                            else None
                        ),
                        "epoch": global_epoch,
                        "phase": phase_name,
                        "seed": args.seed,
                        "preprocessing": {
                            "already_preprocessed": args.already_preprocessed,
                            "ink": args.ink,
                            # (width, height), the same order preprocessing uses.
                            "target_size": [args.image_width, args.image_height],
                            "image_height": args.image_height,
                            "image_width": args.image_width,
                        },
                        "augmentation": {
                            "enabled": args.augment,
                            "group2": args.augment_group2,
                        },
                        # Which corpora the train split was limited to, so each ablation
                        # checkpoint says what it saw without reading the command line.
                        "train_datasets": (
                            sorted(set(args.train_datasets)) if args.train_datasets else "all"
                        ),
                        "balance_datasets": args.balance_datasets,
                        "references": args.references,
                        "reference_selection": args.reference_selection,
                        "reference_repeats": args.reference_repeats,
                        "seed": args.seed,
                        "training_config": _training_config(args),
                        "run_metadata": _run_metadata(args),
                        "hard_negative_bank": {
                            "refresh_epoch": last_hard_mining_epoch,
                            "skilled_candidates": (
                                hard_negative_bank.skilled_candidate_count
                                if hard_negative_bank is not None
                                else 0
                            ),
                            "random_candidates": (
                                hard_negative_bank.random_candidate_count
                                if hard_negative_bank is not None
                                else 0
                            ),
                        },
                    },
                    checkpoint_path,
                )
                stale_epochs = 0
            elif phase_name == "fine_tune":
                stale_epochs += 1
            if scheduler is not None:
                scheduler.step()
            if _should_stop_early(stale_epochs, args.patience, phase_name):
                print(
                    f"Early stop: no improvement for {stale_epochs} epochs "
                    f"(best {args.select_by} {best_selection:.4f})"
                )
                break
            if (
                args.hard_negative_mining
                and global_epoch >= args.hard_mining_start_epoch
                and (global_epoch - args.hard_mining_start_epoch)
                % args.hard_mining_refresh_epochs
                == 0
            ):
                hard_negative_bank = _refresh_hard_negative_bank(
                    model,
                    train_records,
                    signer_to_index,
                    device,
                    already_preprocessed=args.already_preprocessed,
                    image_height=args.image_height,
                    image_width=args.image_width,
                    batch_size=args.eval_batch_size,
                    workers=args.workers,
                    top_k=args.hard_mining_top_k,
                )
                last_hard_mining_epoch = global_epoch
                print(
                    json.dumps(
                        {
                            "hard_negative_refresh_epoch": global_epoch,
                            "train_records": len(train_records),
                            "skilled_candidates": hard_negative_bank.skilled_candidate_count,
                            "random_candidates": hard_negative_bank.random_candidate_count,
                        }
                    )
                )

    best_eer_text = (
        f", val skilled EER {best_validation_eer:.4f}"
        if best_validation_eer is not None
        else ""
    )
    print(
        f"Best checkpoint: {checkpoint_path} "
        f"({args.select_by} {best_selection:.4f}{best_eer_text}, "
        f"val loss {best_validation_loss:.4f}, "
        f"total {time.perf_counter() - run_start:.1f}s)"
    )


if __name__ == "__main__":
    main()