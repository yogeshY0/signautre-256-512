"""Stage 3 ConvNeXt-Tiny embeddings and signer-balanced triplet learning."""

from __future__ import annotations

import csv
import random
import warnings
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator, Literal, Mapping, Sequence

import numpy as np
import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset, Sampler

from preprocessing.signature_preprocessing import (
    load_preprocessed_image,
    to_model_input,
)
from training.augment import SignatureAugment

MiningMode = Literal["semi-hard", "batch-hard"]
PoolingMode = Literal["global", "spatial-pyramid"]


@dataclass(frozen=True)
class SignatureRecord:
    """One manifest example and the signer whose identity it represents.

    ``dataset`` is the source corpus (``BHSig260``, ``CEDAR``, ``SigResize``). It is
    carried through to evaluation so FAR/FRR can be reported per source; it is never an
    input to the model. Manifests without the column yield an empty string.
    """

    image_path: Path
    signer_id: str
    is_forgery: bool
    dataset: str = ""
    split: str = ""
    target_signer_id: str = ""
    target_mapping_status: str = ""

    @property
    def identity_id(self) -> str:
        """Return the identity used to group a sample for metric learning.

        For corrected-manifest forgeries, this is the explicit target ID. Legacy
        evaluation records retain their historical ``signer_id`` value.
        """
        if self.is_forgery and self.target_signer_id:
            return self.target_signer_id
        return self.signer_id


@dataclass(frozen=True)
class HardNegativeBank:
    """Detached train embeddings, stale between the configured bank refreshes."""

    skilled_by_signer: dict[int, Tensor]
    random_by_signer: dict[int, Tensor]

    @property
    def skilled_candidate_count(self) -> int:
        return sum(len(embeddings) for embeddings in self.skilled_by_signer.values())

    @property
    def random_candidate_count(self) -> int:
        return sum(len(embeddings) for embeddings in self.random_by_signer.values())

    def to(self, device: torch.device | str) -> HardNegativeBank:
        """Move cached embeddings once, avoiding repeated host-to-device copies."""
        return HardNegativeBank(
            skilled_by_signer={
                signer: embeddings.detach().to(device)
                for signer, embeddings in self.skilled_by_signer.items()
            },
            random_by_signer={
                signer: embeddings.detach().to(device)
                for signer, embeddings in self.random_by_signer.items()
            },
        )


def source_group(record: SignatureRecord | object) -> str:
    """Return the reporting group: split BHSig260 into Hindi and Bengali."""
    dataset = str(getattr(record, "dataset", "") or "unknown")
    signer = str(getattr(record, "signer_id", ""))
    if dataset == "BHSig260":
        if "_hi_" in signer:
            return "BHSig260-Hindi"
        if "_bn_" in signer:
            return "BHSig260-Bengali"
    return dataset


def _parse_bool(value: str, *, row_number: int) -> bool:
    """Parse common CSV boolean spellings and report invalid values with row context."""
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes"}:
        return True
    if normalized in {"0", "false", "no"}:
        return False
    raise ValueError(
        f"manifest row {row_number}: is_forgery must be true/false or 1/0"
    )


def load_manifest(
    manifest_path: str | Path,
    image_root: str | Path | None = None,
) -> tuple[list[SignatureRecord], list[SignatureRecord]]:
    """Load genuine and protocol-supported forgery rows from the corrected manifest.

    Corrected forgery rows use ``target_signer_id`` and
    ``target_mapping_status``; their CSV ``signer_id`` is intentionally blank.
    Internally, :attr:`SignatureRecord.signer_id` is set to the effective target
    identity so existing metric-learning/evaluation consumers keep their label
    convention. Unverified, unknown, and malformed mappings are excluded and
    summarized by reason. Test rows are validated for split leakage but never returned.
    """
    manifest = Path(manifest_path).expanduser().resolve()
    root = Path(image_root).expanduser().resolve() if image_root else manifest.parent
    records_by_split = _load_corrected_manifest_records(manifest, root)
    train = records_by_split["train"]
    validation = records_by_split["val"]
    if not train or not validation:
        raise ValueError("manifest must contain at least one train row and one val row")
    return train, validation


def _load_corrected_manifest_records(
    manifest: Path,
    root: Path,
) -> dict[str, list[SignatureRecord]]:
    """Parse and validate all corrected-manifest splits with shared label rules."""
    required = {
        "image_path",
        "dataset",
        "is_forgery",
        "split",
        "signer_id",
        "target_signer_id",
        "target_mapping_status",
    }
    records_by_split: dict[str, list[SignatureRecord]] = {
        "train": [],
        "val": [],
        "test": [],
    }
    before: Counter[tuple[str, str, str]] = Counter()
    after: Counter[tuple[str, str, str]] = Counter()
    exclusions: Counter[tuple[str, str, str]] = Counter()
    held_out_test: Counter[str] = Counter()
    parsed_rows: list[
        tuple[int, dict[str, str | None], str, bool, str, str, str, str]
    ] = []
    genuine_by_split: dict[str, set[str]] = {}
    identity_splits: dict[str, set[str]] = {}

    with manifest.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest is missing required columns: {', '.join(sorted(missing))}")

        for row_number, row in enumerate(reader, start=2):
            image_path = (row.get("image_path") or "").strip()
            signer_id = (row.get("signer_id") or "").strip()
            target_signer_id = (row.get("target_signer_id") or "").strip()
            mapping_status = (row.get("target_mapping_status") or "").strip().lower()
            dataset = (row.get("dataset") or "").strip() or "unknown"
            split = (row.get("split") or "").strip().lower()
            if split not in {"train", "val", "validation", "test"}:
                raise ValueError(
                    f"manifest row {row_number}: split must be train, val, or test"
                )
            if not image_path:
                raise ValueError(f"manifest row {row_number}: image_path cannot be empty")
            is_forgery = _parse_bool(
                row.get("is_forgery") or "", row_number=row_number
            )
            normalized_split = "val" if split == "validation" else split
            row_kind = "forgery" if is_forgery else "genuine"
            before[(dataset, normalized_split, row_kind)] += 1
            if normalized_split == "test":
                held_out_test[dataset] += 1
            if not is_forgery:
                if not signer_id:
                    raise ValueError(
                        f"manifest row {row_number}: genuine sample requires signer_id"
                    )
                genuine_by_split.setdefault(normalized_split, set()).add(signer_id)
                identity_splits.setdefault(signer_id, set()).add(normalized_split)
            elif mapping_status == "verified" and target_signer_id:
                identity_splits.setdefault(target_signer_id, set()).add(normalized_split)
            parsed_rows.append(
                (
                    row_number,
                    row,
                    normalized_split,
                    is_forgery,
                    signer_id,
                    target_signer_id,
                    mapping_status,
                    dataset,
                )
            )

    split_overlap = {
        signer: sorted(splits) for signer, splits in identity_splits.items() if len(splits) > 1
    }
    if split_overlap:
        examples = ", ".join(sorted(split_overlap)[:5])
        raise ValueError(
            f"writer or target identities must be disjoint across train, val, and test: {examples}"
        )

    genuine_ids = set().union(*genuine_by_split.values()) if genuine_by_split else set()
    for (
        row_number,
        row,
        split,
        is_forgery,
        signer_id,
        target_signer_id,
        mapping_status,
        dataset,
    ) in parsed_rows:
        image_path = (row.get("image_path") or "").strip()
        effective_signer_id = signer_id
        if is_forgery:
            reason = ""
            if mapping_status == "unverified":
                reason = "unverified_mapping"
            elif mapping_status == "unknown":
                reason = "unknown_mapping"
            elif mapping_status != "verified":
                reason = f"invalid_mapping_status:{mapping_status or 'blank'}"
            elif signer_id:
                reason = "forgery_signer_id_must_be_blank"
            elif not target_signer_id:
                reason = "verified_mapping_missing_target_signer_id"
            elif target_signer_id not in genuine_by_split.get(split, set()):
                reason = (
                    "target_not_in_genuine_manifest"
                    if target_signer_id not in genuine_ids
                    else "target_has_no_genuine_sample_in_same_split"
                )
            if reason:
                exclusions[(dataset, split, reason)] += 1
                continue
            effective_signer_id = target_signer_id
        path = Path(image_path).expanduser()
        if not path.is_absolute():
            path = root / path
        record = SignatureRecord(
            image_path=path.resolve(),
            signer_id=effective_signer_id,
            is_forgery=is_forgery,
            dataset=dataset,
            split=split,
            target_signer_id=target_signer_id if is_forgery else "",
            target_mapping_status=mapping_status if is_forgery else "",
        )

        after[(dataset, split, "forgery" if is_forgery else "genuine")] += 1
        records_by_split[split].append(record)

    _print_manifest_filter_counts(before, after, exclusions, held_out_test)
    return records_by_split


def _print_manifest_filter_counts(
    before: Counter[tuple[str, str, str]],
    after: Counter[tuple[str, str, str]],
    exclusions: Counter[tuple[str, str, str]],
    held_out_test: Counter[str],
) -> None:
    """Print per-dataset counts before/after eligibility filtering and exclusions."""
    groups = sorted({(dataset, split) for dataset, split, _ in before})
    print("manifest counts before mapping filtering (dataset/split genuine/forgery):")
    for dataset, split in groups:
        genuine = before[(dataset, split, "genuine")]
        forgery = before[(dataset, split, "forgery")]
        print(f"  {dataset}/{split}: genuine={genuine}, forgery={forgery}")

    eligible_groups = sorted({(dataset, split) for dataset, split, _ in after})
    print("eligible manifest counts after mapping filtering:")
    for dataset, split in eligible_groups:
        genuine = after[(dataset, split, "genuine")]
        forgery = after[(dataset, split, "forgery")]
        print(f"  {dataset}/{split}: genuine={genuine}, verified_skilled={forgery}")
    print("forgeries excluded by mapping reason:")
    if exclusions:
        for (dataset, split, reason), count in sorted(exclusions.items()):
            print(f"  {dataset}/{split}/{reason}: {count}")
    else:
        print("  none")
    if held_out_test:
        counts = ", ".join(
            f"{dataset}={count}" for dataset, count in sorted(held_out_test.items())
        )
        print(
            "test rows remain available to read_split and are not returned by "
            f"load_manifest: {counts}"
        )


def validate_checkpoint_image_size(
    checkpoint: Mapping[str, object],
    *,
    image_height: int,
    image_width: int,
    checkpoint_path: str | Path | None = None,
) -> None:
    """Reject evaluation when a checkpoint's trained image size differs from the request."""
    label = str(checkpoint_path) if checkpoint_path is not None else "checkpoint"
    preprocessing = checkpoint.get("preprocessing")
    if not isinstance(preprocessing, Mapping):
        raise ValueError(f"{label} is missing preprocessing image-size metadata")

    saved_height = preprocessing.get("image_height")
    saved_width = preprocessing.get("image_width")
    if (
        isinstance(saved_height, int)
        and not isinstance(saved_height, bool)
        and isinstance(saved_width, int)
        and not isinstance(saved_width, bool)
    ):
        saved_size = (saved_height, saved_width)
    else:
        # Older checkpoints stored the preprocessing tuple as (width, height).
        target_size = preprocessing.get("target_size")
        if (
            isinstance(target_size, (list, tuple))
            and len(target_size) == 2
            and all(
                isinstance(value, int) and not isinstance(value, bool)
                for value in target_size
            )
        ):
            saved_size = (target_size[1], target_size[0])
        else:
            raise ValueError(f"{label} is missing valid image_height/image_width metadata")

    requested_size = (image_height, image_width)
    if saved_size != requested_size:
        raise ValueError(
            f"{label} was trained at HxW {saved_size[0]}x{saved_size[1]}, "
            f"but evaluation requested HxW {image_height}x{image_width}"
        )


def checkpoint_pooling_mode(checkpoint: Mapping[str, object]) -> PoolingMode:
    """Return a validated pooling mode, defaulting legacy checkpoints to global."""
    mode = checkpoint.get("pooling_mode", "global")
    if mode == "global":
        return "global"
    if mode == "spatial-pyramid":
        return "spatial-pyramid"
    raise ValueError(f"unsupported checkpoint pooling mode: {mode!r}")


def read_split(
    manifest: str | Path,
    root: str | Path,
    splits: set[str],
) -> list[SignatureRecord]:
    """Read manifest rows whose ``split`` column is in ``splits``.

    :func:`load_manifest` returns only the train and validation rows it needs for
    training. Evaluation and fusion fitting also need the test rows, so this helper
    reads an arbitrary split selection. It is the single split reader used by
    ``training.evaluate`` and ``training.fit_fusion``, which keeps both scripts
    scoring exactly the same records.

    Args:
        manifest: Corrected CSV manifest with explicit target mapping status and IDs.
            Verified forged rows are normalized to their target writer; unverified or
            malformed forged rows are excluded.
        root: Directory used to resolve relative image paths.
        splits: Split names to keep, e.g. ``{"val", "validation"}``. All rows are
            validated for target identity leakage before the requested split is returned.

    Raises:
        ValueError: If the manifest is invalid or no row matches ``splits``.
    """
    manifest_path = Path(manifest).expanduser().resolve()
    image_root = Path(root).expanduser().resolve()
    wanted = {
        "val" if name.strip().lower() == "validation" else name.strip().lower()
        for name in splits
    }
    invalid = wanted.difference({"train", "val", "test"})
    if invalid:
        raise ValueError(f"unsupported split selection: {sorted(invalid)}")
    records_by_split = _load_corrected_manifest_records(manifest_path, image_root)
    records = [
        record
        for split in ("train", "val", "test")
        if split in wanted
        for record in records_by_split[split]
    ]
    if not records:
        raise ValueError(f"no manifest rows for splits {sorted(wanted)}")
    return records


class SignatureDataset(Dataset[tuple[Tensor, int, bool]]):
    """Load signatures, preprocess them, and return model-ready tensors and labels."""

    def __init__(
        self,
        records: Sequence[SignatureRecord],
        signer_to_index: dict[str, int],
        *,
        already_preprocessed: bool = False,
        ink: Literal["auto", "light", "dark"] = "auto",
        image_height: int = 256,
        image_width: int = 512,
        augment: SignatureAugment | None = None,
    ) -> None:
        self.records = list(records)
        self.signer_to_index = signer_to_index
        self.already_preprocessed = already_preprocessed
        self.ink = ink
        self.image_height = image_height
        self.image_width = image_width
        # Only the train dataset receives an augmenter; validation and test pass None so
        # their pixels stay untouched and the validation EER measures the real images.
        self.augment = augment

    def __len__(self) -> int:
        return len(self.records)

    def set_epoch(self, epoch: int) -> None:
        """Forward the epoch so augmentation is reproducible per (seed, epoch, index)."""
        if self.augment is not None:
            self.augment.set_epoch(epoch)

    def __getitem__(self, index: int) -> tuple[Tensor, int, bool]:
        record = self.records[index]
        # One shared loading path: the handcrafted feature extractor reads the same
        # pixels through ``load_preprocessed_image``, so the two modalities cannot drift.
        preprocessed = load_preprocessed_image(
            record.image_path,
            already_preprocessed=self.already_preprocessed,
            ink=self.ink,
            image_height=self.image_height,
            image_width=self.image_width,
        )
        # Augment the uint8 image before normalization: every transform works on 0-255
        # pixels, and the augmenter never sees the label, so genuine and forged samples
        # get identical treatment.
        if self.augment is not None:
            preprocessed = self.augment(preprocessed, index=index)
        # The model accepts three channels; preprocessing repeats grayscale for RGB.
        tensor = torch.from_numpy(to_model_input(preprocessed))
        return tensor, self.signer_to_index[record.signer_id], record.is_forgery


class PKBatchSampler(Sampler[list[int]]):
    """Build batches with P signers, K genuine samples, and up to F forgeries each.

    P and K provide genuine positive pairs across distinct identities. Forgeries
    are sampled only as optional negatives associated with their imitated signer.
    """

    def __init__(
        self,
        records: Sequence[SignatureRecord],
        *,
        signers_per_batch: int,
        genuine_per_signer: int,
        forgeries_per_signer: int = 0,
        balance_datasets: bool = False,
        seed: int = 42,
        expected_split: Literal["train", "val"] | None = None,
    ) -> None:
        if signers_per_batch < 2:
            raise ValueError("signers_per_batch must be at least 2")
        if genuine_per_signer < 2:
            raise ValueError("genuine_per_signer must be at least 2")
        if forgeries_per_signer < 0:
            raise ValueError("forgeries_per_signer cannot be negative")

        provided_splits = {
            "val" if record.split.lower() == "validation" else record.split.lower()
            for record in records
            if record.split
        }
        if "test" in provided_splits:
            raise ValueError("PK sampling cannot include test-split records")
        if len(provided_splits) > 1:
            raise ValueError("PK sampling cannot mix records from different splits")
        if (
            expected_split is not None
            and provided_splits
            and provided_splits != {expected_split}
        ):
            raise ValueError(
                f"PK sampler expected {expected_split!r} records, found "
                f"{sorted(provided_splits)}"
            )

        self.requested_signers_per_batch = signers_per_batch
        self.genuine_per_signer = genuine_per_signer
        self.forgeries_per_signer = forgeries_per_signer
        self.balance_datasets = balance_datasets
        self.seed = seed
        self.epoch = 0
        self.excluded_forgery_counts: Counter[str] = Counter()
        # Keep genuine and verified, target-matched forgery indices separate.
        self.by_signer: dict[str, dict[bool, list[int]]] = {}
        self.signer_dataset: dict[str, str] = {}
        for index, record in enumerate(records):
            if not record.is_forgery:
                if not record.signer_id:
                    raise ValueError("genuine records require a nonempty signer_id")
                signer_id = record.signer_id
            else:
                signer_id = record.target_signer_id.strip()
                if record.target_mapping_status.strip().lower() != "verified":
                    self.excluded_forgery_counts["mapping_not_verified"] += 1
                    continue
                if not signer_id:
                    self.excluded_forgery_counts["missing_target_signer_id"] += 1
                    continue
                if record.signer_id and record.signer_id != signer_id:
                    self.excluded_forgery_counts["signer_id_conflicts_with_target"] += 1
                    continue

            groups = self.by_signer.setdefault(signer_id, {False: [], True: []})
            groups[record.is_forgery].append(index)
            self.signer_dataset.setdefault(signer_id, record.dataset or "unknown")

        self.eligible_signers = [
            signer
            for signer, groups in self.by_signer.items()
            if len(groups[False]) >= genuine_per_signer
        ]
        self.insufficient_genuine_signers = len(self.by_signer) - len(self.eligible_signers)
        if len(self.eligible_signers) < 2:
            raise ValueError(
                f"need at least 2 signers with "
                f"{genuine_per_signer} genuine images; found {len(self.eligible_signers)}"
            )
        # Keep P at the requested size when possible; otherwise use every eligible
        # writer without replacement and expose the reduced value to the caller.
        self.signers_per_batch = min(signers_per_batch, len(self.eligible_signers))
        self.batch_participation: list[dict[str, int]] = []

        # Optional equal-share sampling: partition the eligible signers by corpus once,
        # so every batch can draw a quota from each dataset without touching the index.
        by_dataset: dict[str, list[str]] = {}
        for signer in self.eligible_signers:
            by_dataset.setdefault(self.signer_dataset[signer], []).append(signer)
        self.signers_by_dataset = {
            name: sorted(signers) for name, signers in sorted(by_dataset.items())
        }
        self.full_skilled_writers = sum(
            len(self.by_signer[signer][True]) >= forgeries_per_signer
            for signer in self.eligible_signers
        ) if forgeries_per_signer else 0
        self.partial_skilled_writers = sum(
            0 < len(self.by_signer[signer][True]) < forgeries_per_signer
            for signer in self.eligible_signers
        )
        self.no_skilled_writers = sum(
            len(self.by_signer[signer][True]) == 0
            for signer in self.eligible_signers
        )

    @property
    def eligibility_summary(self) -> dict[str, int]:
        """Return requested/actual batch sizes and writer-level sample eligibility."""
        return {
            "requested_P": self.requested_signers_per_batch,
            "actual_P": self.signers_per_batch,
            "K": self.genuine_per_signer,
            "F": self.forgeries_per_signer,
            "eligible_writers": len(self.eligible_signers),
            "insufficient_genuine_writers": self.insufficient_genuine_signers,
            "writers_with_full_F": self.full_skilled_writers,
            "writers_with_partial_F": self.partial_skilled_writers,
            "writers_with_no_skilled_candidates": self.no_skilled_writers,
        }

    def __len__(self) -> int:
        # Number of batches per epoch; signers are sampled anew for each batch.
        return max(1, (len(self.eligible_signers) + self.signers_per_batch - 1) // self.signers_per_batch)

    def set_epoch(self, epoch: int) -> None:
        """Change the deterministic sampling sequence for the next epoch."""
        self.epoch = epoch

    def _balanced_signer_batch(self, rng: random.Random) -> list[str]:
        """Pick signers so every dataset fills an equal share of the batch.

        Quotas are filled round-robin over the datasets, skipping one that has no
        eligible signer left. A small corpus therefore contributes all its signers and
        the remaining slots go to the larger corpora; a corpus is never over-sampled
        with replacement inside one batch.
        """
        datasets = list(self.signers_by_dataset)
        rng.shuffle(datasets)
        quotas = {name: 0 for name in datasets}
        remaining = self.signers_per_batch
        while remaining:
            progressed = False
            for name in datasets:
                if remaining and quotas[name] < len(self.signers_by_dataset[name]):
                    quotas[name] += 1
                    remaining -= 1
                    progressed = True
            if not progressed:
                raise RuntimeError(
                    "balanced sampling could not fill a batch; the eligible signer "
                    "counts changed after construction"
                )
        batch: list[str] = []
        for name in datasets:
            if quotas[name]:
                batch.extend(rng.sample(self.signers_by_dataset[name], quotas[name]))
        return batch

    def __iter__(self) -> Iterator[list[int]]:
        # A local seeded RNG makes each epoch reproducible without changing global RNG.
        rng = random.Random(self.seed + self.epoch)
        self.batch_participation = []
        for _ in range(len(self)):
            if self.balance_datasets:
                signer_batch = self._balanced_signer_batch(rng)
            else:
                signer_batch = rng.sample(self.eligible_signers, self.signers_per_batch)
            indices: list[int] = []
            full_f = partial_f = no_f = 0
            for signer in signer_batch:
                groups = self.by_signer[signer]
                indices.extend(rng.sample(groups[False], self.genuine_per_signer))
                forgery_count = min(self.forgeries_per_signer, len(groups[True]))
                if self.forgeries_per_signer:
                    if forgery_count == self.forgeries_per_signer:
                        full_f += 1
                    elif forgery_count:
                        partial_f += 1
                    else:
                        no_f += 1
                if forgery_count:
                    indices.extend(rng.sample(groups[True], forgery_count))
            self.batch_participation.append(
                {
                    "writers": len(signer_batch),
                    "writers_with_full_F": full_f,
                    "writers_with_partial_F": partial_f,
                    "writers_with_no_skilled_candidates": no_f,
                }
            )
            yield indices


class SiameseSignatureModel(nn.Module):
    """Map each signature to a normalized embedding using a shared encoder.

    ConvNeXt extracts visual features. The projection head maps them to the
    embedding space, and L2 normalization makes cosine and Euclidean distances
    useful for comparing signatures. Spatial-pyramid pooling preserves coarse
    feature-map layout alongside the global representation.
    """

    def __init__(
        self,
        *,
        pretrained: bool = True,
        embedding_dim: int = 512,
        pooling_mode: PoolingMode = "global",
    ) -> None:
        super().__init__()
        if pooling_mode not in {"global", "spatial-pyramid"}:
            raise ValueError(f"unsupported pooling mode: {pooling_mode}")
        self.pooling_mode = pooling_mode
        self.backbone = timm.create_model(
            "convnext_tiny",
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg" if pooling_mode == "global" else "",
        )
        pooled_feature_count = 1 if pooling_mode == "global" else 5
        self.projection = nn.Sequential(
            nn.Linear(self.backbone.num_features * pooled_feature_count, 512),
            # LayerNorm acts per sample, independent of PK batch composition.
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.2),
            nn.Linear(512, embedding_dim),
        )
        self.embedding_dim = embedding_dim

    def forward(self, images: Tensor) -> Tensor:
        """Encode a batch and return one unit-length embedding per image."""
        if self.pooling_mode == "global":
            features = self.backbone(images)
        else:
            feature_map = self.backbone.forward_features(images)
            height, width = feature_map.shape[-2:]
            if height == 1:
                row_top = row_bottom = feature_map
            else:
                top_height = height // 2
                row_top = feature_map[:, :, :top_height, :]
                row_bottom = feature_map[:, :, top_height:, :]
            if width == 1:
                coarse_cells = [
                    row_top.mean(dim=(2, 3)),
                    row_top.mean(dim=(2, 3)),
                    row_bottom.mean(dim=(2, 3)),
                    row_bottom.mean(dim=(2, 3)),
                ]
            else:
                left_width = width // 2
                coarse_cells = [
                    row_top[:, :, :, :left_width].mean(dim=(2, 3)),
                    row_top[:, :, :, left_width:].mean(dim=(2, 3)),
                    row_bottom[:, :, :, :left_width].mean(dim=(2, 3)),
                    row_bottom[:, :, :, left_width:].mean(dim=(2, 3)),
                ]
            features = torch.cat(
                [feature_map.mean(dim=(2, 3)), torch.cat(coarse_cells, dim=1)],
                dim=1,
            )
        return F.normalize(self.projection(features), p=2, dim=1)

    def compare(self, reference: Tensor, query: Tensor) -> Tensor:
        """Return pairwise cosine similarities; these are not calibrated probabilities."""
        reference_embedding = self(reference)
        query_embedding = self(query)
        return F.cosine_similarity(reference_embedding, query_embedding, dim=1)

    def freeze_backbone(self) -> None:
        """Stop gradient updates to the pretrained feature extractor."""
        for parameter in self.backbone.parameters():
            parameter.requires_grad = False

    def unfreeze_last_stages(self, count: int = 2) -> None:
        """Freeze the backbone, then enable gradients only in its last stages."""
        stages = getattr(self.backbone, "stages", None)
        if stages is None or count < 1:
            raise ValueError("backbone must expose stages and count must be positive")
        self.freeze_backbone()
        for stage in stages[-count:]:
            for parameter in stage.parameters():
                parameter.requires_grad = True


def triplet_loss(
    embeddings: Tensor,
    signer_ids: Tensor,
    is_forgery: Tensor,
    *,
    margin: float = 0.3,
    mining: MiningMode = "batch-hard",
    hard_negative_bank: HardNegativeBank | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute triplet loss for genuine anchors and return detached diagnostics.

    Positives are other genuine samples from the same signer. Negatives are
    genuine samples from different signers or forgeries labeled as imitating
    the anchor's signer. Forged samples never act as anchors or positives.
    """
    if embeddings.ndim != 2 or signer_ids.ndim != 1 or is_forgery.ndim != 1:
        raise ValueError("expected 2D embeddings and 1D signer/forgery labels")
    if embeddings.shape[0] != signer_ids.shape[0] or embeddings.shape[0] != is_forgery.shape[0]:
        raise ValueError("embeddings and labels must have the same batch size")
    if mining not in {"semi-hard", "batch-hard"}:
        raise ValueError(f"unsupported mining mode: {mining}")
    if hard_negative_bank is not None:
        for category, candidates_by_signer in (
            ("skilled", hard_negative_bank.skilled_by_signer),
            ("random", hard_negative_bank.random_by_signer),
        ):
            for signer, candidates in candidates_by_signer.items():
                if candidates.ndim != 2 or candidates.shape[1] != embeddings.shape[1]:
                    raise ValueError(
                        f"{category} hard-negative embeddings for signer {signer} "
                        f"must have shape (N, {embeddings.shape[1]})"
                    )
                if not torch.isfinite(candidates).all().item():
                    raise ValueError(
                        f"{category} hard-negative embeddings for signer {signer} "
                        "must be finite"
                    )

    # Pairwise distances are used to select examples for each genuine anchor.
    distances = torch.cdist(embeddings.float(), embeddings.float(), p=2)
    same_signer = signer_ids[:, None].eq(signer_ids[None, :])
    genuine = ~is_forgery.bool()
    not_self = ~torch.eye(len(signer_ids), dtype=torch.bool, device=signer_ids.device)
    # Positives exclude the anchor itself and must be genuine.
    positives = same_signer & genuine[None, :] & not_self
    # A same-signer forgery is a valid negative because it imitates the anchor.
    negatives = ((~same_signer) & genuine[None, :]) | (
        same_signer & is_forgery.bool()[None, :]
    )
    anchors = torch.where(genuine)[0]

    positive_mask = positives[anchors]
    negative_mask = negatives[anchors]
    if torch.any(positive_mask.sum(dim=1) == 0):
        raise ValueError("each genuine anchor needs another genuine sample from its signer")
    if torch.any(negative_mask.sum(dim=1) == 0):
        raise ValueError("each genuine anchor needs at least one valid negative")

    anchor_distances = distances[anchors]
    positive_distances = anchor_distances.masked_fill(~positive_mask, float("-inf"))
    hardest_positive = positive_distances.max(dim=1).values
    positive_by_record = torch.zeros(
        len(signer_ids), dtype=hardest_positive.dtype, device=embeddings.device
    )
    positive_by_record[anchors] = hardest_positive

    per_anchor_losses: list[Tensor] = []
    selected_negative_values: list[Tensor] = []
    active_values: list[Tensor] = []
    mined_skilled_anchor_count = 0
    mined_random_anchor_count = 0

    for signer_value in torch.unique(signer_ids[anchors]).tolist():
        anchor_positions = torch.where(
            signer_ids[anchors].eq(signer_value)
        )[0]
        signer_anchors = anchors[anchor_positions]
        local_mask = negative_mask[anchor_positions]
        candidate_distances = anchor_distances[anchor_positions]

        cached = []
        cached_skilled = False
        cached_random = False
        if hard_negative_bank is not None:
            skilled = hard_negative_bank.skilled_by_signer.get(int(signer_value))
            random = hard_negative_bank.random_by_signer.get(int(signer_value))
            if skilled is not None and skilled.numel():
                cached.append(skilled.detach().to(embeddings.device, embeddings.dtype))
                cached_skilled = True
            if random is not None and random.numel():
                cached.append(random.detach().to(embeddings.device, embeddings.dtype))
                cached_random = True
        if cached:
            if cached_skilled:
                mined_skilled_anchor_count += int(signer_anchors.numel())
            if cached_random:
                mined_random_anchor_count += int(signer_anchors.numel())
            cached_embeddings = torch.cat(cached, dim=0)
            cached_distances = torch.cdist(
                embeddings[signer_anchors].float(),
                cached_embeddings.float(),
                p=2,
            )
            local_mask = torch.cat(
                (
                    local_mask,
                    torch.ones_like(cached_distances, dtype=torch.bool),
                ),
                dim=1,
            )
            candidate_distances = torch.cat(
                (candidate_distances, cached_distances),
                dim=1,
            )

        available = local_mask.any(dim=1)
        if not available.any():
            continue
        selected_anchors = signer_anchors[available]
        selected_mask = local_mask[available]
        selected_distances = candidate_distances[available]
        selected_positive = positive_by_record[selected_anchors]
        hardest_negative = selected_distances.masked_fill(
            ~selected_mask, float("inf")
        ).min(dim=1).values

        if mining == "semi-hard":
            semi_hard_mask = (
                selected_mask
                & (selected_distances > selected_positive[:, None])
                & (
                    selected_distances
                    < (selected_positive + margin)[:, None]
                )
            )
            semi_hard_distances = selected_distances.masked_fill(
                ~semi_hard_mask, float("inf")
            )
            selected_negative = torch.where(
                semi_hard_mask.any(dim=1),
                semi_hard_distances.min(dim=1).values,
                hardest_negative,
            )
        else:
            selected_negative = hardest_negative

        per_anchor_loss = F.relu(
            selected_positive - selected_negative + margin
        )
        per_anchor_losses.append(per_anchor_loss)
        selected_negative_values.append(selected_negative)
        active_values.append((per_anchor_loss > 0).float())

    if not per_anchor_losses:
        raise ValueError("each genuine anchor needs at least one valid negative")

    all_losses = torch.cat(per_anchor_losses)
    all_selected_negatives = torch.cat(selected_negative_values)
    all_active = torch.cat(active_values)
    # Metrics are detached so logging them does not retain the autograd graph.
    return all_losses.mean(), {
        "mean_positive": hardest_positive.mean().detach(),
        "mean_negative": all_selected_negatives.mean().detach(),
        "active_fraction": all_active.mean().detach(),
        "anchors_with_mined_skilled": torch.tensor(
            float(mined_skilled_anchor_count),
            dtype=torch.float32,
            device=embeddings.device,
        ),
        "anchors_with_mined_random": torch.tensor(
            float(mined_random_anchor_count),
            dtype=torch.float32,
            device=embeddings.device,
        ),
    }


def _category_triplet_loss(
    embeddings: Tensor,
    distances: Tensor,
    signer_ids: Tensor,
    anchors: Tensor,
    hardest_positive: Tensor,
    negative_mask: Tensor,
    *,
    margin: float,
    mining: MiningMode,
    hard_negatives: Mapping[int, Tensor] | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor, Tensor]:
    """Compute one category loss, optionally including cached train negatives."""
    zero = embeddings.sum() * 0.0
    positive_by_record = torch.zeros(
        len(signer_ids), dtype=hardest_positive.dtype, device=embeddings.device
    )
    positive_by_record[anchors] = hardest_positive
    losses: list[Tensor] = []
    selected_negatives: list[Tensor] = []
    active_values: list[Tensor] = []
    mined_anchor_count = 0

    for signer_value in torch.unique(signer_ids[anchors]).tolist():
        signer_anchors = anchors[signer_ids[anchors].eq(signer_value)]
        local_mask = negative_mask[signer_anchors]
        candidate_distances = distances[signer_anchors]
        mined = None if hard_negatives is None else hard_negatives.get(int(signer_value))
        if mined is not None and mined.numel():
            mined = mined.detach().to(device=embeddings.device, dtype=embeddings.dtype)
            mined_distances = torch.cdist(
                embeddings[signer_anchors].float(), mined.float(), p=2
            )
            local_mask = torch.cat(
                (
                    local_mask,
                    torch.ones_like(mined_distances, dtype=torch.bool),
                ),
                dim=1,
            )
            candidate_distances = torch.cat(
                (candidate_distances, mined_distances), dim=1
            )
            mined_anchor_count += int(signer_anchors.numel())

        available = local_mask.any(dim=1)
        if not available.any():
            continue
        selected_anchors = signer_anchors[available]
        selected_mask = local_mask[available]
        selected_distances = candidate_distances[available]
        selected_positive = positive_by_record[selected_anchors]
        hardest_negative = selected_distances.masked_fill(
            ~selected_mask, float("inf")
        ).min(dim=1).values

        if mining == "semi-hard":
            semi_hard_mask = (
                selected_mask
                & (selected_distances > selected_positive[:, None])
                & (selected_distances < (selected_positive + margin)[:, None])
            )
            semi_hard_distances = selected_distances.masked_fill(
                ~semi_hard_mask, float("inf")
            )
            selected_negative = torch.where(
                semi_hard_mask.any(dim=1),
                semi_hard_distances.min(dim=1).values,
                hardest_negative,
            )
        else:
            selected_negative = hardest_negative

        per_anchor_loss = F.relu(selected_positive - selected_negative + margin)
        losses.append(per_anchor_loss)
        selected_negatives.append(selected_negative)
        active_values.append((per_anchor_loss > 0).float())

    if not losses:
        zero_count = torch.zeros((), dtype=torch.float32, device=embeddings.device)
        return zero, zero.detach(), zero.detach(), zero_count, zero_count, zero_count

    all_losses = torch.cat(losses)
    all_selected_negatives = torch.cat(selected_negatives)
    all_active = torch.cat(active_values)
    return (
        all_losses.mean(),
        all_selected_negatives.mean().detach(),
        all_active.mean().detach(),
        torch.tensor(
            float(all_losses.numel()),
            dtype=torch.float32,
            device=embeddings.device,
        ),
        torch.tensor(
            float(mined_anchor_count),
            dtype=torch.float32,
            device=embeddings.device,
        ),
        all_active.sum().detach(),
    )


def separate_negative_triplet_loss(
    embeddings: Tensor,
    signer_ids: Tensor,
    is_forgery: Tensor,
    *,
    margin: float = 0.3,
    mining: MiningMode = "batch-hard",
    skilled_weight: float = 1.0,
    random_weight: float = 1.0,
    hard_negative_bank: HardNegativeBank | None = None,
) -> tuple[Tensor, dict[str, Tensor]]:
    """Compute independently mined skilled-forgery and random-impostor losses.

    Every genuine anchor uses its farthest same-signer genuine positive. The skilled
    category contains only forgeries assigned to that signer; the random category
    contains only genuine samples assigned to other signers. The weighted category
    losses are added; a missing category contributes no term and reports zero available
    anchors. The original :func:`triplet_loss` remains unchanged for baseline training.
    """
    if embeddings.ndim != 2 or signer_ids.ndim != 1 or is_forgery.ndim != 1:
        raise ValueError("expected 2D embeddings and 1D signer/forgery labels")
    if (
        embeddings.shape[0] != signer_ids.shape[0]
        or embeddings.shape[0] != is_forgery.shape[0]
    ):
        raise ValueError("embeddings and labels must have the same batch size")
    if mining not in {"semi-hard", "batch-hard"}:
        raise ValueError(f"unsupported mining mode: {mining}")
    if margin <= 0:
        raise ValueError("margin must be positive")
    if skilled_weight < 0 or random_weight < 0:
        raise ValueError("negative-loss weights cannot be negative")
    if skilled_weight == 0 and random_weight == 0:
        raise ValueError("at least one negative-loss weight must be positive")
    if hard_negative_bank is not None:
        for category, candidates_by_signer in (
            ("skilled", hard_negative_bank.skilled_by_signer),
            ("random", hard_negative_bank.random_by_signer),
        ):
            for signer, candidates in candidates_by_signer.items():
                if candidates.ndim != 2 or candidates.shape[1] != embeddings.shape[1]:
                    raise ValueError(
                        f"{category} hard-negative embeddings for signer {signer} "
                        f"must have shape (N, {embeddings.shape[1]})"
                    )
                if not torch.isfinite(candidates).all().item():
                    raise ValueError(
                        f"{category} hard-negative embeddings for signer {signer} "
                        "must be finite"
                    )

    distances = torch.cdist(embeddings.float(), embeddings.float(), p=2)
    same_signer = signer_ids[:, None].eq(signer_ids[None, :])
    genuine = ~is_forgery.bool()
    not_self = ~torch.eye(len(signer_ids), dtype=torch.bool, device=signer_ids.device)
    positives = same_signer & genuine[None, :] & not_self
    skilled_negatives = same_signer & is_forgery.bool()[None, :]
    random_negatives = ~same_signer & genuine[None, :]
    anchors = torch.where(genuine)[0]
    if anchors.numel() == 0:
        raise ValueError("batch must contain at least one genuine anchor")

    positive_mask = positives[anchors]
    if torch.any(positive_mask.sum(dim=1) == 0):
        raise ValueError("each genuine anchor needs another genuine sample from its signer")
    anchor_distances = distances[anchors]
    positive_distances = anchor_distances.masked_fill(
        ~positive_mask, float("-inf")
    )
    hardest_positive = positive_distances.max(dim=1).values
    (
        skilled_loss,
        mean_skilled_negative,
        skilled_active_fraction,
        skilled_anchor_count,
        mined_skilled_anchor_count,
        active_skilled_triplets,
    ) = _category_triplet_loss(
        embeddings,
        distances,
        signer_ids,
        anchors,
        hardest_positive,
        skilled_negatives,
        margin=margin,
        mining=mining,
        hard_negatives=(
            hard_negative_bank.skilled_by_signer
            if hard_negative_bank is not None
            else None
        ),
    )
    (
        random_loss,
        mean_random_negative,
        random_active_fraction,
        random_anchor_count,
        mined_random_anchor_count,
        active_random_triplets,
    ) = _category_triplet_loss(
        embeddings,
        distances,
        signer_ids,
        anchors,
        hardest_positive,
        random_negatives,
        margin=margin,
        mining=mining,
        hard_negatives=(
            hard_negative_bank.random_by_signer
            if hard_negative_bank is not None
            else None
        ),
    )

    weighted_losses: list[Tensor] = []
    has_skilled_candidates = skilled_anchor_count.item() > 0
    has_random_candidates = random_anchor_count.item() > 0
    if not has_skilled_candidates and not has_random_candidates:
        raise ValueError("batch needs skilled or random negatives; none are available")
    if skilled_weight and has_skilled_candidates:
        weighted_losses.append(skilled_loss * skilled_weight)
    if random_weight and has_random_candidates:
        weighted_losses.append(random_loss * random_weight)
    if not weighted_losses:
        raise ValueError(
            "configured negative-loss weights disable all available negative categories"
        )
    total_loss = torch.stack(weighted_losses).sum()

    category_means = [
        value
        for value, count in (
            (mean_skilled_negative, skilled_anchor_count),
            (mean_random_negative, random_anchor_count),
        )
        if count.item() > 0
    ]
    category_active = [
        value
        for value, count in (
            (skilled_active_fraction, skilled_anchor_count),
            (random_active_fraction, random_anchor_count),
        )
        if count.item() > 0
    ]
    return total_loss, {
        "mean_positive": hardest_positive.mean().detach(),
        "mean_negative": torch.stack(category_means).mean().detach(),
        "active_fraction": torch.stack(category_active).mean().detach(),
        "loss_skilled": skilled_loss.detach(),
        "loss_random": random_loss.detach(),
        "mean_negative_skilled": mean_skilled_negative,
        "mean_negative_random": mean_random_negative,
        "active_fraction_skilled": skilled_active_fraction,
        "active_fraction_random": random_active_fraction,
        "anchors_with_skilled": skilled_anchor_count.detach(),
        "anchors_with_random": random_anchor_count.detach(),
        "active_skilled_triplets": active_skilled_triplets,
        "active_random_triplets": active_random_triplets,
        "anchors_with_mined_skilled": mined_skilled_anchor_count.detach(),
        "anchors_with_mined_random": mined_random_anchor_count.detach(),
    }


@torch.no_grad()
def embed_records(
    model: nn.Module,
    records: Sequence[SignatureRecord],
    *,
    already_preprocessed: bool = False,
    device: torch.device | str = "cpu",
    batch_size: int = 64,
    workers: int = 0,
    image_height: int = 256,
    image_width: int = 512,
) -> np.ndarray:
    """Embed ``records`` in order and return an ``(N, embedding_dim)`` float array.

    The output row order matches ``records``, so callers can index embeddings by
    manifest position. This is the embedding routine shared by ``training.evaluate``
    and ``training.fit_fusion``; keeping one implementation guarantees the deep score
    in a fusion fit is computed from the same forward pass as the reported baseline.

    Args:
        model: A trained Siamese embedding model in evaluation mode.
        records: Manifest records to embed.
        already_preprocessed: Forwarded to :class:`SignatureDataset`.
        device: Device used for the forward pass.
        batch_size: DataLoader batch size.
        workers: DataLoader worker count.
    """
    dataset = SignatureDataset(
        records,
        {record.signer_id: 0 for record in records},
        already_preprocessed=already_preprocessed,
        image_height=image_height,
        image_width=image_width,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=workers)
    model.eval()
    chunks = [model(images.to(device)).cpu().numpy() for images, _, _ in loader]
    return np.concatenate(chunks)


def build_hard_negative_bank(
    records: Sequence[SignatureRecord],
    embeddings: np.ndarray,
    signer_to_index: Mapping[str, int],
    *,
    top_k: int = 5,
) -> HardNegativeBank:
    """Mine similar negatives from explicitly train-split records only.

    For each target signer, skilled candidates are that signer's forgeries closest
    to its genuine centroid. Random candidates are genuine images from other
    signers closest to that centroid. The bank contains detached embeddings; current
    batch anchors still receive
    gradients when compared with cached candidates. Bank embeddings are stale between
    refreshes and are never recomputed during an epoch.
    """
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if not records:
        raise ValueError("hard-negative mining requires training records")
    non_train = [record for record in records if record.split.lower() != "train"]
    if non_train:
        raise ValueError(
            "hard-negative mining accepts training records only; "
            f"found split={non_train[0].split!r} for {non_train[0].image_path}"
        )

    vectors = np.asarray(embeddings, dtype=np.float32)
    if vectors.ndim != 2 or vectors.shape[0] != len(records) or vectors.shape[1] == 0:
        raise ValueError("embeddings must have shape (number of training records, dimension)")
    if not np.isfinite(vectors).all():
        raise ValueError("training embeddings must all be finite")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("training embeddings must have non-zero norms")
    unit_vectors = vectors / norms

    genuine_signers = {record.signer_id for record in records if not record.is_forgery}
    if not genuine_signers or "" in genuine_signers:
        raise ValueError("hard-negative mining requires genuine records with signer IDs")
    missing_signers = sorted(genuine_signers.difference(signer_to_index))
    if missing_signers:
        raise ValueError(f"signer_to_index is missing training signers: {missing_signers[:5]}")

    genuine = np.asarray([not record.is_forgery for record in records], dtype=bool)
    forgery = np.asarray(
        [
            record.is_forgery
            and record.target_mapping_status.strip().lower() == "verified"
            and bool(record.target_signer_id.strip())
            and (
                not record.signer_id
                or record.signer_id == record.target_signer_id.strip()
            )
            and record.target_signer_id.strip() in genuine_signers
            for record in records
        ],
        dtype=bool,
    )
    excluded_forgery_count = sum(
        record.is_forgery for record, keep in zip(records, forgery) if not keep
    )
    if excluded_forgery_count:
        warnings.warn(
            f"hard-negative bank excluded {excluded_forgery_count} forged records "
            "without a valid verified target mapping",
            RuntimeWarning,
            stacklevel=2,
        )
    signer_names = sorted(genuine_signers)
    signer_values = [signer_to_index[signer] for signer in signer_names]
    signer_indices = np.full(len(records), -1, dtype=np.int64)
    for index, record in enumerate(records):
        if genuine[index]:
            signer_indices[index] = signer_to_index[record.signer_id]
        elif forgery[index]:
            signer_indices[index] = signer_to_index[record.target_signer_id.strip()]

    centroids: list[np.ndarray] = []
    for signer, signer_value in zip(signer_names, signer_values):
        member_mask = (signer_indices == signer_value) & genuine
        if not member_mask.any():
            raise ValueError(f"training signer {signer} has no genuine embeddings")
        centroid = unit_vectors[member_mask].mean(axis=0)
        centroid_norm = float(np.linalg.norm(centroid))
        if centroid_norm <= 1e-12:
            raise ValueError(f"training signer {signer} has a zero genuine centroid")
        centroids.append(centroid / centroid_norm)
    centroid_matrix = np.stack(centroids)

    genuine_positions = np.flatnonzero(genuine)
    random_scores = centroid_matrix @ unit_vectors[genuine_positions].T
    random_signers = signer_indices[genuine_positions]
    random_by_signer: dict[int, Tensor] = {}
    for row_index, signer_value in enumerate(signer_values):
        scores = random_scores[row_index].copy()
        scores[random_signers == signer_value] = -np.inf
        eligible = np.flatnonzero(np.isfinite(scores))
        if eligible.size:
            count = min(top_k, int(eligible.size))
            local = eligible[np.argpartition(scores[eligible], -count)[-count:]]
            local = local[np.argsort(scores[local])[::-1]]
            positions = genuine_positions[local]
            random_by_signer[signer_value] = torch.from_numpy(
                unit_vectors[positions].copy()
            )

    skilled_by_signer: dict[int, Tensor] = {}
    for row_index, signer_value in enumerate(signer_values):
        positions = np.flatnonzero((signer_indices == signer_value) & forgery)
        if positions.size:
            scores = unit_vectors[positions] @ centroid_matrix[row_index]
            count = min(top_k, int(positions.size))
            chosen = np.argpartition(scores, -count)[-count:]
            chosen = chosen[np.argsort(scores[chosen])[::-1]]
            skilled_by_signer[signer_value] = torch.from_numpy(
                unit_vectors[positions[chosen]].copy()
            )

    return HardNegativeBank(
        skilled_by_signer=skilled_by_signer,
        random_by_signer=random_by_signer,
    )
