"""Split SigResize by writer while preserving corrected manifest mappings."""

from __future__ import annotations

import argparse
import csv
import json
import random
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence


DEFAULT_MANIFEST = Path("training_clean/manifest_train_with_sigresize_v3.csv")
DEFAULT_OUTPUT = Path("training_clean/manifest_sigresize_split_v4.csv")
DEFAULT_AUDIT = Path("training_clean/manifest_sigresize_split_v4_audit.json")
SPLITS = ("train", "val", "test")
EXPECTED_SIGRESIZE_COUNTS = {"genuine": 27, "simple": 36, "skilled": 6}


def _allocate_counts(
    total: int,
    ratios: tuple[float, float, float],
) -> dict[str, int]:
    """Allocate integer counts by largest remainder, resolving ties by split order."""
    if total < 0:
        raise ValueError("total cannot be negative")
    if any(ratio < 0 for ratio in ratios):
        raise ValueError("split ratios cannot be negative")
    if abs(sum(ratios) - 1.0) > 1e-9:
        raise ValueError("train/val/test ratios must sum to 1")

    quotas = [total * ratio for ratio in ratios]
    counts = [int(quota) for quota in quotas]
    remaining = total - sum(counts)
    remainder_order = sorted(
        range(len(SPLITS)),
        key=lambda index: (-(quotas[index] - counts[index]), index),
    )
    for index in remainder_order[:remaining]:
        counts[index] += 1
    return dict(zip(SPLITS, counts, strict=True))


def assign_writer_splits(
    writer_ids: Sequence[str],
    *,
    seed: int,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, str]:
    """Return a reproducible writer-to-split assignment."""
    unique_ids = sorted(set(writer_ids))
    if len(unique_ids) != len(writer_ids):
        raise ValueError("writer_ids must not contain duplicates")
    counts = _allocate_counts(
        len(unique_ids),
        (train_ratio, val_ratio, test_ratio),
    )
    shuffled = unique_ids.copy()
    random.Random(seed).shuffle(shuffled)

    assignment: dict[str, str] = {}
    offset = 0
    for split in SPLITS:
        end = offset + counts[split]
        assignment.update((writer_id, split) for writer_id in shuffled[offset:end])
        offset = end
    return assignment


def _is_forgery(row: dict[str, str]) -> bool:
    value = row.get("is_forgery", "").strip().lower()
    if value not in {"true", "false"}:
        raise ValueError(f"invalid is_forgery value: {value!r}")
    return value == "true"


def _writer_for_row(row: dict[str, str]) -> str:
    if _is_forgery(row):
        return row.get("target_signer_id", "").strip()
    return row.get("signer_id", "").strip()


def validate_split_integrity(rows: Sequence[dict[str, str]]) -> None:
    """Reject writer overlap and any forgery whose target is not in its split."""
    writer_splits: dict[str, set[str]] = defaultdict(set)
    genuine_by_split: dict[str, set[str]] = defaultdict(set)
    forgery_targets: list[tuple[int, str, str]] = []

    for index, row in enumerate(rows, start=2):
        split = row.get("split", "").strip().lower()
        if split == "validation":
            split = "val"
        if split not in SPLITS:
            raise ValueError(f"row {index}: invalid split {split!r}")

        writer_id = _writer_for_row(row)
        if not writer_id:
            label = "target_signer_id" if _is_forgery(row) else "signer_id"
            raise ValueError(f"row {index}: empty {label}")
        writer_splits[writer_id].add(split)

        if _is_forgery(row):
            if row.get("target_mapping_status", "").strip().lower() != "verified":
                raise ValueError(f"row {index}: forgery target mapping is not verified")
            if row.get("signer_id", "").strip():
                raise ValueError(f"row {index}: forgery signer_id must be empty")
            forgery_targets.append((index, writer_id, split))
        else:
            genuine_by_split[split].add(writer_id)

    overlapping = {
        writer: sorted(splits)
        for writer, splits in writer_splits.items()
        if len(splits) > 1
    }
    if overlapping:
        raise ValueError(f"writers overlap across splits: {overlapping}")

    for row_index, target, split in forgery_targets:
        if target not in genuine_by_split[split]:
            raise ValueError(
                f"row {row_index}: forgery target {target!r} has no genuine "
                f"sample in split {split!r}"
            )


def _split_counts(rows: Sequence[dict[str, str]]) -> dict[str, dict[str, dict[str, int]]]:
    row_counts: Counter[tuple[str, str]] = Counter()
    writer_ids: dict[tuple[str, str], set[str]] = defaultdict(set)
    for row in rows:
        dataset = row["dataset"].strip()
        split = row["split"].strip().lower()
        if split == "validation":
            split = "val"
        key = (dataset, split)
        row_counts[key] += 1
        writer_ids[key].add(_writer_for_row(row))

    datasets = sorted({dataset for dataset, _ in row_counts})
    return {
        dataset: {
            split: {
                "rows": row_counts[(dataset, split)],
                "writers": len(writer_ids[(dataset, split)]),
            }
            for split in SPLITS
        }
        for dataset in datasets
    }


def split_manifest(
    manifest_path: Path,
    output_path: Path,
    audit_path: Path,
    *,
    seed: int = 42,
    train_ratio: float = 0.70,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
) -> dict[str, object]:
    """Create and validate a new writer-disjoint manifest without changing the source."""
    manifest_path = manifest_path.expanduser().resolve()
    output_path = output_path.expanduser().resolve()
    audit_path = audit_path.expanduser().resolve()
    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)
    if output_path.exists() or audit_path.exists():
        raise FileExistsError("refusing to overwrite an existing manifest or audit")
    if output_path == manifest_path:
        raise ValueError("output manifest must differ from the source manifest")

    with manifest_path.open(newline="", encoding="utf-8-sig") as file:
        reader = csv.DictReader(file)
        fields = reader.fieldnames or []
        required = {
            "image_path",
            "dataset",
            "split",
            "is_forgery",
            "signer_id",
            "target_signer_id",
            "target_mapping_status",
            "forgery_category",
        }
        missing = required.difference(fields)
        if missing:
            raise ValueError(f"source manifest missing columns: {sorted(missing)}")
        rows = list(reader)

    sigresize_rows = [row for row in rows if row["dataset"].strip() == "SigResize"]
    if not sigresize_rows:
        raise ValueError("source manifest contains no SigResize rows")
    if any(row["split"].strip().lower() != "train" for row in sigresize_rows):
        raise ValueError("source manifest must have SigResize train-only before re-splitting")

    writer_categories: dict[str, Counter[str]] = defaultdict(Counter)
    for row in sigresize_rows:
        writer_id = _writer_for_row(row)
        if not writer_id.startswith("SigResize-"):
            raise ValueError(f"invalid SigResize writer identity: {writer_id!r}")
        category = row["forgery_category"].strip().lower()
        if category not in EXPECTED_SIGRESIZE_COUNTS:
            raise ValueError(f"unexpected SigResize forgery_category: {category!r}")
        if _is_forgery(row) != (category != "genuine"):
            raise ValueError(f"row for {writer_id} has conflicting category and forgery label")
        writer_categories[writer_id][category] += 1

    if len(writer_categories) != 115:
        raise ValueError(f"expected 115 SigResize writers, found {len(writer_categories)}")
    expected_counts = Counter(EXPECTED_SIGRESIZE_COUNTS)
    invalid_writers = {
        writer: dict(counts)
        for writer, counts in writer_categories.items()
        if counts != expected_counts
    }
    if invalid_writers:
        raise ValueError(f"unexpected SigResize per-writer category counts: {invalid_writers}")

    assignment = assign_writer_splits(
        list(writer_categories),
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        test_ratio=test_ratio,
    )
    split_rows: list[dict[str, str]] = []
    for original in rows:
        row = dict(original)
        if row["dataset"].strip() == "SigResize":
            row["split"] = assignment[_writer_for_row(row)]
        split_rows.append(row)

    validate_split_integrity(split_rows)
    for row, split_row in zip(rows, split_rows, strict=True):
        if (
            row["dataset"].strip() != "SigResize"
            and row["split"] != split_row["split"]
        ):
            raise AssertionError(f"non-SigResize split changed: {row['image_path']}")

    split_distribution = Counter(assignment.values())
    counts_by_dataset = _split_counts(split_rows)
    report: dict[str, object] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_manifest": str(manifest_path),
        "output_manifest": str(output_path),
        "seed": seed,
        "ratios": {"train": train_ratio, "val": val_ratio, "test": test_ratio},
        "sigresize_writers_by_split": dict(split_distribution),
        "rows_and_writers_by_dataset_split": counts_by_dataset,
        "total_rows": len(split_rows),
        "writer_split_overlap": False,
        "forgery_target_split_mismatches": 0,
    }

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(split_rows)
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--test-ratio", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    report = split_manifest(
        args.manifest,
        args.output,
        args.audit,
        seed=args.seed,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
