"""Repeated random-reference evaluation with validation-only FAR calibration.

Each validation/test writer is enrolled with N random genuine samples. The same
enrollment/query rules are used for both splits, and all unselected genuine samples are
available as queries. A single threshold per N is calibrated from validation skilled
and random impostor scores, then applied unchanged to test.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from scoring.fusion import Enrollment, enroll_and_build_queries, score_queries
from scoring.metrics import eer_threshold, rates_at_threshold, threshold_at_far
from training.protocol import reference_draw_seed
from training.stage3_metric_learning import (
    SignatureRecord,
    SiameseSignatureModel,
    checkpoint_pooling_mode,
    embed_records,
    read_split,
    source_group,
    validate_checkpoint_image_size,
)


@dataclass(frozen=True)
class ScoredDraw:
    scores: dict[str, np.ndarray]
    datasets: dict[str, list[str]]
    enrollment: Enrollment


def _dataset_name(record: SignatureRecord) -> str:
    dataset = record.dataset.strip()
    if dataset:
        return dataset
    group = source_group(record)
    return "BHSig260" if group.startswith("BHSig260-") else group


def _validate_records(
    records: Sequence[SignatureRecord], reference_counts: Sequence[int]
) -> dict[str, str]:
    """Require each evaluated writer to support references plus genuine queries."""
    genuine_counts: dict[str, int] = {}
    forgery_counts: dict[str, int] = {}
    datasets: dict[str, str] = {}
    for record in records:
        signer = record.signer_id
        dataset = _dataset_name(record)
        previous = datasets.setdefault(signer, dataset)
        if previous != dataset:
            raise ValueError(f"signer {signer!r} appears in multiple datasets")
        counts = forgery_counts if record.is_forgery else genuine_counts
        counts[signer] = counts.get(signer, 0) + 1

    max_references = max(reference_counts)
    insufficient = sorted(
        signer for signer in datasets if genuine_counts.get(signer, 0) < max_references + 1
    )
    if insufficient:
        raise ValueError(
            f"each writer needs at least {max_references + 1} genuine records "
            f"for references and genuine queries; insufficient writers: {insufficient}"
        )
    no_forgery = sorted(
        signer for signer in datasets if forgery_counts.get(signer, 0) == 0
    )
    if no_forgery:
        raise ValueError(f"writers have no mapped skilled-forgery queries: {no_forgery}")
    return datasets


def score_reference_draw(
    records: Sequence[SignatureRecord],
    embeddings: np.ndarray,
    reference_count: int,
    *,
    seed: int,
    dataset_by_signer: dict[str, str] | None = None,
) -> ScoredDraw:
    """Score one seeded enrollment draw, preserving target-dataset labels."""
    if dataset_by_signer is None:
        dataset_by_signer = {record.signer_id: _dataset_name(record) for record in records}
    enrollment = enroll_and_build_queries(
        records,
        reference_count,
        seed=seed,
        reference_selection="random",
        embeddings=embeddings,
        max_random_queries=None,
    )
    scores = score_queries(embeddings, [], enrollment)
    datasets = {
        kind: [
            dataset_by_signer[query.target_signer]
            for query in enrollment.queries
            if query.kind == kind
        ]
        for kind in ("genuine", "skilled", "random")
    }
    for kind in datasets:
        if len(datasets[kind]) != len(scores[f"deep_{kind}"]):
            raise RuntimeError(f"{kind} scores and target-dataset labels are misaligned")
    return ScoredDraw(scores=scores, datasets=datasets, enrollment=enrollment)


def _selected_scores(
    draw: ScoredDraw, kind: str, dataset: str | None = None
) -> np.ndarray:
    values = draw.scores[f"deep_{kind}"]
    if dataset is None:
        return values
    labels = np.asarray(draw.datasets[kind], dtype=object)
    return values[labels == dataset]


def _concatenate_scores(
    draws: Sequence[ScoredDraw], kind: str, dataset: str | None = None
) -> np.ndarray:
    arrays = [_selected_scores(draw, kind, dataset) for draw in draws]
    nonempty = [array for array in arrays if array.size]
    return np.concatenate(nonempty) if nonempty else np.asarray([], dtype=np.float64)


def _combined_negative_scores(draws: Sequence[ScoredDraw]) -> np.ndarray:
    return np.concatenate(
        (
            _concatenate_scores(draws, "skilled"),
            _concatenate_scores(draws, "random"),
        )
    )


def _combined_metrics_for_scores(
    genuine: np.ndarray,
    negatives: np.ndarray,
    validation_eer_threshold: float,
) -> dict[str, float | int]:
    split_eer_threshold, split_eer = eer_threshold(genuine, negatives)
    far_at_eer, frr_at_eer = rates_at_threshold(genuine, negatives, split_eer_threshold)
    far_at_validation_threshold, frr_at_validation_threshold = rates_at_threshold(
        genuine, negatives, validation_eer_threshold
    )
    return {
        "eer": split_eer,
        "eer_threshold": split_eer_threshold,
        "far_at_eer_threshold": far_at_eer,
        "frr_at_eer_threshold": frr_at_eer,
        "validation_eer_threshold": validation_eer_threshold,
        "far_at_validation_eer_threshold": far_at_validation_threshold,
        "frr_at_validation_eer_threshold": frr_at_validation_threshold,
        "genuine_queries": int(genuine.size),
        "negative_comparisons": int(negatives.size),
    }


def _calibrate_combined_eer_threshold(
    validation_draws: Sequence[ScoredDraw],
) -> tuple[float, dict[str, float | int]]:
    genuine = _concatenate_scores(validation_draws, "genuine")
    negatives = _combined_negative_scores(validation_draws)
    threshold, validation_eer = eer_threshold(genuine, negatives)
    far, frr = rates_at_threshold(genuine, negatives, threshold)
    return threshold, {
        "threshold": threshold,
        "eer": validation_eer,
        "far": far,
        "frr": frr,
        "genuine_queries": int(genuine.size),
        "negative_comparisons": int(negatives.size),
    }


def _mean_spread(values: Sequence[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise ValueError("cannot summarize an empty set of repeated metrics")
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else 0.0,
        "draws": int(array.size),
    }


def _metrics_for_scores(
    genuine: np.ndarray,
    skilled: np.ndarray,
    random: np.ndarray,
    threshold: float,
) -> dict[str, object]:
    if genuine.size == 0 or skilled.size == 0 or random.size == 0:
        raise ValueError("EER and operating metrics require genuine, skilled, and random scores")
    _, eer_skilled = eer_threshold(genuine, skilled)
    _, eer_random = eer_threshold(genuine, random)
    far_skilled, frr = rates_at_threshold(genuine, skilled, threshold)
    far_random, _ = rates_at_threshold(genuine, random, threshold)
    return {
        "eer_skilled": eer_skilled,
        "eer_random": eer_random,
        "far_skilled_at_threshold": far_skilled,
        "far_random_at_threshold": far_random,
        "frr_at_threshold": frr,
        "genuine_queries": int(genuine.size),
        "skilled_queries": int(skilled.size),
        "random_impostor_pairs": int(random.size),
    }


def _repeat_summary(
    draws: Sequence[ScoredDraw],
    threshold: float,
    dataset: str | None = None,
) -> dict[str, object]:
    per_draw = [
        _metrics_for_scores(
            _selected_scores(draw, "genuine", dataset),
            _selected_scores(draw, "skilled", dataset),
            _selected_scores(draw, "random", dataset),
            threshold,
        )
        for draw in draws
    ]
    result: dict[str, object] = {
        metric: _mean_spread([float(row[metric]) for row in per_draw])
        for metric in (
            "eer_skilled",
            "eer_random",
            "far_skilled_at_threshold",
            "far_random_at_threshold",
            "frr_at_threshold",
        )
    }
    result["draws"] = len(draws)
    return result


def _calibrate_threshold(
    validation_draws: Sequence[ScoredDraw], target_far: float
) -> tuple[float, dict[str, float]]:
    genuine = _concatenate_scores(validation_draws, "genuine")
    skilled = _concatenate_scores(validation_draws, "skilled")
    random = _concatenate_scores(validation_draws, "random")
    skilled_threshold, _ = threshold_at_far(genuine, skilled, target_far)
    random_threshold, _ = threshold_at_far(genuine, random, target_far)
    threshold = max(skilled_threshold, random_threshold)
    far_skilled, frr = rates_at_threshold(genuine, skilled, threshold)
    far_random, _ = rates_at_threshold(genuine, random, threshold)
    return threshold, {
        "target_far": target_far,
        "skilled_component_threshold": skilled_threshold,
        "random_component_threshold": random_threshold,
        "threshold": threshold,
        "validation_far_skilled": far_skilled,
        "validation_far_random": far_random,
        "validation_frr": frr,
    }


def _split_report(
    draws: Sequence[ScoredDraw],
    threshold: float,
    datasets: Sequence[str],
) -> dict[str, object]:
    pooled_draw_summary = _repeat_summary(draws, threshold)
    pooled_aggregate = _metrics_for_scores(
        _concatenate_scores(draws, "genuine"),
        _concatenate_scores(draws, "skilled"),
        _concatenate_scores(draws, "random"),
        threshold,
    )
    per_dataset = {}
    for dataset in datasets:
        dataset_summary = _repeat_summary(draws, threshold, dataset)
        dataset_aggregate = _metrics_for_scores(
            _concatenate_scores(draws, "genuine", dataset),
            _concatenate_scores(draws, "skilled", dataset),
            _concatenate_scores(draws, "random", dataset),
            threshold,
        )
        dataset_summary["aggregated_draw_scores"] = dataset_aggregate
        per_dataset[dataset] = dataset_summary
    pooled_draw_summary["aggregated_draw_scores"] = pooled_aggregate
    return {"pooled": pooled_draw_summary, "per_dataset": per_dataset}


def _eer_operating_point(
    draws: Sequence[ScoredDraw],
    dataset: str | None = None,
) -> dict[str, float | int]:
    """Return skilled, random, and combined EER thresholds plus rates at those thresholds."""
    genuine = _concatenate_scores(draws, "genuine", dataset)
    skilled = _concatenate_scores(draws, "skilled", dataset)
    random = _concatenate_scores(draws, "random", dataset)

    skilled_threshold, skilled_eer = eer_threshold(genuine, skilled)
    random_threshold, random_eer = eer_threshold(genuine, random)
    negatives = np.concatenate((skilled, random))
    combined_threshold, combined_eer = eer_threshold(genuine, negatives)

    skilled_far_at_skilled_eer, skilled_frr = rates_at_threshold(
        genuine, skilled, skilled_threshold
    )
    random_far_at_random_eer, random_frr = rates_at_threshold(
        genuine, random, random_threshold
    )
    combined_far, combined_frr = rates_at_threshold(
        genuine, negatives, combined_threshold
    )

    return {
        "skilled_eer": skilled_eer,
        "skilled_eer_threshold": skilled_threshold,
        "skilled_far_at_eer_threshold": skilled_far_at_skilled_eer,
        "skilled_frr_at_eer_threshold": skilled_frr,
        "random_eer": random_eer,
        "random_eer_threshold": random_threshold,
        "random_far_at_eer_threshold": random_far_at_random_eer,
        "random_frr_at_eer_threshold": random_frr,
        "combined_eer": combined_eer,
        "combined_eer_threshold": combined_threshold,
        "combined_far_at_eer_threshold": combined_far,
        "combined_frr_at_eer_threshold": combined_frr,
        "genuine_queries": int(genuine.size),
        "skilled_queries": int(skilled.size),
        "random_impostor_pairs": int(random.size),
    }


def evaluate_splits(
    validation_records: Sequence[SignatureRecord],
    test_records: Sequence[SignatureRecord],
    validation_embeddings: np.ndarray,
    test_embeddings: np.ndarray,
    *,
    reference_counts: Sequence[int] = (1, 2, 3),
    repeats: int = 20,
    seed: int = 42,
    target_far: float | None = None,
    target_frr: float | None = 0.10,
) -> dict[str, object]:
    """Evaluate repeated enrollment draws and calibrate only on validation scores."""
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    if seed < 0:
        raise ValueError("seed cannot be negative")
    if not reference_counts or any(count < 1 for count in reference_counts):
        raise ValueError("reference_counts must contain positive integers")
    if target_far is not None and not 0.0 < target_far < 1.0:
        raise ValueError("target FAR must be strictly between 0 and 1")
    if target_frr is not None and not 0.0 < target_frr < 1.0:
        raise ValueError("target FRR must be strictly between 0 and 1")
    val_datasets = _validate_records(validation_records, reference_counts)
    test_datasets = _validate_records(test_records, reference_counts)
    dataset_names = sorted(set(val_datasets.values()) | set(test_datasets.values()))

    report: dict[str, object] = {
        "protocol": {
            "reference_selection": "uniform random from genuine samples",
            "reference_counts": list(reference_counts),
            "reference_repeats": repeats,
            "seed": seed,
            "random_query_pool": (
                "genuine samples from other writers, excluding every writer's enrollment "
                "references"
            ),
            "random_query_dataset_grouping": "claimed/target writer dataset",
            "threshold_calibration": (
                "fixed-FAR validation calibration when target_far is provided; "
                "otherwise the combined validation-EER threshold is used"
            ),
            "combined_eer_threshold_calibration": (
                "validation only; EER threshold from pooled genuine and all negative scores"
            ),
            "target_far": target_far,
            "target_frr": target_frr,
        },
        "by_reference_count": {},
    }
    results = report["by_reference_count"]
    assert isinstance(results, dict)

    for count in reference_counts:
        draws_by_split: dict[str, list[ScoredDraw]] = {}
        for split, records, embeddings, dataset_map in (
            ("val", validation_records, validation_embeddings, val_datasets),
            ("test", test_records, test_embeddings, test_datasets),
        ):
            draws_by_split[split] = [
                score_reference_draw(
                    records,
                    embeddings,
                    count,
                    seed=reference_draw_seed(
                        seed,
                        count,
                        repeat,
                        split=split,
                    ),
                    dataset_by_signer=dataset_map,
                )
                for repeat in range(repeats)
            ]

        combined_eer_threshold, combined_eer_calibration = (
            _calibrate_combined_eer_threshold(draws_by_split["val"])
        )
        if target_far is None:
            threshold = combined_eer_threshold
            calibration = {
                "calibration_mode": "combined_validation_eer",
                **combined_eer_calibration,
            }
        else:
            threshold, calibration = _calibrate_threshold(
                draws_by_split["val"], target_far
            )
        val_report = _split_report(draws_by_split["val"], threshold, dataset_names)
        test_report = _split_report(draws_by_split["test"], threshold, dataset_names)
        for split, split_report in (
            ("val", val_report),
            ("test", test_report),
        ):
            genuine = _concatenate_scores(draws_by_split[split], "genuine")
            negatives = _combined_negative_scores(draws_by_split[split])
            split_report["pooled"]["combined"] = _combined_metrics_for_scores(
                genuine,
                negatives,
                combined_eer_threshold,
            )
            split_report["eer_operating_points"] = {
                "pooled": _eer_operating_point(
                    draws_by_split[split],
                    dataset=None,
                ),
                **{
                    dataset: _eer_operating_point(
                        draws_by_split[split],
                        dataset=dataset,
                    )
                    for dataset in dataset_names
                },
            }
        test_aggregate = test_report["pooled"]["aggregated_draw_scores"]
        assert isinstance(test_aggregate, dict)
        if target_far is not None:
            test_aggregate["targets_met"] = {
                "skilled_far_at_or_below_target": (
                    float(test_aggregate["far_skilled_at_threshold"]) <= target_far
                ),
                "random_far_at_or_below_target": (
                    float(test_aggregate["far_random_at_threshold"]) <= target_far
                ),
                "frr_below_target": (
                    target_frr is not None
                    and float(test_aggregate["frr_at_threshold"]) < target_frr
                ),
            }
        results[str(count)] = {
            "draw_seeds": {
                split: [
                    reference_draw_seed(seed, count, repeat, split=split)
                    for repeat in range(repeats)
                ]
                for split in ("val", "test")
            },
            "threshold_calibration": calibration,
            "combined_eer_threshold_calibration": combined_eer_calibration,
            "validation": val_report,
            "test": test_report,
        }
    return report


def _parse_counts(value: str) -> list[int]:
    try:
        counts = sorted({int(item.strip()) for item in value.split(",") if item.strip()})
    except ValueError as error:
        raise argparse.ArgumentTypeError("reference counts must be comma-separated integers") from error
    if not counts or any(count < 1 for count in counts):
        raise argparse.ArgumentTypeError("reference counts must be positive integers")
    return counts


def _device(value: str) -> torch.device:
    if value != "auto":
        return torch.device(value)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--already-preprocessed", action="store_true")
    parser.add_argument("--image-height", type=int, default=256)
    parser.add_argument("--image-width", type=int, default=512)
    parser.add_argument("--reference-counts", type=_parse_counts, default=[1, 2, 3])
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--target-far",
        type=float,
        default=None,
        help="Optional fixed-FAR calibration; omitted means combined validation-EER threshold.",
    )
    parser.add_argument(
        "--target-frr",
        type=float,
        default=0.10,
        help="Target FRR label used only in targets_met reporting.",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.workers < 0 or args.batch_size < 1:
        parser.error("--repeats and --batch-size must be positive; --workers cannot be negative")
    if args.seed < 0:
        parser.error("--seed cannot be negative")
    if args.target_far is not None and not 0.0 < args.target_far < 1.0:
        parser.error("--target-far must be strictly between 0 and 1")
    if not 0.0 < args.target_frr < 1.0:
        parser.error("--target-frr must be strictly between 0 and 1")

    root = (args.image_root or args.manifest.parent).resolve()
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    validate_checkpoint_image_size(
        checkpoint,
        image_height=args.image_height,
        image_width=args.image_width,
        checkpoint_path=args.checkpoint,
    )
    model = SiameseSignatureModel(
        pretrained=False,
        embedding_dim=checkpoint["embedding_dim"],
        pooling_mode=checkpoint_pooling_mode(checkpoint),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    device = _device(args.device)
    model.to(device)
    model.eval()

    validation_records = read_split(args.manifest, root, {"val", "validation"})
    test_records = read_split(args.manifest, root, {"test"})
    validation_embeddings = embed_records(
        model,
        validation_records,
        already_preprocessed=args.already_preprocessed,
        device=device,
        batch_size=args.batch_size,
        workers=args.workers,
        image_height=args.image_height,
        image_width=args.image_width,
    )
    test_embeddings = embed_records(
        model,
        test_records,
        already_preprocessed=args.already_preprocessed,
        device=device,
        batch_size=args.batch_size,
        workers=args.workers,
        image_height=args.image_height,
        image_width=args.image_width,
    )
    report = evaluate_splits(
        validation_records,
        test_records,
        validation_embeddings,
        test_embeddings,
        reference_counts=args.reference_counts,
        repeats=args.repeats,
        seed=args.seed,
        target_far=args.target_far,
        target_frr=args.target_frr,
    )
    rendered = json.dumps(report, indent=2)
    print(rendered)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(rendered + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
