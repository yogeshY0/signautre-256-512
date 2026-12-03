"""Read-only diagnostic audit of SigResize verification errors.

The model-scoring path reuses the repository's manifest reader, embedding function,
medoid selector, query builder, score function, and validation EER threshold protocol.
No training, image, or manifest files are modified.

Example:
    python tools/audit_sigresize.py \
        --manifest training_clean/manifest_clean.csv \
        --checkpoint 42=best_model.pt \
        --checkpoint 43=ckpt_seed43/best_model.pt \
        --checkpoint 44=ckpt_seed44/best_model.pt
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import re
import sys
from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Sequence

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Allow ``python tools/audit_sigresize.py`` as well as module-style invocation.
REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
if str(REPOSITORY_ROOT) not in sys.path:
    sys.path.insert(0, str(REPOSITORY_ROOT))

from scoring.fusion import Enrollment, Query, score_queries
from scoring.metrics import eer_threshold, rates_at_threshold
from scoring.reference_selection import select_reference_indices
from training.stage3_metric_learning import (
    SignatureRecord,
    SiameseSignatureModel,
    checkpoint_pooling_mode,
    embed_records,
    read_split,
    validate_checkpoint_image_size,
)

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 512
INK_THRESHOLD = 200
NEAR_BLANK_RATIO = 0.001
PHASH_MAX_DISTANCE = 4
NEAR_DUPLICATE_COSINE = 0.97
NEAR_DUPLICATE_IOU = 0.70
FOCUS_SIGNERS_DEFAULT = ("SigResize_99", "SigResize_22", "SigResize_56")
PROPERTY_COLUMNS = (
    "ink_ratio",
    "bbox_width",
    "bbox_height",
    "bbox_area_fraction",
    "left_margin",
    "top_margin",
    "right_margin",
    "bottom_margin",
    "stroke_width",
    "gray_levels",
)


@dataclass(frozen=True)
class ManifestImage:
    path: Path
    rel_path: str
    signer_id: str
    dataset: str
    split: str
    is_forgery: bool


@dataclass
class ImageAudit:
    row: ManifestImage
    height: int
    width: int
    ink_pixels: int
    pixel_sha256: str
    phash: int
    properties: dict[str, float | int | None]


@dataclass
class SplitScores:
    name: str
    records: list[SignatureRecord]
    embeddings: np.ndarray
    references: dict[str, list[int]]
    queries: dict[str, list[Any]]
    scores: dict[str, np.ndarray]

    @property
    def query_score(self) -> dict[tuple[str, int, str], float]:
        result: dict[tuple[str, int, str], float] = {}
        for kind in ("genuine", "skilled", "random"):
            queries = self.queries[kind]
            values = self.scores[f"deep_{kind}"]
            result.update(
                {
                    (kind, query.index, query.target_signer): float(score)
                    for query, score in zip(queries, values)
                }
            )
        return result


def _parse_bool(value: str, *, row_number: int) -> bool:
    text = value.strip().lower()
    if text in {"1", "true", "yes"}:
        return True
    if text in {"0", "false", "no"}:
        return False
    raise ValueError(f"manifest row {row_number}: invalid is_forgery value {value!r}")


def read_manifest_rows(manifest: Path, image_root: Path) -> list[ManifestImage]:
    required = {"image_path", "signer_id", "dataset", "split", "is_forgery"}
    rows: list[ManifestImage] = []
    with manifest.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"manifest is missing columns: {', '.join(sorted(missing))}")
        for line, raw in enumerate(reader, start=2):
            rel_path = raw["image_path"].strip()
            signer = raw["signer_id"].strip()
            dataset = raw["dataset"].strip()
            split = raw["split"].strip().lower()
            if not rel_path or not signer or not dataset:
                raise ValueError(f"manifest row {line}: path, signer_id, and dataset are required")
            if split not in {"train", "val", "validation", "test"}:
                raise ValueError(f"manifest row {line}: invalid split {split!r}")
            path = Path(rel_path).expanduser()
            if not path.is_absolute():
                path = image_root / path
            rows.append(
                ManifestImage(
                    path=path.resolve(),
                    rel_path=rel_path,
                    signer_id=signer,
                    dataset=dataset,
                    split="val" if split == "validation" else split,
                    is_forgery=_parse_bool(raw["is_forgery"], row_number=line),
                )
            )
    if not rows:
        raise ValueError(f"manifest contains no rows: {manifest}")
    return rows


def _phash(gray: np.ndarray) -> int:
    resized = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    transformed = cv2.dct(resized.astype(np.float32))
    low = transformed[:8, :8].ravel()[1:]
    median = float(np.median(low))
    value = 0
    for bit in low >= median:
        value = (value << 1) | int(bit)
    return value


def _stroke_width(ink: np.ndarray) -> float | None:
    if int(ink.sum()) < 20:
        return None
    distance = cv2.distanceTransform(ink.astype(np.uint8), cv2.DIST_L2, 5)
    ridge = (distance >= cv2.dilate(distance, np.ones((3, 3), np.uint8)) - 1e-6) & (
        distance > 0.5
    )
    if not ridge.any():
        return None
    return float(2.0 * np.median(distance[ridge]))


def inspect_image(row: ManifestImage) -> ImageAudit:
    gray = cv2.imread(str(row.path), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"could not decode image: {row.path}")
    if gray.ndim != 2:
        raise ValueError(f"expected a grayscale image: {row.path}")
    ink = gray < INK_THRESHOLD
    ink_pixels = int(ink.sum())
    height, width = gray.shape
    properties: dict[str, float | int | None] = {
        "ink_ratio": ink_pixels / float(gray.size),
        "bbox_width": None,
        "bbox_height": None,
        "bbox_area_fraction": None,
        "left_margin": None,
        "top_margin": None,
        "right_margin": None,
        "bottom_margin": None,
        "stroke_width": _stroke_width(ink),
        "gray_levels": int(np.unique(gray).size),
    }
    if ink_pixels:
        ys, xs = np.nonzero(ink)
        x0, x1 = int(xs.min()), int(xs.max()) + 1
        y0, y1 = int(ys.min()), int(ys.max()) + 1
        box_width, box_height = x1 - x0, y1 - y0
        properties.update(
            {
                "bbox_width": box_width,
                "bbox_height": box_height,
                "bbox_area_fraction": box_width * box_height / float(width * height),
                "left_margin": x0,
                "top_margin": y0,
                "right_margin": width - x1,
                "bottom_margin": height - y1,
            }
        )
    return ImageAudit(
        row=row,
        height=int(height),
        width=int(width),
        ink_pixels=ink_pixels,
        pixel_sha256=hashlib.sha256(gray.tobytes()).hexdigest(),
        phash=_phash(gray),
        properties=properties,
    )


class BKTree:
    """Small Hamming-distance index for 64-bit perceptual hashes."""

    def __init__(self) -> None:
        self.values: dict[int, list[int]] = {}
        self.children: dict[int, dict[int, int]] = {}
        self.root: int | None = None

    def add(self, value: int, row_index: int) -> None:
        if self.root is None:
            self.root = value
            self.values[value] = [row_index]
            self.children[value] = {}
            return
        node = self.root
        while True:
            distance = (value ^ node).bit_count()
            if distance == 0:
                self.values[node].append(row_index)
                return
            child = self.children[node].get(distance)
            if child is None:
                self.children[node][distance] = value
                self.values[value] = [row_index]
                self.children[value] = {}
                return
            node = child

    def search(self, value: int, radius: int) -> list[tuple[int, int]]:
        if self.root is None:
            return []
        found: list[tuple[int, int]] = []
        stack = [self.root]
        while stack:
            node = stack.pop()
            distance = (value ^ node).bit_count()
            if distance <= radius:
                found.append((node, distance))
            low, high = distance - radius, distance + radius
            stack.extend(
                child
                for edge, child in self.children[node].items()
                if low <= edge <= high
            )
        return found


def _image_property_rows(images: Sequence[ImageAudit]) -> list[dict[str, Any]]:
    rows = []
    for image in images:
        row: dict[str, Any] = {
            "image_path": str(image.row.path),
            "relative_path": image.row.rel_path,
            "split": image.row.split,
            "dataset": image.row.dataset,
            "signer_id": image.row.signer_id,
            "kind": "skilled" if image.row.is_forgery else "genuine",
            "height": image.height,
            "width": image.width,
            "ink_pixels": image.ink_pixels,
            "blank": image.ink_pixels == 0,
            "nearly_blank": image.properties["ink_ratio"] < NEAR_BLANK_RATIO,
            "pixel_sha256": image.pixel_sha256,
            "phash": f"{image.phash:016x}",
        }
        row.update(image.properties)
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: Sequence[dict[str, Any]], columns: Sequence[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    names = list(columns or (list(rows[0]) if rows else ["no_rows"]))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=names, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _property_summary(images: Sequence[ImageAudit]) -> list[dict[str, Any]]:
    buckets: dict[tuple[str, str, str, str], list[ImageAudit]] = defaultdict(list)
    for image in images:
        row = image.row
        kind = "skilled" if row.is_forgery else "genuine"
        buckets[("dataset", row.split, row.dataset, kind)].append(image)
        buckets[("signer", row.split, row.signer_id, kind)].append(image)
    summaries = []
    for (level, split, group, kind), members in sorted(buckets.items()):
        output: dict[str, Any] = {
            "summary_level": level,
            "split": split,
            "group": group,
            "kind": kind,
            "n_images": len(members),
        }
        for feature in PROPERTY_COLUMNS:
            values = np.asarray(
                [
                    image.properties[feature]
                    for image in members
                    if image.properties[feature] is not None
                ],
                dtype=np.float64,
            )
            output[f"{feature}_median"] = float(np.median(values)) if values.size else None
            output[f"{feature}_p10"] = float(np.percentile(values, 10)) if values.size else None
            output[f"{feature}_p90"] = float(np.percentile(values, 90)) if values.size else None
        summaries.append(output)
    return summaries


def _duplicate_pairs(images: Sequence[ImageAudit]) -> list[dict[str, Any]]:
    exact_groups: dict[str, list[int]] = defaultdict(list)
    tree = BKTree()
    for index, image in enumerate(images):
        exact_groups[image.pixel_sha256].append(index)
        tree.add(image.phash, index)

    candidates: set[tuple[int, int]] = set()
    for index, image in enumerate(images):
        for hash_value, _distance in tree.search(image.phash, PHASH_MAX_DISTANCE):
            for other in tree.values[hash_value]:
                if other > index:
                    candidates.add((index, other))

    for members in exact_groups.values():
        if len(members) > 1:
            candidates.update(itertools.combinations(members, 2))

    results: list[dict[str, Any]] = []
    for first, second in sorted(candidates):
        one, two = images[first], images[second]
        cross_split = one.row.split != two.row.split
        same_signer_genuine_forgery = (
            one.row.signer_id == two.row.signer_id
            and one.row.is_forgery != two.row.is_forgery
        )
        exact = one.pixel_sha256 == two.pixel_sha256
        if not (cross_split or same_signer_genuine_forgery):
            continue
        cosine, mask_iou = _verify_duplicate_candidate(one.row.path, two.row.path)
        results.append(
            {
                "path_a": str(one.row.path),
                "path_b": str(two.row.path),
                "dataset_a": one.row.dataset,
                "dataset_b": two.row.dataset,
                "signer_a": one.row.signer_id,
                "signer_b": two.row.signer_id,
                "split_a": one.row.split,
                "split_b": two.row.split,
                "kind_a": "skilled" if one.row.is_forgery else "genuine",
                "kind_b": "skilled" if two.row.is_forgery else "genuine",
                "pixel_exact": exact,
                "phash_hamming": (one.phash ^ two.phash).bit_count(),
                "normalized_thumbnail_cosine": cosine,
                "ink_mask_iou": mask_iou,
                "verified_near_duplicate": exact
                or (
                    cosine >= NEAR_DUPLICATE_COSINE
                    and mask_iou >= NEAR_DUPLICATE_IOU
                ),
                "cross_split": cross_split,
                "same_signer_genuine_vs_forgery": same_signer_genuine_forgery,
                "near_duplicate_candidate": (one.phash ^ two.phash).bit_count()
                <= PHASH_MAX_DISTANCE,
            }
        )
    return results


@lru_cache(maxsize=1024)
def _duplicate_view(path_text: str) -> tuple[np.ndarray, np.ndarray]:
    gray = cv2.imread(path_text, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"could not decode duplicate candidate: {path_text}")
    ink = gray < INK_THRESHOLD
    if not ink.any():
        return np.zeros(64 * 128, dtype=np.float32), np.zeros((128, 64), dtype=bool)
    ys, xs = np.nonzero(ink)
    margin = 2
    crop = gray[
        max(0, int(ys.min()) - margin) : min(gray.shape[0], int(ys.max()) + margin + 1),
        max(0, int(xs.min()) - margin) : min(gray.shape[1], int(xs.max()) + margin + 1),
    ]
    crop_ink = (crop < INK_THRESHOLD).astype(np.float32)
    thumb = cv2.resize(crop, (64, 128), interpolation=cv2.INTER_AREA)
    vector = (255.0 - thumb.astype(np.float32)).ravel()
    vector -= vector.mean()
    norm = float(np.linalg.norm(vector))
    if norm:
        vector /= norm
    mask = cv2.resize(crop_ink, (64, 128), interpolation=cv2.INTER_AREA) > 0.02
    return vector, mask


def _verify_duplicate_candidate(first: Path, second: Path) -> tuple[float, float]:
    first_vector, first_mask = _duplicate_view(str(first))
    second_vector, second_mask = _duplicate_view(str(second))
    cosine = float(first_vector @ second_vector)
    union = int(np.logical_or(first_mask, second_mask).sum())
    iou = float(np.logical_and(first_mask, second_mask).sum()) / union if union else 0.0
    return cosine, iou


def _load_checkpoint(path: Path, device: torch.device) -> tuple[dict[str, Any], SiameseSignatureModel]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    validate_checkpoint_image_size(
        checkpoint,
        image_height=IMAGE_HEIGHT,
        image_width=IMAGE_WIDTH,
        checkpoint_path=path,
    )
    model = SiameseSignatureModel(
        pretrained=False,
        embedding_dim=int(checkpoint["embedding_dim"]),
        pooling_mode=checkpoint_pooling_mode(checkpoint),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return checkpoint, model


def _score_split(
    name: str,
    records: list[SignatureRecord],
    embeddings: np.ndarray,
) -> SplitScores:
    # Mirror the evaluator's medoid selection and genuine/skilled query definitions,
    # but avoid materializing its unrelated all-pairs random-impostor query set.
    by_signer: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {"genuine": [], "skilled": []}
    )
    for index, record in enumerate(records):
        by_signer[record.signer_id]["skilled" if record.is_forgery else "genuine"].append(index)
    references: dict[str, list[int]] = {}
    queries = []
    for signer, groups in by_signer.items():
        genuine = groups["genuine"]
        if len(genuine) < 2:
            continue
        references[signer] = select_reference_indices(
            records,
            genuine,
            2,
            mode="medoid",
            embeddings=embeddings,
            already_preprocessed=True,
            ink="auto",
            image_height=IMAGE_HEIGHT,
            image_width=IMAGE_WIDTH,
        )
    reference_sets = {signer: set(indices) for signer, indices in references.items()}
    for signer, groups in by_signer.items():
        if signer not in references:
            continue
        queries.extend(
            Query(index=index, target_signer=signer, kind="genuine")
            for index in groups["genuine"]
            if index not in reference_sets[signer]
        )
        queries.extend(
            Query(index=index, target_signer=signer, kind="skilled")
            for index in groups["skilled"]
        )
    enrollment = Enrollment(references=references, queries=queries)
    scores = score_queries(embeddings, [], enrollment, None)
    queries = {
        kind: [query for query in enrollment.queries if query.kind == kind]
        for kind in ("genuine", "skilled", "random")
    }
    return SplitScores(name, records, embeddings, enrollment.references, queries, scores)


def _consistency(embeddings: np.ndarray, indices: Sequence[int]) -> float | None:
    if len(indices) < 2:
        return None
    vectors = embeddings[np.asarray(indices, dtype=np.int64)]
    similarities = vectors @ vectors.T
    upper = similarities[np.triu_indices(len(indices), k=1)]
    return float(upper.mean()) if upper.size else None


def _genuine_embedding_outliers(
    seed: int,
    split: SplitScores,
) -> list[dict[str, Any]]:
    by_signer: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(split.records):
        if not record.is_forgery:
            by_signer[record.signer_id].append(index)

    outputs = []
    for signer, indices in sorted(by_signer.items()):
        if len(indices) < 3:
            continue
        vectors = split.embeddings[np.asarray(indices, dtype=np.int64)]
        similarities = vectors @ vectors.T
        consistency = (similarities.sum(axis=1) - 1.0) / (len(indices) - 1)
        q1, q3 = np.percentile(consistency, [25, 75])
        floor = float(q1 - 1.5 * (q3 - q1))
        for index, score in zip(indices, consistency):
            outputs.append(
                {
                    "seed": seed,
                    "split": split.name,
                    "dataset": str(getattr(split.records[index], "dataset", "")),
                    "signer_id": signer,
                    "image_path": str(split.records[index].image_path),
                    "mean_cosine_to_other_genuine": float(score),
                    "signer_cluster_q1": float(q1),
                    "signer_cluster_q3": float(q3),
                    "outlier_floor_q1_minus_1_5_iqr": floor,
                    "is_outlier": bool(score < floor),
                }
            )
    return outputs


def _per_signer_rows(
    seed: int,
    split: SplitScores,
    threshold: float,
) -> list[dict[str, Any]]:
    by_signer: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {"genuine": [], "skilled": []}
    )
    for index, record in enumerate(split.records):
        by_signer[record.signer_id]["skilled" if record.is_forgery else "genuine"].append(index)

    query_scores = split.query_score
    rows = []
    for signer, groups in sorted(by_signer.items()):
        genuine = [
            query_scores[("genuine", index, signer)]
            for index in groups["genuine"]
            if ("genuine", index, signer) in query_scores
        ]
        skilled = [
            query_scores[("skilled", index, signer)]
            for index in groups["skilled"]
            if ("skilled", index, signer) in query_scores
        ]
        far, frr = rates_at_threshold(
            np.asarray(genuine, dtype=np.float64),
            np.asarray(skilled, dtype=np.float64),
            threshold,
        ) if genuine and skilled else (None, None)
        rows.append(
            {
                "seed": seed,
                "split": split.name,
                "dataset": next(
                    (str(getattr(split.records[index], "dataset", "")) for index in groups["genuine"]),
                    "",
                ),
                "signer_id": signer,
                "genuine_images": len(groups["genuine"]),
                "skilled_images": len(groups["skilled"]),
                "genuine_queries": len(genuine),
                "skilled_queries": len(skilled),
                "threshold_from_validation": threshold,
                "frr": frr,
                "far_skilled": far,
                "mean_genuine_score": float(np.mean(genuine)) if genuine else None,
                "min_genuine_score": float(np.min(genuine)) if genuine else None,
                "mean_skilled_score": float(np.mean(skilled)) if skilled else None,
                "max_skilled_score": float(np.max(skilled)) if skilled else None,
                "within_signer_genuine_mean_pairwise_cosine": _consistency(
                    split.embeddings, groups["genuine"]
                ),
            }
        )
    return rows


def _score_query_rows(
    seed: int,
    split: SplitScores,
    threshold: float,
    image_by_path: dict[str, ImageAudit],
) -> list[dict[str, Any]]:
    rows = []
    query_scores = split.query_score
    for kind in ("genuine", "skilled"):
        for query in split.queries[kind]:
            score = query_scores[(kind, query.index, query.target_signer)]
            path = str(split.records[query.index].image_path)
            image = image_by_path.get(path)
            output: dict[str, Any] = {
                "seed": seed,
                "split": split.name,
                "dataset": str(getattr(split.records[query.index], "dataset", "")),
                "signer_id": query.target_signer,
                "kind": kind,
                "image_path": path,
                "score": score,
                "threshold_from_validation": threshold,
                "is_error": score < threshold if kind == "genuine" else score >= threshold,
            }
            if image is not None:
                output.update(image.properties)
            rows.append(output)
    return rows


def _spearman(first: Sequence[float], second: Sequence[float]) -> float | None:
    x = np.asarray(first, dtype=np.float64)
    y = np.asarray(second, dtype=np.float64)
    valid = np.isfinite(x) & np.isfinite(y)
    x, y = x[valid], y[valid]
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return None

    def ranks(values: np.ndarray) -> np.ndarray:
        order = np.argsort(values, kind="mergesort")
        result = np.empty(values.size, dtype=np.float64)
        start = 0
        while start < values.size:
            end = start + 1
            while end < values.size and values[order[end]] == values[order[start]]:
                end += 1
            result[order[start:end]] = (start + end - 1) / 2.0
            start = end
        return result

    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def _error_correlations(query_rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[int, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in query_rows:
        if row["dataset"] == "SigResize":
            grouped[(row["seed"], row["split"], row["kind"])].append(row)
    outputs = []
    for (seed, split, kind), members in sorted(grouped.items()):
        errors = [float(row["is_error"]) for row in members]
        scores = [float(row["score"]) for row in members]
        for feature in PROPERTY_COLUMNS:
            values = [
                float(row[feature]) if row.get(feature) is not None else float("nan")
                for row in members
            ]
            outputs.append(
                {
                    "seed": seed,
                    "split": split,
                    "kind": kind,
                    "property": feature,
                    "n_images": len(members),
                    "spearman_rho_with_error": _spearman(values, errors),
                    "spearman_rho_with_score": _spearman(values, scores),
                }
            )
    return outputs


def _reference_audit(
    seed: int,
    split: SplitScores,
    signer: str,
    threshold: float,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    tuple[dict[str, Any], list[dict[str, Any]]] | None,
]:
    signer_indices = [
        index for index, record in enumerate(split.records)
        if record.signer_id == signer and not record.is_forgery
    ]
    skilled_indices = [
        index for index, record in enumerate(split.records)
        if record.signer_id == signer and record.is_forgery
    ]
    chosen = split.references.get(signer)
    if not chosen or len(signer_indices) < 2:
        return [], [], None

    vectors = split.embeddings
    per_image_mean: dict[int, float] = {}
    for index in signer_indices:
        others = [other for other in signer_indices if other != index]
        per_image_mean[index] = float((vectors[others] @ vectors[index]).mean())
    cluster_values = np.asarray(list(per_image_mean.values()), dtype=np.float64)
    q1, q3 = np.percentile(cluster_values, [25, 75])
    outlier_floor = float(q1 - 1.5 * (q3 - q1))

    reference_rows = []
    score_rows = []
    for rank, reference in enumerate(chosen, start=1):
        ref_mean = per_image_mean.get(reference)
        reference_rows.append(
            {
                "seed": seed,
                "split": split.name,
                "signer_id": signer,
                "reference_rank": rank,
                "reference_path": str(split.records[reference].image_path),
                "mean_cosine_to_other_genuine": ref_mean,
                "genuine_cluster_outlier": (
                    bool(ref_mean < outlier_floor) if ref_mean is not None else False
                ),
                "outlier_rule": "mean genuine cosine < Q1 - 1.5*IQR",
                "outlier_floor": outlier_floor,
            }
        )
        for query_index in signer_indices:
            if query_index == reference:
                continue
            score_rows.append(
                {
                    "seed": seed,
                    "split": split.name,
                    "signer_id": signer,
                    "reference_rank": rank,
                    "reference_path": str(split.records[reference].image_path),
                    "genuine_path": str(split.records[query_index].image_path),
                    "is_other_selected_reference": query_index in chosen,
                    "cosine_score": float(vectors[reference] @ vectors[query_index]),
                }
            )

    all_pairs = list(itertools.combinations(signer_indices, 2))
    rng_seed = (seed * 1000003 + sum(ord(ch) for ch in f"{split.name}:{signer}")) % (2**32)
    if len(all_pairs) > 50:
        sampled_positions = np.random.default_rng(rng_seed).choice(
            len(all_pairs), size=50, replace=False
        )
        pair_indices = [all_pairs[int(position)] for position in sorted(sampled_positions)]
        sampling = "50 deterministic random pairs"
    else:
        pair_indices = all_pairs
        sampling = "all genuine-reference pairs"

    genuine_records = []
    for first, second in pair_indices:
        query_indices = [index for index in signer_indices if index not in {first, second}]
        if not query_indices:
            continue
        genuine_scores = vectors[query_indices] @ vectors[[first, second]].T
        genuine_scores = genuine_scores.mean(axis=1)
        skilled_scores = (
            vectors[skilled_indices] @ vectors[[first, second]].T
        ).mean(axis=1) if skilled_indices else np.asarray([], dtype=np.float64)
        far, frr = rates_at_threshold(genuine_scores, skilled_scores, threshold) if skilled_scores.size else (None, None)
        is_medoid_pair = set((first, second)) == set(chosen)
        genuine_records.append(
            {
                "seed": seed,
                "split": split.name,
                "signer_id": signer,
                "pair_a": str(split.records[first].image_path),
                "pair_b": str(split.records[second].image_path),
                "pair_a_index": first,
                "pair_b_index": second,
                "is_selected_medoid_pair": is_medoid_pair,
                "sampling": sampling,
                "total_possible_pairs": len(all_pairs),
                "n_genuine_queries": int(genuine_scores.size),
                "n_skilled_queries": int(skilled_scores.size),
                "frr_at_validation_threshold": frr,
                "far_skilled_at_validation_threshold": far,
                "mean_genuine_score": float(genuine_scores.mean()),
                "mean_skilled_score": float(skilled_scores.mean()) if skilled_scores.size else None,
            }
        )
    if not genuine_records:
        return reference_rows, score_rows, None
    medoid_result = next(
        (row for row in genuine_records if row["is_selected_medoid_pair"]),
        None,
    )
    frr_values = np.asarray(
        [row["frr_at_validation_threshold"] for row in genuine_records if row["frr_at_validation_threshold"] is not None],
        dtype=np.float64,
    )
    far_values = np.asarray(
        [row["far_skilled_at_validation_threshold"] for row in genuine_records if row["far_skilled_at_validation_threshold"] is not None],
        dtype=np.float64,
    )
    summary = {
        "seed": seed,
        "split": split.name,
        "signer_id": signer,
        "sampled_pairs": len(genuine_records),
        "sampling": sampling,
        "medoid_pair_frr": medoid_result["frr_at_validation_threshold"] if medoid_result else None,
        "median_pair_frr": float(np.median(frr_values)) if frr_values.size else None,
        "min_pair_frr": float(np.min(frr_values)) if frr_values.size else None,
        "max_pair_frr": float(np.max(frr_values)) if frr_values.size else None,
        "medoid_pair_far": medoid_result["far_skilled_at_validation_threshold"] if medoid_result else None,
        "median_pair_far": float(np.median(far_values)) if far_values.size else None,
        "min_pair_far": float(np.min(far_values)) if far_values.size else None,
        "max_pair_far": float(np.max(far_values)) if far_values.size else None,
    }
    return reference_rows, score_rows, (summary, genuine_records)


def _contact_items(
    split: SplitScores,
    signer: str,
    query_scores: dict[tuple[str, int, str], float],
) -> list[tuple[Path | None, str, float | None]]:
    chosen = split.references.get(signer, [])
    items: list[tuple[Path | None, str, float | None]] = []
    for position, index in enumerate(chosen):
        other = chosen[1 - position] if len(chosen) == 2 else None
        score = float(split.embeddings[index] @ split.embeddings[other]) if other is not None else None
        items.append((split.records[index].image_path, f"REF {position + 1}", score))

    for kind, reverse in (("genuine", False), ("skilled", True)):
        candidates = [
            (query_scores[(kind, query.index, signer)], query.index)
            for query in split.queries[kind]
            if query.target_signer == signer
        ]
        candidates.sort(key=lambda item: item[0], reverse=reverse)
        candidates = candidates[:8]
        label = "GEN" if kind == "genuine" else "SKL"
        for rank, (score, index) in enumerate(candidates, start=1):
            items.append(
                (
                    split.records[index].image_path,
                    f"{label} {rank}: {score:.3f}",
                    score,
                )
            )
    while len(items) < 18:
        items.append((None, "no sample", None))
    return items[:18]


def _save_contact_sheet(
    output: Path,
    seed: int,
    split: SplitScores,
    focus_signer: str,
    healthy_signer: str | None,
) -> None:
    score_lookup = split.query_score
    focus_items = _contact_items(split, focus_signer, score_lookup)
    healthy_items = (
        _contact_items(split, healthy_signer, score_lookup)
        if healthy_signer is not None
        else [(None, "no healthy signer", None)] * 18
    )
    fig, axes = plt.subplots(6, 6, figsize=(18, 18))
    fig.suptitle(
        f"seed {seed} / {split.name}: {focus_signer} (left) vs "
        f"{healthy_signer or 'no healthy SigResize signer'} (right)",
        fontsize=14,
    )
    items = focus_items + healthy_items
    for axis, (path, label, _score) in zip(axes.flat, items):
        axis.axis("off")
        axis.set_title(label, fontsize=8)
        if path is not None:
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is not None:
                axis.imshow(image, cmap="gray", vmin=0, vmax=255)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=130)
    plt.close(fig)


def _healthy_signer(rows: Sequence[dict[str, Any]], focus: set[str]) -> str | None:
    eligible = [
        row for row in rows
        if row["dataset"] == "SigResize"
        and row["signer_id"] not in focus
        and row["frr"] is not None
        and row["far_skilled"] is not None
    ]
    if not eligible:
        return None
    healthy = [
        row for row in eligible
        if float(row["frr"]) <= 0.10 and float(row["far_skilled"]) <= 0.10
    ]
    pool = healthy or eligible
    best = min(
        pool,
        key=lambda row: (
            float(row["frr"]) + float(row["far_skilled"]),
            -float(row["mean_genuine_score"] or -1),
            str(row["signer_id"]),
        ),
    )
    return str(best["signer_id"])


def _discover_checkpoints(repository: Path) -> dict[int, Path]:
    candidates = {repository / "best_model.pt"}
    candidates.update(repository.glob("ckpt_seed*/best_model.pt"))
    candidates.update(repository.glob("checkpoints/**/best_model.pt"))
    found: dict[int, Path] = {}
    for path in sorted(candidates):
        if not path.is_file():
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        seed = checkpoint.get("seed")
        if isinstance(seed, int):
            if seed in found and found[seed] != path:
                raise ValueError(
                    f"multiple checkpoints found for seed {seed}; pass --checkpoint {seed}=PATH"
                )
            found[seed] = path.resolve()
    return found


def _parse_checkpoints(values: Sequence[str], repository: Path) -> dict[int, Path]:
    checkpoints = _discover_checkpoints(repository)
    for value in values:
        seed_text, separator, path_text = value.partition("=")
        if not separator or not seed_text.isdigit() or not path_text:
            raise ValueError(f"checkpoint must be SEED=PATH, got {value!r}")
        path = Path(path_text).expanduser()
        if not path.is_absolute():
            path = repository / path
        path = path.resolve()
        if not path.is_file():
            raise FileNotFoundError(f"checkpoint not found: {path}")
        metadata = torch.load(path, map_location="cpu", weights_only=False)
        actual_seed = metadata.get("seed")
        if actual_seed is not None and int(actual_seed) != int(seed_text):
            raise ValueError(
                f"checkpoint metadata seed={actual_seed} does not match {seed_text}: {path}"
            )
        checkpoints[int(seed_text)] = path
    return checkpoints


def _markdown_table(rows: Sequence[dict[str, Any]], columns: Sequence[tuple[str, str]]) -> str:
    if not rows:
        return "_No rows._"

    def cell(value: Any) -> str:
        if value is None:
            return "—"
        if isinstance(value, float):
            return f"{value:.4f}"
        return str(value).replace("|", "\\|")

    header = "| " + " | ".join(label for _, label in columns) + " |"
    separator = "|" + "|".join("---" for _ in columns) + "|"
    body = [
        "| " + " | ".join(cell(row.get(key)) for key, _ in columns) + " |"
        for row in rows
    ]
    return "\n".join([header, separator, *body])


def _write_report(
    path: Path,
    manifest: Path,
    checkpoints: dict[int, Path],
    thresholds: dict[int, float],
    dataset_rows: Sequence[dict[str, Any]],
    signer_rows: Sequence[dict[str, Any]],
    flag_rows: Sequence[dict[str, Any]],
    reference_summaries: Sequence[dict[str, Any]],
    correlations: Sequence[dict[str, Any]],
    genuine_outliers: Sequence[dict[str, Any]],
    images: Sequence[ImageAudit],
    duplicate_rows: Sequence[dict[str, Any]],
    missing_seeds: Sequence[int],
    focus_signers: Sequence[str],
    model_skipped: bool,
) -> None:
    dataset_table = _markdown_table(
        dataset_rows,
        (
            ("seed", "Seed"),
            ("split", "Split"),
            ("dataset", "Dataset"),
            ("genuine_images", "Genuine images"),
            ("skilled_images", "Skilled images"),
            ("threshold", "Validation threshold"),
            ("frr", "FRR"),
            ("far_skilled", "Skilled FAR"),
            ("mean_genuine", "Mean genuine score"),
            ("mean_skilled", "Mean skilled score"),
        ),
    )
    flag_table = _markdown_table(
        flag_rows,
        (
            ("split", "Split"),
            ("dataset", "Dataset"),
            ("signer_id", "Signer"),
            ("failing_seeds", "Seeds with FRR ≥ 50%"),
            ("seed_count", "Available seeds"),
            ("flagged", "Flagged in ≥2 seeds"),
        ),
    )
    reference_table = _markdown_table(
        reference_summaries,
        (
            ("seed", "Seed"),
            ("split", "Split"),
            ("signer_id", "Signer"),
            ("sampled_pairs", "Reference pairs"),
            ("medoid_pair_frr", "Medoid FRR"),
            ("median_pair_frr", "Median pair FRR"),
            ("min_pair_frr", "Best pair FRR"),
            ("max_pair_frr", "Worst pair FRR"),
            ("medoid_pair_far", "Medoid FAR"),
            ("median_pair_far", "Median pair FAR"),
        ),
    )
    top_correlations = sorted(
        (
            row for row in correlations
            if row["spearman_rho_with_error"] is not None
        ),
        key=lambda row: abs(float(row["spearman_rho_with_error"])),
        reverse=True,
    )[:12]
    correlation_table = _markdown_table(
        top_correlations,
        (
            ("seed", "Seed"),
            ("split", "Split"),
            ("kind", "Query kind"),
            ("property", "Image property"),
            ("n_images", "N"),
            ("spearman_rho_with_error", "Spearman ρ / error"),
            ("spearman_rho_with_score", "Spearman ρ / score"),
        ),
    )
    property_summary_rows = []
    for feature in PROPERTY_COLUMNS:
        feature_row: dict[str, Any] = {"property": feature}
        for dataset in ("SigResize", "BHSig260", "CEDAR"):
            values = [
                float(image.properties[feature])
                for image in images
                if image.row.dataset == dataset
                and image.row.split in {"val", "test"}
                and image.properties[feature] is not None
            ]
            feature_row[dataset] = float(np.median(values)) if values else None
            feature_row[f"{dataset}_n"] = len(values)
        property_summary_rows.append(feature_row)
    property_table = _markdown_table(
        property_summary_rows,
        (
            ("property", "Property (val+test, both classes)"),
            ("SigResize", "SigResize median"),
            ("BHSig260", "BHSig260 median"),
            ("CEDAR", "CEDAR median"),
        ),
    )
    outlier_count = sum(bool(row["is_outlier"]) for row in genuine_outliers)
    outlier_table = _markdown_table(
        sorted(
            (row for row in genuine_outliers if row["is_outlier"]),
            key=lambda row: (row["dataset"], row["split"], row["signer_id"]),
        )[:20],
        (
            ("seed", "Seed"),
            ("split", "Split"),
            ("dataset", "Dataset"),
            ("signer_id", "Signer"),
            ("image_path", "Genuine image"),
            ("mean_cosine_to_other_genuine", "Mean genuine cosine"),
            ("outlier_floor_q1_minus_1_5_iqr", "Outlier floor"),
        ),
    )

    missing_text = (
        ", ".join(str(seed) for seed in missing_seeds)
        if missing_seeds
        else "none"
    )
    threshold_text = "\n".join(
        f"- Seed {seed}: `{threshold:.6f}` (selected by global validation EER)"
        for seed, threshold in sorted(thresholds.items())
    ) or (
        "- Model inference was skipped."
        if model_skipped
        else "- No checkpoint was available."
    )
    exact_pairs = sum(bool(row["pixel_exact"]) for row in duplicate_rows)
    verified_pairs = sum(bool(row["verified_near_duplicate"]) for row in duplicate_rows)
    cross_split = sum(
        bool(row["cross_split"] and row["verified_near_duplicate"])
        for row in duplicate_rows
    )
    same_signer_gf = sum(
        bool(row["same_signer_genuine_vs_forgery"] and row["verified_near_duplicate"])
        for row in duplicate_rows
    )
    complete = not missing_seeds and not model_skipped
    status_text = (
        "Model inference was explicitly skipped; this report contains image-only checks."
        if model_skipped
        else "Complete for all requested seeds."
        if complete
        else (
        f"Partial: checkpoints for seeds {missing_text} were not found. "
        "Cross-seed flags and conclusions are provisional."
        )
    )
    outlier_text = (
        "Not computed because model inference was skipped."
        if model_skipped
        else (
            f"Found **{outlier_count}** rows under that lower-fence rule across all "
            "available seeds/splits."
        )
    )
    findings_text = (
        "Model scores, per-signer failures, reference sensitivity, and image-error "
        "correlations were not computed. No score-based cause can be ranked from this run."
        if model_skipped
        else (
            "See the dataset-level and per-signer CSVs for measured score behavior. "
            "Only call a signer persistently failing when the cross-seed flag marks it."
        )
    )
    reference_finding = (
        "Reference-choice sensitivity was not computed because model inference was skipped."
        if model_skipped
        else (
            "Use the medoid-versus-pair-sweep rows. A lower FRR under alternative pairs "
            "supports reference sensitivity; little variation argues against it being dominant."
        )
    )
    correlation_finding = (
        "Image-property/error correlations were not computed because model inference was skipped."
        if model_skipped
        else (
            "Large, repeatable associations across split/seed and query type support a "
            "preprocessing/quality hypothesis, but correlation alone is not causal evidence."
        )
    )
    report = f"""# SigResize verification audit

## Scope and status

{status_text}

- Manifest: `{manifest}`
- Available checkpoints: {", ".join(f"seed {seed}: `{path}`" for seed, path in sorted(checkpoints.items())) or "none"}
- Required seeds: 42, 43, 44; missing: {missing_text}
- Model inference: {"skipped by request" if model_skipped else "completed for the available checkpoints"}
- Protocol: 2 medoid references; query score is mean cosine to the selected references.
- Per-seed threshold: selected on **all validation signers** by the repository's global validation EER and applied unchanged to validation/test signer rows. No test threshold was fitted.
- Per-signer failure flag: FRR ≥ 0.50 in a split; cross-seed flag requires this in at least two available seeds.
- Image properties use dark pixels `< {INK_THRESHOLD}`; nearly blank means ink ratio `< {NEAR_BLANK_RATIO:g}`.
- Near-duplicate pHash candidate threshold: Hamming distance ≤ {PHASH_MAX_DISTANCE}; candidates are evidence for visual review, not confirmed duplicates.

## Dataset-level results

FRR and skilled FAR use the validation-selected global threshold. Test results are at that unchanged threshold.

{dataset_table}

### Validation thresholds

{threshold_text}

## Per-signer failure flags

{flag_table}

Focused signers supplied in the task: {", ".join(focus_signers)}. These are analyzed even if fewer than two local checkpoints are available, but are not counted as independently confirmed cross-seed flags.

Detailed per-signer rows (counts, rates, score extrema, and genuine embedding consistency) are in `per_signer_metrics.csv`.
Contact sheets are created under `contact_sheets/` when model scoring is enabled; they include the selected references and scored genuine/skilled queries for each focused or cross-seed-flagged signer alongside one healthy SigResize signer.

## Reference sensitivity

{reference_table}

`selected_reference_scores.csv` lists each chosen reference against every other genuine sample. The reference outlier rule is the Tukey lower fence of per-image mean genuine cosine (Q1 − 1.5×IQR). `reference_pair_sweep.csv` compares the selected medoid pair with all pairs when there are at most 50, otherwise 50 deterministic random pairs. FRR/FAR use the same validation threshold.

{outlier_text} The first 20 are shown below when computed; the full set is `genuine_embedding_outliers.csv`. These are embedding outliers, not proof of wrong labels.

{outlier_table}

## Image properties and error association

{property_table}

Full dataset/signer/split/class distributions are in `image_property_summary.csv`; per-image values are in `image_properties.csv`. Spearman associations, when present, are descriptive within SigResize query samples only; they do not establish that a property causes an error.

{correlation_table}

## Duplicate and blank-image checks

- pHash/exact-pixel candidate pairs: {len(duplicate_rows)}; verified near-duplicate candidates: {verified_pairs}
- Exact pixel-hash pairs: {exact_pairs}
- Verified candidates crossing splits: {cross_split}
- Verified same-signer genuine-versus-skilled candidates: {same_signer_gf}
- Blank/nearly blank images: see `blank_images.csv`.

Verification requires normalized thumbnail cosine ≥ {NEAR_DUPLICATE_COSINE:g} and ink-mask IoU ≥ {NEAR_DUPLICATE_IOU:g}, in addition to the pHash candidate search; exact pixel hashes are counted as verified. These remain review candidates, not proof of leakage or incorrect labels. Similar handwriting can still collide under a perceptual hash.

## Findings ranked by evidence strength

1. **Model-error evidence:** {findings_text}
2. **Reference-choice effect:** {reference_finding}
3. **Image-property association:** {correlation_finding}
4. **Label/duplicate concern:** exact pixel duplicates or very close pHash candidates warrant manual review. A candidate does not prove a mislabeled sample or train/test leakage.

## Candidate causes: evidence and limits

| Candidate | Evidence to consult | What would support it | What would contradict or limit it |
|---|---|---|---|
| Bad medoid references | `selected_references.csv`, `selected_reference_scores.csv`, `reference_pair_sweep.csv` | Selected references are embedding outliers and alternative pairs materially improve FRR at the fixed threshold | Medoid pair is typical and pair sweep changes rates little |
| Genuine samples inconsistent or mislabeled | Per-signer consistency, low-score genuine queries, contact sheets | A small number of visually/embedding-distant genuine samples dominate rejection; labels merit manual review | No outlier pattern; labels cannot be adjudicated from embeddings alone |
| Thin/faint strokes or tiny framing | Property summaries, score/error correlations, contact sheets | Errors co-occur with lower stroke estimates, low ink, or small bbox consistently | Distributions overlap and correlations are weak/inconsistent |
| Duplicate/leakage | `duplicate_candidates.csv` | Exact pixel duplicates cross splits or genuine/forgery labels for the same signer | No exact candidates; pHash-only matches still need visual confirmation |

This audit cannot prove author identity, label correctness, that a measured image property caused the error, or that a model generalizes beyond these splits. It does not tune the model or threshold.
"""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--manifest", type=Path, default=Path("training_clean/manifest_clean.csv"))
    parser.add_argument("--image-root", type=Path)
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=[],
        metavar="SEED=PATH",
        help="Checkpoint mapping; repeat for each seed. Auto-discovery is also attempted.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("reports/sigresize_audit"))
    parser.add_argument(
        "--device",
        default="auto",
        help="Inference device: auto, cuda, or cpu (default: auto).",
    )
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument(
        "--skip-model",
        action="store_true",
        help="Run image-property, blank-image, and duplicate checks without embedding inference.",
    )
    parser.add_argument(
        "--focus-signers",
        default=",".join(FOCUS_SIGNERS_DEFAULT),
        help="Comma-separated known problematic signers to analyze even before cross-seed flagging.",
    )
    return parser.parse_args()


def _resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def main() -> int:
    args = _parse_args()
    repository = Path.cwd().resolve()
    manifest = args.manifest.expanduser()
    if not manifest.is_absolute():
        manifest = repository / manifest
    manifest = manifest.resolve()
    if not manifest.is_file():
        raise FileNotFoundError(f"manifest not found: {manifest}")
    image_root = args.image_root.expanduser() if args.image_root else manifest.parent
    if not image_root.is_absolute():
        image_root = repository / image_root
    image_root = image_root.resolve()
    output_dir = args.output_dir.expanduser()
    if not output_dir.is_absolute():
        output_dir = repository / output_dir
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = read_manifest_rows(manifest, image_root)
    missing_images = [row.path for row in rows if not row.path.is_file()]
    if missing_images:
        raise FileNotFoundError(
            f"{len(missing_images)} manifest image(s) are missing; first: {missing_images[0]}"
        )
    split_signers: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        split_signers[row.split].add(row.signer_id)
    overlaps = {
        f"{first}/{second}": sorted(split_signers[first] & split_signers[second])
        for first, second in itertools.combinations(("train", "val", "test"), 2)
        if split_signers[first] & split_signers[second]
    }

    print(f"Manifest: {manifest}", file=sys.stderr)
    print(f"Image root: {image_root}", file=sys.stderr)
    print(f"Rows: {len(rows):,}; missing images: {len(missing_images)}", file=sys.stderr)
    print("Inspecting image properties and perceptual hashes...", file=sys.stderr, flush=True)
    images = []
    for index, row in enumerate(rows, start=1):
        images.append(inspect_image(row))
        if index % 2000 == 0 or index == len(rows):
            print(f"  {index:,}/{len(rows):,}", file=sys.stderr, flush=True)

    property_rows = _image_property_rows(images)
    property_summary = _property_summary(images)
    blank_rows = [row for row in property_rows if row["blank"] or row["nearly_blank"]]
    duplicate_rows = _duplicate_pairs(images)
    _write_csv(output_dir / "image_properties.csv", property_rows)
    _write_csv(output_dir / "image_property_summary.csv", property_summary)
    _write_csv(output_dir / "blank_images.csv", blank_rows)
    _write_csv(output_dir / "duplicate_candidates.csv", duplicate_rows)

    checkpoints = _parse_checkpoints(args.checkpoint, repository)
    requested_seeds = (42, 43, 44)
    missing_seeds = [seed for seed in requested_seeds if seed not in checkpoints]
    device = _resolve_device(args.device)
    image_by_path = {str(image.row.path): image for image in images}

    all_signer_rows: list[dict[str, Any]] = []
    all_query_rows: list[dict[str, Any]] = []
    genuine_outlier_rows: list[dict[str, Any]] = []
    dataset_rows: list[dict[str, Any]] = []
    splits_by_seed: dict[int, dict[str, SplitScores]] = {}
    threshold_by_seed: dict[int, float] = {}
    checkpoint_metadata: dict[int, dict[str, Any]] = {}

    for seed, checkpoint_path in (() if args.skip_model else sorted(checkpoints.items())):
        print(f"Embedding and scoring seed {seed}: {checkpoint_path}", file=sys.stderr)
        checkpoint, model = _load_checkpoint(checkpoint_path, device)
        checkpoint_metadata[seed] = {
            "selection_metric": checkpoint.get("selection_metric"),
            "selection_value": checkpoint.get("selection_value"),
            "epoch": checkpoint.get("epoch"),
            "phase": checkpoint.get("phase"),
            "augmentation": checkpoint.get("augmentation"),
            "references": checkpoint.get("references"),
            "reference_selection": checkpoint.get("reference_selection"),
        }
        split_runs: dict[str, SplitScores] = {}
        for split_name, split_names in (("val", {"val", "validation"}), ("test", {"test"})):
            records = read_split(manifest, image_root, split_names)
            embeddings = embed_records(
                model,
                records,
                already_preprocessed=True,
                device=device,
                batch_size=args.batch_size,
                workers=args.workers,
                image_height=IMAGE_HEIGHT,
                image_width=IMAGE_WIDTH,
            )
            split_runs[split_name] = _score_split(split_name, records, embeddings)
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

        validation = split_runs["val"]
        threshold, _validation_eer = eer_threshold(
            validation.scores["deep_genuine"],
            validation.scores["deep_skilled"],
        )
        threshold_by_seed[seed] = float(threshold)
        splits_by_seed[seed] = split_runs
        for split_name, split in split_runs.items():
            genuine_outlier_rows.extend(_genuine_embedding_outliers(seed, split))
            signer_rows = _per_signer_rows(seed, split, float(threshold))
            all_signer_rows.extend(signer_rows)
            all_query_rows.extend(
                _score_query_rows(seed, split, float(threshold), image_by_path)
            )
            # Summaries use the same global validation threshold, not a per-dataset
            # threshold. EER is intentionally not refit on test.
            for dataset in sorted(
                {str(getattr(record, "dataset", "")) for record in split.records}
            ):
                genuine_scores = [
                    score
                    for query, score in zip(
                        split.queries["genuine"], split.scores["deep_genuine"]
                    )
                    if str(getattr(split.records[query.index], "dataset", "")) == dataset
                ]
                skilled_scores = [
                    score
                    for query, score in zip(
                        split.queries["skilled"], split.scores["deep_skilled"]
                    )
                    if str(getattr(split.records[query.index], "dataset", "")) == dataset
                ]
                if not genuine_scores or not skilled_scores:
                    continue
                far, frr = rates_at_threshold(
                    np.asarray(genuine_scores),
                    np.asarray(skilled_scores),
                    float(threshold),
                )
                dataset_rows.append(
                    {
                        "seed": seed,
                        "split": split_name,
                        "dataset": dataset,
                        "genuine_images": sum(
                            str(getattr(record, "dataset", "")) == dataset
                            and not record.is_forgery
                            for record in split.records
                        ),
                        "skilled_images": sum(
                            str(getattr(record, "dataset", "")) == dataset
                            and record.is_forgery
                            for record in split.records
                        ),
                        "genuine_queries": len(genuine_scores),
                        "skilled_queries": len(skilled_scores),
                        "threshold": float(threshold),
                        "frr": float(frr),
                        "far_skilled": float(far),
                        "mean_genuine": float(np.mean(genuine_scores)),
                        "mean_skilled": float(np.mean(skilled_scores)),
                    }
                )

    flag_rows: list[dict[str, Any]] = []
    for split_name in ("val", "test"):
        sigresize_signers = sorted(
            {
                str(row["signer_id"])
                for row in all_signer_rows
                if row["split"] == split_name and row["dataset"] == "SigResize"
            }
        )
        for signer in sigresize_signers:
            signer_rows = [
                row for row in all_signer_rows
                if row["split"] == split_name
                and row["dataset"] == "SigResize"
                and row["signer_id"] == signer
            ]
            failing = sorted(
                int(row["seed"])
                for row in signer_rows
                if row["frr"] is not None and float(row["frr"]) >= 0.50
            )
            flag_rows.append(
                {
                    "split": split_name,
                    "dataset": "SigResize",
                    "signer_id": signer,
                    "failing_seeds": ",".join(map(str, failing)),
                    "failing_seed_count": len(failing),
                    "seed_count": len(signer_rows),
                    "flagged": len(failing) >= 2,
                }
            )

    focus_signers = set(
        item.strip() for item in args.focus_signers.split(",") if item.strip()
    )
    focus_signers.update(
        str(row["signer_id"]) for row in flag_rows if row["flagged"]
    )
    selected_reference_rows: list[dict[str, Any]] = []
    reference_score_rows: list[dict[str, Any]] = []
    reference_pair_rows: list[dict[str, Any]] = []
    reference_summaries: list[dict[str, Any]] = []
    for seed, split_map in sorted(splits_by_seed.items()):
        for split_name, split in split_map.items():
            signer_rows = [
                row for row in all_signer_rows
                if row["seed"] == seed and row["split"] == split_name
            ]
            healthy = _healthy_signer(signer_rows, focus_signers)
            for signer in sorted(focus_signers):
                refs, scores, pair_result = _reference_audit(
                    seed,
                    split,
                    signer,
                    threshold_by_seed[seed],
                )
                selected_reference_rows.extend(refs)
                reference_score_rows.extend(scores)
                if pair_result is not None:
                    summary, pairs = pair_result
                    reference_summaries.append(summary)
                    reference_pair_rows.extend(pairs)
                if signer in split.references and signer.startswith("SigResize_"):
                    filename_signer = re.sub(r"[^A-Za-z0-9_.-]+", "_", signer)
                    _save_contact_sheet(
                        output_dir
                        / "contact_sheets"
                        / f"seed{seed}_{split_name}_{filename_signer}.png",
                        seed,
                        split,
                        signer,
                        healthy,
                    )

    query_correlations = _error_correlations(all_query_rows)
    _write_csv(
        output_dir / "per_signer_metrics.csv",
        all_signer_rows,
        (
            "seed",
            "split",
            "dataset",
            "signer_id",
            "genuine_images",
            "skilled_images",
            "genuine_queries",
            "skilled_queries",
            "threshold_from_validation",
            "frr",
            "far_skilled",
            "mean_genuine_score",
            "min_genuine_score",
            "mean_skilled_score",
            "max_skilled_score",
            "within_signer_genuine_mean_pairwise_cosine",
        ),
    )
    _write_csv(
        output_dir / "query_scores.csv",
        all_query_rows,
        (
            "seed",
            "split",
            "dataset",
            "signer_id",
            "kind",
            "image_path",
            "score",
            "threshold_from_validation",
            "is_error",
            *PROPERTY_COLUMNS,
        ),
    )
    _write_csv(
        output_dir / "dataset_metrics.csv",
        dataset_rows,
        (
            "seed",
            "split",
            "dataset",
            "genuine_images",
            "skilled_images",
            "genuine_queries",
            "skilled_queries",
            "threshold",
            "frr",
            "far_skilled",
            "mean_genuine",
            "mean_skilled",
        ),
    )
    _write_csv(
        output_dir / "cross_seed_flags.csv",
        flag_rows,
        (
            "split",
            "dataset",
            "signer_id",
            "failing_seeds",
            "failing_seed_count",
            "seed_count",
            "flagged",
        ),
    )
    _write_csv(
        output_dir / "selected_references.csv",
        selected_reference_rows,
        (
            "seed",
            "split",
            "signer_id",
            "reference_rank",
            "reference_path",
            "mean_cosine_to_other_genuine",
            "genuine_cluster_outlier",
            "outlier_rule",
            "outlier_floor",
        ),
    )
    _write_csv(
        output_dir / "selected_reference_scores.csv",
        reference_score_rows,
        (
            "seed",
            "split",
            "signer_id",
            "reference_rank",
            "reference_path",
            "genuine_path",
            "is_other_selected_reference",
            "cosine_score",
        ),
    )
    _write_csv(
        output_dir / "reference_pair_sweep.csv",
        reference_pair_rows,
        (
            "seed",
            "split",
            "signer_id",
            "pair_a",
            "pair_b",
            "pair_a_index",
            "pair_b_index",
            "is_selected_medoid_pair",
            "sampling",
            "total_possible_pairs",
            "n_genuine_queries",
            "n_skilled_queries",
            "frr_at_validation_threshold",
            "far_skilled_at_validation_threshold",
            "mean_genuine_score",
            "mean_skilled_score",
        ),
    )
    _write_csv(
        output_dir / "reference_sensitivity_summary.csv",
        reference_summaries,
        (
            "seed",
            "split",
            "signer_id",
            "sampled_pairs",
            "sampling",
            "medoid_pair_frr",
            "median_pair_frr",
            "min_pair_frr",
            "max_pair_frr",
            "medoid_pair_far",
            "median_pair_far",
            "min_pair_far",
            "max_pair_far",
        ),
    )
    _write_csv(
        output_dir / "sigresize_error_correlations.csv",
        query_correlations,
        (
            "seed",
            "split",
            "kind",
            "property",
            "n_images",
            "spearman_rho_with_error",
            "spearman_rho_with_score",
        ),
    )
    _write_csv(
        output_dir / "genuine_embedding_outliers.csv",
        genuine_outlier_rows,
        (
            "seed",
            "split",
            "dataset",
            "signer_id",
            "image_path",
            "mean_cosine_to_other_genuine",
            "signer_cluster_q1",
            "signer_cluster_q3",
            "outlier_floor_q1_minus_1_5_iqr",
            "is_outlier",
        ),
    )

    # Preserve the threshold provenance and checkpoint metadata in a machine-readable
    # file as well as in the final narrative report.
    metadata_rows = [
        {
            "seed": seed,
            "checkpoint": str(checkpoints[seed]),
            "validation_global_threshold": threshold_by_seed.get(seed),
            **checkpoint_metadata.get(seed, {}),
        }
        for seed in sorted(checkpoints)
    ]
    _write_csv(output_dir / "checkpoint_metadata.csv", metadata_rows)

    _write_report(
        output_dir / "report.md",
        manifest,
        checkpoints,
        threshold_by_seed,
        dataset_rows,
        all_signer_rows,
        flag_rows,
        reference_summaries,
        query_correlations,
        genuine_outlier_rows,
        images,
        duplicate_rows,
        missing_seeds,
        sorted(focus_signers),
        args.skip_model,
    )
    print("\nAudit summary:")
    print(f"  checkpoints available: {sorted(checkpoints)}")
    print(f"  checkpoints missing for requested seeds: {missing_seeds}")
    print(f"  image properties inspected: {len(images):,}")
    print(f"  near-duplicate candidate pairs: {len(duplicate_rows):,}")
    print(f"  blank/nearly blank images: {len(blank_rows):,}")
    if args.skip_model:
        print("  cross-seed flagged signers: not computed (model inference skipped)")
    else:
        print(f"  cross-seed flagged signers: {sum(bool(row['flagged']) for row in flag_rows)}")
    print(f"  outputs: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
