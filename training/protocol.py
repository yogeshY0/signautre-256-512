"""The one verification protocol shared by training selection and evaluation.

Training may pick the checkpoint by skilled-forgery EER or by FRR at a fixed skilled FAR.
Sharing the enrollment and scoring protocol keeps checkpoint selection aligned with
evaluation.

The configured ``references`` genuine images of each signer are enrolled; a query scores
as its mean cosine similarity to those references; genuine queries are the signer's
remaining genuine images; skilled negatives are that signer's forgeries. Random negatives
are deliberately not built here, because checkpoint selection must not depend on the
(large) random-pair sample.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from scoring.fusion import enroll_and_build_queries, score_queries
from scoring.metrics import eer_threshold, rates_at_threshold, threshold_at_far


def reference_draw_seed(
    base_seed: int,
    references: int,
    repeat: int,
    *,
    split: str = "val",
) -> int:
    """Derive stable enrollment seeds shared by checkpoint selection and evaluation."""
    if base_seed < 0 or references < 1 or repeat < 0:
        raise ValueError("seed and repeat must be non-negative; references must be positive")
    if split not in {"val", "test"}:
        raise ValueError(f"unsupported evaluation split for seed derivation: {split!r}")
    split_offset = 0 if split == "val" else 1_000_000_000
    return base_seed + split_offset + references * 100_000 + repeat


def skilled_eer(
    records: Sequence[object],
    embeddings: np.ndarray,
    references: int,
    *,
    reference_selection: str = "first",
    seed: int = 0,
    already_preprocessed: bool = True,
    ink: str = "auto",
    image_height: int = 256,
    image_width: int = 512,
) -> float:
    """Return the skilled-forgery EER for one embedding matrix.

    Args:
        records: Manifest rows in the same order as ``embeddings``.
        embeddings: One unit-norm embedding per row.
        references: Genuine references enrolled per signer.

    Raises:
        ValueError: Fewer than ``references + 1`` genuine images for a signer, or one of
            the genuine/skilled score sets is empty.
    """
    enrollment = enroll_and_build_queries(
        records,
        references,
        max_random_queries=0,
        seed=seed,
        reference_selection=reference_selection,
        embeddings=embeddings,
        already_preprocessed=already_preprocessed,
        ink=ink,
        image_height=image_height,
        image_width=image_width,
    )
    scores = score_queries(embeddings, [], enrollment)
    genuine = scores["deep_genuine"]
    skilled = scores["deep_skilled"]
    if genuine.size == 0 or skilled.size == 0:
        raise ValueError("skilled EER needs at least one genuine and one skilled query")
    _, value = eer_threshold(genuine, skilled)
    return float(value)


def skilled_frr_at_far(
    records: Sequence[object],
    embeddings: np.ndarray,
    references: int,
    target_far: float,
    *,
    reference_selection: str = "first",
    seed: int = 0,
    already_preprocessed: bool = True,
    ink: str = "auto",
    image_height: int = 256,
    image_width: int = 512,
) -> tuple[float, float, float]:
    """Return ``(FRR, threshold, achieved FAR)`` at the requested skilled FAR."""
    enrollment = enroll_and_build_queries(
        records,
        references,
        max_random_queries=0,
        seed=seed,
        reference_selection=reference_selection,
        embeddings=embeddings,
        already_preprocessed=already_preprocessed,
        ink=ink,
        image_height=image_height,
        image_width=image_width,
    )
    scores = score_queries(embeddings, [], enrollment)
    genuine = scores["deep_genuine"]
    skilled = scores["deep_skilled"]
    if genuine.size == 0 or skilled.size == 0:
        raise ValueError("fixed-FAR selection needs genuine and skilled scores")
    threshold, achieved_far = threshold_at_far(genuine, skilled, target_far)
    _, frr = rates_at_threshold(genuine, skilled, threshold)
    return float(frr), float(threshold), float(achieved_far)
