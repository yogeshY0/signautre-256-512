"""Focused tests for Stage 3 sampling and triplet mining."""

from __future__ import annotations

import csv
import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import torch

from preprocessing.signature_preprocessing import (
    load_preprocessed_image,
    to_model_input,
)
from training.augment import SignatureAugment
from training.stage3_metric_learning import (
    HardNegativeBank,
    PKBatchSampler,
    SiameseSignatureModel,
    SignatureDataset,
    SignatureRecord,
    build_hard_negative_bank,
    checkpoint_pooling_mode,
    load_manifest,
    read_split,
    separate_negative_triplet_loss,
    triplet_loss,
    validate_checkpoint_image_size,
)


class CheckpointPoolingModeTests(unittest.TestCase):
    def test_legacy_checkpoint_defaults_to_global_pooling(self) -> None:
        self.assertEqual(checkpoint_pooling_mode({}), "global")

    def test_spatial_pyramid_mode_is_read_from_checkpoint(self) -> None:
        self.assertEqual(
            checkpoint_pooling_mode({"pooling_mode": "spatial-pyramid"}),
            "spatial-pyramid",
        )

    def test_unknown_checkpoint_pooling_mode_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported checkpoint pooling mode"):
            checkpoint_pooling_mode({"pooling_mode": "unknown"})


class CheckpointImageSizeTests(unittest.TestCase):
    def test_accepts_matching_non_square_dimensions(self) -> None:
        validate_checkpoint_image_size(
            {
                "preprocessing": {
                    "image_height": 256,
                    "image_width": 512,
                    "target_size": [512, 256],
                }
            },
            image_height=256,
            image_width=512,
        )

    def test_rejects_swapped_non_square_dimensions(self) -> None:
        with self.assertRaisesRegex(ValueError, "trained at HxW 256x512"):
            validate_checkpoint_image_size(
                {
                    "preprocessing": {
                        "image_height": 256,
                        "image_width": 512,
                        "target_size": [512, 256],
                    }
                },
                image_height=512,
                image_width=256,
            )

    def test_reads_legacy_width_height_target_size(self) -> None:
        validate_checkpoint_image_size(
            {"preprocessing": {"target_size": [384, 192]}},
            image_height=192,
            image_width=384,
        )


class ManifestTests(unittest.TestCase):
    FIELDNAMES = [
        "image_path",
        "dataset",
        "split",
        "is_forgery",
        "signer_id",
        "target_signer_id",
        "target_mapping_status",
    ]

    @classmethod
    def _write_manifest(cls, manifest: Path, rows: list[dict[str, str]]) -> None:
        with manifest.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=cls.FIELDNAMES)
            writer.writeheader()
            writer.writerows(rows)

    def test_records_keep_explicit_train_and_validation_split_tags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            self._write_manifest(
                manifest,
                [
                    {
                        "image_path": "train.png",
                        "dataset": "CEDAR",
                        "signer_id": "signer_a",
                        "is_forgery": "false",
                        "split": "train",
                    },
                    {
                        "image_path": "val.png",
                        "dataset": "CEDAR",
                        "signer_id": "signer_b",
                        "is_forgery": "false",
                        "split": "val",
                    },
                ],
            )

            train, validation = load_manifest(manifest)

        self.assertEqual(train[0].split, "train")
        self.assertEqual(validation[0].split, "val")

    def test_rejects_signer_overlap_with_test_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            self._write_manifest(
                manifest,
                [
                    {
                        "image_path": "train.png",
                        "dataset": "CEDAR",
                        "signer_id": "signer_a",
                        "is_forgery": "false",
                        "split": "train",
                    },
                    {
                        "image_path": "val.png",
                        "dataset": "CEDAR",
                        "signer_id": "signer_b",
                        "is_forgery": "false",
                        "split": "val",
                    },
                    {
                        "image_path": "test.png",
                        "dataset": "CEDAR",
                        "signer_id": "signer_a",
                        "is_forgery": "false",
                        "split": "test",
                    },
                ],
            )

            with self.assertRaisesRegex(ValueError, "disjoint across train, val, and test"):
                load_manifest(manifest)

    def test_loads_genuine_and_verified_forgery_and_excludes_unverified(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            self._write_manifest(
                manifest,
                [
                    {
                        "image_path": "genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-001",
                        "is_forgery": "false",
                        "split": "train",
                    },
                    {
                        "image_path": "verified.png",
                        "dataset": "CEDAR",
                        "signer_id": "",
                        "target_signer_id": "CEDAR-001",
                        "target_mapping_status": "verified",
                        "is_forgery": "true",
                        "split": "train",
                    },
                    {
                        "image_path": "unverified.png",
                        "dataset": "SigResize",
                        "signer_id": "",
                        "target_signer_id": "CEDAR-001",
                        "target_mapping_status": "unverified",
                        "is_forgery": "true",
                        "split": "train",
                    },
                    {
                        "image_path": "validation.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-002",
                        "is_forgery": "false",
                        "split": "val",
                    },
                    {
                        "image_path": "test.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-003",
                        "is_forgery": "false",
                        "split": "test",
                    },
                ],
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                train, validation = load_manifest(manifest)

        self.assertEqual(
            [(record.signer_id, record.is_forgery) for record in train],
            [("CEDAR-001", False), ("CEDAR-001", True)],
        )
        self.assertEqual(train[1].target_signer_id, "CEDAR-001")
        self.assertEqual(train[1].target_mapping_status, "verified")
        self.assertEqual(len(validation), 1)
        self.assertNotIn("unverified.png", {record.image_path.name for record in train})
        self.assertNotIn("test.png", {record.image_path.name for record in train + validation})
        self.assertIn("SigResize/train/unverified_mapping: 1", output.getvalue())
        self.assertIn("test rows remain available to read_split", output.getvalue())

    def test_excludes_unknown_and_malformed_forgery_targets_with_reasons(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            self._write_manifest(
                manifest,
                [
                    {
                        "image_path": "train-genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-001",
                        "is_forgery": "false",
                        "split": "train",
                    },
                    {
                        "image_path": "unknown.png",
                        "dataset": "SigResize",
                        "target_signer_id": "CEDAR-001",
                        "target_mapping_status": "unknown",
                        "is_forgery": "true",
                        "split": "train",
                    },
                    {
                        "image_path": "missing-target.png",
                        "dataset": "CEDAR",
                        "target_mapping_status": "verified",
                        "is_forgery": "true",
                        "split": "train",
                    },
                    {
                        "image_path": "conflicting-signer.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-OTHER",
                        "target_signer_id": "CEDAR-001",
                        "target_mapping_status": "verified",
                        "is_forgery": "true",
                        "split": "train",
                    },
                    {
                        "image_path": "val-genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-002",
                        "is_forgery": "false",
                        "split": "val",
                    },
                ],
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                train, _ = load_manifest(manifest)

        self.assertEqual(len(train), 1)
        self.assertIn("unknown_mapping: 1", output.getvalue())
        self.assertIn("verified_mapping_missing_target_signer_id: 1", output.getvalue())
        self.assertIn("forgery_signer_id_must_be_blank: 1", output.getvalue())

    def test_signature_dataset_uses_target_identity_for_verified_forgery_label(self) -> None:
        genuine = SignatureRecord(Path("genuine.png"), "writer-a", False)
        forgery = SignatureRecord(
            Path("forgery.png"),
            "writer-a",
            True,
            target_signer_id="writer-a",
            target_mapping_status="verified",
        )
        dataset = SignatureDataset(
            [genuine, forgery],
            {"writer-a": 0},
            already_preprocessed=True,
        )
        with mock.patch(
            "training.stage3_metric_learning.load_preprocessed_image",
            return_value=np.full((256, 512), 255, dtype=np.uint8),
        ):
            _, genuine_label, genuine_is_forgery = dataset[0]
            _, forgery_label, forgery_is_forgery = dataset[1]

        self.assertEqual(genuine_label, forgery_label)
        self.assertFalse(genuine_is_forgery)
        self.assertTrue(forgery_is_forgery)

    def test_rejects_genuine_rows_without_signer_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            self._write_manifest(
                manifest,
                [
                    {
                        "image_path": "missing-id.png",
                        "dataset": "CEDAR",
                        "is_forgery": "false",
                        "split": "train",
                    }
                ],
            )
            with self.assertRaisesRegex(ValueError, "genuine sample requires signer_id"):
                load_manifest(manifest)

    def test_rejects_target_writer_crossing_splits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            self._write_manifest(
                manifest,
                [
                    {
                        "image_path": "train-genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-001",
                        "is_forgery": "false",
                        "split": "train",
                    },
                    {
                        "image_path": "train-val-genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-002",
                        "is_forgery": "false",
                        "split": "val",
                    },
                    {
                        "image_path": "forgery.png",
                        "dataset": "CEDAR",
                        "target_signer_id": "CEDAR-001",
                        "target_mapping_status": "verified",
                        "is_forgery": "true",
                        "split": "val",
                    },
                ],
            )
            with self.assertRaisesRegex(ValueError, "target identities must be disjoint"):
                load_manifest(manifest)

    def test_excludes_verified_forgery_without_genuine_target_in_same_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            self._write_manifest(
                manifest,
                [
                    {
                        "image_path": "train-genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-001",
                        "is_forgery": "false",
                        "split": "train",
                    },
                    {
                        "image_path": "val-genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-002",
                        "is_forgery": "false",
                        "split": "val",
                    },
                    {
                        "image_path": "forgery-no-target-writer.png",
                        "dataset": "CEDAR",
                        "target_signer_id": "CEDAR-003",
                        "target_mapping_status": "verified",
                        "is_forgery": "true",
                        "split": "train",
                    },
                ],
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                train, _ = load_manifest(manifest)

        self.assertEqual(len(train), 1)
        self.assertIn("target_not_in_genuine_manifest: 1", output.getvalue())

    def test_read_split_normalizes_verified_forgery_and_returns_only_requested_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            self._write_manifest(
                manifest,
                [
                    {
                        "image_path": "train-genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-001",
                        "is_forgery": "false",
                        "split": "train",
                    },
                    {
                        "image_path": "train-forgery.png",
                        "dataset": "CEDAR",
                        "target_signer_id": "CEDAR-001",
                        "target_mapping_status": "verified",
                        "is_forgery": "true",
                        "split": "train",
                    },
                    {
                        "image_path": "val-genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-002",
                        "is_forgery": "false",
                        "split": "val",
                    },
                    {
                        "image_path": "test-genuine.png",
                        "dataset": "CEDAR",
                        "signer_id": "CEDAR-003",
                        "is_forgery": "false",
                        "split": "test",
                    },
                    {
                        "image_path": "test-forgery.png",
                        "dataset": "CEDAR",
                        "target_signer_id": "CEDAR-003",
                        "target_mapping_status": "verified",
                        "is_forgery": "true",
                        "split": "test",
                    },
                    {
                        "image_path": "test-unverified.png",
                        "dataset": "SigResize",
                        "target_signer_id": "CEDAR-003",
                        "target_mapping_status": "unverified",
                        "is_forgery": "true",
                        "split": "test",
                    },
                ],
            )
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                records = read_split(manifest, directory, {"test"})

        self.assertEqual(
            [(record.image_path.name, record.signer_id, record.is_forgery) for record in records],
            [
                ("test-genuine.png", "CEDAR-003", False),
                ("test-forgery.png", "CEDAR-003", True),
            ],
        )
        self.assertTrue(all(record.split == "test" for record in records))
        self.assertIn("SigResize/test/unverified_mapping: 1", output.getvalue())


class PreprocessingSizeTests(unittest.TestCase):
    def test_raw_image_accepts_height_without_explicit_width(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "raw.png"
            image = np.full((60, 120), 255, dtype=np.uint8)
            cv2.line(image, (8, 30), (112, 30), 0, 3)
            self.assertTrue(cv2.imwrite(str(path), image))

            processed = load_preprocessed_image(path, image_height=64)

            self.assertEqual(processed.shape, (64, 384))
            self.assertEqual(processed.dtype, np.uint8)


class PKBatchSamplerTests(unittest.TestCase):
    def test_samples_genuine_and_matching_forgery_per_signer(self) -> None:
        records = [
            SignatureRecord(Path(f"{signer}-{index}.png"), signer, False)
            for signer in ("a", "b")
            for index in range(3)
        ] + [
            SignatureRecord(
                Path(f"{signer}-forgery.png"),
                "",
                True,
                target_signer_id=signer,
                target_mapping_status="verified",
            )
            for signer in ("a", "b")
        ]
        sampler = PKBatchSampler(
            records,
            signers_per_batch=2,
            genuine_per_signer=2,
            forgeries_per_signer=1,
            seed=7,
        )

        batch = next(iter(sampler))
        selected = [records[index] for index in batch]
        self.assertEqual(len(batch), 6)
        for signer in ("a", "b"):
            signer_records = [record for record in selected if record.identity_id == signer]
            self.assertEqual(sum(not record.is_forgery for record in signer_records), 2)
            skilled = [record for record in signer_records if record.is_forgery]
            self.assertEqual(len(skilled), 1)
            self.assertEqual(skilled[0].target_signer_id, signer)

    def test_epoch_controls_reproducible_sampling(self) -> None:
        records = [
            SignatureRecord(Path(f"{signer}-{index}.png"), signer, False)
            for signer in "abcd"
            for index in range(3)
        ]

        def first_batch(epoch: int) -> list[int]:
            sampler = PKBatchSampler(
                records, signers_per_batch=2, genuine_per_signer=2, seed=1
            )
            sampler.set_epoch(epoch)
            return next(iter(sampler))

        self.assertEqual(first_batch(0), first_batch(0))

    def test_rejects_too_few_eligible_signers(self) -> None:
        records = [SignatureRecord(Path("a.png"), "a", False)]
        with self.assertRaisesRegex(ValueError, "need at least"):
            PKBatchSampler(records, signers_per_batch=2, genuine_per_signer=2)

    def test_reduces_p_for_insufficient_writers_and_reports_missing_forgery_candidates(self) -> None:
        records = [
            SignatureRecord(Path(f"{signer}-{index}.png"), signer, False)
            for signer, count in (("a", 3), ("b", 2), ("c", 1))
            for index in range(count)
        ]
        records.append(
            SignatureRecord(
                Path("a-forgery.png"),
                "",
                True,
                target_signer_id="a",
                target_mapping_status="verified",
            )
        )
        sampler = PKBatchSampler(
            records,
            signers_per_batch=12,
            genuine_per_signer=2,
            forgeries_per_signer=2,
        )

        self.assertEqual(sampler.signers_per_batch, 2)
        self.assertEqual(sampler.insufficient_genuine_signers, 1)
        summary = sampler.eligibility_summary
        self.assertEqual(summary["requested_P"], 12)
        self.assertEqual(summary["actual_P"], 2)
        self.assertEqual(summary["writers_with_partial_F"], 1)
        self.assertEqual(summary["writers_with_no_skilled_candidates"], 1)
        batch = next(iter(sampler))
        self.assertEqual(len(batch), 5)
        self.assertEqual(len(set(batch)), len(batch))
        self.assertEqual(sampler.batch_participation[0]["writers"], 2)

    def test_excludes_unverified_and_invalid_forgery_rows(self) -> None:
        records = [
            SignatureRecord(Path(f"{signer}-{index}.png"), signer, False)
            for signer in ("a", "b")
            for index in range(2)
        ]
        records.extend(
            [
                SignatureRecord(
                    Path("unverified.png"),
                    "",
                    True,
                    target_signer_id="a",
                    target_mapping_status="unverified",
                ),
                SignatureRecord(
                    Path("missing-target.png"),
                    "",
                    True,
                    target_mapping_status="verified",
                ),
            ]
        )
        sampler = PKBatchSampler(
            records,
            signers_per_batch=2,
            genuine_per_signer=2,
            forgeries_per_signer=2,
        )

        self.assertEqual(
            sampler.excluded_forgery_counts,
            {"mapping_not_verified": 1, "missing_target_signer_id": 1},
        )
        batch = next(iter(sampler))
        self.assertNotIn(4, batch)
        self.assertNotIn(5, batch)

    def test_rejects_test_records_and_prevents_split_mixing(self) -> None:
        train = [
            SignatureRecord(Path(f"{signer}-{index}.png"), signer, False, split="train")
            for signer in ("a", "b")
            for index in range(2)
        ]
        with self.assertRaisesRegex(ValueError, "test-split"):
            PKBatchSampler(
                train + [SignatureRecord(Path("test.png"), "c", False, split="test")],
                signers_per_batch=2,
                genuine_per_signer=2,
            )
        validation = [
            SignatureRecord(Path(f"{signer}-{index}.png"), signer, False, split="val")
            for signer in ("a", "b")
            for index in range(2)
        ]
        with self.assertRaisesRegex(ValueError, "expected 'train' records"):
            PKBatchSampler(
                validation,
                signers_per_batch=2,
                genuine_per_signer=2,
                expected_split="train",
            )

    def test_builds_existing_p12_k4_f2_configuration_without_duplicate_samples(self) -> None:
        records = []
        for writer in range(12):
            signer = f"writer-{writer}"
            records.extend(
                SignatureRecord(Path(f"{signer}-genuine-{index}.png"), signer, False)
                for index in range(4)
            )
            forgery_count = 1 if writer == 10 else 0 if writer == 11 else 2
            records.extend(
                SignatureRecord(
                    Path(f"{signer}-forgery-{index}.png"),
                    "",
                    True,
                    target_signer_id=signer,
                    target_mapping_status="verified",
                )
                for index in range(forgery_count)
            )

        sampler = PKBatchSampler(
            records,
            signers_per_batch=12,
            genuine_per_signer=4,
            forgeries_per_signer=2,
            seed=13,
        )
        batch = next(iter(sampler))
        selected = [records[index] for index in batch]
        self.assertEqual(sampler.signers_per_batch, 12)
        self.assertEqual(len(set(batch)), len(batch))
        self.assertEqual(len({record.identity_id for record in selected}), 12)
        for signer in {record.identity_id for record in selected}:
            signer_records = [record for record in selected if record.identity_id == signer]
            self.assertEqual(sum(not record.is_forgery for record in signer_records), 4)
            self.assertLessEqual(sum(record.is_forgery for record in signer_records), 2)
        self.assertEqual(sampler.eligibility_summary["writers_with_full_F"], 10)
        self.assertEqual(sampler.eligibility_summary["writers_with_partial_F"], 1)
        self.assertEqual(sampler.eligibility_summary["writers_with_no_skilled_candidates"], 1)


class BalancedSamplerTests(unittest.TestCase):
    """``--balance-datasets`` is opt-in and gives every corpus an equal batch share."""

    @staticmethod
    def _records(counts: dict[str, int]) -> list[SignatureRecord]:
        records: list[SignatureRecord] = []
        for dataset, signers in counts.items():
            for signer in range(signers):
                signer_id = f"{dataset}_{signer}"
                records.extend(
                    SignatureRecord(
                        Path(f"{signer_id}_{index}.png"), signer_id, False, dataset
                    )
                    for index in range(3)
                )
        return records

    def test_balance_datasets_is_off_by_default(self) -> None:
        sampler = PKBatchSampler(
            self._records({"BHSig260": 2, "CEDAR": 2}),
            signers_per_batch=2,
            genuine_per_signer=2,
        )
        self.assertFalse(sampler.balance_datasets)

    def test_each_batch_has_an_equal_share_of_both_corpora(self) -> None:
        records = self._records({"BHSig260": 6, "CEDAR": 6})
        sampler = PKBatchSampler(
            records,
            signers_per_batch=4,
            genuine_per_signer=2,
            balance_datasets=True,
            seed=1,
        )
        batches = list(sampler)
        self.assertEqual(len(batches), 3)
        for batch in batches:
            counts = {"BHSig260": 0, "CEDAR": 0}
            for index in batch:
                counts[records[index].dataset] += 1
            self.assertEqual(counts, {"BHSig260": 4, "CEDAR": 4})

    def test_a_small_corpus_takes_its_slots_and_the_rest_go_to_the_larger_one(self) -> None:
        records = self._records({"BHSig260": 1, "CEDAR": 5})
        sampler = PKBatchSampler(
            records,
            signers_per_batch=4,
            genuine_per_signer=2,
            balance_datasets=True,
            seed=2,
        )
        batch = next(iter(sampler))
        counts = {"BHSig260": 0, "CEDAR": 0}
        for index in batch:
            counts[records[index].dataset] += 1
        self.assertEqual(counts, {"BHSig260": 2, "CEDAR": 6})


class TripletLossTests(unittest.TestCase):
    def setUp(self) -> None:
        self.embeddings = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [1.2, 0.0], [2.2, 0.0], [0.2, 0.0]],
            requires_grad=True,
        )
        self.signer_ids = torch.tensor([0, 0, 1, 1, 0])
        self.is_forgery = torch.tensor([False, False, False, False, True])

    def test_batch_hard_uses_matching_skilled_forgery_as_negative(self) -> None:
        loss, metrics = triplet_loss(
            self.embeddings,
            self.signer_ids,
            self.is_forgery,
            margin=0.3,
            mining="batch-hard",
        )
        self.assertAlmostEqual(loss.item(), 0.85, places=5)
        self.assertGreater(metrics["active_fraction"].item(), 0)
        loss.backward()
        self.assertIsNotNone(self.embeddings.grad)

    def test_semi_hard_returns_finite_loss(self) -> None:
        loss, _ = triplet_loss(
            self.embeddings,
            self.signer_ids,
            self.is_forgery,
            margin=0.3,
            mining="semi-hard",
        )
        self.assertTrue(torch.isfinite(loss).item())

    def test_requires_a_positive_per_genuine_anchor(self) -> None:
        with self.assertRaisesRegex(ValueError, "another genuine sample"):
            triplet_loss(
                torch.tensor([[0.0, 0.0], [1.0, 0.0]]),
                torch.tensor([0, 1]),
                torch.tensor([False, False]),
            )


    def test_forgery_is_never_an_anchor_or_positive(self) -> None:
        # Moving the forgery far away must not change anchors' positives: only the
        # genuine-anchor loss terms may depend on it, as a negative.
        embeddings = self.embeddings.detach().clone()
        loss_near, _ = triplet_loss(embeddings, self.signer_ids, self.is_forgery)
        embeddings[4] = torch.tensor([50.0, 0.0])
        loss_far, metrics = triplet_loss(embeddings, self.signer_ids, self.is_forgery)
        self.assertLess(loss_far.item(), loss_near.item())
        self.assertLess(metrics["mean_positive"].item(), 2.0)

    def test_semi_hard_picks_negative_within_margin_else_hardest(self) -> None:
        signer_ids = torch.tensor([0, 0, 1, 1])
        is_forgery = torch.tensor([False] * 4)
        # Anchor 0: positive at 1.0; negatives at 1.2 (semi-hard) and 0.5 (hardest).
        embeddings = torch.tensor([[0.0], [1.0], [1.2], [-0.5]])
        _, metrics = triplet_loss(
            embeddings, signer_ids, is_forgery, margin=0.3, mining="semi-hard"
        )
        _, hard_metrics = triplet_loss(
            embeddings, signer_ids, is_forgery, margin=0.3, mining="batch-hard"
        )
        self.assertGreater(
            metrics["mean_negative"].item(), hard_metrics["mean_negative"].item()
        )

    def test_rejects_unknown_mining_mode(self) -> None:
        with self.assertRaisesRegex(ValueError, "unsupported mining mode"):
            triplet_loss(
                self.embeddings, self.signer_ids, self.is_forgery, mining="random"  # type: ignore[arg-type]
            )


class SeparateNegativeLossTests(unittest.TestCase):
    def test_loss_is_random_plus_weighted_skilled_and_reports_active_triplets(self) -> None:
        embeddings = torch.tensor(
            [[0.0], [0.2], [0.8], [1.0], [0.1], [0.9]],
            requires_grad=True,
        )
        loss, metrics = separate_negative_triplet_loss(
            embeddings,
            torch.tensor([0, 0, 1, 1, 0, 1]),
            torch.tensor([False, False, False, False, True, True]),
            skilled_weight=0.5,
            random_weight=1.0,
        )

        expected = metrics["loss_random"] + 0.5 * metrics["loss_skilled"]
        self.assertAlmostEqual(loss.item(), expected.item(), places=6)
        self.assertGreater(metrics["anchors_with_skilled"].item(), 0)
        self.assertGreater(metrics["active_skilled_triplets"].item(), 0)
        self.assertLessEqual(
            metrics["active_skilled_triplets"].item(),
            metrics["anchors_with_skilled"].item(),
        )

    def test_missing_skilled_negatives_keeps_random_loss_trainable(self) -> None:
        embeddings = torch.tensor(
            [[0.0, 0.0], [1.0, 0.0], [0.2, 0.0], [1.2, 0.0]],
            requires_grad=True,
        )
        loss, metrics = separate_negative_triplet_loss(
            embeddings,
            torch.tensor([0, 0, 1, 1]),
            torch.tensor([False, False, False, False]),
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(metrics["anchors_with_skilled"].item(), 0)
        self.assertGreater(metrics["anchors_with_random"].item(), 0)
        self.assertAlmostEqual(loss.item(), metrics["loss_random"].item(), places=6)
        loss.backward()
        self.assertIsNotNone(embeddings.grad)

    def test_missing_random_negatives_keeps_skilled_loss_trainable(self) -> None:
        embeddings = torch.tensor([[0.0], [1.0], [0.2]], requires_grad=True)
        loss, metrics = separate_negative_triplet_loss(
            embeddings,
            torch.tensor([0, 0, 0]),
            torch.tensor([False, False, True]),
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertGreater(metrics["anchors_with_skilled"].item(), 0)
        self.assertEqual(metrics["anchors_with_random"].item(), 0)
        self.assertAlmostEqual(loss.item(), metrics["loss_skilled"].item(), places=6)
        loss.backward()
        self.assertIsNotNone(embeddings.grad)

    def test_weight_zero_excludes_category_from_combined_loss(self) -> None:
        embeddings = torch.tensor(
            [[0.0], [0.4], [0.1], [1.0], [1.4], [1.2], [0.05], [0.95]]
        )
        signer_ids = torch.tensor([0, 0, 1, 1, 1, 0, 0, 1])
        is_forgery = torch.tensor(
            [False, False, False, False, False, False, True, True]
        )
        loss, metrics = separate_negative_triplet_loss(
            embeddings,
            signer_ids,
            is_forgery,
            skilled_weight=0.0,
            random_weight=2.0,
        )

        self.assertGreater(metrics["anchors_with_skilled"].item(), 0)
        self.assertAlmostEqual(
            loss.item(), 2.0 * metrics["loss_random"].item(), places=6
        )

    def test_rejects_batch_without_any_negative_category(self) -> None:
        with self.assertRaisesRegex(ValueError, "needs skilled or random negatives"):
            separate_negative_triplet_loss(
                torch.tensor([[0.0], [1.0]]),
                torch.tensor([0, 0]),
                torch.tensor([False, False]),
            )

    def test_rejects_when_weights_disable_the_only_available_category(self) -> None:
        with self.assertRaisesRegex(ValueError, "disable all available"):
            separate_negative_triplet_loss(
                torch.tensor([[0.0], [1.0], [0.2]]),
                torch.tensor([0, 0, 0]),
                torch.tensor([False, False, True]),
                skilled_weight=0.0,
                random_weight=1.0,
            )

    def test_rejects_invalid_weights(self) -> None:
        with self.assertRaisesRegex(ValueError, "weights cannot be negative"):
            separate_negative_triplet_loss(
                torch.tensor([[0.0], [1.0], [0.2]]),
                torch.tensor([0, 0, 1]),
                torch.tensor([False, False, False]),
                skilled_weight=-0.1,
            )
        with self.assertRaisesRegex(ValueError, "at least one negative-loss weight"):
            separate_negative_triplet_loss(
                torch.tensor([[0.0], [1.0], [0.2]]),
                torch.tensor([0, 0, 1]),
                torch.tensor([False, False, False]),
                skilled_weight=0.0,
                random_weight=0.0,
            )


class HardNegativeBankTests(unittest.TestCase):
    @staticmethod
    def _training_records() -> list[SignatureRecord]:
        return [
            SignatureRecord(Path("a_g1.png"), "a", False, split="train"),
            SignatureRecord(Path("a_g2.png"), "a", False, split="train"),
            SignatureRecord(
                Path("a_f.png"),
                "a",
                True,
                split="train",
                target_signer_id="a",
                target_mapping_status="verified",
            ),
            SignatureRecord(Path("b_g1.png"), "b", False, split="train"),
            SignatureRecord(Path("b_g2.png"), "b", False, split="train"),
            SignatureRecord(
                Path("b_f.png"),
                "b",
                True,
                split="train",
                target_signer_id="b",
                target_mapping_status="verified",
            ),
        ]

    def test_builds_category_correct_candidates_from_train_only(self) -> None:
        embeddings = np.asarray(
            [
                [1.0, 0.0],
                [0.99, 0.1],
                [0.95, 0.3],
                [0.98, 0.2],
                [0.97, 0.24],
                [-1.0, 0.0],
            ],
            dtype=np.float32,
        )
        bank = build_hard_negative_bank(
            self._training_records(),
            embeddings,
            {"a": 0, "b": 1},
            top_k=2,
        )

        self.assertEqual(bank.skilled_candidate_count, 2)
        self.assertEqual(bank.random_candidate_count, 4)
        expected_skilled = torch.tensor([0.95, 0.3])
        expected_skilled = expected_skilled / expected_skilled.norm()
        self.assertTrue(torch.allclose(bank.skilled_by_signer[0][0], expected_skilled))
        random_a = bank.random_by_signer[0]
        self.assertTrue(
            all(
                not torch.allclose(candidate, torch.tensor([1.0, 0.0]))
                and not torch.allclose(candidate, torch.tensor([0.99, 0.1]) / torch.tensor([0.99, 0.1]).norm())
                for candidate in random_a
            )
        )

    def test_rejects_non_training_records(self) -> None:
        records = self._training_records()
        records[0] = SignatureRecord(Path("test.png"), "a", False, split="test")
        with self.assertRaisesRegex(ValueError, "training records only"):
            build_hard_negative_bank(
                records,
                np.ones((len(records), 2), dtype=np.float32),
                {"a": 0, "b": 1},
            )

    def test_random_negative_bank_contains_only_genuine_other_writer_samples(self) -> None:
        embeddings = np.asarray(
            [
                [1.0, 0.0],
                [0.99, 0.1],
                [0.95, 0.3],
                [0.98, 0.2],
                [0.97, 0.24],
                [-1.0, 0.0],
            ],
            dtype=np.float32,
        )
        bank = build_hard_negative_bank(
            self._training_records(), embeddings, {"a": 0, "b": 1}, top_k=5
        )

        genuine_b = torch.tensor([[0.98, 0.2], [0.97, 0.24]])
        genuine_b = torch.nn.functional.normalize(genuine_b, dim=1)
        self.assertEqual(len(bank.random_by_signer[0]), 2)
        for candidate in bank.random_by_signer[0]:
            self.assertTrue(any(torch.allclose(candidate, value) for value in genuine_b))
        genuine_a = torch.tensor([[1.0, 0.0], [0.99, 0.1]])
        genuine_a = torch.nn.functional.normalize(genuine_a, dim=1)
        self.assertEqual(len(bank.random_by_signer[1]), 2)
        for candidate in bank.random_by_signer[1]:
            self.assertTrue(any(torch.allclose(candidate, value) for value in genuine_a))

    def test_baseline_triplet_loss_accepts_hard_negative_bank(self) -> None:
        embeddings = torch.tensor(
            [
                [1.0, 0.0],
                [0.99, 0.1],
                [0.95, 0.3],
                [0.98, 0.2],
                [0.97, 0.24],
                [-1.0, 0.0],
            ],
            requires_grad=True,
        )
        bank = build_hard_negative_bank(
            self._training_records(),
            embeddings.detach().numpy(),
            {"a": 0, "b": 1},
            top_k=2,
        )
        loss, metrics = triplet_loss(
            embeddings,
            torch.tensor([0, 0, 0, 1, 1, 1]),
            torch.tensor([False, False, True, False, False, True]),
            margin=0.3,
            mining="batch-hard",
            hard_negative_bank=bank,
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertIn("mean_negative", metrics)
        self.assertIn("anchors_with_mined_skilled", metrics)
        self.assertIn("anchors_with_mined_random", metrics)
        loss.backward()
        self.assertIsNotNone(embeddings.grad)

    def test_unverified_forgery_is_not_added_to_skilled_negative_bank(self) -> None:
        records = self._training_records() + [
            SignatureRecord(
                Path("a_unverified.png"),
                "a",
                True,
                split="train",
                target_signer_id="a",
                target_mapping_status="unverified",
            )
        ]
        embeddings = np.asarray(
            [
                [1.0, 0.0],
                [0.99, 0.1],
                [0.95, 0.3],
                [0.98, 0.2],
                [0.97, 0.24],
                [-1.0, 0.0],
                [0.94, 0.34],
            ],
            dtype=np.float32,
        )
        with self.assertWarnsRegex(RuntimeWarning, "excluded 1 forged records"):
            bank = build_hard_negative_bank(
                records, embeddings, {"a": 0, "b": 1}, top_k=5
            )

        self.assertEqual(bank.skilled_candidate_count, 2)

    def test_cached_random_negatives_cover_a_missing_batch_category(self) -> None:
        embeddings = np.asarray(
            [
                [1.0, 0.0],
                [0.99, 0.1],
                [0.95, 0.3],
                [0.98, 0.2],
                [0.97, 0.24],
                [-1.0, 0.0],
            ],
            dtype=np.float32,
        )
        bank = build_hard_negative_bank(
            self._training_records(), embeddings, {"a": 0, "b": 1}, top_k=1
        )
        random_only_bank = HardNegativeBank(
            skilled_by_signer={},
            random_by_signer=bank.random_by_signer,
        )
        anchors = torch.tensor([[1.0, 0.0], [0.99, 0.1]], requires_grad=True)
        loss, metrics = separate_negative_triplet_loss(
            anchors,
            torch.tensor([0, 0]),
            torch.tensor([False, False]),
            hard_negative_bank=random_only_bank,
        )

        self.assertTrue(torch.isfinite(loss).item())
        self.assertEqual(metrics["anchors_with_random"].item(), 2)
        self.assertEqual(metrics["anchors_with_mined_random"].item(), 2)
        self.assertEqual(metrics["anchors_with_skilled"].item(), 0)
        loss.backward()
        self.assertIsNotNone(anchors.grad)
        self.assertTrue(torch.isfinite(anchors.grad).all())

    def test_hard_negative_candidates_are_detached_and_dimension_checked(self) -> None:
        cached = torch.tensor([[0.0, 1.0]], requires_grad=True)
        bank = HardNegativeBank(
            skilled_by_signer={},
            random_by_signer={0: cached},
        )
        anchors = torch.tensor([[1.0, 0.0], [0.9, 0.1]], requires_grad=True)
        loss, _ = separate_negative_triplet_loss(
            anchors,
            torch.tensor([0, 0]),
            torch.tensor([False, False]),
            hard_negative_bank=bank,
        )
        loss.backward()
        self.assertIsNone(cached.grad)
        self.assertIsNotNone(anchors.grad)

        invalid_bank = HardNegativeBank(
            skilled_by_signer={},
            random_by_signer={0: torch.ones(1, 3)},
        )
        with self.assertRaisesRegex(ValueError, "must have shape"):
            separate_negative_triplet_loss(
                anchors.detach(),
                torch.tensor([0, 0]),
                torch.tensor([False, False]),
                hard_negative_bank=invalid_bank,
            )
        nonfinite_bank = HardNegativeBank(
            skilled_by_signer={},
            random_by_signer={0: torch.tensor([[float("nan"), 1.0]])},
        )
        with self.assertRaisesRegex(ValueError, "must be finite"):
            separate_negative_triplet_loss(
                anchors.detach(),
                torch.tensor([0, 0]),
                torch.tensor([False, False]),
                hard_negative_bank=nonfinite_bank,
            )


class SiameseModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = SiameseSignatureModel(pretrained=False)

    def test_embeddings_are_unit_norm_and_batch_size_one_works(self) -> None:
        self.model.train()
        embedding = self.model(torch.randn(1, 3, 192, 384))
        self.assertEqual(tuple(embedding.shape), (1, 512))
        self.assertAlmostEqual(embedding.norm(dim=1).item(), 1.0, places=5)

    def test_spatial_pyramid_embeddings_are_unit_norm(self) -> None:
        model = SiameseSignatureModel(
            pretrained=False,
            pooling_mode="spatial-pyramid",
        )
        model.eval()
        with torch.inference_mode():
            embedding = model(torch.randn(1, 3, 192, 384))

        self.assertEqual(tuple(embedding.shape), (1, 512))
        self.assertAlmostEqual(embedding.norm(dim=1).item(), 1.0, places=5)
        self.assertEqual(model.projection[0].in_features, 768 * 5)

    def test_spatial_pyramid_supports_deterministic_backward(self) -> None:
        torch.use_deterministic_algorithms(True)
        try:
            model = SiameseSignatureModel(
                pretrained=False,
                pooling_mode="spatial-pyramid",
            )
            model.train()
            images = torch.randn(2, 3, 256, 512, requires_grad=True)
            embedding = model(images)
            embedding.sum().backward()
            self.assertIsNotNone(images.grad)
            self.assertIsNotNone(model.projection[0].weight.grad)
        finally:
            torch.use_deterministic_algorithms(False)

    def test_projection_head_uses_layernorm_not_batchnorm(self) -> None:
        kinds = [type(layer) for layer in self.model.projection]
        self.assertEqual(
            kinds,
            [
                torch.nn.Linear,
                torch.nn.LayerNorm,
                torch.nn.ReLU,
                torch.nn.Dropout,
                torch.nn.Linear,
            ],
        )

    def test_unfreeze_last_two_stages_only(self) -> None:
        self.model.unfreeze_last_stages(count=2)
        stages = self.model.backbone.stages
        trainable = [
            any(parameter.requires_grad for parameter in stage.parameters())
            for stage in stages
        ]
        self.assertEqual(trainable, [False, False, True, True])
        self.assertTrue(
            all(parameter.requires_grad for parameter in self.model.projection.parameters())
        )

    def test_compare_returns_cosine_similarity(self) -> None:
        self.model.eval()
        image = torch.randn(2, 3, 192, 384)
        similarity = self.model.compare(image, image)
        self.assertTrue(torch.allclose(similarity, torch.ones(2), atol=1e-5))


class DatasetAugmentationTests(unittest.TestCase):
    """The augmenter must be reachable from training data only, never from val/test."""

    @staticmethod
    def _write(path: Path, thickness: int = 6) -> Path:
        image = np.full((256, 512), 255, dtype=np.uint8)
        points = np.array([[50, 170], [180, 80], [330, 180], [460, 90]], dtype=np.int32)
        cv2.polylines(image, [points], False, 0, thickness=thickness)
        if not cv2.imwrite(str(path), image):
            raise RuntimeError(f"could not write {path}")
        return path

    def _dataset(
        self, directory: str, *, count: int = 1, augment: SignatureAugment | None = None
    ) -> SignatureDataset:
        paths = [
            self._write(Path(directory) / f"sig_{index}.png", thickness=4 + index)
            for index in range(count)
        ]
        records = [
            SignatureRecord(image_path=path, signer_id="s", is_forgery=False)
            for path in paths
        ]
        return SignatureDataset(
            records,
            {"s": 0},
            already_preprocessed=True,
            image_height=256,
            image_width=512,
            augment=augment,
        )

    @staticmethod
    def _baseline(dataset: SignatureDataset, index: int = 0) -> torch.Tensor:
        image = load_preprocessed_image(
            dataset.records[index].image_path,
            already_preprocessed=True,
            image_height=256,
            image_width=512,
        )
        return torch.from_numpy(to_model_input(image))

    def test_validation_dataset_returns_the_unmodified_image(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = self._dataset(directory)
            self.assertIsNone(dataset.augment)
            tensor, signer_index, is_forgery = dataset[0]
            self.assertTrue(torch.equal(tensor, self._baseline(dataset)))
            self.assertEqual(signer_index, 0)
            self.assertFalse(is_forgery)

    def test_train_dataset_repeats_within_an_epoch_and_changes_across_epochs(self) -> None:
        # p_rot=1 keeps this deterministic: a draw without any transform would be
        # identical to the input and could not prove the epoch changed the stream.
        with tempfile.TemporaryDirectory() as directory:
            dataset = self._dataset(
                directory, augment=SignatureAugment(seed=42, p_rot=1.0)
            )
            dataset.set_epoch(0)
            first = dataset[0][0]
            second = dataset[0][0]
            self.assertTrue(torch.equal(first, second))
            dataset.set_epoch(1)
            third = dataset[0][0]
            self.assertFalse(torch.equal(first, third))

    def test_augmentation_actually_changes_the_pixels(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            dataset = self._dataset(
                directory, count=20, augment=SignatureAugment(seed=42)
            )
            dataset.set_epoch(0)
            baselines = [self._baseline(dataset, index) for index in range(20)]
            changed = [
                not torch.equal(dataset[index][0], baselines[index]) for index in range(20)
            ]
            self.assertTrue(any(changed), "no sample was augmented across 20 draws")


if __name__ == "__main__":
    unittest.main()
