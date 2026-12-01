"""Focused tests for Stage 3 sampling and triplet mining."""

from __future__ import annotations

import csv
import tempfile
import unittest
from pathlib import Path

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
    load_manifest,
    separate_negative_triplet_loss,
    triplet_loss,
    validate_checkpoint_image_size,
)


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
    def test_records_keep_explicit_train_and_validation_split_tags(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["image_path", "signer_id", "is_forgery", "split"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "image_path": "train.png",
                            "signer_id": "signer_a",
                            "is_forgery": "false",
                            "split": "train",
                        },
                        {
                            "image_path": "val.png",
                            "signer_id": "signer_b",
                            "is_forgery": "false",
                            "split": "val",
                        },
                    ]
                )

            train, validation = load_manifest(manifest)

        self.assertEqual(train[0].split, "train")
        self.assertEqual(validation[0].split, "val")

    def test_rejects_signer_overlap_with_test_split(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.csv"
            with manifest.open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(
                    file,
                    fieldnames=["image_path", "signer_id", "is_forgery", "split"],
                )
                writer.writeheader()
                writer.writerows(
                    [
                        {
                            "image_path": "train.png",
                            "signer_id": "signer_a",
                            "is_forgery": "false",
                            "split": "train",
                        },
                        {
                            "image_path": "val.png",
                            "signer_id": "signer_b",
                            "is_forgery": "false",
                            "split": "val",
                        },
                        {
                            "image_path": "test.png",
                            "signer_id": "signer_a",
                            "is_forgery": "false",
                            "split": "test",
                        },
                    ]
                )

            with self.assertRaisesRegex(ValueError, "disjoint across train, val, and test"):
                load_manifest(manifest)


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
            SignatureRecord(Path(f"{signer}-forgery.png"), signer, True)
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
            signer_records = [record for record in selected if record.signer_id == signer]
            self.assertEqual(sum(not record.is_forgery for record in signer_records), 2)
            self.assertEqual(sum(record.is_forgery for record in signer_records), 1)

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
            SignatureRecord(Path("a_f.png"), "a", True, split="train"),
            SignatureRecord(Path("b_g1.png"), "b", False, split="train"),
            SignatureRecord(Path("b_g2.png"), "b", False, split="train"),
            SignatureRecord(Path("b_f.png"), "b", True, split="train"),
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


class SiameseModelTests(unittest.TestCase):
    def setUp(self) -> None:
        self.model = SiameseSignatureModel(pretrained=False)

    def test_embeddings_are_unit_norm_and_batch_size_one_works(self) -> None:
        self.model.train()
        embedding = self.model(torch.randn(1, 3, 192, 384))
        self.assertEqual(tuple(embedding.shape), (1, 512))
        self.assertAlmostEqual(embedding.norm(dim=1).item(), 1.0, places=5)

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
