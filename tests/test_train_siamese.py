"""Focused tests for validation-EER checkpoint selection.

Selection is the part of training that decides which weights survive, so these tests pin
down three things: the validation EER is computed with exactly the evaluation protocol,
it ranks a better-separated embedding space lower, and the comparison rule cannot be
fooled into overwriting a good checkpoint.
"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from scoring.metrics import eer_threshold
from training import evaluate, train_siamese
from training.protocol import skilled_eer, skilled_frr_at_far
from training.stage3_metric_learning import HardNegativeBank, SignatureRecord

REFERENCES = 1


class TrainingDefaultsTests(unittest.TestCase):
    def test_augmentation_is_opt_in(self) -> None:
        with mock.patch("sys.argv", ["train_siamese", "--manifest", "manifest.csv"]):
            self.assertFalse(train_siamese._parse_args().augment)

        with mock.patch(
            "sys.argv",
            ["train_siamese", "--manifest", "manifest.csv", "--augment"],
        ):
            self.assertTrue(train_siamese._parse_args().augment)


class NegativeLossConfigTests(unittest.TestCase):
    def test_existing_combined_loss_remains_the_default(self) -> None:
        with mock.patch("sys.argv", ["train_siamese", "--manifest", "manifest.csv"]):
            args = train_siamese._parse_args()

        self.assertEqual(args.negative_loss_mode, "baseline")
        self.assertEqual(args.skilled_loss_weight, 1.0)
        self.assertEqual(args.random_loss_weight, 1.0)
        self.assertFalse(args.hard_negative_mining)
        self.assertEqual(args.hard_mining_top_k, 5)
        self.assertEqual(args.hard_mining_refresh_epochs, 5)
        self.assertEqual(args.hard_mining_start_epoch, 1)

    def test_separate_loss_settings_are_saved_in_training_config(self) -> None:
        with mock.patch(
            "sys.argv",
            [
                "train_siamese",
                "--manifest",
                "manifest.csv",
                "--negative-loss-mode",
                "separate",
                "--skilled-loss-weight",
                "0.7",
                "--random-loss-weight",
                "1.3",
                "--hard-negative-mining",
                "--hard-mining-top-k",
                "3",
                "--hard-mining-refresh-epochs",
                "2",
                "--hard-mining-start-epoch",
                "4",
            ],
        ):
            args = train_siamese._parse_args()

        config = train_siamese._training_config(args)
        self.assertEqual(config["negative_loss_mode"], "separate")
        self.assertEqual(config["skilled_loss_weight"], 0.7)
        self.assertEqual(config["random_loss_weight"], 1.3)
        self.assertTrue(config["hard_negative_mining"])
        self.assertEqual(config["hard_mining_top_k"], 3)
        self.assertEqual(config["hard_mining_refresh_epochs"], 2)
        self.assertEqual(config["hard_mining_start_epoch"], 4)
        self.assertEqual(config["warmup_mining"], "semi-hard")
        self.assertEqual(config["fine_tune_mining"], "batch-hard")

    def test_baseline_loss_can_enable_hard_negative_mining(self) -> None:
        with mock.patch(
            "sys.argv",
            [
                "train_siamese",
                "--manifest",
                "manifest.csv",
                "--negative-loss-mode",
                "baseline",
                "--hard-negative-mining",
                "--pooling-mode",
                "spatial-pyramid",
                "--hard-mining-top-k",
                "5",
            ],
        ):
            args = train_siamese._parse_args()

        config = train_siamese._training_config(args)
        self.assertEqual(config["negative_loss_mode"], "baseline")
        self.assertTrue(config["hard_negative_mining"])
        self.assertEqual(config["pooling_mode"], "spatial-pyramid")
        self.assertEqual(config["hard_mining_top_k"], 5)

    def test_spatial_pyramid_settings_are_saved(self) -> None:
        with mock.patch(
            "sys.argv",
            [
                "train_siamese",
                "--manifest",
                "manifest.csv",
                "--pooling-mode",
                "spatial-pyramid",
                "--init-backbone-checkpoint",
                "best_model2.pt",
            ],
        ):
            args = train_siamese._parse_args()

        config = train_siamese._training_config(args)
        self.assertEqual(args.pooling_mode, "spatial-pyramid")
        self.assertEqual(config["pooling_mode"], "spatial-pyramid")
        self.assertEqual(config["init_backbone_checkpoint"], "best_model2.pt")

    def test_reference_repeat_settings_are_saved(self) -> None:
        with mock.patch(
            "sys.argv",
            [
                "train_siamese",
                "--manifest",
                "manifest.csv",
                "--reference-selection",
                "random",
                "--reference-repeats",
                "20",
            ],
        ):
            args = train_siamese._parse_args()

        config = train_siamese._training_config(args)
        self.assertEqual(config["reference_selection"], "random")
        self.assertEqual(config["reference_repeats"], 20)
        self.assertEqual(config["seed"], 42)

    def test_checkpoint_metadata_captures_command_and_resolved_settings(self) -> None:
        with mock.patch(
            "sys.argv",
            ["train_siamese", "--manifest", "manifest.csv", "--seed", "17"],
        ):
            args = train_siamese._parse_args()
            metadata = train_siamese._run_metadata(args)

        self.assertIn("train_siamese --manifest manifest.csv --seed 17", metadata["command"])
        self.assertEqual(metadata["resolved_args"]["manifest"], "manifest.csv")
        self.assertEqual(metadata["resolved_args"]["seed"], 17)

    def test_backbone_initialization_loads_only_matching_backbone_weights(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_directory:
            checkpoint_path = Path(temporary_directory) / "checkpoint.pt"
            torch.save(
                {
                    "model_state_dict": {
                        "backbone.stem.weight": torch.ones(1),
                        "projection.0.weight": torch.zeros(1),
                    }
                },
                checkpoint_path,
            )
            backbone = mock.Mock()
            model = mock.Mock(backbone=backbone)

            train_siamese._initialize_backbone(model, checkpoint_path)

        backbone.load_state_dict.assert_called_once()
        loaded_state = backbone.load_state_dict.call_args.args[0]
        self.assertEqual(list(loaded_state), ["stem.weight"])
        self.assertTrue(torch.equal(loaded_state["stem.weight"], torch.ones(1)))

    def test_mining_start_must_leave_an_epoch_to_use_the_bank(self) -> None:
        with mock.patch(
            "sys.argv",
            [
                "train_siamese",
                "--manifest",
                "manifest.csv",
                "--negative-loss-mode",
                "separate",
                "--hard-negative-mining",
                "--phase1-epochs",
                "1",
                "--phase2-epochs",
                "0",
                "--hard-mining-start-epoch",
                "1",
            ],
        ):
            with self.assertRaisesRegex(ValueError, "so the refreshed bank can be used"):
                train_siamese.main()


class HardNegativeRefreshTests(unittest.TestCase):
    @staticmethod
    def _model() -> train_siamese.SiameseSignatureModel:
        return train_siamese.SiameseSignatureModel(pretrained=False)

    @staticmethod
    def _records() -> list[SignatureRecord]:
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
        ]

    def test_refresh_embeds_only_explicit_training_records(self) -> None:
        records = self._records()
        vectors = np.asarray(
            [
                [1.0, 0.0],
                [0.99, 0.1],
                [0.95, 0.3],
                [0.98, 0.2],
                [0.97, 0.24],
            ],
            dtype=np.float32,
        )
        with mock.patch.object(
            train_siamese, "embed_records", return_value=vectors
        ) as embed:
            bank = train_siamese._refresh_hard_negative_bank(
                self._model(),
                records,
                {"a": 0, "b": 1},
                torch.device("cpu"),
                already_preprocessed=True,
                image_height=256,
                image_width=512,
                batch_size=8,
                workers=0,
                top_k=2,
            )

        self.assertEqual(bank.skilled_candidate_count, 1)
        self.assertEqual(bank.random_candidate_count, 4)
        self.assertEqual(embed.call_args.args[1], records)

    def test_refresh_rejects_validation_before_embedding(self) -> None:
        records = self._records()
        records[0] = SignatureRecord(Path("val.png"), "a", False, split="val")
        with mock.patch.object(train_siamese, "embed_records") as embed:
            with self.assertRaisesRegex(ValueError, "training records only"):
                train_siamese._refresh_hard_negative_bank(
                    self._model(),
                    records,
                    {"a": 0, "b": 1},
                    torch.device("cpu"),
                    already_preprocessed=True,
                    image_height=256,
                    image_width=512,
                    batch_size=8,
                    workers=0,
                    top_k=2,
                )
        embed.assert_not_called()

    def test_training_epoch_uses_cached_negatives_and_reports_them(self) -> None:
        class TinyEmbeddingModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.projection = torch.nn.Linear(2, 2, bias=False)

            def forward(self, images: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.normalize(self.projection(images), dim=1)

        model = TinyEmbeddingModel()
        loader = DataLoader(
            TensorDataset(
                torch.tensor(
                    [
                        [1.0, 0.0],
                        [0.9, 0.1],
                        [0.0, 1.0],
                        [0.1, 0.9],
                        [1.0, 0.0],
                        [0.9, 0.1],
                        [0.0, 1.0],
                        [0.1, 0.9],
                    ]
                ),
                torch.tensor([0, 0, 1, 1, 0, 0, 1, 1]),
                torch.tensor([False] * 8),
            ),
            batch_size=4,
        )
        bank = HardNegativeBank(
            skilled_by_signer={},
            random_by_signer={
                0: torch.tensor([[0.0, 1.0]]),
                1: torch.tensor([[1.0, 0.0]]),
            },
        )

        metrics = train_siamese._run_epoch(
            model,
            loader,
            torch.device("cpu"),
            mining="batch-hard",
            margin=3.0,
            negative_loss_mode="separate",
            hard_negative_bank=bank,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
        )

        self.assertGreater(metrics["anchors_with_mined_random"], 0)
        self.assertEqual(metrics["anchors_with_random"], 8)
        self.assertEqual(metrics["anchors_with_mined_random"], 8)
        self.assertEqual(metrics["anchors_with_skilled"], 0)
        self.assertGreater(metrics["effective_updates"], 0)
        self.assertEqual(metrics["hard_negative_bank_used"], 1.0)


class ValidationLossTests(unittest.TestCase):
    @staticmethod
    def _records() -> list[SignatureRecord]:
        records = [
            SignatureRecord(Path(f"{signer}/{index}.png"), signer, False, split="val")
            for signer in ("a", "b")
            for index in range(2)
        ]
        records.extend(
            SignatureRecord(
                Path(f"{signer}/forgery.png"),
                signer,
                True,
                split="val",
                target_signer_id=signer,
                target_mapping_status="verified",
            )
            for signer in ("a", "b")
        )
        records.extend(
            [
                SignatureRecord(Path("c/one.png"), "c", False, split="val"),
                SignatureRecord(
                    Path("c/forgery.png"),
                    "c",
                    True,
                    split="val",
                    target_signer_id="c",
                    target_mapping_status="verified",
                ),
            ]
        )
        return records

    def test_selects_all_eligible_validation_rows_once_and_deterministically(self) -> None:
        records = train_siamese._validation_loss_records(self._records())
        self.assertEqual(len(records), 6)
        self.assertEqual({record.signer_id for record in records}, {"a", "b"})

        class RecordingModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.seen: list[torch.Tensor] = []

            def forward(self, images: torch.Tensor) -> torch.Tensor:
                self.seen.append(images.detach().clone())
                return torch.nn.functional.normalize(images, dim=1)

        images = torch.tensor(
            [
                [1.0, 0.0],
                [0.99, 0.1],
                [0.0, 1.0],
                [0.1, 0.99],
                [0.95, 0.3],
                [0.3, 0.95],
            ]
        )
        dataset = TensorDataset(
            images,
            torch.tensor([0, 0, 1, 1, 0, 1]),
            torch.tensor([False, False, False, False, True, True]),
        )
        first_model = RecordingModel()
        first = train_siamese._run_epoch(
            first_model,
            DataLoader(dataset, batch_size=2, shuffle=False),
            torch.device("cpu"),
            mining="batch-hard",
            margin=0.3,
        )
        second = train_siamese._run_epoch(
            RecordingModel(),
            DataLoader(dataset, batch_size=2, shuffle=False),
            torch.device("cpu"),
            mining="batch-hard",
            margin=0.3,
        )

        self.assertEqual(first["records_seen"], 6.0)
        self.assertEqual(first["batches"], 3.0)
        self.assertTrue(torch.equal(torch.cat(first_model.seen), images))
        self.assertEqual(first["loss"], second["loss"])

    def test_rejects_train_and_test_records_in_validation_loss(self) -> None:
        for split in ("train", "test"):
            records = self._records()
            records[0] = SignatureRecord(
                Path(f"{split}.png"), "a", False, split=split
            )
            with self.subTest(split=split):
                with self.assertRaisesRegex(ValueError, "validation records only"):
                    train_siamese._validation_loss_records(records)

    def test_validation_eer_still_receives_every_validation_record(self) -> None:
        records = self._records()
        self.assertEqual(len(train_siamese._validation_loss_records(records)), 6)
        embeddings = np.ones((len(records), 2), dtype=np.float32)
        with mock.patch.object(
            train_siamese, "embed_records", return_value=embeddings
        ), mock.patch.object(
            train_siamese, "skilled_eer", return_value=0.25
        ) as metric:
            result = train_siamese._validation_skilled_eer(
                None,
                records,
                REFERENCES,
                "cpu",
                already_preprocessed=True,
                image_height=256,
                image_width=512,
                batch_size=8,
            )

        self.assertEqual(result, 0.25)
        self.assertEqual(metric.call_args.args[0], records)

    def test_epoch_fails_clearly_when_all_triplets_are_inactive(self) -> None:
        class IdentityModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(1.0))

            def forward(self, images: torch.Tensor) -> torch.Tensor:
                return torch.nn.functional.normalize(images * self.scale, dim=1)

        model = IdentityModel()
        loader = DataLoader(
            TensorDataset(
                torch.tensor(
                    [
                        [1.0, 0.0],
                        [0.999, 0.01],
                        [-1.0, 0.0],
                        [-0.999, 0.01],
                    ]
                ),
                torch.tensor([0, 0, 1, 1]),
                torch.tensor([False] * 4),
            ),
            batch_size=4,
        )
        with self.assertRaisesRegex(RuntimeError, "no effective updates"):
            train_siamese._run_epoch(
                model,
                loader,
                torch.device("cpu"),
                mining="batch-hard",
                margin=0.1,
                optimizer=torch.optim.SGD(model.parameters(), lr=0.01),
            )

        zero_loss, _ = train_siamese.triplet_loss(
            model(
                torch.tensor(
                    [
                        [1.0, 0.0],
                        [0.999, 0.01],
                        [-1.0, 0.0],
                        [-0.999, 0.01],
                    ]
                )
            ),
            torch.tensor([0, 0, 1, 1]),
            torch.tensor([False] * 4),
            margin=0.1,
        )
        self.assertEqual(zero_loss.item(), 0.0)
        self.assertTrue(zero_loss.requires_grad)
        zero_loss.backward()
        self.assertIsNotNone(model.scale.grad)


def _records() -> list[SignatureRecord]:
    """Three signers, each with two genuine signatures and one skilled forgery."""
    return [
        SignatureRecord(
            image_path=Path(f"{signer}/{kind}.png"),
            signer_id=signer,
            is_forgery=kind == "forgery",
            dataset="DS",
        )
        for signer in ("a", "b", "c")
        for kind in ("genuine_1", "genuine_2", "forgery")
    ]


def _embeddings(forgeries_placed_on_their_signer: bool) -> np.ndarray:
    """Return unit-norm 3-D embeddings in record order.

    Genuine samples of a signer share a direction. A forgery sits in a different
    signer's direction (well separated) or on its own signer (inseparable).
    """
    genuine = {"a": [1.0, 0.0, 0.0], "b": [0.0, 1.0, 0.0], "c": [-1.0, 0.0, 0.0]}
    forgery = (
        {"a": genuine["a"], "b": genuine["b"], "c": genuine["c"]}
        if forgeries_placed_on_their_signer
        else {"a": genuine["b"], "b": [0.0, 0.0, 1.0], "c": [0.0, 0.0, 1.0]}
    )
    rows = []
    for signer in ("a", "b", "c"):
        rows.extend([genuine[signer], genuine[signer], forgery[signer]])
    return np.asarray(rows, dtype=np.float64)


def _select(embeddings: np.ndarray):
    """Run the selection metric with the embedding pass patched out."""
    records = _records()
    with mock.patch.object(
        train_siamese, "embed_records", return_value=embeddings
    ) as patched:
        value = train_siamese._validation_skilled_eer(
            None,
            records,
            REFERENCES,
            "cpu",
            already_preprocessed=True,
            image_height=256,
            image_width=512,
            batch_size=8,
        )
    return value, patched, records


class ValidationEerTests(unittest.TestCase):
    def test_matches_the_evaluation_protocol(self) -> None:
        embeddings = _embeddings(forgeries_placed_on_their_signer=False)
        value, _, records = _select(embeddings)

        # Selection goes through the shared protocol...
        expected = skilled_eer(records, embeddings, REFERENCES)
        # ...and evaluation scores the same records through its own split helper.
        scores, _ = evaluate._evaluate_split(
            records, embeddings, [], REFERENCES, None, 0
        )
        evaluated = eer_threshold(scores["deep_genuine"], scores["deep_skilled"])[1]

        self.assertAlmostEqual(value, expected)
        self.assertAlmostEqual(value, evaluated)
        self.assertAlmostEqual(value, 0.0)

    def test_a_worse_embedding_space_gets_a_higher_eer(self) -> None:
        separated, _, _ = _select(_embeddings(forgeries_placed_on_their_signer=False))
        inseparable, _, _ = _select(_embeddings(forgeries_placed_on_their_signer=True))
        self.assertLess(separated, inseparable)

    def test_selection_uses_the_configured_reference_count(self) -> None:
        embeddings = _embeddings(forgeries_placed_on_their_signer=False)
        records = _records()
        with mock.patch.object(
            train_siamese, "embed_records", return_value=embeddings
        ), mock.patch.object(train_siamese, "skilled_eer", return_value=0.25) as metric:
            value = train_siamese._validation_skilled_eer(
                None,
                records,
                REFERENCES,
                "cpu",
                already_preprocessed=True,
                image_height=256,
                image_width=512,
                batch_size=8,
            )
        self.assertEqual(value, 0.25)
        metric.assert_called_once()
        call_args, call_kwargs = metric.call_args
        self.assertEqual(call_args[2], REFERENCES)
        self.assertEqual(call_kwargs["reference_selection"], "first")

    def test_selection_averages_seeded_reference_draws(self) -> None:
        embeddings = _embeddings(forgeries_placed_on_their_signer=False)
        records = _records()
        with mock.patch.object(
            train_siamese, "embed_records", return_value=embeddings
        ), mock.patch.object(
            train_siamese, "skilled_eer", side_effect=[0.1, 0.3, 0.5]
        ) as metric:
            value = train_siamese._validation_skilled_eer(
                None,
                records,
                REFERENCES,
                "cpu",
                already_preprocessed=True,
                image_height=256,
                image_width=512,
                batch_size=8,
                reference_selection="random",
                reference_repeats=3,
                seed=42,
            )

        self.assertAlmostEqual(value, 0.3)
        self.assertEqual(
            [entry.kwargs["seed"] for entry in metric.call_args_list],
            [
                REFERENCES * 100_000 + 42,
                REFERENCES * 100_000 + 43,
                REFERENCES * 100_000 + 44,
            ],
        )
        self.assertTrue(
            all(
                entry.kwargs["reference_selection"] == "random"
                for entry in metric.call_args_list
            )
        )

    def test_passes_the_preprocessing_settings_to_the_embedding_pass(self) -> None:
        embeddings = _embeddings(forgeries_placed_on_their_signer=False)
        _, patched, _ = _select(embeddings)
        arguments = patched.call_args.kwargs
        self.assertEqual(arguments["image_height"], 256)
        self.assertEqual(arguments["image_width"], 512)
        self.assertEqual(arguments["batch_size"], 8)
        self.assertTrue(arguments["already_preprocessed"])
        self.assertEqual(arguments["device"], "cpu")


class ValidationOperatingPointTests(unittest.TestCase):
    def test_fixed_far_selection_matches_shared_protocol(self) -> None:
        embeddings = _embeddings(forgeries_placed_on_their_signer=False)
        records = _records()
        with mock.patch.object(
            train_siamese, "embed_records", return_value=embeddings
        ):
            actual = train_siamese._validation_frr_at_far(
                None,
                records,
                REFERENCES,
                0.3,
                torch.device("cpu"),
                already_preprocessed=True,
                image_height=256,
                image_width=512,
                batch_size=8,
            )
        expected = skilled_frr_at_far(records, embeddings, REFERENCES, 0.3)

        self.assertEqual(actual, expected)

    def test_fixed_far_checkpoint_selection_is_configurable(self) -> None:
        with mock.patch(
            "sys.argv",
            [
                "train_siamese",
                "--manifest",
                "manifest.csv",
                "--select-by",
                "frr-at-far",
                "--selection-target-far",
                "0.03",
            ],
        ):
            args = train_siamese._parse_args()

        self.assertEqual(args.select_by, "frr-at-far")
        self.assertEqual(args.selection_target_far, 0.03)
        self.assertEqual(
            train_siamese._training_config(args)["selection_target_far"], 0.03
        )


class SelectionRuleTests(unittest.TestCase):
    def test_lower_wins(self) -> None:
        self.assertTrue(train_siamese._improves(0.05, 0.08))
        self.assertFalse(train_siamese._improves(0.08, 0.05))

    def test_a_tie_keeps_the_earlier_checkpoint(self) -> None:
        self.assertFalse(train_siamese._improves(0.08, 0.08))

    def test_nan_never_wins(self) -> None:
        self.assertFalse(train_siamese._improves(float("nan"), 0.10))
        self.assertFalse(train_siamese._improves(float("nan"), float("nan")))


class EarlyStopTests(unittest.TestCase):
    """Early stopping applies to the fine-tune phase only and is off by default."""

    def test_patience_zero_never_stops(self) -> None:
        self.assertFalse(train_siamese._should_stop_early(100, 0, "fine_tune"))

    def test_stops_once_stale_epochs_reach_patience(self) -> None:
        self.assertFalse(train_siamese._should_stop_early(7, 8, "fine_tune"))
        self.assertTrue(train_siamese._should_stop_early(8, 8, "fine_tune"))
        self.assertTrue(train_siamese._should_stop_early(9, 8, "fine_tune"))

    def test_warmup_is_never_stopped(self) -> None:
        self.assertFalse(train_siamese._should_stop_early(50, 8, "warmup"))


class MissingImageTests(unittest.TestCase):
    def test_missing_paths_are_reported(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            record = SignatureRecord(Path(directory) / "missing.png", "s", False)
            with self.assertRaisesRegex(FileNotFoundError, "do not exist"):
                train_siamese._require_existing_images([record])

    def test_existing_paths_pass(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ok.png"
            path.write_bytes(b"not really a png")
            train_siamese._require_existing_images(
                [SignatureRecord(path, "s", False)], [SignatureRecord(path, "s", True)]
            )


class TrainDatasetFilterTests(unittest.TestCase):
    """``--train-datasets`` must change the train split and nothing else."""

    @staticmethod
    def _records() -> list[SignatureRecord]:
        return [
            SignatureRecord(Path(f"{dataset}/{signer}.png"), signer, False, dataset)
            for dataset, signers in (
                ("BHSig260", ("bh1", "bh2")),
                ("CEDAR", ("ce1",)),
                ("SigResize", ("sr1", "sr2")),
            )
            for signer in signers
        ]

    def test_no_request_keeps_every_row(self) -> None:
        records = self._records()
        self.assertEqual(train_siamese._filter_train_datasets(records, None), records)
        self.assertEqual(train_siamese._filter_train_datasets(records, []), records)

    def test_request_keeps_only_those_corpora(self) -> None:
        kept = train_siamese._filter_train_datasets(self._records(), ["BHSig260", "CEDAR"])
        self.assertEqual([record.signer_id for record in kept], ["bh1", "bh2", "ce1"])
        self.assertEqual({record.dataset for record in kept}, {"BHSig260", "CEDAR"})

    def test_unknown_corpus_is_rejected_with_the_available_list(self) -> None:
        with self.assertRaisesRegex(ValueError, "available: \\['BHSig260', 'CEDAR', 'SigResize'\\]"):
            train_siamese._filter_train_datasets(self._records(), ["SigResize2"])

    def test_signer_spanning_two_corpora_is_rejected(self) -> None:
        records = self._records() + [
            SignatureRecord(Path("SigResize/bh1.png"), "bh1", False, "SigResize")
        ]
        with self.assertRaisesRegex(ValueError, "span multiple datasets"):
            train_siamese._filter_train_datasets(records, ["BHSig260", "SigResize"])

    def test_empty_input_is_rejected(self) -> None:
        # A request against no rows cannot name a known corpus, so it fails on the
        # unknown-name check rather than silently returning an empty training set.
        with self.assertRaisesRegex(ValueError, "unknown dataset"):
            train_siamese._filter_train_datasets([], ["CEDAR"])


if __name__ == "__main__":
    unittest.main()
