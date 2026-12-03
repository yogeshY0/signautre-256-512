from __future__ import annotations

import unittest
from pathlib import Path

import numpy as np

from training.evaluate_multiref import (
    _combined_metrics_for_scores,
    evaluate_splits,
    score_reference_draw,
)
from training.stage3_metric_learning import SignatureRecord


def _records() -> list[SignatureRecord]:
    records = []
    for dataset, signers in (
        ("BHSig260", ("bhsig_a", "bhsig_b")),
        ("CEDAR", ("cedar_a", "cedar_b")),
    ):
        for signer in signers:
            for index in range(4):
                records.append(
                    SignatureRecord(
                        Path(f"{signer}_g{index}.png"),
                        signer,
                        False,
                        dataset=dataset,
                        split="val",
                    )
                )
            records.append(
                SignatureRecord(
                    Path(f"{signer}_f.png"),
                    signer,
                    True,
                    dataset=dataset,
                    split="val",
                    target_signer_id=signer,
                    target_mapping_status="verified",
                )
            )
    return records


def _embeddings(count: int, seed: int) -> np.ndarray:
    vectors = np.random.default_rng(seed).normal(size=(count, 8))
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


class RandomEnrollmentTests(unittest.TestCase):
    def test_seeded_draw_is_repeatable_and_keeps_enrollment_out_of_queries(self) -> None:
        records = _records()
        embeddings = _embeddings(len(records), 1)

        first = score_reference_draw(records, embeddings, 2, seed=31)
        second = score_reference_draw(records, embeddings, 2, seed=31)

        self.assertEqual(first.enrollment.references, second.enrollment.references)
        self.assertEqual(
            [(query.index, query.target_signer, query.kind) for query in first.enrollment.queries],
            [(query.index, query.target_signer, query.kind) for query in second.enrollment.queries],
        )
        for query in first.enrollment.queries:
            source_signer = records[query.index].signer_id
            if query.kind == "genuine":
                self.assertNotIn(query.index, first.enrollment.references[query.target_signer])
            elif query.kind == "random":
                self.assertNotEqual(source_signer, query.target_signer)
                self.assertNotIn(query.index, first.enrollment.references[source_signer])
            else:
                self.assertTrue(records[query.index].is_forgery)

    def test_random_query_dataset_is_grouped_by_claimed_writer(self) -> None:
        records = _records()
        draw = score_reference_draw(
            records,
            _embeddings(len(records), 2),
            1,
            seed=19,
        )
        for query, dataset in zip(
            [q for q in draw.enrollment.queries if q.kind == "random"],
            draw.datasets["random"],
        ):
            target_dataset = next(
                record.dataset
                for record in records
                if record.signer_id == query.target_signer
            )
            self.assertEqual(dataset, target_dataset)


class RepeatedEvaluationTests(unittest.TestCase):
    def test_combined_metrics_report_eer_and_validation_threshold_rates(self) -> None:
        metrics = _combined_metrics_for_scores(
            np.asarray([0.8, 0.65, 0.5]),
            np.asarray([0.7, 0.6, 0.4]),
            validation_eer_threshold=0.6,
        )

        self.assertAlmostEqual(metrics["eer"], 1 / 3)
        self.assertEqual(metrics["eer_threshold"], 0.65)
        self.assertAlmostEqual(metrics["far_at_eer_threshold"], 1 / 3)
        self.assertAlmostEqual(metrics["frr_at_eer_threshold"], 1 / 3)
        self.assertEqual(metrics["validation_eer_threshold"], 0.6)
        self.assertAlmostEqual(metrics["far_at_validation_eer_threshold"], 2 / 3)
        self.assertAlmostEqual(metrics["frr_at_validation_eer_threshold"], 1 / 3)

    def test_reports_skilled_and_random_metrics_by_dataset_and_pooled(self) -> None:
        records = _records()
        validation_embeddings = _embeddings(len(records), 4)
        test_embeddings = _embeddings(len(records), 5)

        report = evaluate_splits(
            records,
            records,
            validation_embeddings,
            test_embeddings,
            reference_counts=(1, 2),
            repeats=4,
            seed=42,
        )

        self.assertEqual(report["protocol"]["reference_repeats"], 4)
        by_count = report["by_reference_count"]
        self.assertEqual(set(by_count), {"1", "2"})
        for result in by_count.values():
            self.assertIn("combined_eer_threshold_calibration", result)
            self.assertEqual(
                set(result["validation"]["per_dataset"]),
                {"BHSig260", "CEDAR"},
            )
            self.assertEqual(
                set(result["test"]["per_dataset"]),
                {"BHSig260", "CEDAR"},
            )
            for split in ("validation", "test"):
                self.assertIn("eer_skilled", result[split]["pooled"])
                self.assertIn("eer_random", result[split]["pooled"])
                self.assertIn("combined", result[split]["pooled"])
                self.assertIn(
                    "far_at_validation_eer_threshold",
                    result[split]["pooled"]["combined"],
                )
                self.assertIn(
                    "frr_at_validation_eer_threshold",
                    result[split]["pooled"]["combined"],
                )
                for dataset_metrics in result[split]["per_dataset"].values():
                    self.assertIn("eer_skilled", dataset_metrics)
                    self.assertIn("eer_random", dataset_metrics)
                    self.assertEqual(dataset_metrics["eer_random"]["draws"], 4)

    def test_test_scores_cannot_change_validation_threshold(self) -> None:
        records = _records()
        validation_embeddings = _embeddings(len(records), 6)
        test_embeddings = _embeddings(len(records), 7)
        perturbed_test_embeddings = _embeddings(len(records), 88)

        first = evaluate_splits(
            records,
            records,
            validation_embeddings,
            test_embeddings,
            reference_counts=(1,),
            repeats=3,
            seed=10,
        )
        second = evaluate_splits(
            records,
            records,
            validation_embeddings,
            perturbed_test_embeddings,
            reference_counts=(1,),
            repeats=3,
            seed=10,
        )

        first_threshold = first["by_reference_count"]["1"]["threshold_calibration"]["threshold"]
        second_threshold = second["by_reference_count"]["1"]["threshold_calibration"]["threshold"]
        self.assertEqual(first_threshold, second_threshold)
        first_eer_threshold = first["by_reference_count"]["1"][
            "combined_eer_threshold_calibration"
        ]["threshold"]
        second_eer_threshold = second["by_reference_count"]["1"][
            "combined_eer_threshold_calibration"
        ]["threshold"]
        self.assertEqual(first_eer_threshold, second_eer_threshold)

    def test_omitting_target_far_uses_combined_validation_eer_threshold(self) -> None:
        records = _records()
        embeddings = _embeddings(len(records), 9)

        report = evaluate_splits(
            records,
            records,
            embeddings,
            embeddings,
            reference_counts=(1,),
            repeats=3,
            seed=10,
            target_far=None,
        )

        result = report["by_reference_count"]["1"]
        calibration = result["threshold_calibration"]
        eer_threshold = result["combined_eer_threshold_calibration"]["threshold"]
        self.assertEqual(calibration["calibration_mode"], "combined_validation_eer")
        self.assertEqual(calibration["threshold"], eer_threshold)

    def test_rejects_writers_without_a_genuine_query_sample(self) -> None:
        records = _records()
        embeddings = _embeddings(len(records), 9)

        with self.assertRaisesRegex(ValueError, "at least 5 genuine records"):
            evaluate_splits(
                records,
                records,
                embeddings,
                embeddings,
                reference_counts=(4,),
                repeats=1,
            )


if __name__ == "__main__":
    unittest.main()
