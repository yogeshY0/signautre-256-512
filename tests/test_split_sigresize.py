from __future__ import annotations

import unittest

from training.split_sigresize import assign_writer_splits, validate_split_integrity


class SigResizeSplitTests(unittest.TestCase):
    def test_writer_assignment_is_seeded_and_uses_largest_remainder(self) -> None:
        writer_ids = [f"SigResize-{index}" for index in range(1, 116)]

        first = assign_writer_splits(writer_ids, seed=42)
        second = assign_writer_splits(writer_ids, seed=42)

        self.assertEqual(first, second)
        self.assertEqual(
            {
                split: sum(value == split for value in first.values())
                for split in ("train", "val", "test")
            },
            {"train": 81, "val": 17, "test": 17},
        )

    def test_integrity_accepts_verified_forgery_with_target_in_same_split(self) -> None:
        validate_split_integrity(
            [
                {
                    "split": "val",
                    "is_forgery": "false",
                    "signer_id": "SigResize-1",
                    "target_signer_id": "",
                    "target_mapping_status": "",
                },
                {
                    "split": "val",
                    "is_forgery": "true",
                    "signer_id": "",
                    "target_signer_id": "SigResize-1",
                    "target_mapping_status": "verified",
                },
            ]
        )

    def test_integrity_rejects_writer_overlap_between_splits(self) -> None:
        with self.assertRaisesRegex(ValueError, "overlap across splits"):
            validate_split_integrity(
                [
                    {
                        "split": "train",
                        "is_forgery": "false",
                        "signer_id": "SigResize-1",
                        "target_signer_id": "",
                        "target_mapping_status": "",
                    },
                    {
                        "split": "val",
                        "is_forgery": "true",
                        "signer_id": "",
                        "target_signer_id": "SigResize-1",
                        "target_mapping_status": "verified",
                    },
                ]
            )

    def test_integrity_rejects_forgery_without_same_split_genuine_target(self) -> None:
        with self.assertRaisesRegex(ValueError, "has no genuine sample"):
            validate_split_integrity(
                [
                    {
                        "split": "test",
                        "is_forgery": "true",
                        "signer_id": "",
                        "target_signer_id": "SigResize-9",
                        "target_mapping_status": "verified",
                    }
                ]
            )


if __name__ == "__main__":
    unittest.main()
