from __future__ import annotations

import unittest
from unittest.mock import Mock

from streamlit_app import quality_reasons, show_quality_status


class QualityStatusTests(unittest.TestCase):
    def test_flagged_metadata_has_actionable_reasons(self) -> None:
        reasons = quality_reasons(
            {
                "warnings": ["low contrast", "low laplacian variance"],
                "crop_clipped": True,
                "artifact_uncertain": True,
            }
        )

        self.assertEqual(
            reasons,
            [
                "Low contrast: use a clearer, evenly lit image.",
                "Possible blur: retake the image in focus.",
                "Ink touches an image edge; check that the full signature is captured.",
                "Possible non-signature marks were detected and preserved for review.",
            ],
        )

    def test_flagged_status_explains_that_scoring_still_ran(self) -> None:
        container = Mock()

        show_quality_status(
            container,
            "Reference 1",
            {"quality_status": "flagged", "warnings": []},
        )

        container.warning.assert_called_once_with(
            "Reference 1 is flagged for quality review. This is not a rejection; "
            "the model still scored the image."
        )
        container.caption.assert_called_once_with(
            "Quality check: The preprocessing quality checks marked this image for review."
        )
