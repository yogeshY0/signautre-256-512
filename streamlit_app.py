"""Streamlit demo for the trained 256x512 signature-verification model."""

from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np
import streamlit as st
import torch

from preprocessing.signature_preprocessing import to_model_input
from preprocessing.signature_preprocess import preprocess_image
from training.stage3_metric_learning import (
    SiameseSignatureModel,
    checkpoint_pooling_mode,
    validate_checkpoint_image_size,
)

IMAGE_HEIGHT = 256
IMAGE_WIDTH = 512
DEMO_THRESHOLD = 0.8419377115853733
PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CHECKPOINT = os.environ.get(
    "SIGNATURE_CHECKPOINT", str(PROJECT_ROOT / "best_model2.pt")
)


@st.cache_resource
def load_model(
    checkpoint_path: str,
    checkpoint_mtime_ns: int,
    checkpoint_size: int,
) -> tuple[SiameseSignatureModel, dict[str, object]]:
    del checkpoint_mtime_ns, checkpoint_size
    path = Path(checkpoint_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {path}")

    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise ValueError(f"Invalid checkpoint format: {path}")
    validate_checkpoint_image_size(
        checkpoint,
        image_height=IMAGE_HEIGHT,
        image_width=IMAGE_WIDTH,
        checkpoint_path=path,
    )
    if checkpoint.get("references") != 2:
        raise ValueError(
            f"{path} was not trained for the two-reference evaluation protocol"
        )

    model = SiameseSignatureModel(
        pretrained=False,
        embedding_dim=int(checkpoint["embedding_dim"]),
        pooling_mode=checkpoint_pooling_mode(checkpoint),
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model, checkpoint


def prepare_image(
    image_bytes: bytes,
    file_name: str,
    binary_preprocessing: bool,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Return canonical grayscale, normalized model input, and preprocessing metadata."""
    encoded = np.frombuffer(image_bytes, dtype=np.uint8)
    image = cv2.imdecode(encoded, cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Could not decode image: {file_name}")
    result = preprocess_image(image, size=(IMAGE_WIDTH, IMAGE_HEIGHT))
    gray = result.gray
    metadata = result.metadata
    if binary_preprocessing:
        gray = np.where(gray < 200, 0, 255).astype(np.uint8)
        metadata = {
            **metadata,
            "binary_preprocessing": "enabled (experimental; model trained on grayscale)",
        }

    return gray, to_model_input(gray), metadata


def quality_reasons(metadata: dict[str, object]) -> list[str]:
    warning_details = {
        "low contrast": "Low contrast: use a clearer, evenly lit image.",
        "low laplacian variance": "Possible blur: retake the image in focus.",
    }
    warnings = metadata.get("warnings", [])
    if isinstance(warnings, (list, tuple)):
        reasons = [
            warning_details.get(str(warning), str(warning))
            for warning in warnings
        ]
    else:
        reasons = []

    if metadata.get("crop_clipped"):
        reasons.append(
            "Ink touches an image edge; check that the full signature is captured."
        )
    if metadata.get("artifact_uncertain"):
        reasons.append(
            "Possible non-signature marks were detected and preserved for review."
        )
    if not reasons:
        reasons.append("The preprocessing quality checks marked this image for review.")
    return list(dict.fromkeys(reasons))


def show_quality_status(
    container,
    label: str,
    metadata: dict[str, object],
) -> None:
    status = metadata.get("quality_status")
    if status == "flagged":
        container.warning(
            f"{label} is flagged for quality review. This is not a rejection; "
            "the model still scored the image."
        )
        for reason in quality_reasons(metadata):
            container.caption(f"Quality check: {reason}")
    elif status and status != "ok":
        container.warning(f"{label} quality status: {status}")


def main() -> None:
    st.set_page_config(page_title="Offline Signature Verification", layout="wide")
    st.title("Offline Signature Verification")
    st.write(
        "Upload one or two genuine reference signatures and one test signature. "
        "Use the reference uploader's + button to add a reference without removing "
        "the one already selected."
    )

    st.sidebar.header("Model settings")
    threshold = st.sidebar.slider(
        "Cosine threshold",
        min_value=-1.0,
        max_value=1.0,
        value=DEMO_THRESHOLD,
        step=0.001,
        format="%.4f",
        help=(
            "The default is the validation-EER threshold for two references. "
            "One-reference comparisons need a separate validation calibration; "
            "this demo threshold is not production-calibrated."
        ),
    )
    binary_preprocessing = st.sidebar.checkbox(
        "Use binary black/white preprocessing",
        value=False,
        help=(
            "Experimental only. This model was trained on grayscale images without "
            "binarization; enabling this can reduce accuracy."
        ),
    )
    checkpoint_path = st.sidebar.text_input(
        "Checkpoint path", value=DEFAULT_CHECKPOINT
    ).strip()

    left, right = st.columns(2)
    with left:
        reference_uploads = st.file_uploader(
            "Reference images (known genuine signatures; add up to 2)",
            type=("png", "jpg", "jpeg", "bmp", "tif", "tiff"),
            accept_multiple_files=True,
            help="Click + in the uploader to add another reference. You can upload up to two.",
        )
    with right:
        query = st.file_uploader(
            "Test image (signature to verify)",
            type=("png", "jpg", "jpeg", "bmp", "tif", "tiff"),
        )

    if not reference_uploads or query is None:
        st.info("Upload at least one reference image and one test image to run verification.")
        return
    if len(reference_uploads) > 2:
        st.error("This checkpoint's supported enrollment setup uses at most two references.")
        return
    if not checkpoint_path:
        st.error("Enter the trained checkpoint path.")
        return

    try:
        uploads = [*reference_uploads, query]
        inputs = [
            prepare_image(
                uploaded.getvalue(),
                uploaded.name,
                binary_preprocessing,
            )
            for uploaded in uploads
        ]
    except ValueError as error:
        st.error(f"Could not preprocess an uploaded image: {error}")
        return

    preview_columns = st.columns(2)
    reference_column, test_column = preview_columns
    for index, (uploaded, prepared) in enumerate(zip(reference_uploads, inputs)):
        reference_column.image(
            uploaded.getvalue(),
            caption=f"Reference {index + 1}: {uploaded.name}",
        )
        reference_column.image(
            prepared[0],
            caption=f"Reference {index + 1} after preprocessing",
            clamp=True,
        )
        show_quality_status(
            reference_column,
            f"Reference {index + 1}",
            prepared[2],
        )

    query_prepared = inputs[-1]
    test_column.image(query.getvalue(), caption=f"Test image: {query.name}")
    test_column.image(
        query_prepared[0],
        caption="Test after preprocessing",
        clamp=True,
    )
    show_quality_status(test_column, "Test image", query_prepared[2])

    try:
        checkpoint = Path(checkpoint_path).expanduser()
        stat = checkpoint.stat()
        model, metadata = load_model(
            str(checkpoint),
            stat.st_mtime_ns,
            stat.st_size,
        )
    except (FileNotFoundError, OSError, RuntimeError, ValueError, KeyError) as error:
        st.error(f"Could not load checkpoint: {error}")
        return

    tensors = torch.from_numpy(np.stack([item[1] for item in inputs]))
    with torch.inference_mode():
        embeddings = model(tensors)
        reference_embeddings = embeddings[:-1]
        query_embedding = embeddings[-1]
        reference_scores = reference_embeddings @ query_embedding
        similarity = float(reference_scores.mean().item())
        distance = float(
            torch.linalg.vector_norm(
                reference_embeddings - query_embedding.unsqueeze(0),
                dim=1,
            )
            .mean()
            .item()
        )

    similarity_percent = (similarity + 1.0) * 50.0
    margin = similarity - threshold

    st.subheader("Metrics")
    first_row = st.columns(3)
    first_row[0].metric(
        "Decision",
        "MATCH" if similarity >= threshold else "NO MATCH",
    )
    first_row[1].metric("Cosine similarity", f"{similarity:.4f}")
    first_row[2].metric("Similarity score", f"{similarity_percent:.2f}%")
    second_row = st.columns(3)
    second_row[0].metric("Threshold", f"{threshold:.4f}")
    second_row[1].metric("Margin above threshold", f"{margin:+.4f}")
    second_row[2].metric("Mean embedding Euclidean distance", f"{distance:.4f}")

    if len(reference_uploads) == 2:
        st.caption(
            "Reference cosine similarities: "
            + ", ".join(f"{score:.4f}" for score in reference_scores.tolist())
        )

    calibration_note = (
        "This one-reference comparison is for exploration and needs its own validation "
        "calibration before operational use."
        if len(reference_uploads) == 1
        else "The two uploaded references follow the training evaluation's reference "
        "count, but the threshold is still only a demo value, not production calibration."
    )
    st.caption(
        "Similarity score is a linear display of cosine similarity, not a calibrated "
        "probability. " + calibration_note
    )
    if binary_preprocessing:
        st.warning(
            "Binary preprocessing is experimental: training used grayscale images, "
            "so compare results with this option disabled."
        )
    st.caption(
        f"Loaded seed {metadata.get('seed')} checkpoint, epoch "
        f"{metadata.get('epoch')}, trained at {IMAGE_HEIGHT}x{IMAGE_WIDTH}."
    )


if __name__ == "__main__":
    main()
