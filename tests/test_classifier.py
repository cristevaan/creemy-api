import io

import pytest
from PIL import Image

from classifier.classifier import LABELS as MODEL_LABELS
from classifier.classifier import MAX_IMAGE_BYTES, MIN_CONFIDENCE, InvalidImageError, classify
from recommendations.recommendation import LABELS


def make_image(image_format: str) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (300, 200), "pink").save(buffer, format=image_format)
    return buffer.getvalue()


def test_model_labels_match_catalog():
    # Label hasil model dipakai untuk mencari varian di katalog, jadi harus sama persis.
    assert MODEL_LABELS == LABELS


def test_classify_with_real_model():
    for image_format in ["JPEG", "PNG", "WEBP"]:
        result = classify(make_image(image_format))
        assert result["label"] in LABELS
        assert 0 <= result["confidence"] <= 1
        assert result["recognized"] == (result["confidence"] >= MIN_CONFIDENCE)

        probabilities = result["probabilities"]
        assert sorted(item["label"] for item in probabilities) == sorted(LABELS)
        # Terurut dari yang tertinggi, dan item pertama = label tebakan.
        assert probabilities[0] == {"label": result["label"], "confidence": result["confidence"]}
        confidences = [item["confidence"] for item in probabilities]
        assert confidences == sorted(confidences, reverse=True)
        assert sum(confidences) == pytest.approx(1, abs=0.001)


def test_invalid_images_are_rejected():
    invalid_images = [
        b"bukan gambar",
        make_image("GIF"),  # gambar valid, tapi formatnya tidak diterima
        b"0" * (MAX_IMAGE_BYTES + 1),
    ]
    for image in invalid_images:
        with pytest.raises(InvalidImageError):
            classify(image)
