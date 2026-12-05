import io

import pytest
from PIL import Image

from classifier.classifier import LABELS as MODEL_LABELS
from classifier.classifier import MAX_IMAGE_BYTES, InvalidImageError, classify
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
        label, confidence = classify(make_image(image_format))
        assert label in LABELS
        assert 0 <= confidence <= 1


def test_invalid_images_are_rejected():
    invalid_images = [
        b"bukan gambar",
        make_image("GIF"),  # gambar valid, tapi formatnya tidak diterima
        b"0" * (MAX_IMAGE_BYTES + 1),
    ]
    for image in invalid_images:
        with pytest.raises(InvalidImageError):
            classify(image)
