import io
import threading
from pathlib import Path

import numpy as np
from ai_edge_litert.interpreter import Interpreter
from PIL import Image, UnidentifiedImageError

# model.tflite dan labels.txt hasil notebook/cake_image_classification.ipynb
MODEL_DIR = Path(__file__).parent / "model"
# Sama dengan IMG_SIZE di notebook.
IMAGE_SIZE = (224, 224)
MAX_IMAGE_BYTES = 5 * 1024 * 1024
ALLOWED_FORMATS = ["JPEG", "PNG", "WEBP"]
# Di bawah ini gambar dianggap tidak dikenali (mis. bukan kue).
MIN_CONFIDENCE = 0.6
# Cukup presisi untuk ditampilkan, dan JSON tetap mudah dibaca.
CONFIDENCE_DECIMALS = 4

# Dimuat sekali saat import, bukan tiap panggilan.
_interpreter = Interpreter(model_path=str(MODEL_DIR / "model.tflite"))
_interpreter.allocate_tensors()
_input_index = _interpreter.get_input_details()[0]["index"]
_output_index = _interpreter.get_output_details()[0]["index"]
# Interpreter TFLite tidak aman dipakai beberapa thread sekaligus, padahal FastAPI menjalankan request paralel.
_lock = threading.Lock()

# Urutan baris = urutan indeks keluaran model.
LABELS = (MODEL_DIR / "labels.txt").read_text(encoding="utf-8").splitlines()


class InvalidImageError(ValueError):
    """Gambar dari user tidak valid (rusak, terlalu besar, format salah). API membalas 422."""


def classify(image_bytes: bytes) -> dict:
    """Tebak jenis kue di gambar.

    Hasil: {"label", "confidence" (0..1), "recognized" (confidence >= MIN_CONFIDENCE),
    "probabilities": [{"label", "confidence"}, ...] untuk semua label, terurut dari yang tertinggi}.
    Model selalu memilih salah satu label, juga untuk gambar yang bukan kue.
    """
    pixels = _to_pixels(image_bytes)
    with _lock:
        _interpreter.set_tensor(_input_index, pixels)
        _interpreter.invoke()
        probabilities = _interpreter.get_tensor(_output_index)[0]

    ranked = _rank_labels(probabilities)
    # Ambang dicek dengan nilai asli, sebelum dibulatkan, sama seperti sebelumnya.
    recognized = ranked[0]["confidence"] >= MIN_CONFIDENCE
    for item in ranked:
        item["confidence"] = round(item["confidence"], CONFIDENCE_DECIMALS)

    return {
        "label": ranked[0]["label"],
        "confidence": ranked[0]["confidence"],
        "recognized": recognized,
        "probabilities": ranked,
    }


def _rank_labels(probabilities: np.ndarray) -> list[dict]:
    """Semua label dengan confidence aslinya, terurut dari yang tertinggi."""
    ranked = []
    for index, label in enumerate(LABELS):
        ranked.append({"label": label, "confidence": float(probabilities[index])})
    # sort() stabil: kalau seri, label yang lebih awal di labels.txt menang, sama seperti argmax.
    ranked.sort(key=lambda item: item["confidence"], reverse=True)
    return ranked


def _to_pixels(image_bytes: bytes) -> np.ndarray:
    if len(image_bytes) > MAX_IMAGE_BYTES:
        raise InvalidImageError("Ukuran gambar maksimal 5 MB")

    try:
        image = Image.open(io.BytesIO(image_bytes))  # baru membaca header, belum decode
        if image.format not in ALLOWED_FORMATS:
            raise InvalidImageError(f"Format gambar harus salah satu dari {ALLOWED_FORMATS}")
        image = image.convert("RGB")  # PNG transparan / grayscale -> RGB
    except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as error:
        raise InvalidImageError("File bukan gambar yang valid") from error

    # NEAREST: sama dengan default ImageDataGenerator saat training. Cara resize lain menurunkan akurasi.
    image = image.resize(IMAGE_SIZE, Image.NEAREST)
    # Piksel tetap 0-255: normalisasi sudah ada di dalam model (layer Rescaling).
    return np.asarray(image, dtype=np.float32)[np.newaxis]
