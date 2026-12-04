import json

import numpy as np
from sentence_transformers import SentenceTransformer

from recommendations.build_embeddings import MODEL, OUT
from recommendations.scoring import budget_effect, fits_budget, fits_people, people_effect, pick_variant

# Dimuat sekali saat import, bukan tiap panggilan.
_model = SentenceTransformer(MODEL)
_emb = np.load(OUT / "embeddings.npy")
_items = json.loads((OUT / "items.json").read_text(encoding="utf-8"))

LABELS = sorted({item["label"] for item in _items})


class InvalidInputError(ValueError):
    """Input dari pemanggil tidak valid. Dipisah dari ValueError lain agar API bisa membalas 422."""


def _check_labels(label: list[str] | None) -> None:
    if label is None:
        return
    unknown = [name for name in label if name not in LABELS]
    if unknown:
        raise InvalidInputError(f"Label tidak dikenal: {unknown}. Label yang valid: {LABELS}")


def _check_budget(budget: int | None) -> None:
    if budget is not None and budget <= 0:
        raise InvalidInputError(f"Budget harus lebih dari 0, dapat: {budget}")


def _similarities(query: str) -> np.ndarray:
    """Cosine similarity query ke tiap item (-1..1). Query kosong -> semua 0."""
    if not query.strip():
        return np.zeros(len(_items))
    query_emb = _model.encode(["query: " + query], normalize_embeddings=True)[0]
    return _emb @ query_emb


def recommend(query: str = "", label: list[str] | None = None, budget: int | None = None,
              budget_strict: bool = False, people: int | None = None, top_k: int = 5) -> list[dict]:
    """Rekomendasi desain kue (satu hasil = satu gambar beserta semua variannya).

    Aturan untuk LLM yang mem-parsing pesan user:
    - query: HANYA aspek desain (jenis acara, tema, karakter, warna, gaya). Jangan masukkan harga
      atau jumlah orang; itu masuk ke budget/people. Boleh kosong kalau user tidak menyebut desain.
    - label: isi hanya kalau user menyebut jenis kue, mis. ["bento cake"] atau ["bento cake", "cupcake"].
      Harus salah satu dari LABELS; label lain -> InvalidInputError.
    - budget: rupiah, bulat, > 0 (selain itu InvalidInputError). "200rb" / "200 ribu" -> 200000. Rentang "100-200rb" -> batas atasnya.
    - budget_strict: True kalau user memberi batas atas tegas ("max", "maksimal", "di bawah",
      "kurang dari", "jangan lebih dari") -> harga < budget. Selain itu ("sekitar", "budget 200rb",
      "200rb-an") False -> harga <= budget.
    - people: jumlah orang, bulat.

    Hasil: tiap item berisi data CSV (gambar, label, deskripsi, varian) ditambah
    varian_cocok, score, similarity, reasons. "harga" di varian adalah harga MULAI, jadi
    sampaikan ke user sebagai "mulai dari Rp...".
    """
    _check_labels(label)
    _check_budget(budget)
    similarities = _similarities(query)

    results = []
    for item, similarity in zip(_items, similarities):
        if label is not None and item["label"] not in label:
            continue

        variant = pick_variant(item["varian"], people)
        score, reasons = float(similarity), []
        if budget is not None:
            change, reason = budget_effect(variant["harga"], budget, budget_strict)
            score += change
            reasons.append(reason)
        if people is not None:
            change, reason = people_effect(variant, people)
            score += change
            reasons.append(reason)

        results.append({**item, "varian_cocok": variant, "score": score,
                        "similarity": float(similarity), "reasons": reasons})

    # Tanpa label, tidak ada jenis kue yang perlu dilindungi: buang yang tidak cocok budget & porsi.
    # Kalau semuanya terbuang, tetap pakai semua hasil (reasons menjelaskan kenapa kurang cocok).
    if label is None:
        fitting = [r for r in results
                   if fits_budget(r["varian_cocok"]["harga"], budget, budget_strict)
                   and fits_people(r["varian_cocok"], people)]
        if fitting:
            results = fitting

    if query.strip():
        results.sort(key=lambda r: r["score"], reverse=True)
    else:
        results.sort(key=lambda r: r["varian_cocok"]["harga"])  # tanpa desain: termurah dulu
    return results[:top_k]


if __name__ == "__main__":
    QUERY = "ulang tahun, desain kartun, untuk anak-anak, dominan warna kuning"
    LABEL = ["cake"]  # mis. ["cake"]
    BUDGET = 200000  # isi None kalau tidak dipakai
    BUDGET_STRICT = False
    PEOPLE = None  # isi None kalau tidak dipakai
    TOP_K = 5
    for n, r in enumerate(recommend(QUERY, LABEL, BUDGET, BUDGET_STRICT, PEOPLE, TOP_K), 1):
        print(f"{n}. {json.dumps(r, indent=2, ensure_ascii=False)}")
