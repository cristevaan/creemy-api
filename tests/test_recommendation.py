import pytest

from recommendations.recommendation import (EXAMPLE_COUNT, LABELS, InvalidInputError, _items,
                                            cake_class_info, recommend)
from recommendations.scoring import budget_effect, fits_budget, max_people, people_range, pick_variant

VARIANTS = [{"nama": "a", "harga": 160000, "estimasi_orang": "8"},
            {"nama": "b", "harga": 300000, "estimasi_orang": "16"},
            {"nama": "c", "harga": 410000, "estimasi_orang": "16-18"}]


def test_people_range():
    assert people_range("8") == (8, 8)
    assert people_range("8-10") == (8, 10)


def test_pick_variant():
    assert pick_variant(VARIANTS, None)["nama"] == "a"
    assert pick_variant(VARIANTS, 16)["nama"] == "b"
    assert pick_variant(VARIANTS, 30)["nama"] == "c"  # tidak ada yang cukup -> terbesar


def test_budget():
    assert fits_budget(200000, 200000, strict=False)
    assert not fits_budget(200000, 200000, strict=True)
    assert budget_effect(200000, 200000, strict=True)[1] == "di batas budget, harga bisa naik"


def test_unknown_label():
    try:
        recommend("kue", label=["dimsum"])
    except ValueError:
        return
    raise AssertionError("label tidak dikenal harus ValueError")


def test_invalid_budget():
    for budget in [0, -5000]:
        try:
            recommend("kue", budget=budget)
        except ValueError:
            continue
        raise AssertionError(f"budget {budget} harus ValueError")


def test_recommend_filters():
    # Label eksplisit: hanya label itu yang muncul, walau budget/porsi tidak cocok.
    results = recommend("kue warna pink", label=["bento cake"], budget=50000, people=10)
    assert results and all(r["label"] == "bento cake" for r in results)

    # Tanpa label: yang tidak cocok budget & porsi dibuang.
    for r in recommend("kue ulang tahun anak", budget=100000, budget_strict=True, people=5, top_k=20):
        assert r["varian_cocok"]["harga"] < 100000 and max_people(r["varian_cocok"]) >= 5, r["reasons"]

    # Tanpa label dan tidak ada yang cocok: tetap ada hasil, dengan alasan.
    results = recommend("kue", budget=1000, people=100)
    assert results and "porsi kurang" in results[0]["reasons"]

    # Query kosong: urut dari harga termurah.
    prices = [r["varian_cocok"]["harga"] for r in recommend(budget=200000, people=6, top_k=20)]
    assert prices == sorted(prices)


if __name__ == "__main__":
    test_people_range()
    test_pick_variant()
    test_budget()
    test_unknown_label()
    test_invalid_budget()
    test_recommend_filters()
    print("Semua test lulus.")


def test_class_variants_are_the_same():
    # cake_class_info memakai varian desain pertama, jadi semua desain satu label harus punya varian sama.
    # Kalau test ini gagal, data.csv berubah dan cake_class_info perlu diubah juga.
    for label in LABELS:
        variant_lists = [item["varian"] for item in _items if item["label"] == label]
        first = sorted(variant_lists[0], key=lambda variant: variant["nama"])
        for variants in variant_lists:
            assert sorted(variants, key=lambda variant: variant["nama"]) == first, label


def test_cake_class_info():
    info = cake_class_info("bento cake")

    prices = [variant["harga"] for variant in info["varian"]]
    assert prices == sorted(prices)
    assert len(info["contoh"]) == EXAMPLE_COUNT
    assert all(cake["label"] == "bento cake" for cake in info["contoh"])

    with pytest.raises(InvalidInputError):
        cake_class_info("dimsum")
