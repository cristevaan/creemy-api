from fastapi.testclient import TestClient

from api.main import MAX_TOP_K, app

client = TestClient(app)


def test_recommend_returns_list():
    response = client.post("/recommend", json={"query": "kue ulang tahun anak", "top_k": 3})
    assert response.status_code == 200
    assert len(response.json()) == 3


def test_unknown_label_is_rejected():
    response = client.post("/recommend", json={"query": "kue", "label": ["dimsum"]})
    assert response.status_code == 422
    assert "dimsum" in response.json()["detail"]


def test_invalid_numbers_are_rejected():
    invalid_bodies = [{"budget": 0}, {"people": 0}, {"top_k": 0}, {"top_k": MAX_TOP_K + 1}]
    for body in invalid_bodies:
        response = client.post("/recommend", json=body)
        assert response.status_code == 422, body


def test_image_is_full_encoded_url():
    response = client.post("/recommend", json={"label": ["2 tier cake"], "top_k": 1})
    image_url = response.json()[0]["gambar"]
    # IMAGE_BASE_URL di-set di conftest.py; spasi di nama folder harus jadi %20
    assert image_url.startswith("http://test/images/2%20tier%20cake/")
    assert image_url.endswith(".webp")


def test_labels_lists_known_labels():
    response = client.get("/labels")
    assert response.status_code == 200
    assert "bento cake" in response.json()


def test_classify_returns_classification():
    # 1x1 PNG asli, dikirim sebagai base64 seperti di /chat.
    png = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAIAAACQd1PeAAAADElEQVR4nGP4z8AAAAMBAQDJ/pLvAAAAAElFTkSuQmCC"
    response = client.post("/classify", json={"image": png})
    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"label", "confidence", "recognized", "probabilities"}
    assert len(body["probabilities"]) == 9


def test_classify_rejects_invalid_image():
    invalid_bodies = [{}, {"image": "bukan base64!"}, {"image": "Z2FtYmFy"}]  # "Z2FtYmFy" = b"gambar"
    for body in invalid_bodies:
        assert client.post("/classify", json=body).status_code == 422, body
