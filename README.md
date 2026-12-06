# creemy-api

Semua perintah dijalankan dari root proyek.

```bash
pip install -r requirements.txt
python -m recommendations.build_embeddings      # bangun ulang index dari recommendations/data.csv
cp .env.example .env                             # lalu isi PORT, IMAGE_BASE_URL (wajib), IMAGE_DIR, GROQ_API_KEY (untuk /chat)
uvicorn api.main:app --env-file .env --port 8080 # Swagger: http://localhost:8080/docs
pytest
```

`classifier/model/model.tflite` (model klasifikasi gambar dari `notebook/cake_image_classification.ipynb`)
dan `labels.txt` ikut di-commit, begitu juga `recommendations/data.csv`. Kalau model dilatih ulang, salin
hasil ekspor notebook (`my_model/tflite/model.tflite`) ke folder itu lalu commit. `labels.txt` harus cocok
dengan model.

## Kirim gambar ke /chat

Field `image` (opsional) berisi gambar kue untuk pesan terakhir: JPEG/PNG/WebP, maks. 5 MB, base64 tanpa
awalan `data:image/...;base64,`. Teks pesan boleh kosong.

```json
{"messages": [{"role": "user", "content": "kisaran harganya berapa?"}], "image": "<base64>"}
```

Server menebak jenis kuenya, lalu bot menjelaskan semua varian dan harganya. `cakes` berisi 3 contoh desain
jenis itu (tanpa `score`/`reasons`), atau hasil `recommend_cakes` kalau bot juga mencari desain tertentu.
Gambar yang tidak dikenali (confidence < 0,6) dibalas dengan daftar jenis kue yang tersedia.

Respons berisi `reply`, `cakes`, dan `classification`: hasil mentah model untuk gambar itu, atau `null` kalau
request tanpa gambar. `classification` tetap diisi walau gambar tidak dikenali (`recognized: false`).

```json
{
  "reply": "Ini bento cake ...",
  "cakes": [ ... ],
  "classification": {
    "label": "bento cake",
    "confidence": 0.9134,
    "recognized": true,
    "probabilities": [
      {"label": "bento cake", "confidence": 0.9134},
      {"label": "cupcake", "confidence": 0.0412},
      ...
    ]
  }
}
```

`probabilities` berisi semua label (9), terurut dari yang tertinggi. Angka 0–1, dibulatkan 4 desimal.

## Klasifikasi gambar saja: /classify

`POST /classify` dengan `{"image": "<base64>"}` (aturan gambar sama dengan `/chat`) mengembalikan objek
`classification` di atas, tanpa LLM dan tanpa `GROQ_API_KEY`. Untuk contoh desain, panggil `/recommend` dengan
`label` hasilnya.

## CI & Docker

`.github/workflows/ci.yml` berjalan saat push/PR ke `main` & `dev` (atau tombol "Run workflow"):
test → build image → push ke DockerHub (hanya push ke `main`/`dev`, bukan PR).
Tag: `main` → `latest`, `dev` → `dev`, plus `sha-<commit>` di keduanya.

Secret GitHub yang dibutuhkan (Settings → Secrets and variables → Actions):

| Secret | Isi |
|---|---|
| `DOCKERHUB_USERNAME` | username DockerHub |
| `DOCKERHUB_TOKEN` | Access Token DockerHub (bukan password) |

Image berisi index + model, tapi tidak berisi `.env` dan gambar kue. Menjalankan image:

```bash
# gambar sudah di-host di tempat lain
docker run -p 8000:8000 -e IMAGE_BASE_URL=https://cdn-kamu.com/gambar/ -e GROQ_API_KEY=... <user>/creemy-api:latest

# gambar disimpan di server yang sama
docker run -p 8000:8000 -v /folder/gambar:/images -e IMAGE_DIR=/images \
  -e IMAGE_BASE_URL=http://server-kamu:8000/images/ -e GROQ_API_KEY=... <user>/creemy-api:latest
```

### Menjalankan dengan Docker Compose

`compose.yaml` memakai image `latest`, membaca `.env` di folder yang sama, dan restart otomatis (`unless-stopped`).

```bash
cp .env.example .env      # isi PORT, IMAGE_BASE_URL, IMAGE_DIR, GROQ_API_KEY
docker compose up -d      # API di http://localhost:8080 (sesuai PORT di .env)
TAG=dev docker compose up -d                 # coba image dari branch dev
docker compose pull && docker compose up -d  # update ke image terbaru
```

- Port di `IMAGE_BASE_URL` harus sama dengan `PORT`, mis. `http://server-kamu:8080/images/`.
- `IMAGE_DIR` di-mount ke path yang sama di dalam container. Kalau gambar di CDN (`IMAGE_DIR` kosong), hapus bagian `volumes` di `compose.yaml`.
