# creemy-api

Semua perintah dijalankan dari root proyek.

```bash
pip install -r requirements.txt
python -m recommendations.build_embeddings      # bangun ulang index dari recommendations/data.csv
cp .env.example .env                             # lalu isi IMAGE_BASE_URL (wajib), IMAGE_DIR, GROQ_API_KEY (untuk /chat)
uvicorn api.main:app --env-file .env             # Swagger: http://localhost:8000/docs
pytest
```

## CI & Docker

`.github/workflows/ci.yml` berjalan saat push/PR ke `main` & `dev` (atau tombol "Run workflow"):
test → build image → push ke DockerHub (hanya push ke `main`/`dev`, bukan PR).
Tag: `main` → `latest`, `dev` → `dev`, plus `sha-<commit>` di keduanya.

Secret GitHub yang dibutuhkan (Settings → Secrets and variables → Actions):

| Secret | Isi |
|---|---|
| `DOCKERHUB_USERNAME` | username DockerHub |
| `DOCKERHUB_TOKEN` | Access Token DockerHub (bukan password) |
| `DATA_CSV_URL` | URL raw `data.csv` (mis. raw URL Secret Gist tanpa hash commit) |

Image berisi index + model, tapi tidak berisi `.env` dan gambar kue. Menjalankan image:

```bash
# gambar sudah di-host di tempat lain
docker run -p 8000:8000 -e IMAGE_BASE_URL=https://cdn-kamu.com/gambar/ -e GROQ_API_KEY=... <user>/creemy-api:latest

# gambar disimpan di server yang sama
docker run -p 8000:8000 -v /folder/gambar:/images -e IMAGE_DIR=/images \
  -e IMAGE_BASE_URL=http://server-kamu:8000/images/ -e GROQ_API_KEY=... <user>/creemy-api:latest
```
