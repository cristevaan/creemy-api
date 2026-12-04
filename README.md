# creemy-api

Semua perintah dijalankan dari root proyek.

```bash
pip install -r requirements.txt
python -m recommendations.build_embeddings      # bangun ulang index dari recommendations/data.csv
cp .env.example .env                             # lalu isi IMAGE_BASE_URL (wajib) dan IMAGE_DIR
uvicorn api.main:app --env-file .env             # Swagger: http://localhost:8000/docs
pytest
```
