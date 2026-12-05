# creemy-api

Semua perintah dijalankan dari root proyek.

```bash
pip install -r requirements.txt
python -m recommendations.build_embeddings      # bangun ulang index dari recommendations/data.csv
cp .env.example .env                             # lalu isi IMAGE_BASE_URL (wajib), IMAGE_DIR, GROQ_API_KEY (untuk /chat)
uvicorn api.main:app --env-file .env             # Swagger: http://localhost:8000/docs
pytest
```
