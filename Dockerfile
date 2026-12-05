FROM python:3.14-slim

WORKDIR /app

# torch versi CPU saja: versi default ikut menarik library CUDA berukuran beberapa GB.
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
# data.csv diunduh CI sebelum build. Langkah ini membuat index sekaligus menyimpan model HF di image,
# jadi container tidak perlu download apa pun saat start.
RUN python -m recommendations.build_embeddings
# model sudah ada di image, jadi jangan cek ke HuggingFace tiap start
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
